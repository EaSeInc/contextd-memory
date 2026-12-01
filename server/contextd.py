#!/usr/bin/env python3
"""contextd - local memory service for limited-context LLMs.

Facts live in SQLite (source of truth + FTS5). Vectors go to Qdrant (HNSW)
when it is reachable, otherwise sqlite-vec is used as a fallback.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import sqlite3
import struct
import threading
import unicodedata
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

DB_PATH = os.environ.get("CONTEXTD_DB", "/srv/contextd/context.db")
TOKEN = os.environ.get("CONTEXTD_TOKEN", "").strip()
EMBED_URL = os.environ.get("CONTEXTD_EMBED_URL", "").strip()
EMBED_MODEL = os.environ.get("CONTEXTD_EMBED_MODEL", "bge-m3")
EMBED_DIM = int(os.environ.get("CONTEXTD_EMBED_DIM", "1024"))
DEFAULT_BUDGET = int(os.environ.get("CONTEXTD_BUDGET", "800"))
QDRANT_URL = os.environ.get("CONTEXTD_QDRANT_URL", "").strip().rstrip("/")
QCOLL = os.environ.get("CONTEXTD_QDRANT_COLLECTION", "contextd")

# Следы хода (поток мыслей, вывод инструментов) — не факты: длинные простыни
# вытесняют из /recall настоящие записи, поэтому в обычную выдачу они не идут.
TRACE_KINDS = {"reasoning", "tool", "trace"}
TRACES_IN_RECALL = os.environ.get("CONTEXTD_TRACES_IN_RECALL", "0") == "1"

_lock = threading.Lock()
_wake = None
_vec_ready = False
_q_ready = False
_vec_error = ""
_metrics: dict[str, int] = {}


def _bump(name: str, n: int = 1) -> None:
    """Счётчик тихих отказов: пропущенный вектор, упавший эмбеддинг, рерэнк.

    Без него «векторный поиск не работает» не отличить от «векторов нет»:
    обе ситуации выглядели как пустая выдача.
    """
    _metrics[name] = _metrics.get(name, 0) + n

SCHEMA = """
CREATE TABLE IF NOT EXISTS facts(
  id INTEGER PRIMARY KEY,
  topic TEXT NOT NULL DEFAULT 'general',
  kind TEXT NOT NULL DEFAULT 'fact',
  text TEXT NOT NULL,
  tags TEXT NOT NULL DEFAULT '',
  source TEXT NOT NULL DEFAULT 'manual',
  pinned INTEGER NOT NULL DEFAULT 0,
  priority INTEGER NOT NULL DEFAULT 50,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  hits INTEGER NOT NULL DEFAULT 0,
  valid_from TEXT NOT NULL DEFAULT '',
  invalid_at TEXT,
  superseded_by INTEGER,
  expires_at TEXT,
  review_after TEXT,
  duplicate_count INTEGER NOT NULL DEFAULT 0,
  revision_count INTEGER NOT NULL DEFAULT 0,
  ent_at TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_facts ON facts(topic, kind, text);
CREATE INDEX IF NOT EXISTS ix_facts_topic ON facts(topic);
CREATE TABLE IF NOT EXISTS fact_keys(
  fact_id INTEGER PRIMARY KEY,
  nkey TEXT NOT NULL,
  kind TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS ix_fact_keys ON fact_keys(nkey);
-- Связь факт → сущность: одна строка на (факт, ключ). Ключ нормализован
-- (_enorm: NFKC + casefold), потому что «AD5X», «ad5x» и «ＰＦ４５０» —
-- одна и та же модель, а unicode61 в FTS делит по дефису и точкам и
-- «PF450» в запросе не находит «PF-450» в тексте.
CREATE TABLE IF NOT EXISTS fact_entity(
  fact_id INTEGER NOT NULL,
  entity  TEXT NOT NULL,
  etype   TEXT NOT NULL DEFAULT '',
  weight  REAL NOT NULL DEFAULT 1.0,
  PRIMARY KEY (fact_id, entity)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS ix_fact_entity ON fact_entity(entity);
CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
  text, topic, tags,
  content='facts', content_rowid='id',
  tokenize="unicode61 remove_diacritics 2"
);
CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
  INSERT INTO facts_fts(rowid, text, topic, tags) VALUES (new.id, new.text, new.topic, new.tags);
END;
CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
  INSERT INTO facts_fts(facts_fts, rowid, text, topic, tags) VALUES ('delete', old.id, old.text, old.topic, old.tags);
END;
CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE OF text, topic, tags ON facts BEGIN
  INSERT INTO facts_fts(facts_fts, rowid, text, topic, tags) VALUES ('delete', old.id, old.text, old.topic, old.tags);
  INSERT INTO facts_fts(rowid, text, topic, tags) VALUES (new.id, new.text, new.topic, new.tags);
END;
CREATE TABLE IF NOT EXISTS ingest_queue(
  id INTEGER PRIMARY KEY,
  payload TEXT NOT NULL,
  prio INTEGER NOT NULL DEFAULT 50,
  state TEXT NOT NULL DEFAULT 'new',
  tries INTEGER NOT NULL DEFAULT 0,
  err TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL,
  started_at TEXT,
  finished_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_iq_state ON ingest_queue(state, prio DESC, id);
CREATE TABLE IF NOT EXISTS fact_hash(
  sha TEXT PRIMARY KEY,
  fact_id INTEGER NOT NULL,
  kind TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _conn() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.execute("PRAGMA busy_timeout=5000")
    try:
        import sqlite_vec

        # CPython по умолчанию запрещает загрузку расширений: без этого
        # sqlite_vec.load() падает с "not authorized", а try/except ниже
        # превращал это в тихую работу без векторов.
        con.enable_load_extension(True)
        try:
            sqlite_vec.load(con)
        finally:
            con.enable_load_extension(False)
    except Exception as exc:
        global _vec_error
        _vec_error = f"{type(exc).__name__}: {exc}"
    return con


def _ensure_qdrant() -> bool:
    if not QDRANT_URL:
        return False
    try:
        with httpx.Client(timeout=5) as c:
            r = c.put(
                f"{QDRANT_URL}/collections/{QCOLL}",
                json={"vectors": {"size": EMBED_DIM, "distance": "Cosine"}},
            )
            return r.status_code < 300
    except Exception as exc:
        print(f"contextd: qdrant unavailable ({exc})", flush=True)
        return False


# --- дедупликация и приоритеты при записи ------------------------------------

# Пороги из TencentDB, переложенные на наши kind. constraint — «жёсткий приказ»:
# его нельзя вытеснить из бюджета болтовнёй. chat всегда внизу.
PRIORITY_BY_KIND = {
    "constraint": 75,
    "decision": 70,
    "settings": 65,
    "fact": 60,
    "skill": 40,
    "chat": 30,
    "code": 55,
    "reasoning": 20,
    "tool": 15,
    "trace": 15,
}
PRIORITY_DEFAULT = 50
PRIORITY_MIN, PRIORITY_MAX = 1, 100

# Срок жизни памяти по kind — идея engram: разные утверждения стареют с разной
# скоростью. Настройка — env, потому что «сколько живёт decision» зависит от
# проекта, а не от кода. Для fact/constraint TTL по умолчанию НЕ ставится:
# «сопло 0.6» не протухает оттого, что прошёл год.
TTL_DAYS_BY_KIND = {
    "config": int(os.environ.get("CONTEXTD_TTL_CONFIG", "90")),
    "preference": int(os.environ.get("CONTEXTD_TTL_PREFERENCE", "90")),
    "discovery": int(os.environ.get("CONTEXTD_TTL_DISCOVERY", "180")),
    "pattern": int(os.environ.get("CONTEXTD_TTL_PATTERN", "180")),
    "decision": int(os.environ.get("CONTEXTD_TTL_DECISION", "180")),
    "architecture": int(os.environ.get("CONTEXTD_TTL_ARCHITECTURE", "365")),
    "bugfix": int(os.environ.get("CONTEXTD_TTL_BUGFIX", "365")),
    "policy": int(os.environ.get("CONTEXTD_TTL_POLICY", "365")),
}
# Когда показать факт человеку на ревью. Всегда меньше TTL: просроченный
# review — это «посмотри, ещё верно?», а не «удаляю».
REVIEW_DAYS_BY_KIND = {
    ("config", "preference"): int(os.environ.get("CONTEXTD_REVIEW_FAST", "30")),
    ("discovery", "pattern", "decision"): int(os.environ.get("CONTEXTD_REVIEW_MID", "60")),
    ("architecture", "bugfix", "policy"): int(os.environ.get("CONTEXTD_REVIEW_SLOW", "180")),
}


def _review_days_for(kind: str) -> int | None:
    for kinds, days in REVIEW_DAYS_BY_KIND.items():
        if kind in kinds:
            return days
    return None


def _iso_plus(ts: str, days: int) -> str:
    """Прибавить дни к ISO-метке. Пустая/битая метка — не повод падать."""
    try:
        return (datetime.fromisoformat(ts) + timedelta(days=days)).isoformat(timespec="seconds")
    except (ValueError, TypeError):
        return ""


# Семантический merge включаем только там, где запись — отдельный факт.
# У skill и chat «похожий текст» чаще означает нарезку одного файла на чанки
# или перекрытие окон индексатора: склеивать их — терять содержимое.
NEAR_DUP_KINDS = {"fact", "decision", "constraint", "settings"}
# Гасить старую запись можно только там, где новая версия её правда отменяет.
# Для kind=fact «похожий текст в той же теме» ≠ «устарело»: два разных
# устройства с почти одинаковым описанием (БП 450 Вт и БП 1200 Вт) дают
# jaccard 0.9+, и гашение съело бы верный факт. Замер 2026-11-26: все 20 пар
# с cos≥0.90 — отчёты net-watchdog с разными числами, то есть живые состояния.
SUPERSEDE_KINDS = {"decision", "constraint", "settings"}

_TOOL_RX = re.compile(r"\[ran tool:[^\]]*\]")
_ROLE_RX = re.compile(r"^\s*(?:[UuАаA]:|>|<)\s*")
_NONWORD = re.compile(r"[^\w]+", re.UNICODE)
_WS = re.compile(r"\s+")
_INCOMPLETE = ("did not complete", "this turn did not complete", "обрезано")


def _nkey(text: str) -> str:
    """Ключ «того же самого факта» независимо от обёртки.

    Один и тот же диалог приходит как «U: текст», «> текст» и с вкраплениями
    «[ran tool: ...]» — без нормализации это три разных записи. Если после
    чистки не осталось ни слова, ключ делается уникальным, иначе весь мусор
    схлопнется в одну группу.
    """
    t = _TOOL_RX.sub(" ", text or "")
    t = _ROLE_RX.sub("", t).lower().replace("ё", "е")
    bare = _NONWORD.sub("", t)
    if not bare:
        return "e" + hashlib.sha1((text or "").encode("utf-8")).hexdigest()[:23]
    return hashlib.sha1(bare.encode("utf-8")).hexdigest()[:24]


def _residue(text: str) -> str:
    return _WS.sub(" ", _TOOL_RX.sub(" ", text or "")).strip()


def _garbage(text: str, kind: str) -> str:
    """Причина не сохранять запись. Пустая строка — запись годная."""
    resid = _residue(text)
    low = resid.lower()
    if not resid:
        return "пусто"
    if len(resid) < 80 and _TOOL_RX.search(text or ""):
        return "только вызовы тулов"
    if len(resid) < 40 and kind not in ("fact", "constraint"):
        return "слишком коротко"
    if len(resid) < 300 and any(m in low for m in _INCOMPLETE):
        return "оборванный ход"
    return ""


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


RERANK_URL = os.environ.get("CONTEXTD_RERANK_URL", "http://127.0.0.1:8083/rerank")
FTS_W = float(os.environ.get("CONTEXTD_FTS_W", "0.3"))
VEC_W = float(os.environ.get("CONTEXTD_VEC_W", "1.0"))
RECENCY_W = float(os.environ.get("CONTEXTD_RECENCY_W", "0.0"))
RECENCY_DAYS = float(os.environ.get("CONTEXTD_RECENCY_DAYS", "14"))
CHAT_W = float(os.environ.get("CONTEXTD_CHAT_W", "1.0"))
ENT_W = float(os.environ.get("CONTEXTD_ENT_W", "0.8"))
# Порог «хаба»: сущность, встречающаяся в базе чаще, чем в 1% фактов, ничего
# не различает (sqlite, contextd, jaccard). Считается вживую от размера базы
# только в /health; в канале — жёсткое число, чтобы SQL был одним запросом.
ENT_MAX_DF = int(os.environ.get("CONTEXTD_ENT_MAX_DF", "92"))

# --- temporal ---
# Свежесть — надбавка внутри взвешенного RRF, а не четвёртый список каналов.
# TEMPORAL_W — доля лучшего совпадения: 0.03 значит, что самая старая запись
# может отстать от самой новой на 3 % base, то есть ~2,3 позиции векторного
# ранга. Нормировка на max_rrf обязательна: сырые веса каналов берутся из env,
# и правка CONTEXTD_FTS_W молча меняла бы силу свежести.
# Кламп обязателен: env не проходит через валидацию FastAPI, и CONTEXTD_TEMPORAL_W=0.5
# даёт 50 % надбавки — свежесть переворачивает выдачу, а в ответе это не видно.
TEMPORAL_W = max(0.0, min(0.08, float(os.environ.get("CONTEXTD_TEMPORAL_W", "0.03"))))
TEMPORAL_BUCKET = 0.05         # шаг по (1 - exp(-age/tau)); 20 бакетов = весь диапазон
TEMPORAL_BUCKETS = 20
# tau = TTL/2: к моменту истечения срока запись стоит внизу временной шкалы.
# У fact/constraint TTL нет — стареют в 10 раз медленнее, но не вечно.
TEMPORAL_TAU_BY_KIND = {
    "constraint": 3650, "fact": 3650,
    "settings": 90, "config": 45, "preference": 45,
    "decision": 90, "discovery": 90, "pattern": 90,
    "architecture": 182, "bugfix": 182, "policy": 182,
    "code": 90, "skill": 90, "chat": 90,
}
TEMPORAL_TAU_DEFAULT = 90

# Пул кандидатов. При limit=8 старый множитель давал 24 строки FTS и 16
# вектора — recall@10 упирался в размер пула, а не в качество матча. Нижняя
# граница 200 стоит на замере: дешёвый SQL, а RRF всё равно сожмёт лишнее.
# Пул кандидатов на канал. 200 задумывалось ради recall@10, но замер на gold-200
# (docs/research/pool-and-channels.md) показал: 15/60/200 дают 144/138/139 попаданий
# — это шум, — а p90 растёт с 4010 до 4686 мс. Поэтому 60: время лучше, полнота та же.
POOL_MIN = int(os.environ.get("CONTEXTD_POOL_MIN", "60"))

# --- слои выдачи L0–L3 ---
# Кэп слоя ограничивает токены, а не записи: тема чата не должна вытеснять
# правила только потому, что её в базе 25 %.
LAYER_ORDER = ("L0", "L1", "L2", "L3")
LAYER_SHARE = {"L0": 0.3375, "L1": 0.4125, "L2": 0.175, "L3": 0.075}
LAYER_MIN = {"L0": 90, "L1": 80, "L2": 0, "L3": 0}
LAYER_CHARS = {"L0": 250, "L1": 220, "L2": 180, "L3": 120}
# Три ограничения одной темы — это разные правила, а не дубли; decision в одной
# теме бывает до 27, поэтому 3, а не больше.
LAYER_PER_TOPIC = {"L0": 3}
# Сколько записей слой отдаёт максимум. Токены — про размер, штуки — про то,
# что «правила» это три строки, а не двадцать коротких: двадцать правил в
# ответе читаются как стена, и ни одно не запоминается.
LAYER_MAX_N = {"L0": 3, "L1": 4, "L2": 2, "L3": 1}
LAYER_FRESH_DAYS = 14.0
# Слои — режим «дай контекст», а не «найди это». Квоты по слоям гарантируют,
# что в фиксированном бюджете будут и правила, и рабочая память, и архив, —
# но платят за это порядком: запись, идеально совпавшая с запросом, уезжает
# вниз, потому что её слой исчерпал квоту. Замер на gold-200 (fts-only,
# budget=400, limit=5): квоты дали hits 105/220 против 148/220 без них.
# Поэтому по умолчанию — поиск по score (слой остаётся меткой и границей
# обрезки), а квоты включаются явно: layers=true или CONTEXTD_LAYERS=1.
LAYER_MODE_DEFAULT = os.environ.get("CONTEXTD_LAYERS", "0") == "1"


def _layer_shares(budget: int) -> dict[str, int]:
    """Номинальные доли слоёв до слияний — поле `base` в ответе.

    `cap` показывает, сколько слой получил с перетоком, `base` — сколько ему
    положено по таблице. Без этого нельзя отличить «L1 раздулся за счёт пустого
    L3» от «L1 такой по бюджету».
    """
    return {L: max(LAYER_MIN[L], int(round(budget * LAYER_SHARE[L]))) for L in LAYER_ORDER}


def _layer_caps(budget: int, has_l3: bool = True) -> dict[str, int]:
    """Бюджет по слоям с перетоком долей отключённых слоёв в L1.

    Правила из §2.3: на 800 работают все четыре; на 240–600 L3 отключён и его
    доля уходит в L1 (рабочая память важнее архива); ниже 240 остаются L0/L1,
    L2 и L3 вливаются в L1. Пустой L3 отдаёт свои 60 в L1 всегда.
    """
    caps = _layer_shares(budget)
    if budget < 240:
        caps["L1"] += caps["L2"] + caps["L3"]
        caps["L2"] = caps["L3"] = 0
    elif budget < 600:
        caps["L1"] += caps["L3"]
        caps["L3"] = 0
    if not has_l3:
        caps["L1"] += caps["L3"]
        caps["L3"] = 0
    # Минимумы L0/L1 могут не влезть в маленький бюджет (90+133 при 200).
    # Режем L1, а не L0: правила важнее рабочей памяти, но ниже своего
    # минимума L1 не опускается — тогда бюджет честно переполнен, и это видно.
    over = sum(caps.values()) - budget
    if over > 0:
        caps["L1"] = max(LAYER_MIN["L1"], caps["L1"] - over)
    return caps

# --- сущности факта: регулярки, без моделей и зависимостей ----------------------
# Порядок применения важен: длинные span'ы (ip:port, ip, пути, кавычки)
# вырезаются маской, иначе код внутри пути (C:\Users\boot8\...) распадается
# на лишние «модели» boot8 и users.
RX_IPPORT = re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}"
                       r"(?:25[0-5]|2[0-4]\d|1?\d?\d):(\d{2,5})(?!\d)")
RX_IP = re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}"
                   r"(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])")
RX_PORT = re.compile(r"(?i)\b(?:порт\w*|port)\s*[:=№]?\s*(\d{2,5})\b")
RX_WIN = re.compile(r"\b[A-Za-z]:(?:\\[^\s\\/:*?\"<>|]+)+")
RX_UNIX = re.compile(r"(?<![\w/])/(?:[\w.@+-]+/)+[\w.@+-]*")
RX_HEX = re.compile(r"\b(?:0x[0-9a-fA-F]{4,}|(?=[0-9a-f]*[0-9])(?=[0-9a-f]*[a-f])[0-9a-f]{7,40})\b")
RX_CODE = re.compile(r"(?<![\w.-])(?=[A-Za-z0-9_.-]{3,24}(?![\w.-]))(?=[^\s]{0,24}\d)"
                     r"[A-Za-z][A-Za-z0-9]*(?:[-_.][A-Za-z0-9]+)*")
RX_QUOTED = re.compile(r"[«\"“]([^«»\"”“\n]{3,60})[»\"”]")
RX_NAME = re.compile(r"\b[А-ЯЁA-Z][а-яёa-z]{2,}(?:\s+[А-ЯЁA-Z][а-яёa-z]{2,}){0,2}\b")
STOP_ENT = {"utf8", "utf-8", "base64", "sha256", "md5", "http", "https",
            "json", "sqlite3", "sql", "top-12", "p2p", "x4", "x8", "x16",
            "ipv4", "ipv6", "fe80", "localhost"}
ENT_WEIGHT = {"code": 1.0, "ip": 1.0, "path": 1.0, "hex": 1.0,
              "quoted": 1.0, "port": 0.5, "name": 0.0}


def _enorm(s: str) -> str:
    """Ключ сущности: NFKC + casefold, пробелы к одному.

    lower() не годится — ß/İ разъезжаются; NFKC нужен, чтобы полноширинные
    「ＡＤ５Ｘ」 и обычные латинские буквы дали один ключ.
    """
    s = unicodedata.normalize("NFKC", s).casefold()
    return " ".join(s.split())


def _entities(text: str) -> list[tuple[str, str]]:
    """Сущности факта: [(etype, key)]. Без моделей, ~0.3 мс на 400 символов.

    Голые числа не извлекаются никогда — это главный фильтр шума: в памяти
    десятки тысяч «60», «24», «0.72», а портов из них единицы.
    """
    out: list[tuple[str, str]] = []
    mask = list(text)

    def blank(a: int, b: int) -> None:
        for i in range(a, b):
            mask[i] = " "

    for m in RX_IPPORT.finditer(text):
        out.append(("ip", _enorm(m.group(0).rsplit(":", 1)[0])))
        out.append(("port", "port:" + m.group(1)))
        blank(m.start(), m.end())
    for rx, et in ((RX_IP, "ip"), (RX_WIN, "path"), (RX_UNIX, "path")):
        for m in rx.finditer(text):
            if mask[m.start()] == " " and mask[m.end() - 1] == " ":
                continue
            out.append((et, _enorm(m.group(0))))
            blank(m.start(), m.end())
    for m in RX_PORT.finditer(text):
        out.append(("port", "port:" + m.group(1)))
        blank(m.start(), m.end())
    for m in RX_QUOTED.finditer(text):
        s = m.group(1).strip()
        # одиночное слово в кавычках — имя колонки ("with_ttl"), не сущность
        if any(c in s for c in "'\"(){}[]=+<>|`\\") or " " not in s:
            continue
        if not re.match(r"^[\wА-Яа-яЁё][\wА-Яа-яЁё .:/_-]{2,59}$", s):
            continue
        out.append(("quoted", _enorm(s)))
        blank(m.start(), m.end())
    rest = "".join(mask)
    for m in RX_HEX.finditer(rest):
        out.append(("hex", _enorm(m.group(0))))
    for m in RX_CODE.finditer(rest):
        s = _enorm(m.group(0))
        if s in STOP_ENT or not re.search(r"\d", s):
            continue
        # Канон кода — скелет: буквы и цифры без -_. . Это ровно то, что FTS
        # ломает: unicode61 делит «PF-450» по дефису, и запрос «PF450» его не
        # находит. Склеиваем только коды; пути не трогаем — /remember_bulk и
        # /remember-bulk разные адреса.
        out.append(("code", re.sub(r"[-_.]", "", s)))
    for m in RX_NAME.finditer(rest):
        if m.start() < 3:            # начало строки/предложения — не имя
            continue
        out.append(("name", _enorm(m.group(0))))
    seen, res = set(), []
    for t, k in out:
        if (t, k) in seen:
            continue
        seen.add((t, k))
        res.append((t, k))
    return res


def _index_entities(con: sqlite3.Connection, fact_id: int, text: str) -> int:
    """Пересчитывает сущности факта. Вызывается при записи и из бэкфилла.

    ent_at ставится всегда, даже когда сущностей ноль: у факта «петг сушится
    при 60 градусах» их и не будет, и без отметки бэкфилл каждый запуск
    сканировал бы его заново.
    """
    con.execute("DELETE FROM fact_entity WHERE fact_id=?", (fact_id,))
    rows = [(fact_id, k, t, ENT_WEIGHT[t]) for t, k in _entities(text or "")
            if ENT_WEIGHT[t] > 0]
    if rows:
        con.executemany(
            "INSERT INTO fact_entity(fact_id,entity,etype,weight) VALUES(?,?,?,?) "
            "ON CONFLICT(fact_id,entity) DO UPDATE SET weight=MAX(weight,excluded.weight)",
            rows)
    con.execute("UPDATE facts SET ent_at=? WHERE id=?", (_now(), fact_id))
    return len(rows)


def backfill_entities(batch: int = 500, max_batches: int = 0) -> dict:
    """Идемпотентно индексирует факты с ent_at IS NULL.

    База в WAL: читатели видят старый снимок и не ждут. Одна транзакция на
    батч — рванья между сущностями и отметкой ent_at быть не может.
    """
    n = batches = 0
    left = -1
    con = _conn()
    try:
        while True:
            rows = con.execute(
                "SELECT id, text FROM facts WHERE ent_at IS NULL ORDER BY id LIMIT ?",
                (batch,)).fetchall()
            if not rows:
                break
            with _lock:
                for r in rows:
                    n += _index_entities(con, int(r["id"]), r["text"])
                con.commit()
            batches += 1
            if max_batches and batches >= max_batches:
                break
        left = con.execute("SELECT count(*) FROM facts WHERE ent_at IS NULL").fetchone()[0]
    finally:
        con.close()
    return {"indexed": n, "batches": batches, "left": left}


def _age_days(fact: dict) -> float:
    """Возраст записи в днях по `valid_from` — когда факт стал правдой.

    `created_at` — когда он попал в память; это разные вещи: перенесённый из
    старой базы факт 2020 года сегодня имеет created_at сегодняшний, и по нему
    он попадал в L1 «свежая рабочая память». Битые даты считаем свежими.
    """
    ts = fact.get("valid_from") or fact.get("created_at") or fact.get("updated_at") or ""
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0)
    except Exception:
        return 0.0


def _temporal_ts(fact: dict) -> float:
    """Свежесть записи в нормированных единицах: 1.00 новая → 0.05 самая старая.

    Возраст считается от `valid_from` (когда это стало правдой), а не от
    `updated_at`: последний сдвигается от /pin и от повторного приезда той же
    записи, то есть означает «последнее касание». Битые даты считаем новыми.

    Бакеты по 0.05, а не непрерывная функция: разница «на час свежее» не должна
    двигать выдачу. Шаг бакета = 0.15 % base = 0.12 позиции ранга.
    """
    ts = fact.get("valid_from") or fact.get("created_at") or ""
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age = max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0)
    except Exception:
        age = 0.0
    tau = TEMPORAL_TAU_BY_KIND.get(str(fact.get("kind") or ""), TEMPORAL_TAU_DEFAULT)
    s = math.exp(-age / max(1.0, float(tau)))
    bucket = min(TEMPORAL_BUCKETS - 1, int((1.0 - s) / TEMPORAL_BUCKET))
    # Округление обязательно: 1.0 - 0.05*19 = 0.050000000000000044, и тест на
    # «нижнюю границу 0.05» падал бы на float, а не на логике.
    return round(1.0 - TEMPORAL_BUCKET * bucket, 2)


def _final_score(pair: tuple[dict, float], recency_w: float | None = None,
                 days: float | None = None, chat_w: float = 1.0,
                 temporal_w: float = 0.0, max_rrf: float = 0.0) -> float:
    """RRF, взвешенный приоритетом. Вес 0.5–1.5, чтобы важное всплывало,
    но не переворачивало релевантность.

    Свежесть — множитель до 1+recency_w с экспоненциальным спадом: запись
    недельной давности получает почти полный буст, месячной — около трети.
    По умолчанию выключена (recency_w=0), включается параметром recall.

    temporal_w — надбавка внутри скобки, приоритет снаружи: свежий `chat`
    не обгонит старый `constraint`. Масштаб score не меняется (см. ниже),
    поэтому порог min_score в хуке продолжает работать как раньше.
    """
    fact, rrf = pair
    prio = fact.get("priority")
    if prio is None:
        prio = PRIORITY_DEFAULT
    weight = 0.5 + max(0, min(100, int(prio))) / 100.0
    if str(fact.get("kind", "")) == "chat" and chat_w != 1.0:
        weight *= chat_w
    w = RECENCY_W if recency_w is None else recency_w
    if w > 0:
        hl = RECENCY_DAYS if days is None else days
        weight *= 1.0 + w * math.exp(-_age_days(fact) / max(1.0, hl))
    if temporal_w > 0 and max_rrf > 0:
        # Спека требует base = rrf/max_rrf и final = w*(base + TW*ts). Умножать
        # score на 1/max_rrf нельзя: min_score=0.015 в хуке и все пороги выдачи
        # заданы в сырых единицах RRF. Поэтому надбавка переводится обратно в
        # сырые: TW*max_rrf*ts — те же 3 % от лучшего совпадения, тот же порядок.
        rrf = rrf + temporal_w * max_rrf * _temporal_ts(fact)
    return rrf * weight


def _priority_for(kind: str, pinned: bool) -> int:
    if pinned:
        return PRIORITY_MAX
    return PRIORITY_BY_KIND.get(kind, PRIORITY_DEFAULT)


def _migrate(con: sqlite3.Connection) -> None:
    """Доводит рабочую базу до текущей схемы. Идемпотентно, на каждом старте."""
    cols = {r[1] for r in con.execute("PRAGMA table_info(facts)")}
    if "priority" not in cols:
        con.execute("ALTER TABLE facts ADD COLUMN priority INTEGER NOT NULL DEFAULT 50")
        for kind, prio in PRIORITY_BY_KIND.items():
            con.execute("UPDATE facts SET priority=? WHERE kind=?", (prio, kind))
        con.commit()
        print("contextd: миграция — добавлен priority", flush=True)
    con.execute("CREATE INDEX IF NOT EXISTS ix_facts_priority ON facts(priority DESC)")
    # Окна валидности: факт не удаляется и не перезаписывается, а гаснет —
    # invalid_at ставится тому, кого вытеснило новое утверждение. Старое
    # остаётся в базе и доступно через /recall?as_of=.
    if "valid_from" not in cols:
        con.execute("ALTER TABLE facts ADD COLUMN valid_from TEXT NOT NULL DEFAULT ''")
        con.execute("ALTER TABLE facts ADD COLUMN invalid_at TEXT")
        con.execute("ALTER TABLE facts ADD COLUMN superseded_by INTEGER")
        con.execute("UPDATE facts SET valid_from=created_at WHERE valid_from=''")
        con.execute("CREATE INDEX IF NOT EXISTS ix_facts_valid ON facts(invalid_at)")
        con.commit()
        print("contextd: миграция — окна валидности (valid_from/invalid_at)", flush=True)
    con.execute("UPDATE facts SET valid_from=created_at WHERE valid_from='' OR valid_from IS NULL")
    # Срок жизни и счётчики. Колонки добавляются пустыми: проставлять 9 тысячам
    # старых фактов expires_at задним числом — значит разом погасить часть
    # памяти, которую никто не просил трогать. TTL получают только новые записи.
    if "expires_at" not in cols:
        con.execute("ALTER TABLE facts ADD COLUMN expires_at TEXT")
        con.execute("ALTER TABLE facts ADD COLUMN review_after TEXT")
        con.execute("ALTER TABLE facts ADD COLUMN duplicate_count INTEGER NOT NULL DEFAULT 0")
        con.execute("ALTER TABLE facts ADD COLUMN revision_count INTEGER NOT NULL DEFAULT 0")
        con.commit()
        print("contextd: миграция — TTL (expires_at/review_after/counters)", flush=True)
    con.execute("CREATE INDEX IF NOT EXISTS ix_facts_expires ON facts(expires_at)")
    # Сущности. ent_at — отметка «посчитано», а не NOT EXISTS по fact_entity:
    # у факта может быть ноль сущностей, и тогда NOT EXISTS навсегда оставил бы
    # его в очереди бэкфилла, заново сканируя всю базу на каждом запуске.
    cols = {r[1] for r in con.execute("PRAGMA table_info(facts)")}
    if "ent_at" not in cols:
        con.execute("ALTER TABLE facts ADD COLUMN ent_at TEXT")
        con.commit()
        print("contextd: миграция — facts.ent_at (сущности)", flush=True)
    con.execute("CREATE INDEX IF NOT EXISTS ix_facts_ent ON facts(id) WHERE ent_at IS NULL")
    con.execute("CREATE TABLE IF NOT EXISTS fact_entity(fact_id INTEGER NOT NULL, "
                "entity TEXT NOT NULL, etype TEXT NOT NULL DEFAULT '', "
                "weight REAL NOT NULL DEFAULT 1.0, PRIMARY KEY(fact_id, entity)) WITHOUT ROWID")
    con.execute("CREATE INDEX IF NOT EXISTS ix_fact_entity ON fact_entity(entity)")
    # Старый триггер висел на любом UPDATE: каждый инкремент hits и каждая
    # правка priority переписывали запись в FTS целиком. Теперь только по
    # тем колонкам, которые там действительно лежат.
    con.execute("DROP TRIGGER IF EXISTS facts_au")
    con.execute(
        "CREATE TRIGGER facts_au AFTER UPDATE OF text, topic, tags ON facts BEGIN "
        "INSERT INTO facts_fts(facts_fts, rowid, text, topic, tags) "
        "VALUES ('delete', old.id, old.text, old.topic, old.tags); "
        "INSERT INTO facts_fts(rowid, text, topic, tags) "
        "VALUES (new.id, new.text, new.topic, new.tags); END"
    )
    con.commit()
    # Задачи, висевшие в работе на момент рестарта, никто не доработает — вернуть в очередь.
    con.execute("UPDATE ingest_queue SET state='new' WHERE state='running'")
    con.commit()
    missing = con.execute(
        "SELECT count(*) FROM facts f LEFT JOIN fact_keys k ON k.fact_id=f.id "
        "WHERE k.fact_id IS NULL"
    ).fetchone()[0]
    if missing:
        rows = con.execute(
            "SELECT f.id, f.text, f.kind FROM facts f "
            "LEFT JOIN fact_keys k ON k.fact_id=f.id WHERE k.fact_id IS NULL"
        ).fetchall()
        con.executemany(
            "INSERT OR REPLACE INTO fact_keys(fact_id,nkey,kind) VALUES(?,?,?)",
            [(r["id"], _nkey(r["text"]), r["kind"]) for r in rows],
        )
        con.commit()
        print(f"contextd: миграция — ключи для {missing} фактов", flush=True)
    con.execute("UPDATE facts SET priority=? WHERE pinned=1 AND priority<?", (PRIORITY_MAX, PRIORITY_MAX))
    # Сироты векторов: /forget и /dedupe удаляли их по несуществующей колонке
    # rowid, ошибка глоталась — в базе оставались векторы удалённых фактов.
    try:
        orphan_vec = con.execute(
            "SELECT count(*) FROM fact_vec WHERE fact_id NOT IN (SELECT id FROM facts)"
        ).fetchone()[0]
        if orphan_vec:
            con.execute("DELETE FROM fact_vec WHERE fact_id NOT IN (SELECT id FROM facts)")
            con.commit()
            print(f"contextd: миграция — убрано {orphan_vec} сиротских векторов", flush=True)
    except sqlite3.Error:
        pass  # vec расширение не загрузилось — таблицы нет
    orphan = con.execute(
        "SELECT count(*) FROM fact_keys WHERE fact_id NOT IN (SELECT id FROM facts)"
    ).fetchone()[0]
    if orphan:
        con.execute("DELETE FROM fact_keys WHERE fact_id NOT IN (SELECT id FROM facts)")
        print(f"contextd: миграция — убрано {orphan} ключей от удалённых фактов", flush=True)
    try:
        orphan_ent = con.execute(
            "SELECT count(*) FROM fact_entity WHERE fact_id NOT IN (SELECT id FROM facts)"
        ).fetchone()[0]
        if orphan_ent:
            con.execute("DELETE FROM fact_entity WHERE fact_id NOT IN (SELECT id FROM facts)")
            print(f"contextd: миграция — убрано {orphan_ent} сущностей от удалённых фактов",
                  flush=True)
    except sqlite3.Error:
        pass
    con.commit()


def init_db() -> None:
    global _vec_ready, _q_ready, _vec_error
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    con = _conn()
    con.executescript(SCHEMA)
    _migrate(con)
    try:
        import sqlite_vec

        con.enable_load_extension(True)
        try:
            sqlite_vec.load(con)
        finally:
            con.enable_load_extension(False)
        con.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS fact_vec USING vec0("
            f"fact_id INTEGER PRIMARY KEY, embedding float[{EMBED_DIM}])"
        )
        _vec_ready = True
    except Exception as exc:
        _vec_error = f"{type(exc).__name__}: {exc}"
        print(f"contextd: sqlite-vec disabled ({_vec_error})", flush=True)
    con.commit()
    con.close()
    _q_ready = _ensure_qdrant()
    print(f"contextd: vectors qdrant={_q_ready} sqlite_vec={_vec_ready}", flush=True)


def _tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 3.2))


_WORD = re.compile(r"[\w\.]+", re.UNICODE)


def _shorten(text: str, limit: int) -> str:
    """Обрезает длинный факт по границе слова.

    Суть записи почти всегда в первых строках, а чанки истории чата бывают по
    600–700 символов: одна такая запись съедала половину бюджета recall и
    вытесняла остальные. Обрезка — только в выдаче, в базе текст целый.
    """
    text = text or ""
    if limit <= 0 or len(text) <= limit:
        return text
    cut = text[:limit]
    sp = cut.rfind(" ")
    if sp > int(limit * 0.6):
        cut = cut[:sp]
    return cut.rstrip(" ,.;:-—") + " …"


def _fts_match(q: str) -> str:
    """OR по словам с префиксным совпадением.

    Без `*` FTS5 различает словоформы: «сопла» не находило «сопло», и промах
    выглядел как «в памяти ничего нет». Для каждого токена берём сам токен и
    усечённую основу — обе с префиксом, FTS5 добирает падежи и окончания.
    """
    terms: list[str] = []
    for t in _WORD.findall(q)[:12]:
        esc = t.replace('"', '""')
        terms.append(f'"{esc}"*')
        if len(t) >= 6:
            terms.append(f'"{t[:-2].replace(chr(34), chr(34) * 2)}"*')
        elif len(t) == 5:
            terms.append(f'"{t[:-1].replace(chr(34), chr(34) * 2)}"*')
    return " OR ".join(terms)


async def _embed(text: str):
    if not EMBED_URL:
        return None
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            r = await client.post(EMBED_URL, json={"model": EMBED_MODEL, "input": text})
            r.raise_for_status()
            return r.json()["data"][0]["embedding"]
    except Exception as exc:
        _bump("embed_fail")
        print(f"contextd: embed failed ({type(exc).__name__}: {exc})", flush=True)
        return None


EMBED_MANY = int(os.environ.get("CONTEXTD_EMBED_MANY", "16"))


async def _embed_many(texts: list[str]) -> list:
    """Пачка текстов одним запросом. bge-m3 считает каждый текст независимо,
    вектор побитово тот же, что у _embed (проверено: cos=1.00000), но без
    TCP/JSON на каждый чанк: 0,374 -> 0,300 с на текст при пачке 16."""
    out: list = [None] * len(texts)
    if not EMBED_URL or not texts:
        return out
    for start in range(0, len(texts), EMBED_MANY):
        part = texts[start:start + EMBED_MANY]
        async with httpx.AsyncClient(timeout=180) as client:
            r = await client.post(EMBED_URL, json={"model": EMBED_MODEL, "input": part})
            r.raise_for_status()
            data = r.json().get("data") or []
        for pos, row in enumerate(data):
            idx = int(row.get("index", pos))
            if 0 <= idx < len(part):
                out[start + idx] = row.get("embedding")
    return out


def _payload(fact: dict) -> dict:
    return {
        "text": fact.get("text", ""),
        "topic": fact.get("topic", ""),
        "kind": fact.get("kind", ""),
        "tags": fact.get("tags", ""),
        "pinned": bool(fact.get("pinned", 0)),
    }


async def _rerank_scores(q: str, docs: list[str]) -> list[float] | None:
    """Кросс-энкодер bge-reranker-v2-m3 на GPU (llama.cpp Vulkan, порт 8083).

    Возвращает score в порядке docs либо None — тогда порядок RRF остаётся.
    Падение реранкера не должно ломать recall.
    """
    if not RERANK_URL or not docs:
        return None
    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            r = await client.post(RERANK_URL, json={"query": q, "documents": docs})
            r.raise_for_status()
            res = r.json().get("results") or []
        scores = [0.0] * len(docs)
        for item in res:
            idx = int(item.get("index", -1))
            if 0 <= idx < len(scores):
                scores[idx] = float(item.get("relevance_score", item.get("score", 0.0)))
        return scores
    except Exception as exc:
        print(f"contextd: rerank failed ({exc})", flush=True)
        return None


Q_BUF: list = []
Q_DEFER = False


def _q_put(points: list) -> None:
    with httpx.Client(timeout=30) as c:
        c.put(
            f"{QDRANT_URL}/collections/{QCOLL}/points?wait=true",
            json={"points": points},
        ).raise_for_status()


def _q_flush() -> None:
    """Слить накопленные точки одним PUT. Если пачка не прошла — по одной,
    чтобы ни один вектор не потерялся молча."""
    global Q_BUF
    if not Q_BUF:
        return
    points, Q_BUF = Q_BUF, []
    try:
        _q_put(points)
    except Exception as exc:
        print(f"contextd: qdrant batch failed ({exc}), по одной", flush=True)
        for pt in points:
            try:
                _q_put([pt])
            except Exception as exc2:
                print(f"contextd: qdrant upsert failed ({exc2})", flush=True)


def _q_upsert(fid: int, vec: list[float], payload: dict) -> None:
    pt = {"id": int(fid), "vector": vec, "payload": payload}
    if Q_DEFER:
        Q_BUF.append(pt)
        return
    try:
        _q_put([pt])
    except Exception as exc:
        print(f"contextd: qdrant upsert failed ({exc})", flush=True)


def _q_delete(fid: int) -> None:
    if not _q_ready:
        return
    try:
        with httpx.Client(timeout=10) as c:
            c.post(
                f"{QDRANT_URL}/collections/{QCOLL}/points/delete?wait=true",
                json={"points": [int(fid)]},
            ).raise_for_status()
    except Exception as exc:
        print(f"contextd: qdrant delete failed ({exc})", flush=True)


def _q_search(vec: list[float], k: int) -> list[tuple[int, float]]:
    if not _q_ready:
        return []
    try:
        with httpx.Client(timeout=10) as c:
            r = c.post(
                f"{QDRANT_URL}/collections/{QCOLL}/points/search",
                json={"vector": vec, "limit": k, "with_payload": False},
            )
            r.raise_for_status()
            return [(int(p["id"]), float(p["score"])) for p in r.json().get("result", [])]
    except Exception as exc:
        print(f"contextd: qdrant search failed ({exc})", flush=True)
        return []


def _store_vector(fid: int, vec: list[float], payload: dict | None = None) -> None:
    if _q_ready:
        _q_upsert(fid, vec, payload or {})
        return
    if not _vec_ready:
        _bump("vec_skipped")
        return
    con = _conn()
    try:
        with _lock:
            con.execute("DELETE FROM fact_vec WHERE fact_id=?", (fid,))
            con.execute(
                "INSERT INTO fact_vec(fact_id, embedding) VALUES(?,?)",
                (fid, struct.pack(f"{len(vec)}f", *vec)),
            )
            con.commit()
    except Exception as exc:
        print(f"contextd: vector upsert failed ({exc})", flush=True)
    finally:
        con.close()


def require_token(request: Request) -> None:
    if not TOKEN:
        return
    supplied = request.headers.get("x-context-token", "")
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        supplied = auth[7:].strip()
    if supplied != TOKEN:
        raise HTTPException(status_code=401, detail="invalid or missing token")


class RememberIn(BaseModel):
    text: str = Field(min_length=1)
    topic: str = "general"
    kind: str = "fact"
    tags: str = ""
    source: str = "manual"
    pinned: bool = False
    priority: int | None = None
    embed: bool = True  # False — только FTS, без вектора (следы хода)
    ttl_days: int | None = None      # переопределить срок жизни
    expires_at: str = ""             # явная дата протухания (ISO)
    review_after: str = ""           # явная дата ревью (ISO)


class BulkIn(BaseModel):
    items: list[RememberIn]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    global _wake
    _wake = asyncio.Event()
    task = asyncio.create_task(_queue_worker())
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(title="contextd", version="0.2.0", lifespan=lifespan)


async def _remember_one(item: RememberIn, strict: bool = True, sha: str = "",
                        embed: bool = True, pre_vec: list | None = None) -> dict:
    text = " ".join(item.text.split())
    if not text:
        raise HTTPException(status_code=400, detail="empty text")
    topic = (item.topic or "general").strip() or "general"
    kind = (item.kind or "fact").strip() or "fact"
    tags = " ".join((item.tags or "").split())
    prio = _priority_for(kind, item.pinned)
    if item.priority is not None:
        prio = max(PRIORITY_MIN, min(PRIORITY_MAX, int(item.priority)))

    # strict=False — для следов хода: обрывок мысли и короткий вывод тула
    # для них норма, а не брак.
    if strict:
        why = _garbage(text, kind)
        if why:
            return {"id": None, "action": "skipped", "reason": why}

    ts = _now()
    # Срок жизни и дата ревью: явное значение > kind > ничего. Старые факты
    # при миграции не трогаем — expires_at остаётся NULL, и они живут как жили.
    expires_at = (item.expires_at or "").strip()
    if not expires_at:
        ttl = item.ttl_days if item.ttl_days is not None else TTL_DAYS_BY_KIND.get(kind)
        if ttl and int(ttl) > 0:
            expires_at = _iso_plus(ts, int(ttl))
    review_after = (item.review_after or "").strip()
    if not review_after:
        rdays = _review_days_for(kind)
        if rdays:
            review_after = _iso_plus(ts, rdays)
    nk = _nkey(text)
    con = _conn()
    fid = None
    action = "inserted"
    stored_text = text
    try:
        # 0. точный повтор по содержимому (sha256): один и тот же файл, команда,
        # кусок рассуждения может прийти из разных сессий.
        if sha:
            hit = con.execute("SELECT fact_id FROM fact_hash WHERE sha=?", (sha,)).fetchone()
            if hit:
                return {"id": hit["fact_id"], "action": "sha-duplicate"}
        with _lock:
            # 1. тот же факт в другой обёртке («U:», «>», пробелы, [ran tool: …])
            hit = con.execute("SELECT fact_id FROM fact_keys WHERE nkey=?", (nk,)).fetchone()
            if hit:
                fid = hit["fact_id"]
                con.execute(
                    "UPDATE facts SET updated_at=?, "
                    "tags=CASE WHEN tags='' THEN ? ELSE tags END, "
                    "pinned=max(pinned,?), priority=max(priority,?), "
                    "duplicate_count=duplicate_count+1, "
                    "expires_at=COALESCE(NULLIF(?,''), expires_at), "
                    "review_after=COALESCE(NULLIF(?,''), review_after) WHERE id=?",
                    (ts, tags, 1 if item.pinned else 0, prio, expires_at, review_after, fid),
                )
                con.commit()
                if sha:
                    con.execute(
                        "INSERT OR IGNORE INTO fact_hash(sha,fact_id,kind,created_at) VALUES(?,?,?,?)",
                        (sha, fid, kind, ts),
                    )
                    con.commit()
                return {"id": fid, "action": "duplicate"}

            # 2. почти-дубль. Разбор до записи, потому что от смысла зависит,
            #    слить это в старую строку или погасить её. «Тот же факт другими
            #    словами» (один текст — надмножество другого) сливаем. Другое
            #    утверждение в той же теме (изменилось число, адрес, вывод) —
            #    не дубль, а новая версия: старую гасим, новую пишем отдельно.
            old = _near_dup(con, text, kind) if kind in NEAR_DUP_KINDS else None
            supersede: int | None = None
            if old is not None:
                old_id, old_text, old_tags = old["id"], old["text"], old["tags"]
                # «Тот же факт, дописанный хвостом»: основы слов короткого
                # текста целиком входят в длинный. Сравниваем МНОЖЕСТВА основ,
                # а не sha-ключи: _nkey — хеш, подстрокой он не проверяется.
                a_st, b_st = _stems(old_text), _stems(text)
                small, big = (a_st, b_st) if len(a_st) <= len(b_st) else (b_st, a_st)
                # Числа _stems теряет (KCAS-1200M и KCAS-450M дают одну основу),
                # поэтому сверяем их отдельно: «6 записей» и «16 записей» — это
                # разные утверждения, а не дописанный хвост. Иначе новая версия
                # молча склеится со старой и её содержимое пропадёт.
                n_old = sorted(re.findall(r"\d+", old_text or ""))
                n_new = sorted(re.findall(r"\d+", text))
                if small and small <= big and n_old == n_new:
                    merged_tags = " ".join(dict.fromkeys((old_tags + " " + tags).split()))
                    keep = text if len(text) > len(old_text) else old_text
                    con.execute(
                        "UPDATE facts SET text=?, tags=?, updated_at=?, "
                        "pinned=max(pinned,?), priority=max(priority,?), "
                        "duplicate_count=duplicate_count+1 WHERE id=?",
                        (keep, merged_tags, ts, 1 if item.pinned else 0, prio, old_id),
                    )
                    con.execute(
                        "INSERT OR REPLACE INTO fact_keys(fact_id,nkey,kind) VALUES(?,?,?)",
                        (old_id, _nkey(keep), kind),
                    )
                    con.commit()
                    fid, action, stored_text = old_id, "merged", keep
                    _index_entities(con, old_id, keep)
                elif (old["topic"] or "") == topic and kind in SUPERSEDE_KINDS:
                    supersede = old_id

            if fid is None:
                cur = con.execute(
                    "INSERT INTO facts(topic,kind,text,tags,source,pinned,priority,"
                    "created_at,updated_at,valid_from,expires_at,review_after) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?) "
                    "ON CONFLICT(topic,kind,text) DO UPDATE SET "
                    "tags=excluded.tags, source=excluded.source, "
                    "pinned=max(facts.pinned, excluded.pinned), "
                    "priority=max(facts.priority, excluded.priority), "
                    "updated_at=excluded.updated_at, "
                    "expires_at=COALESCE(excluded.expires_at, facts.expires_at), "
                    "review_after=COALESCE(excluded.review_after, facts.review_after) "
                    "RETURNING id, (created_at = ?) AS created",
                    (topic, kind, text, tags, item.source, 1 if item.pinned else 0,
                     prio, ts, ts, ts, expires_at or None, review_after or None, ts),
                )
                row = cur.fetchone()
                fid = row["id"]
                action = "inserted" if row["created"] else "updated"
                con.execute(
                    "INSERT OR REPLACE INTO fact_keys(fact_id,nkey,kind) VALUES(?,?,?)",
                    (fid, nk, kind),
                )
                _index_entities(con, fid, text)
                con.commit()
                if supersede is not None:
                    prev = con.execute(
                        "SELECT revision_count FROM facts WHERE id=?", (supersede,)
                    ).fetchone()
                    con.execute(
                        "UPDATE facts SET invalid_at=?, superseded_by=? "
                        "WHERE id=? AND invalid_at IS NULL",
                        (ts, fid, supersede),
                    )
                    # revision_count растёт у новой версии: 0 — исходное
                    # утверждение, 1 — первая правка, 2 — вторая. По нему
                    # видно, сколько раз факт переписывали, не открывая историю.
                    con.execute(
                        "UPDATE facts SET revision_count=? WHERE id=?",
                        ((prev["revision_count"] if prev else 0) + 1, fid),
                    )
                    con.commit()
                    action = "superseded"
        if sha and fid:
            con.execute(
                "INSERT OR IGNORE INTO fact_hash(sha,fact_id,kind,created_at) VALUES(?,?,?,?)",
                (sha, fid, kind, ts),
            )
            con.commit()
    finally:
        con.close()

    if embed:
        vec = pre_vec if (pre_vec is not None and stored_text == text) else await _embed(stored_text)
        if vec is not None:
            _store_vector(
                fid,
                vec,
                {"text": stored_text, "topic": topic, "kind": kind, "tags": tags,
                 "pinned": bool(item.pinned)},
            )
    return {"id": fid, "action": action, "priority": prio}


def _near_dup(con: sqlite3.Connection, text: str, kind: str,
              threshold: float = 0.9) -> sqlite3.Row | None:
    """Самый похожий факт того же kind выше порога. Кандидаты — через FTS.

    Числа из сравнения исключены: «порог 0.72» и «порог 0.85» — это одна и та
    же фраза с новым значением, и по основам слов она совпадает на 1.0. Если
    оставить числа в жаккаре, две — единственные — различающиеся основы дают
    0.75 и порог никогда не берётся: вытеснение старой версии не срабатывает
    там, где задумано. Сверка самих чисел идёт отдельно, в _remember_one.
    """
    def _nostr(st: set[str]) -> set[str]:
        return {s for s in st if not any(ch.isdigit() for ch in s)}

    stems = _nostr(_stems(text))
    if len(stems) < 5:
        return None
    query = " OR ".join(f'"{s}"*' for s in sorted(stems)[:12])
    try:
        rows = con.execute(
            "SELECT f.id, f.text, f.tags, f.topic FROM facts_fts "
            "JOIN facts f ON f.id = facts_fts.rowid "
            "WHERE facts_fts MATCH ? AND f.kind = ? AND f.text <> ? AND f.invalid_at IS NULL "
            "ORDER BY rank LIMIT 8",
            (query, kind, text),
        ).fetchall()
    except sqlite3.Error:
        return None
    best, best_score = None, threshold
    for r in rows:
        score = _jaccard(stems, _nostr(_stems(r["text"])))
        if score >= best_score:
            best, best_score = r, score
    return best


@app.get("/health")
async def health():
    con = _conn()
    try:
        facts = con.execute("SELECT COUNT(*) c FROM facts").fetchone()["c"]
        pinned = con.execute("SELECT COUNT(*) c FROM facts WHERE pinned=1").fetchone()["c"]
        # Протухшее и просроченное ревью — два разных счётчика: первое уже не
        # выдаётся, второе ещё выдаётся, но просит внимания. Смешивать их нельзя,
        # иначе «память гниёт» не отличить от «память работает».
        now_iso = _now()
        expired = con.execute(
            "SELECT COUNT(*) c FROM facts "
            "WHERE expires_at IS NOT NULL AND expires_at<>'' AND expires_at <= ?",
            (now_iso,),
        ).fetchone()["c"]
        due_review = con.execute(
            "SELECT COUNT(*) c FROM facts WHERE review_after IS NOT NULL AND review_after<>'' "
            "AND review_after <= ? AND invalid_at IS NULL",
            (now_iso,),
        ).fetchone()["c"]
        with_ttl = con.execute(
            "SELECT COUNT(*) c FROM facts WHERE expires_at IS NOT NULL AND expires_at<>''"
        ).fetchone()["c"]
        # Сущности: сколько строк и сколько фактов ещё не индексировано.
        # entities_pending > 0 после деплоя — норма до первого бэкфилла.
        try:
            ent_rows = con.execute("SELECT COUNT(*) c FROM fact_entity").fetchone()["c"]
            entities_pending = con.execute(
                "SELECT COUNT(*) c FROM facts WHERE ent_at IS NULL").fetchone()["c"]
        except sqlite3.Error:
            ent_rows = entities_pending = None
    finally:
        con.close()
    qpoints = None
    if _q_ready:
        try:
            with httpx.Client(timeout=5) as c:
                r = c.get(f"{QDRANT_URL}/collections/{QCOLL}")
                qpoints = r.json().get("result", {}).get("points_count")
        except Exception:
            qpoints = None
    vec_rows = vec_orphans = None
    if _vec_ready:
        con = _conn()
        try:
            vec_rows = con.execute("SELECT count(*) c FROM fact_vec").fetchone()["c"]
            vec_orphans = con.execute(
                "SELECT count(*) c FROM fact_vec WHERE fact_id NOT IN (SELECT id FROM facts)"
            ).fetchone()["c"]
        except sqlite3.Error:
            pass
        finally:
            con.close()
    return {
        "ok": True,
        "facts": facts,
        "pinned": pinned,
        "expired": expired,
        "due_review": due_review,
        "with_ttl": with_ttl,
        "entities": ent_rows,
        "entities_pending": entities_pending,
        "vectors": bool(EMBED_URL and (_q_ready or _vec_ready)),
        "qdrant": _q_ready,
        "qdrant_points": qpoints,
        "sqlite_vec": _vec_ready,
        "vec_error": _vec_error,
        "vec_rows": vec_rows,
        "vec_orphans": vec_orphans,
        "metrics": dict(_metrics),
        "db": DB_PATH,
    }


@app.post("/remember", dependencies=[Depends(require_token)])
async def remember(item: RememberIn):
    res = await _remember_one(item)
    return {"ok": True, **res}


@app.post("/remember_bulk", dependencies=[Depends(require_token)])
async def remember_bulk(body: BulkIn):
    out = []
    for item in body.items:
        out.append(await _remember_one(item))
    return {"ok": True, "count": len(out), "items": out}


# --- приём в очередь (/ingest) --------------------------------------------------
# Хук агента не должен ждать эмбеддинг: /ingest только пишет пачку в очередь и
# отвечает за миллисекунды, а тяжёлое (эмбеддинг, поиск дублей) тянет воркер
# внутри того же процесса. Очередь переживает рестарт: незавершённые задачи
# возвращаются в 'new' в _migrate(), порядок — по prio (важное раньше).

PAYLOAD_KEYS = ("text", "topic", "kind", "tags", "source", "pinned", "priority",
                "embed")


class IngestItem(BaseModel):
    text: str = Field(min_length=1)
    topic: str = "general"
    kind: str = "chat"
    tags: str = ""
    source: str = "chat-index"
    sha: str = ""
    priority: int | None = None
    embed: bool = True


class IngestIn(BaseModel):
    items: list[IngestItem]


Q_BATCH = int(os.environ.get("CONTEXTD_Q_BATCH", "16"))


def _claim(n: int) -> list:
    con = _conn()
    try:
        with _lock:
            rows = con.execute(
                "SELECT id, payload FROM ingest_queue WHERE state='new' "
                "ORDER BY prio DESC, id LIMIT ?", (n,)
            ).fetchall()
            if not rows:
                return []
            con.executemany(
                "UPDATE ingest_queue SET state='running', started_at=?, tries=tries+1 WHERE id=?",
                [(_now(), r["id"]) for r in rows],
            )
            con.commit()
        return [(r["id"], json.loads(r["payload"])) for r in rows]
    finally:
        con.close()


def _tries(qid: int) -> int:
    con = _conn()
    try:
        row = con.execute("SELECT tries FROM ingest_queue WHERE id=?", (qid,)).fetchone()
        return int(row["tries"]) if row else 0
    finally:
        con.close()


def _queue_mark(qid: int, state: str, err: str = "") -> None:
    con = _conn()
    try:
        with _lock:
            con.execute("UPDATE ingest_queue SET state=?, err=?, finished_at=? WHERE id=?",
                        (state, err, _now(), qid))
            con.commit()
    except Exception as exc:
        print(f"contextd: queue mark failed ({exc})", flush=True)
    finally:
        con.close()


async def _queue_worker() -> None:
    global Q_DEFER
    print("contextd: ingest worker up", flush=True)
    while True:
        try:
            batch = _claim(Q_BATCH)
        except Exception as exc:
            print(f"contextd: queue claim failed ({exc})", flush=True)
            await asyncio.sleep(2)
            continue
        if not batch:
            try:
                await asyncio.wait_for(_wake.wait(), timeout=2.0)
            except Exception:
                pass
            _wake.clear()
            continue
        texts = [" ".join(item.get("text", "").split())
                 if item.get("embed", True) else "" for _, item in batch]
        vecs: list = [None] * len(batch)
        need = [i for i, t in enumerate(texts) if t]
        if need:
            try:
                got = await _embed_many([texts[i] for i in need])
                for pos, i in enumerate(need):
                    vecs[i] = got[pos]
            except Exception as exc:
                print(f"contextd: batch embed failed ({exc}), по одной", flush=True)
        Q_DEFER = True
        try:
            for pos, (qid, item) in enumerate(batch):
                try:
                    args = {k: item[k] for k in PAYLOAD_KEYS if k in item}
                    await _remember_one(
                        RememberIn(**args),
                        strict=item.get("kind") not in TRACE_KINDS and item.get("kind") != "chat",
                        sha=item.get("sha") or "",
                        embed=bool(item.get("embed", True)),
                        pre_vec=vecs[pos],
                    )
                    _queue_mark(qid, "done")
                except Exception as exc:
                    print(f"contextd: ingest failed ({exc})", flush=True)
                    _queue_mark(qid, "error" if _tries(qid) >= 3 else "new",
                                f"{type(exc).__name__}: {exc}"[:400])
        finally:
            Q_DEFER = False
            _q_flush()


@app.post("/ingest", dependencies=[Depends(require_token)])
async def ingest(body: IngestIn):
    """Принять пачку и поставить в очередь. Тело — только запись в SQLite."""
    ts = _now()
    rows = []
    for it in body.items:
        text = " ".join(it.text.split())
        if not text:
            continue
        prio = it.priority if it.priority is not None else _priority_for(it.kind, False)
        prio = max(PRIORITY_MIN, min(PRIORITY_MAX, int(prio)))
        rows.append((json.dumps(
            {"text": text, "topic": it.topic, "kind": it.kind, "tags": it.tags,
             "source": it.source, "sha": it.sha, "priority": prio,
             "embed": bool(it.embed)},
            ensure_ascii=False), prio, ts))
    con = _conn()
    try:
        with _lock:
            con.executemany("INSERT INTO ingest_queue(payload,prio,created_at) VALUES(?,?,?)", rows)
            con.commit()
            depth = con.execute(
                "SELECT COUNT(*) c FROM ingest_queue WHERE state IN ('new','running')"
            ).fetchone()["c"]
    finally:
        con.close()
    _wake.set()
    return {"ok": True, "queued": len(rows), "depth": depth}


@app.get("/ingest/stats", dependencies=[Depends(require_token)])
async def ingest_stats():
    con = _conn()
    try:
        queue = {r["state"]: r["c"] for r in con.execute(
            "SELECT state, COUNT(*) c FROM ingest_queue GROUP BY state")}
        depth = con.execute(
            "SELECT COUNT(*) c FROM ingest_queue WHERE state IN ('new','running')"
        ).fetchone()["c"]
        kinds = {r["kind"]: r["c"] for r in con.execute(
            "SELECT kind, COUNT(*) c FROM facts GROUP BY kind ORDER BY c DESC")}
        bad = con.execute(
            "SELECT id, err FROM ingest_queue WHERE state='error' ORDER BY id DESC LIMIT 5"
        ).fetchall()
    finally:
        con.close()
    return {"ok": True, "queue": queue, "depth": depth, "facts_by_kind": kinds,
            "last_errors": [dict(r) for r in bad]}


@app.post("/reindex", dependencies=[Depends(require_token)])
async def reindex(limit: int = Query(100000, ge=1, le=1000000)):
    con = _conn()
    try:
        # Повторный /reindex раньше переэмбеддил всю базу с нуля (0,3 с на
        # факт). Теперь при sqlite-vec берём только то, у чего вектора нет.
        missing_only = _vec_ready and not _q_ready
        sql = ("SELECT * FROM facts WHERE id NOT IN (SELECT fact_id FROM fact_vec) "
               "ORDER BY id LIMIT ?" if missing_only
               else "SELECT * FROM facts ORDER BY id LIMIT ?")
        rows = [dict(r) for r in con.execute(sql, (limit,))]
    finally:
        con.close()
    done = 0
    for fact in rows:
        vec = await _embed(fact["text"])
        if vec is None:
            continue
        _store_vector(fact["id"], vec, _payload(fact))
        done += 1
    return {"ok": True, "indexed": done, "total": len(rows), "backend": "qdrant" if _q_ready else "sqlite-vec"}


@app.post("/entity_backfill", dependencies=[Depends(require_token)])
def entity_backfill(batch: int = Query(500, ge=50, le=5000),
                    max_batches: int = Query(0, ge=0, le=10000)):
    """Индексирует сущности у фактов, где их ещё не считали (ent_at IS NULL).

    Идемпотентно: повторный вызов на свежей базе вернёт indexed=0, left=0.
    """
    return backfill_entities(batch=batch, max_batches=max_batches)


def _valid_now(fact, as_of: str = "", include_superseded: bool = False,
               include_expired: bool = False, now: str = "") -> bool:
    """Действует ли факт: сейчас, на дату as_of, или вообще когда-либо."""
    if include_superseded:
        return True
    # fact приходит и Row, и dict — обращение к отсутствующей колонке бросает
    # разные исключения, поэтому ловим оба.
    try:
        exp = fact["expires_at"]
    except (IndexError, KeyError):
        exp = None
    if exp and not include_expired and exp <= (now or _now()):
        return False
    vf = fact["valid_from"] or ""
    inv = fact["invalid_at"]
    if not as_of:
        return not inv
    if vf and vf > as_of:
        return False
    return (not inv) or inv > as_of


def _ent_channel(con: sqlite3.Connection, q: str, limit: int, skip_f: str,
                 valid_f: str, exp_f: str, vpar: tuple, epar: tuple,
                 max_df: int = ENT_MAX_DF) -> tuple[dict[int, float], int]:
    """Сущности запроса → {fact_id: суммарный вес}; возвращает (хиты, ключей).

    Это третий канал рядом с FTS и вектором. Нужен ровно для того, что FTS
    ломает: unicode61 делит «PF-450» по дефису, и запрос «PF450» его не находит,
    а _stems режет основу до 4 символов и на кодах не спасает.
    """
    keys = [k for t, k in _entities(q) if ENT_WEIGHT.get(t, 0) > 0][:8]
    if not keys:
        return {}, 0
    ph = ",".join("?" * len(keys))
    # Хаб-фильтр: сущность, встречающаяся в >1% базы, не различает факты.
    df = dict(con.execute(
        f"SELECT entity, COUNT(*) FROM fact_entity WHERE entity IN ({ph}) GROUP BY entity",
        keys).fetchall())
    keys = [k for k in keys if df.get(k, 0) <= max_df]
    if not keys:
        return {}, 0
    ph = ",".join("?" * len(keys))
    cur = con.execute(
        "SELECT fe.fact_id, SUM(fe.weight) AS w FROM fact_entity fe "
        "JOIN facts f ON f.id=fe.fact_id "
        f"WHERE fe.entity IN ({ph}) AND fe.weight > 0" + skip_f + valid_f + exp_f +
        " GROUP BY fe.fact_id ORDER BY w DESC, f.updated_at DESC LIMIT ?",
        (*keys, *vpar, *epar, limit * 3),
    )
    return {int(r["fact_id"]): float(r["w"]) for r in cur}, len(keys)


async def _recall_run(
    q: str = "",
    limit: int = 8,
    budget: int = DEFAULT_BUDGET,
    max_chars: int = 250,
    per_topic: int = 2,
    dedup: bool = True,
    fts_w: float = FTS_W,
    vec_w: float = VEC_W,
    ent_w: float = ENT_W,
    temporal_w: float = TEMPORAL_W,
    recency_w: float = RECENCY_W,
    recency_days: float = RECENCY_DAYS,
    rerank: bool = False,
    rerank_n: int = 12,
    chat_w: float = CHAT_W,
    traces: bool = False,
    as_of: str = "",
    include_superseded: bool = False,
    include_expired: bool = False,
    track_hits: bool = True,
    layered: bool = LAYER_MODE_DEFAULT,
) -> dict:
    """Гибридный поиск: FTS (OR по словам) + вектор, RRF с весом priority.

    Выдача укладывается в бюджет тремя ограничителями, потому что режет её не
    матч, а размер записей: чанки истории чата по 600–700 символов съедали
    половину бюджета одной строкой и вытесняли остальные.
      max_chars  — обрезка длинного текста по границе слова (база не меняется);
      per_topic  — не больше N записей одной темы, иначе весь бюджет уходит
                   в десяток кусков одного и того же разговора;
      dedup      — почти одинаковые записи (Jaccard основ ≥0.72) отбрасываются.
    Ограничения мягкие: если с ними не набралось limit, второй проход добирает
    остаток без лимита на тему.

    Дефолты 250/2 — не на глаз: сетка 4×3 на 12 запросах с проверкой попадания
    нужного факта дала 12/12 при 250 и 11/12 при 400 и 600; per_topic 2 и 3
    равны по покрытию, у 2 разнообразие тем выше (3.2 против 3.0 на выдаче).

    Тело вынесено из эндпоинта: recall_hook и скрипты зовут его напрямую, а у
    эндпоинта дефолты — объекты Query, и в арифметике они дают TypeError.
    """

    merged: dict[int, list] = {}
    show_traces = bool(traces or TRACES_IN_RECALL)
    skip_f = "" if show_traces else " AND f.kind NOT IN ('reasoning','tool','trace')"
    skip_b = "" if show_traces else " AND kind NOT IN ('reasoning','tool','trace')"
    # Окна валидности. По умолчанию видно только действующее: погашенный факт
    # (Q_BATCH=6, старый адрес, обратное решение) в выдачу не идёт, но и не
    # теряется — as_of показывает состояние на дату, include_superseded всю историю.
    as_of = (as_of or "").strip()
    vpar_f: tuple = ()
    vpar_b: tuple = ()
    if include_superseded:
        valid_f = valid_b = ""
    elif as_of:
        valid_f = " AND f.valid_from <= ? AND (f.invalid_at IS NULL OR f.invalid_at > ?)"
        valid_b = " AND valid_from <= ? AND (invalid_at IS NULL OR invalid_at > ?)"
        vpar_f = vpar_b = (as_of, as_of)
    else:
        valid_f = " AND f.invalid_at IS NULL"
        valid_b = " AND invalid_at IS NULL"
    # Протухшее не отдаётся по умолчанию. TTL — обещание «через N дней этого
    # не будет в контексте»; если фильтра нет, TTL превращается в декорацию.
    # Пустая строка трактуется как «бессрочно»: COALESCE в INSERT её не пишет,
    # но унаследованные данные могли прийти откуда угодно.
    now = _now()
    if include_expired:
        exp_f = exp_b = ""
        epar_f: tuple = ()
        epar_b: tuple = ()
    else:
        exp_f = " AND (f.expires_at IS NULL OR f.expires_at='' OR f.expires_at > ?)"
        exp_b = " AND (expires_at IS NULL OR expires_at='' OR expires_at > ?)"
        epar_f = epar_b = (now,)
    fts_hits = vec_hits = 0
    ent_map: dict[int, float] = {}
    con = _conn()
    try:
        match = _fts_match(q)
        if match:
            cur = con.execute(
                "SELECT f.*, bm25(facts_fts) AS score FROM facts_fts "
                "JOIN facts f ON f.id=facts_fts.rowid "
                "WHERE facts_fts MATCH ?" + skip_f + valid_f + exp_f + " ORDER BY score LIMIT ?",
                (match, *vpar_f, *epar_f, max(limit * 3, POOL_MIN)),
            )
        else:
            cur = con.execute(
                "SELECT * FROM facts WHERE 1=1" + skip_b + valid_b + exp_b +
                " ORDER BY pinned DESC, updated_at DESC LIMIT ?",
                (*vpar_b, *epar_b, max(limit * 3, POOL_MIN)),
            )
        for rank, r in enumerate(cur):
            merged[r["id"]] = [dict(r), fts_w / (60 + rank)]
        fts_hits = len(merged)
    finally:
        con.close()

    if q.strip():
        vec = await _embed(q)
        if vec is not None:
            hits = _q_search(vec, max(limit * 2, POOL_MIN)) if _q_ready else []
            if not hits and _vec_ready:
                con = _conn()
                try:
                    cur = con.execute(
                        "SELECT fact_id, distance FROM fact_vec "
                        "WHERE embedding MATCH ? AND k = ? ORDER BY distance",
                        (struct.pack(f"{len(vec)}f", *vec), max(limit * 2, POOL_MIN)),
                    )
                    hits = [(int(r["fact_id"]), 1.0 - float(r["distance"])) for r in cur]
                except Exception as exc:
                    print(f"contextd: vector search failed ({exc})", flush=True)
                finally:
                    con.close()
            vec_hits = len(hits)
            for rank, (fid, _score) in enumerate(hits):
                if fid in merged:
                    merged[fid][1] += vec_w / (60 + rank)
                else:
                    con = _conn()
                    try:
                        fr = con.execute("SELECT * FROM facts WHERE id=?", (fid,)).fetchone()
                        if fr and (show_traces or fr["kind"] not in TRACE_KINDS) \
                                and _valid_now(fr, as_of, include_superseded,
                                               include_expired, now):
                            merged[fid] = [dict(fr), vec_w / (60 + rank)]
                    finally:
                        con.close()

    # Третий канал: сущности запроса (коды моделей, адреса, пути, порты).
    # Вливается тем же RRF, поэтому порядок не переворачивает — только
    # добавляет факт, который лексика и вектор не нашли («PF450» ↔ «PF-450»).
    if q.strip() and ent_w > 0:
        con = _conn()
        try:
            ent_map, _ent_keys = _ent_channel(con, q, limit, skip_f, valid_f, exp_f,
                                              vpar_f, epar_f)
            for rank, (fid, _w) in enumerate(ent_map.items()):
                if fid in merged:
                    merged[fid][1] += ent_w / (60 + rank)
                else:
                    fr = con.execute("SELECT * FROM facts WHERE id=?", (fid,)).fetchone()
                    if fr:
                        merged[fid] = [dict(fr), ent_w / (60 + rank)]
        finally:
            con.close()

    max_rrf = max((rrf for _, rrf in merged.values()), default=0.0)

    def _score(pair):
        return _final_score(pair, recency_w=recency_w, days=recency_days,
                            chat_w=chat_w, temporal_w=temporal_w,
                            max_rrf=max_rrf)

    ordered = sorted(merged.values(), key=lambda x: -_score(x))

    if rerank and q.strip() and len(ordered) > 1:
        head = ordered[:max(2, rerank_n)]
        scores = await _rerank_scores(q, [f["text"] or "" for f, _ in head])
        if scores:
            order = sorted(range(len(head)), key=lambda i: -scores[i])
            ordered = [head[i] for i in order] + ordered[len(head):]
    # --- слои: роль записи в ответе, а не возрастная корзина -------------------
    # Бюджет 800 делится 270/330/140/60. Смысл в том, что cluster `chat` — это
    # 25 % базы, и без кэпа он вытесняет правила и рабочую память просто потому,
    # что его больше. Невыбранный остаток течёт вниз: у кого нет кандидатов, тот
    # отдаёт свой кэп следующему.
    fresh_days = float(recency_days)

    def _classify(fact) -> str:
        exp = fact.get("expires_at") or ""
        if include_expired and exp and exp <= now:
            return "L3"
        ra = fact.get("review_after") or ""
        vf = fact.get("valid_from") or ""
        # Просроченная ревизия — тоже L3, но только когда L3 вообще доступен:
        # без include_expired протухшее скрыто, и его квота (60 токенов) должна
        # уйти в L1, а не сгорать на записях, которых в ответе не будет.
        if include_expired and ra and vf:
            # Ревизия просрочена на весь свой интервал: (ra - vf) уже прошёл.
            try:
                d_ra = datetime.fromisoformat(str(ra).replace("Z", "+00:00"))
                d_vf = datetime.fromisoformat(str(vf).replace("Z", "+00:00"))
                if d_ra.tzinfo is None:
                    d_ra = d_ra.replace(tzinfo=timezone.utc)
                if d_vf.tzinfo is None:
                    d_vf = d_vf.replace(tzinfo=timezone.utc)
                if d_ra + (d_ra - d_vf) < datetime.now(timezone.utc):
                    return "L3"
            except Exception:
                pass
        if bool(fact["pinned"]) or str(fact["kind"]) in ("constraint", "decision"):
            return "L0"
        # Граница L1/L2 — тот же recency_days, что и у свежести: два разных
        # определения «свежего» в одном ответе — это баг, который никто не заметит.
        if _age_days(fact) <= fresh_days or int(fact.get("hits") or 0) > 0:
            return "L1"
        return "L2"

    buckets: dict[str, list] = {L: [] for L in LAYER_ORDER}
    flow: list = []          # те же записи, но единым списком в порядке score
    seen_stems: list[set] = []
    dropped_dup = 0
    # Дедуп до слоёв, а не внутри выдачи: один и тот же факт иначе попадает в L0
    # как decision и в L1 как solidified, и Jaccard их не увидит.
    for fact, rrf in ordered:
        st = _stems(fact["text"])
        if dedup and st:
            if any(len(st & prev) / max(1, len(st | prev)) >= 0.72 for prev in seen_stems):
                dropped_dup += 1
                continue
            seen_stems.append(st)
        layer = _classify(fact)
        buckets[layer].append((fact, rrf))
        flow.append((fact, rrf, layer))

    caps = _layer_caps(budget, has_l3=any(buckets["L3"]))
    nominal = _layer_shares(budget)   # доли до слияний и перетока — для поля base
    items, lines, used = [], [], 0
    # Токены считаются на слой, а не на ответ: кэп слоя сравнивается с тем, что
    # потратил он сам, иначе L1 недополучал ровно столько, сколько съел L0
    # (замер: cap 417, а в L1 влезало 220).
    layer_tok: dict[str, int] = {L: 0 for L in LAYER_ORDER}
    layer_n: dict[str, int] = {L: 0 for L in LAYER_ORDER}
    per_topic_count: dict[str, int] = {}
    dropped_topic = 0
    dropped_layer = 0
    dropped_budget = 0
    layer_info: dict[str, dict] = {}

    def _add(fact, rrf, layer: str, cap: int, ignore_topic: bool = False,
             count_drop: bool = True) -> bool:
        """Добавить запись, если она влезает в кэп слоя и в бюджет ответа.

        `ignore_topic` — второй проход снимает лимит на тему (спека §3): выдача
        уже собрана по правилам, и добирать нечего, кроме «ещё из той же темы».
        `count_drop` — добор не считает отброшенных заново, иначе `dropped.layer`
        считает одного кандидата дважды.
        """
        nonlocal used, dropped_topic, dropped_layer, dropped_budget
        if len(items) >= limit:
            return False
        topic = fact["topic"]
        # per_topic=3 для L0 — тоже привилегия режима context: в поиске
        # третья запись одной темы вытесняет чужую, более подходящую.
        pt = LAYER_PER_TOPIC.get(layer, per_topic) if layered else per_topic
        if not ignore_topic and per_topic_count.get(topic, 0) >= pt:
            dropped_topic += 1
            return False
        # В поиске границу задаёт max_chars запроса: слойный кэп тут резал бы
        # тексты до 180–220 символов и выбрасывал хвосты, где лежит ответ
        # (7 попаданий из 220 на gold-200).
        chars = max_chars if not layered else min(max_chars, LAYER_CHARS[layer])
        text = _shorten(fact["text"], chars)
        line = f"[{topic}/{fact['kind']}] {text}"
        if layered:
            # LLM-потребитель context читает строки, а не JSON: без маркера он
            # не отличает правило L0 от архива L2 и не знает возраста.
            line += f"  \u27e8{layer}\u00b7{int(_age_days(fact))}d\u27e9"
        if fact["tags"]:
            line += "  #" + " #".join(fact["tags"].split())
        cost = _tokens(line)
        if layer_tok[layer] + cost > cap or (layered and layer_n[layer] >= LAYER_MAX_N[layer]):
            if count_drop:
                dropped_layer += 1
            return False
        if used + cost > budget and items:
            if count_drop:
                dropped_budget += 1
            return False
        used += cost
        layer_tok[layer] += cost
        layer_n[layer] += 1
        per_topic_count[topic] = per_topic_count.get(topic, 0) + 1
        items.append(
            {
                "id": fact["id"],
                "topic": topic,
                "kind": fact["kind"],
                "text": text,
                # cropped остаётся булевым «текст короче исходного» — старые
                # потребители читают его как раньше; crop_limit говорит, по
                # какой границе резали, потому что она теперь разная по слоям.
                "cropped": len(text) < len(fact["text"] or ""),
                "crop_limit": chars,
                "tags": fact["tags"],
                "pinned": bool(fact["pinned"]),
                "priority": fact.get("priority", PRIORITY_DEFAULT),
                "score": round(_score((fact, rrf)), 5),
                # RRF до веса приоритета: иначе не отличить «поднялось по
                # релевантности» от «поднялось приоритетом».
                "base_score": round(rrf, 5),
                "layer": layer,
                "age_days": round(_age_days(fact), 1),
                # Окна жизни в выдаче. valid_from/invalid_at закрывают вопрос
                # «когда это было правдой», expires_at — «до когда», а
                # duplicate_count показывает, сколько раз одно и то же
                # утверждение приезжало повторно (для будущего heat/decay).
                "valid_from": fact.get("valid_from") or "",
                "invalid_at": fact.get("invalid_at") or "",
                "expires_at": fact.get("expires_at") or "",
                "review_after": fact.get("review_after") or "",
                "stale": bool(fact.get("review_after")
                              and fact.get("review_after") <= now),
                "duplicate_count": fact.get("duplicate_count") or 0,
                "revision_count": fact.get("revision_count") or 0,
                "superseded_by": fact.get("superseded_by"),
                # ent=1 — факт пришёл (или подтвердился) каналом сущностей:
                # точное совпадение идентификатора. Хуку это нужно, чтобы
                # пропустить такой хит мимо порога min_score.
                "ent": 1 if fact["id"] in ent_map else 0,
                # ts — сила свежести по бакетам: 1.00 новая, 0.05 самая старая.
                # Видно в выдаче, поэтому проверяется тестом без знания состава
                # пула кандидатов.
                "temporal": round(_temporal_ts(fact), 2),
            }
        )
        lines.append("- " + line)
        return True

    final_cap: dict[str, int] = {}
    if layered:
        residual = 0
        for layer in LAYER_ORDER:
            cap = caps[layer] + residual
            final_cap[layer] = cap
            for fact, rrf in buckets[layer]:
                if len(items) >= limit:
                    break
                _add(fact, rrf, layer, cap)
            # Переток вниз по одному шагу: у слоя нет кандидатов — весь кэп уходит
            # дальше, слой упёрся в лимит выдачи — остаток тоже не должен пропасть.
            residual = max(0, cap - layer_tok[layer])
    else:
        # Поиск: один проход в порядке score, слой — метка и граница обрезки.
        # Квоты тут работают против запроса: место занимает роль записи, а не
        # совпадение (замер: 148 → 105 попаданий из 220).
        for fact, rrf, layer in flow:
            if len(items) >= limit:
                break
            _add(fact, rrf, layer, budget)
        final_cap = {L: budget for L in LAYER_ORDER}

    if len(items) < limit:
        # Добор: снимаем лимит темы. В режиме слоёв порядок остаётся по слоям,
        # иначе доборщик первым делом зальёт ответ кусками одного разговора.
        have = {i["id"] for i in items}
        rest = ([(f, r, l) for l in LAYER_ORDER for f, r in buckets[l]]
                if layered else flow)
        for fact, rrf, layer in rest:
            if len(items) >= limit:
                break
            if fact["id"] in have:
                continue
            # Добор уважает кэп слоя (иначе доливает L0 поверх квоты), но
            # снимает лимит на тему: спека §3 — второй проход для «ещё из этой
            # же темы». Отброшенных заново не считаем — кандидат уже посчитан.
            if _add(fact, rrf, layer, final_cap.get(layer, budget),
                    ignore_topic=True, count_drop=False):
                have.add(fact["id"])

    # Статистика слоёв — после добора и в токенах: used в штуках клиент читает
    # как токены и получает расхождение в десятки раз.
    for layer in LAYER_ORDER:
        n = sum(1 for it in items if it["layer"] == layer)
        layer_info[layer] = {
            "cap": final_cap.get(layer, budget),
            "base": nominal.get(layer, budget),
            "used": layer_tok[layer],
            "n": n,
        }

    if track_hits and items:
        # hits — единственный сигнал «этот факт реально пригодился». Без него
        # не отличить рабочую память от мёртвого груза, и любой будущий
        # heat/decay/dead-weight будет пальцем в небо.
        try:
            hcon = _conn()
            hcon.executemany("UPDATE facts SET hits=hits+1 WHERE id=?",
                             [(i["id"],) for i in items])
            hcon.commit()
            hcon.close()
        except sqlite3.Error as exc:
            print(f"contextd: hits не обновились ({exc})", flush=True)

    return {
        "query": q,
        "context": "\n".join(lines),
        "items": items,
        "tokens_est": used,
        "budget": budget,
        "dropped": {"dup": dropped_dup, "topic": dropped_topic,
                    "layer": dropped_layer, "budget": dropped_budget,
                    "cands": len(ordered)},
        "temporal_w": temporal_w,
        "vectors": bool(EMBED_URL and (_q_ready or _vec_ready)),
        "as_of": as_of or "",
        # Честный промах: пустой запрос — это «дай свежее», непустой без
        # попаданий ни в одном канале — «не найдено», а не «вот что попало».
        "matched": (not q.strip()) or bool(fts_hits or vec_hits or ent_map),
        "reason": ("empty_query" if not q.strip()
                   else ("ok" if (fts_hits or vec_hits or ent_map) else "no_channel_hit")),
        "channels": {"fts": fts_hits, "vector": vec_hits, "entity": len(ent_map)},
        # Сколько слою досталось бюджета и сколько записей он занял. `used: 0` при
        # непустом cap — это не пустой слой, а «упёрлись в limit раньше».
        "layers": layer_info,
        # search — порядок по совпадению, слой только метка; context — квоты
        # по слоям (layers=true). Одно слово в ответе, чтобы было видно, каким
        # режимом его собрали, не сверяясь с запросом.
        "layer_mode": "context" if layered else "search",
    }


@app.get("/recall", dependencies=[Depends(require_token)])
async def recall(
    q: str = Query(""),
    limit: int = Query(8, ge=1, le=50),
    budget: int = Query(DEFAULT_BUDGET, ge=100, le=8000),
    max_chars: int = Query(250, ge=60, le=8000),
    per_topic: int = Query(2, ge=1, le=50),
    dedup: bool = Query(True),
    fts_w: float = Query(0.3, ge=0.0, le=5.0),
    vec_w: float = Query(1.0, ge=0.0, le=5.0),
    ent_w: float = Query(0.8, ge=0.0, le=5.0),
    temporal_w: float = Query(TEMPORAL_W, ge=0.0, le=0.08),
    layers: bool = Query(LAYER_MODE_DEFAULT),
    recency_w: float = Query(0.0, ge=0.0, le=2.0),
    recency_days: float = Query(14.0, ge=1.0, le=365.0),
    rerank: bool = Query(False),
    rerank_n: int = Query(12, ge=2, le=40),
    chat_w: float = Query(1.0, ge=0.0, le=1.0),
    traces: bool = Query(False),
    as_of: str = Query("", max_length=40),
    include_superseded: bool = Query(False),
    include_expired: bool = Query(False),
):
    return await _recall_run(q=q, limit=limit, budget=budget, max_chars=max_chars,
                             per_topic=per_topic, dedup=dedup, fts_w=fts_w, vec_w=vec_w,
                             ent_w=ent_w,
                             temporal_w=temporal_w, layered=layers,
                             recency_w=recency_w, recency_days=recency_days,
                             rerank=rerank, rerank_n=rerank_n, chat_w=chat_w,
                             traces=traces, as_of=as_of,
                             include_superseded=include_superseded,
                             include_expired=include_expired)


# --- auto-recall для shell-хуков ------------------------------------------------

_STOP = {
    "какой", "какая", "какие", "каком", "какую", "каким", "можно", "нужно", "надо",
    "лучше", "стоит", "почему", "зачем", "когда", "сколько", "есть", "было", "будет",
    "про", "для", "там", "тут", "этот", "этом", "того", "чтобы", "также", "вообще",
    "просто", "самый", "более", "менее", "надо", "тебе", "меня", "мне", "нам",
    "which", "about", "what", "when", "where", "should", "could", "would", "please",
    "there", "their", "these", "those", "have", "from", "with", "your", "mine",
}


def _stems(text: str) -> set[str]:
    """Грубые основы слов: 4 символа для длинных слов, целиком для кодов и латиницы.

    Шесть и пять символов не ловили падежи («сопла» vs «сопло», «порту» vs «порт»),
    поэтому четыре. Коды моделей (P104, V100, PF450, B85) и латинские термины
    (PCIe, PETG) короче пяти — берутся как есть.
    """
    out: set[str] = set()
    for w in _WORD.findall((text or "").lower()):
        if w in _STOP:
            continue
        if len(w) >= 5:
            out.add(w[:4])
        elif len(w) >= 3 and (any(c.isdigit() for c in w) or w.isascii()):
            out.add(w)
    return out


class HookIn(BaseModel):
    q: str = ""
    limit: int = Field(4, ge=1, le=20)
    budget: int = Field(350, ge=100, le=2000)
    min_score: float = Field(0.015, ge=0.0, le=1.0)
    max_chars: int = Field(900, ge=100, le=4000)
    stem_boost: float = Field(0.02, ge=0.0, le=0.5)
    traces: bool = Field(False)


@app.post("/recall_hook", dependencies=[Depends(require_token)])
async def recall_hook(body: HookIn):
    """Блок памяти, готовый к вставке в промпт: recall + фильтр по основам слов.

    Вызывается shell-хуком агента (pre_llm_call). contextd на любой запрос
    отдаёт хоть что-то, а RRF-скоры лежат в узкой полосе (0.015-0.035), поэтому
    решает не score, а пересечение основ слов запроса с текстом факта; score
    только поднимает в списке и отсекает совсем низ rank.
    """
    q = (body.q or "").strip()
    if len(q) < 8:
        return {"context": "", "n": 0, "reason": "short"}
    res = await _recall_run(q=q, limit=max(body.limit * 3, 8),
                            budget=body.budget * 3,
                            max_chars=min(body.max_chars, 500),
                            traces=body.traces, track_hits=False)
    q_stems = _stems(q)
    if not q_stems:
        return {"context": "", "n": 0, "reason": "no-stems"}

    scored = []
    for it in res["items"]:
        overlap = len(q_stems & _stems(it["text"] + " " + it["topic"]))
        # Сущностный хит — точное совпадение идентификатора (PF450 ↔ PF-450),
        # ему не нужны ни пересечение основ, ни порог score: слова «блок
        # питания» в запросе могут быть, а в тексте стоять в другом падеже.
        ent_hit = int(it.get("ent") or 0)
        if (overlap == 0 and not ent_hit) or (not ent_hit and it["score"] < body.min_score):
            continue
        scored.append((it["score"] + body.stem_boost * overlap, overlap, it))
    scored.sort(key=lambda x: -x[0])

    # Режем каждую строку отдельно: бюджет блока 700 символов при записях по
    # 500 давал ровно одну строку в промпте. Четыре коротких факта полезнее
    # одного длинного куска переписки.
    per_line = max(120, body.max_chars // max(1, body.limit))
    lines: list[str] = []
    total = 0
    for _, overlap, it in scored[: body.limit]:
        line = f"- [{it['topic']}] {_shorten(it['text'], per_line)}"
        if total + len(line) > body.max_chars and lines:
            continue
        total += len(line) + 1
        lines.append(line)
    if not lines:
        return {"context": "", "n": 0, "dropped": len(res["items"])}
    print(
        f"contextd: recall_hook n={len(lines)} qlen={len(q)} topics={','.join(sorted({i['topic'] for _, _, i in scored[: len(lines)]}))}",
        flush=True,
    )
    return {
        "context": "Память contextd (найдено по запросу, может быть нерелевантно):\n"
        + "\n".join(lines),
        "n": len(lines),
        "dropped": len(res["items"]) - len(lines),
    }


@app.get("/context", dependencies=[Depends(require_token)])
async def context(
    budget: int = Query(DEFAULT_BUDGET, ge=100, le=8000),
    pinned_only: bool = False,
):
    con = _conn()
    try:
        where = "WHERE pinned=1" if pinned_only else ""
        rows = [dict(r) for r in con.execute(
            f"SELECT * FROM facts {where} ORDER BY pinned DESC, updated_at DESC LIMIT 300"
        )]
    finally:
        con.close()
    lines, used = [], 0
    for f in rows:
        line = f"- [{f['topic']}/{f['kind']}] {f['text']}"
        cost = _tokens(line)
        if used + cost > budget and lines:
            break
        used += cost
        lines.append(line)
    return {"context": "\n".join(lines), "tokens_est": used, "budget": budget}


@app.post("/pin", dependencies=[Depends(require_token)])
async def pin(id: int, pinned: bool = True):
    con = _conn()
    try:
        with _lock:
            cur = con.execute("UPDATE facts SET pinned=?, updated_at=? WHERE id=?",
                              (1 if pinned else 0, _now(), id))
            con.commit()
            if cur.rowcount == 0:
                raise HTTPException(status_code=404, detail="no such fact")
            fr = con.execute("SELECT * FROM facts WHERE id=?", (id,)).fetchone()
    finally:
        con.close()
    vec = await _embed(fr["text"])
    if vec is not None:
        _store_vector(id, vec, _payload(dict(fr)))
    return {"ok": True, "id": id, "pinned": pinned}


@app.delete("/forget", dependencies=[Depends(require_token)])
async def forget(id: int | None = None, topic: str | None = None):
    if id is None and not topic:
        raise HTTPException(status_code=400, detail="give id or topic")
    con = _conn()
    deleted = 0
    ids: list[int] = []
    try:
        with _lock:
            if id is not None:
                rows = con.execute("SELECT id FROM facts WHERE id=?", (id,)).fetchall()
                ids = [int(r["id"]) for r in rows]
                cur = con.execute("DELETE FROM facts WHERE id=?", (id,))
            else:
                rows = con.execute("SELECT id FROM facts WHERE topic=?", (topic,)).fetchall()
                ids = [int(r["id"]) for r in rows]
                cur = con.execute("DELETE FROM facts WHERE topic=?", (topic,))
            deleted = cur.rowcount
            con.commit()
            for fid in ids:
                try:
                    # В vec0 нет колонки rowid — только объявленный PRIMARY KEY.
                    con.execute("DELETE FROM fact_vec WHERE fact_id=?", (fid,))
                except Exception:
                    pass
                try:
                    con.execute("DELETE FROM fact_keys WHERE fact_id=?", (fid,))
                except Exception:
                    pass
                try:
                    con.execute("DELETE FROM fact_entity WHERE fact_id=?", (fid,))
                except Exception:
                    pass
            con.commit()
    finally:
        con.close()
    for fid in ids:
        _q_delete(fid)
    return {"ok": True, "deleted": deleted}


@app.post("/dedupe", dependencies=[Depends(require_token)])
def dedupe(apply: bool = Query(False), garbage: bool = Query(True),
           limit: int = Query(20000, ge=1, le=200000)):
    """Разовая уборка того, что уже накопилось.

    Группирует факты по нормализованному ключу (тот же текст без обёртки
    «U:»/«>» и без «[ran tool: …]») и оставляет одну запись из группы —
    самую длинную, при равенстве самую старую. С garbage=true дополнительно
    сносит записи, состоящие из вызовов тулов и оборванных ходов.
    """
    con = _conn()
    groups, victims = [], []
    try:
        groups = con.execute(
            "SELECT nkey, count(*) c, group_concat(fact_id) ids FROM fact_keys "
            "GROUP BY nkey HAVING c > 1 ORDER BY c DESC LIMIT ?", (limit,)
        ).fetchall()
        for g in groups:
            ids = [int(x) for x in str(g["ids"]).split(",") if x]
            rows = con.execute(
                f"SELECT id, length(text) l, pinned FROM facts WHERE id IN ({','.join('?'*len(ids))})",
                ids,
            ).fetchall()
            if len(rows) < 2:
                continue
            rows.sort(key=lambda r: (-(r["pinned"] or 0), -(r["l"] or 0), r["id"]))
            keep = rows[0]["id"]
            victims += [r["id"] for r in rows[1:]]
        if garbage:
            for r in con.execute("SELECT id, text, kind FROM facts"):
                if r["id"] in victims:
                    continue
                if _garbage(r["text"], r["kind"]):
                    victims.append(r["id"])
    finally:
        con.close()

    if not apply:
        return {"ok": True, "dry_run": True, "groups": len(groups),
                "would_delete": len(victims), "sample": victims[:20]}

    con = _conn()
    try:
        with _lock:
            for i in range(0, len(victims), 500):
                part = victims[i:i + 500]
                ph = ",".join("?" * len(part))
                con.execute(f"DELETE FROM facts WHERE id IN ({ph})", part)
                con.execute(f"DELETE FROM fact_keys WHERE fact_id IN ({ph})", part)
                try:
                    con.execute(f"DELETE FROM fact_entity WHERE fact_id IN ({ph})", part)
                except Exception:
                    pass
                try:
                    con.execute(f"DELETE FROM fact_vec WHERE fact_id IN ({ph})", part)
                except Exception:
                    pass
                con.commit()
            con.execute("INSERT INTO facts_fts(facts_fts) VALUES('optimize')")
            con.commit()
    finally:
        con.close()
    for fid in victims:
        _q_delete(fid)
    return {"ok": True, "dry_run": False, "deleted": len(victims), "groups": len(groups)}

