#!/usr/bin/env python3
"""Индекс истории чатов Hermes (state.db) в память contextd на srv-ai.

Что забираем: реплики user/assistant (chat), поток рассуждений (reasoning),
вызовы инструментов и их вывод (tool), написанный агентом код (code — из
реальных write_file/patch/execute_code и из ```-блоков ответа).

Как: инкремент по id сообщения на сессию (два водяных знака: chat и trace),
нарезка на чанки, отправка в лёгкий /ingest — эмбеддинг жжёт воркер contextd.
Дедуп одинакового кода — по sha256 на стороне contextd.

Запуск: py -3 sessions_index.py [--dry] [--force] [--limit N] [--since YYYY-MM-DD]
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skills_index as si  # noqa: E402  (load_env, api, chunk_text, CTXD)

DB = os.path.expanduser("~/AppData/Local/hermes/state.db")
BASE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(BASE, "sessions_index.state.json")
LOCK = os.path.join(BASE, "sessions_index.lock")
ERRLOG = os.path.join(BASE, "sessions_index.err.log")
SOURCE = "chat-index"

MIN_MSG = 40            # короткие «да», «ок» в память не нужны
MAX_REASONING = 20_000  # символов рассуждения на одно сообщение
REASONING_TAIL = 8_000  # из них хвост: вывод, к которому агент пришёл
TOOL_CAP = 2_000        # символов вывода инструмента на одну запись
TOOL_TAIL = 700         # из них хвост: код возврата, ошибки
FENCE_MIN = 80          # короче — это иллюстрация, а не код
BATCH = 200             # записей в одном POST /ingest

SKIP_PREFIX = (
    "[IMPORTANT:", "[CONTEXT COMPACTION", "[OUT-OF-BAND", "[INTERNAL NOTIFICATION",
    "[SYSTEM:", "[Background process", "Память contextd",
)
SECRET_RX = re.compile(
    r"(?i)(password|passwd|пароль|token|токен|secret|api[_-]?key|authorization|bearer)"
    r"(\s*[:=]\s*|\s+)(\S{6,})"
)
FENCE_RX = re.compile(r"```([A-Za-z0-9_+#.\-]*)[ \t]*\n(.*?)```", re.S)
JSON_PREFIX = "\x00json:"
CODE_TOOLS = {"write_file": "content", "patch": None, "execute_code": "code"}


def redact(text: str) -> str:
    return SECRET_RX.sub(lambda m: f"{m.group(1)}{m.group(2)}<скрыто>", text)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_state() -> dict:
    try:
        with open(STATE, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def save_state(state: dict) -> None:
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    tmp = STATE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, STATE)


def parse_content(raw: str) -> str:
    """Контент сообщения → читаемый текст. Картинки/base64 не тащим."""
    if not raw:
        return ""
    if raw.startswith(JSON_PREFIX):
        try:
            parts = json.loads(raw[len(JSON_PREFIX):])
        except ValueError:
            return raw[len(JSON_PREFIX):]
        buf: list[str] = []
        if isinstance(parts, list):
            for p in parts:
                if isinstance(p, str):
                    buf.append(p)
                elif isinstance(p, dict):
                    kind = str(p.get("type") or "")
                    if kind == "text":
                        buf.append(str(p.get("text") or ""))
                    elif kind in ("image_url", "image", "input_image"):
                        buf.append("[картинка]")
                    elif p.get("text"):
                        buf.append(str(p["text"]))
        return "\n".join(x for x in buf if x.strip())
    return raw


def tool_text(raw: str) -> str:
    """Результат инструмента: если это JSON-обёртка — берём полезное поле."""
    s = (raw or "").strip()
    if s.startswith("{"):
        try:
            data = json.loads(s)
        except ValueError:
            data = None
        if isinstance(data, dict):
            for key in ("output", "content", "text", "stdout", "result", "diff"):
                val = data.get(key)
                if isinstance(val, str) and val.strip():
                    return val
    return s


def fences(text: str):
    for m in FENCE_RX.finditer(text):
        code = (m.group(2) or "").strip()
        if len(code) >= FENCE_MIN:
            yield (m.group(1) or "").strip() or "text", code


def entry(text: str, topic: str, kind: str, tags: str, embed: bool = True) -> dict:
    return {"text": text, "topic": topic, "kind": kind, "tags": tags, "source": SOURCE,
            "sha": sha(text), "embed": embed}


def code_items(path: str, code: str, lang: str, tags: str, out: list, cap: int = 12) -> None:
    """Код → чанки kind=code с sha256 по каждому чанку."""
    slug = re.sub(r"[^A-Za-z0-9_.\-]+", "-", os.path.basename(path or "snippet"))[:40] or "snippet"
    head = f"# {path or 'фрагмент ответа'}" + (f" [{lang}]" if lang else "")
    for n, ch in enumerate(si.chunk_text(code), 1):
        if n > cap:
            break
        out.append(entry(f"{head}\n{ch}", f"code/{slug}", "code", tags))


def pop_call(pending: list, name: str):
    """Вызов инструмента, породивший это сообщение (FIFO по имени)."""
    for i, (pname, pargs, _mid) in enumerate(pending):
        if pname == name:
            return pending.pop(i)
    if pending:
        return pending.pop(0)
    return (name, "", 0)


def session_items(c, sid: str, month: str, chat_id: int, trace_id: int) -> tuple[list, int]:
    """Записи сессии начиная с меньшего водяного знака. → (items, max_id)."""
    short = sid[:18]
    items: list = []
    max_id = max(chat_id, trace_id)
    pending: list = []
    rows = c.execute(
        "select id, role, content, reasoning, tool_name, tool_calls from messages"
        " where session_id = ? and id > ? order by id", (sid, min(chat_id, trace_id))
    )
    for mid, role, content, reasoning, tool_name, tool_calls in rows:
        max_id = max(max_id, mid)
        if tool_calls:
            try:
                calls = json.loads(tool_calls)
            except ValueError:
                calls = []
            for call in calls:
                fn = (call or {}).get("function") or {}
                pending.append((str(fn.get("name") or ""), str(fn.get("arguments") or ""), mid))
        text = redact(parse_content(content)).strip()
        tags = f"{short} m{mid}"

        if role in ("user", "assistant"):
            if mid > chat_id and len(text) >= MIN_MSG and not text.startswith(SKIP_PREFIX):
                tag = "U" if role == "user" else "A"
                for ch in si.chunk_text(text):
                    items.append(entry(f"{tag}: {ch}", f"chat/{month}", "chat", tags))
            if mid > trace_id:
                for lang, code in fences(text):
                    code_items(f"{short}/{lang or 'snippet'}", code, lang, tags + "/fence", items)
                if reasoning:
                    think = redact(reasoning).strip()
                    if len(think) > MAX_REASONING:
                        keep_head = MAX_REASONING - REASONING_TAIL
                        think = (think[:keep_head]
                                 + "\n…[середина потока мыслей вырезана]…\n"
                                 + think[-REASONING_TAIL:])
                    if len(think) >= FENCE_MIN:
                        for ch in si.chunk_text(think):
                            items.append(entry(ch, f"reasoning/{month}", "reasoning",
                                               tags + "/think", embed=False))
        elif role == "tool":
            if mid <= trace_id:
                continue
            name, args_raw, call_mid = pop_call(pending, tool_name or "")
            args = {}
            if args_raw:
                try:
                    args = json.loads(args_raw)
                except ValueError:
                    args = {}
            if not isinstance(args, dict):
                args = {}
            full = redact(tool_text(content)).strip()
            stub = f"{short} m{call_mid or mid}"

            if name in CODE_TOOLS:
                path = str(args.get("path") or args.get("file_path") or name)
                if name == "patch":
                    body = f"- {args.get('old_string') or ''}\n+ {args.get('new_string') or ''}"
                else:
                    body = str(args.get(CODE_TOOLS[name] or "content") or "")
                if len(body.strip()) >= FENCE_MIN:
                    code_items(path, body, name, stub + "/" + name, items)

            head = f"cmd: {args.get('command')}" if name == "terminal" and args.get("command") else ""
            body = (f"{head}\n{full}" if head else full).strip()
            if len(body) > TOOL_CAP:
                keep_head = TOOL_CAP - TOOL_TAIL
                body = (body[:keep_head] + "\n…[середина вывода вырезана]…\n"
                        + body[-TOOL_TAIL:])
            if len(body) >= FENCE_MIN:
                items.append(entry(body, f"tool/{name or 'unknown'}", "tool", stub,
                                   embed=False))
    uniq, seen = [], set()
    for it in items:
        if it["sha"] in seen:
            continue
        seen.add(it["sha"])
        uniq.append(it)
    return uniq, max_id


def session_month(c, sid: str) -> str:
    row = c.execute("select min(timestamp) from messages where session_id = ?", (sid,)).fetchone()
    if not row or row[0] is None:
        return "unknown"
    return time.strftime("%Y-%m", time.gmtime(float(row[0])))


def migrate(old: dict) -> dict:
    """v1 {sid: {ids: [...]}} → v2 {sessions: {sid: {chat, trace}}}."""
    if "sessions" in old and "v" in old:
        return old
    state = {"v": 2, "sessions": {}}
    for sid, rec in old.items():
        if not isinstance(rec, dict):
            continue
        ids = rec.get("ids") or []
        state["sessions"][sid] = {"chat": max(ids) if ids else 0, "trace": 0,
                                  "title": rec.get("title", ""), "month": rec.get("month", "")}
    return state


def frozen_sessions(c) -> set:
    """Сессии, на которых старый индексер давился (сообщение-гигант с картинкой)."""
    rows = c.execute(
        "select distinct session_id from messages where length(coalesce(content,'')) > 200000"
    ).fetchall()
    return {r[0] for r in rows}


def push(items: list) -> bool:
    """Пачка в /ingest; при ошибке — дробление и повтор."""
    try:
        si.api("/ingest", {"items": items}, timeout=120)
        return True
    except Exception as exc:
        with open(ERRLOG, "a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} ingest {len(items)} "
                     f"{type(exc).__name__} {str(exc)[:200]}\n")
        if len(items) <= 1:
            return False
        mid = len(items) // 2
        return push(items[:mid]) and push(items[mid:])


def main() -> int:
    args = sys.argv[1:]
    dry = "--dry" in args
    force = "--force" in args
    limit = None
    since = None
    for i, a in enumerate(args):
        if a == "--limit" and i + 1 < len(args):
            limit = int(args[i + 1])
        if a == "--since" and i + 1 < len(args):
            since = args[i + 1]

    if not os.path.exists(DB):
        print("нет state.db:", DB)
        return 2
    if not si.TOKEN and not dry:
        print("нет CTXD_TOKEN в ~/.hermes_srv_ai.env")
        return 2

    if not dry:
        if os.path.exists(LOCK) and time.time() - os.path.getmtime(LOCK) < 3600:
            print("уже работает другой экземпляр (sessions_index.lock)")
            return 0
        with open(LOCK, "w", encoding="utf-8") as fh:
            fh.write(str(os.getpid()))

    try:
        return run(dry, force, limit, since)
    finally:
        if not dry and os.path.exists(LOCK):
            os.remove(LOCK)


def run(dry: bool, force: bool, limit: int | None, since: str | None) -> int:
    state = migrate(load_state())
    if force:
        for rec in state["sessions"].values():
            rec["chat"] = rec["trace"] = 0

    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=30)
    frozen = frozen_sessions(c)
    for sid in frozen:
        rec = state["sessions"].setdefault(sid, {"chat": 0, "trace": 0})
        if rec.get("chat"):
            rec["chat"] = 0  # старый индекс замерзал на гигантском сообщении — перечесть

    rows = c.execute(
        """select s.id, coalesce(s.title, s.display_name, ''),
                  coalesce(datetime(coalesce(s.started_at, max(m.timestamp)), 'unixepoch'), '')
             from sessions s join messages m on m.session_id = s.id
            group by s.id order by max(m.timestamp)"""
    ).fetchall()

    todo = []
    for sid, title, started in rows:
        if since and started[:10] < since:
            continue
        rec = state["sessions"].setdefault(sid, {"chat": 0, "trace": 0, "title": title[:80],
                                                 "month": started[:7] or "unknown"})
        chat_id = int(rec.get("chat") or 0)
        trace_id = int(rec.get("trace") or 0)
        top = c.execute("select coalesce(max(id), 0) from messages where session_id = ?",
                        (sid,)).fetchone()[0]
        if top <= chat_id and top <= trace_id:
            continue
        todo.append((sid, title, started, chat_id, trace_id))
        if limit and len(todo) >= limit:
            break

    print(f"сессий к разбору: {len(todo)} (в state {len(state['sessions'])}, "
          f"перечесть целиком: {len(frozen)})")
    if dry:
        total_chars = 0
        for sid, title, started, chat_id, trace_id in todo[:15]:
            n, _ = session_items(c, sid, session_month(c, sid), 0, 0)
            kinds: dict[str, int] = {}
            for it in n:
                kinds[it["kind"]] = kinds.get(it["kind"], 0) + 1
            chars = sum(len(it["text"]) for it in n)
            total_chars += chars
            print(f"  {sid[:18]} {started[:10]} c={chat_id} t={trace_id} → {chars:>8} симв "
                  f"{kinds} | {title[:36]}")
        if len(todo) > 15:
            print(f"   … ещё {len(todo) - 15} (в примерах {total_chars} симв)")
        c.close()
        return 0

    sent = 0
    fails = 0
    t0 = time.time()
    for sid, title, started, chat_id, trace_id in todo:
        month = state["sessions"][sid].get("month") or session_month(c, sid)
        items, max_id = session_items(c, sid, month, chat_id, trace_id)
        if not items:
            state["sessions"][sid].update({"chat": max_id, "trace": max_id})
            save_state(state)
            continue
        ok = True
        for start in range(0, len(items), BATCH):
            if not push(items[start:start + BATCH]):
                ok = False
                break
        if not ok:
            fails += 1
            print(f"  ! {sid[:18]}: пачка не ушла, повтор в следующий раз")
            continue
        sent += len(items)
        state["sessions"][sid].update({"chat": max_id, "trace": max_id, "month": month,
                                       "title": (title or "")[:80]})
        save_state(state)
        kinds: dict[str, int] = {}
        for it in items:
            kinds[it["kind"]] = kinds.get(it["kind"], 0) + 1
        print(f"  {sid[:18]} {month} +{len(items)} {kinds} (всего {sent})")

    save_state(state)
    c.close()
    print(f"готово: записей в очередь {sent}, сессий с ошибкой {fails}, "
          f"{time.time() - t0:.0f} с")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
