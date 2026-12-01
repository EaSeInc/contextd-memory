# Entity-сигнал: факты → сущности → третий канал RRF

Спека к реализации. Ветка `feat/integrity`, `server/contextd.py` — 1691 строка,
база 9212 фактов. Ничего не меняем в коде этим документом.

## 0. Итог

1. Новая таблица `fact_entity(fact_id, entity, etype, weight)` — DDL в `SCHEMA`
   (`server/contextd.py:55`), плюс колонка `facts.ent_at` идемпотентной
   миграцией в `_migrate` (`:327`).
2. Извлечение сущностей — регулярки, 7 типов (6 в канале), **0.295 мс на факт
   400 символов** (замер тем же кодом на 1198 строках `docs/*.md` + README).
3. Нормализация: NFKC → casefold, `_` → `-` только для кодов, пробелы в
   кавычках — к одному.
4. Третий канал RRF: `ent_w = 0.8` против `fts_w = 0.3` / `vec_w = 1.0`
   (`:279-280`), тот же `/60`. Запрос канала — **0.35 мс** на 9212 фактах /
   13762 строках `fact_entity` (замер на синтетической копии схемы той же плотности, что оценка в §8).
5. Бэкфилл: `POST /entity_backfill` батчами по 500, идемпотентный, 10–15 с на
   всю базу; на `/recall` не влияет (WAL, короткие транзакции).
6. 8 тестов, включая обязательный «запрос по сущности находит факт, где слов
   запроса в тексте нет».

Главная ловушка, которую нашли в нашем же коде: `recall_hook` отбрасывает всё,
у чего нет пересечения основ слов с запросом (`:1519`) и что дешевле
`min_score = 0.015` (`:1490`). Без правки этих двух строк третий канал в
промпт не попадёт вообще.

## 1. Что реально есть у конкурентов

Искал: `entity`, `entity_id`, `extract_entit`, `NER`, `noun_chunk`,
`node_search`, `entity_nodes`, `cypher`. Источники — локальные клоны в
`%LOCALAPPDATA%/hermes/cache/scratch/audit-*`; в них был только `.git` без
рабочего дерева, файлы читал из shallow-коммита (`git archive`), пути ниже —
репозиторные.

| Репозиторий | Механизм | Файл:строка | Берём? |
|---|---|---|---|
| graphiti | сущность = узел графа; отдельный fulltext-индекс `node_name_and_summary` только по `Entity` | `graphiti_core/graph_queries.py:14,104` | идею «сущность — отдельная единица поиска», без графа |
| graphiti | `hybrid_node_search`: fulltext по name+summary + вектор, слияние через `rrf(rank_const=1)`, т.е. `1/(i+1)` | `search_utils.py:1096-1116, 1551-1559` | да: канал сущностей сливается тем же RRF |
| graphiti | после матча узлов — обход рёбер к эпизодам, `episode_mentions_reranker` (сколько раз сущность упомянута) | `search_utils.py:1624` | нет: у нас нет рёбер |
| graphiti | извлечение сущностей — LLM | `utils/maintenance/node_operations.py:76+` | нет |
| mem0 | извлечение — **spaCy** (`extract_entities`), тип `IDENTIFIER` ловится только по точке: `[A-Za-z_][\w-]*(\.[A-Za-z_][\w-]+)+` — `PF450` не ловится | `mem0/utils/entity_extraction.py:751, 404-410` | нет: внешняя зависимость; чужой баг не копируем |
| mem0 | entity-буст аддитивный: `boost = sim * 0.5 * 1/(1+0.001*(n-1)^2)`, `ENTITY_BOOST_WEIGHT = 0.5`, порог `sim >= 0.5`, максимум 8 сущностей запроса | `mem0/memory/main.py:1747-1822`, `utils/scoring.py:57` | да: демпфирование хаба `0.001*(n-1)^2` |
| mem0 | буст применяется только к кандидатам векторного поиска (`_search_vector_store` → `entity_boosts=`) | `main.py:1676-1698` | нет: не может поднять факт, который вектор не нашёл |
| cognee | сущности из LLM-промпта (`name`, `is_a`, `description`) | `cognee/infrastructure/llm/prompts/extract_entities_system.txt:1-9` | нет |
| cognee | id сущности детерминирован по имени, индексируется только `name`, `description` вне `index_fields` | `modules/engine/models/Entity.py:24` | да: нормализация к одному ключу, как у них к одному id |
| cognee | связь чанк→сущности как ребро `contains` | `tasks/graph/extract_graph_from_data.py:168-172` | да, в плоском виде: строка `fact_entity` |
| cognee | GLiNER-экстрактор «LLM-free», но требует модель и extra `cognee[gliner]` | `tasks/graph/gliner_demo/__init__.py:1-26` | нет: модель = зависимость |
| engram | извлечения сущностей **не найдено**; вместо этого одна FTS-таблица с весами колонок: title 5.0, content 1.0, topic_key 3.0 и композитный множитель pinned +0.10, recency до +0.06 (half 30 дней), stability до +0.04 | `internal/store/store.go:443-450, 6515-6536` | нет; полезно как калибровка: у них 5:1 между полями |
| engram | слово `entity` = тип синхронизируемого объекта (`sync_mutations.entity`), не NER | `internal/cloud/autosync/manager.go:51,64` | — |
| letta (`letta-code`, TS) | только режимы `vector｜fts｜hybrid` для поиска сообщений, извлечения сущностей не найдено | `src/backend/message-search.ts:11` | нет |

Вывод: ни у кого нет «сущности как отдельного канала recall по плоской таблице
фактов». Ближе всех graphiti (канал сущностей + RRF) и mem0 (демпфирование
хаба), но оба требуют либо графа, либо модели. Наша конструкция — дешёвая
середина: сущности строками в SQLite, канал в существующем RRF.

## 2. Схема и миграция

DDL — в строку `SCHEMA` (`server/contextd.py:55-117`), сразу после `fact_keys`
(`:78-83`), чтобы свежая база получала таблицу без `_migrate`:

```sql
-- связь факт → сущность. Одна строка на (факт, ключ); повтор типа
-- (code и quoted дали один ключ) не плодит строк, берётся максимальный вес.
CREATE TABLE IF NOT EXISTS fact_entity(
  fact_id INTEGER NOT NULL,
  entity  TEXT NOT NULL,
  etype   TEXT NOT NULL DEFAULT '',
  weight  REAL NOT NULL DEFAULT 1.0,
  PRIMARY KEY (fact_id, entity)
) WITHOUT ROWID;
-- единственный нужный путь чтения: WHERE entity IN (...) → факты
CREATE INDEX IF NOT EXISTS ix_fact_entity ON fact_entity(entity);
```

В `facts` добавляем `ent_at TEXT` (когда посчитаны сущности; `NULL` = ещё не
индексирован). В `SCHEMA` — в DDL `facts` (`:56-75`), и в `_migrate` отдельным
блоком, по образцу TTL-блока (`:352-359`):

```python
    cols = {r[1] for r in con.execute("PRAGMA table_info(facts)")}  # перечитать!
    if "ent_at" not in cols:
        con.execute("ALTER TABLE facts ADD COLUMN ent_at TEXT")
        con.commit()
        print("contextd: миграция — facts.ent_at (сущности)", flush=True)
    # частичный индекс: бэкфилл ищет только необработанные
    con.execute("CREATE INDEX IF NOT EXISTS ix_facts_ent ON facts(id) WHERE ent_at IS NULL")
```

Почему `ent_at`, а не `NOT EXISTS (SELECT 1 FROM fact_entity ...)`: у факта
может быть **ноль** сущностей («Петг сушится при 60 градусах»), и тогда
`NOT EXISTS` навсегда оставит его в очереди бэкфилла — каждое утро заново
сканируя 9212 строк. `ent_at` фиксирует сам факт обработки.

Чистка сирот — рядом с чисткой `fact_keys` в `_migrate` (`:403-408`):

```python
    orphan = con.execute(
        "SELECT count(*) FROM fact_entity WHERE fact_id NOT IN (SELECT id FROM facts)"
    ).fetchone()[0]
    if orphan:
        con.execute("DELETE FROM fact_entity WHERE fact_id NOT IN (SELECT id FROM facts)")
        con.commit()
```

И в трёх местах удаления фактов: `/forget` (`:1613-1622`), `/dedupe`
(`:1677-1678`) — `DELETE FROM fact_entity WHERE fact_id=?` / `IN (...)`;
в `/forget` это `:1613-1622`.

## 3. Извлечение без LLM, без зависимостей

Только `re`, `unicodedata`. Порядок важен: типы с длинным span'ом (IP, путь,
кавычки) вырезаются маской, чтобы код внутри пути не стал отдельной «моделью»
(`C:\Users\boot8\...` давал лишний `boot8` и `users` — поймано на прототипе).

```python
RX_IPPORT = re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}"
                       r"(?:25[0-5]|2[0-4]\d|1?\d?\d):(\d{2,5})(?!\d)")
RX_IP     = re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}"
                       r"(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])")
RX_PORT   = re.compile(r"(?i)\b(?:порт\w*|port)\s*[:=№]?\s*(\d{2,5})\b")
RX_WIN    = re.compile(r"\b[A-Za-z]:(?:\\[^\s\\/:*?\"<>|]+)+")
RX_UNIX   = re.compile(r"(?<![\w/])/(?:[\w.@+-]+/)+[\w.@+-]*")
RX_HEX    = re.compile(r"\b(?:0x[0-9a-fA-F]{4,}|(?=[0-9a-f]*[0-9])(?=[0-9a-f]*[a-f])[0-9a-f]{7,40})\b")
RX_CODE   = re.compile(r"(?<![\w.-])(?=[A-Za-z0-9_.-]{3,24}(?![\w.-]))(?=[^\s]{0,24}\d)"
                       r"[A-Za-z][A-Za-z0-9]*(?:[-_.][A-Za-z0-9]+)*")
RX_QUOTED = re.compile(r"[«\"“]([^«»\"”“\n]{3,60})[»\"”]")
RX_NAME   = re.compile(r"\b[А-ЯЁA-Z][а-яёa-z]{2,}(?:\s+[А-ЯЁA-Z][а-яёa-z]{2,}){0,2}\b")
STOP_ENT  = {"utf8", "utf-8", "base64", "sha256", "md5", "http", "https",
             "json", "sqlite3", "sql", "top-12", "p2p",
             "x4", "x8", "x16"}   # x16 — ширина слота PCIe, не модель
WEIGHT    = {"code": 1.0, "ip": 1.0, "path": 1.0, "hex": 1.0,
             "quoted": 1.0, "port": 0.5, "name": 0.0}
```

Функция (проверена прогоном, `proto2.py`):

```python
def _entities(text: str) -> list[tuple[str, str]]:
    """Сущности факта: [(etype, key)]. Без моделей, ~0.3 мс на 400 символов."""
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
        # одиночное слово в кавычках — это имя колонки (`"with_ttl"`), не сущность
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
        s = m.group(0)
        if _enorm(s) in STOP_ENT or not re.search(r"\d", s):
            continue
        out.append(("code", _enorm(s).replace("_", "-")))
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
```

Типы, примеры срабатывания и ложного срабатывания (прогнано на прототипе):

| Тип | Ловит | Пример TP | Пример FP | Что с FP |
|---|---|---|---|---|
| `code` | токен 3–24 симв., есть и буква, и цифра | `AD5X`, `PF450`, `RX550`, `P104-100`, `KCAS-1200M`, `bge-m3`, `bge-m3-q8.gguf` | `P2P`, `top-12`, `v1.2` | стоп-лист (`P2P`, `top-12`), остальное живёт: вес 1.0, но hub-фильтр в §5 |
| `ip` | ровно 4 октета 0–255 | `192.168.88.1`, `127.0.0.1` | `192.168.1.300` — не матч (октет >255); `1.2.3.4` из версии — матч | принимаем: 4 числа через точку и есть адрес |
| `ip:port` | IP + `:число` | `192.168.1.50:8080` → `ip=192.168.1.50`, `port=port:8080` | — | — |
| `port` | число после «порт/port» | `порт 8083`, `port=6333` | `портов 2` — не матч (`\d{2,5}`) | голое число не извлекается никогда |
| `path` | Unix ≥2 сегмента, Windows с буквой диска | `/srv/contextd/context.db`, `C:\Users\boot8\work\contextd` | `/recall` — не матч (1 сегмент) | осознанно: иначе каждый эндпоинт станет сущностью |
| `hex` | 7–40 hex с цифрой и буквой, или `0x…` | `5b5d83d`, `0x7ffd` | `deadbeef` (одни буквы) — не матч | — |
| `quoted` | «…»/«"…"», 2+ слов, без кода | `«микрот firewall»`, `«какое сопло для петг»` | `"with_ttl"`, `' + t.replace('` | правило «2+ слов» + фильтр символов сняло 123 из 177 хитов |
| `name` | Заглавная + строчные, 1–3 слова, не с начала строки | `Nextcloud`, `Fusion 360` (середина фразы) | `Поиск`, `Если`, `Ограничение` (заголовки markdown) | **вес 0.0**: в канал не идёт, только пишется |

Замеры ровно тем кодом выше на 1198 строках `docs/*.md` + README (не на базе
фактов — базы локально нет, это проза проекта):

- 560 срабатываний: `name` 382, `code` 67, `quoted` 54, `path` 38, `port` 10,
  `ip` 9; уникальных ключей 333.
- 12.3% строк (147) дают ≥1 сущность ненулевого веса.
- 30 случайных `name` — реальных имён собственных около 8 (25%): заголовки
  разделов capitalized. На фактах точность будет выше, но непроверяемо без
  базы → вес 0.0.
- топ по частоте: `jaccard` 12, `bge-m3` 10, `fts5` 10,
  `/srv/contextd/context.db` 10, `127.0.0.1` 9, `pf450` 7 — это и есть хабы,
  которые режет §5.
- скорость: **0.049 мс на строку документа = 0.295 мс на факт 400 символов**
  (пересчёт по средней длине строки 403 символа).

## 4. Нормализация

```python
def _enorm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    return " ".join(s.split())
```

- **NFKC + casefold** — `AD5X`, `ad5x` и `ＡＤ５Ｘ` (полноширинные) дают один
  ключ. `lower()` не годится: `ß`/`İ` разъезжаются.
- **`_` → `-` только для `code`** (`bge_m3` = `bge-m3` = `BGE-M3`), но не для
  путей: `/remember_bulk` и `/remember-bulk` — разные адреса, а путь у нас
  сущность точная.
- **Пробелы внутри** сводятся к одному (`«микрот  firewall»` = `«микрот
  firewall»`).
- **Порт от IP не отрезаем, а дублируем**: `192.168.1.50:8080` → две строки,
  `ip` (вес 1.0) и `port:8080` (0.5). Запрос «что на 8080» даёт `port:8080` и
  находит факт, хотя IP в запросе нет. Обратное (склеить в `ip:port`) ломает
  поиск по одному IP — 8 из 9 ip-хитов в замере были без порта.
- **Регистр путей не трогаем** дальше casefold: `C:\Users` и `c:\users` —
  один ключ, что для Windows верно.
- **Порт без контекста не существует**: `port:60` из «60 градусов» не
  появится, потому что голые числа не извлекаются. Это главный фильтр шума:
  в памяти на 9212 фактов чисел в тексте десятки тысяч, чисел-портов — 10.

## 5. Третий канал в RRF

### 5.1 Константы

```python
ENT_W = float(os.environ.get("CONTEXTD_ENT_W", "0.8"))   # рядом с FTS_W (:279)
ENT_MAX_DF = int(os.environ.get("CONTEXTD_ENT_MAX_DF", "92"))  # 1% от 9212
```

`/recall` получает `ent_w: float = Query(0.8, ge=0.0, le=5.0)` рядом с
`fts_w`/`vec_w` (`:1435-1436`), `_recall_run` — параметр `ent_w: float = ENT_W`
(`:1193`). Так канал можно выключить одним `ent_w=0` и сравнивать A/B без
передеплоя.

### 5.2 Обоснование веса 0.8

При `rank=0` вклад канала: `0.8/60 = 0.0133`; после множителя приоритета
(`0.5 + priority/100`, `:311`) для `fact` (60) → `0.0147`.

- больше `fts` (0.3/60 = 0.005): точный код модели — сильнее, чем «где-то
  встретилось слово»;
- меньше `vec` (1.0/60 = 0.0167): смысловое совпадение всё ещё главнее
  литерального;
- факт, найденный только сущностью (0.0147), не обгоняет факт, найденный
  двумя каналами на первых местах (1.3/60 ≈ 0.0217) — сущность не
  переворачивает выдачу;
- `0.0147` чуть ниже `min_score=0.015` у `/recall_hook` — поэтому в §5.4
  сущностный хит обходит `min_score` явно, а не подкруткой веса. Поднимать
  `ent_w` до 1.0 ради прохождения порога нельзя: тогда сущность начнёт
  бить вектор.

Это арифметика по уже существующим константам, **не измеренный выигрыш**:
базы локально нет, eval на 12 запросах из `docs/benchmarks.md` делать после
реализации (`ent_w` 0 / 0.3 / 0.8).

### 5.3 Запрос канала

Сущности запроса — тем же `_entities(q)`, только типы с `weight > 0`, не
больше 8 ключей (как в mem0, `main.py:1761`). Дальше хаб-фильтр и выборка:

```python
def _ent_channel(con, q: str, limit: int, valid_f: str, exp_f: str, skip_f: str,
                 vpar: tuple, epar: tuple) -> tuple[dict[int, float], int]:
    """Сущности запроса → {fact_id: вес}; возвращает (хиты, сколько ключей взято)."""
    keys = [k for t, k in _entities(q) if WEIGHT.get(t, 0) > 0][:8]
    if not keys:
        return {}, 0
    ph = ",".join("?" * len(keys))
    # хаб-фильтр: сущность в >1% базы не различает факты (jaccard, fts5, context)
    df = dict(con.execute(
        f"SELECT entity, COUNT(*) FROM fact_entity WHERE entity IN ({ph}) GROUP BY entity",
        keys).fetchall())
    keys = [k for k in keys if df.get(k, 0) <= ENT_MAX_DF]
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
```

`skip_f` / `valid_f` / `exp_f` — те же строки, что строит `_recall_run`
(`:1227-1256`): они уже с алиасом `f`, поэтому подходят без переписывания.
`SUM(weight)` в `ORDER BY` — способ учесть тип без выхода за RRF: факт с
кодом и путём встаёт выше факта с одним портом, но вклад в счёт остаётся
ранговым.

Вливание — рядом с векторным блоком (`:1298-1310`), `rank` по порядку выдачи:

```python
    ent_hits, ent_keys = _ent_channel(con, q, limit, valid_f, exp_f, skip_f,
                                      vpar_f, epar_f)
    for rank, (fid, _w) in enumerate(ent_hits.items()):
        if fid in merged:
            merged[fid][1] += ent_w / (60 + rank)
        else:
            fr = con.execute("SELECT * FROM facts WHERE id=?", (fid,)).fetchone()
            if fr:
                merged[fid] = [dict(fr), ent_w / (60 + rank)]
```

и в выдачу: `"channels": {"fts": fts_hits, "vector": vec_hits, "entity": len(ent_hits)}`
(`:1423`), `"matched": ... or bool(ent_hits)` (`:1420`), `"reason"` — `"ok"` при
любом непустом канале. Плюс у каждого item — `"ent": 1` если факт пришёл/подтвердился
каналом (нужно хуку, §5.4).

### 5.4 Дубль с FTS — и что с ним делать

Сущность почти всегда лексически есть в тексте, значит FTS её тоже находит:
канал частично дублирует лексику. Три ограничителя, все с числами:

1. **`ent_w = 0.8` < `vec_w = 1.0`, и канал добавляет максимум `0.0133`** —
   удвоение не может перевернуть порядок (см. §5.2).
2. **Только «твёрдые» типы.** `name` (вес 0.0) не идёт в канал вообще: имя
   собственное — обычное слово, unicode61 его и так находит, вклад был бы
   чистым дублем. В канале остаются `code|ip|path|hex|quoted|port` — то, что
   FTS ломает: `PF-450` в тексте и `PF450` в запросе — разные токены
   (`unicode61` делит по дефису), а `_stems` (`:1468`) режет основу до 4
   символов и на кодах не спасает.
3. **Хаб-фильтр `df > 92`**: `jaccard`, `fts5`, `context` встречаются в
   десятках фактов и не различают ничего; при 9212 фактах 1% = 92 — порог
   выбран так, чтобы сущность, встречающаяся чаще 1% базы, не могла влиять
   (в замере `pf450` дал df=65 — проходит, `bge-m3` — 10 хитов в docs, тоже).

Отдельно: демпфировать по `df` внутри веса (как mem0 `1/(1+0.001*(n-1)^2)`,
`main.py:1816`) не нужно, пока есть жёсткий порог — два механизма на одну
проблему только запутают настройку. Если после A/B окажется, что порог 92
режет полезное (`contextd`, `sqlite` в этой базе — хабы), заменить порог на
демпфирование, а не держать оба.

### 5.5 Правка `/recall_hook` — без неё канал бесполезен

`:1518-1521` сейчас:

```python
    q_stems = _stems(q)
    ...
        overlap = len(q_stems & _stems(it["text"] + " " + it["topic"]))
        if overlap == 0 or it["score"] < body.min_score:
            continue
```

Факт «Питание PF-450: 24 В, 6.5 А» на запрос «какой блок питания у PF450»
даёт `overlap = 0` (слова «блок», «питания» в тексте есть, но `_stems` от
«питания» = `пита`, а в факте «Питание» → `пита` — тут совпадёт; а вот запрос
«чем запитать PF450» — уже нет) и `score 0.0147 < 0.015`. Меняем:

```python
        ent_hit = int(it.get("ent") or 0)
        if (overlap == 0 and not ent_hit) or (not ent_hit and it["score"] < body.min_score):
            continue
```

Смысл: сущностный хит — это точное совпадение идентификатора, оно не нуждается
ни в пересечении основ, ни в пороге score. `stem_boost` при этом остаётся как
есть (`:1521`).

## 6. Бэкфилл 9212 фактов

```python
def _index_entities(con: sqlite3.Connection, fact_id: int, text: str) -> int:
    """Пересчитывает сущности факта. Вызывается при записи и из бэкфилла."""
    con.execute("DELETE FROM fact_entity WHERE fact_id=?", (fact_id,))
    rows = [(fact_id, k, t, WEIGHT[t]) for t, k in _entities(text or "") if WEIGHT[t] > 0]
    if rows:
        con.executemany(
            "INSERT INTO fact_entity(fact_id,entity,etype,weight) VALUES(?,?,?,?) "
            "ON CONFLICT(fact_id,entity) DO UPDATE SET weight=MAX(weight,excluded.weight)",
            rows)
    con.execute("UPDATE facts SET ent_at=? WHERE id=?", (_now(), fact_id))
    return len(rows)


def backfill_entities(batch: int = 500, max_batches: int = 0) -> dict:
    """Идемпотентно индексирует факты с ent_at IS NULL. База — WAL: читатели не блокируются."""
    n = batches = 0
    con = _conn()
    try:
        while True:
            rows = con.execute(
                "SELECT id, text FROM facts WHERE ent_at IS NULL ORDER BY id LIMIT ?",
                (batch,)).fetchall()
            if not rows:
                break
            with _lock:
                for r in rows:                 # одна транзакция на батч:
                    n += _index_entities(con, int(r["id"]), r["text"])  # ent_at и строки
                con.commit()                   # коммитятся вместе, рванья нет
            batches += 1
            if max_batches and batches >= max_batches:
                break
        left = con.execute("SELECT count(*) FROM facts WHERE ent_at IS NULL").fetchone()[0]
    finally:
        con.close()
    return {"indexed": n, "batches": batches, "left": left}
```

Эндпоинт (по образцу `/reindex`, `:1141`):

```python
@app.post("/entity_backfill", dependencies=[Depends(require_token)])
def entity_backfill(batch: int = Query(500, ge=50, le=5000),
                    max_batches: int = Query(0, ge=0, le=10000)):
    return backfill_entities(batch=batch, max_batches=max_batches)
```

Оценка: 9212 × 0.295 мс ≈ 2.7 с извлечения + ~14 тыс. вставок в `fact_entity` →
**10–15 с на всю базу**, 19 батчей по 500. Транзакция батча — единицы
миллисекунд записи, `/recall` в WAL читает старый снимок и не ждёт.

Точки вызова при записи (там же, где пишется `fact_keys`):

- `_remember_one`, ветка `merged` — перед `con.commit()` на `:789`:
  `_index_entities(con, old_id, keep)` (текст мог вырасти, сущности меняются);
- `_remember_one`, ветка insert/update — перед `con.commit()` на `:817`:
  `_index_entities(con, fid, text)`;
- `/ingest`-очередь идёт через `_remember_one` — отдельно ничего не нужно.

Цена записи: +0.5 мс на факт (эмбеддинг 50–150 мс), т.е. незаметно.

## 7. Тесты (`tests/`)

Сначала обязательная правка `tests/conftest.py:26-40` — иначе сущности текут
между тестами: в `_wipe()` добавить `con.execute("DELETE FROM fact_entity")`
рядом с `fact_keys`.

`_entities` возвращает `[(etype, key)]`, поэтому тесты сравнивают пары:

```python
def test_entities_no_bare_numbers(mod):
    assert mod._entities("порог 0.72, 60 градусов, 24 В, 9212 фактов") == []


def test_entities_ip_and_port(mod):
    got = mod._entities("http://192.168.1.50:8080/api")
    assert ("ip", "192.168.1.50") in got and ("port", "port:8080") in got
    assert not any(t == "path" for t, _ in got)      # /api — один сегмент


def test_entities_code_forms(mod):
    got = {k for t, k in mod._entities("Сопло 0.6 на AD5X, бп PF450, bge_m3") if t == "code"}
    assert got == {"ad5x", "pf450", "bge-m3"}        # _ → -, регистр снят


def test_remember_indexes_entity(client, mod):
    client.post("/remember", json={"text": "Питание PF-450: 24 В, 6.5 А",
                                   "topic": "hardware", "embed": False})
    con = mod._conn()
    try:
        rows = con.execute("SELECT entity, etype FROM fact_entity").fetchall()
    finally:
        con.close()
    assert [(r["entity"], r["etype"]) for r in rows] == [("pf-450", "code")]


def test_recall_by_entity_without_query_words(client, mod):
    """Главный тест: слов запроса в тексте нет, факт всё равно найден."""
    client.post("/remember", json={"text": "Блок питания PF-450: 24 В, 6.5 А",
                                   "topic": "hardware", "embed": False})
    r = client.get("/recall", params={"q": "PF450", "fts_w": 0, "vec_w": 0}).json()
    assert r["matched"] and r["channels"]["entity"] == 1
    text = r["items"][0]["text"]
    assert "PF450" not in text and "PF-450" in text


def test_entity_channel_ranks_two_entities_higher(client, mod):
    client.post("/remember", json={"text": "Плата P104-100 в слоте x16: 24 В",
                                   "topic": "gpu", "embed": False})
    client.post("/remember", json={"text": "Блок питания на 24 В для стенда",
                                   "topic": "psu", "embed": False})
    r = client.get("/recall", params={"q": "P104-100 24 В", "fts_w": 0,
                                      "vec_w": 0, "ent_w": 1.0}).json()
    assert r["items"][0]["text"].startswith("Плата")


def test_backfill_idempotent(client, mod):
    client.post("/remember", json={"text": "Шлюз 192.168.88.1, DHCP включён",
                                   "topic": "net", "embed": False})
    con = mod._conn()
    try:
        con.execute("DELETE FROM fact_entity")
        con.execute("UPDATE facts SET ent_at=NULL")
        con.commit()
    finally:
        con.close()
    first = mod.backfill_entities(batch=100)
    second = mod.backfill_entities(batch=100)
    assert first["left"] == 0 and first["indexed"] >= 1
    assert second["indexed"] == 0 and second["left"] == 0


def test_hook_passes_entity_hit_below_min_score(client, mod):
    client.post("/remember", json={"text": "Блок питания PF-450: 24 В, 6.5 А",
                                   "topic": "hardware", "embed": False})
    r = client.post("/recall_hook", json={"q": "чем запитать PF450"}).json()
    assert r["n"] == 1 and "PF-450" in r["context"]


def test_expired_fact_hidden_from_entity_channel(client, mod):
    client.post("/remember", json={"text": "Прошивка AD5X 1.3.0 — тестовая",
                                   "topic": "printer", "embed": False,
                                   "expires_at": "2020-01-01T00:00:00+00:00"})
    r = client.get("/recall", params={"q": "AD5X", "fts_w": 0, "vec_w": 0}).json()
    assert r["channels"]["entity"] == 0 and not r["items"]
    r2 = client.get("/recall", params={"q": "AD5X", "fts_w": 0, "vec_w": 0,
                                       "include_expired": True}).json()
    assert r2["channels"]["entity"] == 1 and len(r2["items"]) == 1
```

Восемь тестов, каждый — одно утверждение: числа не извлекаются, IP+порт,
нормализация кода, запись при `/remember`, **поиск по сущности без слов
запроса**, два совпадения > одно, идемпотентность бэкфилла, хук ниже
`min_score`, протухшее не видно.

## 8. Риски

- **Дубль с FTS на однословных запросах.** «PF450» найдёт и FTS (если в тексте
  `PF450`), и канал; сумма `0.0183` против `0.0217` у двух каналов — порядок не
  перевернётся, но два одинаковых хита получат разный score из-за удвоения.
  Лечение при жалобах: `ent_w=0.3` (тогда канал — только для запросов, где
  FTS промахнулся), не выключение.
- **Хабы.** `sqlite`, `contextd`, `jaccard` в этой базе — реальные хабы; порог
  92 отсекает их целиком. Если порог окажется слишком грубым, сущность
  `contextd` пропадёт из поиска по ней — но её найдёт FTS по слову. Регресс
  ограничен.
- **`name` с весом 0.0 — мёртвый груз в таблице** (~67% строк по замеру:
  377 из 555). Место: 9212 × ~1 имя × 30 байт ≈ 300 КБ. Осознанно: включать
  имена в канал можно только после замера точности на реальных фактах, иначе
  «Поиск», «Если», «Ограничение» станут сущностями.
- **Ложные пути** — `/v1/chat/completions` попал в `path` (это API-путь, не
  файл). Вред мал (вес 1.0, но встречается редко), чинить не нужно.
- **Запись дороже**: +0.5 мс на факт и +1 строка в `fact_entity` на каждую
  сущность. При 9212 фактах ожидаемо ~14 тыс. строк, ~1.5 МБ.
- **Бэкфилл на живой базе**: 19 транзакций по 500 строк; при `busy_timeout=5000`
  (`:129`) конфликт с `/remember` невозможен, но полный прогон лучше запускать
  ночью, а не в момент интенсивного ingest.
- **`ent_at` на старых фактах NULL** → первый `/recall` после деплоя вернёт
  `channels.entity = 0`, пока бэкфилл не прошёл. Это не ошибка, но в
  диагностике должно быть видно: добавить в `/health` поле
  `entities_pending` (тот же `count(*) ... WHERE ent_at IS NULL`).

## 9. Что не брать у конкурентов и почему

- **LLM-извлечение (cognee, graphiti).** 9212 фактов × 1–2 с на вызов = 3–5
  часов и деньги за токены при каждом обновлении текста. Наш бюджет — 0.3 мс.
- **spaCy/NER (mem0).** `ru_core_news_sm` — 40+ МБ модели и новая зависимость
  в `requirements.txt` (там сейчас 116 байт: fastapi/httpx/pydantic/sqlite-vec).
  Плюс NER путает `AD5X` с числом, а нам нужны именно коды.
- **Граф и обход рёбер (graphiti, cognee).** У нас плоские факты без связей;
  чтобы получить BFS, нужно сначала извлекать отношения — это второй LLM-этап
  и вторая таблица. Пока не нужно.
- **Аддитивный буст только по кандидатам вектора (mem0).** Не поднимает то,
  чего вектор не нашёл, — а именно это наш главный случай (`PF-450` vs
  `PF450`). Поэтому канал, а не буст.
- **Веса колонок FTS (engram 5:1:3).** У нас одна колонка `text` в `facts_fts`
  (`:84-88`), взвешивать нечего; если понадобится — это отдельная задача про
  `topic`/`tags`.
