# Хранилище

Один файл: `/srv/contextd/context.db` в режиме WAL. Бэкап — копия файла (вместе с
`-wal`, либо через `sqlite3 .backup`). На боевой базе на 26.11.2026: 90 192 записи,
415 МБ — почти всё это следы ходов (`reasoning`, `code`, `tool`), содержательных
фактов 317. Миграция окон валидности на таком объёме (бэкфилл `valid_from`) — 7 с.

## Схема

```sql
CREATE TABLE facts(
  id INTEGER PRIMARY KEY,
  topic TEXT NOT NULL DEFAULT 'general',
  kind  TEXT NOT NULL DEFAULT 'fact',
  text  TEXT NOT NULL,
  tags  TEXT NOT NULL DEFAULT '',
  source TEXT NOT NULL DEFAULT 'manual',
  pinned INTEGER NOT NULL DEFAULT 0,
  priority INTEGER NOT NULL DEFAULT 50,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  hits INTEGER NOT NULL DEFAULT 0,
  valid_from TEXT NOT NULL DEFAULT '',   -- когда запись стала верной
  invalid_at TEXT,                        -- когда погашена (NULL = живая)
  superseded_by INTEGER,                  -- id записи, которая её заменила
  expires_at TEXT,                        -- когда перестаёт выдаваться (NULL = бессрочно)
  review_after TEXT,                      -- когда показать на ревью
  duplicate_count INTEGER NOT NULL DEFAULT 0,  -- сколько раз приезжала повторно
  revision_count INTEGER NOT NULL DEFAULT 0    -- какая это версия утверждения
);
CREATE UNIQUE INDEX ux_facts ON facts(topic, kind, text);   -- точный дубль невозможен
CREATE INDEX ix_facts_topic ON facts(topic);
CREATE INDEX ix_facts_priority ON facts(priority DESC);

-- нормализованный ключ «того же самого факта»
CREATE TABLE fact_keys(
  fact_id INTEGER PRIMARY KEY,
  nkey TEXT NOT NULL,
  kind TEXT NOT NULL DEFAULT ''
);
CREATE INDEX ix_fact_keys ON fact_keys(nkey);

-- сущности факта: коды моделей, адреса, пути, порты, цитаты
CREATE TABLE fact_entity(
  fact_id INTEGER NOT NULL,
  entity  TEXT NOT NULL,          -- нормализованный ключ, см. _enorm
  etype   TEXT NOT NULL DEFAULT '',
  weight  REAL NOT NULL DEFAULT 1.0,
  PRIMARY KEY (fact_id, entity)
) WITHOUT ROWID;
CREATE INDEX ix_fact_entity ON fact_entity(entity);

-- лексический поиск; content= значит «индексируй существующую таблицу»
CREATE VIRTUAL TABLE facts_fts USING fts5(
  text, topic, tags,
  content='facts', content_rowid='id',
  tokenize="unicode61 remove_diacritics 2"
);

-- векторы: rowid = facts.id, косинус считается в SQLite
CREATE VIRTUAL TABLE fact_vec USING vec0(
  fact_id INTEGER PRIMARY KEY, embedding float[1024]
);
```

Синхронизация FTS с основной таблицей — триггеры `facts_ai` / `facts_au` / `facts_ad`.
Ошибка в них означает тихую рассинхронизацию: `count(*)` у `facts` и `facts_fts`
обязан совпадать, иначе поиск врёт.

## Сущности

`fact_entity` — не «ещё один индекс текста», а третий канал поиска рядом с FTS и
вектором. Причина простая: FTS5 с `unicode61` делит `PF-450` по дефису на два
токена, поэтому запрос `PF450` его не находит никогда, а `_stems` режет основу до
четырёх символов и на кодах не спасает. Вектор на «PF450» против «PF-450» тоже
не помогает: эмбеддер считает это разными словами.

Что извлекается (`_entities`, регулярки, без моделей):

| тип | пример | вес |
|---|---|---|
| `code` | `AD5X`, `PF-450`, `bge_m3`, `P104-100` | 1.0 |
| `ip` | `192.168.88.161` (ровно 4 октета 0–255) | 1.0 |
| `path` | `C:\Users\boot8\work`, `/srv/contextd/context.db` | 1.0 |
| `hex` | `0x1f3a`, `67383ea31c21a16d` | 1.0 |
| `quoted` | «это дорого обходится» (2+ слова в кавычках) | 1.0 |
| `port` | только по слову «порт/port» или из `ip:port` | 0.5 |
| `name` | `Windows`, `Fusion` | 0.0 — только пишется |

Голые числа и единицы (`0.72`, `24 В`, `9212`) **не** извлекаются никогда: в
памяти десятки тысяч «60» и «24», а идентификаторов из них — единицы. Это главный
фильтр шума, и он важнее полноты.

Нормализация ключа: NFKC (полноширинные `ＡＤ５Ｘ` = `AD5X`) → `casefold` →
схлопывание пробелов. Для `code` дополнительно снимаются `-`, `_`, `.`:
`PF-450`, `PF450` и `pf_450` — один и тот же ключ. Для путей такое склеивание
запрещено: `/remember_bulk` и `/remember-bulk` — разные адреса.

`facts.ent_at` — отметка «сущности посчитаны», а не `NOT EXISTS` по таблице: у
факта может быть ноль сущностей, и тогда проверка на существование оставляла бы
его в очереди бэкфилла навсегда, заново сканируя всю базу каждый запуск.
Бэкфилл — `POST /entity_backfill`, батчами, идемпотентно.

Сущность, встречающаяся чаще 1 % базы (`ENT_MAX_DF`, по умолчанию 92), в канал
не идёт: «sqlite» или «contextd» есть везде и ничего не различает. Порог — жёсткое
число в SQL, а не вычисляемый вживую max-df: один запрос дешевле подзапроса.

## Почему так

- **`priority` в `facts`, не отдельной таблицей.** Приоритет нужен на каждом
  ранжировании; джойн ради одного числа — лишний.
- **`fact_keys` вместо индекса по выражению.** Ключ считается в Python (регулярки
  на `[ran tool: …]` в SQLite не сделать), поэтому лежит рядом и индексируется
  обычным индексом. Заодно даёт быстрый ответ «этот факт уже есть».
- **`vec0` отдельной виртуальной таблицей.** Векторы не мешают `VACUUM` и не
  раздувают основную таблицу; потерялись — `/reindex` досчитает.
- **`savepoints` нет, коммит на каждую запись.** Запись редкая (десятки в час),
  транзакции на пачку — оверинжиниринг.

## Срок жизни и ревью

Три колонки отвечают на разные вопросы, и путать их нельзя:

| Колонка | Вопрос | Что происходит |
|---|---|---|
| `invalid_at` | «это перестало быть правдой» | запись погашена новой версией, видна через `include_superseded` |
| `expires_at` | «это устарело само по себе» | не выдаётся, но лежит в базе; `include_expired` покажет |
| `review_after` | «это пора перепроверить» | выдаётся как обычно, но с `stale: true` |

TTL ставится по `kind` (переопределяется `ttl_days` или явным `expires_at` в
`/remember`). Значения — переменные окружения, не константы в коде:

| kind | TTL | ревью |
|---|---|---|
| `config`, `preference` | 90 дней | 30 дней |
| `discovery`, `pattern`, `decision` | 180 дней | 60 дней |
| `architecture`, `bugfix`, `policy` | 365 дней | 180 дней |
| `fact`, `constraint` | бессрочно | — |

`fact` и `constraint` намеренно без TTL: «сопло 0.6» и «в PG не писать пароли»
не протухают оттого, что прошёл год. Протухание — про состояния мира
(конфиг, версии, решения), а не про знание.

Старые записи при миграции TTL **не получают**: `expires_at` остаётся NULL.
Массовая простановка дат задним числом погасила бы разом часть памяти, которую
никто не просил трогать.

## Миграции

`init_db()` на старте: `executescript(SCHEMA)` и затем `_migrate()`. Правило,
которое стоит соблюдать, если добавляешь колонку:

1. `SCHEMA` дополняется **только** тем, что безопасно выполнить повторно на старой
   базе: `CREATE TABLE IF NOT EXISTS`, `CREATE INDEX IF NOT EXISTS`.
2. Новая колонка — `ALTER TABLE` внутри `_migrate()`, и **индекс по ней создаётся
   после** `ALTER TABLE`. Если положить `CREATE INDEX` в `SCHEMA`, он выполнится
   до миграции и упадёт с `no such column`, а сервис уйдёт в
   `Start request repeated too quickly`.
3. После миграции — проверка инвариантов: ключ для каждого факта есть, осиротевших
   ключей нет, `pinned` не ниже 100.

`_migrate()` идемпотентна и гоняется на каждом старте — это дешевле, чем таблица
версий схемы.

## Инварианты

```sql
select (select count(*) from facts) as facts,
       (select count(*) from facts_fts) as fts,
       (select count(*) from fact_keys) as keys;
-- три числа равны

select count(*) from fact_keys where fact_id not in (select id from facts);
-- 0

select count(*) from facts where priority not between 1 and 100;
-- 0
```

Про `fact_vec` — отдельный разговор.

## Известная утечка: векторы удалённых фактов

`vec0` не имеет колонки `fact_id` для `DELETE` — удалять надо по `rowid`. В
`/dedupe` и в старых миграциях удаление писалось как `DELETE FROM fact_vec WHERE
rowid IN (…)`, где подставлялись id **фактов**, а на боевой базе `rowid` вектора и
`fact_id` давно разошлись. Внутри `try/except: pass` это тихая утечка: факт удалён,
вектор остался.

Замер на 16.11.2026:

```
facts: 9 212      fact_vec: 31 388      «сирот»: 22 177
```

То есть в таблице векторов лежит втрое больше строк, чем фактов. На выдачу это
не влияет (поиск возвращает `fact_id`, которого уже нет в `facts`, такой хит
отбрасывается), но база растёт и `k = limit*2` может тратиться на мёртвые строки.

Лечение:

```sql
-- удалять по rowid, который равен fact_id только при чистой пересборке
DELETE FROM fact_vec WHERE fact_id NOT IN (SELECT id FROM facts);   -- не сработает
```

Правильный путь — пересборка таблицы (`INSERT INTO fact_vec_new … SELECT` из живых
фактов) или аккуратное удаление по `rowid` из `fact_vec_rowids`. В репозитории это
описано как **известное ограничение**, код не менялся: на текущих объёмах выдача
не страдает, а массовую уборку без бэкапа делать нельзя.

## Размеры и рост

| Часть | Объём |
|---|---|
| `facts` (тексты, 9 212 шт.) | ~15 МБ |
| `facts_fts` | ~10 МБ |
| `fact_vec` (31 388 × 1024 float32) | ~128 МБ |
| служебное SQLite | остальное |

Векторы — самая тяжёлая часть. 22 177 сирот — это ~90 МБ, которые можно вернуть
пересборкой.

## Бэкап и восстановление

```bash
# горячий бэкап без остановки сервиса
sqlite3 /srv/contextd/context.db ".backup /srv/contextd/backups/ctx-$(date +%F).db"
# восстановление
systemctl stop contextd
cp /srv/contextd/backups/ctx-2026-11-16.db /srv/contextd/context.db
systemctl start contextd
```

Копирование файла на живой базе без `.backup` тоже обычно работает (WAL), но
`.backup` не даёт поймать половину транзакции. Перед `/dedupe?apply=true`,
`/reindex` и любым `UPDATE` пачкой — бэкап обязателен.
