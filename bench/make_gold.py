#!/usr/bin/env python3
"""Собрать gold-набор для bench/recall_bench.py из живой памяти contextd.

Зачем генератор, а не ручной список: ручной набор из 12 кейсов проверяет
механику, но не качество поиска на боевой базе. Здесь корпус фактов берётся
из самого /recall (широкий budget, без протухших и погашенных записей), а
иголки выбираются кодом по критерию редкости — глазами такую проверку не
сделать.

Как строится кейс:
  1. Корпус — все факты, пришедшие по набору тематических запросов
     (кэш в bench/corpus-cache.json, повторный запуск API не дёргает).
  2. Иголка — токен из первых 200 символов факта (recall_bench.py режет текст
     по 250 символам, и иголка ближе к концу обрезки давала бы несправедливый
     MISS). Токен должен встречаться ровно в одном факте корпуса; кандидаты с
     2 вхождениями допускаются, больше — отбрасываются как двусмысленные.
  3. Запрос q — вопрос из значимых слов того же факта, БЕЗ иголки.
     Проверка «needle не подстрока q» выполняется кодом, не на глаз.
  4. Факты с паролями/токенами/ключами в корпус не попадают вовсе, чтобы
     секреты не утекли в gold-файл.
  5. Отсев недостижимых: факт, который не поднимается даже запросом из одной
     иголки (limit=5, budget=400 — настройки бенча), в кейсы не идёт. Такой
     факт режут dedup/per_topic/бюджет, и провал на нём меряет не поиск, а
     фильтры выдачи. Результат проверки кэшируется в corpus-cache.json
     ("reachable"), так что повторный запуск не тратит запросы.

Квоты по видам (KIND_QUOTA) не дают скилам вытеснить прозаические записи:
skill — 881 факт корпуса против 51 fact / 33 settings / 28 decision / 21
constraint, без квот набор получался на 92% из чанков документации.
Порядок фиксирован --seed (по умолчанию 20261201), выборка воспроизводима.

Отрицательные кейсы (bench/gold-negative.json) — отдельный файл, потому что
у них другая механика: правильный ответ — «в памяти этого нет». Мешать их с
[{q, needle}] нельзя, иначе recall_bench.py начнёт считать их промахами.
Кормятся они ключом --noise:

    python bench/recall_bench.py --gold bench/gold-200.json \\
        --noise "$(python -c 'import json;print(json.load(open("bench/gold-negative.json"))[0])')"

Смысл отрицательных кейсов — ловить ложные попадания: поиск, который на
любой запрос возвращает пять записей с ненулевым скором, на золотом наборе
выглядит хорошо, а на вопросах вне базы — плохо.

    ./.venv/Scripts/python.exe bench/make_gold.py            # из кэша
    ./.venv/Scripts/python.exe bench/make_gold.py --refresh  # перечитать API
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recall_bench import recall, token_from_env_file  # noqa: E402  (та же логика токена/HTTP)

HARVEST_QUERIES = [
    # железо и сеть
    "сервер", "блок питания", "видеокарта", "оперативная память", "диск nvme",
    "микротик", "роутер", "ip адрес", "порт", "vlan", "dns", "dhcp", "ssh",
    # инфраструктура
    "vps", "xray", "туннель", "домен", "nginx", "docker", "nextcloud", "webdav",
    "forgejo", "бэкап", "systemd", "логи",
    # печать и CAD
    "сопло", "petg", "orca", "первый слой", "стол", "экструдер", "прошивка",
    "solidcraft", "fusion", "cad", "модель", "stl",
    # разработка
    "laravel", "php", "flutter", "dart", "nuxt", "vue", "python", "rust",
    "тест", "миграция", "api", "токен доступа", "бенч", "recall", "эмбеддинг",
    "bge-m3", "sqlite", "индекс", "вектор", "поиск",
    # агенты и инструменты
    "hermes", "opencode", "claude", "codex", "скил", "агент", "mcp",
    # быт и работа
    "работа", "задача", "бюджет", "деньги", "отпуск", "дом", "машина",
    "здоровье", "еда", "камера", "видео", "youtube", "музыка",
    # прозаические записи: решения, настройки, правила, документация
    "решили", "решение", "настройка", "конфиг", "параметр", "правило",
    "нельзя", "инструкция", "документация", "readme", "заметка", "итог",
    "вывод", "причина", "ошибка", "проблема", "важно", "почему",
    # железо и быт: именно эти записи чаще лежат в kind=fact, а не в скилах
    "цена", "стоимость", "купил", "заказал", "доставка", "материнская плата",
    "процессор", "кулер", "вентилятор", "температура", "тариф", "провайдер",
    "скорость", "коммутатор", "ибп", "розетка", "корпус", "версия",
]

# код в корпус идёт (нужен для проверки редкости иголок), но кейсы из него не
# строятся: это дампы файлов, по ним не сформулировать человеческий вопрос.
KEEP_KINDS = {"fact", "decision", "constraint", "settings", "skill", "code"}
CASE_KINDS = {"fact", "decision", "constraint", "settings", "skill"}
# квоты: иначе скилы (804 факта в корпусе) вытесняют 110 прозаических записей
KIND_QUOTA = {"fact": 40, "settings": 20, "decision": 20, "constraint": 15}

WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9][A-Za-zА-Яа-яЁё0-9_.:+/-]*")
STRIP = ".,:;/"

STOP = set("""
и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только
ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или ни
быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где
есть надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под будет ж
тогда кто этот того потому этого какой совсем ним здесь этом один почти мой тем чтобы нее
сейчас были куда зачем всех никогда можно при наконец два об другой хоть после над больше
тот через эти нас про всего них какая много разве три эту моя впрочем хорошо свою этой
перед иногда лучше чуть том нельзя такой им более всегда конечно всю между
который которая которые которое этом эта эти этого эту этот
what when where which about should could would please there their these those have from with your mine
про это этот эта эти всё все тоже также либо очень нужно нужен нужна сейчас теперь значит
делать сделал сделано делал стоит стоил тянет тянет работает работал работает поставил
купил включил выключил взял дал сказал говорит писал написал пришёл пришел пошёл пошел
""".split())

VERBISH = set("""
тянет работает поставил купил включил выключил взял дал сказал говорит писал написал
пришёл пришел пошёл пошел стоит ставим ставить делаем делать сделал сделали надо нужно
можно нельзя хочет хотел думаю думал помню знаю вижу смотрю проверил проверять
оказалось получилось пришлось удалось хватает нехватает
""".split())

SECRET_RE = re.compile(
    r"(passw|passwd|парол|secret|token|api[_-]?key|apikey|private[_-]?key|"
    r"authorization|bearer|ghp_|sk-[a-z0-9]{8,}|BEGIN [A-Z ]*PRIVATE KEY)",
    re.IGNORECASE)


def is_secret(text: str) -> bool:
    if SECRET_RE.search(text):
        return True
    # длинные base64/hex-подобные куски без пробелов — почти всегда ключ
    for tok in text.split():
        if len(tok) >= 32 and re.fullmatch(r"[A-Za-z0-9+/=_-]+", tok):
            return True
    return False


def norm_tokens(text: str) -> list[str]:
    out = []
    for m in WORD_RE.finditer(text or ""):
        t = m.group(0).strip(STRIP)
        if t:
            out.append(t)
    return out


def load_cache(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if data.get("facts"):
            return data
    except (OSError, ValueError):
        pass
    return None


def harvest(base: str, token: str, cache_path: str, refresh: bool) -> dict:
    cached = None if refresh else load_cache(cache_path)
    if cached:
        print(f"корпус из кэша: {len(cached['facts'])} фактов, {len(cached['queries'])} запросов")
        return cached

    facts: dict[int, dict] = {}
    used_queries: list[str] = []
    for i, q in enumerate(HARVEST_QUERIES, 1):
        try:
            body, _ms = recall(base, token, q, {
                "limit": 50, "budget": 8000, "per_topic": 50, "dedup": "false",
                "max_chars": 600, "include_superseded": "false",
                "include_expired": "false",
            })
        except Exception as exc:  # noqa: BLE001
            print(f"  [{i}/{len(HARVEST_QUERIES)}] {q!r}: ошибка {exc}", file=sys.stderr)
            continue
        used_queries.append(q)
        got = 0
        for it in body.get("items") or []:
            if it.get("kind") not in KEEP_KINDS:
                continue
            if is_secret(it.get("text") or ""):
                continue
            if int(it["id"]) in facts:
                continue
            facts[int(it["id"])] = {
                "id": int(it["id"]), "topic": it.get("topic") or "",
                "kind": it.get("kind") or "", "text": it.get("text") or "",
                "tags": it.get("tags") or "",
            }
            got += 1
        print(f"  [{i}/{len(HARVEST_QUERIES)}] {q!r}: +{got}, всего {len(facts)}")

    data = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "note": "корпус /recall, секретные факты отброшены",
            "queries": used_queries, "facts": list(facts.values())}
    with open(cache_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
    print(f"корпус сохранён: {cache_path} ({len(facts)} фактов)")
    return data


def corpus_index(facts: list[dict]) -> tuple[dict[str, int], list[str]]:
    """Точная частота токенов (по вхождению токена) + haystack каждого факта."""
    freq: collections.Counter = collections.Counter()
    hays = []
    for f in facts:
        hay = (f["text"] + " " + f["topic"]).casefold()
        hays.append(hay)
        for t in set(norm_tokens(hay)):
            freq[t] += 1
    return freq, hays


BAD_END = ("ться", "тся", "лся", "лась", "ать", "ять", "ить", "еть", "ал", "ял",
           "ил", "ло", "ли", "ут", "ют", "ует", "оет", "ешь", "ишь", "ющий",
           "вший", "ший", "ая", "яя", "ое", "ее", "ыми", "ими", "его", "ому",
           "ый", "ий", "ой", "ых", "им", "ым", "ого", "ые", "ие")


def looks_like_word(tok: str) -> bool:
    low = tok.casefold()
    if len(low) < 4 or len(low) > 24 or low in STOP or low in VERBISH:
        return False
    if "/" in low or "\\" in low:
        return False
    if low.endswith(BAD_END):
        return False
    return True


def entity_score(tok: str) -> int:
    s = 0
    if any(c.isdigit() for c in tok):
        s += 3
    if re.search(r"[A-Za-z]", tok):
        s += 2
    if tok[:1].isupper():
        s += 1
    if len(tok) >= 7:
        s += 1
    return s


def needle_candidates(f: dict, freq: collections.Counter) -> list[tuple[float, str]]:
    text = f["text"]
    head = text[:250]
    out: list[tuple[float, str]] = []
    seen = set()
    for pos, tok in enumerate(norm_tokens(head)):
        t = tok.casefold()
        if t in seen or t in STOP or len(t) < 4 or len(t) > 34 or not looks_like_word(tok):
            continue
        seen.add(t)
        if t not in text.casefold():
            continue
        score = 0.0
        if freq.get(t, 0) == 1:
            score += 6
        elif freq.get(t, 0) == 2:
            score += 2
        else:
            continue
        score += min(entity_score(tok), 5)
        if pos < 12:
            score += 1
        out.append((score, t))
    out.sort(key=lambda x: -x[0])
    return out


def q_words(f: dict, needle: str, freq: collections.Counter, rnd: random.Random) -> list[str]:
    words, seen = [], set()
    for tok in norm_tokens(f["text"][:400]):
        t = tok.strip(STRIP)
        low = t.casefold()
        if low in seen or not looks_like_word(t):
            continue
        if re.fullmatch(r"[0-9.,+%/-]+", low):  # «1.47» и «18000+» — не тема вопроса
            continue
        if needle in low or low in needle:
            continue
        seen.add(low)
        words.append(t)
    # сначала сущности (коды, латиница, имена), внутри — редкие
    words.sort(key=lambda w: (-entity_score(w), freq.get(w.casefold(), 0), -len(w)))
    pick = [w for w in words if entity_score(w) >= 1][:3] or words[:2]
    rnd.shuffle(pick)
    return pick[:2] if len(pick) >= 2 else pick[:1]


TEMPLATES_2 = [
    "что известно про {a} и {b}",
    "как обстоит дело с {a} и {b}",
    "что было решено по {a} и {b}",
    "какие детали важны про {a} и {b}",
    "напомни, что писали про {a} и {b}",
    "что важно знать про {a} и {b}",
]
TEMPLATES_1 = [
    "что известно про {a}",
    "напомни, что писали про {a}",
    "какие детали важны про {a}",
    "что важно знать про {a}",
]


def make_q(f: dict, needle: str, ws: list[str], rnd: random.Random) -> str:
    skill = f["topic"].split("/", 1)[1] if f["topic"].startswith("skill/") else ""
    # Половина вопросов — «что в скиле X про Y», половина — только по значимым
    # словам. Иначе каждый skill-кейс упирается в per_topic=2 и меряет не
    # ранжирование, а лимит на тему.
    if skill and needle not in skill.casefold() and ws and rnd.random() < 0.5:
        tpl = rnd.choice([
            f"что в скиле {skill} сказано про {{a}}",
            f"что написано в скиле {skill} про {{a}}",
        ])
        return tpl.format(a=ws[0])
    tpls = TEMPLATES_2 if len(ws) >= 2 else TEMPLATES_1
    return rnd.choice(tpls).format(a=ws[0], b=ws[1] if len(ws) > 1 else "")



def build_cases(facts: list[dict], target: int, seed: int) -> tuple[list[dict], dict]:
    freq, hays = corpus_index(facts)
    rnd = random.Random(seed)
    stats = collections.Counter()
    cases: list[dict] = []
    seen_q: set[str] = set()
    used_needles: set[str] = set()
    used_facts: set[str] = set()

    order = [f for f in facts if f["kind"] in CASE_KINDS]
    if len(order) < target:
        stats["мало прозаических фактов"] += 1
    rnd.shuffle(order)

    def attempt(max_hits: int, cap: int, pool: list[dict]) -> None:
        for f in pool:
            if len(cases) >= cap:
                break
            key = (f["kind"], f["topic"], f["text"][:120])
            if key in used_facts:
                continue
            cands = needle_candidates(f, freq)
            if not cands:
                stats["нет редкого токена"] += 1
                continue
            for _score, nd in cands[:6]:
                if len(cases) >= cap:
                    break
                if nd in used_needles:
                    continue
                hits = sum(1 for h in hays if nd in h)
                if hits > max_hits:
                    stats[f"иголка в >{max_hits} фактах"] += 1
                    continue
                # иголка обязана быть в первых 200 символах: bench режет текст
                # до 250 и по границе слова, иначе промах будет из-за обрезки
                if nd not in f["text"][:200].casefold():
                    stats["иголка за пределами 200 символов"] += 1
                    continue
                ws = q_words(f, nd, freq, rnd)
                if not ws:
                    stats["нет слов для запроса"] += 1
                    continue
                q = re.sub(r"\s+", " ", make_q(f, nd, ws, rnd)).strip()
                if nd in q.casefold():
                    stats["иголка попала в q"] += 1
                    continue
                if q.casefold() in seen_q:
                    stats["дубль q"] += 1
                    continue
                cases.append({"q": q, "needle": nd})
                seen_q.add(q.casefold())
                used_needles.add(nd)
                used_facts.add(key)
                break

    # первый проход — только однозначные иголки; второй добирает до цели
    # кейсами, где иголка встречается ровно в двух фактах (предел, заданный
    # приёмкой; такие кейсы слабее, поэтому идут в конец набора).
    by_kind: dict[str, list[dict]] = {}
    for f in order:
        by_kind.setdefault(f["kind"], []).append(f)

    # сначала квоты по видам (прозаические записи не должны утонуть в скилах),
    # потом добираем скилами, затем любыми оставшимися уникальными иголками
    for kind, quota in KIND_QUOTA.items():
        attempt(1, len(cases) + quota, by_kind.get(kind, []))
    attempt(1, target, by_kind.get("skill", []))
    attempt(1, target, order)
    if len(cases) < target:
        attempt(2, target, order)

    return cases, dict(stats)


def recall_hits_needle(base: str, token: str, needle: str) -> bool:
    """Достижим ли факт с иголкой при настройках самого бенча (limit=5, budget=400).

    Если запрос из одной иголки не поднимает факт, то никакой человеческий q его
    не поднимет: запись режет dedup/per_topic/бюджет. Такой кейс меряет не поиск,
    а фильтры выдачи, поэтому в набор не идёт.
    """
    try:
        body, _ms = recall(base, token, needle, {"limit": 5, "budget": 400})
    except Exception:  # noqa: BLE001
        return False
    for it in body.get("items") or []:
        if needle.casefold() in (it.get("text", "") + " " + it.get("topic", "")).casefold():
            return True
    return False


NEGATIVE = [
    ("сколько стоит подписка на Notion для команды", ["notion"]),
    ("какой пароль от банкомата Сбербанка в Самаре", ["сбербанка", "самаре"]),
    ("какой ip у кофемашины в кипрском офисе", ["кофемашины", "кипрском"]),
    ("что за процессор у синтезатора Roland Fantom", ["roland", "fantom"]),
    ("как настроить спутниковую антенну Триколор", ["триколор", "спутниковую"]),
    ("сколько дней отпуска в компании Кромвель", ["кромвель"]),
    ("какой рост у барабанщика Metallica", ["metallica"]),
    ("как сварить ризотто с белыми грибами", ["ризотто"]),
    ("где купить билеты на фестиваль Усадьба Джаз", ["усадьба", "джаз"]),
    ("какой пробег у Лады Весты", ["веста", "весте", "весту", "весты"]),
    ("что за болезнь у кота Барсика", ["барсика"]),
    ("какой курс евро в обменнике на Арбате", ["арбате"]),
    ("как зовут тренера по плаванию в бассейне Чайка", ["чайка", "чайке"]),
    ("сколько стоит тонна щебня в Подольске", ["щебня", "подольске"]),
    ("какой пароль от wi-fi в кафе Шоколадница", ["шоколадница", "шоколаднице"]),
    ("что за сорт чая пуэр из юньнани", ["пуэр", "юньнани"]),
    ("как починить замок зажигания на скутере Honda Dio", ["honda", "dio", "скутере"]),
    ("какой диплом у режиссёра фильма Солярис", ["солярис"]),
    ("сколько этажей в отеле Космос на вднх", ["космос"]),
    ("что за порода у собаки по кличке Бублик", ["бублик", "бублика"]),
    # запасные, если основные термины вдруг найдутся в базе
    ("какой распев у хора Пятницкого", ["пятницкого"]),
    ("сколько калорий в пирожном картошка", ["картошка"]),
    ("что за двигатель у мотоблока Нева", ["мотоблока", "нева"]),
    ("какой тираж у журнала Мурзилка", ["мурзилка", "мурзилке"] ),
]


def build_negatives(facts: list[dict], base: str, token: str, want: int = 20) -> tuple[list[str], list[dict]]:
    hays = [(f["text"] + " " + f["topic"]).casefold() for f in facts]

    def present(term: str, hay: str) -> bool:
        # целое слово, иначе «нева» ловится внутри «неважно»
        return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", hay) is not None

    out, report = [], []
    for q, terms in NEGATIVE:
        if len(out) >= want:
            break
        if any(present(t, h) for t in terms for h in hays):
            continue
        try:
            body, _ms = recall(base, token, q, {"limit": 5, "budget": 400})
        except Exception as exc:  # noqa: BLE001
            print(f"  отрицательный {q!r}: ошибка {exc}", file=sys.stderr)
            continue
        items = body.get("items") or []
        if any(present(t, (it.get("text", "") + " " + it.get("topic", "")).casefold())
               for it in items for t in terms):
            continue  # ответ в базе всё-таки есть — не отрицательный кейс
        top = items[0]["score"] if items else None
        out.append(q)
        report.append({"q": q, "items": len(items), "top_score": top})
    return out, report


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("CONTEXTD_URL", "http://192.168.88.161:8090"))
    ap.add_argument("--token", default=os.environ.get("CONTEXTD_TOKEN", ""))
    ap.add_argument("--env-file", default=os.path.expanduser("~/.hermes_srv_ai.env"))
    ap.add_argument("--cache", default=os.path.join(here, "corpus-cache.json"))
    ap.add_argument("--out", default=os.path.join(here, "gold-200.json"))
    ap.add_argument("--negative-out", default=os.path.join(here, "gold-negative.json"))
    ap.add_argument("--target", type=int, default=220)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    token = args.token or token_from_env_file(args.env_file)
    if not token:
        print("нет токена: --token, CONTEXTD_TOKEN или CTXD_TOKEN= в --env-file", file=sys.stderr)
        return 2
    base = args.url.rstrip("/")

    corpus = harvest(base, token, args.cache, args.refresh)
    facts = corpus["facts"]
    if len(facts) < 400:
        print(f"корпус мал: {len(facts)} < 400 — добавь запросов в HARVEST_QUERIES", file=sys.stderr)

    cand_cases, stats = build_cases(facts, int(args.target * 1.9) + 10, args.seed)

    # Отсев недостижимых: факт, который не поднимается даже запросом из одной
    # иголки, не может быть честно провален человеческим q.
    reach = corpus.setdefault("reachable", {})
    checked = 0
    for c in cand_cases:
        nd = c["needle"]
        if nd not in reach:
            reach[nd] = recall_hits_needle(base, token, nd)
            checked += 1
    if checked:
        with open(args.cache, "w", encoding="utf-8") as fh:
            json.dump(corpus, fh, ensure_ascii=False, indent=1)
    unreachable = [c for c in cand_cases if not reach.get(c["needle"])]
    stats["недостижима даже по иголке"] = len(unreachable)
    cases = [c for c in cand_cases if reach.get(c["needle"])][:args.target]
    if len(cases) < args.target:
        print(f"кейсов меньше цели: {len(cases)} < {args.target}", file=sys.stderr)

    negatives, neg_report = build_negatives(facts, base, token)

    # ---- самопроверки, те же числа, что требует приёмка ----
    bad_sub = [c for c in cases if c["needle"].casefold() in c["q"].casefold()]
    qs = [c["q"].casefold() for c in cases]
    dup_q = len(qs) - len(set(qs))
    covered = {c["needle"] for c in cases}

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(cases, fh, ensure_ascii=False, indent=1)
    with open(args.negative_out, "w", encoding="utf-8") as fh:
        json.dump(negatives, fh, ensure_ascii=False, indent=1)

    kinds = collections.Counter(f["kind"] for f in facts)
    print(f"\nкорпус: {len(facts)} фактов, темы: {len({f['topic'] for f in facts})}, kinds: {dict(kinds)}")
    print(f"кейсов: {len(cases)} (цель {args.target}), уникальных иголок: {len(covered)}")
    print(f"отброшено/причины: {stats}")
    print(f"проверки: needle⊂q = {len(bad_sub)}, дубли q = {dup_q}, без q/needle = "
          f"{sum(1 for c in cases if not c.get('q') or not c.get('needle'))}")
    print(f"отрицательных: {len(negatives)} → {args.negative_out}")
    for r in neg_report:
        print(f"  absent: {r['q']} → items={r['items']} top={r['top_score']}")
    print(f"gold: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
