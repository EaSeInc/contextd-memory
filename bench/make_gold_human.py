#!/usr/bin/env python3
"""Человеческий gold-набор для bench/recall_bench.py: вопросы написаны руками.

Зачем отдельный файл. bench/gold-200.json собран генератором: вопрос там —
шаблон («что известно про {a} и {b}»), а иголка — редкий токен того же факта.
Такой набор меряет не поиск, а собственную шаблонную генерацию: на
{"q": "как обстоит дело с IPv4 и IPv6", "needle": "vps-9aa4b36a"} человек,
знающий тему, не задаст вопрос про vps-9aa4b36a никогда.

Здесь наоборот: факт выбран за то, что он несёт конкретное знание (тема, вид,
суть), а вопрос сформулирован по смыслу — так, как его задал бы человек,
который знает тему, но не знает этого факта. Иголка в вопросе не упоминается
ни целиком, ни частями; проверка кодовая, не на глаз.

Таблица ниже — источник правды. gold-human.json генерируется из неё:

    ./.venv/Scripts/python.exe bench/make_gold_human.py --emit
    ./.venv/Scripts/python.exe bench/make_gold_human.py --check

--check прогоняет по каждому кейсу четыре обязательные проверки и печатает
числа:

  1. иголка не подстрока q (casefold);
  2. грубые стемы q (обрезка до 4-5 символов, как в сервере) не содержат
     иголку целиком;
  3. иголка встречается ровно в одном факте корпуса bench/corpus-cache.json
     (и это именно тот факт, для которого писался вопрос);
  4. q — одно предложение, 5-14 слов, кончается вопросом или императивом.

Дополнительно (числом, не молча): иголка обязана лежать в первых 200 символах
факта — recall_bench.py получает текст обрезанным, и иголка за границей обрезки
давала бы несправедливый MISS; и распределение по kind не должно превышать
40 % на вид.

Сети скрипт не касается, токенов не требует: корпус уже лежит в
bench/corpus-cache.json.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus-cache.json")
OUT = os.path.join(HERE, "gold-human.json")

# (q, needle, kind, fact_id, why)
# why — зачем кейс в наборе: какую связку «вопрос знающего тему -> конкретный
# факт» он проверяет. Если why приходится высасывать из пальца, кейс в набор
# не идёт.
CASES: list[tuple[str, str, str, int, str]] = [
    # ---- fact ----
    ("какой порт отдаёт файловый доступ на домашнем сервере?",
     "Nextcloud WebDAV 8085", "fact", 15496,
     "порты srv-ai спрашивают именно про доступ к файлам; ответ — 8085"),
    ("сколько памяти и диска у нового сербского VPS?",
     "961 МБ RAM", "fact", 7640,
     "железо свежего VPS: 961 МБ и 14 ГБ — вопрос про ресурсы машины"),
    ("почему у сервера нет глобального адреса IPv6, хотя он включён?",
     "2a0c:dd80:2000::/48", "fact", 6770,
     "классическая ловушка: протокол включён, адреса нет; факт объясняет RA"),
    ("почему видео на порносайте не играется, хотя страницы открываются?",
     "25-40%", "fact", 57644,
     "симптом «страницы есть, HLS нет» ведёт прямо к DPI по SNI"),
    ("сколько трафика уже израсходовал сербский сервер?",
     "37.97", "fact", 20211,
     "расход по лимиту 1 ТБ — числовой факт с единственным ответом"),
    ("где на сервере лежат данные rustdesk и какие порты открыты?",
     "hbbs/hbbr", "fact", 42360,
     "человек ищет, куда RustDesk-сервер положил файлы и что проброшено"),
    ("какой размер стола у принтера в OrcaSlicer?",
     "220x220x220", "fact", 57,
     "габарит стола AD5X — вопрос новичка, ответ в одном факте"),
    ("где лежат картинки превью в галерее просмотрщика STL?",
     "web/thumbs", "fact", 60636,
     "вопрос по конкретной папке галереи, а не про просмотрщик вообще"),
    ("что за headless-браузер на Rust тестировали на Windows?",
     "v0.2.7", "fact", 62508,
     "Obscura против Chrome по памяти: 120 МБ против 640 — факт с цифрами"),
    ("сколько времени займёт первичная индексация нескольких тысяч чанков?",
     "4500", "fact", 4358,
     "скорость эмбеддера 5.3 текста/с -> 25 минут на 4500 чанков"),
    ("почему отладка по сети на телевизоре не подтверждается, хотя диалог был?",
     "adbd", "fact", 33436,
     "симптом сломанного диалога ADB — вопрос про adbd, не про ADB вообще"),
    ("какими ключами в профиле станка задаются лимиты скорости и ускорения?",
     "machine_max_speed_x/y/z/e", "fact", 162197,
     "имена ключей machine-профиля Orca и несуществующий feedrate"),
    ("какая версия приложения YouTube TV стоит на телевизоре?",
     "7.32.300", "fact", 61947,
     "версия пакета youtube.tv — проверяемый факт, а не список пакетов"),
    ("почему подписка пишет Package Ended, хотя трафик не расходовали?",
     "usage_limit_GB", "fact", 12369,
     "ноль в usage_limit_GB читается как безлимит — типичная ошибка"),
    ("какими параметрами задаётся подложка первого слоя поддержки?",
     "basePadExpandMm", "fact", 150640,
     "два параметра расширения и шага подложки в src/support.js"),

    # ---- settings ----
    ("что проверяет сторож сети и как часто он это делает?",
     "enp3s0/адрес", "settings", 23293,
     "net-watchdog.timer: список проверок и минута между прогонами"),
    ("как переводятся описания скилов в интерфейсе Hermes?",
     "YAML-frontmatter", "settings", 16,
     "локализация скилов идёт полем description в frontmatter, не словарём"),
    ("какой pressure advance стоит у ABS в Orca?",
     "0.038", "settings", 163791,
     "числовой параметр одного пресета — вопрос с точным ответом"),
    ("какие температуры сопла в пресете НИТ PETG?",
     "230/230/230/230/230/230", "settings", 163798,
     "шесть слотов одного пресета: 230 сопло / 240 первый слой"),
    ("какое ускорение стоит у принтера с соплом 0.6?",
     "20000/20000", "settings", 163789,
     "ускорение X/Y в machine-профиле 0.6 — 20000 в обоих режимах"),
    ("какой офсет первого слоя оказался рабочим, а какие пережимали?",
     "0.05/+0.08", "settings", 35300,
     "рабочий Z-офсет +0.11 и границы, где слой пережат/недолит"),
    ("откуда взяли шесть проектных скилов для работы?",
     "Desktop/skills", "settings", 20,
     "источник установки проектных скилов — путь на рабочем столе"),
    ("сколько фактов подмешивает ctxagent в ответ?",
     "топ-4", "settings", 71,
     "бюджет /ask: четыре факта по 280 символов"),
    ("как померить сечение STL без внешних библиотек?",
     "numpy-only", "settings", 16308,
     "section_probe.py: замер на одном numpy, гейт призматичности"),

    # ---- decision ----
    ("какие CDN пришлось завернуть через VPS из-за квоты провайдера?",
     "xv-ru.com", "decision", 57876,
     "правило 8 tun-client.json: phncdn, vidb365, xv-ru идут через VPS"),
    ("почему codepen так и не открывается, хотя трафик идёт через VPS?",
     "tun-client.json.bak-20261120-010140", "decision", 58281,
     "транспорт есть, но Cloudflare отдаёт managed challenge с адреса VPS"),
    ("как разведён российский трафик в xray на сервере?",
     "12-13", "decision", 10704,
     "правила ru_auto до сербского outbound: .ru и geoip:ru идут напрямую"),
    ("куда складывать скрипты SolidCraft и чем их запускать?",
     "srv/models/cad", "decision", 4,
     "каталог моделей и команда запуска — решение по раскладке"),
    ("почему LoRA нельзя встроить в ядро contextd?",
     "HTTP-вызовы", "decision", 164597,
     "в ядре только HTTP-вызовы эмбеддера, LoRA — внешним сервисом"),
    ("откуда в gcode берётся ограничение ускорения 2000?",
     "5322", "decision", 162202,
     "потолок machine_max_acceleration_y в профиле, а не в процессе"),
    ("где живёт форк support-fins и что в нём сейчас в работе?",
     "live-версия", "decision", 55091,
     "support-fins: только live-версия web/, Orca-плагин заморожен"),
    ("почему первый слой PETG вышел браком при системном пресете?",
     "50/инфилл", "decision", 60784,
     "системный пресет 50/80 мм/с вместо пользовательского 15/20 — причина"),

    # ---- constraint ----
    ("как откатить LAN-транзит на прежнюю схему?",
     "dns-server", "constraint", 12629,
     "откат: сеть микрота на .1, остановка xray-xtun и dnsmasq"),
    ("почему серверу достаётся шлюз роутера, а не он сам?",
     "DHCP-опции", "constraint", 12628,
     "персональные DHCP-опции на lease srv-ai, иначе сервер — свой шлюз"),
    ("почему Hiddify не поднимается после установки nginx?",
     "sites-enabled/default", "constraint", 9310,
     "haproxy обязан занять 80, default-сайт nginx отправляет его в рестарт"),
    ("что отвечает Cloudflare, когда я пробую открыть codepen?",
     "Cf-Mitigated", "constraint", 58426,
     "заголовок Cf-Mitigated: challenge и Ray ID вместо страницы"),
    ("почему на первом слое появляются наплывы и перелив?",
     "1.77-1.89", "constraint", 54315,
     "разброс диаметра катушки 1.77-1.89 даёт подачу 100-114 %"),
    ("почему стол для текстурированного PEI греется не до той температуры?",
     "cool/hot/textured/eng", "constraint", 54038,
     "нужны температуры всех пластин, иначе PEI берёт дефолт 80"),
    ("почему вторая модель на карте отвечает восемь секунд вместо одной?",
     "GGUF-модели", "constraint", 69,
     "две GGUF на одной RX 550 4 ГБ душат друг друга"),
    ("почему длинный чанк падает с ошибкой too large?",
     "hex-цвета", "constraint", 4389,
     "512 токенов у bge-m3, плотный код и hex дают 0.6 символа на токен"),
]

WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9][A-Za-zА-Яа-яЁё0-9_.:+/-]*")
STRIP = ".,:;!?/«»\"'()"
QUESTION_WORDS = {"как", "какой", "каким", "какими", "какая", "какие", "какое", "каком", "каких",
                  "где", "когда", "сколько", "почему", "зачем", "что", "чем",
                  "кто", "куда", "откуда", "чей"}
IMPERATIVES = {"напомни", "скажи", "покажи", "найди", "перечисли", "объясни",
               "подскажи", "сравни"}
# шаблоны генератора gold-200.json: набор не должен на них съезжать
TEMPLATES = ("что известно про", "как обстоит дело", "что было решено по",
             "какие детали важны", "что важно знать", "напомни, что писали",
             "что писали про")
SECRET_RE = re.compile(
    r"(passw|passwd|парол|secret|token|api[_-]?key|apikey|private[_-]?key|"
    r"authorization|bearer|ghp_|sk-[a-z0-9]{8,}|BEGIN [A-Z ]*PRIVATE KEY)",
    re.IGNORECASE)


def norm_words(text: str) -> list[str]:
    return [m.group(0).strip(STRIP) for m in WORD_RE.finditer(text or "")
            if m.group(0).strip(STRIP)]


def stems(words: list[str]) -> list[str]:
    """Грубая обрезка как в сервере: len>=6 -> 5 символов, иначе 4."""
    return [(w.casefold()[:5] if len(w) >= 6 else w.casefold()[:4]) for w in words]


def load_corpus(path: str = CORPUS) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)["facts"]


def check_case(case: dict, corpus: list[dict]) -> list[str]:
    q, needle, fact_id = case["q"], case["needle"], case.get("fact_id")
    errs: list[str] = []
    ql, nl = q.casefold(), needle.casefold()

    # 1. иголка не подстрока q
    if nl in ql:
        errs.append("1+иголка⊂q")
    # 2. стемы q не содержат иголку целиком
    bad_stems = [s for s in stems(norm_words(q)) if nl in s and len(s) >= 4]
    if bad_stems and " " not in nl:
        errs.append(f"2+иголка в стемах {bad_stems[:3]}")

    # 3. иголка ровно в одном факте корпуса и это нужный факт
    hits = [f for f in corpus
            if nl in (f["text"] + " " + f["topic"]).casefold()]
    if len(hits) != 1:
        errs.append(f"3+иголка в {len(hits)} фактах {[f['id'] for f in hits[:4]]}")
    elif fact_id is not None and int(hits[0]["id"]) != int(fact_id):
        errs.append(f"3+иголка у факта {hits[0]['id']}, ждали {fact_id}")

    # 4. одно предложение, 5-14 слов, вопрос/императив
    words = norm_words(q)
    if not (5 <= len(words) <= 14):
        errs.append(f"4+слов {len(words)}")
    masked = re.sub(r"(?<=\d)[.,](?=\d)", "_", q.strip())
    if re.search(r"[.!?]", masked[:-1]):
        errs.append("4+не одно предложение")
    first = words[0].casefold() if words else ""
    if not (q.rstrip().endswith("?") or first in IMPERATIVES):
        errs.append("4+не кончается вопросом")
    if first not in QUESTION_WORDS and first not in IMPERATIVES:
        errs.append(f"4+начало {first!r}")
    if any(t in ql for t in TEMPLATES):
        errs.append("4+шаблон генератора")

    # 5. иголка в первых 200 символах своего факта (иначе MISS из-за обрезки)
    fact = next((f for f in corpus if int(f["id"]) == fact_id), None) if fact_id else None
    if fact is None:
        errs.append("5+факт не найден в корпусе")
    elif nl not in fact["text"][:200].casefold():
        pos = fact["text"].casefold().find(nl)
        errs.append(f"5+иголка на позиции {pos} (>200)")
    return errs


def emit(path: str = OUT) -> None:
    payload = [{"q": q, "needle": n, "kind": k, "fact_id": i, "why": why}
               for q, n, k, i, why in CASES]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
    print(f"записано {len(payload)} кейсов: {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="прогнать проверки и напечатать числа")
    ap.add_argument("--emit", action="store_true", help=f"перезаписать {os.path.basename(OUT)}")
    ap.add_argument("--corpus", default=CORPUS)
    args = ap.parse_args()
    if not (args.check or args.emit):
        ap.print_help()
        return 2

    corpus = load_corpus(args.corpus)
    cases = [{"q": q, "needle": n, "kind": k, "fact_id": i, "why": why}
             for q, n, k, i, why in CASES]

    if args.emit:
        emit()

    if not args.check:
        return 0

    bad = [(c, check_case(c, corpus)) for c in cases]
    bad = [(c, e) for c, e in bad if e]
    kinds = collections.Counter(c["kind"] for c in cases)
    n = len(cases)
    max_share = max(kinds.values()) / n if n else 0.0
    uniq_q = len({c["q"].casefold() for c in cases})
    uniq_nd = len({c["needle"].casefold() for c in cases})
    secretish = [c["why"] + c["q"] for c in cases
                 if SECRET_RE.search(c["why"] + " " + c["q"])]

    print(f"корпус: {len(corpus)} фактов ({os.path.basename(args.corpus)})")
    print(f"кейсов: {n}, уникальных q: {uniq_q}, уникальных иголок: {uniq_nd}")
    print(f"1. иголка подстрока q:        {sum(1 for _, e in bad if any(x.startswith('1') for x in e))}")
    print(f"2. иголка в стемах q:         {sum(1 for _, e in bad if any(x.startswith('2') for x in e))}")
    print(f"3. иголка не ровно в 1 факте: {sum(1 for _, e in bad if any(x.startswith('3') for x in e))}")
    print(f"4. форма вопроса (5-14 слов, одно предложение, вопрос/императив): "
          f"{sum(1 for _, e in bad if any(x.startswith('4') for x in e))}")
    print(f"5. иголка дальше 200 символов факта: "
          f"{sum(1 for _, e in bad if any(x.startswith('5') for x in e))}")
    print(f"виды: {dict(kinds)}, макс. доля {max_share:.0%} "
          f"({'ok' if max_share <= 0.4 else 'ПРЕВЫШЕНЫ 40%'})")
    print(f"похоже на секреты: {len(secretish)}")
    for c, errs in bad:
        print(f"  FAIL [{c['kind']}] {c['q'][:52]!r} → {c['needle']}: {'; '.join(errs)}")
    print("итог:", "ok" if not bad and max_share <= 0.4 and n >= 30 else "нужно чинить")
    return 0 if not bad and max_share <= 0.4 and n >= 30 else 1


if __name__ == "__main__":
    sys.exit(main())
