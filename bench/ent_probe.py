"""Замер экстрактора сущностей на gold-наборах: покрытие, шум, хаб-частота.

Не бьёт по сети: читает bench/gold-*.json. Печатает, у какой доли запросов
вообще есть ключ (иначе канал не включится) и какие сущности стали бы хабами.
"""
import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

import contextd as C  # noqa: E402


def load(name):
    p = ROOT / "bench" / name
    if not p.exists():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else data.get("cases", [])


def report(name):
    cases = load(name)
    if not cases:
        print(f"{name}: нет файла")
        return
    with_key = 0
    kinds = collections.Counter()
    per_case = []
    for c in cases:
        if isinstance(c, str):
            c = {"q": c}
        q = c.get("q") or c.get("query") or ""
        ents = [(t, k) for t, k in C._entities(q) if C.ENT_WEIGHT.get(t, 0) > 0]
        if ents:
            with_key += 1
        for t, _k in ents:
            kinds[t] += 1
        per_case.append((q, ents))
    n = len(cases)
    print(f"\n{name}: кейсов {n}, с ключом {with_key} ({100*with_key/n:.1f}%), "
          f"ключей {sum(kinds.values())}")
    print("  типы:", dict(kinds.most_common()))
    for q, ents in per_case:
        if ents and len(ents) > 1:
            print(f"  много: {q!r} -> {ents}")
    return per_case


def noise_on_texts():
    """Сколько сущностей экстрактор даёт на живых текстах и что там лишнее."""
    p = ROOT / "bench" / "corpus-cache.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    texts = []
    if isinstance(data, dict):
        for v in data.values():
            if isinstance(v, list):
                texts += [x.get("text", "") for x in v if isinstance(x, dict)]
    else:
        texts = [x.get("text", "") for x in data if isinstance(x, dict)]
    texts = [t for t in texts if t][:3000]
    if not texts:
        print("\ncorpus-cache: текстов не нашёл")
        return
    df = collections.Counter()
    rows = 0
    with_ent = 0
    for t in texts:
        ents = [(ty, k) for ty, k in C._entities(t) if C.ENT_WEIGHT.get(ty, 0) > 0]
        if ents:
            with_ent += 1
        for _ty, k in ents:
            df[k] += 1
            rows += 1
    n = len(texts)
    print(f"\nкорпус: {n} текстов, с сущностью {with_ent} ({100*with_ent/n:.1f}%), "
          f"строк сущностей {rows} ({rows/n:.2f}/текст)")
    print("  топ-15 по df:", df.most_common(15))
    print(f"  выше ENT_MAX_DF={C.ENT_MAX_DF}: {sum(1 for v in df.values() if v > C.ENT_MAX_DF)} ключей")


if __name__ == "__main__":
    for f in ("gold-200.json", "gold-human.json", "gold-negative.json"):
        report(f)
    noise_on_texts()
