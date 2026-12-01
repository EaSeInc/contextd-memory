"""Свежесть в ранжировании: бакеты, τ по виду, неизменность масштаба score.

Проверяем три инварианта из docs/research/temporal-layers.md:
  1. ts ∈ {1.00, 0.95, …, 0.05} — кусочно-постоянная, шаг 0.05;
  2. τ берётся от TTL вида (fact стареет в 10 раз медленнее decision);
  3. вклад свежести — доля от max_rrf, а не от сырых весов каналов, поэтому
     абсолютные значения score остаются в прежнем масштабе (порог хука 0.015
     продолжает значить то же, что значил).
"""
from datetime import datetime, timedelta, timezone


def _ago(days: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()


def test_new_fact_is_one(mod):
    assert mod._temporal_ts({"kind": "decision", "valid_from": _ago(0)}) == 1.0


def test_bucket_step(mod):
    # decision, τ=90: exp(-7/90)=0.925 → bucket 1 → 0.95
    assert mod._temporal_ts({"kind": "decision", "valid_from": _ago(7)}) == 0.95


def test_floor_for_old(mod):
    # 365 дней при τ=90: exp(-4.05)=0.017 → bucket 19 → нижняя граница
    assert mod._temporal_ts({"kind": "decision", "valid_from": _ago(365)}) == 0.05


def test_tau_by_kind(mod):
    """Одна давность — разные виды стареют по-разному."""
    old = _ago(365)
    fact = mod._temporal_ts({"kind": "fact", "valid_from": old})
    decision = mod._temporal_ts({"kind": "decision", "valid_from": old})
    assert fact > decision
    # «факт про сопло 0.6 не протухает»: за два года он ещё выше середины
    assert mod._temporal_ts({"kind": "fact", "valid_from": _ago(730)}) > 0.5


def test_broken_date_is_fresh(mod):
    """Битую дату не наказываем дважды: она уже могла не выдаться по другим причинам."""
    assert mod._temporal_ts({"kind": "decision", "valid_from": "not-a-date"}) == 1.0


def test_updated_at_ignored(mod):
    """Возраст — от valid_from, а не от последнего касания."""
    f = {"kind": "decision", "valid_from": _ago(365),
         "updated_at": datetime.now(timezone.utc).isoformat(),
         "created_at": datetime.now(timezone.utc).isoformat()}
    assert mod._temporal_ts(f) == 0.05


def test_scale_unchanged(mod):
    """При любом max_rrf относительный вклад свежести один и тот же."""
    f_new = {"kind": "decision", "valid_from": _ago(0), "priority": 60}
    f_old = {"kind": "decision", "valid_from": _ago(365), "priority": 60}
    for m in (0.02, 0.2):
        s_new = mod._final_score((f_new, m), temporal_w=0.03, max_rrf=m)
        s_old = mod._final_score((f_old, m), temporal_w=0.03, max_rrf=m)
        # base одинаков (rrf/max_rrf = 1), разница ровно в надбавке
        assert abs(s_old / s_new - (1 + 0.03 * 0.05) / 1.03) < 1e-12


def test_zero_means_off(mod):
    f = {"kind": "decision", "valid_from": _ago(365), "priority": 60}
    assert (mod._final_score((f, 0.02), temporal_w=0.0, max_rrf=0.02)
            == mod._final_score((f, 0.02)))


def test_priority_wins_over_freshness(mod):
    """Свежий chat не обгоняет старый constraint: приоритет снаружи скобки."""
    chat = {"kind": "chat", "valid_from": _ago(0), "priority": 30}
    cons = {"kind": "constraint", "valid_from": _ago(365), "priority": 75}
    assert (mod._final_score((cons, 0.02), temporal_w=0.03, max_rrf=0.02)
            > mod._final_score((chat, 0.02), temporal_w=0.03, max_rrf=0.02))


def test_api_exposes_temporal(client, mod):
    """ts видно в выдаче — проверяется без знания состава пула кандидатов."""
    r = client.post("/remember", json={"text": "петг сушим при 60 градусах не меньше четырёх часов",
                                       "topic": "print", "kind": "decision",
                                       "embed": False}).json()
    con = mod._conn()
    try:
        con.execute("UPDATE facts SET valid_from=? WHERE id=?", (_ago(200), r["id"]))
        con.commit()
    finally:
        con.close()
    got = client.get("/recall", params={"q": "", "limit": 10, "fts_w": 1, "vec_w": 0,
                                        "ent_w": 0, "temporal_w": 0}).json()
    item = [i for i in got["items"] if i["id"] == r["id"]][0]
    # 200 дней, τ=90 → exp(-2.22)=0.108 → bucket 17 → 0.15
    assert item["temporal"] == 0.15
