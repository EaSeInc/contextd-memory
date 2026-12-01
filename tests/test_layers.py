"""Слои выдачи L0–L3: кэпы бюджета, переток вниз, роль записи вместо возраста.

Инварианты из docs/research/temporal-layers.md §2:
  * на дефолтном бюджете 800 доли складываются ровно в 800;
  * невыбранный кэп течёт вниз по одному шагу, а не в общий котёл;
  * L3 при `include_expired=false` недоступен, его 60 уходят в L1;
  * `per_topic` для L0 — 3, для остальных — параметр запроса.
"""


def test_caps_sum_to_budget(mod):
    caps = mod._layer_caps(800)
    assert caps == {"L0": 270, "L1": 330, "L2": 140, "L3": 60}
    assert sum(caps.values()) == 800


def test_empty_l3_gives_share_to_l1(mod):
    caps = mod._layer_caps(800, has_l3=False)
    assert caps["L3"] == 0
    assert caps["L1"] == 390


def test_mid_budget_drops_l3_into_l1(mod):
    caps = mod._layer_caps(400)
    assert caps["L3"] == 0
    assert caps["L1"] == 165 + 30
    assert sum(caps.values()) == 400


def test_small_budget_keeps_l0_l1(mod):
    caps = mod._layer_caps(200)
    assert caps["L2"] == caps["L3"] == 0
    assert caps["L0"] == 90          # минимум важнее доли
    assert sum(caps.values()) == 200


def test_l0_takes_three_per_topic(mod, client):
    """Три ограничения одной темы — разные правила, а не дубли."""
    texts = [
        "не сушить PETG выше шестидесяти градусов иначе пузыри в стенке",
        "сопло чистить латунной щёткой только на холодную и без усилия",
        "первый слой печатать на скорости не более двадцати миллиметров в секунду",
        "катушку хранить в герметичном боксе с силикагелем после печати",
    ]
    ids = []
    for t in texts:
        r = client.post("/remember", json={
            "text": t, "topic": "slottest", "kind": "constraint",
            "embed": False}).json()
        ids.append(r["id"])
    got = client.get("/recall", params={"q": "", "limit": 10, "budget": 800,
                                        "fts_w": 1, "vec_w": 0, "ent_w": 0}).json()
    l0 = [i for i in got["items"] if i["layer"] == "L0"]
    assert len(l0) == 3, f"ожидали кэп per_topic=3, получили {len(l0)}"
    assert got["layers"]["L0"]["used"] == 3


def test_layers_present_in_items(mod, client):
    client.post("/remember", json={"text": "решение про сопло 0.6 и PETG на AD5X при печати корпуса",
                                   "topic": "print", "kind": "decision",
                                   "embed": False})
    got = client.get("/recall", params={"q": "", "limit": 5, "budget": 800,
                                        "fts_w": 1, "vec_w": 0, "ent_w": 0}).json()
    it = got["items"][0]
    assert it["layer"] in ("L0", "L1", "L2", "L3")
    # crop_limit — граница слоя, но не шире явного max_chars
    assert it["crop_limit"] <= 250
    assert isinstance(it["age_days"], float)


def test_old_code_fact_lands_in_l2(mod, client):
    """Без hits и старше 14 дней — архив, а не рабочая память."""
    r = client.post("/remember", json={"text": "разовый скрипт пересчёта матриц для старого отчёта целиком",
                                       "topic": "oneoff", "kind": "code",
                                       "embed": False}).json()
    con = mod._conn()
    try:
        con.execute("UPDATE facts SET created_at='2020-01-01T00:00:00+00:00', "
                    "valid_from='2020-01-01T00:00:00+00:00' WHERE id=?", (r["id"],))
        con.commit()
    finally:
        con.close()
    got = client.get("/recall", params={"q": "", "limit": 5, "budget": 800,
                                        "fts_w": 1, "vec_w": 0, "ent_w": 0}).json()
    item = [i for i in got["items"] if i["id"] == r["id"]][0]
    assert item["layer"] == "L2"
    assert item["crop_limit"] == 180
