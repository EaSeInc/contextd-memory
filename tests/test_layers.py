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
    # per_topic=3 для L0 — свойство режима context, поэтому включаем его явно.
    # limit=3 — чтобы добор (он снимает per_topic, спека §3) не долил четвёртую.
    got = client.get("/recall", params={"q": "", "limit": 3, "budget": 800, "layers": "true",
                                        "fts_w": 1, "vec_w": 0, "ent_w": 0}).json()
    l0 = [i for i in got["items"] if i["layer"] == "L0"]
    assert len(l0) == 3, f"ожидали кэп per_topic=3, получили {len(l0)}"
    assert got["layers"]["L0"]["n"] == 3        # used — токены, n — число записей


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
    # crop_limit по слою — свойство режима context; в поиске граница общая.
    got = client.get("/recall", params={"q": "", "limit": 5, "budget": 800, "layers": "true",
                                        "fts_w": 1, "vec_w": 0, "ent_w": 0}).json()
    item = [i for i in got["items"] if i["id"] == r["id"]][0]
    assert item["layer"] == "L2"
    assert item["crop_limit"] == 180


def test_default_mode_is_search(mod, client):
    """По умолчанию слой — метка, а порядок по совпадению: квоты стоили 43 попадания из 220."""
    client.post("/remember", json={"text": "заметка про квоты слоёв и порядок выдачи целиком",
                                   "topic": "mode", "kind": "fact", "embed": False})
    got = client.get("/recall", params={"q": "", "limit": 5, "budget": 800,
                                        "fts_w": 1, "vec_w": 0, "ent_w": 0}).json()
    assert got["layer_mode"] == "search"
    assert got["layers"]["L0"]["cap"] == 800      # кэп не режет, бюджет общий
    assert sum(v["cap"] for v in got["layers"].values()) > 800


def test_context_mode_reports_caps(mod, client):
    client.post("/remember", json={"text": "решение про режим контекста и квоты бюджета",
                                   "topic": "mode", "kind": "decision", "embed": False})
    got = client.get("/recall", params={"q": "", "limit": 5, "budget": 800, "layers": "true",
                                        "fts_w": 1, "vec_w": 0, "ent_w": 0}).json()
    assert got["layer_mode"] == "context"
    # cap в ответе — уже с перетоком остатка, поэтому сумма может превышать
    # бюджет; исходные доли проверяет test_caps_sum_to_budget.
    assert got["layers"]["L0"]["cap"] >= mod._layer_caps(800)["L0"]


def test_context_mode_cuts_l0_quota(mod, client):
    """Квота L0 ограничивает не число записей, а токены — и в context их меньше, чем в search."""
    texts = [
        "решение печатать корпус соплом ноль шесть на скорости сто миллиметров",
        "решение сушить катушку четыре часа при шестидесяти пяти градусах",
        "решение ставить поддержки только от стола и никогда от модели сверху",
        "решение чистить латунное сопло латунной щёткой строго на холодную",
        "решение хранить запасные катушки в боксе с силикагелем на полке",
        "решение мерить первый слой щупом и править офсет каждую катушку",
    ]
    for i, t in enumerate(texts):
        client.post("/remember", json={
            "text": t, "topic": f"q{i}", "kind": "decision", "embed": False})
    common = {"q": "", "limit": 8, "budget": 400, "fts_w": 1, "vec_w": 0, "ent_w": 0}
    search = client.get("/recall", params=common).json()
    ctx = client.get("/recall", params={**common, "layers": "true"}).json()
    assert search["layer_mode"] == "search" and ctx["layer_mode"] == "context"
    used_search = search["layers"]["L0"]["used"]
    used_ctx = ctx["layers"]["L0"]["used"]
    assert used_ctx < used_search, f"квота не срезала L0: {used_ctx} против {used_search}"
    assert ctx["tokens_est"] <= 400


LONG = [
    "катушку петг после печати обязательно убирают в герметичный бокс с силикагелем иначе влага убивает адгезию",
    "сопло после простоя протирают влажной салфеткой и продувают холодным воздухом чтобы исключить засохший пластик",
    "стол прогревают до семидесяти пяти градусов и держат десять минут перед стартом первого слоя",
    "адгезию проверяют по юбке первого слоя: если юбка рвётся на углах, стол моют и наносят клей заново",
    "вентилятор обдува детали включают только после второго слоя иначе мосты провисают и углы заворачиваются",
    "крышку корпуса печатают с поддержками из растворимого деревца чтобы не сломать тонкие рёбра жёсткости",
    "шов между стенками зашивают тонкой стенкой на малой скорости и включают ретракт чтобы убрать наплывы",
    "нить подаётся через тефлоновую трубку, а при замене материала трубку продувают и обрезают конец",
    "натяжение ремня проверяют щипком на длинной оси: провис больше миллиметра даёт сдвиг слоёв",
    "экраны дисплея чистят изопропиловым спиртом и микрофиброй, ацетон оставляет матовые пятна",
    "прошивку контроллера обновляют только по кабелю, потому что по воздуху большие образы рвутся",
    "вектора эмбеддингов лежат в квантованном индексе, и после смены модели индекс пересобирают целиком",
]


def test_empty_l0_gives_its_cap_to_l1(mod, client):
    """L0 пуст — его 270 токенов должны уйти в L1, а не пропасть."""
    for i, t in enumerate(LONG):
        client.post("/remember", json={"text": t, "topic": f"q{i}", "kind": "chat",
                                       "embed": False})
    got = client.get("/recall", params={"q": "", "limit": 40, "budget": 800, "layers": "true",
                                        "fts_w": 1, "vec_w": 0, "ent_w": 0}).json()
    assert got["layers"]["L0"]["used"] == 0
    l1 = got["layers"]["L1"]
    assert l1["cap"] == 270 + 390      # 270 (L0) + 390 (L1 + доля пустого L3)
    # Переток виден в cap, но не в n: штуки режет LAYER_MAX_N (4 записи на L1),
    # а не бюджет. Двенадцать одинаковых длинных записей в ответ не лезут.
    assert l1["n"] == mod.LAYER_MAX_N["L1"]
    assert got["tokens_est"] <= 800


def test_dedup_before_layers_keeps_better_copy(mod, client):
    """Дубль схлопывается до распределения: выживает более релевантная копия,
    а не та, что случайно оказалась в верхнем слое."""
    a = "правило про сопло ноль шесть и петг на ад5х при печати корпуса детали"
    b = "правило про сопло ноль шесть и петг на ад5х при печати корпуса крышки"
    client.post("/remember", json={"text": a, "topic": "rules", "kind": "constraint",
                                   "priority": 0, "embed": False})
    client.post("/remember", json={"text": b, "topic": "chatty", "kind": "chat",
                                   "priority": 100, "embed": False})
    got = client.get("/recall", params={"q": "", "limit": 10, "budget": 800,
                                        "fts_w": 1, "vec_w": 0, "ent_w": 0}).json()
    assert len(got["items"]) == 1
    assert got["items"][0]["kind"] == "chat"     # выжила лучшая по score, а не L0-копия


def test_expired_duplicate_does_not_hold_l3_share(mod, client):
    """Дубль в L3 схлопывается до расчёта кэпов: L3 не держит свою долю."""
    base = "правило про сопло ноль шесть и петг на ад5х при печати корпуса детали"
    client.post("/remember", json={"text": base + " крышки", "topic": "print",
                                   "kind": "chat", "priority": 100, "embed": False})
    client.post("/remember", json={"text": base + " детали", "topic": "archive",
                                   "kind": "chat", "priority": 0,
                                   "expires_at": "2020-01-01T00:00:00+00:00",
                                   "embed": False})
    got = client.get("/recall", params={"q": "", "limit": 10, "budget": 800, "layers": "true",
                                        "fts_w": 1, "vec_w": 0, "ent_w": 0,
                                        "include_expired": True}).json()
    assert got["layers"]["L3"]["used"] == 0
    assert got["layers"]["L1"]["cap"] == 390 + 270   # 60 от пустого L3 + 270 перетока L0


def test_layer_cap_counts_only_its_own_layer(mod, client):
    """Кэп L1 — про токены L1, а не про сумму с L0: иначе правило съедает рабочую память."""
    rules = ["правило хранить катушки петг в боксе с силикагелем после каждой печати",
             "правило чистить сопло латунной щёткой только на холодную и без усилия",
             "правило печатать поддержки от стола и никогда не от модели сверху"]
    for i, t in enumerate(rules):
        client.post("/remember", json={"text": t, "topic": "rules", "kind": "constraint",
                                       "embed": False})
    for i, t in enumerate(LONG[:8]):
        client.post("/remember", json={"text": t, "topic": f"w{i}", "kind": "code",
                                       "embed": False})
    got = client.get("/recall", params={"q": "", "limit": 8, "budget": 800, "layers": "true",
                                        "fts_w": 1, "vec_w": 0, "ent_w": 0}).json()
    l0, l1 = got["layers"]["L0"], got["layers"]["L1"]
    assert l0["n"] == 3
    # base — номинальная доля по таблице (330), cap — с перетоком от пустого L3
    assert l0["base"] == 270 and l1["base"] == 330
    assert l1["cap"] > l1["base"]
    # Главное: кэп L1 сравнили с тратами самого L1, а не с суммой L0+L1 —
    # поэтому в L1 влезает весь его кэп (5 записей из 8), а не «остаток после правил».
    assert l1["n"] == mod.LAYER_MAX_N["L1"]
    assert l0["used"] + l1["used"] == got["tokens_est"]


def test_topup_respects_layer_cap(mod, client):
    """Добор до limit не имеет права обходить квоту слоя."""
    for i, t in enumerate(LONG[:10]):
        client.post("/remember", json={"text": t, "topic": f"d{i}", "kind": "decision",
                                       "embed": False})
    got = client.get("/recall", params={"q": "", "limit": 20, "budget": 800, "layers": "true",
                                        "fts_w": 1, "vec_w": 0, "ent_w": 0}).json()
    l0 = got["layers"]["L0"]
    # Квота L0 измеряется токенами; штуки ограничивает per_topic по теме.
    assert l0["used"] <= l0["cap"], f"добор обошёл квоту L0: {l0['used']} > {l0['cap']}"
    assert got["tokens_est"] <= 800


def test_layers_status_in_tokens_and_extras(mod, client):
    """used — токены, base — номинальный кэп, плюс dropped.layer и temporal_w."""
    for i, t in enumerate(LONG[:5]):
        client.post("/remember", json={"text": t, "topic": f"t{i}", "kind": "fact",
                                       "embed": False})
    got = client.get("/recall", params={"q": "", "limit": 6, "budget": 800, "layers": "true",
                                        "fts_w": 1, "vec_w": 0, "ent_w": 0}).json()
    total = 0
    for layer, info in got["layers"].items():
        assert set(info) == {"cap", "base", "used", "n"}, (layer, info)
        total += info["used"]
        # Жёсткий инвариант, без исключений для слоёв: кэп слоя — это его потолок.
        assert info["used"] <= info["cap"], (layer, info)
        assert (info["n"] == 0) == (info["used"] == 0), (layer, info)
    assert total == got["tokens_est"], f"сумма used {total} != tokens_est {got['tokens_est']}"
    assert "layer" in got["dropped"]
    assert got["temporal_w"] == mod.TEMPORAL_W


def test_context_lines_carry_layer_marker(mod, client):
    """Модель читает строки: без ⟨L0·0d⟩ слой для неё не существует."""
    client.post("/remember", json={"text": "правило сушить петг перед печатью корпуса детали",
                                   "topic": "print", "kind": "constraint", "embed": False})
    for i, t in enumerate(LONG[:3]):
        client.post("/remember", json={"text": t, "topic": f"c{i}", "kind": "chat",
                                       "embed": False})
    got = client.get("/recall", params={"q": "", "limit": 6, "budget": 800, "layers": "true",
                                        "fts_w": 1, "vec_w": 0, "ent_w": 0}).json()
    lines = got["context"].splitlines()
    assert lines and all("\u27e8L" in ln for ln in lines), got["context"][:200]
    assert any("\u27e8L0\u00b7" in ln for ln in lines)


def test_base_score_differs_from_score(mod, client):
    client.post("/remember", json={"text": "решение про порядок выдачи и вес приоритета факта",
                                   "topic": "rank", "kind": "decision", "priority": 100,
                                   "embed": False})
    got = client.get("/recall", params={"q": "", "limit": 3, "budget": 800,
                                        "fts_w": 1, "vec_w": 0, "ent_w": 0}).json()
    it = got["items"][0]
    assert it["base_score"] < it["score"], (it["base_score"], it["score"])


def test_temporal_w_is_clamped(mod):
    """env не проходит валидацию FastAPI — 0.5 дал бы 50 % надбавки свежести."""
    assert 0.0 <= mod.TEMPORAL_W <= 0.08


def test_overflow_is_exact_and_keeps_total(mod, client):
    """Переток = неиспользованный кэп предыдущего слоя, ни токеном больше."""
    client.post("/remember", json={"text": "правило держать сопло чистым перед каждым заданием печати",
                                   "topic": "r", "kind": "constraint", "embed": False})
    for i, t in enumerate(LONG[:12]):
        client.post("/remember", json={"text": t, "topic": f"o{i}", "kind": "code",
                                       "embed": False})
    got = client.get("/recall", params={"q": "", "limit": 20, "budget": 800, "layers": "true",
                                        "fts_w": 1, "vec_w": 0, "ent_w": 0}).json()
    l0, l1, l3 = got["layers"]["L0"], got["layers"]["L1"], got["layers"]["L3"]
    # L1 получил свою долю, долю пустого L3 и остаток L0 — по отдельности.
    assert l3["base"] == 60 and l1["base"] == 330
    assert l1["cap"] - (l1["base"] + l3["base"]) == l0["cap"] - l0["used"]
    assert sum(v["used"] for v in got["layers"].values()) == got["tokens_est"]
    assert got["tokens_est"] <= 800


def test_topup_ignores_per_topic(mod, client):
    """Второй проход добирает «ещё из той же темы» — иначе per_topic глушит добор."""
    client.post("/remember", json={"text": "решение первое про порядок выдачи и вес приоритета",
                                   "topic": "same", "kind": "decision", "embed": False})
    client.post("/remember", json={"text": "совсем другая запись про подшипники и смазку вала",
                                   "topic": "same", "kind": "decision", "embed": False})
    got = client.get("/recall", params={"q": "", "limit": 10, "per_topic": 1, "budget": 800,
                                        "layers": "true", "fts_w": 1, "vec_w": 0,
                                        "ent_w": 0}).json()
    assert len(got["items"]) == 2, [i["text"] for i in got["items"]]


def test_layer_quota_drop_counted_once(mod, client):
    """dropped.layer считает кандидата один раз и не путает бюджет с квотой."""
    for i, t in enumerate(LONG[:12]):
        client.post("/remember", json={"text": t, "topic": f"q{i}", "kind": "decision",
                                       "embed": False})
    got = client.get("/recall", params={"q": "", "limit": 20, "budget": 800, "layers": "true",
                                        "fts_w": 1, "vec_w": 0, "ent_w": 0}).json()
    d = got["dropped"]
    assert d["layer"] + d["budget"] + d["topic"] + d["dup"] <= d["cands"] - len(got["items"])
    assert d["budget"] == 0, "бюджет 800 при трёх записях не может упереться"


def test_age_counts_from_valid_from(mod, client):
    """Возраст — от valid_from: перенесённый старый факт не «свежая рабочая память»."""
    client.post("/remember", json={"text": "старая запись про калибровку стола и первый слой",
                                   "topic": "old", "kind": "fact", "embed": False})
    con = mod._conn()
    con.execute("UPDATE facts SET valid_from='2020-01-01T00:00:00' WHERE topic='old'")
    con.commit()
    con.close()
    got = client.get("/recall", params={"q": "", "limit": 5, "budget": 800, "layers": "true",
                                        "fts_w": 1, "vec_w": 0, "ent_w": 0}).json()
    it = got["items"][0]
    assert it["age_days"] > 300, it["age_days"]
    assert it["layer"] == "L2", it["layer"]


def test_expired_review_does_not_take_l3_without_flag(mod, client):
    """Просроченная ревизия при include_expired=false — не L3: квота L3 идёт в L1."""
    client.post("/remember", json={"text": "запись с давно просроченной датой пересмотра",
                                   "topic": "rev", "kind": "fact", "embed": False})
    con = mod._conn()
    con.execute("UPDATE facts SET valid_from='2024-01-01T00:00:00', "
                "review_after='2024-02-01T00:00:00' WHERE topic='rev'")
    con.commit()
    con.close()
    got = client.get("/recall", params={"q": "", "limit": 5, "budget": 800, "layers": "true",
                                        "fts_w": 1, "vec_w": 0, "ent_w": 0}).json()
    assert got["layers"]["L3"]["n"] == 0
    assert got["items"][0]["layer"] in ("L1", "L2")
    # с флагом та же запись уходит в L3
    got2 = client.get("/recall", params={"q": "", "limit": 5, "budget": 800, "layers": "true",
                                         "include_expired": "true", "fts_w": 1, "vec_w": 0,
                                         "ent_w": 0}).json()
    assert got2["items"][0]["layer"] == "L3"


def test_recency_days_moves_l1_border(mod, client):
    """recency_days — граница L1/L2, та же, что у свежести. Две границы = баг."""
    for i, t in enumerate(LONG[:4]):
        client.post("/remember", json={"text": t, "topic": f"w{i}", "kind": "chat",
                                       "embed": False})
    con = mod._conn()
    con.execute("UPDATE facts SET valid_from='2026-06-01T00:00:00', "
                "created_at='2026-06-01T00:00:00'")
    con.commit()
    con.close()
    narrow = client.get("/recall", params={"q": "", "limit": 4, "budget": 800, "layers": "true",
                                           "recency_days": 1, "fts_w": 1, "vec_w": 0,
                                           "ent_w": 0}).json()
    assert {i["layer"] for i in narrow["items"]} == {"L2"}
    wide = client.get("/recall", params={"q": "", "limit": 4, "budget": 800, "layers": "true",
                                         "recency_days": 365, "fts_w": 1, "vec_w": 0,
                                         "ent_w": 0}).json()
    assert {i["layer"] for i in wide["items"]} == {"L1"}


def test_layer_max_n_caps_records_not_tokens(mod, client):
    """Короткие правила: по токенам в L0 влезло бы двадцать, по смыслу — три."""
    texts = ["держать сопло чистым перед заданием", "проверять натяжение ремня раз в месяц",
             "не печатать PETG без продувки детали", "калибровать стол после переноса принтера",
             "сушка филамента 55 градусов шесть часов", "слайсер: первый слой 0.28 высота",
             "поддержки только от стола включить", "вентилятор детали не выше сорока",
             "температура сопла PETG двести сорок", "адгезия: клей-карандаш на стекле"]
    for i, t in enumerate(texts):
        client.post("/remember", json={"text": t, "topic": f"t{i}", "kind": "constraint",
                                       "embed": False})
    got = client.get("/recall", params={"q": "", "limit": 40, "budget": 800, "layers": "true",
                                        "fts_w": 1, "vec_w": 0, "ent_w": 0}).json()
    assert got["layers"]["L0"]["n"] == mod.LAYER_MAX_N["L0"]
    assert got["layers"]["L0"]["used"] < got["layers"]["L0"]["cap"]
