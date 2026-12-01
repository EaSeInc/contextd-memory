"""Сущности: извлечение, запись, третий канал поиска, бэкфилл, хук.

Ключевая проверка — «PF450» находит факт «PF-450»: именно это ломает FTS
(unicode61 делит код по дефису), и именно ради этого заведён канал.
"""
import pytest

QCODE = "/recall?fts_w=0&vec_w=0&limit=5&q="


def _codes(mod, text):
    return {k for t, k in mod._entities(text) if t == "code"}


# --- 1. экстрактор ------------------------------------------------------------
def test_no_bare_numbers(mod):
    """Голые числа и единицы не сущности — иначе канал утонет в «60» и «0.72»."""
    got = mod._entities("порог 0.72, сушка 60 градусов, 24 В, 9212 фактов, 6.5 А")
    assert got == [], got


def test_ip_and_port(mod):
    keys = {(t, k) for t, k in mod._entities("Реранкер на http://192.168.1.50:8080/api")}
    assert ("ip", "192.168.1.50") in keys, keys
    assert ("port", "port:8080") in keys, keys
    assert not any(t == "path" for t, _k in keys), keys


def test_code_forms_collapse(mod):
    """PF-450, PF450 и pf_450 — один код: дефис и подчёркивание не значимы."""
    assert _codes(mod, "Сопло 0.6 на AD5X, БП PF450, эмбеддер bge_m3") == {
        "ad5x", "pf450", "bgem3"}


def test_path_kept_verbatim(mod):
    """Путь не склеивается: /remember_bulk и /remember-bulk — разные адреса."""
    keys = {(t, k) for t, k in mod._entities("Ходит в C:\\Users\\boot8\\work\\contextd")}
    assert ("path", "c:\\users\\boot8\\work\\contextd") in keys, keys


# --- 2. запись ----------------------------------------------------------------
def test_remember_indexes_entity(client):
    client.post("/remember", json={"text": "Питание PF-450: 24 В, 6.5 А",
                                   "topic": "infra", "kind": "fact", "embed": False})
    con = client.app.state  # noqa: F841  (совместимость: state не нужен)
    import contextd
    con = contextd._conn()
    try:
        rows = [dict(r) for r in con.execute(
            "SELECT entity, etype, weight FROM fact_entity ORDER BY entity")]
        pend = con.execute("SELECT count(*) FROM facts WHERE ent_at IS NULL").fetchone()[0]
    finally:
        con.close()
    assert rows == [{"entity": "pf450", "etype": "code", "weight": 1.0}], rows
    assert pend == 0


# --- 3. поиск -----------------------------------------------------------------
def test_recall_by_entity_without_lexical_overlap(client):
    """Запрос «PF450» находит «PF-450» при выключенных FTS и векторе."""
    client.post("/remember", json={"text": "Блок питания PF-450: 24 В, 35 А",
                                   "topic": "infra", "kind": "fact", "embed": False})
    r = client.get(QCODE + "PF450").json()
    assert r["matched"] is True, r
    assert r["channels"]["entity"] == 1, r["channels"]
    assert "PF-450" in r["items"][0]["text"]
    assert r["items"][0]["ent"] == 1


def test_entity_weight_zero_disables_channel(client):
    client.post("/remember", json={"text": "Блок питания PF-450: 24 В",
                                   "topic": "infra", "kind": "fact", "embed": False})
    r = client.get("/recall?q=PF450&fts_w=0&vec_w=0&ent_w=0").json()
    assert r["channels"]["entity"] == 0
    assert r["items"] == []


def test_two_entities_rank_higher_than_one(client):
    client.post("/remember", json={"text": "Плата P104-100 в слоте x4, питание 24 В",
                                   "topic": "infra", "kind": "fact", "embed": False})
    client.post("/remember", json={"text": "Блок питания на 24 В для стенда",
                                   "topic": "infra", "kind": "fact", "embed": False})
    r = client.get(QCODE + "P104-100").json()
    assert r["channels"]["entity"] >= 1
    assert "P104-100" in r["items"][0]["text"]


def test_expired_fact_hidden_from_entity_channel(client):
    client.post("/remember", json={"text": "Сопло AD5X 0.6 для PETG",
                                   "topic": "print", "kind": "fact", "embed": False})
    import contextd
    con = contextd._conn()
    try:
        con.execute("UPDATE facts SET expires_at='2000-01-01T00:00:00+00:00'")
        con.commit()
    finally:
        con.close()
    assert client.get(QCODE + "AD5X").json()["channels"]["entity"] == 0
    r = client.get("/recall?q=AD5X&fts_w=0&vec_w=0&include_expired=true").json()
    assert r["channels"]["entity"] == 1


# --- 4. бэкфилл и хук ---------------------------------------------------------
def test_backfill_is_idempotent(client):
    client.post("/remember", json={"text": "Роутер MikroTik RB5009 на 192.168.88.1",
                                   "topic": "infra", "kind": "fact", "embed": False})
    import contextd
    con = contextd._conn()
    try:
        con.execute("UPDATE facts SET ent_at=NULL")
        con.execute("DELETE FROM fact_entity")
        con.commit()
    finally:
        con.close()
    first = client.post("/entity_backfill?batch=50").json()
    assert first["left"] == 0 and first["indexed"] >= 2, first
    second = client.post("/entity_backfill?batch=50").json()
    assert second["indexed"] == 0 and second["left"] == 0, second


def test_hook_passes_entity_hit_below_min_score(client):
    """Сущностный хит обходит min_score: иначе код-запрос в хук не доедет."""
    client.post("/remember", json={"text": "Блок питания PF-450: 24 В, 35 А",
                                   "topic": "infra", "kind": "fact", "embed": False})
    r = client.post("/recall_hook", json={"q": "чем запитать PF450",
                                          "min_score": 0.015}).json()
    # Хук отдаёт готовый текст, а не items: «пищит» он сам.
    assert r.get("n") == 1, r
    assert "PF-450" in r["context"], r
