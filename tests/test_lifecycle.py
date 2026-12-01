"""Волна 1: срок жизни памяти, ревью, счётчики дублей и ревизий.

Проверяем не «колонка есть», а поведение: протухшее не приходит в контекст,
TTL ставится по kind и переопределяется, повторное приездное увеличивает
duplicate_count, вытеснение старой версии поднимает revision_count.
"""
import pytest


def _remember(client, **kw):
    r = client.post("/remember", json=kw)
    assert r.status_code == 200, r.text
    return r.json()


def _recall(client, **qw):
    r = client.get("/recall", params=qw)
    assert r.status_code == 200, r.text
    return r.json()


# --- срок жизни ---------------------------------------------------------------

def test_ttl_set_by_kind(client):
    got = _remember(client, text="Стенд собран на порту 8123 в user-сервисе",
                    topic="reimpact", kind="config")
    assert got["id"]
    item = _find(client, got["id"], q="стенд собран порт 8123")
    assert item["expires_at"], "config обязан получить срок жизни"
    assert item["expires_at"] > item["valid_from"]


def test_no_ttl_for_plain_fact(client):
    got = _remember(client, text="Сопло на AD5X стоит 0.6 миллиметра от Bambu",
                    topic="print", kind="fact")
    item = _find(client, got["id"], q="сопло AD5X 0.6")
    assert item["expires_at"] == "", "факт без TTL не должен протухать по таймеру"


def test_explicit_ttl_overrides_kind(client):
    got = _remember(client, text="Временный пароль от тестового стенда выдаётся на день",
                    topic="infra", kind="config", ttl_days=1)
    item = _find(client, got["id"], q="временный пароль тестовый стенд")
    assert item["expires_at"]


def test_explicit_expires_at_wins(client):
    got = _remember(client, text="Ключ доступа к тестовому контуру действует до полуночи",
                    topic="infra", kind="fact", expires_at="2020-01-01T00:00:00")
    item = _find(client, got["id"], q="ключ доступа тестовый контур", include_expired=True)
    assert item["expires_at"] == "2020-01-01T00:00:00"


# --- поведение в выдаче -------------------------------------------------------

def test_expired_hidden_by_default_and_visible_on_request(client):
    _remember(client, text="Резервный маршрут идёт через старый шлюз на порту 9999",
              topic="infra", kind="fact", expires_at="2020-01-01T00:00:00")
    plain = _recall(client, q="резервный маршрут старый шлюз 9999")
    assert plain["matched"] is False
    assert plain["items"] == []

    shown = _recall(client, q="резервный маршрут старый шлюз 9999", include_expired=True)
    assert shown["matched"] is True
    assert len(shown["items"]) == 1


def test_stale_flag_when_review_overdue(client):
    _remember(client, text="Формат имён сервисов в кластере задаётся префиксом бота",
              topic="infra", kind="config", review_after="2020-01-01T00:00:00")
    _remember(client, text="Формат имён томов в кластере задаётся меткой класса",
              topic="infra", kind="config")
    items = _recall(client, q="формат имён кластере задаётся")["items"]
    by_text = {i["text"]: i for i in items}
    overdue = next(i for i in items if "префиксом" in i["text"])
    fresh = next(i for i in items if "меткой" in i["text"])
    assert overdue["stale"] is True
    assert fresh["stale"] is False
    assert by_text  # выдача непустая


def test_validity_fields_present_in_every_item(client):
    _remember(client, text="Порог дедупликации по основам слов поднят после замера",
              topic="contextd", kind="decision")
    items = _recall(client, q="порог дедупликации основам слов")["items"]
    assert items
    it = items[0]
    for key in ("valid_from", "invalid_at", "expires_at", "review_after",
                "stale", "duplicate_count", "revision_count", "superseded_by"):
        assert key in it, f"нет поля {key}"


# --- счётчики -----------------------------------------------------------------

def test_duplicate_count_grows_on_repeat(client):
    first = _remember(client, text="Токен для Forgejo лежит в конфиге под домашней папкой",
                      topic="infra", kind="settings")
    second = _remember(client, text="U: Токен для Forgejo лежит в конфиге под домашней папкой",
                       topic="infra", kind="settings")
    assert second["id"] == first["id"]
    assert second["action"] == "duplicate"
    items = _recall(client, q="токен Forgejo конфиг домашней папкой")["items"]
    assert items[0]["duplicate_count"] == 1


def test_revision_count_on_supersede(client):
    old = _remember(client, text="Порог почти-дубля установлен в 0.72 по основам слов текста",
                    topic="contextd", kind="decision")
    new = _remember(client, text="Порог почти-дубля установлен в 0.85 по основам слов текста",
                    topic="contextd", kind="decision")
    assert new["action"] == "superseded", new
    assert new["id"] != old["id"]

    fresh = _find(client, new["id"], q="порог почти дубля основам слов")
    assert fresh["revision_count"] == 1
    assert fresh["invalid_at"] == ""

    # старая версия видна только как история
    live = _recall(client, q="порог почти дубля основам слов")
    assert all(i["id"] != old["id"] for i in live["items"])
    hist = _recall(client, q="порог почти дубля основам слов", include_superseded=True)
    old_item = next(i for i in hist["items"] if i["id"] == old["id"])
    assert old_item["invalid_at"]
    assert old_item["superseded_by"] == new["id"]


# --- health -------------------------------------------------------------------

def test_health_reports_expired_and_due_review(client):
    _remember(client, text="Просроченная запись про устаревший адрес прокси-сервера",
              topic="infra", kind="fact", expires_at="2020-01-01T00:00:00")
    _remember(client, text="Просроченное ревью про настройку фильтра загрузки очереди",
              topic="infra", kind="config", review_after="2020-01-01T00:00:00")
    h = client.get("/health").json()
    assert h["expired"] >= 1
    assert h["due_review"] >= 1
    assert h["with_ttl"] >= 1


def _find(client, fid, q, include_expired=False):
    """Найти запись в выдаче по id. Через /recall, а не прямой SELECT:
    проверять надо то, что реально видит клиент."""
    res = _recall(client, q=q, include_expired=include_expired, limit=20,
                  per_topic=10, dedup=False)
    for it in res["items"]:
        if it["id"] == fid:
            return it
    raise AssertionError(f"запись {fid} не найдена по запросу {q!r}: {res['items']}")
