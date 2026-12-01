"""Общая обвязка тестов: изолированная БД, поднятое приложение, чистый старт.

Модуль читает окружение на импорте, поэтому переменные выставляются здесь —
pytest импортирует conftest раньше тестовых модулей.
"""
import os
import pathlib
import sys
import tempfile

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "server"))

_TMP = tempfile.mkdtemp(prefix="contextd-test-")
os.environ["CONTEXTD_DB"] = os.path.join(_TMP, "context.db")
os.environ["CONTEXTD_TOKEN"] = ""
os.environ.pop("CONTEXTD_EMBED_URL", None)
os.environ.pop("CONTEXTD_QDRANT_URL", None)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import contextd  # noqa: E402


def _wipe() -> None:
    con = contextd._conn()
    try:
        con.execute("DELETE FROM facts")
        con.execute("DELETE FROM fact_keys")
        con.execute("DELETE FROM fact_entity")
        con.execute("DELETE FROM fact_hash")
        con.execute("DELETE FROM ingest_queue")
        try:
            con.execute("DELETE FROM fact_vec")
        except Exception:
            pass
        con.execute("INSERT INTO facts_fts(facts_fts) VALUES('rebuild')")
        con.commit()
    finally:
        con.close()


@pytest.fixture()
def client():
    with TestClient(contextd.app) as c:
        _wipe()
        yield c


@pytest.fixture()
def mod():
    return contextd
