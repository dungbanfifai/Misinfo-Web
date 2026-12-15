"""Unit tests for history.py: save, list_items, get, delete, clear.

Every test uses its own empty database in a temporary folder, so the real history.db is never touched.
Run from backend/:  pytest tests/test_history.py -v
"""

import re

import pytest

import history


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    """Before each test: point history.py at a new, empty database file."""
    monkeypatch.setattr(history, "DB_PATH", tmp_path / "test_history.db")
    history.init_db()


def make_result(**changes) -> dict:
    """A /predict result shaped like ModelHub.predict's output, plus the text."""
    result = {
        "text": "Drinking bleach cures the flu and protects you.",
        "prob_misleading": 0.91,
        "label": "misleading",
        "model_type": "distilbert",
        "mode": "auto",
        "area_used": None,
        "calibrated": True,
        "expert_probs": {"liar": 0.7, "welfake": 0.8, "covid": 0.95, "fakenewsnet": 0.6},
        "detected_area": "covid",
        "detected_area_name": "COVID-19 posts",
        "area_confidence": 0.88,
        "unfamiliar": False,
        "area_probs": {"liar": 0.05, "welfake": 0.04, "covid": 0.88, "fakenewsnet": 0.03},
        "topic": {"area": "covid", "cluster": 1, "topic": "Health and prevention advice"},
    }
    result.update(changes)
    return result


# ---------- init_db ----------

def test_init_db_twice_keeps_data():
    # Server restart: init_db runs again and must not wipe the history
    history.save(make_result())
    history.init_db()
    assert history.list_items()["total"] == 1


# ---------- save ----------

def test_save_adds_id_and_created_at():
    saved = history.save(make_result())
    assert saved["id"] == 1
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", saved["created_at"])
    assert saved["label"] == "misleading"          # the original fields are still there


def test_ids_increase():
    first = history.save(make_result())
    second = history.save(make_result())
    assert second["id"] == first["id"] + 1


# ---------- get ----------

def test_get_returns_the_full_result():
    saved = history.save(make_result())
    assert history.get(saved["id"]) == saved       # same shape as the /predict response, nested parts included


def test_get_unknown_id_returns_none():
    assert history.get(999) is None


# ---------- list_items ----------

def test_list_is_newest_first():
    for i in range(3):
        history.save(make_result(text=f"Text number {i} for the history test."))
    items = history.list_items()["items"]
    assert [item["id"] for item in items] == [3, 2, 1]


def test_list_items_are_short():
    history.save(make_result())
    item = history.list_items()["items"][0]
    assert "result_json" not in item and "expert_probs" not in item
    assert item["topic"] == "Health and prevention advice"   # the topic name only


@pytest.mark.parametrize("limit, expected", [(1, 1), (3, 3), (10, 5)])
def test_limit(limit, expected):
    for _ in range(5):
        history.save(make_result())
    result = history.list_items(limit=limit)
    assert len(result["items"]) == expected
    assert result["total"] == 5                    # total counts everything, not just this page


def test_filters():
    history.save(make_result(label="misleading", model_type="distilbert"))
    history.save(make_result(label="reliable", model_type="distilbert"))
    history.save(make_result(label="reliable", model_type="logreg"))

    assert history.list_items(label="reliable")["total"] == 2
    assert history.list_items(model_type="distilbert")["total"] == 2
    assert history.list_items(label="reliable", model_type="logreg")["total"] == 1
    assert history.list_items(label="misleading", model_type="logreg")["total"] == 0


def test_empty_history():
    assert history.list_items() == {"total": 0, "items": []}


# ---------- delete (state: saved -> deleted -> gone) ----------

def test_delete_then_get_and_delete_again():
    saved = history.save(make_result())
    assert history.delete(saved["id"]) is True
    assert history.get(saved["id"]) is None
    assert history.delete(saved["id"]) is False    # already gone


def test_delete_only_removes_that_item():
    first = history.save(make_result())
    second = history.save(make_result())
    history.delete(first["id"])
    assert history.get(second["id"]) is not None


# ---------- clear ----------

def test_clear_returns_count_and_empties():
    for _ in range(3):
        history.save(make_result())
    assert history.clear() == 3
    assert history.list_items()["total"] == 0


def test_clear_on_empty_history():
    assert history.clear() == 0


# ---------- error guessing: unusual text and SQL injection ----------

def test_quotes_unicode_and_line_breaks_are_kept():
    text = 'He said "it\'s fake" 😀\nSecond line — with a dash.'
    saved = history.save(make_result(text=text))
    assert history.get(saved["id"])["text"] == text


def test_sql_injection_in_text_is_stored_as_plain_text():
    text = "Robert'); DROP TABLE predictions; -- is a famous joke."
    saved = history.save(make_result(text=text))
    assert history.get(saved["id"])["text"] == text
    assert history.list_items()["total"] == 1      # the table still exists


def test_sql_injection_in_filter_matches_nothing():
    history.save(make_result())
    assert history.list_items(label="reliable' OR '1'='1")["total"] == 0
    assert history.list_items()["total"] == 1


# ---------- sign-in sessions ----------

def test_save_keeps_user_and_session():
    saved = history.save(make_result(), "admin", "session-a")
    assert saved["username"] == "admin" and saved["session_id"] == "session-a"
    assert history.get(saved["id"])["session_id"] == "session-a"
    item = history.list_items()["items"][0]
    assert item["username"] == "admin" and item["session_id"] == "session-a"


def test_save_without_session_stores_nulls():
    saved = history.save(make_result())
    assert saved["username"] is None and saved["session_id"] is None


def test_list_and_clear_one_session():
    history.save(make_result(), "admin", "session-a")
    history.save(make_result(), "admin", "session-a")
    history.save(make_result(), "admin", "session-b")
    assert history.list_items(session_id="session-a")["total"] == 2
    assert history.clear("session-a") == 2
    remaining = history.list_items()
    assert remaining["total"] == 1 and remaining["items"][0]["session_id"] == "session-b"


def test_init_db_upgrades_an_older_database():
    # history.db files made before sessions existed have no username/session_id columns
    with history._connect() as conn:
        conn.execute("DROP TABLE predictions")
        conn.execute("""CREATE TABLE predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, text TEXT NOT NULL,
            label TEXT NOT NULL, prob_misleading REAL NOT NULL, model_type TEXT NOT NULL, mode TEXT NOT NULL,
            area_used TEXT, detected_area TEXT, topic TEXT, result_json TEXT NOT NULL)""")
        conn.execute("""INSERT INTO predictions (created_at, text, label, prob_misleading, model_type, mode,
                        result_json) VALUES ('2026-01-01T00:00:00Z', 'old scan', 'reliable', 0.1, 'logreg',
                        'auto', '{}')""")
    history.init_db()
    old = history.list_items()["items"][0]
    assert old["text"] == "old scan" and old["session_id"] is None
    history.save(make_result(), "admin", "session-a")
    assert history.list_items(session_id="session-a")["total"] == 1
