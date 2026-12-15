"""Unit tests for users.py: creating accounts and checking passwords.

Every test uses its own empty database in a temporary folder, so the real history.db is never touched.
Run from backend/:  pytest tests/test_users.py -v
"""

import pytest

import history
import users
from errors import ApiError


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(history, "DB_PATH", tmp_path / "test_history.db")
    users.init_db()


def test_create_and_sign_in():
    created = users.create("alex", "correct-horse")
    assert created["username"] == "alex" and created["created_at"]
    assert users.authenticate("alex", "correct-horse") == "alex"
    assert users.authenticate("ALEX", "correct-horse") == "alex"     # name as registered
    assert users.authenticate("alex", "wrong-password") is None
    assert users.authenticate("nobody", "correct-horse") is None


def test_password_is_not_stored():
    users.create("alex", "correct-horse")
    with history._connect() as conn:
        row = conn.execute("SELECT * FROM users").fetchone()
    assert b"correct-horse" not in bytes(row["password_hash"]) and len(row["password_salt"]) == 16


def test_same_password_gets_different_hashes():
    users.create("alex", "same-password")
    users.create("sam", "same-password")
    with history._connect() as conn:
        hashes = [bytes(r["password_hash"]) for r in conn.execute("SELECT password_hash FROM users")]
    assert hashes[0] != hashes[1]


def test_username_must_be_unique_in_any_case():
    users.create("alex", "correct-horse")
    with pytest.raises(ApiError) as error:
        users.create("Alex", "another-password")
    assert error.value.status == 409 and error.value.code == "USERNAME_TAKEN"


@pytest.mark.parametrize("username, password", [
    ("ab", "long-enough"),              # name too short
    ("a" * 33, "long-enough"),          # name too long
    ("bad name", "long-enough"),        # space
    ("tên", "long-enough"),             # not a-z
    ("alex", "short"),                  # password too short
    ("alex", "p" * 129),                # password too long
])
def test_bad_accounts_are_rejected(username, password):
    with pytest.raises(ApiError) as error:
        users.create(username, password)
    assert error.value.status == 422
