"""User accounts for the website's sign-in, stored in the same SQLite file as the history (history.db).

Passwords are never stored: only a salted scrypt hash (Python's standard library), compared in constant time.
"""

import hashlib
import hmac
import re
import secrets
import sqlite3
from datetime import datetime, timezone

import history
from errors import ApiError

USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MIN_PASSWORD, MAX_PASSWORD = 8, 128
SCRYPT = {"n": 2**14, "r": 8, "p": 1, "dklen": 32}   # about 16 MB and a few tens of ms per hash


def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, **SCRYPT)


# Hashed when an unknown username signs in, so that answer takes as long as a wrong password
_DUMMY_SALT = secrets.token_bytes(16)
_DUMMY_HASH = _hash("not-a-real-password", _DUMMY_SALT)


def init_db():
    """Create the users table on first start-up (does nothing if it already exists)."""
    with history._connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                username      TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_salt BLOB NOT NULL,
                password_hash BLOB NOT NULL,
                created_at    TEXT NOT NULL
            )""")


def check_new_account(username: str, password: str) -> None:
    """Raise ApiError 422 when the username or password does not meet the rules."""
    if not USERNAME_PATTERN.fullmatch(username or ""):
        raise ApiError(422, "INVALID_INPUT",
                       "Username: 3 to 32 characters, letters, digits, dot, dash or underscore only.")
    if not MIN_PASSWORD <= len(password or "") <= MAX_PASSWORD:
        raise ApiError(422, "INVALID_INPUT", f"Password: {MIN_PASSWORD} to {MAX_PASSWORD} characters.")


def create(username: str, password: str) -> dict:
    """Register a new account; usernames are unique regardless of case. Returns {username, created_at}."""
    check_new_account(username, password)
    salt = secrets.token_bytes(16)
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        with history._connect() as conn:
            conn.execute("INSERT INTO users (username, password_salt, password_hash, created_at) VALUES (?, ?, ?, ?)",
                         (username, salt, _hash(password, salt), created_at))
    except sqlite3.IntegrityError:
        raise ApiError(409, "USERNAME_TAKEN", "This username is already taken.")
    return {"username": username, "created_at": created_at}


def authenticate(username: str, password: str) -> str | None:
    """The account's username as registered (its original letter case) if the password is right, otherwise None."""
    with history._connect() as conn:
        row = conn.execute("SELECT username, password_salt, password_hash FROM users WHERE username = ?",
                           (username or "",)).fetchone()
    if row is None:
        hmac.compare_digest(_hash(password or "", _DUMMY_SALT), _DUMMY_HASH)
        return None
    if hmac.compare_digest(_hash(password or "", row["password_salt"]), row["password_hash"]):
        return row["username"]
    return None
