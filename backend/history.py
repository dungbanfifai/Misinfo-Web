"""Prediction history, stored in a SQLite file (history.db) so it survives a server restart."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "history.db"   # next to this file


def _connect():
    # A new connection per call keeps it safe when FastAPI handles requests in different threads
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row        # rows behave like dictionaries: row["label"]
    return conn


def init_db():
    """Create the table on first start-up (does nothing if it already exists)."""
    with _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at      TEXT NOT NULL,
                text            TEXT NOT NULL,
                label           TEXT NOT NULL,
                prob_misleading REAL NOT NULL,
                model_type      TEXT NOT NULL,
                mode            TEXT NOT NULL,
                area_used       TEXT,
                detected_area   TEXT,
                topic           TEXT,
                result_json     TEXT NOT NULL
            )""")


def save(result: dict) -> dict:
    """Store one /predict result; returns it with its new id and created_at added."""
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with _connect() as conn:
        cur = conn.execute(
            """INSERT INTO predictions (created_at, text, label, prob_misleading, model_type, mode,
                                        area_used, detected_area, topic, result_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (created_at, result["text"], result["label"], result["prob_misleading"], result["model_type"],
             result["mode"], result["area_used"], result["detected_area"], result["topic"]["topic"],
             json.dumps(result)))
        new_id = cur.lastrowid
    return {"id": new_id, "created_at": created_at, **result}


def list_items(limit: int = 50, label: str | None = None, model_type: str | None = None) -> dict:
    """Newest first, optionally filtered; returns {"total": ..., "items": [...]}."""
    where, params = [], []
    if label:
        where.append("label = ?"); params.append(label)
    if model_type:
        where.append("model_type = ?"); params.append(model_type)
    where_sql = ("WHERE " + " AND ".join(where)) if where else ""
    with _connect() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM predictions {where_sql}", params).fetchone()[0]
        rows = conn.execute(
            f"""SELECT id, created_at, text, label, prob_misleading, model_type, mode, detected_area, topic
                FROM predictions {where_sql} ORDER BY id DESC LIMIT ?""", params + [limit]).fetchall()
    return {"total": total, "items": [dict(r) for r in rows]}


def get(item_id: int) -> dict | None:
    """One prediction in full (the same shape as the /predict response), or None."""
    with _connect() as conn:
        row = conn.execute("SELECT id, created_at, result_json FROM predictions WHERE id = ?", (item_id,)).fetchone()
    if row is None:
        return None
    return {"id": row["id"], "created_at": row["created_at"], **json.loads(row["result_json"])}


def delete(item_id: int) -> bool:
    """Remove one prediction; True if it existed."""
    with _connect() as conn:
        return conn.execute("DELETE FROM predictions WHERE id = ?", (item_id,)).rowcount > 0


def clear() -> int:
    """Remove every prediction; returns how many were removed."""
    with _connect() as conn:
        return conn.execute("DELETE FROM predictions").rowcount