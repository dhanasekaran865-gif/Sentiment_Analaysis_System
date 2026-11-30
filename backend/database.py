"""Small SQLite persistence layer for prediction history."""
import sqlite3
from pathlib import Path
from contextlib import contextmanager


@contextmanager
def _connect(path="data/predictions.sqlite3"):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(target), timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize(path="data/predictions.sqlite3"):
    with _connect(path) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            input_text TEXT NOT NULL,
            sentiment TEXT NOT NULL,
            confidence REAL,
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%S','now'))
        )""")


def add_prediction(input_text, sentiment, confidence=None, path="data/predictions.sqlite3"):
    initialize(path)
    with _connect(path) as db:
        cur = db.execute("INSERT INTO predictions(input_text,sentiment,confidence) VALUES(?,?,?)",
                         (str(input_text), str(sentiment), confidence))
        return cur.lastrowid


def get_history(limit=500, path="data/predictions.sqlite3"):
    initialize(path)
    with _connect(path) as db:
        query = "SELECT id,input_text,sentiment,confidence,created_at FROM predictions ORDER BY id DESC"
        if limit is None:
            rows = db.execute(query)
        else:
            rows = db.execute(query + " LIMIT ?", (int(limit),))
        return [dict(row) for row in rows]


def clear_history(path="data/predictions.sqlite3"):
    initialize(path)
    with _connect(path) as db:
        db.execute("DELETE FROM predictions")
