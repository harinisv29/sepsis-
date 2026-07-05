import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime

from ml.config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_label TEXT NOT NULL,
    created_at TEXT NOT NULL,
    risk_probability REAL NOT NULL,
    risk_category TEXT NOT NULL,
    hours_of_data INTEGER NOT NULL,
    top_factors_json TEXT NOT NULL,
    risk_timeline_json TEXT NOT NULL,
    latest_vitals_json TEXT NOT NULL
);
"""


@contextmanager
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_connection() as conn:
        conn.execute(SCHEMA)


def save_prediction(patient_label, result):
    with get_connection() as conn:
        cur = conn.execute(
            """INSERT INTO predictions
               (patient_label, created_at, risk_probability, risk_category,
                hours_of_data, top_factors_json, risk_timeline_json, latest_vitals_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                patient_label,
                datetime.utcnow().isoformat(),
                result["risk_probability"],
                result["risk_category"],
                result["hours_of_data"],
                json.dumps(result["top_factors"]),
                json.dumps(result["risk_timeline"]),
                json.dumps(result["latest_vitals"]),
            ),
        )
        return cur.lastrowid


def get_prediction(prediction_id):
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM predictions WHERE id = ?", (prediction_id,)
        ).fetchone()
        return _row_to_dict(row) if row else None


def list_predictions(limit=50):
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [_row_to_dict(r) for r in rows]


def _row_to_dict(row):
    d = dict(row)
    d["top_factors"] = json.loads(d.pop("top_factors_json"))
    d["risk_timeline"] = json.loads(d.pop("risk_timeline_json"))
    d["latest_vitals"] = json.loads(d.pop("latest_vitals_json"))
    return d
