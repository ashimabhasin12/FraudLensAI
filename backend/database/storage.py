from contextlib import closing
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "backend/database/fraudlens.db"


def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():

    with closing(connect()) as conn:

        conn.execute("PRAGMA journal_mode=WAL")

        conn.execute("""
            CREATE TABLE IF NOT EXISTS analysis_logs (
                request_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                model TEXT NOT NULL,
                prediction INTEGER NOT NULL,
                score REAL NOT NULL,
                score_type TEXT NOT NULL,
                threshold REAL NOT NULL,
                matched_rules INTEGER NOT NULL,
                processing_time_ms REAL NOT NULL,
                reconstruction_error REAL NOT NULL
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_model
            ON analysis_logs(model)
        """)

        conn.commit()


def save_analysis(result):

    with closing(connect()) as conn:

        conn.execute("""
            INSERT INTO analysis_logs VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
        """, (
            result["request_id"],
            datetime.now(timezone.utc).isoformat(),
            result["model"],
            result["prediction"],
            result["score"],
            result["score_type"],
            result["threshold"],
            result["matched_rules"],
            result["processing_time_ms"],
            result["explanation"]["reconstruction_error"]
        ))

        conn.commit()


def get_statistics():

    with closing(connect()) as conn:

        row = conn.execute("""
            SELECT
                COUNT(*) AS total_analyses,
                COALESCE(SUM(prediction), 0) AS elevated_concern,
                COALESCE(SUM(1-prediction), 0) AS below_threshold,
                COALESCE(AVG(processing_time_ms), 0)
                    AS average_processing_time_ms
            FROM analysis_logs
        """).fetchone()

        return dict(row)


def get_model_statistics():

    with closing(connect()) as conn:

        rows = conn.execute("""
            SELECT
                model,
                COUNT(*) AS total_analyses,
                SUM(prediction) AS elevated_concern,
                AVG(processing_time_ms)
                    AS average_processing_time_ms
            FROM analysis_logs
            GROUP BY model
            ORDER BY total_analyses DESC
        """).fetchall()

        return [dict(row) for row in rows]

