from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OBSERVABILITY_DB_PATH = BASE_DIR / "observability.db"


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(OBSERVABILITY_DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_conn()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                retrieval_strategy TEXT,
                filters_used TEXT,
                fts_used TEXT,
                semantic_used TEXT,
                retrieved_card_ids TEXT,
                selected_card_ids TEXT,
                estimated_cost REAL,
                duration_seconds REAL,
                planner_input_tokens INTEGER,
                planner_output_tokens INTEGER,
                planner_cached_input_tokens INTEGER,
                answer_input_tokens INTEGER,
                answer_output_tokens INTEGER,
                answer_cached_input_tokens INTEGER,
                total_input_tokens INTEGER,
                total_output_tokens INTEGER,
                evaluation TEXT,
                payload_json TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                interaction_id INTEGER NOT NULL,
                rating TEXT NOT NULL,
                comment TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (interaction_id) REFERENCES interactions(id)
            )
            """
        )
        _ensure_columns(
            conn,
            "interactions",
            {
                "duration_seconds": "REAL",
                "planner_input_tokens": "INTEGER",
                "planner_output_tokens": "INTEGER",
                "planner_cached_input_tokens": "INTEGER",
                "answer_input_tokens": "INTEGER",
                "answer_output_tokens": "INTEGER",
                "answer_cached_input_tokens": "INTEGER",
                "total_input_tokens": "INTEGER",
                "total_output_tokens": "INTEGER",
            },
        )
        conn.commit()
    finally:
        conn.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_columns(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
    existing = {
        row["name"]
        for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
    }
    for column, column_type in columns.items():
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_type}")


def _usage_tokens(usage: dict | None) -> dict[str, int]:
    if not usage:
        return {
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_input_tokens": 0,
        }

    input_tokens = int(usage.get("input_tokens", 0) or 0)
    output_tokens = int(usage.get("output_tokens", 0) or 0)
    cached_input_tokens = int(
        (usage.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0
    )
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cached_input_tokens": cached_input_tokens,
    }


def log_interaction(session_id: str, question: str, payload: dict, duration_seconds: float | None = None) -> int:
    init_db()
    conn = get_conn()
    try:
        planner_usage = _usage_tokens((payload.get("usage") or {}).get("planner"))
        answer_usage = _usage_tokens((payload.get("usage") or {}).get("answer"))
        cursor = conn.execute(
            """
            INSERT INTO interactions (
                session_id,
                question,
                answer,
                retrieval_strategy,
                filters_used,
                fts_used,
                semantic_used,
                retrieved_card_ids,
                selected_card_ids,
                estimated_cost,
                duration_seconds,
                planner_input_tokens,
                planner_output_tokens,
                planner_cached_input_tokens,
                answer_input_tokens,
                answer_output_tokens,
                answer_cached_input_tokens,
                total_input_tokens,
                total_output_tokens,
                evaluation,
                payload_json,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                question,
                payload.get("answer", ""),
                payload.get("retrieval_strategy"),
                json.dumps(payload.get("filters_used", {}), default=str),
                payload.get("fts_used"),
                payload.get("semantic_used"),
                json.dumps(payload.get("retrieved_card_ids", []), default=str),
                json.dumps(payload.get("card_ids", []), default=str),
                float(payload.get("estimated_cost", 0.0)),
                duration_seconds,
                planner_usage["input_tokens"],
                planner_usage["output_tokens"],
                planner_usage["cached_input_tokens"],
                answer_usage["input_tokens"],
                answer_usage["output_tokens"],
                answer_usage["cached_input_tokens"],
                planner_usage["input_tokens"] + answer_usage["input_tokens"],
                planner_usage["output_tokens"] + answer_usage["output_tokens"],
                payload.get("evaluation"),
                json.dumps(payload, default=str),
                _now(),
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)
    finally:
        conn.close()


def log_feedback(interaction_id: int, rating: str, comment: str | None) -> None:
    init_db()
    conn = get_conn()
    try:
        conn.execute(
            """
            INSERT INTO feedback (interaction_id, rating, comment, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (interaction_id, rating, comment, _now()),
        )
        conn.commit()
    finally:
        conn.close()


def get_summary() -> dict:
    init_db()
    conn = get_conn()
    try:
        interactions = conn.execute("SELECT COUNT(*) AS count FROM interactions").fetchone()["count"]
        feedback = conn.execute("SELECT COUNT(*) AS count FROM feedback").fetchone()["count"]
        helpful = conn.execute(
            "SELECT COUNT(*) AS count FROM feedback WHERE rating = ?",
            ("Helpful",),
        ).fetchone()["count"]
        not_helpful = conn.execute(
            "SELECT COUNT(*) AS count FROM feedback WHERE rating = ?",
            ("Not helpful",),
        ).fetchone()["count"]
        return {
            "interactions": int(interactions),
            "feedback": int(feedback),
            "helpful": int(helpful),
            "not_helpful": int(not_helpful),
        }
    finally:
        conn.close()


def load_interactions_df(limit: int | None = None) -> pd.DataFrame:
    import pandas as pd

    init_db()
    conn = get_conn()
    try:
        query = """
        SELECT
            i.*,
            f.rating AS feedback_rating,
            f.comment AS feedback_comment
        FROM interactions i
        LEFT JOIN feedback f
            ON f.interaction_id = i.id
        ORDER BY datetime(i.created_at) DESC, i.id DESC
        """
        if limit is not None:
            query += " LIMIT ?"
            df = pd.read_sql_query(query, conn, params=[limit])
        else:
            df = pd.read_sql_query(query, conn)

        if not df.empty:
            df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
            for column in ["duration_seconds", "estimated_cost"]:
                if column in df.columns:
                    df[column] = pd.to_numeric(df[column], errors="coerce")
        return df
    finally:
        conn.close()


def load_feedback_df(limit: int | None = None) -> pd.DataFrame:
    import pandas as pd

    init_db()
    conn = get_conn()
    try:
        query = """
        SELECT *
        FROM feedback
        ORDER BY datetime(created_at) DESC, id DESC
        """
        if limit is not None:
            query += " LIMIT ?"
            df = pd.read_sql_query(query, conn, params=[limit])
        else:
            df = pd.read_sql_query(query, conn)

        if not df.empty:
            df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
        return df
    finally:
        conn.close()
