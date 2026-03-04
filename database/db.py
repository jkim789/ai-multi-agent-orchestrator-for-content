"""Database module for the AI Multi-Agent Orchestrator.

Provides SQLite database initialization, connection management,
and CRUD operations for tasks and agent traces.
"""

import sqlite3
import os
import json
from typing import Optional


DATABASE_PATH = os.getenv("DATABASE_PATH", "data/orchestrator.db")


def get_connection() -> sqlite3.Connection:
    """Create and return a SQLite database connection with row factory."""
    os.makedirs(os.path.dirname(DATABASE_PATH), exist_ok=True)
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db() -> None:
    """Initialize database tables and indexes."""
    conn = get_connection()
    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY,
                topic TEXT NOT NULL,
                custom_instructions TEXT DEFAULT '',
                require_approval BOOLEAN DEFAULT FALSE,
                status TEXT DEFAULT 'processing',
                created_at TEXT NOT NULL,
                completed_at TEXT,
                research_brief TEXT,
                article_draft TEXT,
                final_article TEXT,
                editor_changelog TEXT,
                evaluation_json TEXT,
                total_tokens_used INTEGER DEFAULT 0,
                total_cost_usd REAL DEFAULT 0.0,
                total_duration_ms INTEGER DEFAULT 0,
                error_message TEXT
            );

            CREATE TABLE IF NOT EXISTS agent_traces (
                trace_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                agent_name TEXT NOT NULL,
                action TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                duration_ms INTEGER,
                input_summary TEXT,
                output_summary TEXT,
                tool_name TEXT,
                tool_input TEXT,
                tool_output TEXT,
                tokens_input INTEGER DEFAULT 0,
                tokens_output INTEGER DEFAULT 0,
                cost_estimate_usd REAL DEFAULT 0.0,
                FOREIGN KEY (task_id) REFERENCES tasks(task_id)
            );

            CREATE INDEX IF NOT EXISTS idx_traces_task_id ON agent_traces(task_id);
            CREATE INDEX IF NOT EXISTS idx_traces_timestamp ON agent_traces(timestamp);
        """)
        conn.commit()
    finally:
        conn.close()


def create_task(
    task_id: str,
    topic: str,
    custom_instructions: str,
    require_approval: bool,
    created_at: str,
) -> None:
    """Insert a new task record."""
    conn = get_connection()
    try:
        conn.execute(
            """INSERT INTO tasks (task_id, topic, custom_instructions, require_approval, status, created_at)
               VALUES (?, ?, ?, ?, 'processing', ?)""",
            (task_id, topic, custom_instructions, require_approval, created_at),
        )
        conn.commit()
    finally:
        conn.close()


def update_task(task_id: str, **fields) -> None:
    """Update specific fields on a task record."""
    if not fields:
        return
    set_clause = ", ".join(f"{k} = ?" for k in fields)
    values = list(fields.values())
    values.append(task_id)
    conn = get_connection()
    try:
        conn.execute(f"UPDATE tasks SET {set_clause} WHERE task_id = ?", values)
        conn.commit()
    finally:
        conn.close()


def get_task(task_id: str) -> Optional[dict]:
    """Retrieve a single task by ID."""
    conn = get_connection()
    try:
        row = conn.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
        if row is None:
            return None
        task = dict(row)
        if task.get("evaluation_json"):
            task["evaluation"] = json.loads(task["evaluation_json"])
        return task
    finally:
        conn.close()


def get_all_tasks() -> list[dict]:
    """Retrieve all tasks ordered by creation time descending."""
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT task_id, topic, status, created_at, evaluation_json FROM tasks ORDER BY created_at DESC"
        ).fetchall()
        result = []
        for row in rows:
            task = dict(row)
            overall_score = None
            if task.get("evaluation_json"):
                try:
                    ev = json.loads(task["evaluation_json"])
                    overall_score = ev.get("overall", {}).get("score")
                except (json.JSONDecodeError, AttributeError):
                    pass
            task["overall_score"] = overall_score
            del task["evaluation_json"]
            result.append(task)
        return result
    finally:
        conn.close()


def insert_trace(
    trace_id: str,
    task_id: str,
    agent_name: str,
    action: str,
    timestamp: str,
    duration_ms: Optional[int] = None,
    input_summary: Optional[str] = None,
    output_summary: Optional[str] = None,
    tool_name: Optional[str] = None,
    tool_input: Optional[str] = None,
    tool_output: Optional[str] = None,
    tokens_input: int = 0,
    tokens_output: int = 0,
    cost_estimate_usd: float = 0.0,
) -> None:
    """Insert a new agent trace record."""
    conn = get_connection()
    try:
        conn.execute(
            """INSERT INTO agent_traces
               (trace_id, task_id, agent_name, action, timestamp, duration_ms,
                input_summary, output_summary, tool_name, tool_input, tool_output,
                tokens_input, tokens_output, cost_estimate_usd)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (trace_id, task_id, agent_name, action, timestamp, duration_ms,
             input_summary, output_summary, tool_name, tool_input, tool_output,
             tokens_input, tokens_output, cost_estimate_usd),
        )
        conn.commit()
    finally:
        conn.close()


def get_traces(task_id: str) -> list[dict]:
    """Retrieve all traces for a task ordered by timestamp."""
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM agent_traces WHERE task_id = ? ORDER BY timestamp ASC",
            (task_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()
