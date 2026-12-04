"""SQLite long-term memory store for user facts, preferences, and notes."""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from src.config import DATA_DIR

MEMORY_DB_PATH = DATA_DIR / "vektor_memory.db"


def _get_connection(db_path: Path = MEMORY_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with dictionary-like row access."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_memory_db(db_path: Path = MEMORY_DB_PATH) -> None:
    """Create the notes table if it does not exist yet."""
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL DEFAULT 'general',
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_note(content: str, category: str = "general", db_path: Path = MEMORY_DB_PATH) -> Dict[str, Any]:
    """Insert a new long-term memory note and return the created record."""
    clean_content = content.strip()
    clean_category = (category or "general").strip().lower() or "general"
    if not clean_content:
        raise ValueError("Note content cannot be empty.")
    if len(clean_content) > 1000:
        raise ValueError("Note content is too long (max 1000 characters).")

    init_memory_db(db_path)
    now = datetime.now(timezone.utc).isoformat()

    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            "INSERT INTO notes (category, content, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (clean_category, clean_content, now, now),
        )
        conn.commit()
        note_id = cursor.lastrowid

    return {"id": note_id, "category": clean_category, "content": clean_content, "updated_at": now}


def query_notes(
    keyword: str = "",
    category: str = "",
    limit: int = 10,
    db_path: Path = MEMORY_DB_PATH,
) -> List[Dict[str, Any]]:
    """Search saved notes by optional keyword and/or category."""
    init_memory_db(db_path)
    safe_limit = max(1, min(int(limit), 50))

    sql = "SELECT id, category, content, created_at, updated_at FROM notes WHERE 1=1"
    params: List[Any] = []

    if keyword.strip():
        sql += " AND LOWER(content) LIKE ?"
        params.append(f"%{keyword.strip().lower()}%")
    if category.strip():
        sql += " AND LOWER(category) = ?"
        params.append(category.strip().lower())

    sql += " ORDER BY id DESC LIMIT ?"
    params.append(safe_limit)

    with _get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(row) for row in rows]


def update_note(note_id: int, new_content: str, db_path: Path = MEMORY_DB_PATH) -> Dict[str, Any] | None:
    """Update an existing note's content by ID."""
    clean_content = new_content.strip()
    if not clean_content:
        raise ValueError("New content cannot be empty.")
    if len(clean_content) > 1000:
        raise ValueError("Note content is too long (max 1000 characters).")

    init_memory_db(db_path)
    now = datetime.now(timezone.utc).isoformat()

    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            "UPDATE notes SET content = ?, updated_at = ? WHERE id = ?",
            (clean_content, now, int(note_id)),
        )
        conn.commit()
        if cursor.rowcount == 0:
            return None
        row = conn.execute(
            "SELECT id, category, content, created_at, updated_at FROM notes WHERE id = ?",
            (int(note_id),),
        ).fetchone()
    return dict(row) if row else None


def delete_note(note_id: int, db_path: Path = MEMORY_DB_PATH) -> bool:
    """Delete a note by ID. Returns True if a row was removed."""
    init_memory_db(db_path)
    with _get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM notes WHERE id = ?", (int(note_id),))
        conn.commit()
        return cursor.rowcount > 0
