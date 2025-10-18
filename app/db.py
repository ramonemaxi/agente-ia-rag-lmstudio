import os
import sqlite3
import time
import uuid
from typing import List, Dict, Any, Optional, Tuple

DB_PATH = os.environ.get("AGENTE_DB_PATH", "agente.db")

SCHEMA = [
    """
    CREATE TABLE IF NOT EXISTS settings (
        key TEXT PRIMARY KEY,
        value TEXT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT NOT NULL,
        content TEXT NOT NULL,
        created_at REAL NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS chunks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        doc_id INTEGER NOT NULL,
        chunk_index INTEGER NOT NULL,
        text TEXT NOT NULL,
        FOREIGN KEY(doc_id) REFERENCES documents(id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        title TEXT,
        created_at REAL NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        created_at REAL NOT NULL,
        FOREIGN KEY(session_id) REFERENCES sessions(id)
    );
    """
]


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_conn()
    try:
        cur = conn.cursor()
        for stmt in SCHEMA:
            cur.executescript(stmt)
        # Migration: add taken_by_admin to sessions if missing
        cur.execute("PRAGMA table_info(sessions)")
        cols = [row[1] for row in cur.fetchall()]
        if "taken_by_admin" not in cols:
            cur.execute("ALTER TABLE sessions ADD COLUMN taken_by_admin INTEGER NOT NULL DEFAULT 0")
        conn.commit()
    finally:
        conn.close()


# Documents and chunks

def chunk_text(text: str, max_chars: int = 800) -> List[str]:
    # Simple chunking by paragraphs and size
    parts: List[str] = []
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        while len(para) > max_chars:
            parts.append(para[:max_chars])
            para = para[max_chars:]
        if para:
            parts.append(para)
    return parts if parts else ([text] if text else [])


def insert_document(filename: str, content: str) -> Tuple[int, int]:
    now = time.time()
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute("INSERT INTO documents(filename, content, created_at) VALUES (?, ?, ?)", (filename, content, now))
        doc_id = cur.lastrowid
        chunks = chunk_text(content)
        for idx, ch in enumerate(chunks):
            cur.execute("INSERT INTO chunks(doc_id, chunk_index, text) VALUES (?, ?, ?)", (doc_id, idx, ch))
        conn.commit()
        return doc_id, len(chunks)
    finally:
        conn.close()


def list_documents() -> List[Dict[str, Any]]:
    conn = get_conn()
    try:
        cur = conn.cursor()
        rows = cur.execute("SELECT id, filename, created_at FROM documents ORDER BY id DESC").fetchall()
        return [{"id": r["id"], "filename": r["filename"], "created_at": r["created_at"]} for r in rows]
    finally:
        conn.close()


def fetch_all_chunks() -> List[Dict[str, Any]]:
    conn = get_conn()
    try:
        cur = conn.cursor()
        rows = cur.execute("SELECT id, doc_id, chunk_index, text FROM chunks").fetchall()
        return [{"id": r["id"], "doc_id": r["doc_id"], "chunk_index": r["chunk_index"], "text": r["text"]} for r in rows]
    finally:
        conn.close()


# Sessions and messages

def get_session(session_id: str) -> Optional[Dict[str, Any]]:
    conn = get_conn()
    try:
        cur = conn.cursor()
        row = cur.execute(
            "SELECT id, title, created_at, COALESCE(taken_by_admin, 0) as taken_by_admin FROM sessions WHERE id=?",
            (session_id,),
        ).fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "taken_by_admin": int(row["taken_by_admin"]) == 1,
        }
    finally:
        conn.close()

def get_session_taken(session_id: str) -> bool:
    s = get_session(session_id)
    return bool(s and s.get("taken_by_admin"))


def set_session_takeover(session_id: str, taken: bool) -> None:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute("UPDATE sessions SET taken_by_admin=? WHERE id=?", (1 if taken else 0, session_id))
        conn.commit()
    finally:
        conn.close()


def create_session(title: Optional[str] = None) -> str:
    sid = str(uuid.uuid4())
    now = time.time()
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute("INSERT INTO sessions(id, title, created_at) VALUES (?, ?, ?)", (sid, title, now))
        conn.commit()
        return sid
    finally:
        conn.close()


def list_sessions() -> List[Dict[str, Any]]:
    conn = get_conn()
    try:
        cur = conn.cursor()
        rows = cur.execute("SELECT id, title, created_at, COALESCE(taken_by_admin, 0) as taken_by_admin FROM sessions ORDER BY created_at DESC").fetchall()
        return [{"id": r["id"], "title": r["title"], "created_at": r["created_at"], "taken_by_admin": int(r["taken_by_admin"]) == 1} for r in rows]
    finally:
        conn.close()


def add_message(session_id: str, role: str, content: str) -> int:
    now = time.time()
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute("INSERT INTO messages(session_id, role, content, created_at) VALUES (?, ?, ?, ?)", (session_id, role, content, now))
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_messages(session_id: str) -> List[Dict[str, Any]]:
    conn = get_conn()
    try:
        cur = conn.cursor()
        rows = cur.execute("SELECT role, content, created_at FROM messages WHERE session_id=? ORDER BY id ASC", (session_id,)).fetchall()
        return [{"role": r["role"], "content": r["content"], "created_at": r["created_at"]} for r in rows]
    finally:
        conn.close()


# Settings (extra prompt)

def get_setting(key: str, default: str = "") -> str:
    conn = get_conn()
    try:
        cur = conn.cursor()
        row = cur.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return row[0] if row else default
    finally:
        conn.close()


def set_setting(key: str, value: str) -> None:
    conn = get_conn()
    try:
        cur = conn.cursor()
        cur.execute("INSERT INTO settings(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))
        conn.commit()
    finally:
        conn.close()
