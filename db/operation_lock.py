"""A process-owned SQLite lock. The OS releases it even if the worker is killed."""
import sqlite3
from pathlib import Path


def try_lock(path: Path, timeout: float = 0.0) -> sqlite3.Connection | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, isolation_level=None, timeout=timeout, check_same_thread=False)
    try:
        conn.execute('BEGIN IMMEDIATE')
        return conn
    except sqlite3.Error as exc:
        conn.close()
        if exc.sqlite_errorcode in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            return None
        raise
