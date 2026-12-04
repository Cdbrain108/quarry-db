"""Explorer cache for SQLite (mtime-keyed) and Supabase (TTL-keyed) reads.

SQLite caches key on directory/file mtime_ns so local explorer reruns are
instant and never stale. Supabase connection status, schema, row counts, and
previews share TTL caches. Writes and manual refreshes call invalidate().
"""

from pathlib import Path

import streamlit as st

import config
from db import manager
from db.backends import get_backend

TTL_SECONDS = 60


def workspace_stamp() -> tuple[str, int]:
    """Return the workspace directory path and mtime_ns for cache keying."""
    root = config.WORKSPACE_DIR
    try:
        return str(root), root.stat().st_mtime_ns
    except OSError:
        return str(root), 0


def sqlite_file_stamp(database: str) -> tuple[str, int, int]:
    """Return the workspace path and db/wal mtime_ns values for cache keying."""
    root = str(config.WORKSPACE_DIR)
    try:
        path = manager.database_path(database)
        wal = Path(f"{path}-wal")
        return (
            root,
            path.stat().st_mtime_ns if path.exists() else 0,
            wal.stat().st_mtime_ns if wal.exists() else 0,
        )
    except (OSError, ValueError):
        return root, 0, 0


@st.cache_data(show_spinner=False, max_entries=8)
def sqlite_databases(workspace_dir: str, dir_mtime_ns: int) -> list[str]:
    del workspace_dir, dir_mtime_ns
    return get_backend("sqlite").list_databases()


@st.cache_data(show_spinner=False, max_entries=32)
def sqlite_schema(database: str, workspace_dir: str, db_mtime_ns: int, wal_mtime_ns: int):
    del workspace_dir, db_mtime_ns, wal_mtime_ns
    return get_backend("sqlite").get_schema(database)


@st.cache_data(show_spinner=False, max_entries=32)
def sqlite_table_preview(database: str, table: str, limit: int,
                         workspace_dir: str, db_mtime_ns: int, wal_mtime_ns: int):
    del workspace_dir, db_mtime_ns, wal_mtime_ns
    return get_backend("sqlite").read_table(database, table, limit)


@st.cache_data(ttl=TTL_SECONDS, show_spinner=False, max_entries=256)
def row_count(dialect: str, database: str, table: str) -> int:
    return get_backend(dialect).row_count(database, table)


@st.cache_data(ttl=120, show_spinner=False, max_entries=4)
def supabase_explorer(database: str):
    from db.backends.postgres_backend import PostgresBackend

    return PostgresBackend().inspect_source(database)


@st.cache_data(ttl=TTL_SECONDS, show_spinner=False, max_entries=16)
def supabase_table_preview(database: str, table: str, limit: int):
    return get_backend("postgres").read_table(database, table, limit)


def invalidate() -> None:
    """Drop cached explorer data after a database change or manual refresh."""
    sqlite_databases.clear()
    sqlite_schema.clear()
    sqlite_table_preview.clear()
    row_count.clear()
    supabase_explorer.clear()
    supabase_table_preview.clear()
