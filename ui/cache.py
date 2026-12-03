"""Short-lived cache for per-table row counts.

The explorer caches row counts and Supabase data previews briefly across reruns.
Supabase connection status and schema share one read and expire together. Writes
clear the caches so changes appear immediately.
"""

import streamlit as st
from db.backends import get_backend

TTL_SECONDS = 10


@st.cache_data(ttl=TTL_SECONDS, show_spinner=False, max_entries=256)
def row_count(dialect: str, database: str, table: str) -> int:
    return get_backend(dialect).row_count(database, table)


@st.cache_data(ttl=15, show_spinner=False, max_entries=4)
def supabase_explorer(database: str):
    from db.backends.postgres_backend import PostgresBackend

    return PostgresBackend().inspect_source(database)


@st.cache_data(ttl=TTL_SECONDS, show_spinner=False, max_entries=16)
def supabase_table_preview(database: str, table: str, limit: int):
    return get_backend("postgres").read_table(database, table, limit)


def invalidate() -> None:
    """Drop cached explorer data after a database change."""
    row_count.clear()
    supabase_explorer.clear()
    supabase_table_preview.clear()
