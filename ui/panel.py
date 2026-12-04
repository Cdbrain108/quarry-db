import logging
from sqlite3 import Error as SQLiteError

import pandas as pd
import streamlit as st

from db import demo
import config
from db.backends import get_backend
from db.backends.base import BackendError
from db.sandbox import display_cell
from ui.cache import (
    invalidate,
    row_count,
    sqlite_databases,
    sqlite_file_stamp,
    sqlite_schema,
    sqlite_table_preview,
    supabase_explorer,
    supabase_table_preview,
    workspace_stamp,
)
from ui.chat import sql_text
from ui.styles import explorer_preview


def display_grid(columns, rows) -> None:
    # SQLite allows duplicate aliases and mixed storage classes; Arrow needs unique, typed columns.
    labels = []
    for column in columns:
        candidate = column
        suffix = 2
        while candidate in labels:
            candidate = f"{column} ({suffix})"
            suffix += 1
        labels.append(candidate)
    frame = pd.DataFrame([[display_cell(value) for value in row] for row in rows], columns=labels)
    for column, dtype in frame.dtypes.items():
        if pd.api.types.is_object_dtype(dtype):
            frame[column] = frame[column].map(lambda value: None if pd.isna(value) else str(value))
    st.dataframe(frame, hide_index=True, width="stretch", height="auto")


def pick_database(locked: bool, backend, available):
    session = st.session_state
    if session.active_db not in available and not locked:
        session.active_db = available[0] if backend.dialect == "postgres" and available else None
    selected = session.active_db if session.active_db in available else None
    if session.get("database-picker") != selected:
        session["database-picker"] = selected

    def select_database():
        session.active_db = session["database-picker"]

    return st.selectbox("Active database", available, index=None, key="database-picker", on_change=select_database,
                        disabled=locked or not available,
                        placeholder="Select a database" if available else "No databases yet")


def sample_action(locked: bool) -> None:
    if st.button("Load sample database", icon=":material/science:", disabled=locked):
        try:
            demo.load_sample()
        except (SQLiteError, OSError, ValueError) as exc:
            logging.getLogger(__name__).warning("Could not load the sample: %s", exc)
            st.error("The sample database could not be created. Check that the workspace is writable.")
        else:
            invalidate()
            st.session_state.active_db = demo.NAME
            st.session_state.notice = "Sample database ready"
            st.session_state.studio_open = True
            st.rerun()


def sample_query(locked: bool) -> None:
    if st.button("Run sample sales report", icon=":material/play_arrow:", disabled=locked):
        try:
            example = demo.run_example()
        except (SQLiteError, OSError, ValueError) as exc:
            logging.getLogger(__name__).warning("Sample query failed: %s", exc)
            st.error("Could not run the sample report. It needs the original sample tables.")
        else:
            st.session_state.last_run = {
                "database": demo.NAME, "request": "Sample report · Sales by product category",
                "result": {"columns": example.columns, "rows": example.rows, "truncated": example.truncated},
                "sql": [demo.QUERY], "status": "done", "changed_tables": {},
            }
            st.rerun()


def latest_result(run: dict) -> None:
    result = run.get("result")
    if not result or not result["columns"]:
        return
    with st.container(key="query-result", gap="xsmall"):
        count = len(result["rows"])
        rows = f"{count:,} {'row' if count == 1 else 'rows'} shown"
        if result["truncated"]:
            rows += " · Preview limited"
        st.html(f'<div class="studio-result-heading"><h3>Latest query result</h3><span>{rows}</span></div>')
        st.caption(run["request"])
        display_grid(result["columns"], result["rows"])


def tables_tab(backend, database, tables, changes) -> None:
    table_count = sum(entry["kind"] == "table" for entry in tables.values())
    column_count = sum(len(entry["columns"]) for entry in tables.values())
    st.html('<div class="studio-schema-overview" aria-label="Schema overview">'
            f'<div><strong>{table_count:,}</strong><span>Tables</span></div>'
            f'<div><strong>{len(tables) - table_count:,}</strong><span>Views</span></div>'
            f'<div><strong>{column_count:,}</strong><span>Columns</span></div></div>')
    if not tables:
        with st.container(key="explorer-empty"):
            explorer_preview("No tables yet", "Ask the assistant to create a table. Its columns and rows will appear here.",
                             illustrated=True)
        return
    for name, entry in tables.items():
        badge = changes.get(name, changes.get(name.lower()))
        label = f"{name} · {entry['kind'].title()}" + (f" · {badge.upper()}" if badge else "")
        details = st.expander(label, key=f"relation-{backend.dialect}-{database}:{name}",
                              icon=":material/table_view:", on_change="rerun")
        if not details.open:
            continue
        with details:
            try:
                count = row_count(backend.dialect, database, name)
                st.caption(f"{count:,} {'row' if count == 1 else 'rows'}")
            except (SQLiteError, BackendError):
                st.caption("Row count unavailable")
            for column in entry["columns"]:
                flags = [column["type"] or "untyped"]
                if column["pk"]:
                    flags.append("Primary key")
                if column["not_null"]:
                    flags.append("Required")
                st.text(f"{column['name']}  ·  {'  ·  '.join(flags)}")
            for fk in entry["foreign_keys"]:
                st.text(f"FK  {fk['from']} → {fk['table']}.{fk['to'] or '(primary key)'}")


def data_tab(backend, database, tables) -> None:
    if not tables:
        explorer_preview("No data to preview", "Create a table to browse its rows here.")
        return
    selected = st.selectbox("Table or view", list(tables), key=f"table-{database}")
    if selected:
        limit = config.UI_TABLE_PREVIEW_ROWS
        if backend.dialect == "postgres":
            columns, rows = supabase_table_preview(database, selected, limit)
        else:
            columns, rows = sqlite_table_preview(database, selected, limit, *sqlite_file_stamp(database))
        st.caption(f"Showing {len(rows):,} {'row' if len(rows) == 1 else 'rows'}" +
                   (" · Preview limit reached" if len(rows) == limit else ""))
        display_grid(columns, rows)


@st.fragment
def explorer_tabs(dialect: str, database: str, cloud_schema, run: dict) -> None:
    """Render Tables, Data, and Last SQL tabs inside an isolated fragment."""
    backend = get_backend(dialect)
    try:
        schemas, data, sql = st.tabs(["Tables", "Data", "Last SQL"], key=f"tabs-{dialect}-{database}",
                                     on_change="rerun")
        if schemas.open or data.open:
            schema = (cloud_schema if cloud_schema is not None
                      else sqlite_schema(database, *sqlite_file_stamp(database)) if dialect == "sqlite"
                      else backend.get_schema(database))
            tables = {name: entry for name, entry in schema.items() if entry["kind"] != "index"}
        if schemas.open:
            with schemas:
                tables_tab(backend, database, tables, run.get("changed_tables", {}))
        if data.open:
            with data:
                data_tab(backend, database, tables)
        if sql.open:
            with sql:
                if run.get("sql"):
                    st.caption("Verified and executed" if run["status"] == "done" else "Draft SQL from the last run")
                    st.code(sql_text(run["sql"]), language="sql")
                else:
                    explorer_preview("No SQL run yet", "SQL from the latest run on this database will appear here.")
    except BackendError as exc:
        st.error(str(exc))
    except (SQLiteError, OSError, ValueError) as exc:
        logging.getLogger(__name__).warning("Could not read %s: %s", database, exc)
        st.error("This database or view could not be read. Check that it is a valid, available SQLite file.")


def draw_panel(locked: bool) -> None:
    backend = get_backend(st.session_state.get("backend", "sqlite"))
    postgres = backend.dialect == "postgres"
    try:
        available = backend.list_databases() if postgres else sqlite_databases(*workspace_stamp())
    except BackendError as exc:
        available = []
        st.error(str(exc))
    with st.container(key="explorer-toolbar", horizontal=True, vertical_alignment="bottom", gap="xsmall"):
        database = pick_database(locked, backend, available)
        if st.button("", key="explorer-refresh", icon=":material/refresh:",
                     help="Refresh databases and schema", disabled=locked):
            invalidate()
            st.rerun()
    cloud_schema = None
    if postgres and database:
        from db.backends.postgres_backend import BACKUP_NOTICE, PREVIEW_NOTICE

        try:
            report, cloud_schema = supabase_explorer(database)
        except BackendError as exc:
            st.error(str(exc))
            return
        mode = "Read-write" if report.write_access else "Read-only" if report.mode == "read" else "Write grants incomplete"
        with st.container(key="connection-mode"):
            st.caption(f"Supabase · {mode}")
        if report.missing_read_grants:
            st.caption("The explorer shows tables this role can read.")
        with st.expander("How Supabase changes are previewed", icon=":material/info:"):
            st.caption(PREVIEW_NOTICE)
            if report.mode == "readwrite":
                st.caption(BACKUP_NOTICE)
    if database is None:
        with st.container(key="explorer-empty"):
            description = ("Choose a database above to browse its tables and query results." if postgres else
                           "Choose a database above to browse its tables, or load a sample to try the workspace.")
            explorer_preview("No database selected", description, illustrated=True)
            if not postgres:
                sample_action(locked)
        return
    run = st.session_state.last_run or {}
    if run.get("database") != database:
        run = {}
    if not postgres and database == demo.NAME:
        sample_query(locked)
    latest_result(run)
    explorer_tabs(backend.dialect, database, cloud_schema, run)
