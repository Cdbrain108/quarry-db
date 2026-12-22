import threading
from sqlite3 import Error as SQLiteError
from time import monotonic

import duckdb

import config
from db import manager
from db.inspector import get_schema
from db.sandbox import SandboxResult, build_result_set, display_cell, effective_deadline
from safety.guardians import validate_federated_sql


def _escape_duckdb_path(path_str: str) -> str:
    return path_str.replace("'", "''")


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def run_federated_query(
    databases: list[str],
    statements: list[str],
    *,
    limit: int | None = None,
    timeout_sec: float | None = None,
    cancel_event: threading.Event | None = None,
    deadline_mono: float | None = None,
) -> SandboxResult:
    """Attach multiple workspace SQLite DBs in read-only DuckDB and execute validated cross-DB SQL."""
    if cancel_event is not None and cancel_event.is_set():
        return SandboxResult(False, "Cross-database query was cancelled.")
    if deadline_mono is not None and monotonic() >= deadline_mono:
        return SandboxResult(False, "Cross-database query exceeded the time limit. Simplify the query or narrow its scope.")
    if not databases:
        return SandboxResult(False, "No databases available for cross-database query.")
    max_rows = config.MAX_RESULT_ROWS if limit is None else limit
    deadline_mono = effective_deadline(config.FEDERATED_TIMEOUT_SEC if timeout_sec is None else timeout_sec, deadline_mono)
    schemas_by_db = {}
    db_paths = {}
    for db_name in databases:
        path = manager.database_path(db_name)
        if not path.is_file():
            return SandboxResult(False, f'Database "{db_name}" does not exist.')
        try:
            schemas_by_db[db_name] = get_schema(path, cancel_event=cancel_event, deadline_mono=deadline_mono)
        except TimeoutError:
            return SandboxResult(False, 'Cross-database query exceeded the time limit.')
        except (OSError, SQLiteError) as exc:
            return SandboxResult(False, f'Could not inspect source "{db_name}": {exc}')
        db_paths[db_name] = path.resolve()

    guard = validate_federated_sql(statements, schemas_by_db)
    if not guard.ok:
        return SandboxResult(False, guard.error)

    deadline_sec = config.FEDERATED_TIMEOUT_SEC if timeout_sec is None else timeout_sec
    conn = None
    guard_state = {"reason": None}
    try:
        conn = duckdb.connect(":memory:")
        from db.olap_cache import _apply_duckdb_pragmas, duckdb_interrupt_guard

        with duckdb_interrupt_guard(
            conn,
            timeout_sec=deadline_sec,
            deadline_mono=deadline_mono,
            cancel_event=cancel_event,
        ) as guard_state:
            _apply_duckdb_pragmas(conn, config.OLAP_CACHE_DIR)
            for db_name, db_path in db_paths.items():
                conn.execute(
                    f"ATTACH '{_escape_duckdb_path(str(db_path))}' AS {_quote_ident(db_name)} (TYPE SQLITE, READ_ONLY)"
                )
            # Lock down external file/network access after attaching workspace DBs
            conn.execute("SET enable_external_access = false")

            result = SandboxResult(risk="read", read_engine="duckdb")
            for sql in statements:
                if monotonic() >= deadline_mono or (cancel_event and cancel_event.is_set()):
                    raise duckdb.InterruptException('read interrupted')
                result.actual_engine_sql.append(sql)
                rel = conn.execute(sql)
                if rel.description:
                    cols = [col[0] for col in rel.description]
                    fetched = rel.fetchmany(max_rows + 1)
                    truncated = len(fetched) > max_rows
                    rows = [[display_cell(cell) for cell in row] for row in fetched[:max_rows]]
                    result.all_previews.append({"columns": cols, "rows": rows, "truncated": truncated})
                    result.result_sets.append(
                        build_result_set(len(result.result_sets), sql, cols, rows, truncated, read_engine=result.read_engine)
                    )
                    result.columns = cols
                    result.rows = rows
                    result.truncated = truncated
                    unit = "row" if len(rows) == 1 else "rows"
                    result.effects.append(
                        f"FEDERATED SELECT ({', '.join(databases)}): {'at least ' if truncated else ''}{len(rows):,} {unit}"
                    )
                    if not rows:
                        result.warnings.append("Cross-database query returned 0 rows.")
            return result
    except duckdb.InterruptException:
        if guard_state.get("reason") == "cancelled" or (cancel_event is not None and cancel_event.is_set()):
            return SandboxResult(False, "Cross-database query was cancelled.")
        return SandboxResult(False, "Cross-database query exceeded the time limit. Simplify the query or narrow its scope.")
    except duckdb.Error as exc:
        return SandboxResult(False, f"Federated query failed: {exc}")
    finally:
        if conn is not None:
            conn.close()
