import duckdb

import config
from db import manager
from db.inspector import cached_schema_and_counts
from db.sandbox import SandboxResult, display_cell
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
) -> SandboxResult:
    """Attach multiple workspace SQLite DBs in read-only DuckDB and execute validated cross-DB SQL."""
    if not databases:
        return SandboxResult(False, "No databases available for cross-database query.")
    max_rows = config.MAX_RESULT_ROWS if limit is None else limit
    schemas_by_db = {}
    db_paths = {}
    for db_name in databases:
        path = manager.database_path(db_name)
        if not path.is_file():
            return SandboxResult(False, f'Database "{db_name}" does not exist.')
        schema, _ = cached_schema_and_counts(path)
        schemas_by_db[db_name] = schema
        db_paths[db_name] = path.resolve()

    guard = validate_federated_sql(statements, schemas_by_db)
    if not guard.ok:
        return SandboxResult(False, guard.error)

    conn = duckdb.connect(":memory:")
    try:
        conn.execute("SET threads TO 4")
        conn.execute("SET memory_limit = '512MB'")
        for db_name, db_path in db_paths.items():
            conn.execute(
                f"ATTACH '{_escape_duckdb_path(str(db_path))}' AS {_quote_ident(db_name)} (TYPE SQLITE, READ_ONLY)"
            )
        # Lock down external file/network access after attaching workspace DBs
        conn.execute("SET enable_external_access = false")

        result = SandboxResult(risk="read")
        for sql in statements:
            rel = conn.execute(sql)
            if rel.description:
                cols = [col[0] for col in rel.description]
                fetched = rel.fetchmany(max_rows + 1)
                truncated = len(fetched) > max_rows
                rows = [[display_cell(cell) for cell in row] for row in fetched[:max_rows]]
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
    except duckdb.Error as exc:
        return SandboxResult(False, f"Federated query failed: {exc}")
    finally:
        conn.close()
