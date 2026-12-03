import sqlite3
from contextlib import closing
from pathlib import Path
from time import monotonic

import config


def quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def readonly(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True,
                           timeout=2, isolation_level=None)
    conn.execute("PRAGMA trusted_schema = OFF")
    deadline = monotonic() + config.SANDBOX_TIMEOUT_SEC
    conn.set_progress_handler(lambda: monotonic() >= deadline, 1000)
    return conn


def schema_from_connection(conn: sqlite3.Connection) -> dict:
    schema = {}
    for name, kind in conn.execute("""
        SELECT name, type FROM sqlite_schema
        WHERE type IN ('table', 'view', 'index') AND lower(substr(name, 1, 7)) != 'sqlite_'
        ORDER BY name
    """):
        columns = []
        foreign_keys = []
        if kind != "index":
            columns = [{"name": row[1], "type": row[2], "pk": row[5], "not_null": bool(row[3])}
                       for row in conn.execute(f"PRAGMA table_xinfo({quote(name)})") if row[6] != 1]
            foreign_keys = [{"table": row[2], "from": row[3], "to": row[4],
                             "on_update": row[5], "on_delete": row[6]}
                            for row in conn.execute(f"PRAGMA foreign_key_list({quote(name)})")]
        schema[name] = {"kind": kind, "columns": columns, "foreign_keys": foreign_keys}
    return schema


def get_schema(db_path: Path) -> dict:
    with closing(readonly(db_path)) as conn:
        return schema_from_connection(conn)


def schema_as_text(schema: dict) -> str:
    return ", ".join(f"{name}({', '.join(col['name'] for col in entry['columns'])})"
                     for name, entry in schema.items() if entry["kind"] != "index") or "(empty)"


def table_exists(db_path: Path, table: str) -> bool:
    return any(name.lower() == table.lower() and entry["kind"] != "index"
               for name, entry in get_schema(db_path).items())


def row_count(db_path: Path, table: str) -> int:
    with closing(readonly(db_path)) as conn:
        return conn.execute(f"SELECT count(*) FROM {quote(table)}").fetchone()[0]


def read_table(db_path: Path, table: str, limit: int = config.UI_TABLE_PREVIEW_ROWS) -> tuple[list[str], list[tuple]]:
    with closing(readonly(db_path)) as conn:
        cursor = conn.execute(f"SELECT * FROM {quote(table)} LIMIT ?", (max(0, min(limit, config.UI_TABLE_PREVIEW_ROWS)),))
        return [column[0] for column in cursor.description], cursor.fetchall()
