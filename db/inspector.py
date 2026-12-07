import sqlite3
from contextlib import closing
from pathlib import Path
from threading import Lock
from time import monotonic

import config

_CATALOG_CACHE: dict[tuple[str, int, int], dict] = {}
_CACHE_LOCK = Lock()


def quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def readonly(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(
        Path(path).resolve().as_uri() + "?mode=ro",
        uri=True,
        timeout=2,
        isolation_level=None,
    )
    conn.execute("PRAGMA trusted_schema = OFF")
    conn.execute("PRAGMA query_only = ON")
    conn.execute("PRAGMA cache_size = -100000")
    conn.execute("PRAGMA temp_store = MEMORY")
    conn.execute("PRAGMA mmap_size = 268435456")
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
            columns = [
                {"name": row[1], "type": row[2], "pk": row[5], "not_null": bool(row[3])}
                for row in conn.execute(f"PRAGMA table_xinfo({quote(name)})")
                if row[6] != 1
            ]
            foreign_keys = [
                {
                    "table": row[2],
                    "from": row[3],
                    "to": row[4],
                    "on_update": row[5],
                    "on_delete": row[6],
                }
                for row in conn.execute(f"PRAGMA foreign_key_list({quote(name)})")
            ]
        schema[name] = {"kind": kind, "columns": columns, "foreign_keys": foreign_keys}
    return schema


def get_schema(db_path: Path) -> dict:
    with closing(readonly(db_path)) as conn:
        return schema_from_connection(conn)


def _stat1_estimates(conn: sqlite3.Connection) -> dict[str, int]:
    """Read SQLite ANALYZE stats if available for instant O(1) large-table counts."""
    has_stat = conn.execute(
        "SELECT 1 FROM sqlite_schema WHERE name = 'sqlite_stat1'"
    ).fetchone()
    if not has_stat:
        return {}
    estimates = {}
    for tbl, _, stat in conn.execute("SELECT tbl, idx, stat FROM sqlite_stat1"):
        if stat:
            first = str(stat).split(" ", 1)[0]
            if first.isdigit():
                estimates.setdefault(tbl.lower(), int(first))
    return estimates


def _fast_table_count(conn: sqlite3.Connection, table: str, kind: str, stat1: dict[str, int], fast_limit: int = 250_000) -> int | None:
    if kind == "view":
        return None
    if table.lower() in stat1:
        return stat1[table.lower()]
    try:
        # Check quick rowid upper bound for integer-rowid tables to avoid scanning multi-million-row tables on catalog load
        row = conn.execute(f"SELECT MAX(_rowid_) FROM {quote(table)}").fetchone()
        max_rowid = row[0] if row else None
        if max_rowid is not None and max_rowid > fast_limit:
            return int(max_rowid)
    except sqlite3.Error:
        pass
    try:
        return int(conn.execute(f"SELECT count(*) FROM {quote(table)}").fetchone()[0])
    except sqlite3.Error:
        return None


def cached_schema_and_counts(db_path: Path) -> tuple[dict, dict[str, int | None]]:
    """Return schema and fast row counts cached by (resolved path, mtime_ns, size)."""
    resolved = db_path.resolve()
    stat = resolved.stat()
    key = (str(resolved), stat.st_mtime_ns, stat.st_size)
    with _CACHE_LOCK:
        cached = _CATALOG_CACHE.get(key)
        if cached is not None:
            return cached["schema"], cached["counts"]

    with closing(readonly(resolved)) as conn:
        schema = schema_from_connection(conn)
        stat1 = _stat1_estimates(conn)
        counts = {
            name: _fast_table_count(conn, name, entry["kind"], stat1)
            for name, entry in schema.items()
            if entry["kind"] != "index"
        }

    with _CACHE_LOCK:
        # Keep cache bounded to 128 database snapshots
        if len(_CATALOG_CACHE) >= 128:
            _CATALOG_CACHE.clear()
        _CATALOG_CACHE[key] = {"schema": schema, "counts": counts}
    return schema, counts


def schema_as_text(schema: dict) -> str:
    return (
        ", ".join(
            f"{name}({', '.join(col['name'] for col in entry['columns'])})"
            for name, entry in schema.items()
            if entry["kind"] != "index"
        )
        or "(empty)"
    )


def table_exists(db_path: Path, table: str) -> bool:
    return any(
        name.lower() == table.lower() and entry["kind"] != "index"
        for name, entry in get_schema(db_path).items()
    )


def row_count(db_path: Path, table: str) -> int:
    with closing(readonly(db_path)) as conn:
        return conn.execute(f"SELECT count(*) FROM {quote(table)}").fetchone()[0]


def read_table(db_path: Path, table: str, limit: int = config.UI_TABLE_PREVIEW_ROWS) -> tuple[list[str], list[tuple]]:
    with closing(readonly(db_path)) as conn:
        cursor = conn.execute(
            f"SELECT * FROM {quote(table)} LIMIT ?",
            (max(0, min(limit, config.UI_TABLE_PREVIEW_ROWS)),),
        )
        return [column[0] for column in cursor.description], cursor.fetchall()
