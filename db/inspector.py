import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock
from time import monotonic

import config

@dataclass(frozen=True)
class CatalogMetadata:
    schema: dict
    counts: dict[str, int | None]
    estimated_counts: frozenset[str]


_CATALOG_CACHE: dict[Path, tuple[tuple, CatalogMetadata]] = {}
_CACHE_LOCK = Lock()


def quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _check_read_budget(cancel_event: Event | None, deadline_mono: float | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Database read was cancelled.")
    if deadline_mono is not None and monotonic() >= deadline_mono:
        raise TimeoutError("Database read exceeded its time budget.")


def readonly(
    path: Path,
    *,
    lock_timeout: float = 2,
    cancel_event: Event | None = None,
    deadline_mono: float | None = None,
) -> sqlite3.Connection:
    _check_read_budget(cancel_event, deadline_mono)
    if deadline_mono is not None:
        lock_timeout = max(0.0, min(lock_timeout, deadline_mono - monotonic()))
    conn = sqlite3.connect(
        Path(path).resolve().as_uri() + "?mode=ro",
        uri=True,
        timeout=lock_timeout,
        isolation_level=None,
    )
    conn.execute("PRAGMA trusted_schema = OFF")
    conn.execute("PRAGMA query_only = ON")
    conn.execute("PRAGMA cache_size = -100000")
    conn.execute("PRAGMA temp_store = MEMORY")
    conn.execute("PRAGMA mmap_size = 268435456")
    deadline = deadline_mono if deadline_mono is not None else monotonic() + config.SANDBOX_TIMEOUT_SEC
    conn.set_progress_handler(
        lambda: (cancel_event.is_set() if cancel_event is not None else False) or monotonic() >= deadline,
        1000,
    )
    return conn


def _is_olap_inspect_eligible(
    db_path: Path,
    table: str,
    column: str,
    *,
    cancel_event: Event | None = None,
    deadline_mono: float | None = None,
):
    try:
        if db_path.stat().st_size < config.OLAP_CACHE_MIN_BYTES:
            return False, None
    except OSError:
        return False, None

    from db.olap_cache import fresh_mirror

    mirror = fresh_mirror(db_path)
    if mirror is None:
        return False, None
    meta = mirror.metadata
    views = {str(v).lower() for v in meta.get("views", [])}
    if table.lower() in views:
        return False, None
    mixed_cols = {(str(t).lower(), str(c).lower()) for t, c in meta.get("mixed_columns", [])}
    if (table.lower(), column.lower()) in mixed_cols:
        return False, None

    lock_timeout = 0.1
    if deadline_mono is not None:
        lock_timeout = max(0.0, min(0.1, deadline_mono - monotonic()))
    with closing(readonly(db_path, lock_timeout=lock_timeout, cancel_event=cancel_event, deadline_mono=deadline_mono)) as sconn:
        try:
            row = sconn.execute(
                "SELECT sql FROM sqlite_schema WHERE type IN ('table', 'view') AND lower(name) = lower(?)",
                (table,),
            ).fetchone()
        finally:
            sconn.set_progress_handler(None, 0)
    if row and re.search(r"\bNOCASE\b", row[0] or "", re.IGNORECASE):
        return False, None
    return True, mirror


def inspect_column_values(
    db_path: Path,
    table: str,
    column: str,
    match_values: list[str],
    deadline: float,
    *,
    cancel_event: Event | None = None,
    deadline_mono: float | None = None,
    use_olap: bool = True,
) -> dict:
    """Return bounded, read-only evidence for a column already verified against the scoped schema."""
    observation = {"table": table, "column": column, "matching": match_values}
    eff_deadline = min(deadline, deadline_mono) if deadline_mono is not None else deadline
    if cancel_event is not None and cancel_event.is_set():
        return {**observation, "status": "cancelled", "reason": "cancelled"}
    if monotonic() >= eff_deadline:
        return {**observation, "status": "budget_exhausted", "reason": "deadline_exceeded"}

    identifier = quote(column)
    sample_limit = 12

    if use_olap:
        try:
            eligible, mirror = _is_olap_inspect_eligible(
                db_path, table, column, cancel_event=cancel_event, deadline_mono=eff_deadline
            )
        except sqlite3.OperationalError as exc:
            if "interrupted" in str(exc).lower():
                if cancel_event is not None and cancel_event.is_set():
                    return {**observation, "status": "cancelled", "reason": "cancelled"}
                return {**observation, "status": "unavailable", "reason": "timeout"}
            eligible, mirror = False, None
        except (sqlite3.Error, OSError):
            eligible, mirror = False, None

        if eligible and mirror is not None:
            import duckdb
            from db.olap_cache import duckdb_interrupt_guard, open_mirror_reader

            dconn = None
            guard_state = {"reason": None}
            try:
                dconn = open_mirror_reader(db_path, mirror)
                with duckdb_interrupt_guard(
                    dconn,
                    deadline_mono=eff_deadline,
                    cancel_event=cancel_event,
                ) as guard_state:
                    duck_text = f"CAST({identifier} AS VARCHAR)"
                    if match_values:
                        placeholders = ", ".join("?" for _ in match_values)
                        duck_sql = (
                            f"SELECT DISTINCT substr({duck_text}, 1, 100) "
                            f"FROM {quote(table)} "
                            f"WHERE {identifier} IS NOT NULL AND LOWER({duck_text}) IN ({placeholders}) "
                            f"LIMIT ?"
                        )
                        params = (*[str(v).lower() for v in match_values], sample_limit + 1)
                    else:
                        duck_sql = (
                            f"SELECT DISTINCT substr({duck_text}, 1, 100) "
                            f"FROM {quote(table)} "
                            f"WHERE {identifier} IS NOT NULL "
                            f"LIMIT ?"
                        )
                        params = (sample_limit + 1,)
                    rows = dconn.execute(duck_sql, params).fetchall()
                return {
                    **observation,
                    "status": "observed",
                    "values": [row[0] for row in rows[:sample_limit]],
                    "limited": len(rows) > sample_limit,
                    "engine": "duckdb",
                }
            except duckdb.InterruptException:
                if guard_state.get("reason") == "cancelled" or (cancel_event is not None and cancel_event.is_set()):
                    return {**observation, "status": "cancelled", "reason": "cancelled"}
                return {**observation, "status": "unavailable", "reason": "timeout"}
            except (duckdb.Error, OSError):
                pass
            finally:
                if dconn is not None:
                    dconn.close()

    if cancel_event is not None and cancel_event.is_set():
        return {**observation, "status": "cancelled", "reason": "cancelled"}
    if monotonic() >= eff_deadline:
        return {**observation, "status": "budget_exhausted", "reason": "deadline_exceeded"}

    text_value = f"CAST({identifier} AS TEXT)"
    predicate = f"typeof({identifier}) IN ('text', 'integer', 'real')"
    if match_values:
        placeholders = ", ".join("?" for _ in match_values)
        predicate += f" AND {text_value} COLLATE NOCASE IN ({placeholders})"
    try:
        with closing(
            readonly(
                db_path,
                lock_timeout=max(0.0, min(0.1, eff_deadline - monotonic())),
                cancel_event=cancel_event,
                deadline_mono=eff_deadline,
            )
        ) as conn:
            conn.set_progress_handler(
                lambda: (cancel_event.is_set() if cancel_event is not None else False)
                or monotonic() >= eff_deadline,
                500,
            )
            try:
                rows = conn.execute(
                    f"SELECT DISTINCT substr({text_value}, 1, 100) FROM {quote(table)} WHERE {predicate} LIMIT ?",
                    (*match_values, sample_limit + 1),
                ).fetchall()
            finally:
                conn.set_progress_handler(None, 0)
    except sqlite3.OperationalError as exc:
        if "interrupted" in str(exc).lower():
            if cancel_event is not None and cancel_event.is_set():
                return {**observation, "status": "cancelled", "reason": "cancelled"}
            return {**observation, "status": "unavailable", "reason": "timeout"}
        return {**observation, "status": "unavailable", "reason": str(exc)}
    except (sqlite3.Error, OSError) as exc:
        return {**observation, "status": "unavailable", "reason": str(exc)}
    return {
        **observation,
        "status": "observed",
        "values": [row[0] for row in rows[:sample_limit]],
        "limited": len(rows) > sample_limit,
    }


def schema_from_connection(conn: sqlite3.Connection) -> dict:
    schema = {}
    for name, kind in conn.execute("""
        SELECT name, type FROM sqlite_schema
        WHERE type IN ('table', 'view', 'index') AND lower(substr(name, 1, 7)) != 'sqlite_'
          AND lower(name) != ?
        ORDER BY name
    """, (config.RECEIPT_TABLE,)):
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
                    "id": row[0],
                    "seq": row[1],
                    "table": row[2],
                    "from": row[3],
                    "to": row[4],
                    "on_update": row[5],
                    "on_delete": row[6],
                }
                for row in conn.execute(f"PRAGMA foreign_key_list({quote(name)})")
            ]
        entry = {"kind": kind, "columns": columns, "foreign_keys": foreign_keys}
        if kind == "table":
            unique_indexes = []
            for idx_row in conn.execute(f"PRAGMA index_list({quote(name)})"):
                idx_name, is_unique, is_partial = idx_row[1], idx_row[2], idx_row[4]
                if not is_unique or is_partial:
                    continue
                idx_cols = [
                    xrow[2]
                    for xrow in sorted(conn.execute(f"PRAGMA index_xinfo({quote(idx_name)})"), key=lambda r: r[0])
                    if xrow[5] and xrow[2]
                ]
                if idx_cols:
                    unique_indexes.append(idx_cols)
            if unique_indexes:
                entry["unique_indexes"] = unique_indexes
        schema[name] = entry
    return schema


def get_schema(db_path: Path, *, cancel_event=None, deadline_mono=None) -> dict:
    with closing(readonly(db_path, cancel_event=cancel_event, deadline_mono=deadline_mono)) as conn:
        schema = schema_from_connection(conn)
    _check_read_budget(cancel_event, deadline_mono)
    return schema


def _stat1_estimates(conn: sqlite3.Connection) -> dict[str, int]:
    """Read available SQLite ANALYZE estimates."""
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


def _catalog_table_count(
    conn: sqlite3.Connection, table: str, entry: dict, stat1: dict[str, int],
) -> tuple[int | None, bool]:
    if entry["kind"] == "view":
        return None, False
    if table.lower() in stat1:
        return stat1[table.lower()], True
    columns = {column["name"].lower() for column in entry["columns"]}
    rowid = next((name for name in ("_rowid_", "rowid", "oid") if name not in columns), None)
    if rowid:
        try:
            max_rowid = conn.execute(f"SELECT MAX({rowid}) FROM {quote(table)}").fetchone()[0]
            if isinstance(max_rowid, int) and max_rowid > 250_000:
                return max_rowid, True
        except sqlite3.Error:
            pass
    try:
        return int(conn.execute(f"SELECT count(*) FROM {quote(table)}").fetchone()[0]), False
    except sqlite3.Error:
        return None, False


def _catalog_version(path: Path) -> tuple:
    stat = path.stat()
    try:
        wal = path.with_name(path.name + "-wal").stat()
        wal_version = (wal.st_ino, wal.st_mtime_ns, wal.st_size)
    except FileNotFoundError:
        wal_version = None
    return stat.st_ino, stat.st_ctime_ns, stat.st_mtime_ns, stat.st_size, wal_version


def cached_catalog_metadata(db_path: Path, *, cancel_event=None, deadline_mono=None) -> CatalogMetadata:
    _check_read_budget(cancel_event, deadline_mono)
    resolved = db_path.resolve()
    version = _catalog_version(resolved)
    with _CACHE_LOCK:
        cached = _CATALOG_CACHE.get(resolved)
        if cached is not None and cached[0] == version:
            return cached[1]

    with closing(readonly(resolved, cancel_event=cancel_event, deadline_mono=deadline_mono)) as conn:
        conn.execute("BEGIN")
        schema = schema_from_connection(conn)
        stat1 = _stat1_estimates(conn)
        counts = {}
        estimates = set()
        for name, entry in schema.items():
            _check_read_budget(cancel_event, deadline_mono)
            if entry["kind"] == "index":
                continue
            count, estimated = _catalog_table_count(conn, name, entry, stat1)
            counts[name] = count
            if estimated:
                estimates.add(name)

    metadata = CatalogMetadata(schema, counts, frozenset(estimates))
    _check_read_budget(cancel_event, deadline_mono)
    with _CACHE_LOCK:
        try:
            current = _catalog_version(resolved)
        except FileNotFoundError:
            current = None
        if current == version:
            if resolved not in _CATALOG_CACHE and len(_CATALOG_CACHE) >= 128:
                _CATALOG_CACHE.pop(next(iter(_CATALOG_CACHE)))
            _CATALOG_CACHE[resolved] = (version, metadata)
    return metadata


def cached_schema_and_counts(db_path: Path, *, cancel_event=None, deadline_mono=None) -> tuple[dict, dict[str, int | None]]:
    metadata = cached_catalog_metadata(db_path, cancel_event=cancel_event, deadline_mono=deadline_mono)
    return metadata.schema, metadata.counts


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


def read_table(db_path: Path, table: str, limit: int = config.UI_TABLE_PREVIEW_ROWS, *,
               cancel_event=None, deadline_mono=None) -> tuple[list[str], list[tuple]]:
    with closing(readonly(db_path, cancel_event=cancel_event, deadline_mono=deadline_mono)) as conn:
        cursor = conn.execute(
            f"SELECT * FROM {quote(table)} LIMIT ?",
            (max(0, min(limit, config.UI_TABLE_PREVIEW_ROWS)),),
        )
        return [column[0] for column in cursor.description], cursor.fetchall()
