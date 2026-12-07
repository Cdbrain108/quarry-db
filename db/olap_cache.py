"""Native DuckDB analytical cache for large read-only SQLite databases."""

import json
import os
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import duckdb
import sqlglot

import config
from db.inspector import get_schema, quote, readonly

_BUILD_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock_for(name: str) -> threading.Lock:
    with _LOCKS_GUARD:
        lock = _BUILD_LOCKS.get(name)
        if lock is None:
            lock = threading.Lock()
            _BUILD_LOCKS[name] = lock
        return lock


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _escape_path(path: Path) -> str:
    return str(path.resolve()).replace("'", "''")


def _infer_sqlite_types(sqlite_path: Path, tables: list[tuple[str, dict]]) -> dict[tuple[str, str], str]:
    """Infer DuckDB column types from declared SQLite types or a fast row sample."""
    inferred: dict[tuple[str, str], str] = {}
    with closing(readonly(sqlite_path)) as sconn:
        for table_name, meta in tables:
            qt = quote(table_name)
            for col in meta.get("columns", []):
                cname = col["name"]
                decl = (col.get("type") or "").upper()
                if decl:
                    inferred[(table_name, cname)] = decl
                    continue
                qc = quote(cname)
                try:
                    rows = sconn.execute(
                        f"SELECT DISTINCT typeof({qc}) FROM (SELECT {qc} FROM {qt} LIMIT 64) WHERE {qc} IS NOT NULL"
                    ).fetchall()
                    kinds = {r[0] for r in rows}
                except sqlite3.Error:
                    kinds = set()
                if kinds == {"integer"}:
                    inferred[(table_name, cname)] = "BIGINT"
                elif kinds <= {"integer", "real"} and "real" in kinds:
                    inferred[(table_name, cname)] = "DOUBLE"
                else:
                    inferred[(table_name, cname)] = "TEXT"
    return inferred


def _duckdb_cast_expr(col_name: str, declared_type: str) -> str:
    q = _quote_ident(col_name)
    t = (declared_type or "").upper()
    if any(k in t for k in ("INT", "SERIAL")):
        return f"TRY_CAST({q} AS BIGINT) AS {q}"
    if any(k in t for k in ("REAL", "FLOA", "DOUB", "DEC", "NUM")):
        return f"TRY_CAST({q} AS DOUBLE) AS {q}"
    if t.startswith("DATE") and "TIME" not in t:
        return f"TRY_CAST({q} AS DATE) AS {q}"
    if "TIME" in t:
        return f"TRY_CAST({q} AS TIMESTAMP) AS {q}"
    if "BOOL" in t:
        return f"TRY_CAST({q} AS BOOLEAN) AS {q}"
    return q


def _cache_paths(sqlite_path: Path) -> tuple[Path, Path]:
    cache_dir = config.WORKSPACE_DIR / ".olap_cache"
    return cache_dir / f"{sqlite_path.stem}.duckdb", cache_dir / f"{sqlite_path.stem}.meta.json"


def _is_cache_fresh(sqlite_path: Path, cache_path: Path, meta_path: Path) -> bool:
    if not cache_path.is_file() or not meta_path.is_file():
        return False
    try:
        st = sqlite_path.stat()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return meta.get("size") == st.st_size and meta.get("mtime_ns") == st.st_mtime_ns
    except (OSError, ValueError):
        return False


def _adaptive_duckdb_limits() -> tuple[int, str]:
    """Return safe (threads, memory_limit) tuned for the host's CPU and RAM."""
    threads = max(1, min(4, os.cpu_count() or 2))
    total_mb = 0
    try:
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            total_mb = int((pages * page_size) // (1024 * 1024))
        elif os.name == "nt":
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_mb = int(stat.ullTotalPhys // (1024 * 1024))
    except Exception:
        total_mb = 0
    if total_mb <= 0:
        return threads, "512MB"
    # Keep <=45% of physical RAM on small hosts (e.g. ~430MB on 1GB e2-micro) up to 1GB.
    cap_mb = max(320, min(1024, int(total_mb * 0.45)))
    return threads, f"{cap_mb}MB"


def _apply_duckdb_pragmas(conn, cache_dir: Path) -> None:
    threads, memory_limit = _adaptive_duckdb_limits()
    tmp_dir = cache_dir / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    conn.execute(f"SET threads TO {threads}")
    conn.execute(f"SET memory_limit = '{memory_limit}'")
    conn.execute(f"SET temp_directory = '{_escape_path(tmp_dir)}'")


def ensure_duckdb_cache(sqlite_path: Path) -> Path | None:
    """Materialize a native .duckdb columnar cache for large SQLite databases."""
    try:
        st = sqlite_path.stat()
    except OSError:
        return None
    if st.st_size < config.OLAP_CACHE_MIN_BYTES:
        return None

    cache_path, meta_path = _cache_paths(sqlite_path)
    if _is_cache_fresh(sqlite_path, cache_path, meta_path):
        return cache_path

    lock = _lock_for(sqlite_path.stem)
    with lock:
        if _is_cache_fresh(sqlite_path, cache_path, meta_path):
            return cache_path
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_name(f".{sqlite_path.stem}.{os.getpid()}.tmp.duckdb")
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        schema = get_schema(sqlite_path)
        tables = [(name, meta) for name, meta in schema.items() if meta.get("kind") == "table"]
        if not tables:
            return None
        inferred = _infer_sqlite_types(sqlite_path, tables)

        conn = duckdb.connect(str(tmp_path))
        try:
            _apply_duckdb_pragmas(conn, cache_path.parent)
            conn.execute("INSTALL sqlite")
            conn.execute("LOAD sqlite")
            conn.execute("SET sqlite_all_varchar = true")
            conn.execute(f"ATTACH '{_escape_path(sqlite_path)}' AS src (TYPE sqlite, READ_ONLY)")
            for table_name, meta in tables:
                cols = meta.get("columns", [])
                projections = ", ".join(
                    _duckdb_cast_expr(c["name"], inferred.get((table_name, c["name"]), c.get("type", "")))
                    for c in cols
                ) or "*"
                q_table = _quote_ident(table_name)
                conn.execute(f"CREATE TABLE {q_table} AS SELECT {projections} FROM src.{q_table}")
            conn.execute("DETACH src")
        except Exception:
            conn.close()
            tmp_path.unlink(missing_ok=True)
            return None
        conn.close()

        os.replace(tmp_path, cache_path)
        st_after = sqlite_path.stat()
        meta_path.write_text(
            json.dumps({"size": st_after.st_size, "mtime_ns": st_after.st_mtime_ns}),
            encoding="utf-8",
        )
        return cache_path


def run_olap_readonly(
    sqlite_path: Path,
    statements: list[str],
    *,
    max_rows: int | None = None,
    display_cell_fn=None,
):
    """Run verified read-only SQL against the native DuckDB cache when available."""
    cache_path = ensure_duckdb_cache(sqlite_path)
    if cache_path is None:
        return None
    limit = config.MAX_RESULT_ROWS if max_rows is None else max_rows
    if display_cell_fn is None:
        from db.sandbox import display_cell as display_cell_fn
    from db.sandbox import SandboxResult

    conn = None
    try:
        conn = duckdb.connect(str(cache_path), read_only=True)
        _apply_duckdb_pragmas(conn, cache_path.parent)
        result = SandboxResult(risk="read")
        for sql in statements:
            duck_sql = sqlglot.transpile(sql, read="sqlite", write="duckdb")[0]
            cur = conn.execute(duck_sql)
            cols = [desc[0] for desc in (cur.description or [])]
            fetched = cur.fetchmany(limit + 1)
            truncated = len(fetched) > limit
            rows = [[display_cell_fn(v) for v in row] for row in fetched[:limit]]
            result.all_previews.append({"columns": cols, "rows": rows[:10]})
            if rows or not result.rows:
                result.columns = cols
                result.rows = rows
                result.truncated = truncated
            noun = "row" if len(rows) == 1 else "rows"
            suffix = f" (showing first {limit})" if truncated else ""
            result.effects.append(f"SELECT (DuckDB OLAP): {len(rows)} {noun}{suffix}")
        return result
    except Exception:
        return None
    finally:
        if conn is not None:
            conn.close()
