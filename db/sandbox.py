import logging
import re
import shutil
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from time import monotonic, time
from uuid import uuid4

from sqlglot import exp

import config
from db.inspector import get_schema, quote, readonly, schema_as_text, schema_from_connection
from safety.sql_guard import BLOCKED_FUNCTIONS, DDL, WRITES, check, classify_risk, max_risk, target_of


@dataclass
class SandboxResult:
    ok: bool = True
    error: str | None = None
    risk: str = "read"
    effects: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    changed_tables: dict[str, str] = field(default_factory=dict)
    columns: list[str] = field(default_factory=list)
    rows: list[list] = field(default_factory=list)
    truncated: bool = False
    inserted: int = 0
    all_previews: list[dict] = field(default_factory=list)


def copy_database(source: Path, target: Path, timeout_sec: float) -> None:
    large = False
    try:
        large = source.stat().st_size >= config.OLAP_CACHE_MIN_BYTES
        if large:
            timeout_sec = max(timeout_sec, 120.0)
    except OSError:
        pass

    if large and not Path(f"{source}-wal").exists():
        try:
            shutil.copyfile(source, target)
            return
        except PermissionError:
            pass

    deadline = monotonic() + timeout_sec

    def enforce_timeout(status, remaining, total):
        if monotonic() >= deadline:
            raise TimeoutError("Timed out while taking a SQLite snapshot.")

    with closing(readonly(source)) as src, closing(sqlite3.connect(target)) as dst:
        src.backup(dst, pages=4096, progress=enforce_timeout, sleep=0.0)


def make_sandbox(db_path: Path | None) -> Path:
    config.SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    path = config.SANDBOX_DIR / f"{uuid4().hex}.db"
    try:
        if db_path is not None:
            timeout = config.SANDBOX_TIMEOUT_SEC
            try:
                if db_path.stat().st_size >= config.OLAP_CACHE_MIN_BYTES:
                    timeout = max(timeout, 120.0)
            except OSError:
                pass
            copy_database(db_path, path, timeout)
        else:
            with closing(sqlite3.connect(path, isolation_level=None)) as conn:
                conn.execute("PRAGMA user_version = 0")  # Publish a valid SQLite file even if no SQL follows.
        return path
    except (OSError, sqlite3.Error):
        drop_sandbox(path)
        raise


def fingerprint(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def drop_sandbox(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logging.getLogger(__name__).warning("Could not remove sandbox %s", path.name, exc_info=True)


def cleanup_stale_sandboxes(max_age_sec: float = 3600) -> None:
    for path in config.SANDBOX_DIR.glob("*.db"):
        try:
            if re.fullmatch(r"[0-9a-f]{32}\.db", path.name) and time() - path.stat().st_mtime > max_age_sec:
                drop_sandbox(path)
        except FileNotFoundError:
            continue


@contextmanager
def transaction(path: Path, timeout_sec: float, *, writable: bool):
    mode = "rw" if writable else "ro"
    resolved = Path(path).resolve()
    with closing(sqlite3.connect(resolved.as_uri() + f"?mode={mode}", uri=True, isolation_level=None,
                                 timeout=min(2, timeout_sec), cached_statements=0)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA trusted_schema = OFF")
        # SQLite's default page cache is 2 MB, which forces repeated re-reads
        # of hot pages. On a multi-million-row database that dominated query
        # time (measured 2.2x faster on TPC-H SF1). Bounded LRU, released when
        # this connection closes at the end of the transaction.
        conn.execute("PRAGMA cache_size=-100000")
        conn.execute("PRAGMA temp_store = MEMORY")
        if not writable:
            conn.execute("PRAGMA query_only = ON")
            conn.execute("PRAGMA mmap_size = 268435456")
        deadline = monotonic() + timeout_sec
        conn.set_progress_handler(lambda: monotonic() >= deadline, 1000)
        conn.execute("BEGIN IMMEDIATE" if writable else "BEGIN")
        try:
            yield conn
            if monotonic() >= deadline:
                raise TimeoutError("SQL execution exceeded the time limit.")
            conn.execute("COMMIT")
        except BaseException:
            conn.set_authorizer(lambda *_: sqlite3.SQLITE_OK)
            conn.set_progress_handler(None, 0)
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise


def display_cell(value):
    if isinstance(value, bytes):
        preview = value[:64].hex()
        return f"0x{preview}{'…' if len(value) > 64 else ''}"
    if isinstance(value, str) and len(value) > 4000:
        return value[:4000] + "…"
    return value


def apply_statements(conn: sqlite3.Connection, statements: list[str], *, insert_budget: int) -> SandboxResult:
    schema = schema_from_connection(conn)
    checked = check(statements, schema)
    if not checked.ok:
        raise ValueError(checked.error)
    result = SandboxResult(risk=checked.risk)
    for sql, expression in zip(statements, checked.expressions):
        apply_statement(conn, sql, expression, result)
        if result.inserted > insert_budget:
            raise ValueError(f"This request exceeds the {config.MAX_SAMPLE_ROWS}-row limit for INSERT statements.")
    return result


def apply_statement(conn: sqlite3.Connection, sql: str, expression: exp.Expression, result: SandboxResult) -> None:
    target = target_of(expression)
    name = target.name if target is not None else ""
    is_dml = isinstance(expression, WRITES)
    is_ddl = isinstance(expression, DDL)
    before = None
    object_exists = False
    if isinstance(expression, (exp.Create, exp.Drop)):
        object_exists = conn.execute("SELECT 1 FROM sqlite_schema WHERE name = ? COLLATE NOCASE", (name,)).fetchone() is not None
    dropping_table = isinstance(expression, exp.Drop) and expression.args["kind"] == "TABLE" and object_exists
    if isinstance(expression, (exp.Update, exp.Delete)) or dropping_table:
        before = conn.execute(f"SELECT count(*) FROM {quote(name)}").fetchone()[0]
    if isinstance(expression, (exp.Insert, exp.Update)):
        definition = conn.execute("SELECT sql FROM sqlite_schema WHERE name = ? COLLATE NOCASE", (name,)).fetchone()
        if definition and re.search(r"\bON\s+CONFLICT\s+REPLACE\b", definition[0] or "", re.I):
            result.risk = "destructive"

    additional_writes = set()

    def authorize(action, arg1, arg2, database, source):
        if (database == "temp" and isinstance(expression, exp.Alter) and arg1 == "sqlite_temp_master"
                and action in {sqlite3.SQLITE_READ, sqlite3.SQLITE_UPDATE} and source is None):
            return sqlite3.SQLITE_OK  # SQLite's ALTER implementation also inspects its temporary schema.
        if database not in (None, "main"):
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in BLOCKED_FUNCTIONS:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_ALTER_TABLE:
            return sqlite3.SQLITE_OK if isinstance(expression, exp.Alter) and arg1 == "main" else sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_DROP_TRIGGER:
            return sqlite3.SQLITE_OK if isinstance(expression, exp.Drop) and source is None else sqlite3.SQLITE_DENY
        if action in {sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH, sqlite3.SQLITE_PRAGMA,
                      sqlite3.SQLITE_CREATE_VTABLE, sqlite3.SQLITE_DROP_VTABLE, sqlite3.SQLITE_CREATE_TRIGGER,
                      sqlite3.SQLITE_TRANSACTION, sqlite3.SQLITE_SAVEPOINT}:
            return sqlite3.SQLITE_DENY
        if action in {sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE}:
            internal = (arg1 or "").lower().startswith("sqlite_")
            if not (is_dml or is_ddl) or (internal and (not is_ddl or source)):
                return sqlite3.SQLITE_DENY
            if not internal and arg1 and (source or arg1.lower() != name.lower()):
                additional_writes.add(arg1)
        return sqlite3.SQLITE_OK

    conn.set_authorizer(authorize)
    try:
        total_before = conn.total_changes
        cursor = conn.execute(sql)
        row_len = 0
        if cursor.description:
            columns = [column[0] for column in cursor.description]
            rows = cursor.fetchmany(config.MAX_RESULT_ROWS + 1)
            row_len = len(rows)
            cursor.close()
            formatted = [[display_cell(cell) for cell in row] for row in rows[:config.MAX_RESULT_ROWS]]
            result.all_previews.append({"columns": columns, "rows": formatted[:10]})
            if formatted or not result.rows:
                result.columns = columns
                result.rows = formatted
                result.truncated = row_len > config.MAX_RESULT_ROWS
    finally:
        conn.set_authorizer(lambda *_: sqlite3.SQLITE_OK)

    if is_dml:
        affected = conn.execute("SELECT changes()").fetchone()[0]
        indirect = conn.total_changes - total_before - affected
        verb = expression.key.upper()
        unit = "row" if affected == 1 else "rows"
        result.effects.append(f"{verb} on {name}: {affected:,} {unit}" +
                              (f" · {indirect:,} additional changes" if indirect else ""))
        if not affected:
            result.warnings.append(f"{verb} on {name} affected 0 rows.")
        if before and affected == before:
            result.warnings.append(f"{verb} affected every row in {name} ({before:,}).")
        if additional_writes:
            result.risk = "destructive"
            result.warnings.append("Additional writes may affect: " + ", ".join(sorted(additional_writes)) + ".")
        if affected or indirect:
            result.changed_tables.setdefault(name.lower(), "updated")
        for table in additional_writes:
            result.changed_tables.setdefault(table.lower(), "updated")
        if isinstance(expression, exp.Insert):
            result.inserted += affected + max(0, indirect)
    elif is_ddl:
        kind = expression.args["kind"]
        indirect = conn.total_changes - total_before
        if isinstance(expression, exp.Create) and object_exists:
            result.effects.append(f"CREATE {kind} {name} · already existed")
            return
        if isinstance(expression, exp.Drop) and not object_exists:
            result.effects.append(f"DROP {kind} {name} · did not exist")
            return
        effect = f"{expression.key.upper()} {kind} {name}"
        if dropping_table:
            unit = "row" if before == 1 else "rows"
            effect += f": {before:,} {unit} removed"
            # SQLite includes the dropped rows in total_changes when it runs an implicit DELETE.
            indirect = max(0, indirect - before)
        if isinstance(expression, exp.Drop) and indirect:
            effect += f" · {indirect:,} additional changes"
        result.effects.append(effect)
        rename = expression.find(exp.AlterRename) if isinstance(expression, exp.Alter) else None
        if kind in {"TABLE", "VIEW"} and not isinstance(expression, exp.Drop):
            result.changed_tables[(rename.this.name if rename else name).lower()] = (
                "new" if isinstance(expression, exp.Create) else "updated")
        for table in additional_writes:
            result.changed_tables.setdefault(table.lower(), "updated")
    else:
        unit = "row" if row_len == 1 else "rows"
        result.effects.append(f"SELECT: {'at least ' if result.truncated else ''}{row_len:,} {unit}")
        if not row_len:
            result.warnings.append("SELECT returned 0 rows.")
    result.risk = max_risk(result.risk, classify_risk(expression))


def run_in_sandbox(path: Path, statements: list[str], timeout_sec: float | None = None, *,
                   insert_budget: int | None = None, expected_insert_count: int | None = None) -> SandboxResult:
    if timeout_sec is None:
        timeout_sec = config.SANDBOX_TIMEOUT_SEC
        try:
            if path.exists() and path.stat().st_size >= config.OLAP_CACHE_MIN_BYTES:
                timeout_sec = max(timeout_sec, 60.0)
        except OSError:
            pass
    insert_budget = config.MAX_SAMPLE_ROWS if insert_budget is None else insert_budget
    try:
        with transaction(path, timeout_sec, writable=True) as conn:
            result = apply_statements(conn, statements, insert_budget=insert_budget)
            if expected_insert_count is not None and result.inserted != expected_insert_count:
                raise ValueError(f"This step inserted {result.inserted} rows. Insert exactly {expected_insert_count} rows.")
            return result
    except (sqlite3.Error, OSError, ValueError) as exc:
        error = str(exc)
        if "interrupted" in error:
            error = "SQL exceeded the sandbox time limit. Simplify the query or narrow its scope."
        if "no such column" in error or "no such table" in error:
            try:
                error += f". Tables and columns: {schema_as_text(get_schema(path))}."
            except (OSError, sqlite3.Error):
                pass
        return SandboxResult(False, error)


def run_readonly_query(path: Path, statements: list[str], timeout_sec: float | None = None) -> SandboxResult:
    """Execute verified read-only SQL directly against source SQLite (or DuckDB OLAP cache for large DBs)."""
    timeout_sec = config.READ_QUERY_TIMEOUT_SEC if timeout_sec is None else timeout_sec
    try:
        with transaction(path, timeout_sec, writable=False) as conn:
            schema = schema_from_connection(conn)
            checked = check(statements, schema)
            if not checked.ok:
                raise ValueError(checked.error)
            if checked.risk != "read":
                raise ValueError("Only read-only SELECT queries can run in zero-copy read mode.")

        from db.olap_cache import run_olap_readonly

        olap = run_olap_readonly(path, statements, display_cell_fn=display_cell)
        if olap is not None:
            return olap

        with transaction(path, timeout_sec, writable=False) as conn:
            result = SandboxResult(risk="read")
            for sql, expression in zip(statements, checked.expressions):
                apply_statement(conn, sql, expression, result)
            return result
    except (sqlite3.Error, OSError, ValueError, TimeoutError) as exc:
        error = str(exc)
        if "interrupted" in error:
            error = "SQL exceeded the read time limit. Simplify the query or narrow its scope."
        if "no such column" in error or "no such table" in error:
            try:
                error += f". Tables and columns: {schema_as_text(get_schema(path))}."
            except (OSError, sqlite3.Error):
                pass
        return SandboxResult(False, error)
