import logging
import re
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from threading import Event
from time import monotonic, time
from typing import Literal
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
    result_sets: list[dict] = field(default_factory=list)
    actual_engine_sql: list[str] = field(default_factory=list)
    route_reason: str | None = None
    read_engine: Literal['sqlite', 'duckdb'] | None = None


def effective_deadline(timeout_sec: float | None = None, deadline_mono: float | None = None) -> float | None:
    if timeout_sec is not None and deadline_mono is not None:
        return min(monotonic() + timeout_sec, deadline_mono)
    if timeout_sec is not None:
        return monotonic() + timeout_sec
    return deadline_mono


def build_result_set(index: int, sql: str, columns: list[str], rows: list[list], truncated: bool, *,
                     read_engine: Literal['sqlite', 'duckdb'] | None = None) -> dict:
    row_count = len(rows)
    if row_count == 0:
        status = "zero_row_success"
    elif truncated:
        status = "truncated_preview"
    else:
        status = "ok"
    result_set = {
        "name": f"result_{index + 1}",
        "sql": sql,
        "columns": columns,
        "rows": rows,
        "truncated": truncated,
        "row_count": row_count,
        "execution_status": status,
    }
    if read_engine is not None:
        result_set['engine'] = read_engine
    return result_set


def copy_database(
    source: Path,
    target: Path,
    timeout_sec: float,
    *,
    cancel_event: Event | None = None,
    deadline_mono: float | None = None,
) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Operation was cancelled.")
    large = False
    try:
        large = source.stat().st_size >= config.OLAP_CACHE_MIN_BYTES
        if large:
            timeout_sec = max(timeout_sec, 120.0)
    except OSError:
        pass

    deadline = effective_deadline(timeout_sec, deadline_mono)

    def enforce_timeout(status, remaining, total):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Operation was cancelled.")
        if deadline is not None and monotonic() >= deadline:
            raise TimeoutError("Timed out while taking a SQLite snapshot.")

    enforce_timeout(None, None, None)
    with closing(readonly(source, cancel_event=cancel_event, deadline_mono=deadline)) as src, closing(sqlite3.connect(target)) as dst:
        # The online backup sees one committed database, including WAL pages. Small
        # batches keep cancellation responsive even when the source is several GB.
        src.backup(dst, pages=128, progress=enforce_timeout, sleep=0.01)


def make_sandbox(
    db_path: Path | None,
    *,
    cancel_event: Event | None = None,
    deadline_mono: float | None = None,
) -> Path:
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
            copy_database(db_path, path, timeout, cancel_event=cancel_event, deadline_mono=deadline_mono)
        else:
            with closing(sqlite3.connect(path, isolation_level=None)) as conn:
                conn.execute("PRAGMA user_version = 0")  # Publish a valid SQLite file even if no SQL follows.
        return path
    except BaseException:
        drop_sandbox(path)
        raise


def fingerprint(path: Path, *, cancel_event=None, deadline_mono=None) -> str:
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Snapshot verification was cancelled.")
            if deadline_mono is not None and monotonic() >= deadline_mono:
                raise TimeoutError("Snapshot verification exceeded the time limit.")
            digest.update(chunk)
    return digest.hexdigest()


def drop_sandbox(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
        path.with_suffix('.review').unlink(missing_ok=True)
    except OSError:
        logging.getLogger(__name__).warning("Could not remove sandbox %s", path.name, exc_info=True)


def sandbox_stamp(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_ino, stat.st_size, stat.st_mtime_ns]


@dataclass(frozen=True)
class ReviewLease:
    expires: float
    sandbox: str | None
    stamp: list[int] | None

    def check(self) -> None:
        if time() < self.expires:
            try:
                current = sandbox_stamp(Path(self.sandbox)) if self.sandbox else None
                if current == self.stamp:
                    return
            except OSError:
                pass
        raise ValueError('This preview expired or its sandbox changed. Request a fresh preview.')


def retain_review_sandbox(path: Path, expires: float) -> list[int]:
    stamp = sandbox_stamp(path)
    path.with_suffix('.review').write_text(str(expires), encoding='ascii')
    return stamp


def cleanup_stale_sandboxes(max_age_sec: float = 3600) -> None:
    for path in config.SANDBOX_DIR.glob("*.db"):
        try:
            if re.fullmatch(r"[0-9a-f]{32}\.db", path.name) and time() - path.stat().st_mtime > max_age_sec:
                lease = path.with_suffix('.review')
                if lease.exists() and float(lease.read_text(encoding='ascii')) > time():
                    continue
                drop_sandbox(path)
        except (FileNotFoundError, ValueError):
            continue


@contextmanager
def transaction(
    path: Path,
    timeout_sec: float,
    *,
    writable: bool,
    cancel_event: Event | None = None,
    deadline_mono: float | None = None,
):
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("SQL execution was cancelled.")
    deadline = effective_deadline(timeout_sec, deadline_mono)
    if deadline is not None and monotonic() >= deadline:
        raise TimeoutError("SQL execution exceeded the time limit.")
    mode = "rw" if writable else "ro"
    resolved = Path(path).resolve()
    lock_wait = max(0.0, min(2.0, timeout_sec, (deadline - monotonic()) if deadline is not None else timeout_sec))
    with closing(sqlite3.connect(resolved.as_uri() + f"?mode={mode}", uri=True, isolation_level=None,
                                 timeout=lock_wait, cached_statements=0)) as conn:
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
        conn.set_progress_handler(
            lambda: (cancel_event.is_set() if cancel_event is not None else False)
            or (deadline is not None and monotonic() >= deadline),
            1000,
        )
        conn.execute("BEGIN IMMEDIATE" if writable else "BEGIN")
        try:
            yield conn
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("SQL execution was cancelled.")
            if deadline is not None and monotonic() >= deadline:
                raise TimeoutError("SQL execution exceeded the time limit.")
            conn.set_progress_handler(None, 0)
            conn.execute("COMMIT")
        except BaseException:
            conn.set_authorizer(None)
            conn.set_progress_handler(None, 0)
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.set_authorizer(None)
            conn.set_progress_handler(None, 0)


def display_cell(value):
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        try:
            decoded = raw.decode("utf-8")
            if decoded.isprintable() or "\n" in decoded or "\r" in decoded or "\t" in decoded:
                return decoded[:4000] + ("…" if len(decoded) > 4000 else "")
        except UnicodeDecodeError:
            pass
        preview = raw[:64].hex()
        return f"0x{preview}{'…' if len(raw) > 64 else ''}"
    if isinstance(value, str) and len(value) > 4000:
        return value[:4000] + "…"
    return value


INDEXED_DELETE_TOKEN = "indexed-delete-v1:"
_DELETE_PREVIEW_ROWS = 100


def _indexed_delete_check(conn, path, statements):
    """Compute the approval evidence using only an indexed SELECT in this SQLite snapshot."""
    if len(statements) != 1:
        return None
    schema = schema_from_connection(conn)
    checked = check(statements, schema)
    if not checked.ok or not isinstance(checked.expressions[0], exp.Delete):
        return None
    delete = checked.expressions[0]
    if set(key for key, value in delete.args.items() if value) != {"this", "where"}:
        return None
    where = delete.args["where"].this.unnest()
    if isinstance(where, exp.In) and not where.args.get("query") and where.expressions:
        col, literals = where.this, where.expressions
    elif isinstance(where, exp.EQ):
        col, value = where.this, where.expression
        if not isinstance(col, exp.Column):
            col, value = value, col
        literals = [value]
    else:
        return None
    if not isinstance(col, exp.Column) or len(literals) > _DELETE_PREVIEW_ROWS:
        return None
    for value in literals:
        if isinstance(value, exp.Neg):
            value = value.this
        if not isinstance(value, exp.Literal):
            return None
    table = delete.this.name
    real = next((name for name in schema if name.casefold() == table.casefold()), None)
    if real is None or schema[real]["kind"] != "table":
        return None
    # Arbitrary triggers, virtual-table modules, and every incoming FK action
    # (including RESTRICT) require the transactional sandbox to measure their effects.
    if not any(row[0] == "main" and row[1] == real and row[2] == "table" for row in conn.execute("PRAGMA table_list")):
        return None
    if conn.execute("SELECT 1 FROM sqlite_schema WHERE type='trigger' AND tbl_name=? COLLATE NOCASE LIMIT 1", (real,)).fetchone():
        return None
    if any(fk["table"].casefold() == real.casefold() for meta in schema.values() for fk in meta.get("foreign_keys", [])):
        return None
    sql = statements[0].strip().removesuffix(";")
    if not re.match(r"^DELETE\b", sql, flags=re.I):
        return None
    # Retain the original SQLite predicate and quoting. Only the operation is changed.
    select = re.sub(r"^DELETE\b", "SELECT *", sql, count=1, flags=re.I)
    if not any(row[3].startswith("SEARCH ") for row in conn.execute("EXPLAIN QUERY PLAN " + select)):
        return None
    # Compile the original as well (EXPLAIN executes no DELETE). This excludes,
    # for example, a SELECT-only spelling SQLite would reject in the real write.
    conn.execute("EXPLAIN QUERY PLAN " + sql).fetchall()
    hashes = []
    byte_count = 0
    max_bytes = 1024 * 1024
    old_limit = conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, max_bytes)
    try:
        with closing(conn.execute(select)) as rows:
            for row in rows:
                payload = repr(row).encode("utf-8")
                byte_count += len(payload)
                if len(hashes) == _DELETE_PREVIEW_ROWS or byte_count > max_bytes:
                    return None
                hashes.append(sha256(payload).hexdigest())
    finally:
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, old_limit)
    from db.olap_cache import _sqlite_version_signature

    signature = _sqlite_version_signature(path)
    if signature is None:
        return None
    if not signature["wal_size"]:
        signature["wal_mtime_ns"] = None
    stat = path.stat()
    generation = conn.execute("PRAGMA schema_version").fetchone()[0]
    evidence = (stat.st_dev, stat.st_ino, signature, generation, sql, sorted(hashes))
    token = INDEXED_DELETE_TOKEN + sha256(repr(evidence).encode("utf-8")).hexdigest()
    affected = len(hashes)
    unit = "row" if affected == 1 else "rows"
    result = SandboxResult(risk="destructive", effects=[f"DELETE on {table}: {affected:,} {unit}"],
                           actual_engine_sql=[select])
    if affected:
        result.changed_tables[table.lower()] = "updated"
        total = conn.execute(f"SELECT COUNT(*) FROM (SELECT 1 FROM {quote(real)} LIMIT ?)", (affected + 1,)).fetchone()[0]
        if total == affected:
            result.warnings.append(f"DELETE affected every row in {table} ({affected:,}).")
    else:
        result.warnings.append(f"DELETE on {table} affected 0 rows.")
    return result, token


def preview_indexed_delete(path: Path, statements: list[str], *, cancel_event=None, deadline_mono=None):
    """Return an exact read-only preview for a small isolated delete, or None for sandbox fallback."""
    deadline = effective_deadline(config.SANDBOX_TIMEOUT_SEC, deadline_mono)
    try:
        with transaction(path, config.SANDBOX_TIMEOUT_SEC, writable=False, cancel_event=cancel_event,
                         deadline_mono=deadline) as conn:
            return _indexed_delete_check(conn, path, statements)
    except (sqlite3.Error, OSError, ValueError) as exc:
        if cancel_event is not None and cancel_event.is_set():
            return SandboxResult(False, "Delete preview was cancelled."), ""
        if monotonic() >= deadline:
            return SandboxResult(False, "Delete preview exceeded the time limit."), ""
        # Unsupported query/schema details go through the ordinary transactional preview.
        return None


def apply_statements(conn: sqlite3.Connection, statements: list[str], *, insert_budget: int,
                     indexed_delete: bool = False) -> SandboxResult:
    schema = schema_from_connection(conn)
    checked = check(statements, schema)
    if not checked.ok:
        raise ValueError(checked.error)
    result = SandboxResult(risk=checked.risk, read_engine='sqlite')
    from agent.join_support import has_sqlite_unsupported_join, rewrite_sqlite_joins

    for sql, expression in zip(statements, checked.expressions):
        exec_sql, exec_expr = sql, expression
        if has_sqlite_unsupported_join(expression):
            rw_sql = rewrite_sqlite_joins(expression, schema).sql(dialect="sqlite")
            rw_checked = check([rw_sql], schema)
            if not rw_checked.ok:
                raise ValueError(rw_checked.error)
            exec_sql, exec_expr = rw_sql, rw_checked.expressions[0]
        apply_statement(conn, exec_sql, exec_expr, result, indexed_delete=indexed_delete)
        if result.inserted > insert_budget:
            raise ValueError(f"This request exceeds the {config.MAX_SAMPLE_ROWS}-row limit for INSERT statements.")
    return result


def apply_statement(conn: sqlite3.Connection, sql: str, expression: exp.Expression, result: SandboxResult,
                    *, indexed_delete: bool = False) -> None:
    target = target_of(expression)
    name = target.name if target is not None else ""
    is_dml = isinstance(expression, WRITES)
    is_ddl = isinstance(expression, DDL)
    before = None
    object_exists = False
    if isinstance(expression, (exp.Create, exp.Drop)):
        object_exists = conn.execute("SELECT 1 FROM sqlite_schema WHERE name = ? COLLATE NOCASE", (name,)).fetchone() is not None
    dropping_table = isinstance(expression, exp.Drop) and expression.args["kind"] == "TABLE" and object_exists
    if indexed_delete and isinstance(expression, exp.Delete):
        before = conn.execute(f"SELECT count(*) FROM (SELECT 1 FROM {quote(name)} LIMIT ?)",
                              (_DELETE_PREVIEW_ROWS + 1,)).fetchone()[0]
    elif isinstance(expression, (exp.Update, exp.Delete)) or dropping_table:
        before = conn.execute(f"SELECT count(*) FROM {quote(name)}").fetchone()[0]
    if isinstance(expression, (exp.Insert, exp.Update)):
        definition = conn.execute("SELECT sql FROM sqlite_schema WHERE name = ? COLLATE NOCASE", (name,)).fetchone()
        if definition and re.search(r"\bON\s+CONFLICT\s+REPLACE\b", definition[0] or "", re.I):
            result.risk = "destructive"

    additional_writes = set()

    def authorize(action, arg1, arg2, database, source):
        if (arg1 or '').lower() == config.RECEIPT_TABLE or (arg2 or '').lower() == config.RECEIPT_TABLE:
            return sqlite3.SQLITE_DENY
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
        result.actual_engine_sql.append(sql)
        total_before = conn.total_changes
        cursor = conn.execute(sql)
        row_len = 0
        if cursor.description:
            columns = [column[0] for column in cursor.description]
            rows = cursor.fetchmany(config.MAX_RESULT_ROWS + 1)
            row_len = len(rows)
            cursor.close()
            truncated = row_len > config.MAX_RESULT_ROWS
            formatted = [[display_cell(cell) for cell in row] for row in rows[:config.MAX_RESULT_ROWS]]
            result.all_previews.append({"columns": columns, "rows": formatted, "truncated": truncated})
            result.result_sets.append(
                build_result_set(len(result.result_sets), sql, columns, formatted, truncated, read_engine=result.read_engine)
            )
            result.columns = columns
            result.rows = formatted
            result.truncated = truncated
    finally:
        conn.set_authorizer(None)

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


def run_in_sandbox(
    path: Path,
    statements: list[str],
    timeout_sec: float | None = None,
    *,
    insert_budget: int | None = None,
    expected_insert_count: int | None = None,
    cancel_event: Event | None = None,
    deadline_mono: float | None = None,
) -> SandboxResult:
    if cancel_event is not None and cancel_event.is_set():
        return SandboxResult(False, "SQL execution was cancelled.")
    if timeout_sec is None:
        timeout_sec = config.SANDBOX_TIMEOUT_SEC
        try:
            if path.exists() and path.stat().st_size >= config.OLAP_CACHE_MIN_BYTES:
                timeout_sec = max(timeout_sec, 60.0)
        except OSError:
            pass
    insert_budget = config.MAX_SAMPLE_ROWS if insert_budget is None else insert_budget
    try:
        with transaction(path, timeout_sec, writable=True, cancel_event=cancel_event, deadline_mono=deadline_mono) as conn:
            result = apply_statements(conn, statements, insert_budget=insert_budget)
            if expected_insert_count is not None and result.inserted != expected_insert_count:
                raise ValueError(f"This step inserted {result.inserted} rows. Insert exactly {expected_insert_count} rows.")
            return result
    except (sqlite3.Error, OSError, ValueError, TimeoutError, InterruptedError) as exc:
        if cancel_event is not None and cancel_event.is_set():
            return SandboxResult(False, "SQL execution was cancelled.")
        error = str(exc)
        if "interrupted" in error:
            error = "SQL exceeded the sandbox time limit. Simplify the query or narrow its scope."
        if "no such column" in error or "no such table" in error:
            try:
                error += f". Tables and columns: {schema_as_text(get_schema(path))}."
            except (OSError, sqlite3.Error):
                pass
        return SandboxResult(False, error)


def run_readonly_query(
    path: Path,
    statements: list[str],
    timeout_sec: float | None = None,
    *,
    cancel_event: Event | None = None,
    deadline_mono: float | None = None,
) -> SandboxResult:
    """Execute verified read-only SQL directly against source SQLite (or DuckDB OLAP cache for large DBs)."""
    if cancel_event is not None and cancel_event.is_set():
        return SandboxResult(False, "Query was cancelled.")
    timeout_sec = config.READ_QUERY_TIMEOUT_SEC if timeout_sec is None else timeout_sec
    eff_deadline = effective_deadline(timeout_sec, deadline_mono)
    if eff_deadline is not None and monotonic() >= eff_deadline:
        return SandboxResult(False, "SQL exceeded the read time limit. Simplify the query or narrow its scope.")
    try:
        with transaction(path, timeout_sec, writable=False, cancel_event=cancel_event, deadline_mono=eff_deadline) as conn:
            schema = schema_from_connection(conn)
            checked = check(statements, schema)
            if not checked.ok:
                raise ValueError(checked.error)
            if checked.risk != "read":
                raise ValueError("Only read-only SELECT queries can run in zero-copy read mode.")
            from db.pagination import stable_read_sql

            statements = [stable_read_sql(sql, query, conn) for sql, query in zip(statements, checked.expressions)]

        from db.olap_cache import SQLiteAdmission, run_olap_readonly

        olap = run_olap_readonly(
            path,
            statements,
            display_cell_fn=display_cell,
            timeout_sec=timeout_sec,
            cancel_event=cancel_event,
            deadline_mono=eff_deadline,
        )
        if isinstance(olap, SandboxResult):
            return olap
        if not isinstance(olap, SQLiteAdmission):
            return SandboxResult(False, 'No read engine admitted the query.')

        with transaction(path, timeout_sec, writable=False, cancel_event=cancel_event, deadline_mono=eff_deadline) as conn:
            result = SandboxResult(risk="read", route_reason=olap.reason, read_engine='sqlite')
            from agent.join_support import has_sqlite_unsupported_join, rewrite_sqlite_joins

            for sql, expression in zip(statements, checked.expressions):
                exec_sql, exec_expr = sql, expression
                if has_sqlite_unsupported_join(expression):
                    rw_sql = rewrite_sqlite_joins(expression, schema).sql(dialect="sqlite")
                    rw_checked = check([rw_sql], schema)
                    if not rw_checked.ok:
                        raise ValueError(rw_checked.error)
                    exec_sql, exec_expr = rw_sql, rw_checked.expressions[0]
                apply_statement(conn, exec_sql, exec_expr, result)
            return result
    except (sqlite3.Error, OSError, ValueError, TimeoutError, InterruptedError) as exc:
        if cancel_event is not None and cancel_event.is_set():
            return SandboxResult(False, "Query was cancelled.")
        error = str(exc)
        if "interrupted" in error:
            error = "SQL exceeded the read time limit. Simplify the query or narrow its scope."
        if "no such column" in error or "no such table" in error:
            try:
                error += f". Tables and columns: {schema_as_text(get_schema(path))}."
            except (OSError, sqlite3.Error):
                pass
        return SandboxResult(False, error)
