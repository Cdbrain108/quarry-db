import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
from contextlib import ExitStack, contextmanager
from time import monotonic

import psycopg
from psycopg import sql
from psycopg.rows import tuple_row
from sqlglot import exp

import config
from db import class_profile, pg_tunnel, supabase
from db.backends.base import BackendError, PreviewContext
from db.executor import ExecResult, merge_result
from db.sandbox import SandboxResult, build_result_set, display_cell
from safety.postgres_guard import index_name, postgres_identifier, postgres_name, postgres_target
from safety.sql_guard import DDL, WRITES, RISK_ORDER, check, max_risk


SCHEMA = "agent_data"
TARGET = f"supabase:{SCHEMA}"
FILE_ACTION_ERROR = "PostgreSQL connects to a fixed database. You can manage tables in the connected schema."
PREVIEW_NOTICE = ("PostgreSQL previews run on the connected database and roll back their changes. "
                  "Sequence values can advance. Time-dependent expressions and concurrent writes can change results.")
BACKUP_NOTICE = "Local destructive approvals require a pre-write schema dump. Keep a separate PostgreSQL backup plan."


def _active_schema() -> str:
    tunnel = pg_tunnel.active_tunnel()
    return tunnel.schema if tunnel is not None else SCHEMA


def _active_target() -> str:
    tunnel = pg_tunnel.active_tunnel()
    return tunnel.target if tunnel is not None else TARGET


def _run_pg_dump(snapshot, env, params, deadline_mono):
    config.BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix='postgres_', suffix='.tmp', dir=config.BACKUP_DIR, delete=False) as staged:
        path = Path(staged.name)
    try:
        timeout = config.REAL_EXEC_TIMEOUT_SEC
        if deadline_mono is not None:
            timeout = min(timeout, max(0, deadline_mono - monotonic()))
        active_schema = _active_schema()
        command = ['pg_dump', '--format=custom', '--no-password', '--schema', active_schema]
        if snapshot:
            command += ['--snapshot', snapshot]
        command += ['--dbname', psycopg.conninfo.make_conninfo(**params)]
        with path.open('w+b') as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.DEVNULL, env=env, check=True, timeout=timeout)
            stream.seek(0)
            if stream.read(5) != b'PGDMP':
                raise BackendError('PostgreSQL backup is incomplete. No changes applied.')
        target = path.with_suffix('.pgdump')
        path.replace(target)
        return str(target)
    except (OSError, subprocess.SubprocessError):
        raise BackendError('PostgreSQL backup failed. Check pg_dump and schema access. No changes applied.') from None
    finally:
        path.unlink(missing_ok=True)


def backup_schema(conn, deadline_mono):
    """Dump a pre-write snapshot on a separate connection. Never pass the password on argv.

    Snapshot export can fail on clusters missing the server-side snapshot
    directory; fall back to a plain dump (taken before any write in this
    execution) rather than aborting a verified destructive approval. The
    execution transaction is never disturbed (its search_path is session-local).
    """
    params = psycopg.conninfo.conninfo_to_dict(supabase.get_url())
    env = os.environ.copy()
    for key in ('password', 'sslpassword'):
        if key in params:
            if key == 'sslpassword':
                raise BackendError('Local pg_dump does not support a password-protected client key.')
            env['PGPASSWORD'] = params.pop(key)
    snapshot = None
    with ExitStack() as stack:
        try:
            snap_conn = stack.enter_context(supabase.connect(readonly=True, schema=_active_schema()))
            with snap_conn.cursor(row_factory=tuple_row) as cursor:
                cursor.execute('SELECT pg_catalog.pg_export_snapshot()')
                snapshot, = cursor.fetchone()
        except (psycopg.Error, supabase.SupabaseConnectionError):
            snapshot = None
        return _run_pg_dump(snapshot, env, params, deadline_mono)


def _remaining_timeout_ms(deadline_mono: float | None, default_ms: int = 5000) -> int | None:
    if deadline_mono is None:
        return None
    remaining_ms = int((deadline_mono - monotonic()) * 1000)
    if remaining_ms <= 0:
        raise BackendError("The PostgreSQL statement timed out. Narrow the query and try again.")
    return max(1, min(default_ms, remaining_ms))


def _connect_supports_statement_timeout() -> bool:
    try:
        params = inspect.signature(supabase.connect).parameters
        return "statement_timeout_ms" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        return False


@contextmanager
def _pg_cancel_guard(conn, *, cancel_event: threading.Event | None = None, deadline_mono: float | None = None):
    """Cancel active PostgreSQL execution immediately on cancel_event without touching post-commit cleanup."""
    if cancel_event is not None and cancel_event.is_set():
        raise BackendError("PostgreSQL query was cancelled.")
    if deadline_mono is not None and monotonic() >= deadline_mono:
        raise BackendError("The PostgreSQL statement timed out. Narrow the query and try again.")

    done = threading.Event()
    conn_lock = threading.Lock()
    state = {"closed": False}

    def safe_cancel() -> None:
        with conn_lock:
            if state["closed"]:
                return
            cancel_fn = getattr(conn, "cancel", None)
            if callable(cancel_fn):
                try:
                    cancel_fn()
                except Exception:
                    pass

    watcher = None
    if cancel_event is not None and callable(getattr(conn, "cancel", None)):
        def _watch() -> None:
            while not done.is_set():
                if cancel_event.is_set():
                    safe_cancel()
                    return
                if deadline_mono is not None and monotonic() >= deadline_mono:
                    return
                if cancel_event.wait(timeout=0.005):
                    safe_cancel()
                    return

        watcher = threading.Thread(target=_watch, name="pg-cancel-watch", daemon=True)
        watcher.start()

    try:
        yield
    finally:
        done.set()
        with conn_lock:
            state["closed"] = True
        if watcher is not None:
            watcher.join(timeout=0.05)


@contextmanager
def session(*, readonly, statement_timeout_ms: int | None = None, cancel_event: threading.Event | None = None):
    try:
        kwargs = {"readonly": readonly, "schema": _active_schema()}
        if statement_timeout_ms is not None and _connect_supports_statement_timeout():
            kwargs["statement_timeout_ms"] = statement_timeout_ms
        with supabase.connect(**kwargs) as conn:
            try:
                yield conn
            except Exception:
                conn.rollback()
                raise
    except (supabase.SupabaseConnectionError, psycopg.Error, OSError) as exc:
        if cancel_event is not None and cancel_event.is_set():
            raise BackendError("PostgreSQL query was cancelled.") from None
        raise BackendError(supabase.safe_error(exc)) from None


def read_schema(conn):
    active_schema = _active_schema()
    schema = {}
    with conn.cursor(row_factory=tuple_row) as cursor:
        cursor.execute(
            """SELECT c.relname, c.relkind, a.attname,
                      pg_catalog.format_type(a.atttypid, a.atttypmod), a.attnotnull,
                      COALESCE((SELECT array_position(pk.conkey, a.attnum)
                                FROM pg_catalog.pg_constraint pk
                                WHERE pk.conrelid = c.oid AND pk.contype = 'p'), 0)
               FROM pg_catalog.pg_class c
               JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
               LEFT JOIN pg_catalog.pg_attribute a ON a.attrelid = c.oid AND a.attnum > 0
                                                   AND NOT a.attisdropped AND c.relkind <> 'i'
               WHERE n.nspname = %s AND c.relkind IN ('r', 'p', 'v', 'm', 'i')
                 AND pg_catalog.has_schema_privilege(n.oid, 'USAGE')
                 AND (c.relkind = 'i' OR pg_catalog.has_table_privilege(c.oid, 'SELECT'))
               ORDER BY c.relname, a.attnum""",
            (active_schema,),
        )
        for name, kind, column, data_type, required, primary in cursor:
            relation = schema.setdefault(name, {
                "kind": {"r": "table", "p": "table", "v": "view", "m": "view", "i": "index"}[kind],
                "columns": [], "foreign_keys": [],
            })
            if column is not None:
                relation["columns"].append({"name": column, "type": data_type, "not_null": required, "pk": primary})
        cursor.execute(
            """SELECT src.relname, a.attname, dst.relname, b.attname, dn.nspname, f.conname, cols.position
               FROM pg_catalog.pg_constraint f
               JOIN pg_catalog.pg_class src ON src.oid = f.conrelid
               JOIN pg_catalog.pg_namespace sn ON sn.oid = src.relnamespace
               JOIN pg_catalog.pg_class dst ON dst.oid = f.confrelid
               JOIN pg_catalog.pg_namespace dn ON dn.oid = dst.relnamespace
               CROSS JOIN LATERAL unnest(f.conkey, f.confkey) WITH ORDINALITY AS cols(src_num, dst_num, position)
               JOIN pg_catalog.pg_attribute a ON a.attrelid = src.oid AND a.attnum = cols.src_num
               JOIN pg_catalog.pg_attribute b ON b.attrelid = dst.oid AND b.attnum = cols.dst_num
               WHERE f.contype = 'f' AND sn.nspname = %s
               ORDER BY f.conname, cols.position""",
            (active_schema,),
        )
        for source, column, target, target_column, target_schema, constraint, position in cursor:
            if source in schema:
                relation = target if target_schema == active_schema else f"{target_schema}.{target}"
                schema[source]["foreign_keys"].append({"id": constraint, "seq": position - 1,
                                                       "from": column, "table": relation, "to": target_column})
    return schema


def require_schema_access(conn):
    active_schema = _active_schema()
    with conn.cursor(row_factory=tuple_row) as cursor:
        cursor.execute(
            "SELECT pg_catalog.has_schema_privilege(oid, 'USAGE') FROM pg_catalog.pg_namespace WHERE nspname = %s",
            (active_schema,),
        )
        row = cursor.fetchone()
        if not row or not row[0]:
            raise BackendError(f"Create schema `{active_schema}` and give the database role USAGE on it.")


def verify_replay_scope(conn):
    active_schema = _active_schema()
    # Ordinary table operations should not invoke custom triggers or modify another schema through a foreign key.
    with conn.cursor(row_factory=tuple_row) as cursor:
        cursor.execute(
            """SELECT
                   EXISTS (SELECT FROM pg_catalog.pg_class c
                           JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
                           WHERE n.nspname = %s AND
                                 (c.relkind IN ('f', 'p') OR c.relispartition OR
                                  (c.relkind = 'r' AND c.relhasrules) OR
                                  EXISTS (SELECT FROM pg_catalog.pg_inherits i
                                          WHERE c.oid IN (i.inhrelid, i.inhparent)))),
                   EXISTS (SELECT FROM pg_catalog.pg_trigger t
                           JOIN pg_catalog.pg_class c ON c.oid = t.tgrelid
                           JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
                           WHERE n.nspname = %s AND NOT t.tgisinternal),
                   EXISTS (SELECT FROM pg_catalog.pg_constraint f
                           JOIN pg_catalog.pg_class src ON src.oid = f.conrelid
                           JOIN pg_catalog.pg_namespace sn ON sn.oid = src.relnamespace
                           JOIN pg_catalog.pg_class dst ON dst.oid = f.confrelid
                           JOIN pg_catalog.pg_namespace dn ON dn.oid = dst.relnamespace
                           WHERE f.contype = 'f' AND %s IN (sn.nspname, dn.nspname)
                             AND (sn.oid <> dn.oid OR f.confdeltype NOT IN ('a', 'r')
                                  OR f.confupdtype NOT IN ('a', 'r')))""",
            (active_schema, active_schema, active_schema),
        )
        if any(cursor.fetchone()):
            raise BackendError("Supabase write previews require ordinary tables without custom triggers, "
                               "rewrite rules, inheritance, partitions, foreign tables or foreign keys with "
                               "cross-schema references or automatic update/delete actions.")


def schema_digest(schema):
    return hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()


def result_cell(value):
    if isinstance(value, (dict, list, tuple)):
        return display_cell(json.dumps(value, default=str, ensure_ascii=False))
    if value is None or isinstance(value, (str, int, float, bool, bytes)):
        return display_cell(value)
    return display_cell(str(value))


def capture_rows(cursor, result, limit, *, sql: str = ""):
    columns = [column.name for column in cursor.description]
    rows = cursor.fetchmany(limit + 1)
    formatted = [[result_cell(value) for value in row] for row in rows[:limit]]
    truncated = len(rows) > limit
    result.columns = columns
    result.rows = formatted
    result.truncated = truncated
    result.all_previews.append({"columns": columns, "rows": formatted, "truncated": truncated})
    result.result_sets.append(
        build_result_set(len(result.result_sets), sql, columns, formatted, truncated)
    )


def relation_sql(table):
    return sql.Identifier(_active_schema(), postgres_identifier(table))


def count_rows(cursor, table):
    cursor.execute(sql.SQL("SELECT count(*) FROM {}").format(relation_sql(table)))
    return cursor.fetchone()[0]


def run_batch(conn, statements, schema, insert_budget):
    active_schema = _active_schema()
    checked = check(statements, schema, dialect="postgres", target_schema=active_schema)
    if not checked.ok:
        raise BackendError(checked.error)
    result = SandboxResult(risk=checked.risk)
    for statement, expression in zip(statements, checked.expressions):
        target = postgres_target(expression)
        name = postgres_name(target) if target is not None else ""
        result.actual_engine_sql.append(statement)
        with conn.cursor(row_factory=tuple_row) as cursor:
            before = None
            if isinstance(expression, (exp.Update, exp.Delete)) or (
                    isinstance(expression, exp.Drop) and expression.args["kind"] == "TABLE" and name in schema):
                before = count_rows(cursor, name)
            # The extended protocol accepts one server-side statement, including when no parameters are supplied.
            cursor.execute(statement, binary=True)
            affected = cursor.rowcount
            if cursor.description:
                capture_rows(cursor, result, config.MAX_RESULT_ROWS, sql=statement)
        if isinstance(expression, WRITES):
            verb = expression.key.upper()
            result.effects.append(f"{verb} on {name}: {affected:,} {'row' if affected == 1 else 'rows'}")
            if not affected:
                result.warnings.append(f"{verb} on {name} affected 0 rows.")
            if before and affected == before:
                result.warnings.append(f"{verb} affected every row in {name} ({before:,}).")
            result.changed_tables[name] = "updated"
            if isinstance(expression, exp.Insert):
                result.inserted += affected
                if result.inserted > insert_budget:
                    raise BackendError(f"This request exceeds the {config.MAX_SAMPLE_ROWS}-row limit for INSERT statements.")
        elif isinstance(expression, DDL):
            kind = expression.args["kind"]
            if isinstance(expression, exp.Create) and kind == "INDEX":
                name = index_name(expression)
            effect = f"{expression.key.upper()} {kind} {name}"
            if isinstance(expression, exp.Drop) and before is not None:
                effect += f": {before:,} {'row' if before == 1 else 'rows'} removed"
            result.effects.append(effect)
            if isinstance(expression, exp.Alter):
                rename = expression.find(exp.AlterRename)
                result.changed_tables[postgres_name(rename.this) if rename else name] = "updated"
            elif isinstance(expression, exp.Create) and kind in {"TABLE", "VIEW"}:
                result.changed_tables[name] = "updated" if name in schema else "new"
            schema = read_schema(conn)
        else:
            count = len(result.rows)
            result.effects.append(f"SELECT: {'at least ' if result.truncated else ''}{count:,} {'row' if count == 1 else 'rows'}")
            if not count:
                result.warnings.append("SELECT returned 0 rows.")
    return result, schema


class PostgresBackend:
    dialect = "postgres"
    label = "PostgreSQL Tunnel"

    def list_databases(self):
        tunnel = pg_tunnel.active_tunnel()
        if tunnel is not None:
            return [tunnel.target]
        if not supabase.get_url():
            return []
        if os.getenv("DB_SCHEMA", SCHEMA).strip() != SCHEMA:
            raise BackendError("Set DB_SCHEMA to agent_data for the Supabase data source.")
        return [TARGET]

    def require_target(self, target):
        expected = _active_target()
        if target != expected or not self.list_databases():
            raise BackendError("Connect a PostgreSQL tunnel in the workspace or select a database.")

    def get_schema(self, target, *, cancel_event=None, deadline_mono=None):
        self.require_target(target)
        with session(readonly=True, statement_timeout_ms=_remaining_timeout_ms(deadline_mono), cancel_event=cancel_event) as conn:
            with _pg_cancel_guard(conn, cancel_event=cancel_event, deadline_mono=deadline_mono):
                require_schema_access(conn)
                return read_schema(conn)

    def inspect_source(self, target):
        self.require_target(target)
        active_schema = _active_schema()
        with session(readonly=True) as conn:
            report = supabase.check_connection(schema=active_schema, connection=conn)
            if not report.ok:
                raise BackendError(report.error or "Could not connect to PostgreSQL.")
            if not report.read_access and not report.missing_read_grants:
                raise BackendError(report.warning or f"The PostgreSQL role cannot read schema `{active_schema}`.")
            if report.missing_read_grants:
                require_schema_access(conn)
            schema = read_schema(conn)
        return report, schema

    def row_count(self, target, table):
        self.require_target(target)
        with session(readonly=True) as conn, conn.cursor(row_factory=tuple_row) as cursor:
            return count_rows(cursor, table)

    def read_table(self, target, table, limit):
        self.require_target(target)
        limit = max(0, min(limit, config.UI_TABLE_PREVIEW_ROWS))
        with session(readonly=True) as conn, conn.cursor(row_factory=tuple_row) as cursor:
            cursor.execute(sql.SQL("SELECT * FROM {} LIMIT %s").format(relation_sql(table)), (limit,))
            return [column.name for column in cursor.description], [
                tuple(result_cell(value) for value in row) for row in cursor.fetchall()
            ]

    def validate_plan(self, target, plan):
        self.require_target(target)
        if not 1 <= len(plan) <= config.MAX_STEPS:
            raise BackendError(f"The plan must have between 1 and {config.MAX_STEPS} steps.")
        for index, step in enumerate(plan):
            if step["kind"] == "sql":
                continue
            if index or step["kind"] != "select_database" or step.get("target_db") != _active_target():
                raise BackendError(FILE_ACTION_ERROR)

    def prepare(self, target, *, creating, inspected_schema=None,
                cancel_event: threading.Event | None = None, deadline_mono: float | None = None):
        if creating:
            raise BackendError(FILE_ACTION_ERROR)
        if cancel_event is not None and cancel_event.is_set():
            raise BackendError("PostgreSQL query was cancelled.")
        if deadline_mono is not None and monotonic() >= deadline_mono:
            raise BackendError("The PostgreSQL statement timed out. Narrow the query and try again.")
        self.require_target(target)
        schema = (self.get_schema(target, cancel_event=cancel_event, deadline_mono=deadline_mono)
                  if inspected_schema is None else inspected_schema)
        return PreviewContext(schema, source_fingerprint=schema_digest(schema))

    def require_writes(self):
        if pg_tunnel.active_tunnel() is not None:
            raise BackendError("Connected PostgreSQL tunnels are read-only. Ask for a read query.")
        try:
            mode = supabase.get_mode()
        except supabase.SupabaseConnectionError as exc:
            raise BackendError(str(exc)) from None
        if mode != "readwrite":
            raise BackendError("PostgreSQL is configured as read-only. Ask for a read query or change DB_MODE.")

    def preview(self, statements, target, *, context, prior_batches, insert_budget,
                cancel_event: threading.Event | None = None, deadline_mono: float | None = None):
        try:
            if cancel_event is not None and cancel_event.is_set():
                raise BackendError("PostgreSQL query was cancelled.")
            timeout_ms = _remaining_timeout_ms(deadline_mono)
            self.require_target(target)
            checked = check(statements, context.schema, dialect="postgres", target_schema=_active_schema())
            if not checked.ok:
                raise BackendError(checked.error)
            writable = max_risk(context.risk, checked.risk) != "read"
            if writable:
                self.require_writes()
            with session(readonly=not writable, statement_timeout_ms=timeout_ms, cancel_event=cancel_event) as conn:
                with _pg_cancel_guard(conn, cancel_event=cancel_event, deadline_mono=deadline_mono):
                    if writable:
                        verify_replay_scope(conn)
                    schema = read_schema(conn)
                    replay_budget = config.MAX_SAMPLE_ROWS
                    for batch in prior_batches:
                        prior, schema = run_batch(conn, batch, schema, replay_budget)
                        replay_budget -= prior.inserted
                    result, schema = run_batch(conn, statements, schema, min(insert_budget, replay_budget))
                    if cancel_event is not None and cancel_event.is_set():
                        raise BackendError("PostgreSQL query was cancelled.")
                conn.rollback()
            return result, schema
        except (BackendError, ValueError) as exc:
            return SandboxResult(False, str(exc)), context.schema

    def execute(self, target, plan, batches, risk, *, source_fingerprint, expected_effects, approved,
                cancel_event: threading.Event | None = None, deadline_mono: float | None = None):
        try:
            if cancel_event is not None and cancel_event.is_set():
                raise BackendError("PostgreSQL query was cancelled.")
            timeout_ms = _remaining_timeout_ms(deadline_mono)
            self.validate_plan(target, plan)
            if risk not in RISK_ORDER or len(batches) != sum(step["kind"] == "sql" for step in plan):
                raise BackendError("The SQL batches do not match the verified plan.")
            if risk in config.CONFIRM_ON and not approved:
                raise BackendError("This plan requires approval.")
            writable = risk != "read"
            if writable:
                self.require_writes()
            result = ExecResult(active_db=target, risk=risk)
            with session(readonly=not writable, statement_timeout_ms=timeout_ms, cancel_event=cancel_event) as conn:
                with _pg_cancel_guard(conn, cancel_event=cancel_event, deadline_mono=deadline_mono):
                    if writable:
                        verify_replay_scope(conn)
                    schema = read_schema(conn)
                    if writable and source_fingerprint and schema_digest(schema) != source_fingerprint:
                        raise BackendError("The Supabase schema changed after preview. Run the request again.")
                    if risk == 'destructive':
                        result.backup_path = backup_schema(conn, deadline_mono)
                    for batch in batches:
                        checked = check(batch, schema, dialect="postgres", target_schema=_active_schema())
                        if not checked.ok:
                            raise BackendError(checked.error)
                        if RISK_ORDER.index(checked.risk) > RISK_ORDER.index(risk):
                            raise BackendError("The actual risk exceeded the verified plan. Run the request again.")
                        step, schema = run_batch(conn, batch, schema, config.MAX_SAMPLE_ROWS - result.inserted)
                        merge_result(result, step)
                    if writable:
                        writes = [effect for effect in result.effects if not effect.startswith("SELECT:")]
                        expected = [effect for effect in expected_effects if not effect.startswith("SELECT:")]
                        if writes != expected:
                            raise BackendError("The write impact differed from the preview. Supabase changes were rolled back.")
                    if cancel_event is not None and cancel_event.is_set():
                        raise BackendError("PostgreSQL query was cancelled.")
                if writable:
                    conn.commit()
                else:
                    conn.rollback()
            if plan[0]["kind"] == "select_database":
                result.effects.insert(0, f"Selected {_active_target()}.")
            return result
        except (BackendError, ValueError) as exc:
            return ExecResult(False, str(exc))

    @staticmethod
    def _profile_path(target: str, digest: str) -> Path:
        key = hashlib.sha256(f"{target}:{digest}".encode("utf-8")).hexdigest()[:16]
        return config.WORKSPACE_DIR / ".profiles" / f"pg_{key}.json"

    def auto_prepare(self, target, *, max_seconds=2.0, schema=None,
                     cancel_event: threading.Event | None = None, deadline_mono: float | None = None):
        self.require_target(target)
        active_schema = schema if schema is not None else self.get_schema(
            target, cancel_event=cancel_event, deadline_mono=deadline_mono,
        )
        digest = schema_digest(active_schema)
        cache_path = self._profile_path(target, digest)
        cached = class_profile.read_cache_file(cache_path)
        if cached and cached.get("version") == 1 and cached.get("source") == digest:
            return {
                "schema": active_schema,
                "roles": cached.get("roles") or {},
                "samples": cached.get("samples") or [],
            }
        if not class_profile.needs_profile_sampling(active_schema):
            roles = {
                f"{t}.{c['name']}": "identifier"
                for t, meta in (active_schema or {}).items()
                if meta.get("kind") == "table"
                for c in (meta.get("columns") or [])
            }
            return {"schema": active_schema, "roles": roles, "samples": []}

        timeout_ms = _remaining_timeout_ms(deadline_mono, int(max_seconds * 1000))
        with session(readonly=True, statement_timeout_ms=timeout_ms, cancel_event=cancel_event) as conn:
            with _pg_cancel_guard(conn, cancel_event=cancel_event, deadline_mono=deadline_mono):
                require_schema_access(conn)
                def _fetch(table: str, col_name: str, lim: int) -> list:
                    try:
                        with conn.cursor(row_factory=tuple_row) as cursor:
                            stmt = sql.SQL("SELECT {} FROM {} LIMIT %s").format(
                                sql.Identifier(col_name), relation_sql(table),
                            )
                            cursor.execute(stmt, (lim,))
                            return [r[0] for r in cursor.fetchall()]
                    except (psycopg.Error, BackendError):
                        try:
                            conn.rollback()
                        except Exception:
                            pass
                        return []

                roles, samples = class_profile.profile_columns_from_fetcher(
                    active_schema, _fetch, max_seconds=max_seconds,
                )
        try:
            class_profile.write_cache_file(
                cache_path,
                {"version": 1, "source": digest, "auto": True, "roles": roles, "samples": samples},
            )
        except (OSError, ValueError):
            pass
        return {"schema": active_schema, "roles": roles, "samples": samples}

    def cached_samples(self, target, schema):
        self.require_target(target)
        digest = schema_digest(schema)
        cached = class_profile.read_cache_file(self._profile_path(target, digest))
        if cached and cached.get("version") == 1 and cached.get("source") == digest:
            return cached.get("samples") or []
        return []

    def value_hits(self, target, request, *, schema=None):
        self.require_target(target)
        if not request or not (schema if schema is not None else True):
            return []
        try:
            active_schema = schema if schema is not None else self.get_schema(target)
            if not active_schema:
                return []
            digest = schema_digest(active_schema)
            cached = class_profile.read_cache_file(self._profile_path(target, digest))
            if cached and cached.get("version") == 1 and cached.get("source") == digest:
                return class_profile.match_samples_to_question(cached.get("samples") or [], active_schema, request)
            prepared = self.auto_prepare(target, max_seconds=1.5, schema=active_schema)
            return class_profile.match_samples_to_question(prepared.get("samples") or [], active_schema, request)
        except (BackendError, OSError, psycopg.Error, ValueError):
            return []

    def probe_distinct_like(self, target, table, column, term, *, limit=10,
                            deadline_mono: float | None = None, schema=None):
        self.require_target(target)
        if not term or not term.strip():
            return []
        active_schema = schema if schema is not None else self.get_schema(target, deadline_mono=deadline_mono)
        entry = (active_schema or {}).get(table, {})
        if entry.get("kind") != "table" or column not in {c["name"] for c in entry.get("columns", [])}:
            return []
        escaped = re.sub(r"([%_\\])", r"\\\1", term.strip().lower())
        pattern = f"%{escaped}%"
        timeout_ms = _remaining_timeout_ms(deadline_mono, 1500)
        with session(readonly=True, statement_timeout_ms=timeout_ms) as conn:
            with _pg_cancel_guard(conn, deadline_mono=deadline_mono):
                with conn.cursor(row_factory=tuple_row) as cursor:
                    col_ident = sql.Identifier(column)
                    stmt = sql.SQL(
                        "SELECT DISTINCT {} FROM {} "
                        "WHERE {} IS NOT NULL AND LOWER(CAST({} AS TEXT)) LIKE %s ESCAPE '\\' LIMIT %s"
                    ).format(col_ident, relation_sql(table), col_ident, col_ident)
                    cursor.execute(stmt, (pattern, max(1, int(limit))))
                    return [str(r[0]) for r in cursor.fetchall() if r[0] is not None]
