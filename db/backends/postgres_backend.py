import hashlib
import json
import os
from contextlib import contextmanager

import psycopg
from psycopg import sql
from psycopg.rows import tuple_row
from sqlglot import exp

import config
from db import supabase
from db.backends.base import BackendError, PreviewContext
from db.executor import ExecResult, merge_result
from db.sandbox import SandboxResult, display_cell
from safety.postgres_guard import index_name, postgres_identifier, postgres_name, postgres_target
from safety.sql_guard import DDL, WRITES, RISK_ORDER, check, max_risk


SCHEMA = "agent_data"
TARGET = f"supabase:{SCHEMA}"
FILE_ACTION_ERROR = "Supabase connects to a fixed database. You can manage tables in agent_data."
PREVIEW_NOTICE = ("Supabase previews run on the connected database and roll back their changes. "
                  "Sequence values can advance. Time-dependent expressions and concurrent writes can change results.")
BACKUP_NOTICE = "Recovery depends on your Supabase backup plan. This app does not save a separate backup."


@contextmanager
def session(*, readonly):
    try:
        with supabase.connect(readonly=readonly, schema=SCHEMA) as conn:
            try:
                yield conn
            except Exception:
                conn.rollback()
                raise
    except (supabase.SupabaseConnectionError, psycopg.Error, OSError) as exc:
        raise BackendError(supabase.safe_error(exc)) from None


def read_schema(conn):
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
            (SCHEMA,),
        )
        for name, kind, column, data_type, required, primary in cursor:
            relation = schema.setdefault(name, {
                "kind": {"r": "table", "p": "table", "v": "view", "m": "view", "i": "index"}[kind],
                "columns": [], "foreign_keys": [],
            })
            if column is not None:
                relation["columns"].append({"name": column, "type": data_type, "not_null": required, "pk": primary})
        cursor.execute(
            """SELECT src.relname, a.attname, dst.relname, b.attname, dn.nspname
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
            (SCHEMA,),
        )
        for source, column, target, target_column, target_schema in cursor:
            if source in schema:
                relation = target if target_schema == SCHEMA else f"{target_schema}.{target}"
                schema[source]["foreign_keys"].append({"from": column, "table": relation, "to": target_column})
    return schema


def require_schema_access(conn):
    with conn.cursor(row_factory=tuple_row) as cursor:
        cursor.execute(
            "SELECT pg_catalog.has_schema_privilege(oid, 'USAGE') FROM pg_catalog.pg_namespace WHERE nspname = %s",
            (SCHEMA,),
        )
        row = cursor.fetchone()
        if not row or not row[0]:
            raise BackendError("Create agent_data and give the database role USAGE on that schema.")


def verify_replay_scope(conn):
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
            (SCHEMA, SCHEMA, SCHEMA),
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


def capture_rows(cursor, result, limit):
    result.columns = [column.name for column in cursor.description]
    rows = cursor.fetchmany(limit + 1)
    result.rows = [[result_cell(value) for value in row] for row in rows[:limit]]
    result.truncated = len(rows) > limit


def relation_sql(table):
    return sql.Identifier(SCHEMA, postgres_identifier(table))


def count_rows(cursor, table):
    cursor.execute(sql.SQL("SELECT count(*) FROM {}").format(relation_sql(table)))
    return cursor.fetchone()[0]


def run_batch(conn, statements, schema, insert_budget):
    checked = check(statements, schema, dialect="postgres", target_schema=SCHEMA)
    if not checked.ok:
        raise BackendError(checked.error)
    result = SandboxResult(risk=checked.risk)
    for statement, expression in zip(statements, checked.expressions):
        target = postgres_target(expression)
        name = postgres_name(target) if target is not None else ""
        with conn.cursor(row_factory=tuple_row) as cursor:
            before = None
            if isinstance(expression, (exp.Update, exp.Delete)) or (
                    isinstance(expression, exp.Drop) and expression.args["kind"] == "TABLE" and name in schema):
                before = count_rows(cursor, name)
            # The extended protocol accepts one server-side statement, including when no parameters are supplied.
            cursor.execute(statement, binary=True)
            affected = cursor.rowcount
            if cursor.description:
                capture_rows(cursor, result, config.MAX_RESULT_ROWS)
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
    label = "Supabase (cloud)"

    def list_databases(self):
        if not supabase.get_url():
            return []
        if os.getenv("DB_SCHEMA", SCHEMA).strip() != SCHEMA:
            raise BackendError("Set DB_SCHEMA to agent_data for the Supabase data source.")
        return [TARGET]

    def require_target(self, target):
        if target != TARGET or not self.list_databases():
            raise BackendError("Set DATABASE_URL and use the supabase:agent_data data source.")

    def get_schema(self, target):
        self.require_target(target)
        with session(readonly=True) as conn:
            require_schema_access(conn)
            return read_schema(conn)

    def inspect_source(self, target):
        self.require_target(target)
        with session(readonly=True) as conn:
            report = supabase.check_connection(schema=SCHEMA, connection=conn)
            if not report.ok:
                raise BackendError(report.error or "Could not connect to Supabase.")
            if not report.read_access and not report.missing_read_grants:
                raise BackendError(report.warning or "The Supabase role cannot read agent_data.")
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
            if index or step["kind"] != "select_database" or step.get("target_db") != TARGET:
                raise BackendError(FILE_ACTION_ERROR)

    def prepare(self, target, *, creating, inspected_schema=None):
        if creating:
            raise BackendError(FILE_ACTION_ERROR)
        self.require_target(target)
        schema = self.get_schema(target) if inspected_schema is None else inspected_schema
        return PreviewContext(schema, source_fingerprint=schema_digest(schema))

    def require_writes(self):
        try:
            mode = supabase.get_mode()
        except supabase.SupabaseConnectionError as exc:
            raise BackendError(str(exc)) from None
        if mode != "readwrite":
            raise BackendError("Supabase is configured as read-only. Ask for a read query or change DB_MODE.")

    def preview(self, statements, target, *, context, prior_batches, insert_budget):
        try:
            self.require_target(target)
            checked = check(statements, context.schema, dialect="postgres", target_schema=SCHEMA)
            if not checked.ok:
                raise BackendError(checked.error)
            writable = max_risk(context.risk, checked.risk) != "read"
            if writable:
                self.require_writes()
            with session(readonly=not writable) as conn:
                if writable:
                    verify_replay_scope(conn)
                schema = read_schema(conn)
                replay_budget = config.MAX_SAMPLE_ROWS
                for batch in prior_batches:
                    prior, schema = run_batch(conn, batch, schema, replay_budget)
                    replay_budget -= prior.inserted
                result, schema = run_batch(conn, statements, schema, min(insert_budget, replay_budget))
                conn.rollback()
            return result, schema
        except (BackendError, ValueError) as exc:
            return SandboxResult(False, str(exc)), context.schema

    def execute(self, target, plan, batches, risk, *, source_fingerprint, expected_effects, approved):
        try:
            self.validate_plan(target, plan)
            if risk not in RISK_ORDER or len(batches) != sum(step["kind"] == "sql" for step in plan):
                raise BackendError("The SQL batches do not match the verified plan.")
            if risk in config.CONFIRM_ON and not approved:
                raise BackendError("This plan requires approval.")
            writable = risk != "read"
            if writable:
                self.require_writes()
            result = ExecResult(active_db=target, risk=risk)
            with session(readonly=not writable) as conn:
                if writable:
                    verify_replay_scope(conn)
                schema = read_schema(conn)
                if writable and source_fingerprint and schema_digest(schema) != source_fingerprint:
                    raise BackendError("The Supabase schema changed after preview. Run the request again.")
                for batch in batches:
                    checked = check(batch, schema, dialect="postgres", target_schema=SCHEMA)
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
                    conn.commit()
                else:
                    conn.rollback()
            if plan[0]["kind"] == "select_database":
                result.effects.insert(0, f"Selected {TARGET}.")
            return result
        except (BackendError, ValueError) as exc:
            return ExecResult(False, str(exc))
