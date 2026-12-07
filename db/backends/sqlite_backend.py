from pathlib import Path
from sqlite3 import Error as SQLiteError
from time import sleep

from db import inspector, manager
from db.backends.base import BackendError, PreviewContext
from db.executor import run_plan, validate_plan
from db.sandbox import cleanup_stale_sandboxes, drop_sandbox, fingerprint, make_sandbox, run_in_sandbox, run_readonly_query


class SQLiteBackend:
    dialect = "sqlite"
    label = "SQLite (local)"

    def list_databases(self):
        return manager.list_databases()

    def get_schema(self, target):
        return inspector.get_schema(manager.database_path(target))

    def row_count(self, target, table):
        return inspector.row_count(manager.database_path(target), table)

    def read_table(self, target, table, limit):
        return inspector.read_table(manager.database_path(target), table, limit)

    def validate_plan(self, target, plan):
        validate_plan(target, plan)

    def prepare(self, target, *, creating, inspected_schema=None, read_only=False):
        if read_only and not creating:
            try:
                db_path = manager.database_path(target)
                schema = inspected_schema or inspector.get_schema(db_path)
                return PreviewContext(schema, None, None, readonly_mode=True)
            except (OSError, SQLiteError, ValueError) as exc:
                raise BackendError(f"Could not open the database for reading: {exc}") from exc
        source = None if creating else manager.database_path(target)
        last_exc: Exception | None = None
        for attempt in range(2):
            path = None
            try:
                path = make_sandbox(source)
                return PreviewContext(inspector.get_schema(path), str(path), None if creating else fingerprint(path))
            except (OSError, SQLiteError, ValueError, TimeoutError) as exc:
                if path is not None:
                    drop_sandbox(path)
                last_exc = exc
                if attempt == 0 and source is not None:
                    cleanup_stale_sandboxes(max_age_sec=60)
                    sleep(0.3)
                    continue
                break
        raise BackendError(f"Could not prepare the sandbox: {last_exc}") from last_exc

    def preview(self, statements, target, *, context, prior_batches, insert_budget):
        if context.readonly_mode:
            result = run_readonly_query(manager.database_path(target), statements)
            return result, context.schema
        path = Path(context.path)
        result = run_in_sandbox(path, statements, insert_budget=insert_budget,
                                expected_insert_count=context.expected_insert_count)
        if not result.ok:
            return result, context.schema
        try:
            return result, inspector.get_schema(path)
        except (OSError, SQLiteError) as exc:
            raise BackendError(f"Could not read sandbox schema: {exc}") from exc

    def execute(self, target, plan, batches, risk, *, source_fingerprint, expected_effects, approved):
        return run_plan(target, plan, batches, risk, source_fingerprint=source_fingerprint,
                        expected_effects=expected_effects, approved=approved)
