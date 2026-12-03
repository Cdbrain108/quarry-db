from pathlib import Path
from sqlite3 import Error as SQLiteError

from db import inspector, manager
from db.backends.base import BackendError, PreviewContext
from db.executor import run_plan, validate_plan
from db.sandbox import drop_sandbox, fingerprint, make_sandbox, run_in_sandbox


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

    def prepare(self, target, *, creating, inspected_schema=None):
        path = None
        try:
            path = make_sandbox(None if creating else manager.database_path(target))
            return PreviewContext(inspector.get_schema(path), str(path), None if creating else fingerprint(path))
        except (OSError, SQLiteError, ValueError) as exc:
            if path is not None:
                drop_sandbox(path)
            raise BackendError(f"Could not prepare the sandbox: {exc}") from exc

    def preview(self, statements, target, *, context, prior_batches, insert_budget):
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
