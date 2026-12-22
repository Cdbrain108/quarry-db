from pathlib import Path
from sqlite3 import Error as SQLiteError
from threading import Event
from time import monotonic, sleep

from db import class_profile, inspector, manager
from db.backends.base import BackendError, PreviewContext
from db.executor import check_plan_access, run_plan, validate_plan
from db.sandbox import cleanup_stale_sandboxes, drop_sandbox, fingerprint, make_sandbox, run_in_sandbox, run_readonly_query


class SQLiteBackend:
    dialect = "sqlite"
    label = "SQLite (local)"

    def list_databases(self):
        return manager.list_databases()

    def get_schema(self, target, *, cancel_event=None, deadline_mono=None):
        return inspector.get_schema(manager.database_path(target), cancel_event=cancel_event, deadline_mono=deadline_mono)

    def row_count(self, target, table):
        return inspector.row_count(manager.database_path(target), table)

    def read_table(self, target, table, limit):
        return inspector.read_table(manager.database_path(target), table, limit)

    def validate_plan(self, target, plan):
        validate_plan(target, plan)
        check_plan_access(plan)

    def prepare(self, target, *, creating, inspected_schema=None, read_only=False,
                cancel_event: Event | None = None, deadline_mono: float | None = None):
        if cancel_event is not None and cancel_event.is_set():
            raise BackendError("Operation was cancelled.")
        if deadline_mono is not None and monotonic() >= deadline_mono:
            raise BackendError("Operation exceeded the time limit.")
        if read_only and not creating:
            try:
                db_path = manager.database_path(target)
                schema = (inspected_schema if inspected_schema is not None else inspector.get_schema(
                    db_path, cancel_event=cancel_event, deadline_mono=deadline_mono,
                ))
                return PreviewContext(schema, None, None, readonly_mode=True)
            except (OSError, SQLiteError, ValueError) as exc:
                raise BackendError(f"Could not open the database for reading: {exc}") from exc
        source = None if creating else manager.database_path(target)
        last_exc: Exception | None = None
        for attempt in range(2):
            path = None
            try:
                path = make_sandbox(source, cancel_event=cancel_event, deadline_mono=deadline_mono)
                schema = inspector.get_schema(path, cancel_event=cancel_event, deadline_mono=deadline_mono)
                signature = None if creating else fingerprint(path, cancel_event=cancel_event, deadline_mono=deadline_mono)
                return PreviewContext(schema, str(path), signature)
            except (OSError, SQLiteError, ValueError, TimeoutError, InterruptedError) as exc:
                if path is not None:
                    drop_sandbox(path)
                last_exc = exc
                if cancel_event is not None and cancel_event.is_set():
                    raise BackendError("Operation was cancelled.") from exc
                if deadline_mono is not None and monotonic() + 0.3 >= deadline_mono:
                    break
                if attempt == 0 and source is not None:
                    cleanup_stale_sandboxes(max_age_sec=60)
                    sleep(0.3)
                    continue
                break
        raise BackendError(f"Could not prepare the sandbox: {last_exc}") from last_exc

    def preview(self, statements, target, *, context, prior_batches, insert_budget,
                cancel_event: Event | None = None, deadline_mono: float | None = None):
        if context.readonly_mode:
            result = run_readonly_query(
                manager.database_path(target),
                statements,
                cancel_event=cancel_event,
                deadline_mono=deadline_mono,
            )
            return result, context.schema
        path = Path(context.path)
        result = run_in_sandbox(
            path,
            statements,
            insert_budget=insert_budget,
            expected_insert_count=context.expected_insert_count,
            cancel_event=cancel_event,
            deadline_mono=deadline_mono,
        )
        if not result.ok:
            return result, context.schema
        try:
            return result, inspector.get_schema(path)
        except (OSError, SQLiteError) as exc:
            raise BackendError(f"Could not read sandbox schema: {exc}") from exc

    def execute(self, target, plan, batches, risk, *, source_fingerprint, expected_effects, approved,
                cancel_event: Event | None = None, deadline_mono: float | None = None, operation_id=None, review_lease=None):
        return run_plan(
            target,
            plan,
            batches,
            risk,
            source_fingerprint=source_fingerprint,
            expected_effects=expected_effects,
            approved=approved,
            operation_id=operation_id,
            review_lease=review_lease,
            cancel_event=cancel_event,
            deadline_mono=deadline_mono,
        )

    def auto_prepare(self, target, *, max_seconds=2.0, schema=None,
                     cancel_event: Event | None = None, deadline_mono: float | None = None):
        return class_profile.auto_prepare(manager.database_path(target), max_seconds=max_seconds)

    def cached_samples(self, target, schema):
        return class_profile.fresh_samples(manager.database_path(target))

    def value_hits(self, target, request, *, schema=None):
        path = manager.database_path(target)
        active_schema = schema if schema is not None else self.get_schema(target)
        return class_profile.value_hits(path, active_schema, request)

    def probe_distinct_like(self, target, table, column, term, *, limit=10, deadline_mono: float | None = None):
        return class_profile.probe_distinct_like(
            manager.database_path(target), table, column, term, limit=limit, deadline_mono=deadline_mono,
        )
