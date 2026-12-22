from pathlib import Path

import config
from agent.telemetry import (
    call_with_cancel_and_deadline, deadline_exhausted, deadline_mono_of, ensure_telemetry, get_cancel_event, is_cancelled,
)
from db.backends import get_backend
from db.backends.base import BackendError
from db.manager import database_path
from db.sandbox import drop_sandbox


def prepare_sandbox(state):
    telemetry = ensure_telemetry(state)
    if state["sandbox_path"]:
        drop_sandbox(Path(state["sandbox_path"]))
    if is_cancelled(state):
        return {"sandbox_path": None, "status": "failed", "stop_reason": "cancelled",
                "execution_status": "cancelled", "last_error": "Turn cancelled by user.", "telemetry": telemetry}
    if deadline_exhausted(telemetry):
        return {"sandbox_path": None, "status": "failed", "stop_reason": "budget_deadline",
                "execution_status": "execution_failed", "last_error": "Turn deadline exceeded before preparing sandbox.",
                "telemetry": telemetry}
    if state.get("federated_dbs"):
        return {
            "sandbox_path": None, "source_fingerprint": None,
            "schema": state.get("federated_schema") or state["live_schema"],
            "step_index": 0, "step_sql": [], "sql_batches": [],
            "sandbox_effects": [], "warnings": [], "risk": "read", "approval": "pending",
            "attempts": 0, "last_error": None, "current_sql": [], "inserted": 0,
            "read_preview": None, "read_only_direct": True, "guardian_report": None,
        }
    try:
        plan = state["plan"]
        step = plan[0]
        creating = step["kind"] == "create_database"
        backend = get_backend(state.get("backend", "sqlite"))
        if backend.dialect == 'sqlite':
            backend.validate_plan(state['target_db'], plan)
        query_steps = plan[1:] if step['kind'] == 'select_database' else plan
        is_pure_read = (
            backend.dialect == "sqlite"
            and all(item['kind'] == 'sql' and not item.get('write_actions') for item in query_steps)
        )
        defer_delete = (
            backend.dialect == "sqlite" and len(state["plan"]) == 1 and step["kind"] == "sql"
            and [a["operation"] for a in step.get("write_actions", [])] == ["DELETE"]
            and database_path(state["target_db"]).stat().st_size >= config.OLAP_CACHE_MIN_BYTES
        )
        schema = (
            state["live_schema"]
            if ((backend.dialect == "postgres" and not state["revision_rounds"]) or is_pure_read or defer_delete)
            else None
        )
        preview = call_with_cancel_and_deadline(
            backend.prepare, state["target_db"], creating=creating, inspected_schema=schema,
            cancel_event=get_cancel_event(state), deadline_mono=deadline_mono_of(telemetry),
            **({"read_only": True} if is_pure_read or defer_delete else {}),
        )
        return {
            "sandbox_path": preview.path, "source_fingerprint": preview.source_fingerprint,
            "schema": preview.schema, "step_index": 0, "step_sql": [], "sql_batches": [],
            "sandbox_effects": [], "warnings": [], "risk": "read", "approval": "pending",
            "attempts": 0, "last_error": None, "current_sql": [], "inserted": 0,
            "read_preview": None, "read_only_direct": is_pure_read, "deferred_delete_preview": defer_delete,
            "guardian_report": None,
        }
    except (ValueError, OSError) as exc:
        cancelled = is_cancelled(state)
        reason = "cancelled" if cancelled else ("budget_deadline" if deadline_exhausted(telemetry) else "execution_error")
        return {"sandbox_path": None, "status": "failed", "last_error": str(exc), "stop_reason": reason,
                "execution_status": "cancelled" if cancelled else "execution_failed", "telemetry": telemetry}
