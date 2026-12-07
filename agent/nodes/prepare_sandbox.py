from pathlib import Path

from db.backends import get_backend
from db.backends.base import BackendError
from db.sandbox import drop_sandbox


def prepare_sandbox(state):
    if state["sandbox_path"]:
        drop_sandbox(Path(state["sandbox_path"]))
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
        creating = state["plan"][0]["kind"] == "create_database"
        backend = get_backend(state.get("backend", "sqlite"))
        is_pure_read = (
            backend.dialect == "sqlite"
            and not creating
            and all(step.get("kind") == "sql" and not step.get("write_actions") for step in state["plan"])
        )
        schema = (
            state["live_schema"]
            if ((backend.dialect == "postgres" and not state["revision_rounds"]) or is_pure_read)
            else None
        )
        if is_pure_read:
            preview = backend.prepare(state["target_db"], creating=False, inspected_schema=schema, read_only=True)
        else:
            preview = backend.prepare(state["target_db"], creating=creating, inspected_schema=schema)
        return {
            "sandbox_path": preview.path, "source_fingerprint": preview.source_fingerprint,
            "schema": preview.schema, "step_index": 0, "step_sql": [], "sql_batches": [],
            "sandbox_effects": [], "warnings": [], "risk": "read", "approval": "pending",
            "attempts": 0, "last_error": None, "current_sql": [], "inserted": 0,
            "read_preview": None, "read_only_direct": is_pure_read, "guardian_report": None,
        }
    except BackendError as exc:
        return {"sandbox_path": None, "status": "failed", "last_error": str(exc)}
