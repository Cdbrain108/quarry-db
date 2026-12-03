from pathlib import Path

from db.backends import get_backend
from db.backends.base import BackendError
from db.sandbox import drop_sandbox


def prepare_sandbox(state):
    if state["sandbox_path"]:
        drop_sandbox(Path(state["sandbox_path"]))
    try:
        creating = state["plan"][0]["kind"] == "create_database"
        backend = get_backend(state.get("backend", "sqlite"))
        schema = state["live_schema"] if backend.dialect == "postgres" and not state["revision_rounds"] else None
        preview = backend.prepare(state["target_db"], creating=creating, inspected_schema=schema)
        return {"sandbox_path": preview.path, "source_fingerprint": preview.source_fingerprint,
                "schema": preview.schema, "step_index": 0, "step_sql": [], "sql_batches": [],
                "sandbox_effects": [], "warnings": [], "risk": "read", "approval": "pending", "attempts": 0,
                "last_error": None, "current_sql": [], "inserted": 0, "read_preview": None}
    except BackendError as exc:
        return {"sandbox_path": None, "status": "failed", "last_error": str(exc)}
