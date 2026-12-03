import config
from agent.nodes.static_check import retry_sql
from db.backends import get_backend
from db.backends.base import BackendError, PreviewContext
from safety.sql_guard import max_risk


def sandbox_run(state):
    step = state["plan"][state["step_index"]]
    updates = {"step_index": state["step_index"] + 1, "attempts": 0, "last_error": None, "current_sql": []}
    if step["kind"] != "sql":
        risk = {"create_database": "write", "select_database": "read", "drop_database": "destructive"}[step["kind"]]
        return {**updates, "risk": max_risk(state["risk"], risk)}
    backend = get_backend(state.get("backend", "sqlite"))
    context = PreviewContext(state["schema"], state["sandbox_path"], state["source_fingerprint"], state["risk"],
                             expected_insert_count=step.get("expected_insert_count"))
    try:
        result, schema = backend.preview(state["current_sql"], state["target_db"], context=context,
                                         prior_batches=state["sql_batches"], insert_budget=config.MAX_SAMPLE_ROWS - state["inserted"])
    except BackendError as exc:
        return {"status": "failed", "last_error": str(exc)}
    if not result.ok:
        return retry_sql(state, result.error)
    risk = max_risk(state["risk"], result.risk)
    if backend.dialect == "postgres":
        updates["read_preview"] = ({"columns": result.columns, "rows": result.rows, "truncated": result.truncated}
                                   if risk == "read" else None)
    return {**updates, "schema": schema, "step_sql": state["step_sql"] + state["current_sql"],
            "sql_batches": state["sql_batches"] + [state["current_sql"]], "inserted": state["inserted"] + result.inserted,
            "sandbox_effects": state["sandbox_effects"] + result.effects,
            "warnings": state["warnings"] + result.warnings, "risk": risk}
