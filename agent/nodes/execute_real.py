from time import monotonic

from agent.hitl import review_token
from agent.memory_store import record_turn_success
from agent.telemetry import (
    add_counter,
    add_timing,
    call_with_cancel_and_deadline,
    deadline_mono_of,
    ensure_telemetry,
    get_cancel_event,
    is_cancelled,
)
from db.backends import get_backend
from db.sandbox import ReviewLease


def execute_real(state):
    telemetry = ensure_telemetry(state)
    backend = get_backend(state.get("backend", "sqlite"))
    preview = state.get("read_preview")
    if (backend.dialect == "postgres" or state.get("read_only_direct") or state.get("federated_dbs")) and state["risk"] == "read" and preview is not None:
        # Read-only queries already captured verified rows in zero-copy / federated / rollback preview.
        effects = state["sandbox_effects"]
        if state["plan"][0]["kind"] == "select_database":
            effects = [f"Selected {state['target_db']}.", *effects]
        active = state["active_db"] if state.get("federated_dbs") else state["target_db"]
        updates = {
            "active_db": active,
            "status": "done",
            "read_preview": None,
            "changed_tables": {},
            "results": {**preview, "effects": effects},
            "stop_reason": "completed",
            "telemetry": telemetry,
        }
        record_turn_success(state, updates)
        return updates
    if state["risk"] == "read" and is_cancelled(state):
        return {"status": "failed", "stop_reason": "cancelled", "execution_status": "cancelled",
                "last_error": "Turn cancelled by user.", "telemetry": telemetry}

    started = monotonic()
    operation = {}
    if backend.dialect == 'sqlite' and state['risk'] != 'read':
        nonce = state.get('operation_id')
        if state.get('approval') != 'approved' or not nonce or nonce != review_token(state, state.get('plan_hash')):
            return {'status': 'failed', 'stop_reason': 'stale_approval', 'execution_status': 'execution_failed',
                    'last_error': 'This write requires approval of its current preview.', 'telemetry': telemetry}
        operation['operation_id'] = nonce
        operation['review_lease'] = ReviewLease(state.get('review_expires') or 0, state.get('sandbox_path'),
                                                state.get('review_sandbox_stamp'))
    result = call_with_cancel_and_deadline(
        backend.execute,
        state["target_db"],
        state["plan"],
        state["sql_batches"],
        state["risk"],
        source_fingerprint=state["source_fingerprint"],
        expected_effects=state["sandbox_effects"],
        approved=state["approval"] == "approved",
        cancel_event=get_cancel_event(state) if state["risk"] == "read" else None,
        deadline_mono=deadline_mono_of(telemetry),
        **operation,
    )
    add_timing(telemetry, "sql_exec_ms", (monotonic() - started) * 1000.0)
    sql_count = sum(len(b) for b in (state.get("sql_batches") or []))
    if sql_count and int(telemetry["counters"].get("data_statements", 0)) < sql_count:
        add_counter(telemetry, "data_statements", sql_count)
    if not result.ok:
        stop = "cancelled" if is_cancelled(state) else "execution_error"
        exec_status = "cancelled" if stop == "cancelled" else "execution_failed"
        return {"status": "failed", "stop_reason": stop, "execution_status": exec_status,
                "last_error": result.error, "telemetry": telemetry}
    active = result.active_db
    if active is None and state["active_db"] != state["target_db"]:
        active = state["active_db"]

    result_sets = list(getattr(result, "result_sets", None) or [])
    if not result_sets and result.columns:
        truncated = bool(result.truncated)
        rows = result.rows or []
        result_sets = [{
            "name": "result_1",
            "sql": (state.get("step_sql") or [""])[-1],
            "columns": list(result.columns),
            "rows": list(rows),
            "truncated": truncated,
            "row_count": len(rows),
            "execution_status": "truncated_preview" if truncated else ("zero_row_success" if not rows else "ok"),
        }]
    actual_engine_sql = list(getattr(result, "actual_engine_sql", None) or state.get("actual_engine_sql") or [])
    updates = {
        "active_db": active,
        "status": "done",
        "stop_reason": "completed",
        "changed_tables": result.changed_tables,
        "actual_engine_sql": actual_engine_sql,
        "results": {
            "columns": result.columns,
            "rows": result.rows,
            "truncated": result.truncated,
            "effects": result.effects,
            "result_sets": result_sets,
        },
        "telemetry": telemetry,
    }
    if result.backup_path:
        updates["last_backup_path"] = result.backup_path
    record_turn_success(state, updates)
    return updates
