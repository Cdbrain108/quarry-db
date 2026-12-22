from time import monotonic
from sqlite3 import Error as SQLiteError

import config
from agent.failures import build_failure_updates
from agent.evidence import extract_result_bindings
from agent.nodes.static_check import retry_sql
from agent.planning.dependencies import validate_runtime_stage_binding
from agent.telemetry import (
    add_counter,
    add_timing,
    call_with_cancel_and_deadline,
    deadline_exhausted,
    deadline_mono_of,
    ensure_telemetry,
    get_cancel_event,
    is_cancelled,
    read_query,
    record_boundary_event,
)
from db.backends import get_backend
from db.backends.base import BackendError, PreviewContext
from db.federated import run_federated_query
from db.manager import database_path
from db.sandbox import preview_indexed_delete
from safety.sql_guard import max_risk


def _result_sets_from(result, statements: list[str], step: dict, offset: int) -> list[dict]:
    existing = getattr(result, "result_sets", None)
    engine = getattr(result, "read_engine", None) or getattr(result, "engine", None)
    if existing:
        if engine:
            return [
                dict(rs) if rs.get("engine") else {**rs, "engine": engine}
                for rs in existing
            ]
        return list(existing)
    if result.columns:
        rows = result.rows or []
        truncated = bool(result.truncated)
        status = "truncated_preview" if truncated else ("zero_row_success" if not rows else "ok")
        entry = {
            "name": step.get("result_name") or f"result_{offset + 1}",
            "sql": statements[-1] if statements else "",
            "columns": list(result.columns),
            "rows": list(rows),
            "truncated": truncated,
            "row_count": len(rows),
            "execution_status": status,
        }
        if engine:
            entry["engine"] = engine
        return [entry]
    return []


def _stage_binding_entry(step: dict, step_index: int, new_sets: list[dict], sql_list: list[str]) -> dict | None:
    if not new_sets:
        return None
    latest_set = new_sets[-1:]
    bindings = extract_result_bindings({"result_sets": latest_set, "validated_sql": sql_list, "spec": None})
    return {
        "step_id": step.get("id"),
        "step_index": step_index,
        "result_name": step.get("result_name") or latest_set[0].get("name") or f"result_{step_index + 1}",
        "target_entity": step.get("target_entity"),
        "sql": sql_list[-1] if sql_list else "",
        "columns": list(latest_set[0].get("columns") or []),
        "row_count": len(latest_set[0].get("rows") or []),
        "bindings": bindings,
    }


def sandbox_run(state):
    telemetry = ensure_telemetry(state)
    prev_step_index = int(state["step_index"])
    step = state["plan"][prev_step_index]
    updates = {"step_index": prev_step_index + 1, "attempts": 0, "last_error": None, "current_sql": [],
               "telemetry": telemetry}
    if step["kind"] != "sql":
        risk = {"create_database": "write", "select_database": "read", "drop_database": "destructive"}[step["kind"]]
        return {**updates, "risk": max_risk(state["risk"], risk)}

    if is_cancelled(state):
        return {"status": "failed", "stop_reason": "cancelled", "execution_status": "cancelled",
                "last_error": "Turn cancelled by user.", "telemetry": telemetry}
    if deadline_exhausted(telemetry):
        return {"status": "failed", "stop_reason": "budget_deadline", "execution_status": "execution_failed",
                "last_error": "Turn deadline exceeded before running SQL.", "telemetry": telemetry}
    if step.get("result_ref"):
        ok_ref, ref_err = validate_runtime_stage_binding(step, state)
        if not ok_ref:
            return {"status": "failed", "stop_reason": "insufficient_evidence", "execution_status": "cannot_answer",
                    "cannot_do_reason": ref_err, "last_error": ref_err,
                    **build_failure_updates(state, stage="sandbox_run", error=ref_err,
                                            stop_reason="insufficient_evidence", cannot_do_reason=ref_err),
                    "telemetry": telemetry}

    used_stmts = int(telemetry["counters"].get("data_statements", 0))
    if used_stmts + len(state["current_sql"]) > config.MAX_DATA_STATEMENTS_PER_TURN:
        msg = f"Exceeded the per-turn limit of {config.MAX_DATA_STATEMENTS_PER_TURN} SQL statements."
        return {"status": "failed", "stop_reason": "budget_statements", "execution_status": "execution_failed",
                "last_error": msg,
                **build_failure_updates(state, stage="sandbox_run", error=msg, stop_reason="budget_statements"),
                "telemetry": telemetry}

    cancel_ev = get_cancel_event(state)
    dl_mono = deadline_mono_of(telemetry)
    prior_preview = state.get("read_preview") or {}
    prior_result_sets = list(prior_preview.get("result_sets") or [])
    prior_engine_sql = list(state.get("actual_engine_sql") or [])

    if state.get("federated_dbs"):
        started = monotonic()
        try:
            result = read_query(run_federated_query, state["federated_dbs"], state["current_sql"],
                                cancel_event=cancel_ev, deadline_mono=dl_mono)
        except (TimeoutError, InterruptedError) as exc:
            add_timing(telemetry, "sql_exec_ms", (monotonic() - started) * 1000.0)
            cancelled = is_cancelled(state)
            return {"status": "failed", "stop_reason": "cancelled" if cancelled else "budget_deadline",
                    "execution_status": "cancelled" if cancelled else "execution_failed",
                    "last_error": str(exc), "telemetry": telemetry}
        add_timing(telemetry, "sql_exec_ms", (monotonic() - started) * 1000.0)
        add_counter(telemetry, "data_statements", len(state["current_sql"]))
        if not result.ok:
            if is_cancelled(state):
                return {"status": "failed", "stop_reason": "cancelled", "execution_status": "cancelled",
                        "last_error": "Turn cancelled by user.", "telemetry": telemetry}
            if deadline_exhausted(telemetry):
                msg = result.error or "The query reached its execution time limit."
                return {"status": "failed", "stop_reason": "budget_deadline", "execution_status": "execution_failed",
                        "last_error": msg,
                        **build_failure_updates(state, stage="sandbox_run", error=msg, stop_reason="budget_deadline"),
                        "telemetry": telemetry}
            retried = retry_sql(state, result.error)
            if not retried.get("failure_outcome"):
                retried.update(build_failure_updates(state, stage="sandbox_run", error=result.error))
            return {**retried, "telemetry": telemetry}
        new_sets = _result_sets_from(result, state["current_sql"], step, len(prior_result_sets))
        new_engine_sql = list(getattr(result, "actual_engine_sql", None) or state["current_sql"])
        record_boundary_event(
            telemetry,
            stage="sandbox_run",
            state=state,
            sql_phase="engine_executed",
            sql=new_engine_sql,
            evidence_code="ok",
        )
        updates["read_preview"] = {
            "columns": result.columns,
            "rows": result.rows,
            "truncated": result.truncated,
            "result_sets": prior_result_sets + new_sets,
            **({"engine": getattr(result, "read_engine", None)} if getattr(result, "read_engine", None) else {}),
        }
        prior_bindings = [
            b for b in (state.get("stage_bindings") or [])
            if int(b.get("step_index", -1)) < prev_step_index
        ]
        if stage_entry := _stage_binding_entry(step, prev_step_index, new_sets, state["current_sql"]):
            updates["stage_bindings"] = [*prior_bindings, stage_entry]
        return {
            **updates,
            "step_sql": state["step_sql"] + state["current_sql"],
            "sql_batches": state["sql_batches"] + [state["current_sql"]],
            "actual_engine_sql": prior_engine_sql + new_engine_sql,
            "sandbox_effects": state["sandbox_effects"] + result.effects,
            "warnings": state["warnings"] + result.warnings,
            "risk": "read",
        }

    backend = get_backend(state.get("backend", "sqlite"))
    readonly_mode = bool(state.get("read_only_direct")) and backend.dialect == "sqlite"
    context = PreviewContext(
        state["schema"], state["sandbox_path"], state["source_fingerprint"],
        state["risk"], expected_insert_count=step.get("expected_insert_count"),
        readonly_mode=readonly_mode,
    )
    started = monotonic()
    preparation = {}
    try:
        indexed = None
        if state.get("deferred_delete_preview"):
            indexed = preview_indexed_delete(database_path(state["target_db"]), state["current_sql"],
                                             cancel_event=cancel_ev, deadline_mono=dl_mono)
            if indexed is None:
                context = backend.prepare(state["target_db"], creating=False,
                                          cancel_event=cancel_ev, deadline_mono=dl_mono)
                preparation = {"sandbox_path": context.path, "source_fingerprint": context.source_fingerprint,
                               "deferred_delete_preview": False}
        if indexed is not None:
            result, token = indexed
            preparation["source_fingerprint"] = token
            schema = context.schema
        else:
            preview = read_query if readonly_mode else call_with_cancel_and_deadline
            result, schema = preview(
                backend.preview, state["current_sql"], state["target_db"], context=context,
                prior_batches=state["sql_batches"], insert_budget=config.MAX_SAMPLE_ROWS - state["inserted"],
                cancel_event=cancel_ev, deadline_mono=dl_mono,
            )
    except (BackendError, OSError, SQLiteError) as exc:
        add_timing(telemetry, "sql_exec_ms", (monotonic() - started) * 1000.0)
        cancelled = is_cancelled(state)
        reason = "cancelled" if cancelled else ("budget_deadline" if deadline_exhausted(telemetry) else "execution_error")
        return {**preparation, "status": "failed", "stop_reason": reason,
                "execution_status": "cancelled" if cancelled else "execution_failed",
                "last_error": str(exc), "telemetry": telemetry}
    updates.update(preparation)
    add_timing(telemetry, "sql_exec_ms", (monotonic() - started) * 1000.0)
    add_counter(telemetry, "data_statements", len(state["current_sql"]))
    if not result.ok:
        if is_cancelled(state):
            return {**preparation, "status": "failed", "stop_reason": "cancelled", "execution_status": "cancelled",
                    "last_error": "Turn cancelled by user.", "telemetry": telemetry}
        if deadline_exhausted(telemetry):
            return {**preparation, "status": "failed", "stop_reason": "budget_deadline", "execution_status": "execution_failed",
                    "last_error": result.error or "The query reached its execution time limit.", "telemetry": telemetry}
        if route_reason := getattr(result, 'route_reason', None):
            retryable = route_reason in {
                "olap_bind_failed", "olap_division_unknown_affinity", "sqlite_collation_or_glob", "parse_error",
            } or str(route_reason).startswith(("sqlite_fn_", "duckdb_err_"))
            if retryable:
                hint = (
                    f"{result.error} Rewrite using DuckDB-compatible analytical SQL: list every non-aggregated "
                    "SELECT/HAVING/ORDER column in GROUP BY (or aggregate/join after grouping), cast integer division "
                    "numerators explicitly (e.g. CAST(x AS REAL) or * 100.0) for real ratios, use IS NOT NULL rather than "
                    "comparing numeric columns to '', use SUBSTR(col, 1, 4)/SUBSTR(col, 1, 7) or CAST/EXTRACT instead "
                    "of SQLite strftime(), and avoid SQLite-only functions, GLOB, or mixed-case LIKE patterns."
                )
                retried = retry_sql(state, hint)
                if not retried.get("failure_outcome"):
                    retried.update(build_failure_updates(state, stage="sandbox_run", error=hint, stop_reason=route_reason))
                if retried.get("status") == "failed":
                    retried["stop_reason"] = route_reason
                return {**preparation, **retried, "telemetry": telemetry}
            return {**preparation, 'status': 'failed', 'stop_reason': route_reason,
                    'execution_status': 'execution_failed', 'last_error': result.error,
                    **build_failure_updates(state, stage="sandbox_run", error=result.error, stop_reason=route_reason),
                    'telemetry': telemetry}
        retried = retry_sql(state, result.error)
        if not retried.get("failure_outcome"):
            retried.update(build_failure_updates(state, stage="sandbox_run", error=result.error))
        return {**preparation, **retried, "telemetry": telemetry}
    risk = max_risk(state["risk"], result.risk)
    new_engine_sql = list(getattr(result, "actual_engine_sql", None) or state["current_sql"])
    record_boundary_event(
        telemetry,
        stage="sandbox_run",
        state=state,
        sql_phase="engine_executed",
        sql=new_engine_sql,
        evidence_code="ok",
    )
    if backend.dialect == "postgres" or readonly_mode:
        new_sets = _result_sets_from(result, state["current_sql"], step, len(prior_result_sets))
        updates["read_preview"] = (
            {
                "columns": result.columns,
                "rows": result.rows,
                "truncated": result.truncated,
                "all_previews": getattr(result, "all_previews", []),
                "result_sets": prior_result_sets + new_sets,
                **({"engine": getattr(result, "read_engine", None)} if getattr(result, "read_engine", None) else {}),
            }
            if risk == "read"
            else None
        )
        if risk == "read":
            prior_bindings = [
                b for b in (state.get("stage_bindings") or [])
                if int(b.get("step_index", -1)) < prev_step_index
            ]
            if stage_entry := _stage_binding_entry(step, prev_step_index, new_sets, state["current_sql"]):
                updates["stage_bindings"] = [*prior_bindings, stage_entry]
    return {
        **updates, "schema": schema, "step_sql": state["step_sql"] + state["current_sql"],
        "sql_batches": state["sql_batches"] + [state["current_sql"]],
        "actual_engine_sql": prior_engine_sql + new_engine_sql,
        "inserted": state["inserted"] + result.inserted,
        "sandbox_effects": state["sandbox_effects"] + result.effects,
        "warnings": state["warnings"] + result.warnings, "risk": risk,
    }
