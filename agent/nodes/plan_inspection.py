"""Compile verified deterministic inspection jobs into ordinary read-only plan steps.

Never executes SQL itself; hands the compiled SQL into the standard protected pipeline:
  prepare_sandbox -> generate_sql (0 LLM via verified_read_sql) -> static_check ->
  sandbox_run (data_statements += 1) -> risk_gate (guardian_report) -> execute_real -> respond
"""

from __future__ import annotations

from agent.telemetry import ensure_telemetry
from db.join_probes import (
    ProbeError,
    compile_cross_count_sql,
    compile_grain_example_sql,
    compile_join_histogram_sql,
)


def plan_inspection(state):
    telemetry = ensure_telemetry(state)
    decision = state.get("route_decision") or {}
    job = decision.get("job") or {}
    schema = state.get("live_schema") or state.get("schema") or {}
    backend = state.get("backend", "sqlite")
    if backend != "sqlite":
        msg = "Deterministic join-profile inspection is currently enabled for SQLite only."
        return {"status": "failed", "stop_reason": "unsupported_action", "execution_status": "cannot_answer",
                "last_error": msg, "cannot_do_reason": msg, "telemetry": telemetry}

    kind = job.get("kind")
    left = job.get("left_table")
    right = job.get("right_table")

    try:
        if kind == "join_profile":
            if not left or not right:
                raise ProbeError("Two tables are required for a join row-count profile.")
            jtype = job.get("join_type") or "left"
            compare_all = bool(job.get("compare_all_joins"))
            if jtype == "cross" and not compare_all:
                sql_text = compile_cross_count_sql(left, right, schema, dialect="sqlite")
                verify_kind = "cross_count"
                key_pairs = []
            else:
                key_pairs = [tuple(p) for p in (job.get("key_pairs") or [])]
                sql_text = compile_join_histogram_sql(left, right, key_pairs, schema, dialect="sqlite")
                verify_kind = "join_profile"
            desc = f"Measure {jtype.upper()} JOIN count and multiplicity between {left} and {right}"
            probe_meta = {
                "kind": verify_kind,
                "job_kind": "join_profile",
                "left_table": left,
                "right_table": right,
                "join_type": jtype,
                "compare_all_joins": compare_all,
                "key_pairs": key_pairs,
            }
        elif kind == "grain_example":
            key_cols = list(job.get("key_columns") or [])
            val_col = job.get("value_column") or ""
            gmode = job.get("grain_mode") or "example"
            sql_text = compile_grain_example_sql(left, key_cols, val_col, schema, mode=gmode, dialect="sqlite")
            desc = f"Inspect grain of {left}.{val_col} by {', '.join(key_cols)}"
            probe_meta = {
                "kind": "grain_example",
                "job_kind": "grain_example",
                "left_table": left,
                "key_columns": key_cols,
                "value_column": val_col,
                "grain_mode": gmode,
            }
        else:
            raise ProbeError(f"Unsupported inspection job kind: {kind}")
    except ProbeError as exc:
        msg = str(exc)
        return {
            "status": "failed",
            "stop_reason": "execution_error",
            "execution_status": "cannot_answer",
            "last_error": msg,
            "cannot_do_reason": msg,
            "telemetry": telemetry,
        }

    step = {
        "id": 1,
        "kind": "sql",
        "description": desc,
        "write_actions": [],
        "verified_read_sql": sql_text,
        "inspection_job": probe_meta,
    }
    return {
        "plan": [step],
        "step_index": 0,
        "questions": [],
        "last_error": None,
        "telemetry": telemetry,
    }
