from sqlglot import exp

import config
from agent.evidence import verify_sql_evidence
from agent.failures import build_failure_updates, detect_grouped_threshold_violation, merge_rejected_sql
from agent.grounding import grounding_text
from agent.intent_ir import validate_sql_against_contract
from agent.join_support import (
    has_sqlite_unsupported_join,
    rewrite_sqlite_joins,
    unrequested_cartesian_join_error,
)
from agent.nodes.planner import scoped_schema
from agent.sql_constraints import (
    FanoutStop, FilterMismatch,
    interval_requirement, normalize_grouped_total_heading, normalize_percentage_sql, normalize_positive_total_heading,
    normalize_scalar_count_heading,
)
from agent.telemetry import ensure_telemetry, remaining_deadline_sec, is_cancelled, record_boundary_event
from db.backends import get_backend
from safety.guardians import validate_federated_sql
from safety.sql_guard import DDL, WRITES, check, target_of


def branch_claim(state):
    return next((item for item in reversed(state.get("evidence_ledger") or [])
                 if item.get("source") == "branch_repair"), None)


def branch_stop(state, error, reason="execution_error"):
    claim = branch_claim(state)
    msg = f"{claim['finding']} Repair: {error}" if claim else str(error)
    return {
        "status": "failed",
        "stop_reason": reason,
        "execution_status": "execution_failed",
        "last_error": msg,
        **build_failure_updates(state, stage="static_check", error=msg, stop_reason=reason, checker_verdict="rejected"),
    }


def _classified_code(error: str | None) -> str:
    msg = str(error or "")
    low = msg.lower()
    if isinstance(error, FanoutStop) or "fanout" in low:
        return "fanout_stop"
    if "evidence gate" in low or "wrong-entity" in low:
        return "evidence_gate"
    if "guard" in low or "read-only" in low or "write actions" in low:
        return "safety_guard"
    return "static_validation"


def retry_sql(state, error, telemetry=None):
    rejected = merge_rejected_sql(state)
    if telemetry is not None:
        record_boundary_event(
            telemetry,
            stage="static_check",
            state=state,
            sql_phase="rejected",
            sql=state.get("current_sql"),
            evidence_code=_classified_code(error),
        )
    attempts = state["attempts"] + 1
    msg = str(error or "")
    repeated_claim = bool(branch_claim(state)) and (
        state.get("last_error") == msg or attempts >= config.MAX_SQL_ATTEMPTS
    )
    if repeated_claim:
        return branch_stop(state, error)
    if attempts >= config.MAX_SQL_ATTEMPTS:
        description = state["plan"][state["step_index"]]["description"]
        full_err = f"Step {state['step_index'] + 1} ({description}): {msg}"
        out = {
            "attempts": attempts,
            "last_error": full_err,
            "status": "failed",
            "stop_reason": "execution_error",
            "execution_status": "execution_failed",
            **build_failure_updates(state, stage="static_check", error=full_err, stop_reason="execution_error", checker_verdict="rejected"),
        }
        if telemetry is not None:
            out["telemetry"] = telemetry
        return out
    out = {
        "attempts": attempts,
        "last_error": msg,
        "rejected_sql": rejected,
        **build_failure_updates(state, stage="static_check", error=msg, checker_verdict="repair_requested", repairable=True),
    }
    if isinstance(error, FilterMismatch):
        out["failure_outcome"]["filter_mismatch"] = error.binding
    if violation := detect_grouped_threshold_violation(state, msg):
        out["failure_outcome"]["violation"] = violation
    from agent.decision_trace import SqlProofInputV1, append_event, trace_mode
    step_obj = (state.get("plan") or [{}])[state.get("step_index") or 0] if (state.get("plan") or []) else {}
    sql_list = list(state.get("current_sql") or [])
    sp_input = None
    if trace_mode() == "private" and sql_list:
        sp_input = SqlProofInputV1(
            proof_kind="contract_sql",
            sql=str(sql_list[-1]),
            dialect=str(state.get("backend") or "sqlite"),
            contract=dict(state["read_contract"]) if isinstance(state.get("read_contract"), dict) else None,
            step=dict(step_obj) if isinstance(step_obj, dict) else None,
            db_schema=dict(state.get("live_schema") or state.get("schema") or {}),
            target_db=state.get("target_db"),
            source_fingerprint=state.get("source_fingerprint"),
        ).model_dump(mode="python")
    trace_upd = append_event(
        state,
        "sql_proof",
        action="reject",
        kind="decision",
        reason=_classified_code(error),
        sql_phase="rejected",
        sql=sql_list,
        rules=[{"id": _classified_code(error), "path": "/sql", "verdict": "conflict"}],
        diff_paths=["/sql"],
        inputs=sp_input,
        outputs={"action": "reject", "error_code": _classified_code(error), "attempt": attempts},
    )
    if trace_upd:
        out.update(trace_upd)
    if telemetry is not None:
        out["telemetry"] = telemetry
    return out


def statement_writes(expression, dialect):
    if not isinstance(expression, (*WRITES, *DDL)):
        return set()
    target = target_of(expression)
    name = target.name
    if dialect == "sqlite" or not target.this.args.get("quoted"):
        name = name.lower()
    operation = expression.key.upper()
    if isinstance(expression, DDL):
        operation += " " + expression.args["kind"]
    writes = {(operation, name)}
    if isinstance(expression, exp.Insert):
        conflict = expression.args.get("conflict")
        if conflict and conflict.text("action").upper() == "DO UPDATE":
            writes.add(("UPDATE", name))
    if expression.args.get("alternative") == "REPLACE":
        writes.add(("DELETE", name))
    return writes


def has_coupled_comparisons(query):
    """Detect two value-to-value inequalities combined in one filter, excluding JOIN conditions."""
    for clause in query.find_all(exp.Where, exp.Having):
        for conjunction in clause.this.flatten() if isinstance(clause.this, exp.Or) else [clause.this]:
            if not isinstance(conjunction, exp.And):
                continue
            comparisons = [term for term in conjunction.flatten()
                           if isinstance(term, (exp.GT, exp.GTE, exp.LT, exp.LTE))
                           and term.this.find(exp.Column) and term.expression.find(exp.Column)]
            if len(comparisons) >= 2:
                return True
    return False


def static_check(state):
    telemetry = ensure_telemetry(state)
    used_stmts = int(telemetry["counters"].get("data_statements", 0))
    if used_stmts + len(state["current_sql"]) > config.MAX_DATA_STATEMENTS_PER_TURN:
        msg = f"Exceeded the per-turn limit of {config.MAX_DATA_STATEMENTS_PER_TURN} SQL statements."
        return {
            "status": "failed",
            "stop_reason": "budget_statements",
            "execution_status": "execution_failed",
            "last_error": msg,
            **build_failure_updates(state, stage="static_check", error=msg, stop_reason="budget_statements"),
            "telemetry": telemetry,
        }
    if state.get("federated_dbs"):
        schemas_by_db = {db: {} for db in state["federated_dbs"]}
        federated_schema = state.get("federated_schema") or state["schema"]
        for fq_name, meta in federated_schema.items():
            if "." in fq_name:
                db_name, tbl_name = fq_name.split(".", 1)
                schemas_by_db.setdefault(db_name, {})[tbl_name] = meta
        fed_result = validate_federated_sql(state["current_sql"], schemas_by_db)
        if not fed_result.ok:
            return retry_sql(state, fed_result.error, telemetry)
        if state["intent"] == "data_question" and len(fed_result.expressions) != 1:
            return retry_sql(state, "Provide a single SELECT statement covering the read request.", telemetry)
        if state["intent"] == "data_question":
            if cart_err := unrequested_cartesian_join_error(fed_result.expressions, federated_schema, grounding_text(state)):
                return retry_sql(state, cart_err, telemetry)
        ok, error = verify_sql_evidence(fed_result.expressions, federated_schema, state)
        if not ok:
            return retry_sql(state, error, telemetry)
        record_boundary_event(telemetry, stage="static_check", state=state, sql_phase="validated",
                              sql=state["current_sql"], evidence_code="ok")
        return {"last_error": None, "failure_outcome": None, "telemetry": telemetry}
    backend = get_backend(state.get("backend", "sqlite"))
    if backend.dialect == "postgres":
        _, schema = state["target_db"].split(":", 1)
        result = check(state["current_sql"], state["schema"], dialect="postgres", target_schema=schema)
    else:
        result = check(state["current_sql"], state["schema"])
    if not result.ok:
        return retry_sql(state, result.error, telemetry)
    if state["intent"] == "data_question" and result.risk != "read":
        return retry_sql(state, "Use read-only SQL for this data question.", telemetry)
    step = state["plan"][state["step_index"]]
    if state["intent"] == "data_question" and not step.get("write_actions") and len(result.expressions) != 1:
        return retry_sql(state, "Provide a single SELECT statement covering the read request.", telemetry)
    expected = set()
    for action in step.get("write_actions", []):
        name = action["object_name"]
        expected.add((action["operation"], name.lower() if backend.dialect == "sqlite" else name))
    actual = {action for expression in result.expressions for action in statement_writes(expression, backend.dialect)}
    if actual != expected:
        actions = ", ".join(f"{operation} on {name}" for operation, name in sorted(expected))
        return retry_sql(state, f"Match the planned write actions: {actions or 'none (read-only step)'}.", telemetry)

    visible_schema, _ = scoped_schema(state, state["schema"])
    if probe_meta := step.get("inspection_job"):
        from agent.verification.inspection import verify_inspection_sql

        expected_tables = (
            (probe_meta["left_table"], probe_meta["right_table"])
            if probe_meta.get("right_table")
            else (probe_meta["left_table"],)
        )
        ok_p, err_p = verify_inspection_sql(
            state["current_sql"][0],
            state["schema"],
            expected_tables=expected_tables,
            job_kind=probe_meta["kind"],
            key_pairs=[tuple(p) for p in probe_meta["key_pairs"]] if probe_meta.get("key_pairs") else None,
            dialect=backend.dialect,
        )
        if not ok_p:
            msg = f"Inspection verification failed: {err_p}"
            record_boundary_event(telemetry, stage="static_check", state=state, sql_phase="rejected",
                                  sql=state["current_sql"], evidence_code="inspection_verify_failed")
            return {
                "status": "failed",
                "stop_reason": "execution_error",
                "execution_status": "cannot_answer",
                "last_error": msg,
                "cannot_do_reason": msg,
                **build_failure_updates(state, stage="static_check", error=msg, stop_reason="execution_error", checker_verdict="rejected"),
                "telemetry": telemetry,
            }
        record_boundary_event(telemetry, stage="static_check", state=state, sql_phase="validated",
                              sql=state["current_sql"], evidence_code="inspection_ok")
        return {"last_error": None, "failure_outcome": None, "telemetry": telemetry}
    if step.get("fast_count"):
        if len(result.expressions) != 1 or any(result.expressions[0].find_all(exp.Join)):
            return retry_sql(state, "Fast-path single-table count must use one single-table statement without joins.", telemetry)
    normalized = None
    if (backend.dialect == "sqlite" and state["intent"] == "data_question" and len(state["plan"]) == 1
            and len(result.expressions) == 1):
        normalized = normalize_percentage_sql(result.expressions[0], visible_schema, state["user_request"],
                                               state.get("clarifications") or ())
        if not normalized and not state.get('prior_run') and not step.get('verified_read_sql'):
            request = grounding_text(state)
            normalized = (normalize_scalar_count_heading(result.expressions[0], visible_schema, request)
                          or normalize_positive_total_heading(result.expressions[0], visible_schema, request)
                          or normalize_grouped_total_heading(result.expressions[0], visible_schema, request))
        if normalized:
            result = check([normalized], state["schema"])
            if not result.ok:
                return retry_sql(state, result.error, telemetry)
    claim, witness = branch_claim(state), {}
    local = backend.dialect == "sqlite" and len(state["plan"]) == 1 and not state.get("subrequests")
    ok_ev, err_ev = verify_sql_evidence(result.expressions, visible_schema, state,
                                        witness=witness if local else None, repair=claim)
    if not ok_ev and witness and not claim:
        edges_map = witness.get("edges") or {}
        single_hop_siblings = bool(edges_map) and all(len(path) == 1 for path in edges_map.values())
        assoc_preagg = witness.get("code") == "unknown_path" and "pre-aggregate" in str(err_ev or "").lower()
        if not witness.get("shape") and (single_hop_siblings or assoc_preagg) and state["attempts"] + 1 < config.MAX_SQL_ATTEMPTS and not step.get("fast_count") and not step.get("verified_read_sql"):
            return retry_sql(state, err_ev, telemetry)
        if not witness.get("shape") or state["attempts"] or step.get("fast_count") or step.get("verified_read_sql"):
            record_boundary_event(telemetry, stage="static_check", state=state, sql_phase="rejected",
                                  sql=state["current_sql"], evidence_code=witness.get("code") or _classified_code(err_ev))
            return {**branch_stop(state, err_ev), "telemetry": telemetry}
        # Static validation can add a bounded repair turn on any single-step local read.
        downstream = 500 + 2000 + 2000 + 750 - min(250, telemetry["deadline_sec"] * 50)
        remaining = (remaining_deadline_sec(state) or 0) * 1000
        if (is_cancelled(state) or remaining <= 2000 + downstream or config.MAX_SQL_ATTEMPTS < 2
                or state["model_calls"] + 2 > config.MAX_MODEL_CALLS):
            record_boundary_event(telemetry, stage="static_check", state=state, sql_phase="rejected",
                                  sql=state["current_sql"], evidence_code="budget_stop")
            return {**branch_stop(state, err_ev, "budget_deadline" if remaining <= 0 else "repair_budget"), "telemetry": telemetry}
        witness.update(source="branch_repair", phase="claimed", finding=err_ev, downstream_ms=downstream,
                       step_index=state["step_index"], plan_hash=state.get("plan_hash"), binding=step,
                       source_fingerprint=state.get("source_fingerprint"))
        return {**retry_sql(state, err_ev, telemetry), "evidence_ledger": [*(state.get("evidence_ledger") or []), witness]}
    if not ok_ev:
        return retry_sql(state, err_ev, telemetry)
    if state["intent"] == "data_question" and not step.get("verified_read_sql"):
        if cart_err := unrequested_cartesian_join_error(result.expressions, visible_schema, grounding_text(state)):
            return retry_sql(state, cart_err, telemetry)
    if backend.dialect == "sqlite" and not state.get("federated_dbs") and any(has_sqlite_unsupported_join(e) for e in result.expressions):
        rw_sqls = [rewrite_sqlite_joins(expr, visible_schema).sql(dialect="sqlite") for expr in result.expressions]
        rw_guard = check(rw_sqls, state["schema"])
        if not rw_guard.ok:
            return retry_sql(state, rw_guard.error, telemetry)
    if contract_errs := validate_sql_against_contract(
        state.get("read_contract"), result.expressions, visible_schema, step, state
    ):
        return retry_sql(state, contract_errs[0], telemetry)
    record_boundary_event(
        telemetry,
        stage="static_check",
        state=state,
        sql_phase="validated",
        sql=[normalized] if normalized else state["current_sql"],
        evidence_code="ok",
    )
    updates = {"last_error": None, "failure_outcome": None, "telemetry": telemetry}
    if (backend.dialect == "sqlite" and state["intent"] == "data_question" and len(state["plan"]) == 1
            and not step.get("read_requirements") and not step.get("verified_read_sql")
            and len(result.expressions) == 1):
        requirement = interval_requirement(state['user_request'], visible_schema)
        if not requirement and has_coupled_comparisons(result.expressions[0]):
            requirement = {"quote": state["user_request"], "columns": [],
                           "rule": "Check that the combined comparisons, their directions, population, measures and "
                                   "operand definitions answer the complete request and its clarifications."}
        if requirement:
            updates['plan'] = [{**step, 'read_requirements': [requirement]}]
    if normalized:
        updates["current_sql"] = [normalized]
    return updates
