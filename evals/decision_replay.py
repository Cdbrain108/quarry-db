"""Strict offline deterministic replay CLI for quarry.read.trace/1 fixtures.

Separates:
  - Envelope/digest validation (`--validate-only` -> status='validated_only')
  - Baseline parity replay (`--mode baseline`, recomputes authoritative legacy decisions)
  - Candidate policy replay (`--mode candidate`, identifies candidate_policy='intent_ir_v4')
  - Partial diagnostics (`--partial-diagnostic`, always ok=False — never certifies full trace)

Validates shared versioned input schemas (ReconcileInputV1, ShadowReconcileInputV1,
PlanCheckInputV1, SqlProofInputV1), skips informational telemetry entries, enforces
declared required route stage coverage, and denies network, DB, and HTTP access.
"""

from __future__ import annotations

import argparse
import json
import socket
import sqlite3
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

import sqlglot

from agent.contracts.bindings import GroundingFacts, bind_candidate
from agent.contracts.equivalence import compare as compare_v4
from agent.contracts.read import verify_plan_against_contract, verify_sql_against_contract
from agent.decision_trace import (
    PlanCheckInputV1,
    ReconcileInputV1,
    ShadowReconcileInputV1,
    SqlProofInputV1,
    TRACE_VERSION,
    digest_object,
    validate_trace_envelope,
)
from agent.verification.proofs import build_proof_context, prove_grouped_threshold

EvaluatorFn = Callable[[dict[str, Any]], dict[str, Any]]
CANDIDATE_POLICY_ID = "intent_ir_v4"


@contextmanager
def _forbid_side_effects():
    orig_create = socket.create_connection
    orig_connect = sqlite3.connect
    orig_urlopen = urllib.request.urlopen

    def _blocked_net(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Network access is forbidden during offline decision replay.")

    def _blocked_db(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Database/checkpoint access is forbidden during offline decision replay.")

    def _blocked_http(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Provider/HTTP access is forbidden during offline decision replay.")

    socket.create_connection = _blocked_net  # type: ignore[assignment]
    sqlite3.connect = _blocked_db  # type: ignore[assignment]
    urllib.request.urlopen = _blocked_http  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.create_connection = orig_create
        sqlite3.connect = orig_connect
        urllib.request.urlopen = orig_urlopen


def _eval_reconcile_legacy(saved_input: dict[str, Any]) -> dict[str, Any]:
    """Recompute the authoritative legacy reconcile_deterministic decision from frozen ReconcileInputV1."""
    from unittest.mock import patch
    import config
    from agent.nodes.reconcile import reconcile_deterministic

    inp = ReconcileInputV1.model_validate(saved_input)
    state = {
        "user_request": inp.request,
        "original_request": inp.request,
        "intent": inp.intent,
        "backend": inp.backend,
        "target_db": inp.target_db,
        "source_fingerprint": inp.source_fingerprint,
        "prior_run": inp.prior_run,
        "clarifications": list(inp.clarifications),
        "required_outputs": list(inp.required_outputs),
        "resolved_filters": list(inp.resolved_filters),
        "subrequest_results": list(inp.subrequest_results),
        "clarify_rounds": inp.clarify_rounds,
    }
    gkeys = {k: set(v) for k, v in inp.group_keys.items()}
    with patch.object(config, "NEW_FLOW", inp.new_flow):
        rec = reconcile_deterministic(
            inp.reader_a,
            inp.reader_b,
            inp.db_schema,
            glossary=inp.glossary,
            group_keys=gkeys,
            state=state,
        )
    action = "continue" if rec.decision == "continue" else ("clarify" if rec.decision == "ask_user" else "abstain")
    rules = [
        {"id": f"legacy.diff.{d.field}", "path": f"/{d.field}", "verdict": "conflict"}
        for d in (rec.differences or ())
    ]
    diff_paths = [f"/{d.field}" for d in (rec.differences or ())]
    return {
        "action": action,
        "reason": None,
        "rules": rules,
        "diff_paths": diff_paths,
        "sql_phase": None,
    }


def _eval_reconcile_v4_shadow(saved_input: dict[str, Any]) -> dict[str, Any]:
    """Recompute pure IntentIR v4 shadow comparison strictly from frozen ShadowReconcileInputV1."""
    inp = ShadowReconcileInputV1.model_validate(saved_input)
    cand_a = bind_candidate(inp.reader_a, role="A") if inp.reader_a is not None else None
    cand_b = bind_candidate(inp.reader_b, role="B") if inp.reader_b is not None else None
    facts = GroundingFacts(**inp.facts)
    res = compare_v4(cand_a, cand_b, facts)
    rules = [{"id": r["id"], "path": r["path"], "verdict": r["verdict"]} for r in res.rules]
    for d in res.diffs:
        rules.append({"id": d.rule_id, "path": d.path, "verdict": "conflict"})
    return {
        "action": "clarify" if res.action == "clarify" else ("abstain" if res.action == "abstain" else "continue"),
        "reason": res.diffs[0].rule_id if res.diffs else None,
        "rules": rules,
        "diff_paths": [d.path for d in res.diffs],
        "sql_phase": None,
    }


def _eval_reconcile_candidate_v4(saved_input: dict[str, Any]) -> dict[str, Any]:
    """Candidate policy evaluator (intent_ir_v4) evaluating a frozen ReconcileInputV1."""
    from agent.contracts.equivalence import requests_full_population
    from agent.evidence import resolve_table_name
    from agent.nodes.reconcile import _is_peer_order_unique
    from agent.sql_constraints import table_name_forms

    inp = ReconcileInputV1.model_validate(saved_input)
    cand_a = bind_candidate(inp.reader_a, role="A") if inp.reader_a is not None else None
    cand_b = bind_candidate(inp.reader_b, role="B") if inp.reader_b is not None else None
    ent_name = resolve_table_name((inp.reader_a or inp.reader_b or {}).get("entity"), inp.db_schema) if (inp.reader_a or inp.reader_b) else None
    ent_forms = table_name_forms(ent_name) if ent_name else set()
    gkeys = {k: set(v) for k, v in inp.group_keys.items()}
    approved_maps: dict[str, dict[str, str]] = {}
    for entry in inp.glossary or ():
        if isinstance(entry, dict) and entry.get("column") and isinstance(entry.get("value_map"), dict):
            approved_maps[str(entry["column"]).casefold()] = {str(k).casefold(): str(v) for k, v in entry["value_map"].items()}
    facts = GroundingFacts(
        request_full_population=bool(ent_forms and requests_full_population(inp.request, ent_forms)),
        peer_key_unique=_is_peer_order_unique(inp.reader_a, inp.reader_b, ent_name, gkeys),
        approved_value_mappings=approved_maps,
    )
    res = compare_v4(cand_a, cand_b, facts)
    rules = [{"id": r["id"], "path": r["path"], "verdict": r["verdict"]} for r in res.rules]
    for d in res.diffs:
        rules.append({"id": d.rule_id, "path": d.path, "verdict": "conflict"})
    return {
        "action": "clarify" if res.action == "clarify" else ("abstain" if res.action == "abstain" else "continue"),
        "reason": res.diffs[0].rule_id if res.diffs else None,
        "rules": rules,
        "diff_paths": [d.path for d in res.diffs],
        "sql_phase": None,
    }


def _eval_plan_check(saved_input: dict[str, Any]) -> dict[str, Any]:
    """Recompute contract plan check strictly from frozen PlanCheckInputV1."""
    inp = PlanCheckInputV1.model_validate(saved_input)
    errs = verify_plan_against_contract(
        inp.contract,
        inp.plan,
        require_entity=inp.require_entity,
        schema=inp.db_schema,
        state={"backend": inp.backend, "target_db": inp.target_db, "source_fingerprint": inp.source_fingerprint},
    )
    return {
        "action": "reject" if errs else "validated",
        "reason": "plan_contract_violation" if errs else None,
        "rules": [{"id": "contract.plan.v1", "path": "/plan", "verdict": "conflict" if errs else "proved"}],
        "diff_paths": ["/plan"] if errs else [],
        "sql_phase": None,
    }


def _eval_sql_proof(saved_input: dict[str, Any]) -> dict[str, Any]:
    """Recompute grouped_threshold proof OR contract_sql static verification from frozen SqlProofInputV1."""
    inp = SqlProofInputV1.model_validate(saved_input)
    sql = inp.sql.strip()
    if not sql:
        raise ValueError("sql_proof input missing non-empty 'sql'")
    expr = sqlglot.parse_one(sql, read=inp.dialect)
    if inp.proof_kind == "grouped_threshold":
        ctx = build_proof_context(expr)
        proof = prove_grouped_threshold(
            ctx,
            required_group_count=inp.required_group_count,
            expected_source=inp.expected_source,
            expected_groups=[(g[0], g[1]) for g in inp.expected_groups] if inp.expected_groups is not None else None,
            expected_predicates=inp.expected_predicates,
            expected_aggregates=inp.expected_aggregates,
            expected_having=inp.expected_having,
            expected_result_distinct=inp.expected_result_distinct,
        )
        return {
            "action": "validated" if proof.is_proved else "reject",
            "reason": None if proof.is_proved else proof.rule_id,
            "rules": [{"id": proof.rule_id, "path": "/sql", "verdict": "proved" if proof.is_proved else ("conflict" if proof.status == "disproved" else "unknown")}],
            "diff_paths": [] if proof.is_proved else ["/sql"],
            "sql_phase": "validated" if proof.is_proved else "rejected",
        }
    # contract_sql replay (runtime static_check rejection path)
    errs = verify_sql_against_contract(
        inp.contract,
        [expr],
        inp.db_schema,
        step=inp.step,
        state={"backend": inp.dialect, "target_db": inp.target_db, "source_fingerprint": inp.source_fingerprint},
    )
    return {
        "action": "reject" if errs else "validated",
        "reason": "static_validation" if errs else None,
        "rules": [{"id": "static_validation", "path": "/sql", "verdict": "conflict" if errs else "proved"}],
        "diff_paths": ["/sql"] if errs else [],
        "sql_phase": "rejected" if errs else "validated",
    }


BASELINE_EVALUATORS: dict[str, EvaluatorFn] = {
    "reconcile": _eval_reconcile_legacy,
    "reconcile_v4_shadow": _eval_reconcile_v4_shadow,
    "plan_check": _eval_plan_check,
    "sql_proof": _eval_sql_proof,
}

CANDIDATE_EVALUATORS: dict[str, EvaluatorFn] = {
    "reconcile": _eval_reconcile_candidate_v4,
    "reconcile_v4_shadow": _eval_reconcile_v4_shadow,
    "plan_check": _eval_plan_check,
    "sql_proof": _eval_sql_proof,
}

DEFAULT_EVALUATORS = BASELINE_EVALUATORS


def verify_object_digests(trace: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    objects = trace.get("objects")
    if not isinstance(objects, dict):
        return ["objects must be a JSON object mapping sha256 -> payload"]
    for key, payload in objects.items():
        actual_sha, _ = digest_object(payload)
        if actual_sha != key:
            errors.append(f"digest mismatch for object {str(key)[:12]} (computed {actual_sha[:12]})")
    for ev in trace.get("events") or []:
        for ref_val, label in ((ev.get("input_ref"), "input_ref"), ((ev.get("observed") or {}).get("output_ref"), "output_ref")):
            if ref_val is not None and ref_val not in objects:
                errors.append(f"event seq={ev.get('seq')} dangling {label} {str(ref_val)[:12]}")
    return errors


def validate_fixture(fixture: dict[str, Any]) -> dict[str, Any]:
    """Validate envelope schema and object digests ONLY (never certifies replay match)."""
    t0 = time.perf_counter()
    try:
        validated = validate_trace_envelope(fixture)
    except Exception as exc:
        return {
            "version": TRACE_VERSION,
            "ok": False,
            "status": "invalid_envelope",
            "errors": [str(exc)],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    raw = validated.model_dump(mode="python")
    errors = verify_object_digests(raw)
    decision_count = sum(1 for e in raw.get("events") or [] if e.get("kind") == "decision")
    return {
        "version": TRACE_VERSION,
        "ok": not errors,
        "status": "validated_only" if not errors else "digest_error",
        "complete": bool(raw["capture"].get("complete")),
        "event_count": len(raw.get("events") or []),
        "decision_count": decision_count,
        "errors": errors,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _compare_observed(expected_obs: dict[str, Any], actual_obs: dict[str, Any]) -> list[str]:
    diffs: list[str] = []
    if expected_obs.get("action") != actual_obs.get("action"):
        diffs.append(f"observed.action: expected={expected_obs.get('action')!r} != actual={actual_obs.get('action')!r}")
    if expected_obs.get("sql_phase") != actual_obs.get("sql_phase"):
        diffs.append(f"observed.sql_phase: expected={expected_obs.get('sql_phase')!r} != actual={actual_obs.get('sql_phase')!r}")
    e_rules = [(r.get("id"), r.get("path"), r.get("verdict")) for r in (expected_obs.get("rules") or [])]
    a_rules = [(r.get("id"), r.get("path"), r.get("verdict")) for r in (actual_obs.get("rules") or [])]
    if e_rules != a_rules:
        diffs.append(f"observed.rules: expected={e_rules!r} != actual={a_rules!r}")
    if list(expected_obs.get("diff_paths") or []) != list(actual_obs.get("diff_paths") or []):
        diffs.append(f"observed.diff_paths: expected={expected_obs.get('diff_paths')!r} != actual={actual_obs.get('diff_paths')!r}")
    return diffs


def replay_fixture(
    fixture: dict[str, Any],
    *,
    mode: str = "baseline",
    evaluators: dict[str, EvaluatorFn] | None = None,
    partial_diagnostic: bool = False,
) -> dict[str, Any]:
    """Deterministically recompute every decision event from frozen inputs and compare to recorded outcome.

    Informational telemetry events (kind='telemetry') are skipped and never counted as evaluated decisions.
    """
    t0 = time.perf_counter()
    policy = "legacy_baseline" if mode == "baseline" else CANDIDATE_POLICY_ID
    try:
        validated = validate_trace_envelope(fixture)
    except Exception as exc:
        return {
            "version": TRACE_VERSION, "mode": mode, "policy": policy, "ok": False, "complete": False,
            "status": "invalid_envelope", "evaluated_boundaries": 0, "evaluated_stages": [],
            "skipped_telemetry": 0, "errors": [str(exc)], "first_divergence": None,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    raw = validated.model_dump(mode="python")
    capture = raw["capture"]
    digest_errors = verify_object_digests(raw)
    if digest_errors:
        return {
            "version": TRACE_VERSION, "mode": mode, "policy": policy, "ok": False,
            "complete": bool(capture.get("complete")), "status": "digest_error",
            "evaluated_boundaries": 0, "evaluated_stages": [], "skipped_telemetry": 0,
            "errors": digest_errors, "first_divergence": None,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    if capture.get("mode") != "private":
        return {
            "version": TRACE_VERSION, "mode": mode, "policy": policy, "ok": False, "complete": False,
            "status": "summary_only_incomplete", "evaluated_boundaries": 0, "evaluated_stages": [],
            "skipped_telemetry": 0,
            "errors": ["Summary traces omit private inputs and cannot certify replay."],
            "first_divergence": None, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    events = raw.get("events") or []
    decisions = [e for e in events if e.get("kind") == "decision"]
    skipped_telemetry = len(events) - len(decisions)
    if not partial_diagnostic and (not decisions or not capture.get("complete")):
        return {
            "version": TRACE_VERSION, "mode": mode, "policy": policy, "ok": False, "complete": False,
            "status": "incomplete_fixture", "evaluated_boundaries": 0, "evaluated_stages": [],
            "skipped_telemetry": skipped_telemetry,
            "errors": ["Trace must contain replayable decisions and capture.complete=true."],
            "first_divergence": None, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    registry = evaluators if evaluators is not None else (
        BASELINE_EVALUATORS if mode == "baseline" else CANDIDATE_EVALUATORS
    )
    objects = raw.get("objects") or {}
    evaluated = 0
    evaluated_stages: list[str] = []
    first_divergence: dict[str, Any] | None = None
    errors: list[str] = []

    with _forbid_side_effects():
        for ev in decisions:
            stage = str(ev.get("stage") or "")
            in_ref = ev.get("input_ref")
            if in_ref is None:
                errors.append(f"decision seq={ev.get('seq')} stage={stage!r} missing input_ref")
                continue
            fn = registry.get(stage)
            if fn is None:
                errors.append(f"no deterministic evaluator registered for stage={stage!r}")
                continue
            saved_input = objects[in_ref]
            try:
                actual_obs = fn(saved_input)
            except Exception as exc:
                errors.append(f"evaluator_error stage={stage!r} seq={ev.get('seq')}: {type(exc).__name__}: {exc}")
                continue
            evaluated += 1
            evaluated_stages.append(stage)
            diffs = _compare_observed(ev.get("observed") or {}, actual_obs)
            if diffs and first_divergence is None:
                first_divergence = {"seq": ev["seq"], "part": ev["part"], "stage": stage, "diffs": diffs}
                if mode == "candidate" and not partial_diagnostic:
                    break

    required_stages = list(capture.get("required_stages") or ())
    missing_req = [s for s in required_stages if s not in evaluated_stages]
    if missing_req:
        errors.append("missing_required_stages:" + ",".join(missing_req))

    if partial_diagnostic:
        return {
            "version": TRACE_VERSION, "mode": mode, "policy": policy, "ok": False, "complete": False,
            "status": "partial_diagnostic", "evaluated_boundaries": evaluated,
            "evaluated_stages": evaluated_stages, "skipped_telemetry": skipped_telemetry,
            "errors": errors, "first_divergence": first_divergence,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if evaluated == 0:
        return {
            "version": TRACE_VERSION, "mode": mode, "policy": policy, "ok": False, "complete": False,
            "status": "zero_evaluations", "evaluated_boundaries": 0, "evaluated_stages": [],
            "skipped_telemetry": skipped_telemetry,
            "errors": errors or ["No decision boundaries were evaluated."],
            "first_divergence": None, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    if errors and first_divergence is None:
        return {
            "version": TRACE_VERSION, "mode": mode, "policy": policy, "ok": False, "complete": False,
            "status": "missing_evaluator_or_input", "evaluated_boundaries": evaluated,
            "evaluated_stages": evaluated_stages, "skipped_telemetry": skipped_telemetry,
            "errors": errors, "first_divergence": None,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    ok = first_divergence is None and not errors
    return {
        "version": TRACE_VERSION,
        "mode": mode,
        "policy": policy,
        "ok": ok,
        "complete": bool(capture.get("complete")) and not errors,
        "status": "matched" if ok else "diverged",
        "evaluated_boundaries": evaluated,
        "evaluated_stages": evaluated_stages,
        "skipped_telemetry": skipped_telemetry,
        "errors": errors,
        "first_divergence": first_divergence,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate or replay a quarry.read.trace/1 fixture offline.")
    parser.add_argument("fixture", type=Path, help="Path to saved trace JSON fixture.")
    parser.add_argument("--mode", choices=("baseline", "candidate"), default="baseline")
    parser.add_argument("--validate-only", action="store_true", help="Only verify envelope and SHA-256 digests.")
    parser.add_argument("--partial-diagnostic", action="store_true", help="Inspect partial fixture without certifying.")
    args = parser.parse_args(argv)
    try:
        payload = json.loads(args.fixture.read_text(encoding="utf-8"))
    except Exception as exc:
        print(json.dumps({"ok": False, "status": "malformed_json", "errors": [str(exc)]}, indent=2))
        return 1
    report = (
        validate_fixture(payload)
        if args.validate_only
        else replay_fixture(payload, mode=args.mode, partial_diagnostic=args.partial_diagnostic)
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
