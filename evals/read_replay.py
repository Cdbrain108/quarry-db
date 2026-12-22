"""Sanitized replay and boundary-diff diagnostics for Quarry DB read execution (Phase 0)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from sqlglot import parse_one

from agent.evidence import split_subrequests, verify_sql_evidence
from agent.graph import build_graph, pending_interrupt, thread_config
from agent.state import new_turn_state


@dataclass(frozen=True)
class ReplayOutcome:
    """Normalized classification of a replayed turn or SQL check without exposing secrets or raw rows."""

    case_id: str
    category: str
    status: str
    execution_status: str
    stop_reason: str
    target_entity: str | None = None
    subrequests: tuple[str, ...] = ()
    hitl_rounds: int = 0
    contract_digest: str | None = None
    plan_digest: str | None = None
    sql_digest: str | None = None
    boundary_events: tuple[dict[str, Any], ...] = ()
    failure_detail: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def classify_replay_outcome(
    state: dict[str, Any],
    *,
    expected_abstain: bool = False,
    oracle_matched: bool | None = None,
) -> str:
    """Classify turn outcome into deterministic diagnostic buckets (never treats failures as passes)."""
    status = str(state.get("status") or "")
    exec_status = str(state.get("execution_status") or "")
    stop_reason = str(state.get("stop_reason") or "")
    if exec_status == "cannot_answer" or stop_reason == "insufficient_evidence":
        return "correct_abstention" if expected_abstain else "false_abstention"
    if stop_reason in {"model_error", "rate_limit", "route_unavailable"}:
        return "transport_failure"
    if stop_reason in {"budget_deadline", "budget_statements", "repair_budget"}:
        return "budget_exhausted"
    if stop_reason == "validation_error":
        return "invalid_plan"
    if exec_status == "partial_success":
        return "incomplete_result"
    if status != "done":
        return "execution_failed"
    if expected_abstain:
        return "wrong_answer"
    if oracle_matched is False:
        return "wrong_answer"
    return "completed"


def _digest_list(values: list[str] | None) -> str | None:
    items = [" ".join(str(v or "").split()) for v in (values or []) if str(v or "").strip()]
    if not items:
        return None
    return hashlib.sha256(";\n".join(items).encode("utf-8")).hexdigest()[:12]


def run_graph_replay(
    *,
    case_id: str,
    user_request: str,
    target_db: str,
    llm: Any = None,
    checkpointer: Any = None,
    thread_id: str | None = None,
    scripted_replies: list[str] | None = None,
    expected_abstain: bool = False,
    oracle_checker: Any = None,
    turn_deadline_sec: float = 30.0,
) -> ReplayOutcome:
    """Execute one scripted/offline turn through build_graph() and return a sanitized ReplayOutcome."""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command

    cp = checkpointer or InMemorySaver()
    graph = build_graph(cp, llm=llm)
    cfg = thread_config(thread_id or f"replay-{case_id}")
    state_in = new_turn_state(user_request, target_db, turn_deadline_sec=turn_deadline_sec)
    out = graph.invoke(state_in, cfg)
    replies = list(scripted_replies or [])
    hitl = 0
    while hitl < 5:
        intr = pending_interrupt(graph.get_state(cfg))
        if not intr:
            break
        hitl += 1
        reply = replies.pop(0) if replies else "1"
        out = graph.invoke(Command(resume=reply), cfg)
    vals = graph.get_state(cfg).values or out
    rows = ((vals.get("results") or {}).get("rows") or [])
    oracle_ok = oracle_checker(rows, vals) if oracle_checker is not None else None
    telemetry = vals.get("telemetry") or {}
    events = tuple(dict(e) for e in (telemetry.get("boundary_events") or ()))
    contract = vals.get("read_contract") or {}
    plan = vals.get("plan") or []
    step_entity = plan[0].get("target_entity") if plan and isinstance(plan[0], dict) else None
    category = classify_replay_outcome(vals, expected_abstain=expected_abstain, oracle_matched=oracle_ok)
    return ReplayOutcome(
        case_id=case_id,
        category=category,
        status=str(vals.get("status") or ""),
        execution_status=str(vals.get("execution_status") or ""),
        stop_reason=str(vals.get("stop_reason") or ""),
        target_entity=vals.get("requested_entity") or step_entity,
        subrequests=tuple(vals.get("subrequests") or split_subrequests(user_request)),
        hitl_rounds=hitl,
        contract_digest=contract.get("contract_hash"),
        plan_digest=vals.get("plan_hash"),
        sql_digest=_digest_list(vals.get("actual_engine_sql") or vals.get("step_sql")),
        boundary_events=events,
        failure_detail=None if category in {"completed", "correct_abstention"} else (
            vals.get("cannot_do_reason") or vals.get("last_error") or vals.get("stop_reason")
        ),
    )


def diff_replay_outcomes(clean: ReplayOutcome, reused: ReplayOutcome) -> list[str]:
    """Return the first boundary divergences between two replay executions (no secrets/rows)."""
    diffs: list[str] = []
    for attr in (
        "category",
        "status",
        "execution_status",
        "stop_reason",
        "target_entity",
        "subrequests",
        "hitl_rounds",
        "contract_digest",
        "plan_digest",
        "sql_digest",
    ):
        va, vb = getattr(clean, attr), getattr(reused, attr)
        if va != vb:
            diffs.append(f"{attr}: {va!r} != {vb!r}")
    if len(clean.boundary_events) != len(reused.boundary_events):
        diffs.append(f"boundary_count: {len(clean.boundary_events)} != {len(reused.boundary_events)}")
    for idx, (ea, eb) in enumerate(zip(clean.boundary_events, reused.boundary_events)):
        changed = {
            k: (ea.get(k), eb.get(k))
            for k in ("stage", "part", "attempt", "target_entity", "sql_phase", "sql_digest", "evidence_code")
            if ea.get(k) != eb.get(k)
        }
        if changed:
            diffs.append(f"boundary[{idx}]@{ea.get('stage')}: {json.dumps(changed, sort_keys=True)}")
            break
    return diffs


def check_sql_evidence_matrix(
    schema: dict[str, Any],
    state: dict[str, Any],
    sql_cases: dict[str, str],
) -> dict[str, tuple[bool, str | None]]:
    """Run verify_sql_evidence across named SQL variants for deterministic Phase 0 checks."""
    return {
        label: verify_sql_evidence([parse_one(sql, read="sqlite")], schema, state)
        for label, sql in sql_cases.items()
    }
