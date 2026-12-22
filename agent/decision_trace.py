"""Versioned decision traces (quarry.read.trace/1) for deterministic offline replay.

Modes controlled by QUARRY_READ_TRACE:
  - off (default): zero persistence, zero extra work.
  - summary: allowlisted stage labels, rule IDs, counts, and durations only (no SQL,
    no raw values, no prompts, no credentials, no private object references).
  - private: full canonical SHA-256-addressed replay objects stored separately from
    checkpoints with strict TTL and size cap.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

import config

TRACE_VERSION = "quarry.read.trace/1"
MAX_SEGMENT_BYTES = 1024 * 1024  # 1 MiB hard cap per segment (never silently truncate)
DEFAULT_PRIVATE_TTL_SEC = 24 * 3600
MAX_STATE_EVENTS = 64

TraceMode = Literal["off", "summary", "private"]
TraceAction = Literal[
    "continue", "plan", "repair", "clarify", "abstain",
    "reject", "validated", "done", "failed", "cancelled",
]
RuleVerdict = Literal["proved", "conflict", "unknown", "applied", "skipped"]
SqlPhase = Literal["draft", "normalized", "rejected", "validated", "executed"]
AttemptKind = Literal["initial", "retry", "hedge", "fallback"]


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RuleOutcome(_Frozen):
    id: str
    path: str
    verdict: RuleVerdict
    evidence_refs: tuple[str, ...] = ()


class ObservedDecision(_Frozen):
    action: TraceAction
    reason: str | None = None
    rules: tuple[RuleOutcome, ...] = ()
    diff_paths: tuple[str, ...] = ()
    contract_hash: str | None = None
    output_ref: str | None = None
    sql_phase: SqlPhase | None = None
    sql_digest: str | None = None


class ReadEvent(_Frozen):
    seq: int
    part: int = 0
    revision: int = 0
    stage_id: str = "stage_1"
    stage: str
    kind: Literal["decision", "telemetry"] = "decision"
    attempt: int = 0
    input_ref: str | None = None
    observed: ObservedDecision
    elapsed_ms: int = 0
    remaining_ms: int = 0


# Shared versioned replay input schemas (used identically by capture AND replay evaluators)
class ReconcileInputV1(_Frozen):
    schema_version: Literal["reconcile.in/1"] = "reconcile.in/1"
    reader_a: dict[str, Any] | None = None
    reader_b: dict[str, Any] | None = None
    db_schema: dict[str, Any]
    glossary: list[dict[str, Any]] = Field(default_factory=list)
    group_keys: dict[str, list[str]] = Field(default_factory=dict)
    request: str
    intent: str = "data_question"
    backend: str = "sqlite"
    target_db: str | None = None
    source_fingerprint: str | None = None
    prior_run: dict[str, Any] | None = None
    clarifications: list[str] = Field(default_factory=list)
    required_outputs: list[str] = Field(default_factory=list)
    resolved_filters: list[dict[str, Any]] = Field(default_factory=list)
    subrequest_results: list[dict[str, Any]] = Field(default_factory=list)
    clarify_rounds: int = 0
    new_flow: bool = True


class ShadowReconcileInputV1(_Frozen):
    schema_version: Literal["reconcile_v4_shadow.in/1"] = "reconcile_v4_shadow.in/1"
    reader_a: dict[str, Any] | None = None
    reader_b: dict[str, Any] | None = None
    facts: dict[str, Any]


class PlanCheckInputV1(_Frozen):
    schema_version: Literal["plan_check.in/1"] = "plan_check.in/1"
    contract: dict[str, Any]
    plan: list[dict[str, Any]]
    db_schema: dict[str, Any]
    require_entity: bool = False
    backend: str = "sqlite"
    target_db: str | None = None
    source_fingerprint: str | None = None


class SqlProofInputV1(_Frozen):
    schema_version: Literal["sql_proof.in/1"] = "sql_proof.in/1"
    proof_kind: Literal["grouped_threshold", "contract_sql"] = "grouped_threshold"
    sql: str
    dialect: str = "sqlite"
    contract: dict[str, Any] | None = None
    step: dict[str, Any] | None = None
    db_schema: dict[str, Any] | None = None
    target_db: str | None = None
    source_fingerprint: str | None = None
    required_group_count: int = 1
    expected_source: str | None = None
    expected_groups: list[list[str]] | None = None
    expected_predicates: list[dict[str, Any]] | None = None
    expected_aggregates: list[dict[str, Any]] | None = None
    expected_having: list[dict[str, Any]] | None = None
    expected_result_distinct: bool = False


class ModelAttempt(_Frozen):
    seq: int
    part: int = 0
    stage: str
    role: str | None = None
    provider: str | None = None
    model: str | None = None
    kind: AttemptKind = "initial"
    outcome: str = "ok"
    elapsed_ms: int = 0


class TraceBuild(_Frozen):
    revision: str
    ruleset: str = "r1"
    sqlglot: str
    flow: int
    flags: dict[str, str] = Field(default_factory=dict)


class TraceCapture(_Frozen):
    mode: Literal["summary", "private"]
    complete: bool
    omissions: tuple[str, ...] = ()
    route_kind: str | None = None
    required_stages: tuple[str, ...] = ()


class TraceOutcome(_Frozen):
    action: TraceAction
    stop_reason: str | None = None
    execution_status: str | None = None
    actual_model_requests: int = 0
    active_ms: int = 0
    wall_ms: int = 0


class ReadDecisionTrace(_Frozen):
    version: Literal["quarry.read.trace/1"] = TRACE_VERSION
    turn_id: str
    segment: int
    build: TraceBuild
    capture: TraceCapture
    events: tuple[ReadEvent, ...] = ()
    objects: dict[str, Any] = Field(default_factory=dict)
    attempts: tuple[ModelAttempt, ...] = ()
    outcome: TraceOutcome


def trace_mode() -> TraceMode:
    raw = str(config.get_setting("QUARRY_READ_TRACE", "off") or "off").strip().lower()
    if raw in {"summary", "private"}:
        return raw  # type: ignore[return-value]
    return "off"


def _encode_value(value: Any) -> Any:
    """Lossless canonical JSON conversion — tags dates/decimals and rejects nonfinite floats."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float not permitted in decision trace: {value!r}")
        return value
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"Non-finite Decimal not permitted in decision trace: {value!r}")
        return {"$decimal": str(value)}
    if isinstance(value, datetime):
        return {"$datetime": value.isoformat()}
    if isinstance(value, date):
        return {"$date": value.isoformat()}
    if isinstance(value, BaseModel):
        return _encode_value(value.model_dump(mode="python"))
    if isinstance(value, dict):
        return {str(k): _encode_value(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_encode_value(v) for v in value]
    if isinstance(value, (set, frozenset)):
        encoded = [_encode_value(v) for v in value]
        return sorted(encoded, key=lambda item: canonical_json(item))
    raise TypeError(f"Unsupported type in decision trace: {type(value).__name__}")


def canonical_json(value: Any) -> str:
    """Deterministic UTF-8 JSON representation with sorted keys and compact separators."""
    return json.dumps(_encode_value(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest_object(value: Any) -> tuple[str, Any]:
    """Return (sha256_hex, canonically_encoded_payload)."""
    encoded = _encode_value(value)
    raw = json.dumps(encoded, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest(), encoded


def mint_turn_id() -> str:
    return f"t-{uuid4().hex[:16]}"


# Bounded in-memory sink for private replay objects keyed by turn_id (never duplicated in checkpoints).
_SINK_LOCK = threading.Lock()
_PRIVATE_SINK: dict[str, dict[str, Any]] = {}
_MAX_SINK_TURNS = 64
_LOSS_COUNTER = 0


def store_private_object(turn_id: str | None, payload: Any) -> str | None:
    """Store a canonical content-addressed private object in the bounded turn sink."""
    if not turn_id or trace_mode() != "private":
        return None
    sha, encoded = digest_object(payload)
    with _SINK_LOCK:
        bucket = _PRIVATE_SINK.setdefault(turn_id, {})
        if len(_PRIVATE_SINK) > _MAX_SINK_TURNS:
            oldest = next(iter(_PRIVATE_SINK))
            if oldest != turn_id:
                _PRIVATE_SINK.pop(oldest, None)
        bucket.setdefault(sha, encoded)
    return sha


def pop_private_objects(turn_id: str | None) -> dict[str, Any]:
    if not turn_id:
        return {}
    with _SINK_LOCK:
        return dict(_PRIVATE_SINK.pop(turn_id, {}))


def peek_private_objects(turn_id: str | None) -> dict[str, Any]:
    if not turn_id:
        return {}
    with _SINK_LOCK:
        return dict(_PRIVATE_SINK.get(turn_id, {}))


def record_trace_loss() -> int:
    global _LOSS_COUNTER
    with _SINK_LOCK:
        _LOSS_COUNTER += 1
        return _LOSS_COUNTER


def trace_loss_count() -> int:
    with _SINK_LOCK:
        return _LOSS_COUNTER


def _safe_action(raw: str | None) -> TraceAction:
    allowed = {
        "continue", "plan", "repair", "clarify", "abstain",
        "reject", "validated", "done", "failed", "cancelled",
    }
    val = str(raw or "").strip().lower()
    if val in allowed:
        return val  # type: ignore[return-value]
    if val in {"ok", "completed", "success"}:
        return "done"
    if val in {"error", "execution_failed", "execution_error"}:
        return "failed"
    return "continue"


def _sql_digest(statements: list[str] | tuple[str, ...] | str | None) -> str | None:
    if not statements:
        return None
    items = [statements] if isinstance(statements, str) else list(statements)
    joined = ";\n".join(" ".join(str(s or "").split()) for s in items if str(s or "").strip())
    if not joined:
        return None
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:12]


def append_event(
    state: dict[str, Any],
    stage: str,
    *,
    action: TraceAction = "continue",
    kind: Literal["decision", "telemetry"] = "decision",
    reason: str | None = None,
    rules: list[dict[str, Any] | RuleOutcome] | None = None,
    diff_paths: list[str] | tuple[str, ...] | None = None,
    sql_phase: SqlPhase | None = None,
    sql: list[str] | str | None = None,
    inputs: Any = None,
    outputs: Any = None,
    elapsed_ms: int = 0,
) -> dict[str, Any]:
    """Return a LangGraph state update appending a compact event to `read_events`.

    When QUARRY_READ_TRACE=off, returns `{}` with zero overhead and zero state drift.
    """
    mode = trace_mode()
    if mode == "off":
        return {}
    existing = list(state.get("read_events") or [])
    turn_id = state.get("trace_turn_id") or mint_turn_id()
    input_ref = store_private_object(turn_id, inputs) if (mode == "private" and kind == "decision" and inputs is not None) else None
    output_ref = store_private_object(turn_id, outputs) if (mode == "private" and outputs is not None) else None
    contract = state.get("read_contract") or {}
    rule_models: list[dict[str, Any]] = []
    for r in rules or []:
        if isinstance(r, RuleOutcome):
            rule_models.append(r.model_dump())
        elif isinstance(r, dict):
            rule_models.append(
                RuleOutcome(
                    id=str(r.get("id") or "legacy.unclassified.v1"),
                    path=str(r.get("path") or "/"),
                    verdict=r.get("verdict") if r.get("verdict") in {"proved", "conflict", "unknown", "applied", "skipped"} else "unknown",
                    evidence_refs=tuple(str(x) for x in (r.get("evidence_refs") or ())),
                ).model_dump()
            )
    telemetry = state.get("telemetry") or {}
    rem_sec = telemetry.get("deadline_remaining_sec")
    remaining_ms = max(0, int(round(float(rem_sec) * 1000))) if isinstance(rem_sec, (int, float)) else 0
    if elapsed_ms <= 0 and isinstance(telemetry.get("timings_ms"), dict):
        elapsed_ms = int(round(float(telemetry["timings_ms"].get("total_active_ms") or 0)))
    event = ReadEvent(
        seq=len(existing),
        part=int(state.get("subrequest_index") or 0),
        revision=int(state.get("contract_revision") or 0),
        stage_id=str(contract.get("stage_id") or "stage_1"),
        stage=str(stage),
        kind=kind,
        attempt=int(state.get("attempts") or 0),
        input_ref=input_ref,
        observed=ObservedDecision(
            action=_safe_action(action),
            reason=str(reason)[:96] if reason else None,
            rules=tuple(RuleOutcome(**rm) for rm in rule_models),
            diff_paths=tuple(str(p) for p in (diff_paths or ())),
            contract_hash=str(contract.get("contract_hash")) if contract.get("contract_hash") else None,
            output_ref=output_ref,
            sql_phase=sql_phase,
            sql_digest=_sql_digest(sql) if mode == "private" else None,
        ),
        elapsed_ms=max(0, int(elapsed_ms)),
        remaining_ms=remaining_ms,
    ).model_dump()
    merged = (existing + [event])[-MAX_STATE_EVENTS:]
    return {"trace_turn_id": turn_id, "read_events": merged}


def _sqlglot_version() -> str:
    try:
        import sqlglot
        return str(getattr(sqlglot, "__version__", "unknown"))
    except Exception:
        return "unknown"


def _build_metadata() -> TraceBuild:
    flow_raw = str(config.get_setting("QUARRY_NEW_FLOW", "1") or "1").strip()
    flow = 0 if flow_raw == "0" else 1
    intent_mode = str(config.get_setting("QUARRY_INTENT_MODE", "legacy") or "legacy").strip().lower()
    return TraceBuild(
        revision=str(os.environ.get("QUARRY_BUILD_REVISION") or "local"),
        ruleset="r1",
        sqlglot=_sqlglot_version(),
        flow=flow,
        flags={"intent_mode": intent_mode},
    )


def required_stages_for_route(route_kind: str | None) -> tuple[str, ...]:
    """Declare explicit required replayable decision stages per route (never filtered away!)."""
    if route_kind == "reconcile_shadow_bridged":
        return ("reconcile", "reconcile_v4_shadow", "plan_check")
    if route_kind == "reconcile_bridged":
        return ("reconcile", "plan_check")
    if route_kind in {"reconcile_clarify", "reconcile_abstain", "reconcile_continue"}:
        return ("reconcile",)
    if route_kind == "reconcile_shadow":
        return ("reconcile", "reconcile_v4_shadow")
    if route_kind == "sql_rejected":
        return ("sql_proof",)
    return ()


def _infer_route_kind(decision_events: list[ReadEvent], state: dict[str, Any]) -> str | None:
    stages = {e.stage for e in decision_events}
    has_shadow = "reconcile_v4_shadow" in stages
    if "reconcile" in stages and "plan_check" in stages:
        return "reconcile_shadow_bridged" if has_shadow else "reconcile_bridged"
    if "reconcile" in stages:
        if has_shadow:
            return "reconcile_shadow"
        if state.get("decision_verdict") == "clarify":
            return "reconcile_clarify"
        if state.get("decision_verdict") == "abstain":
            return "reconcile_abstain"
        return "reconcile_continue"
    if "sql_proof" in stages:
        return "sql_rejected"
    return None


def _events_from_telemetry(state: dict[str, Any], mode: TraceMode) -> list[ReadEvent]:
    """Combine captured replayable decisions with informational telemetry in chronological order."""
    raw_events = state.get("read_events") or []
    decisions: list[ReadEvent] = []
    seen_stages: set[tuple[int, str, int]] = set()
    for idx, ev in enumerate(raw_events):
        try:
            obs = ev.get("observed") or {}
            ev_kind: Literal["decision", "telemetry"] = "telemetry" if ev.get("kind") == "telemetry" else "decision"
            item = ReadEvent(
                seq=int(ev.get("seq", idx)),
                part=int(ev.get("part", 0)),
                revision=int(ev.get("revision", 0)),
                stage_id=str(ev.get("stage_id") or "stage_1"),
                stage=str(ev.get("stage") or "unknown"),
                kind=ev_kind,
                attempt=int(ev.get("attempt", 0)),
                input_ref=(ev.get("input_ref") if (mode == "private" and ev_kind == "decision") else None),
                observed=ObservedDecision(
                    action=_safe_action(obs.get("action")),
                    reason=obs.get("reason"),
                    rules=tuple(RuleOutcome(**r) for r in (obs.get("rules") or [])),
                    diff_paths=tuple(obs.get("diff_paths") or ()),
                    contract_hash=obs.get("contract_hash"),
                    output_ref=obs.get("output_ref") if mode == "private" else None,
                    sql_phase=obs.get("sql_phase"),
                    sql_digest=obs.get("sql_digest") if mode == "private" else None,
                ),
                elapsed_ms=max(0, int(ev.get("elapsed_ms", 0))),
                remaining_ms=max(0, int(ev.get("remaining_ms", 0))),
            )
            decisions.append(item)
            seen_stages.add((item.part, item.stage, item.attempt))
        except Exception:
            continue

    telemetry = state.get("telemetry") or {}
    tel_items: list[ReadEvent] = []
    for idx, bev in enumerate(telemetry.get("boundary_events") or []):
        stage = str(bev.get("stage") or "pipeline")
        key = (int(bev.get("part") or 0), stage, int(bev.get("attempt") or 0))
        if key in seen_stages:
            continue
        phase = bev.get("sql_phase")
        valid_phase: SqlPhase | None = phase if phase in {"draft", "normalized", "rejected", "validated", "executed"} else None
        ev_code = bev.get("evidence_code")
        act: TraceAction = "reject" if valid_phase == "rejected" else "validated" if valid_phase == "validated" else "continue"
        if ev_code == "clarification_needed":
            act = "clarify"
        rules = (
            RuleOutcome(id=str(ev_code)[:64], path="/", verdict="conflict" if act in {"reject", "clarify"} else "applied"),
        ) if ev_code else ()
        tel_items.append(
            ReadEvent(
                seq=idx,
                part=key[0],
                revision=int(bev.get("revision") or 0),
                stage_id="stage_1",
                stage=stage,
                kind="telemetry",
                attempt=key[2],
                input_ref=None,
                observed=ObservedDecision(
                    action=act,
                    reason=str(ev_code)[:96] if ev_code else None,
                    rules=rules,
                    contract_hash=str(bev.get("contract_hash")) if bev.get("contract_hash") else None,
                    sql_phase=valid_phase,
                    sql_digest=str(bev.get("sql_digest")) if (mode == "private" and bev.get("sql_digest")) else None,
                ),
                elapsed_ms=max(0, int(round(float(bev.get("elapsed_ms") or 0)))),
                remaining_ms=max(0, int(round(float(bev.get("remaining_ms") or 0)))),
            )
        )
        seen_stages.add(key)

    # Preserve chronological order across telemetry & real decisions (using elapsed_ms, then original order)
    combined = [(e.part, e.elapsed_ms, 0 if e.stage == "intent" else 1 if e.kind == "decision" else 2, i, e)
                for i, e in enumerate([*decisions, *tel_items])]
    combined.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
    return [e.model_copy(update={"seq": new_seq}) for new_seq, (_, _, _, _, e) in enumerate(combined)]


def _attempts_from_telemetry(state: dict[str, Any]) -> list[ModelAttempt]:
    telemetry = state.get("telemetry") or {}
    out: list[ModelAttempt] = []
    for idx, att in enumerate(telemetry.get("model_attempts") or []):
        if not isinstance(att, dict):
            continue
        raw_kind = str(att.get("kind") or "initial").lower()
        kind: AttemptKind = raw_kind if raw_kind in {"initial", "retry", "hedge", "fallback"} else "initial"
        out.append(
            ModelAttempt(
                seq=int(att.get("seq", idx)),
                part=int(att.get("part", 0)),
                stage=str(att.get("stage") or "llm"),
                role=str(att.get("role")) if att.get("role") else None,
                provider=str(att.get("provider")) if att.get("provider") else None,
                model=str(att.get("model")) if att.get("model") else None,
                kind=kind,
                outcome=str(att.get("outcome") or "ok")[:48],
                elapsed_ms=max(0, int(round(float(att.get("elapsed_ms") or 0)))),
            )
        )
    return out


def build_trace_segment(
    state: dict[str, Any],
    *,
    turn_id: str | None = None,
    segment: int | None = None,
    mode: TraceMode | None = None,
    pending: bool = False,
    pending_kind: str | None = None,
    cancelled: bool = False,
    active_ms: float | None = None,
    wall_ms: float | None = None,
    consume_sink: bool = False,
) -> dict[str, Any] | None:
    """Seal an immutable quarry.read.trace/1 dict for a segment (pending interrupt or terminal turn)."""
    eff_mode = mode or trace_mode()
    if eff_mode == "off":
        return None
    tid = str(turn_id or state.get("trace_turn_id") or mint_turn_id())
    seg = int(segment if segment is not None else (state.get("trace_segment") or 0))
    events = _events_from_telemetry(state, eff_mode)
    attempts = _attempts_from_telemetry(state)
    telemetry = state.get("telemetry") or {}
    counters = telemetry.get("counters") or {}
    timings = telemetry.get("timings_ms") or telemetry.get("timings") or {}

    status = str(state.get("status") or "")
    stop_reason = state.get("stop_reason") or telemetry.get("stop_reason")
    if cancelled or status == "cancelled":
        term_action: TraceAction = "cancelled"
        stop_reason = stop_reason or "cancelled"
    elif pending:
        if pending_kind == "confirm":
            term_action = "validated"
            stop_reason = stop_reason or "awaiting_approval"
        else:
            term_action = "clarify"
            stop_reason = stop_reason or "clarification_needed"
    elif state.get("cannot_do_reason"):
        term_action = "abstain"
    elif status == "failed":
        term_action = "failed"
    else:
        term_action = "done"

    objects: dict[str, Any] = {}
    omissions: list[str] = []
    decision_events = [e for e in events if e.kind == "decision"]
    route_kind = _infer_route_kind(decision_events, state)
    req_stages = required_stages_for_route(route_kind)
    if eff_mode == "summary":
        omissions.append("private_inputs")
        complete = False
    else:
        objects = pop_private_objects(tid) if consume_sink else peek_private_objects(tid)
        present_stages = {e.stage for e in decision_events}
        missing_required = [s for s in req_stages if s not in present_stages]
        all_inputs_present = bool(decision_events) and all(bool(e.input_ref) and (e.input_ref in objects) for e in decision_events)
        complete = all_inputs_present and not missing_required
        if not all_inputs_present:
            omissions.append("missing_private_boundary_inputs")
        if missing_required:
            omissions.append("missing_required_stages:" + ",".join(missing_required))

    actual_calls = int(counters.get("actual_model_requests") or counters.get("model_calls") or state.get("model_calls") or len(attempts))
    eff_active = int(round(float(active_ms if active_ms is not None else (timings.get("total_active_ms") or 0))))
    eff_wall = int(round(float(wall_ms if wall_ms is not None else eff_active)))

    trace = ReadDecisionTrace(
        turn_id=tid,
        segment=seg,
        build=_build_metadata(),
        capture=TraceCapture(
            mode=eff_mode,
            complete=complete,
            omissions=tuple(omissions),
            route_kind=route_kind,
            required_stages=req_stages,
        ),
        events=tuple(events),
        objects=objects,
        attempts=tuple(attempts),
        outcome=TraceOutcome(
            action=term_action,
            stop_reason=str(stop_reason)[:96] if stop_reason else None,
            execution_status=str(state.get("execution_status"))[:64] if state.get("execution_status") else None,
            actual_model_requests=actual_calls,
            active_ms=max(0, eff_active),
            wall_ms=max(0, eff_wall),
        ),
    )
    return trace.model_dump(mode="python")


def project_event_summary(events: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None) -> list[dict[str, Any]]:
    """Single allowlisted summary projection shared by run history and browser timelines."""
    out: list[dict[str, Any]] = []
    for idx, ev in enumerate(events or ()):
        if not isinstance(ev, dict):
            continue
        obs = ev.get("observed") or {}
        out.append({
            "seq": int(ev.get("seq", idx)),
            "part": int(ev.get("part", 0)),
            "stage": str(ev.get("stage") or "pipeline"),
            "kind": "telemetry" if ev.get("kind") == "telemetry" else "decision",
            "action": _safe_action(obs.get("action")),
            "reason": str(obs.get("reason"))[:96] if obs.get("reason") else None,
            "sql_phase": obs.get("sql_phase") if obs.get("sql_phase") in {"draft", "normalized", "rejected", "validated", "executed"} else None,
            "elapsed_ms": max(0, int(ev.get("elapsed_ms") or 0)),
            "rules": [
                {
                    "id": str(r.get("id") or ""),
                    "verdict": r.get("verdict") if r.get("verdict") in {"proved", "conflict", "unknown", "applied", "skipped"} else "unknown",
                }
                for r in (obs.get("rules") or ())
                if isinstance(r, dict)
            ],
        })
    return out


def redact_trace_for_summary(trace: dict[str, Any] | None) -> dict[str, Any] | None:
    """Strictly strip private objects, SQL digests, and input/output refs for browser-safe UI display."""
    if not isinstance(trace, dict):
        return None
    if trace.get("version") != TRACE_VERSION:
        return None
    safe_events = []
    for ev in trace.get("events") or []:
        if not isinstance(ev, dict):
            continue
        obs = ev.get("observed") or {}
        safe_events.append({
            "seq": int(ev.get("seq", 0)),
            "part": int(ev.get("part", 0)),
            "revision": int(ev.get("revision", 0)),
            "stage_id": str(ev.get("stage_id") or "stage_1"),
            "stage": str(ev.get("stage") or "unknown"),
            "kind": "telemetry" if ev.get("kind") == "telemetry" else "decision",
            "attempt": int(ev.get("attempt", 0)),
            "input_ref": None,
            "observed": {
                "action": _safe_action(obs.get("action")),
                "reason": str(obs.get("reason"))[:96] if obs.get("reason") else None,
                "rules": [
                    {
                        "id": str(r.get("id") or "legacy.unclassified.v1"),
                        "path": str(r.get("path") or "/"),
                        "verdict": r.get("verdict") if r.get("verdict") in {"proved", "conflict", "unknown", "applied", "skipped"} else "unknown",
                        "evidence_refs": [],
                    }
                    for r in (obs.get("rules") or [])
                    if isinstance(r, dict)
                ],
                "diff_paths": [str(p) for p in (obs.get("diff_paths") or [])],
                "contract_hash": str(obs.get("contract_hash")) if obs.get("contract_hash") else None,
                "output_ref": None,
                "sql_phase": obs.get("sql_phase") if obs.get("sql_phase") in {"draft", "normalized", "rejected", "validated", "executed"} else None,
                "sql_digest": None,
            },
            "elapsed_ms": max(0, int(ev.get("elapsed_ms", 0))),
            "remaining_ms": max(0, int(ev.get("remaining_ms", 0))),
        })
    cap = trace.get("capture") or {}
    omissions = sorted(set([*(cap.get("omissions") or ()), "private_inputs"]))
    return {
        **trace,
        "capture": {"mode": "summary", "complete": False, "omissions": omissions},
        "events": safe_events,
        "objects": {},
    }


def validate_trace_envelope(trace: dict[str, Any]) -> ReadDecisionTrace:
    """Strictly validate a loaded trace JSON payload, rejecting unknown keys/versions."""
    if not isinstance(trace, dict):
        raise ValueError("Decision trace must be a JSON object.")
    if trace.get("version") != TRACE_VERSION:
        raise ValueError(f"Unsupported decision trace version: {trace.get('version')!r}")
    return ReadDecisionTrace.model_validate(trace)


def trace_expiry(now: float | None = None, ttl_sec: int = DEFAULT_PRIVATE_TTL_SEC) -> int:
    return int((time.time() if now is None else now) + max(60, int(ttl_sec)))
