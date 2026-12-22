"""Typed multilingual HITL reply router and HMAC plan-token binding."""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ActKind = Literal["approve", "reject", "revise", "answer", "pivot", "cancel", "unclear"]


class ReplyAct(BaseModel):
    """Structured classification of a user's free-form HITL reply (any language)."""
    model_config = ConfigDict(extra="forbid")
    act: ActKind
    confidence: float = Field(ge=0.0, le=1.0)
    edit: str = ""


def classify_reply(text, state, llm, telemetry):
    from agent.llm import invoke_structured, model_failure
    from agent.telemetry import deadline_mono_of

    act, calls, error, route = invoke_structured(
        llm, ReplyAct, 'Classify the reply to the pending database review. A change to the current proposal is revise; '
        'a different task replacing it is pivot. A qualified approval is a revision. For a pivot, copy the complete '
        'replacement request verbatim from the reply into edit, including its scope and qualifications.',
        {'reply': text, 'request': state.get('user_request'), 'questions': state.get('questions')},
        state.get('model_calls', 0), state.get('model_route'), telemetry=telemetry,
        deadline_mono=deadline_mono_of(telemetry), max_attempts=2,
    )
    usage = {'model_calls': calls, 'model_route': route}
    return act, {**usage, **model_failure(error)} if error else usage


def review_token(state: dict, plan_hash: str) -> str | None:
    """The signing key is created before the interrupt and stays in the checkpoint."""
    secret = state.get('review_id')
    if not secret:
        return None
    payload = ['review-v1', state.get('owner_id'), state.get('cancel_token'), plan_hash,
               state.get('source_fingerprint'), state.get('risk'), state.get('plan'),
               state.get('sql_batches'), state.get('review_expires'), state.get('review_sandbox_stamp')]
    return hmac.new(secret.encode(), json.dumps(payload, sort_keys=True).encode(), hashlib.sha256).hexdigest()


def approval_from_card(card, owner_id=None):
    return {'approved': True, 'interrupt_id': card['id'], 'plan_hash': card['plan_hash'],
            'revision': card['revision'], 'database': card['database'], 'owner_id': owner_id}


@dataclass(frozen=True)
class PendingGate:
    kind: Literal["clarify", "confirm"]
    plan_hash: str
    risk: Literal["read", "write", "destructive"]
    database: str
    revision: int = 0


@dataclass(frozen=True)
class HitlRoute:
    target: Literal[
        "execute",
        "replan_ir",
        "reinterpret_ir",
        "answer_ir",
        "ask_button",
        "respond_cancel",
        "reask",
    ]
    reason: str


def compute_plan_token(secret: bytes, gate: PendingGate, thread_id: str) -> str:
    """Bind a UI button click to one specific plan, revision, database, and thread."""
    payload = json.dumps(
        [gate.kind, gate.plan_hash, gate.database, int(gate.revision), thread_id],
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hmac.new(secret, payload, hashlib.sha256).hexdigest()[:32]


def verify_plan_token(secret: bytes, gate: PendingGate, thread_id: str, token: str | None) -> bool:
    if not token:
        return False
    expected = compute_plan_token(secret, gate, thread_id)
    return hmac.compare_digest(expected, str(token))


def route_hitl_reply(
    gate: PendingGate,
    *,
    button: dict | None = None,
    token_ok: bool = False,
    text_act: ReplyAct | None = None,
    rounds: int = 0,
    max_rounds: int = 4,
) -> HitlRoute:
    """Deterministic HITL policy router. Language normalization happens upstream in ReplyAct."""
    if button is not None:
        if not token_ok:
            return HitlRoute("ask_button", "stale_or_invalid_token")
        act = str(button.get("act") or "").lower()
        if act == "approve":
            return HitlRoute("execute", "button_approve")
        if act == "cancel":
            return HitlRoute("respond_cancel", "button_cancel")
        return HitlRoute("replan_ir", "button_revise")

    if text_act is None or text_act.confidence < 0.6:
        return HitlRoute("reask", "classifier_low_confidence")

    act = text_act.act
    if act == "cancel":
        return HitlRoute("respond_cancel", "text_cancel")
    if act == "pivot":
        return HitlRoute("reinterpret_ir", "mid_turn_topic_pivot")

    if gate.kind == "clarify":
        if act in {"answer", "revise"}:
            return HitlRoute("answer_ir", "clarification_reenter_ir")
        return HitlRoute("reask", f"unexpected_clarify_act:{act}")

    # gate.kind == "confirm"
    if act == "approve":
        return HitlRoute("ask_button", "require_explicit_button_click")

    if act in {"revise", "reject"}:
        if rounds < max_rounds:
            return HitlRoute("replan_ir", "typed_ir_revision")
        return HitlRoute("ask_button", "max_revisions_offer_explicit_action")

    return HitlRoute("reask", f"unhandled_confirm_act:{act}")
