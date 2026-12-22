from pathlib import Path

from langgraph.types import interrupt

import config
from agent.evidence import compute_plan_hash
from agent.hitl import PendingGate, approval_from_card, classify_reply, review_token, route_hitl_reply
from agent.state import new_turn_state
from agent.nodes.inspect_env import DROP_SELECTION, choose_drop_database
from agent.telemetry import ensure_telemetry, pause_turn_clock
from db.sandbox import ReviewLease

APPROVE_TEXT = {"yes", "approve", "approved", "y"}
REJECT_TEXT = {"no", "reject", "rejected", "n"}


def pivot_request(state, text):
    from db.sandbox import drop_sandbox

    if state.get('sandbox_path'):
        drop_sandbox(Path(state['sandbox_path']))
    fresh = new_turn_state(text, state.get('active_db'), state.get('backend', 'sqlite'),
                           selected_tables=state.get('selected_tables'), selected_context=state.get('selected_context'),
                           auto_discover=state.get('auto_discover', False), run_history=state.get('run_history'),
                           last_successful_run=state.get('last_successful_run'),
                           confirmed_definitions=state.get('confirmed_definitions'))
    for key in ('owner_id', 'allowed_databases', 'cancel_token', 'model_route', 'model_calls'):
        if key in state:
            fresh[key] = state[key]
    fresh['messages'] = list(state.get('messages') or [])
    return {**fresh, 'env_status': 'topic_pivot', 'revision_requires_approval': True}


def confirm(state, llm=None):
    actions = {"create_database": "Create database", "select_database": "Select database", "drop_database": "Move database to trash:"}
    backend = state.get("backend", "sqlite")
    if backend == "postgres":
        from db.backends.postgres_backend import BACKUP_NOTICE, PREVIEW_NOTICE

        warning = f"{PREVIEW_NOTICE} {BACKUP_NOTICE}"
    elif state["plan"][0]["kind"] == "create_database":
        warning = "This creates a new database; the verified plan will be applied as one transaction."
    else:
        warning = "A backup is saved before writes to the existing database."
    revision = int(state.get("revision_rounds") or 0)
    plan_hash = compute_plan_hash(
        state.get("target_db"),
        backend,
        state.get("step_sql"),
        state.get("sandbox_effects"),
        revision,
    )
    telemetry = ensure_telemetry(state)
    card = {
        "type": "confirm", "database": state["target_db"], "statements": state["step_sql"],
        "actions": [f"{actions[step['kind']]} {step['target_db']}" for step in state["plan"] if step["kind"] in actions],
        "effects": state["sandbox_effects"], "warnings": state["warnings"],
        "warning": warning, "backend": backend,
        "guardian_report": state.get("guardian_report"),
        "plan_hash": plan_hash,
        "revision": revision,
        'id': review_token(state, plan_hash), 'expires': state.get('review_expires'),
        'budget_left_sec': pause_turn_clock(telemetry)['budget_left_sec'],
    }
    decision = interrupt(card)
    pending = {'approval': 'pending', 'questions': [], 'telemetry': telemetry}
    usage = {}
    if isinstance(decision, str):
        text = decision.strip().lower()
        if text in APPROVE_TEXT:
            return pending
        if text in REJECT_TEXT or text == 'cancel':
            decision = {'approved': False, 'cancelled': text == 'cancel'}
        else:
            act, usage = classify_reply(decision, state, llm, telemetry)
            gate = PendingGate('confirm', plan_hash, state.get('risk', 'write'), card['database'], revision)
            routed = route_hitl_reply(gate, text_act=act, rounds=revision, max_rounds=config.MAX_REVISION_ROUNDS)
            if routed.target == 'reinterpret_ir':
                # Use a quoted replacement only if it is the complete trailing request. Do not splice out qualifications.
                quote = act.edit.strip()
                replacement = quote if quote and decision.strip().endswith(quote) else decision
                return {**pivot_request(state, replacement), **usage, 'telemetry': telemetry}
            if routed.target == 'reask':
                # An unclassified message may have withdrawn the proposal. Retire its approval even on provider failure.
                error = usage.get('last_error') or 'The reply did not identify a clear change or new task.'
                return {**pending, 'approval': 'rejected', 'plan_hash': None, 'review_id': None, 'plan': [],
                        'status': 'failed', 'stop_reason': 'clarification_needed', 'execution_status': 'cannot_answer',
                        **usage, 'last_error': f'Review withdrawn. {error} Send a new request to prepare a fresh preview.'}
            if routed.target == 'respond_cancel' or (act and act.act == 'reject' and act.confidence >= 0.6):
                decision = {'cancelled': True}
            elif routed.target == 'replan_ir':
                decision = {'feedback': decision}
            else:
                return {**pending, **usage}
    if isinstance(decision, dict) and decision.get("approved") is True:
        try:
            ReviewLease(card['expires'] or 0, state.get('sandbox_path'), state.get('review_sandbox_stamp')).check()
        except ValueError as exc:
            return {**pending, 'approval': 'rejected', 'status': 'failed', 'stop_reason': 'stale_approval',
                    'last_error': str(exc)}
        if not card['id'] or decision != approval_from_card(card, state.get('owner_id')):
            return pending
        return {'approval': 'approved', 'operation_id': card['id'], 'plan_hash': plan_hash, 'telemetry': telemetry}
    rounds = revision + 1
    feedback = str(decision.get("feedback") or "").strip() if isinstance(decision, dict) else ""
    cancelled = isinstance(decision, dict) and decision.get("cancelled") is True
    updates = {"approval": "rejected", "revision_rounds": rounds, "revision_requires_approval": True,
               'plan_hash': None, 'review_id': None, 'spec': None, 'interp_a': None, 'interp_b': None,
               'plan': [], 'result_review': None, 'critic_rounds': 0, 'telemetry': telemetry, **usage}
    if cancelled or rounds >= config.MAX_REVISION_ROUNDS:
        return {**updates, "status": "cancelled", "stop_reason": "cancelled", "execution_status": "cancelled"}
    if state["db_action"] == "drop_multiple":
        if feedback:
            return {**updates, "env_status": DROP_SELECTION,
                    "clarifications": state["clarifications"] + [feedback], "questions": []}
        return {**updates, **choose_drop_database(state, state["available_dbs"])}
    if feedback:
        return {**updates, 'reground': True, 'review_edit_index': len(state['clarifications']),
                'clarifications': state['clarifications'] + [feedback], 'questions': []}
    if state["clarify_rounds"] >= config.MAX_CLARIFY_ROUNDS:
        return {**updates, "status": "cancelled", "stop_reason": "cancelled", "execution_status": "cancelled"}
    return {**updates, "questions": ["What would you like me to change in the plan?"]}
