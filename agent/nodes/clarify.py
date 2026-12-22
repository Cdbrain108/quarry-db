import re

from langgraph.types import interrupt

import config
from agent.definitions import definition_question_text, resolve_definition_reply
from agent.llm import model_failure
from agent.nodes.intent import parse_create_database
from agent.nodes.reconcile import validate_spec_columns
from agent.spec_bridge import bridge_spec_to_plan
from agent.spec_schemas import TaskSpec
from agent.telemetry import ensure_telemetry, pause_turn_clock


def _validate_candidate(candidate: dict | None, state: dict) -> dict | None:
    """Re-verify a stored reconciliation candidate before committing it."""
    if not isinstance(candidate, dict):
        return None
    if candidate.get("missing_facts") or candidate.get("unknowns"):
        return None
    schema = state.get("live_schema") or state.get("schema") or {}
    if schema and validate_spec_columns(candidate, schema):
        return None
    try:
        return TaskSpec.model_validate(candidate).model_dump()
    except Exception:
        return None


def _selected_reconcile_candidate(answer: str, questions: list[str], candidates: list[dict]) -> dict | None:
    """Match a user choice ('1'/'2' or option text) to one of two reconcile candidate specs."""
    if len(candidates) != 2:
        return None
    norm = answer.strip().casefold()
    if norm in {"1", "option 1", "choice 1", "first"}:
        return candidates[0]
    if norm in {"2", "option 2", "choice 2", "second"}:
        return candidates[1]
    if questions:
        lines = [ln.strip() for ln in questions[0].splitlines() if ln.strip()]
        for idx, prefix in ((0, "1."), (1, "2.")):
            matched = next((ln[len(prefix):].strip().casefold() for ln in lines if ln.startswith(prefix)), None)
            if matched and norm == matched:
                return candidates[idx]
    return None


def clarify(state, llm=None):
    telemetry = ensure_telemetry(state)
    questions = state["questions"]
    definition = state.get("definition_question")
    options = (definition or {}).get("options") or []
    choices = [{"value": str(index), "label": option["label"]} for index, option in enumerate(options, 1)]
    answer = str(interrupt({'type': 'clarify', 'questions': questions,
                            'budget_left_sec': pause_turn_clock(telemetry)['budget_left_sec'],
                            **({'choices': choices} if choices else {})})).strip()
    updates = {"telemetry": telemetry, "clarify_rounds": state["clarify_rounds"] + 1}
    if answer.lower() == "cancel":
        return {"status": "cancelled", "stop_reason": "cancelled", "execution_status": "cancelled", "telemetry": telemetry}
    choice = None
    if options:
        choice, calls, error, route = resolve_definition_reply(
            definition, answer, llm, state["model_calls"], state.get("model_route"), telemetry,
        )
        updates.update(model_calls=calls, model_route=route)
        if not choice:
            failure = model_failure(error) if error else None
            if failure and (failure["stop_reason"] != "model_error" or updates["clarify_rounds"] >= config.MAX_CLARIFY_ROUNDS):
                return {**updates, **failure}
            if updates["clarify_rounds"] >= config.MAX_CLARIFY_ROUNDS:
                return {**updates, "status": "failed", "stop_reason": "clarification_needed", "execution_status": "cannot_answer",
                        "cannot_do_reason": "I still need one of the listed definitions to answer the question."}
            prompt = "I couldn't interpret that reply. Please choose a number." if error else "Please choose one option."
            # A new node visit checkpoints this attempt before interrupting again.
            return {**updates, "questions": [f"{prompt} {definition_question_text(definition)}"]}
        answer = choice["option"]["label"]
    if state["env_status"] == "ok" and not definition:
        creation = parse_create_database(answer)
        if creation:
            name, _ = creation
            same_creation = state["db_action"] == "create" and (
                name is None or name.lower() == state["target_db"]
            )
            if not same_creation:
                return {"user_request": answer, "intent": "db_task", "db_action": "create",
                        "requested_db": name, "target_db": None, "env_status": "request_changed",
                        "clarifications": [], "clarify_rounds": 0, "questions": [], "telemetry": telemetry}
    qa_entry = f"Q: {' | '.join(state['questions'])} -> A: {answer}" if state.get("questions") else answer
    selected = list(state.get("definition_choices") or [])
    if choice:
        selected.append(choice)
    candidates = state.get("reconcile_candidates") or []
    raw_choice = _selected_reconcile_candidate(answer, questions, candidates) if not definition else None
    chosen_spec = _validate_candidate(raw_choice, state) if raw_choice is not None else None
    if chosen_spec is not None and state.get("env_status") == "ok":
        from agent.intent_ir import bind_read_contract, validate_plan_against_contract

        schema = state.get("live_schema") or state.get("schema")
        next_rev = int(state.get("contract_revision") or 0) + 1
        contract = bind_read_contract(
            chosen_spec,
            schema=schema,
            source_fingerprint=state.get("source_fingerprint"),
            target_db=state.get("target_db"),
            revision=next_rev,
        )
        out = {
            **updates,
            "clarifications": state["clarifications"] + [answer],
            "clarification_qa": list(state.get("clarification_qa") or []) + [qa_entry],
            "questions": [],
            "definition_question": None,
            "definition_choices": selected,
            "spec": chosen_spec,
            "read_contract": contract,
            "contract_revision": next_rev,
            "interp_a": chosen_spec,
            "interp_b": chosen_spec,
            "reconcile_candidates": None,
            "reground": False,
            "requested_entity": (contract or {}).get("entity") or chosen_spec.get("entity") or state.get("requested_entity"),
            "profile_value_hits": [],
        }
        if schema and "target_db" in state:
            if bridged := bridge_spec_to_plan(chosen_spec, {**state, **out}):
                if not validate_plan_against_contract(contract, bridged.get("plan") or [], schema=schema, state={**state, **out}):
                    out.update(bridged)
        return out
    next_rev = int(state.get("contract_revision") or 0) + (0 if definition else 1)
    cleared = {} if definition else {
        "read_contract": None,
        "plan": [],
        "plan_hash": None,
        "current_sql": [],
        "stage_bindings": [],
    }
    return {
        **updates,
        **cleared,
        "contract_revision": next_rev,
        "clarifications": state["clarifications"] + [answer],
        "clarification_qa": list(state.get("clarification_qa") or []) + [qa_entry],
        "questions": [],
        "definition_question": None,
        "definition_choices": selected,
        "spec": None,
        "interp_a": None,
        "interp_b": None,
        "reconcile_candidates": None,
        "profile_value_hits": [],
    }
