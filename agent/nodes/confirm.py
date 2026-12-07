from langgraph.types import interrupt

import config
from agent.nodes.inspect_env import DROP_SELECTION, choose_drop_database

APPROVE_TEXT = {"yes", "approve", "approved", "y"}
REJECT_TEXT = {"no", "reject", "rejected", "n"}


def confirm(state):
    actions = {"create_database": "Create database", "select_database": "Select database", "drop_database": "Move database to trash:"}
    backend = state.get("backend", "sqlite")
    if backend == "postgres":
        from db.backends.postgres_backend import BACKUP_NOTICE, PREVIEW_NOTICE

        warning = f"{PREVIEW_NOTICE} {BACKUP_NOTICE}"
    elif state["plan"][0]["kind"] == "create_database":
        warning = "This creates a new database; the verified plan will be applied as one transaction."
    else:
        warning = "A backup is saved before writes to the existing database."
    decision = interrupt({
        "type": "confirm", "database": state["target_db"], "statements": state["step_sql"],
        "actions": [f"{actions[step['kind']]} {step['target_db']}" for step in state["plan"] if step["kind"] in actions],
        "effects": state["sandbox_effects"], "warnings": state["warnings"],
        "warning": warning, "backend": backend,
        "guardian_report": state.get("guardian_report"),
    })
    if isinstance(decision, str):
        text = decision.strip().lower()
        decision = {"approved": text in APPROVE_TEXT, "cancelled": text == "cancel",
                    "feedback": "" if text in REJECT_TEXT else decision}
    if isinstance(decision, dict) and decision.get("approved") is True:
        return {"approval": "approved"}
    rounds = state["revision_rounds"] + 1
    feedback = str(decision.get("feedback") or "").strip() if isinstance(decision, dict) else ""
    cancelled = isinstance(decision, dict) and decision.get("cancelled") is True
    updates = {"approval": "rejected", "revision_rounds": rounds, "revision_requires_approval": True}
    if cancelled or rounds >= config.MAX_REVISION_ROUNDS:
        return {**updates, "status": "cancelled"}
    if state["db_action"] == "drop_multiple":
        if feedback:
            return {**updates, "env_status": DROP_SELECTION,
                    "clarifications": state["clarifications"] + [feedback], "questions": []}
        return {**updates, **choose_drop_database(state, state["available_dbs"])}
    if feedback:
        return {**updates, "clarifications": state["clarifications"] + [feedback], "questions": []}
    if state["clarify_rounds"] >= config.MAX_CLARIFY_ROUNDS:
        return {**updates, "status": "cancelled"}
    return {**updates, "questions": ["What would you like me to change in the plan?"]}
