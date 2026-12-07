import config


def after_intent(state):
    return "respond" if state["status"] == "failed" or state["intent"] == "not_db" else "inspect_env"


def after_inspect(state):
    if state["status"] == "failed" or state["db_action"] in {"list", "list_tables", "explain_schema", "conversation_qa"}:
        return "respond"
    return "planner" if state["env_status"] == "ok" else "clarify"


def after_clarify(state):
    if state["status"] == "cancelled":
        return "respond"
    return "planner" if state["env_status"] == "ok" else "inspect_env"


def after_planner(state):
    if state["status"] == "failed":
        return "respond"
    return "clarify" if state["questions"] else "prepare_sandbox"


def next_step(state):
    if state["step_index"] == len(state["plan"]):
        return "risk_gate"
    return "generate_sql" if state["plan"][state["step_index"]]["kind"] == "sql" else "sandbox_run"


def after_prepare_sandbox(state):
    return "respond" if state["status"] == "failed" else next_step(state)


def after_generate_sql(state):
    if state["status"] == "failed" or state.get("db_action") == "explain_schema":
        return "respond"
    return "static_check"


def after_static_check(state):
    if state["status"] == "failed":
        return "respond"
    return "generate_sql" if state["last_error"] else "sandbox_run"


def after_sandbox(state):
    if state["status"] == "failed":
        return "respond"
    return "generate_sql" if state["last_error"] else next_step(state)


def after_risk_gate(state):
    return "confirm" if state["risk"] in config.CONFIRM_ON or state["revision_requires_approval"] else "execute_real"


def after_confirm(state):
    if state["approval"] == "approved":
        return "execute_real"
    if state["status"] in {"cancelled", "failed"}:
        return "respond"
    if state["questions"]:
        return "clarify"
    return "inspect_env" if state["db_action"] == "drop_multiple" else "planner"
