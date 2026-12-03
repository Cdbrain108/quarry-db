from langgraph.types import interrupt

from agent.nodes.intent import parse_create_database


def clarify(state):
    answer = str(interrupt({"type": "clarify", "questions": state["questions"]})).strip()
    if answer.lower() == "cancel":
        return {"status": "cancelled"}
    if state["env_status"] == "ok":
        creation = parse_create_database(answer)
        if creation:
            name, _ = creation
            same_creation = state["db_action"] == "create" and (
                name is None or name.lower() == state["target_db"]
            )
            if not same_creation:
                return {"user_request": answer, "intent": "db_task", "db_action": "create",
                        "requested_db": name, "target_db": None, "env_status": "request_changed",
                        "clarifications": [], "clarify_rounds": 0, "questions": []}
    return {"clarifications": state["clarifications"] + [answer],
            "clarify_rounds": state["clarify_rounds"] + 1, "questions": []}
