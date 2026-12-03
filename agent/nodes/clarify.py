from langgraph.types import interrupt


def clarify(state):
    answer = str(interrupt({"type": "clarify", "questions": state["questions"]})).strip()
    if answer.lower() == "cancel":
        return {"status": "cancelled"}
    return {"clarifications": state["clarifications"] + [answer],
            "clarify_rounds": state["clarify_rounds"] + 1, "questions": []}
