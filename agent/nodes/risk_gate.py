from safety.guardians import evaluate_guardians


def risk_gate(state):
    updates = evaluate_guardians(state)
    return {**updates, "approval": "pending"}
