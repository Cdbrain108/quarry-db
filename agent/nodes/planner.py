import config
from agent import prompts
from agent.llm import invoke_structured
from agent.nodes.inspect_env import choose_drop_database
from agent.schemas import PlanResult
from db.backends import get_backend
from db.executor import has_multiple_database_drops

DB_STEPS = {"create": "create_database", "drop": "drop_database", "use": "select_database"}


def planner(state, llm):
    target = state["target_db"]
    backend = get_backend(state.get("backend", "sqlite"))
    if state["db_action"] == "drop_multiple":
        return {"plan": [{"id": 1, "kind": "drop_database", "target_db": target,
                          "description": f"Move database {target} to trash"}]}
    required = DB_STEPS.get(state["db_action"])
    instructions = prompts.POSTGRES_PLANNER if backend.dialect == "postgres" else prompts.PLANNER
    result, calls, error, route = invoke_structured(llm, PlanResult, instructions, {
        "request": state["user_request"], "database": target, "required_first_action": required,
        "schema": state["live_schema"], "clarifications": state["clarifications"],
        "recent_messages": state.get("messages", []),
    }, state["model_calls"], state.get("model_route"))
    updates = {"model_calls": calls, "model_route": route, "questions": [], "plan": [], "last_error": None}
    if error:
        return {**updates, "status": "failed", "last_error": error}
    if result.questions:
        if state["clarify_rounds"] >= config.MAX_CLARIFY_ROUNDS:
            return {**updates, "status": "failed", "last_error": "Still missing: " + " ".join(result.questions)}
        return {**updates, "questions": result.questions}
    plan = [step.model_dump() for step in result.steps]
    if backend.dialect == "sqlite" and has_multiple_database_drops(plan):
        return {**updates, **choose_drop_database(state, state["available_dbs"])}
    if required:
        if not plan or plan[0]["kind"] == "sql":
            plan.insert(0, {"kind": required, "target_db": target, "description": f"{state['db_action'].title()} database {target}"})
        elif plan[0]["kind"] != required:
            return {**updates, "status": "failed", "last_error": "The planned database action conflicts with your request."}
    elif any(step["kind"] != "sql" for step in plan):
        return {**updates, "status": "failed", "last_error": "Name the database explicitly for file-level actions."}
    if len(plan) > config.MAX_STEPS and state["clarify_rounds"] < config.MAX_CLARIFY_ROUNDS:
        return {**updates, "questions": ["Can you narrow this request to one part? This plan needs more than ten steps."]}
    try:
        backend.validate_plan(target, plan)
    except ValueError as exc:
        return {**updates, "status": "failed", "last_error": str(exc)}
    return {**updates, "plan": [dict(step, id=index) for index, step in enumerate(plan, 1)]}
