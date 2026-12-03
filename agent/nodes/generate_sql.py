import config
from agent import prompts
from agent.llm import invoke_structured
from agent.schemas import SqlResult


def generate_sql(state, llm):
    instructions = prompts.POSTGRES_SQL if state.get("backend") == "postgres" else prompts.SQL
    result, calls, error, route = invoke_structured(llm, SqlResult, instructions, {
        "request": state["user_request"], "step": state["plan"][state["step_index"]],
        "schema": state["schema"], "clarifications": state["clarifications"],
        "recent_messages": state.get("messages", []), "prior_sql": state["current_sql"],
        "error": state["last_error"], "attempt": state["attempts"] + 1,
        "attempt_limit": config.MAX_SQL_ATTEMPTS, "remaining_insert_rows": config.MAX_SAMPLE_ROWS - state["inserted"],
    }, state["model_calls"], state.get("model_route"))
    if error or result.cannot_do_reason:
        return {"model_calls": calls, "model_route": route, "status": "failed", "last_error": error or result.cannot_do_reason,
                "cannot_do_reason": None if error else result.cannot_do_reason}
    return {"model_calls": calls, "model_route": route, "current_sql": result.statements, "last_error": None}
