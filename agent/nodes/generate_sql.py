import config
from agent import prompts
from agent.llm import invoke_structured
from agent.schemas import SqlResult


def generate_sql(state, llm):
    instructions = prompts.POSTGRES_SQL if state.get("backend") == "postgres" else prompts.SQL
    instructions += (
        "\nGenerate statements only for 'step'. Use the overall request and chat history for details of that step. "
        "The schema already reflects completed steps. Do not generate statements for completed or remaining steps."
    )
    plan = state["plan"]
    step_index = state["step_index"]
    result, calls, error, route = invoke_structured(llm, SqlResult, instructions, {
        "step": plan[step_index],
        "completed_steps": [step["description"] for step in plan[:step_index]],
        "remaining_steps": [step["description"] for step in plan[step_index + 1:]],
        "request": state["user_request"],
        "schema": state["schema"], "clarifications": state["clarifications"],
        "recent_messages": state.get("messages", []), "prior_sql": state["current_sql"],
        "error": state["last_error"], "attempt": state["attempts"] + 1,
        "attempt_limit": config.MAX_SQL_ATTEMPTS, "remaining_insert_rows": config.MAX_SAMPLE_ROWS - state["inserted"],
    }, state["model_calls"], state.get("model_route"))
    if error or result.cannot_do_reason:
        return {"model_calls": calls, "model_route": route, "status": "failed", "last_error": error or result.cannot_do_reason,
                "cannot_do_reason": None if error else result.cannot_do_reason}
    return {"model_calls": calls, "model_route": route, "current_sql": result.statements, "last_error": None}
