import config
from agent import prompts
from agent.llm import invoke_structured
from agent.nodes.intent import task_context
from agent.nodes.planner import scoped_schema
from agent.schemas import SqlResult


def generate_sql(state, llm):
    federated = bool(state.get("federated_dbs"))
    if federated:
        instructions = (
            "Generate DuckDB-compatible read-only SELECT SQL for exactly the supplied step using the qualified "
            "database.table names in the schema (for example: SELECT ... FROM db1.table1 JOIN db2.table2 ON ...). "
            "One complete SELECT/CTE statement per array item. Never run INSERT, UPDATE, DELETE, DDL, ATTACH, or PRAGMA.\n"
            + prompts.REQUEST_SCOPE
        )
        if state.get("cross_db_links"):
            links_txt = "; ".join(f"{l['left']} <-> {l['right']}" for l in state["cross_db_links"][:10])
            instructions += f"\nCommon join attributes across databases: {links_txt}."
    else:
        instructions = prompts.POSTGRES_SQL if state.get("backend") == "postgres" else prompts.SQL
        instructions += (
            "\nGenerate only the statements needed for this step and only the writes listed in its write_actions. "
            "Apply the requested columns, values, row counts and filters. Do not add exploratory or follow-up queries. "
            "The schema already reflects completed steps. Do not generate statements for completed or remaining steps.\n"
            + prompts.REQUEST_SCOPE
        )
    plan = state["plan"]
    step_index = state["step_index"]
    step = plan[step_index]
    if step.get("expected_insert_count") is not None:
        instructions += (
            "\nCreate the requested table with exactly the specified columns. Use a requested ID as the primary key "
            "when appropriate. In this same step, insert exactly expected_insert_count sample rows using literal values."
        )
    visible_schema, focus_note = scoped_schema(state, state["schema"])
    instructions += focus_note
    result, calls, error, route = invoke_structured(llm, SqlResult, instructions, {
        "step": step,
        "completed_steps": [step["description"] for step in plan[:step_index]],
        "remaining_steps": [step["description"] for step in plan[step_index + 1:]],
        **task_context(state), "database": state["target_db"],
        "schema": visible_schema, "prior_sql": state["current_sql"],
        "error": state["last_error"], "attempt": state["attempts"] + 1,
        "attempt_limit": config.MAX_SQL_ATTEMPTS, "remaining_insert_rows": config.MAX_SAMPLE_ROWS - state["inserted"],
    }, state["model_calls"], state.get("model_route"))
    if error or result.cannot_do_reason:
        return {"model_calls": calls, "model_route": route, "status": "failed", "last_error": error or result.cannot_do_reason,
                "cannot_do_reason": None if error else result.cannot_do_reason}
    if not result.statements:
        if state.get("intent") == "data_question" and not step.get("write_actions"):
            return {"model_calls": calls, "model_route": route, "db_action": "explain_schema",
                    "final_message": step["description"], "last_error": None}
        return {"model_calls": calls, "model_route": route, "status": "failed",
                "last_error": "No SQL statements were generated for this step."}
    return {"model_calls": calls, "model_route": route, "current_sql": result.statements, "last_error": None}
