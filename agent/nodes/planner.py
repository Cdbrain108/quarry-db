import re

import config
from agent import prompts
from agent.llm import invoke_structured
from agent.nodes.inspect_env import choose_drop_database
from agent.nodes.intent import parse_create_database, task_context
from agent.schemas import PlanResult
from db.backends import get_backend
from db.executor import has_multiple_database_drops

DB_STEPS = {"create": "create_database", "drop": "drop_database", "use": "select_database"}


def scoped_schema(state, schema: dict) -> tuple[dict, str]:
    """Narrow the LLM-visible schema to user-selected tables when specified."""
    if not schema or state.get("db_action") == "create":
        return schema, ""
    target = state.get("target_db")
    selected = list(state.get("selected_tables") or [])
    if target and target in (state.get("selected_context") or {}):
        ctx_tables = state["selected_context"][target]
        if ctx_tables:
            selected = list(ctx_tables)
    if not selected:
        return schema, ""
    wanted = {name.lower() for name in selected}
    filtered = {name: entry for name, entry in schema.items() if name.lower() in wanted}
    if not filtered:
        return schema, ""
    names = ", ".join(filtered.keys())
    note = (
        f"\nFocused tables selected by the user for consideration: {names}. "
        "Prioritize and query using only these selected tables unless the user explicitly asks to create a new table."
    )
    return filtered, note
CREATE_AND_SEED = re.compile(
    r"create\s+(?:a\s+)?(?:table\s+(?P<after>[a-z][a-z0-9_]*)|(?P<before>[a-z][a-z0-9_]*)\s+table)"
    r"\s+with\s+[^.!?;\n]+?\s+and\s+(?:add|insert|generate)\s+(?P<count>\d{1,3})\s+"
    r"(?:(?:random|sample|synthetic)\s+)?(?:rows|records)[.!?]?", re.IGNORECASE,
)


def planner(state, llm):
    target = state["target_db"]
    backend = get_backend(state.get("backend", "sqlite"))
    if state["db_action"] == "drop_multiple":
        return {"plan": [{"id": 1, "kind": "drop_database", "target_db": target,
                          "description": f"Move database {target} to trash"}]}
    required = DB_STEPS.get(state["db_action"])
    creation = parse_create_database(state["user_request"]) if backend.dialect == "sqlite" else None
    context = task_context(state)
    file_step = {"kind": required, "target_db": target, "description": f"{state['db_action']} database {target}"}
    if (creation and not context["request"] and not context["clarifications"]
            and required in {"create_database", "select_database"} and target):
        return {"plan": [dict(file_step, id=1)]}
    if creation and required == "create_database" and not context["clarifications"]:
        seeded_table = CREATE_AND_SEED.fullmatch(context["request"])
        if seeded_table:
            count = int(seeded_table["count"])
            if count > config.MAX_SAMPLE_ROWS:
                return {"status": "failed", "last_error": f"Insert at most {config.MAX_SAMPLE_ROWS} rows per request."}
            table = (seeded_table["after"] or seeded_table["before"]).lower()
            return {"plan": [
                dict(file_step, id=1),
                {"id": 2, "kind": "sql", "description": context["request"], "expected_insert_count": count,
                 "write_actions": [{"operation": operation, "object_name": table}
                                   for operation in ("CREATE TABLE", "INSERT")]},
            ]}
    if state.get("federated_dbs"):
        instructions = (
            prompts.PLANNER
            + "\nCross-database federated read mode (DuckDB) is active across multiple SQLite databases: "
            + ", ".join(state["federated_dbs"])
            + ". Plan read-only SQL steps only (kind='sql', empty write_actions) joining across qualified "
            "db.table names where needed."
        )
        if state.get("cross_db_links"):
            link_txt = "; ".join(f"{l['left']} <-> {l['right']}" for l in state["cross_db_links"][:10])
            instructions += f"\nDetected common join attributes across databases: {link_txt}."
        result, calls, error, route = invoke_structured(llm, PlanResult, instructions, {
            **context,
            "intent": state["intent"],
            "database": target,
            "federated_databases": state["federated_dbs"],
            "required_first_action": None,
            "new_database": False,
            "schema": state["live_schema"],
        }, state["model_calls"], state.get("model_route"))
        updates = {"model_calls": calls, "model_route": route, "questions": [], "plan": [], "last_error": None}
        if error:
            return {**updates, "status": "failed", "last_error": error}
        if result.questions:
            if state["clarify_rounds"] >= config.MAX_CLARIFY_ROUNDS:
                return {**updates, "status": "failed", "last_error": "Still missing: " + " ".join(result.questions)}
            return {**updates, "questions": result.questions}
        plan = [step.model_dump() for step in result.steps]
        if any(step["kind"] != "sql" or step.get("write_actions") for step in plan):
            return {**updates, "status": "failed", "last_error": "Cross-database federated queries are read-only."}
        return {**updates, "plan": [dict(step, id=index) for index, step in enumerate(plan, 1)]}

    instructions = prompts.POSTGRES_PLANNER if backend.dialect == "postgres" else prompts.PLANNER
    if creation:
        instructions += ("\nThe app already resolved the database file action. Plan only the table and row tasks. "
                         "Include SQL steps only. An empty schema is expected for a new database.")
    visible_schema, focus_note = scoped_schema(state, state["live_schema"])
    instructions += focus_note
    result, calls, error, route = invoke_structured(llm, PlanResult, instructions, {
        **context, "intent": state["intent"], "database": target, "required_first_action": None if creation else required,
        "new_database": required == "create_database", "schema": visible_schema,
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
            plan.insert(0, file_step)
        elif plan[0]["kind"] != required:
            return {**updates, "status": "failed", "last_error": "The planned database action conflicts with your request."}
        elif creation:
            plan[0] = file_step
    elif any(step["kind"] != "sql" for step in plan):
        return {**updates, "status": "failed", "last_error": "Name the database explicitly for file-level actions."}
    if len(plan) > config.MAX_STEPS and state["clarify_rounds"] < config.MAX_CLARIFY_ROUNDS:
        return {**updates, "questions": ["Can you narrow this request to one part? This plan needs more than ten steps."]}
    try:
        backend.validate_plan(target, plan)
    except ValueError as exc:
        return {**updates, "status": "failed", "last_error": str(exc)}
    return {**updates, "plan": [dict(step, id=index) for index, step in enumerate(plan, 1)]}
