import config
from db.backends import get_backend
from safety.sql_guard import check


def retry_sql(state, error):
    attempts = state["attempts"] + 1
    if attempts >= config.MAX_SQL_ATTEMPTS:
        description = state["plan"][state["step_index"]]["description"]
        return {"attempts": attempts, "last_error": f"Step {state['step_index'] + 1} ({description}): {error}",
                "status": "failed"}
    return {"attempts": attempts, "last_error": error}


def static_check(state):
    backend = get_backend(state.get("backend", "sqlite"))
    if backend.dialect == "postgres":
        _, schema = state["target_db"].split(":", 1)
        result = check(state["current_sql"], state["schema"], dialect="postgres", target_schema=schema)
    else:
        result = check(state["current_sql"], state["schema"])
    return {"last_error": None} if result.ok else retry_sql(state, result.error)
