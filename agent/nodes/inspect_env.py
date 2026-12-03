import re
from sqlite3 import Error as SQLiteError

import config
from db.backends import get_backend
from db.backends.base import BackendError
from db.backends.sqlite_backend import SQLiteBackend
from db.manager import clean_identifier


DROP_SELECTION = "choose_drop_database"
list_databases = SQLiteBackend().list_databases


def inspect_postgres(state, backend):
    if state["db_action"] in {"create", "drop", "drop_multiple"}:
        return {"status": "failed", "last_error": "Supabase connects to a fixed database. You can manage tables in agent_data."}
    try:
        available = backend.list_databases()
        if not available:
            raise BackendError("Set DATABASE_URL to use Supabase.")
        if state["db_action"] == "list":
            return {"available_dbs": available}
        target = available[0]
        requested = state["requested_db"]
        if requested and requested.lower() not in {target, "agent_data", "supabase", "postgres", "postgresql"}:
            raise BackendError(f"The selected Supabase source is {target}. Switch data sources to query another database.")
        schema = backend.get_schema(target)
    except BackendError as exc:
        return {"status": "failed", "last_error": str(exc)}
    return {"available_dbs": available, "target_db": target, "schema": schema, "live_schema": schema,
            "env_status": "ok", "questions": []}


def choose_drop_database(state, available, answer=""):
    updates = {"db_action": "drop_multiple", "available_dbs": available, "target_db": None,
               "requested_db": None, "env_status": DROP_SELECTION, "schema": {}, "live_schema": {}}
    if not available:
        return {**updates, "status": "failed", "last_error": "There are no databases to move to trash.", "questions": []}
    if answer:
        name = re.sub(r"^(?:(?:drop|delete|trash)\s+)?database\s+", "", answer.strip(), flags=re.I)
        name = name.strip().strip("`\"'").lower()
        if name in available:
            return {**updates, "target_db": name, "requested_db": name, "env_status": "ok", "questions": []}
    if state["clarify_rounds"] >= config.MAX_CLARIFY_ROUNDS:
        return {**updates, "status": "failed", "last_error": "I still need one existing database name.", "questions": []}
    names = ", ".join(available)
    question = (f"I can move one database to trash at a time. Which one should I move? "
                f"Available databases: {names}. Reply with one name or type cancel.")
    if answer:
        question = "Choose one existing database by name. " + question
    return {**updates, "questions": [question]}


def answer_target(state, available, requested, action):
    if state["env_status"] == "ok" or not state["clarifications"]:
        return requested, action
    answer = state["clarifications"][-1].strip().strip(".?!").strip()
    if re.fullmatch(r"(?:yes[, ]+)?(?:use(?: it| existing)?|use as.is|use it as.is)", answer, re.I) and requested in available:
        return requested, "use"
    if re.fullmatch(r"(?:yes[, ]+)?(?:create|create it)", answer, re.I) and requested:
        return requested, "create"
    match = re.fullmatch(r"(?:(create|use|drop|call it|name it)\s+)?(?:a\s+database\s+called\s+)?[`\"']?([^`\"']+)[`\"']?", answer, re.I)
    if not match:
        return requested, action
    verb, name = match.groups()
    candidate = clean_identifier(name)
    if verb in ("create", "use", "drop"):
        action = verb
    elif candidate in available and action != "drop":
        action = "use" if action == "create" else action
    elif state["env_status"] in {"no_database", "db_exists", "missing_new_db_name"} and action != "drop":
        action = "create"
    return candidate, action


def inspect_env(state):
    backend = get_backend(state.get("backend", "sqlite"))
    if backend.dialect == "postgres":
        return inspect_postgres(state, backend)
    available = list_databases()
    action = state["db_action"]
    updates = {"available_dbs": available, "env_status": "ok", "questions": [], "schema": {}}
    if action == "list":
        return updates
    if action == "drop_multiple":
        answers = state["clarifications"]
        answer = answers[-1] if state["env_status"] == DROP_SELECTION and answers else ""
        return choose_drop_database(state, available, answer)
    if action == "drop" and not available:
        return {**updates, "status": "failed", "last_error": "There are no databases to move to trash."}
    requested, target, problem, question = None, None, None, None
    try:
        raw = state["requested_db"]
        if raw and state["env_status"] != "invalid_name":
            requested = clean_identifier(raw)
        requested, action = answer_target(state, available, requested, action)
        target = requested or (state["active_db"] if state["active_db"] in available else None)
        if not target and len(available) == 1:
            target = available[0]
        if action == "list_tables" and not target:
            return updates
        if action == "create":
            target = requested
            if not requested:
                problem, question = "missing_new_db_name", "What would you like to name the new database?"
            elif requested in available:
                problem, question = "db_exists", f"Database `{requested}` already exists. Use it, or choose a different name?"
        elif not available and not requested:
            problem, question = "no_database", "There’s no database yet. What would you like to name the new one?"
        elif not target:
            problem, question = "many_databases", f"Which database should I use? Available: {', '.join(available)}."
        elif target not in available:
            options = f" Existing databases: {', '.join(available)}." if available else ""
            problem, question = "db_missing", f"`{target}` doesn't exist. Should I create it, or use a different one?{options}"
        elif action != "drop":
            updates["schema"] = backend.get_schema(target)
    except ValueError as exc:
        problem, question = "invalid_name", str(exc) + " What database name should I use?"
    except (OSError, SQLiteError) as exc:
        return {**updates, "status": "failed", "last_error": f"Could not inspect the database: {exc}"}
    updates.update(target_db=target, requested_db=requested, db_action=action, live_schema=updates["schema"])
    if problem:
        updates.update(env_status=problem, questions=[question])
        if state["clarify_rounds"] >= config.MAX_CLARIFY_ROUNDS:
            updates.update(status="failed", last_error=f"Database details are still missing. {question}")
    return updates
