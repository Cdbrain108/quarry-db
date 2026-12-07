from sqlglot import exp

import config
from db.backends import get_backend
from safety.guardians import validate_federated_sql
from safety.sql_guard import DDL, WRITES, check, target_of


def retry_sql(state, error):
    attempts = state["attempts"] + 1
    if attempts >= config.MAX_SQL_ATTEMPTS:
        description = state["plan"][state["step_index"]]["description"]
        return {"attempts": attempts, "last_error": f"Step {state['step_index'] + 1} ({description}): {error}",
                "status": "failed"}
    return {"attempts": attempts, "last_error": error}


def statement_writes(expression, dialect):
    if not isinstance(expression, (*WRITES, *DDL)):
        return set()
    target = target_of(expression)
    name = target.name
    if dialect == "sqlite" or not target.this.args.get("quoted"):
        name = name.lower()
    operation = expression.key.upper()
    if isinstance(expression, DDL):
        operation += " " + expression.args["kind"]
    writes = {(operation, name)}
    if isinstance(expression, exp.Insert):
        conflict = expression.args.get("conflict")
        if conflict and conflict.text("action").upper() == "DO UPDATE":
            writes.add(("UPDATE", name))
    if expression.args.get("alternative") == "REPLACE":
        writes.add(("DELETE", name))
    return writes


def static_check(state):
    if state.get("federated_dbs"):
        schemas_by_db = {db: {} for db in state["federated_dbs"]}
        for fq_name, meta in (state.get("federated_schema") or state["schema"]).items():
            if "." in fq_name:
                db_name, tbl_name = fq_name.split(".", 1)
                schemas_by_db.setdefault(db_name, {})[tbl_name] = meta
        fed_result = validate_federated_sql(state["current_sql"], schemas_by_db)
        if not fed_result.ok:
            return retry_sql(state, fed_result.error)
        return {"last_error": None}
    backend = get_backend(state.get("backend", "sqlite"))
    if backend.dialect == "postgres":
        _, schema = state["target_db"].split(":", 1)
        result = check(state["current_sql"], state["schema"], dialect="postgres", target_schema=schema)
    else:
        result = check(state["current_sql"], state["schema"])
    if not result.ok:
        return retry_sql(state, result.error)
    if state["intent"] == "data_question" and result.risk != "read":
        return retry_sql(state, "Use read-only SQL for this data question.")
    step = state["plan"][state["step_index"]]
    expected = set()
    for action in step.get("write_actions", []):
        name = action["object_name"]
        expected.add((action["operation"], name.lower() if backend.dialect == "sqlite" else name))
    actual = {action for expression in result.expressions for action in statement_writes(expression, backend.dialect)}
    if actual != expected:
        actions = ", ".join(f"{operation} on {name}" for operation, name in sorted(expected))
        return retry_sql(state, f"Match the planned write actions: {actions or 'none (read-only step)'}.")
    return {"last_error": None}
