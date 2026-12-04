from pathlib import Path

from agent import prompts
from agent.llm import invoke_structured
from agent.schemas import ResponseResult
from db.sandbox import drop_sandbox


def table_overview(state):
    target = state["target_db"]
    if not target:
        return ("Choose an active database in the explorer, then ask me to show its tables."
                if state["available_dbs"] else "There are no databases yet. Load the sample database to explore its tables.")
    names = [name for name, relation in state["schema"].items() if relation["kind"] != "index"]
    if not names:
        return f"`{target}` has no tables or views yet."
    listed = ", ".join(f"`{name}`" for name in names[:12])
    more = f" (and {len(names) - 12:,} more in the explorer)" if len(names) > 12 else ""
    return f"Tables and views in `{target}`: {listed}{more}."


def respond(state, llm):
    if state["sandbox_path"]:
        drop_sandbox(Path(state["sandbox_path"]))
    calls = state["model_calls"]
    route = state.get("model_route")
    status = state["status"]
    postgres = state.get("backend") == "postgres"
    active_db = state.get("active_db")
    if status == "cancelled":
        message = ("Plan cancelled before applying the Supabase changes." if postgres else
                   "Plan cancelled. The live database was not changed.")
    elif status == "failed":
        message = state["last_error"] or "Could not complete the request."
        if not postgres:
            message += "\n\nThe live database was not changed."
    elif state["db_action"] == "identity":
        message = "I'm Quarry DB. I help you explore, query, and update your SQLite or Supabase databases."
    elif state["intent"] == "not_db":
        source = "Supabase tables" if postgres else "SQLite databases"
        message = f"I can help you explore and query your {source}. Try **Show tables** for a quick overview."
    elif state["db_action"] == "list":
        names = ", ".join(f"`{name}`" for name in state["available_dbs"])
        message = f"Available databases: {names}." if names else "There are no databases in this workspace yet."
    elif state["db_action"] == "list_tables":
        message = table_overview(state)
        active_db = state["target_db"] or active_db
    elif (not postgres and len(state["plan"]) == 1
          and state["plan"][0]["kind"] in {"create_database", "select_database"}):
        message = state["results"]["effects"][0]
    else:
        effects = state["results"]["effects"]
        if postgres:
            message = "Supabase query complete." if state["risk"] == "read" else "Supabase changes applied."
        else:
            summary, calls, _, route = invoke_structured(llm, ResponseResult, prompts.RESPOND, {
                "database": state["target_db"], "effects": effects,
            }, calls, route)
            message = summary.message if summary else "Completed the verified plan."
        if effects:
            message += "\n\n" + "\n".join(f"- {effect}" for effect in effects)
    if status == "running":
        status = "done"
    messages = state.get("messages", []) + [{"role": "user", "content": state["user_request"]},
                                            {"role": "assistant", "content": message}]
    return {"sandbox_path": None, "final_message": message, "status": status, "messages": messages[-16:], "active_db": active_db,
            "model_calls": calls, "model_route": route}
