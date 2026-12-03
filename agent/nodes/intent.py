import re

from agent import prompts
from agent.llm import invoke_structured
from agent.schemas import IntentResult


BULK_DROP_COMMAND = re.compile(
    r"(?:please\s+)?(?:delete|drop|remove|trash|move)\s+(?:all|every|each)\s+"
    r"(?:(?:of\s+)?(?:the|my|our)\s+)?(?:sqlite\s+)?databases?"
    r"(?:\s+to\s+(?:the\s+)?trash)?[.!?]*",
    re.IGNORECASE,
)
GREETINGS = re.compile(r"(?:hi|hello|hey|good (?:morning|afternoon|evening))[.!?]*", re.IGNORECASE)
LIST_DATABASES = re.compile(r"(?:show|list)\s+(?:(?:my|all|the)\s+)?databases(?: in my workspace)?[.!?]*", re.IGNORECASE)
LIST_TABLES = re.compile(
    r"(?:(?:show|list)\s+(?:(?:my|all|the)\s+)?tables|what tables are available)"
    r"(?: in (?:this database|(?P<supabase>(?:the )?agent_data(?: schema)?)))?[.!?]*",
    re.IGNORECASE,
)


def intent_check(state, llm):
    request = state["user_request"].strip()
    if GREETINGS.fullmatch(request):
        return {"intent": "not_db"}
    if LIST_DATABASES.fullmatch(request):
        return {"intent": "db_task", "db_action": "list"}
    tables_request = LIST_TABLES.fullmatch(request)
    if tables_request and (state.get("backend") == "postgres" or not tables_request.group("supabase")):
        return {"intent": "data_question", "db_action": "list_tables"}
    if BULK_DROP_COMMAND.fullmatch(request):
        return {"intent": "db_task", "db_action": "drop_multiple"}
    instructions = prompts.POSTGRES_INTENT if state.get("backend") == "postgres" else prompts.INTENT
    result, calls, error, route = invoke_structured(llm, IntentResult, instructions, {
        "request": state["user_request"], "recent_messages": state.get("messages", []),
        "selected_database": state["active_db"],
    }, state["model_calls"], state.get("model_route"))
    if error:
        return {"model_calls": calls, "model_route": route, "status": "failed", "last_error": error}
    return {"model_calls": calls, "model_route": route, "intent": result.intent, "requested_db": result.requested_db,
            "db_action": result.db_action}
