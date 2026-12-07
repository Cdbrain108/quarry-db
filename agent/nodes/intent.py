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
IDENTITY = re.compile(r"(?:who are you|what are you|what can you do|tell me about yourself)[.!?]*", re.IGNORECASE)
CREATOR = re.compile(
    r"(?:who\s+(?:made|created|built|owns|developed)\s+you|who\s+is\s+(?:your|the)\s+(?:owner|creator|author|maker|developer|founder))[.!?]*",
    re.IGNORECASE,
)
CREATE_DATABASE = re.compile(
    r"(?:(?:yes|yeah|yep|sure|please|(?:can|could|would)\s+you)[,\s]+)*"
    r"(?:(?:just|only)\s+)?create\s+"
    r"(?:(?:just|only)\s+)?(?:an?\s+)?(?:new\s+)?(?:empty\s+)?(?:sqlite\s+)?"
    r"(?:database|db)(?=\s|[.!?]|$)", re.IGNORECASE,
)
DATABASE_NAME = re.compile(r'(?P<quote>[`"\'])(?P<quoted>[^\r\n]+?)(?P=quote)|(?P<plain>[A-Za-z][A-Za-z0-9_]*)')
DATABASE_ONLY = re.compile(
    r"(?:(?:[,.;]\s*)?(?:and\s+)?(?:only|please|nothing\s+else|"
    r"(?:with\s+)?no\s+(?:tables|rows|data)(?:\s+or\s+(?:tables|rows|data))?))?[.!?]*", re.IGNORECASE,
)
CREATE_DETAILS = re.compile(r"(?:[,;:]|\.\s+|(?:and|then|with|where|in|for|to)\b)", re.IGNORECASE)
LIST_DATABASES = re.compile(r"(?:show|list)\s+(?:(?:my|all|the)\s+)?databases(?: in my workspace)?[.!?]*", re.IGNORECASE)
LIST_TABLES = re.compile(
    r"(?:(?:show|list|what (?:about|abt|abu))\s+(?:(?:my|all|the)\s+)?tables"
    r"|(?:what|which) tables (?:are available|are there))"
    r"(?: in (?:this database|(?P<supabase>(?:the )?agent_data(?: schema)?)))?[.!?]*",
    re.IGNORECASE,
)
EXPLAIN_SCHEMA = re.compile(
    r"(?:what\s+(?:is|are|about|kind(?:a|\s+of)|type\s+of)\s+(?:this|that|the)?\s*(?:databas[a-z]*|db|schema|data)(?:\s+(?:is|for|about))?"
    r"|what\s+(?:does|is\s+in|is\s+inside)\s+(?:this|that|the)\s+(?:databas[a-z]*|db|schema|tables?)"
    r"|(?:explain|describe|summarize)\s+(?:this|that|the)?\s*(?:databas[a-z]*|db|schema|tables?|relationships?)"
    r"|how\s+(?:are|do)\s+(?:they|the\s+tables|these\s+tables|tables)\s+(?:in\s+(?:this|that|the)\s+(?:databas[a-z]*|db)\s+)?(?:relat(?:e|ed)|connect(?:ed)?|link(?:ed)?|join(?:ed)?)"
    r"|tell\s+(?:me\s+)?about\s+(?:this|that|the|all\s+those|these)?\s*(?:databas[a-z]*|db|schema|tables?))",
    re.IGNORECASE,
)
ROW_QUERY_HINTS = re.compile(
    r"\b(?:how\s+many|count|sum|avg|average|min|max|top|bottom|highest|lowest|where|filter|rows?|records?|select|total)\b",
    re.IGNORECASE,
)
CONVERSATION_QA = re.compile(
    r"(?:which\s+table\s+did\s+i|what\s+(?:table|database|query|sql)\s+did\s+i|what\s+did\s+i\s+(?:just\s+)?ask"
    r"|why\s+did\s+(?:that|it)\s+(?:fail|error|happen|time\s*out)"
    r"|(?:explain|summarize|repeat)\s+(?:the\s+|that\s+)?(?:previous|last)\s+(?:query|sql|result|answer|error))",
    re.IGNORECASE,
)


def parse_create_database(request: str) -> tuple[str | None, str] | None:
    match = CREATE_DATABASE.match(request.strip())
    if not match:
        return None
    rest = request.strip()[match.end():].strip()
    intro = re.match(r"(?:named|called|as)(?:\s+|$)", rest, re.IGNORECASE)
    if intro:
        rest = rest[intro.end():]
    elif DATABASE_ONLY.fullmatch(rest):
        return None, ""
    if not rest.rstrip(".!?") or (not intro and CREATE_DETAILS.match(rest)):
        return None, rest.rstrip(".!?")
    candidate = DATABASE_NAME.match(rest)
    if not candidate:
        return None
    name = candidate["quoted"] or candidate["plain"]
    if not intro and not candidate["quoted"] and name.lower() in {"table", "tables", "query", "connection"}:
        return None
    details = rest[candidate.end():].strip()
    if DATABASE_ONLY.fullmatch(details):
        return name, ""
    if CREATE_DETAILS.match(details):
        return name, details
    return None


def task_context(state) -> dict:
    request = state["user_request"]
    answers = state["clarifications"]
    creation = parse_create_database(request) if state.get("backend") == "sqlite" else None
    if not creation:
        return {"request": request, "clarifications": answers, "recent_messages": state.get("messages", [])}
    details = re.sub(r"^(?:in which|where|and then|and|then)\s+", "", creation[1].lstrip(" ,;:."), flags=re.I)
    clarifications = []
    for answer in answers:
        selection = parse_create_database(answer)
        if selection:
            if selection[1]:
                clarifications.append(selection[1])
        elif answer.strip().strip("`\"'").lower() not in {state["target_db"], "yes", "use it"}:
            clarifications.append(answer)
    return {"request": details, "clarifications": clarifications, "recent_messages": []}


def intent_check(state, llm):
    request = state["user_request"].strip()
    if GREETINGS.fullmatch(request):
        return {"intent": "not_db", "db_action": "greeting"}
    if CREATOR.fullmatch(request):
        return {"intent": "not_db", "db_action": "creator"}
    if IDENTITY.fullmatch(request):
        return {"intent": "not_db", "db_action": "identity"}
    if LIST_DATABASES.fullmatch(request):
        return {"intent": "db_task", "db_action": "list"}
    tables_request = LIST_TABLES.fullmatch(request)
    if tables_request and (state.get("backend") == "postgres" or not tables_request.group("supabase")):
        return {"intent": "data_question", "db_action": "list_tables"}
    if EXPLAIN_SCHEMA.search(request) and not ROW_QUERY_HINTS.search(request):
        return {"intent": "data_question", "db_action": "explain_schema"}
    if state.get("messages") and CONVERSATION_QA.search(request):
        return {"intent": "data_question", "db_action": "conversation_qa"}
    if BULK_DROP_COMMAND.fullmatch(request):
        return {"intent": "db_task", "db_action": "drop_multiple"}
    creation = parse_create_database(request)
    if creation:
        return {"intent": "db_task", "db_action": "create", "requested_db": creation[0]}
    instructions = prompts.POSTGRES_INTENT if state.get("backend") == "postgres" else prompts.INTENT
    payload = {
        "request": state["user_request"], "recent_messages": state.get("messages", []),
        "selected_database": state["active_db"],
    }
    if state.get("selected_context"):
        payload["selected_context"] = state["selected_context"]
    elif state.get("selected_tables"):
        payload["selected_tables"] = state["selected_tables"]
    result, calls, error, route = invoke_structured(
        llm, IntentResult, instructions, payload, state["model_calls"], state.get("model_route")
    )
    if error:
        lowered = request.lower()
        if any(k in lowered for k in ("database", "databases", "dbs")) and any(k in lowered for k in ("list", "show", "which", "what", "available")):
            return {"model_calls": calls, "model_route": route, "intent": "db_task", "db_action": "list"}
        if any(k in lowered for k in ("table", "tables")) and any(k in lowered for k in ("list", "show", "which", "what", "in ")):
            return {"model_calls": calls, "model_route": route, "intent": "data_question", "db_action": "list_tables"}
        if any(k in lowered for k in ("schema", "columns", "describe", "explain", "summary", "tell me about", "overview", "dataset")):
            return {"model_calls": calls, "model_route": route, "intent": "data_question", "db_action": "explain_schema"}
        return {"model_calls": calls, "model_route": route, "status": "failed", "last_error": error}
    return {"model_calls": calls, "model_route": route, "intent": result.intent, "requested_db": result.requested_db,
            "db_action": result.db_action}
