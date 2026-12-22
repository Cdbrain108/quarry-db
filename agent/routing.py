import re

import config
from agent.definitions import known_definitions
from agent.evidence import (
    NEXT_PAGE,
    asks_unspecified_winner,
    is_unambiguous_single_table_count,
    read_question_text,
    resolve_table_name,
)
from agent.grouped_metrics import grouped_count_role_question, plan_grouped_total
from agent.meta_fastpath import parse_distinct_values_question, parse_sample_rows_question, parse_simple_top_n_question
from agent.rankings import (
    AVERAGE_RATING_SUBSET,
    ENTITY_RANKING,
    HIGHEST_RATINGS,
    MOST_RATINGS,
)
from agent.text_evidence import explicit_tag_terms, origin_terms, resolve_origin_entity
from db.discovery import load_trusted_metrics

_FATAL_STOPS = {"cancelled", "budget_deadline", "budget_model_calls", "budget_statements"}
_GROUPED_MEDIAN_START_RE = re.compile(
    r"(?:for (?:each|every)|per)\s+(?P<entity>\w+)\s+with\s+(?P<status>\w+)\s+(?P<fact>\w+)"
    r"(?:\s+(?:in|during)\s+(?P<month>[a-z]+ \d{4}))?,\s*(?:show(?: me)?|return|list)\s+"
    r"(?P<label>\w+)\s+and\s+(?:the\s+)?median\s+(?:of\s+)?\w+",
    re.I,
)
_GROUPED_MEDIAN_OWNER_RE = re.compile(
    r"\b(?:show(?: me)?|return|list)\s+(?P<label>\w+)\s+(?:and|alongside|with)\s+(?:the\s+)?median\s+(?:of\s+)?\w+"
    r"\s+for\s+(?:each|every)\s+(?P<entity>\w+)['’]s\s+(?P<status>\w+)\s+(?P<fact>\w+)"
    r"(?:\s+(?:in|during)\s+(?P<month>[a-z]+ \d{4}))?",
    re.I,
)


def _visible_schema(state, schema: dict) -> dict:
    if not schema or state.get("db_action") == "create":
        return schema
    target = state.get("target_db")
    selected = list(state.get("selected_tables") or [])
    if target and target in (state.get("selected_context") or {}):
        ctx_tables = state["selected_context"][target]
        if ctx_tables:
            selected = list(ctx_tables)
    if not selected:
        return schema
    wanted = {name.lower() for name in selected}
    filtered = {name: entry for name, entry in schema.items() if name.lower() in wanted}
    return filtered or schema


def _uses_deterministic_fast_path(state) -> bool:
    """Return True when Quarry's zero-LLM deterministic paths already handle this read."""
    schema = _visible_schema(state, state.get("live_schema") or state.get("schema") or {})
    request = (state.get("user_request") or "").strip()
    fast_count, _ = is_unambiguous_single_table_count(request, schema, None)
    if fast_count:
        return True
    prior_columns = (state.get("prior_run") or {}).get("result_columns") or []
    if asks_unspecified_winner(request, prior_columns) and not state.get("clarification_qa"):
        return True
    definitions, conflict = known_definitions(state, schema, load_trusted_metrics())
    if conflict:
        return True
    if state.get("backend", "sqlite") != "sqlite":
        return False
    if parse_sample_rows_question(request, schema) or parse_distinct_values_question(request, schema) or parse_simple_top_n_question(request, schema):
        return True
    if NEXT_PAGE.fullmatch(request) or AVERAGE_RATING_SUBSET.fullmatch(request):
        return True
    if not definitions and not state.get("prior_run"):
        if grouped_count_role_question(request, state, schema):
            return True
        if explicit_tag_terms(request) and resolve_table_name("tags", schema):
            return True
        if (terms := origin_terms(request)) and resolve_origin_entity(terms[2], schema):
            return True
        if plan_grouped_total(state, schema):
            return True
        if not state.get("resolved_filters"):
            q_text = read_question_text(request)
            ratings_tbl = resolve_table_name("ratings", schema)
            if ratings_tbl and any(
                c["name"].casefold() == "rating" and re.search(r"int|real|float|double|numeric|decimal", c.get("type") or "", re.I)
                for c in schema[ratings_tbl].get("columns", [])
            ):
                for pat in (ENTITY_RANKING, MOST_RATINGS, HIGHEST_RATINGS):
                    m = pat.fullmatch(q_text)
                    if m and resolve_table_name(m["entity"], schema) not in (None, ratings_tbl):
                        return True
    if not definitions and (_GROUPED_MEDIAN_START_RE.match(request) or _GROUPED_MEDIAN_OWNER_RE.search(request)):
        return True
    return False


def has_next_subrequest(state) -> bool:
    subs = state.get("subrequests") or []
    idx = int(state.get("subrequest_index") or 0)
    if idx + 1 >= len(subs):
        return False
    if state.get("status") == "cancelled" or state.get("stop_reason") in _FATAL_STOPS:
        return False
    return True


def _finish_or_advance(state) -> str:
    return "advance_subrequest" if has_next_subrequest(state) else "respond"


def after_intent(state):
    if state["status"] == "failed":
        return _finish_or_advance(state)
    if state["intent"] == "not_db" or state.get("db_action") == "conversation_qa":
        return _finish_or_advance(state)
    return "inspect_env"


def after_inspect(state):
    if state["status"] == "failed" or state["db_action"] in {"list", "conversation_qa"}:
        return _finish_or_advance(state)
    if state.get("env_status") == "front_door_clarify" or state.get("questions"):
        return "clarify"
    if state["db_action"] in {"list_tables", "explain_schema", "inspect_relation"}:
        return _finish_or_advance(state) if state["env_status"] == "ok" else "clarify"
    if state["db_action"] == "plan_inspection":
        return "plan_inspection" if state["env_status"] == "ok" else "clarify"
    if state["env_status"] != "ok":
        return "clarify"
    if (
        config.NEW_FLOW
        and state.get("intent") == "data_question"
        and not state.get("db_action")
        and not state.get("spec")
        and (state.get('reground') or not state.get('clarifications'))
        and not state.get("federated_dbs")
        and (state.get('reground') or not _uses_deterministic_fast_path(state))
    ):
        return "dual_interpret"
    return "planner"


def after_reconcile(state):
    if state["status"] == "failed":
        return _finish_or_advance(state)
    if state.get("questions"):
        return "clarify"
    if state.get("plan"):
        return "prepare_sandbox"
    return "planner"


def after_clarify(state):
    if state["status"] in {"cancelled", "failed"}:
        return "respond"
    if state.get("questions"):
        return "clarify"
    if state.get("plan") and not state.get("reground") and state.get("env_status") == "ok":
        return "prepare_sandbox"
    return "inspect_env" if state["env_status"] != "ok" or state.get('reground') else "planner"


def after_plan_inspection(state):
    if state["status"] == "failed":
        return _finish_or_advance(state)
    return "clarify" if state.get("questions") else "prepare_sandbox"


def after_planner(state):
    if state["status"] == "failed":
        return _finish_or_advance(state)
    return "clarify" if state["questions"] else "prepare_sandbox"


def next_step(state):
    if state["step_index"] == len(state["plan"]):
        return "risk_gate"
    return "generate_sql" if state["plan"][state["step_index"]]["kind"] == "sql" else "sandbox_run"


def after_prepare_sandbox(state):
    return _finish_or_advance(state) if state["status"] == "failed" else next_step(state)


def after_generate_sql(state):
    if state["status"] == "failed" or state.get("db_action") == "explain_schema":
        return _finish_or_advance(state)
    return "generate_sql" if state.get("last_error") else "static_check"


def after_static_check(state):
    if state["status"] == "failed":
        return _finish_or_advance(state)
    if state["last_error"]:
        return "generate_sql"
    plan = state.get("plan") or []
    step_index = int(state.get("step_index") or 0)
    if 0 <= step_index < len(plan) and plan[step_index].get("read_requirements"):
        return "review_read"
    return "sandbox_run"


def after_read_review(state):
    if state["status"] == "failed":
        return _finish_or_advance(state)
    if state.get("questions"):
        return "clarify"
    return "generate_sql" if state.get("last_error") else "sandbox_run"


def after_sandbox(state):
    if state["status"] == "failed":
        return _finish_or_advance(state)
    if state["last_error"]:
        return "generate_sql"
    prev_step = (state.get("plan") or [{}])[max(0, int(state.get("step_index") or 1) - 1)] if state.get("plan") else {}
    if (
        config.NEW_FLOW
        and state.get("intent") == "data_question"
        and not prev_step.get("inspection_job")
        and int(state.get("critic_rounds") or 0) == 0
        and (state.get("read_preview") or {}).get("result_sets")
    ):
        return "review_result"
    return next_step(state)


def after_review_result(state):
    if state["status"] == "failed":
        return _finish_or_advance(state)
    if state.get("last_error"):
        return "generate_sql"
    return next_step(state)


def after_risk_gate(state):
    if state.get('backend', 'sqlite') == 'sqlite' and state['risk'] != 'read':
        return 'confirm'
    return "confirm" if state["risk"] in config.CONFIRM_ON or state["revision_requires_approval"] else "execute_real"


def after_confirm(state):
    if state["status"] in {"cancelled", "failed"}:
        return "respond"
    if state.get('env_status') == 'topic_pivot':
        return 'intent_check'
    if state['approval'] == 'pending':
        return 'confirm'
    if state['approval'] == 'approved':
        return 'execute_real'
    if state["questions"]:
        return "clarify"
    return 'inspect_env' if state['db_action'] == 'drop_multiple' or state.get('reground') else 'planner'


def after_execute(state):
    return _finish_or_advance(state)
