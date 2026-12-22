import re

import config
from agent import prompts
from agent.evidence import (
    FILTER_FRAGMENT,
    NEXT_PAGE,
    RESULT_SUBSET,
    _COUNT_DISQUALIFIERS_RE,
    _COUNT_PATTERNS,
    asks_unspecified_winner,
    count_question_text,
    read_question_text,
    resolve_references,
    split_subrequests,
)
from agent.llm import invoke_structured, model_failure
from agent.meta_fastpath import (
    looks_like_sample_or_values_intent,
    looks_like_schema_or_rel_meta,
    looks_like_simple_top_n_intent,
    parse_distinct_values_question,
    parse_sample_rows_question,
    parse_simple_top_n_question,
)
from agent.rankings import ENTITY_RANKING, HIGHEST_RATINGS, MOST_RATINGS
from agent.schemas import IntentResult, ReadBoundary
from agent.telemetry import (
    deadline_exhausted,
    deadline_mono_of,
    ensure_telemetry,
    is_cancelled,
    record_boundary_event,
)
from agent.text_evidence import explicit_tag_terms, film_origin_terms, origin_terms, resolve_origin_entity
from db import manager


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
# Explicit join imperatives ("merge A key with B key", "join A to B on key")
# are unambiguous data questions; route them deterministically so a slow or
# fallback intent model cannot misclassify them as catalog listings. SQL
# generation and every downstream check still run unchanged.
_EXPLICIT_JOIN = re.compile(
    r"^\s*(?:please\s+)?(?:merge|join|combine)\s+([A-Za-z_][\w]*)\s+"
    r"(?:([A-Za-z_][\w]*)\s+)?(with|and|to|on)\s+([A-Za-z_][\w]*)"
    r"(?:\s+(?:on\s+)?([A-Za-z_][\w]*))?\b", re.IGNORECASE,
)


def _is_explicit_join_command(request: str) -> bool:
    match = _EXPLICIT_JOIN.match(request or "")
    return bool(match and match.group(1).casefold() != match.group(4).casefold())
# Match complete metadata requests because a data question can also mention
# the table, dataset or database containing its rows.
_CATALOG_LIST = r"(?:show(?: me)?|list|what are) (?:all )?(?:(?:the|my|our) )?(?:available )?"
_CATALOG_QUESTION = r"(?:are available|are there|exist|do (?:i|we) have|are(?= in ))"
LIST_DATABASES = re.compile(
    rf"(?:{_CATALOG_LIST}(?:databases|dbs)|(?:what|which) (?:databases|dbs)(?: {_CATALOG_QUESTION})?)"
    r"(?: in (?:(?:my|our|the|this) )?workspace)?"
)
LIST_TABLES = re.compile(
    rf"(?:{_CATALOG_LIST}(?:tables|table names)|what (?:about|abt|abu) (?:(?:my|all|the) )?tables"
    rf"|(?:what|which) tables(?: {_CATALOG_QUESTION})?)"
    r"(?: (?:in|from) (?:(?:this|that|my|the|the active|the current) (?:database|db)"
    r"|(?:the )?(?P<supabase>agent_data)(?: schema)?"
    r"|(?:the )?(?P<database>[a-z][a-z0-9_]*)(?: database)?))?"
)
_SCHEMA_SUBJECT = r"(?:(?:this|that|the|my|our|these|all those|each|every|all(?: the)?) )?(?:database|db|schema|dataset|data|tables?)"
_RELATIONS = r"(?:they|(?:(?:the|these|those) )?tables)(?: in (?:this|that|the) (?:database|db))?"
_RELATION_QUESTION = (
    rf"how (?:(?:are|do) {_RELATIONS}|{_RELATIONS} are) (?:related?|connect(?:ed)?|link(?:ed)?|join(?:ed)?)"
    r"(?: (?:to |with )?(?:each other|one another))?"
)
EXPLAIN_SCHEMA = re.compile(
    rf"(?:(?:(?:explain|describe|summarize|tell+ (?:me )?about) {_SCHEMA_SUBJECT}(?:\s+(?:in|from)\s+(?:this|that|the)\s+(?:database|db))?"
    r"|(?:show(?: me)?|display) (?:(?:this|that|the|my|our) )?(?:database )?(?:schema|structure)"
    rf"|(?:(?:give me|show me) (?:an? )?)?overview of {_SCHEMA_SUBJECT}"
    rf"|what (?:is|are|about|kinda|kind of|type of) {_SCHEMA_SUBJECT}(?: (?:is )?(?:all about|about|for|this))?"
    rf"|what (?:is in|is inside) {_SCHEMA_SUBJECT}|what does {_SCHEMA_SUBJECT} (?:contain|hold|represent))"
    rf"(?: and (?:{_RELATION_QUESTION}|(?:(?:its|their|the|table) )?relationships?))?"
    rf"|{_RELATION_QUESTION}|(?:explain|describe|summarize) (?:the )?(?:table )?relationships?)"
)
ROW_QUERY_HINTS = re.compile(
    r"\b(?:how\s+many|count|sum|avg|average|min|max|top|bottom|highest|lowest|where|filter|rows?|records?|select|total)\b",
    re.IGNORECASE,
)
_EXPLICIT_WRITE_START = re.compile(
    r"^\s*(?:(?:yes|please|use\s+[a-z0-9_]+\s+and)\s+)*(?:delete|remove|drop|truncate|insert|update|alter|create\s+(?:table|view|index))\b",
    re.IGNORECASE,
)
SCOPED_TASK = re.compile(
    r"(?:please\s+)?(?:use|using)\s+(?:(?:the\s+)?(?:database|db)\s+)?"
    r"(?P<quote>[\x60\"']?)(?P<database>[a-z][a-z0-9_]*)(?P=quote)"
    r"(?:\s*(?:\.(?=\s)|[,;:])\s*(?:(?:and(?:\s+then)?|then)\s+)?|\s+(?:and(?:\s+then)?|then|to)\s+)"
    r"(?P<task>\S.*)", re.I | re.S,
)
READ_START = re.compile(
    r"(?:please\s+)?(?:what|which|who|how|why|find|show|list|count|rank|top|give|tell|"
    r"calculate|compare|describe|explain|summarize|select|get|display|return|among|for each|for all|for every|"
    r"(?:make|prepare|produce)\s+(?:(?!table\b|database\b|db\b|view\b)\w+\s+){0,3}"
    r"(?:ledger|report|summary|breakdown|list))\b", re.I,
)
WRITE_WORD = re.compile(r"\b(?:create|insert|add|update|delete|remove|drop|alter|rename|replace|truncate)\b", re.I)


CONCEPTUAL_SCHEMA_QUESTION = re.compile(
    r"^\s*(?:why|how\s+come|explain\s+why|what\s+does\b.*\bmean|what\s+is\s+the\s+(?:meaning|purpose|role|format|difference\s+between))\b",
    re.IGNORECASE,
)
_COMPUTE_OR_WRITE_CUE = re.compile(
    r"\b(?:how\s+many|count|sum|total|avg|average|min|max|top|bottom|highest|lowest|rank|most|least|percent|ratio|"
    r"list\s+all|show\s+(?:me\s+)?(?:the\s+)?(?:rows|records|first|last|\d+)|find\s+(?:all|the)|which\s+\w+\s+(?:has|have|had)|"
    r"delete|remove|drop|truncate|insert|update|alter|create)\b",
    re.IGNORECASE,
)


def looks_like_conceptual_schema_question(request: str) -> bool:
    """Detect conversational 'why / what does this column mean' questions that should explain the schema instead of scanning millions of rows."""
    text = (request or "").strip()
    if not text or not CONCEPTUAL_SCHEMA_QUESTION.search(text):
        return False
    if _COMPUTE_OR_WRITE_CUE.search(text):
        return False
    return True


def asks_workspace_overview(request: str) -> bool:
    return bool(re.fullmatch(r"(?:(?:give me (?:a sense|an idea|a quick overview) of|walk me through) )?"
                             r"(?:what(?:'s| is) (?:in|inside) (?:here|this (?:database|dataset))|"
                             r"what (?:data )?(?:we have|do we have) (?:in )?here)", read_question_text(request), re.I))


def _is_count_candidate(request: str) -> bool:
    cleaned = count_question_text(request or "")
    if not cleaned or _COUNT_DISQUALIFIERS_RE.search(cleaned):
        return False
    scrubbed_in = re.sub(r"\b(?:rows|records)\s+(?:are\s+)?in\b", " ", cleaned, flags=re.IGNORECASE)
    if re.search(r"\bin\b", scrubbed_in, re.IGNORECASE):
        return False
    return any(pat.match(cleaned) for pat in _COUNT_PATTERNS)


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
    edit = state.get('review_edit_index')
    if edit is not None and 0 <= edit < len(answers):
        return {'request': answers[edit], 'clarifications': answers[edit + 1:],
                'revision_of': {'request': request, 'earlier_replies': answers[:edit]},
                'revision_rule': 'Apply the current request in place of any conflicting earlier instruction. '
                                 'Keep unchanged scope, targets and conditions from revision_of.',
                'recent_messages': state.get('messages') or [],
                **({'prior_run': {k: v for k, v in state['prior_run'].items() if k != 'displayed_result'}}
                   if state.get('prior_run') else {})}
    if not creation:
        ctx = {"request": request, "clarifications": answers, "recent_messages": state.get("messages", [])}
        if state.get("required_outputs"):
            ctx["required_outputs"] = state["required_outputs"]
        if state.get("clarification_qa"):
            ctx["clarification_qa"] = state["clarification_qa"]
        if state.get("resolved_filters"):
            ctx["resolved_filters"] = state["resolved_filters"]
        if state.get("referenced_run_ids"):
            ctx["referenced_run_ids"] = state["referenced_run_ids"]
        if state.get("prior_run"):
            ctx["prior_run"] = {key: value for key, value in state["prior_run"].items() if key != "displayed_result"}
        return ctx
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


def _intent_stop(state, telemetry) -> dict | None:
    if is_cancelled(state):
        return {"status": "failed", "stop_reason": "cancelled", "execution_status": "cancelled",
                "last_error": "Turn cancelled by user."}
    if deadline_exhausted(telemetry):
        return {"status": "failed", "stop_reason": "budget_deadline", "execution_status": "execution_failed",
                "last_error": "Turn deadline exceeded during intent classification."}
    return None


def intent_check(state, llm):
    telemetry = ensure_telemetry(state)
    base_updates: dict = {"telemetry": telemetry}
    if stopped := _intent_stop(state, telemetry):
        return {**base_updates, **stopped}

    raw_request = state["user_request"].strip()
    source = SCOPED_TASK.fullmatch(raw_request) if state.get("backend") == "sqlite" else None
    if source and source["database"].lower() in {"it", "this", "that", "these", "the"}:
        source = None
    if source:
        raw_request = source["task"]
        base_updates.update(requested_db=source["database"], user_request=raw_request, explicit_read_db=source["database"])
    elif state.get("explicit_read_db"):
        base_updates["requested_db"] = state["explicit_read_db"]

    # Decompose compound requests once at initial entry; advance_subrequest handles subsequent items.
    existing_subs = list(state.get("subrequests") or [])
    outputs = base_updates["required_outputs"] = []
    parts = split_subrequests(raw_request, outputs=outputs)
    if not existing_subs:
        if (len(parts) == 2 and parts[0].endswith("?")
                and re.match(r"^(?:show|give|list|display|return)\b", parts[1], re.I)
                and not (re.search(r"\b(?:top|bottom|first|last)\s+\d+\b", parts[1], re.I)
                         and not re.search(r"\b(?:top|bottom|first|last)\s+\d+\b", parts[0], re.I))):
            boundary, calls, error, route = invoke_structured(
                llm, ReadBoundary,
                "Determine whether the second clause specifies the output, units, ordering or fields of "
                "the first question. If so return same_result=true. Return false for independent results, "
                "source changes or a distinct operation. Preserve both clauses verbatim.",
                {"request": raw_request, "clauses": parts}, state["model_calls"], state.get("model_route"),
                max_attempts=1, deadline_mono=deadline_mono_of(telemetry), telemetry=telemetry,
            )
            base_updates.update(model_calls=calls, model_route=route)
            if error:
                return {**base_updates, **model_failure(error)}
            if boundary.same_result:
                parts = [raw_request]
        if len(parts) > 1:
            base_updates["original_request"] = state.get("original_request") or raw_request
            base_updates["subrequests"] = parts
            base_updates["subrequest_index"] = 0
            base_updates["subrequest_results"] = list(state.get("subrequest_results") or [])
            base_updates["user_request"] = parts[0]
            raw_request = parts[0]
    record_boundary_event(
        telemetry,
        stage="intent",
        state=state,
        evidence_code="split" if len(base_updates.get("subrequests") or ()) > 1 else "single",
        extra={"subrequest_count": len(base_updates.get("subrequests") or (raw_request,))},
    )

    request = raw_request
    winner_candidate = asks_unspecified_winner(request)
    next_page = state.get("backend") == "sqlite" and NEXT_PAGE.fullmatch(request)
    filter_fragment = state.get('backend', 'sqlite') == 'sqlite' and bool(FILTER_FRAGMENT.fullmatch(request)) and not re.search(
        r'\b(?:show|return|list|calculate|instead|rather|create|insert|update|delete|drop|alter|replace|remove|rename|truncate)\b', request, re.I,
    )
    ref = resolve_references(request, state, implicit=winner_candidate or bool(next_page) or filter_fragment)
    scoped_dbs = set(state.get("selected_context") or {}) or ({state["active_db"]} if state.get("active_db") else set())
    if base_updates.get("requested_db"):
        scoped_dbs = {base_updates["requested_db"]}
    if (winner_candidate or next_page or filter_fragment) and scoped_dbs and ref["resolved_source"] not in scoped_dbs:
        ref = {**ref, "referenced_run_ids": [], "resolved_filters": [], "prior_context": None, "resolved_source": None}
    if filter_fragment and ref['prior_context']:
        prior = ref['prior_context']
        if prior.get('result_columns') and len(prior['validated_sql']) == 1 and prior.get('read_result') and len(scoped_dbs) <= 1:
            prior.update(filter_refinement=True, reuse_filters=True)
        else:
            ref = resolve_references(request, state)
    prior_columns = (ref["prior_context"] or {}).get("result_columns") or []
    vague_winner = winner_candidate and asks_unspecified_winner(request, prior_columns)
    if winner_candidate and not vague_winner:
        ref = resolve_references(request, state)
    base_updates["referenced_run_ids"] = ref["referenced_run_ids"]
    base_updates["resolved_filters"] = ref["resolved_filters"]
    base_updates["prior_run"] = ref["prior_context"]
    base_updates["ambiguous_reference_options"] = ref["ambiguous_options"]

    if ref.get("unbound_same_turn_anaphor"):
        return {**base_updates, "intent": "data_question", "status": "failed", "decision_verdict": "abstain",
                "stop_reason": "insufficient_evidence", "execution_status": "cannot_answer",
                "referenced_run_ids": [], "resolved_filters": [], "prior_run": None,
                "cannot_do_reason": "An earlier part of this request did not produce a verified result to resolve this follow-up reference."}
    if filter_fragment and not (ref['prior_context'] or {}).get('filter_refinement') and not ref['ambiguous_options']:
        return {**base_updates, 'intent': 'data_question', 'status': 'failed', 'decision_verdict': 'abstain',
                'stop_reason': 'insufficient_evidence', 'execution_status': 'cannot_answer',
                'referenced_run_ids': [], 'resolved_filters': [], 'prior_run': None,
                'cannot_do_reason': 'There is no previous query result to filter on this source. What should I return?'}
    if next_page:
        if not ref["prior_context"] or len(scoped_dbs) > 1:
            return {**base_updates, "intent": "data_question", "status": "failed", "decision_verdict": "abstain",
                    "stop_reason": "insufficient_evidence", "execution_status": "cannot_answer",
                    "cannot_do_reason": "There is no previous ordered result to continue on this source. Ask for a ranking first."}
        return {**base_updates, "intent": "data_question", "db_action": None, "requested_db": ref["resolved_source"]}

    if ref["ambiguous_options"]:
        opts = "; ".join(
            f"({i + 1}) `{r.get('request', '')}` on `{r.get('database') or r.get('resolved_source') or 'workspace'}`"
            for i, r in enumerate(ref["ambiguous_options"][:3])
        )
        return {
            **base_updates,
            "intent": "data_question",
            "db_action": "ambiguous_reference",
            "env_status": "ambiguous_reference",
            "decision_verdict": "clarify",
            "stop_reason": "clarification_needed",
            "questions": [f"Which earlier query are you referring to? {opts}"],
        }

    if GREETINGS.fullmatch(request):
        return {**base_updates, "intent": "not_db", "db_action": "greeting"}
    if CREATOR.fullmatch(request):
        return {**base_updates, "intent": "not_db", "db_action": "creator"}
    if IDENTITY.fullmatch(request):
        return {**base_updates, "intent": "not_db", "db_action": "identity"}
    metadata = read_question_text(request).lower()
    if LIST_DATABASES.fullmatch(metadata):
        return {**base_updates, "intent": "db_task", "db_action": "list"}
    tables_request = LIST_TABLES.fullmatch(metadata)
    if tables_request and (state.get("backend") == "postgres" or not tables_request.group("supabase")):
        return {**base_updates, "intent": "data_question", "db_action": "list_tables",
                "requested_db": tables_request.group("database") or base_updates.get("requested_db")}
    if (
        EXPLAIN_SCHEMA.fullmatch(metadata)
        or asks_workspace_overview(request)
        or looks_like_schema_or_rel_meta(request)
        or looks_like_conceptual_schema_question(request)
    ):
        return {**base_updates, "intent": "data_question", "db_action": "explain_schema"}
    fd_mode = config.front_door_mode()
    if fd_mode in {"shadow", "on"} and state.get("backend", "sqlite") == "sqlite":
        try:
            from agent.front_door import propose_deterministic_route, select_source
            from db.inspector import cached_schema_and_counts

            allowed = state.get("allowed_databases")
            permitted_dbs = [d for d in manager.list_databases() if allowed is None or d in allowed]
            auth_cat = {}
            for db_name in permitted_dbs:
                try:
                    sc, cnts = cached_schema_and_counts(manager.database_path(db_name))
                    auth_cat[db_name] = {"schema": sc, "counts": cnts}
                except Exception:
                    continue
            binding, _reasons = select_source(
                request,
                auth_cat,
                active_db=state.get("active_db"),
                explicit_db=base_updates.get("requested_db"),
                selected_context=state.get("selected_context") or None,
                auto_discover=bool(state.get("auto_discover", True)),
            )
            if binding is not None:
                prop = propose_deterministic_route(
                    request,
                    auth_cat[binding.database]["schema"],
                    source=binding,
                    selected_context=state.get("selected_context") or None,
                    selected_tables=state.get("selected_tables") or None,
                )
                if prop is not None:
                    base_updates["route_decision"] = prop.model_dump(mode="json")
                    if fd_mode == "on" and prop.route == "inspection":
                        if prop.decision == "clarify" and prop.clarify_question:
                            return {
                                **base_updates,
                                "intent": "data_question",
                                "db_action": "inspect_relation",
                                "requested_db": binding.database,
                                "env_status": "front_door_clarify",
                                "decision_verdict": "clarify",
                                "stop_reason": "clarification_needed",
                                "questions": [prop.clarify_question],
                            }
                        if prop.decision == "admit" and prop.job is not None:
                            caps = config.inspection_caps()
                            cap_key = "metadata" if prop.job.kind == "join_candidates" else prop.job.kind
                            if cap_key in caps:
                                next_action = "inspect_relation" if prop.job.kind == "join_candidates" else "plan_inspection"
                                return {
                                    **base_updates,
                                    "intent": "data_question",
                                    "db_action": next_action,
                                    "requested_db": binding.database,
                                }
        except Exception:
            pass
    if (
        ref["is_pure_history_qa"]
        and not ROW_QUERY_HINTS.search(request)
        and not ref["is_correction"]
    ):
        ledger = list(state.get("evidence_ledger") or [])
        if ref["history_answer"]:
            ledger.append({
                "source": "tier0_run_history",
                "target": "run_history",
                "finding": ref["history_answer"],
                "supports": ["conversation_qa"],
                "contradicts": [],
            })
        return {**base_updates, "intent": "data_question", "db_action": "conversation_qa", "evidence_ledger": ledger}
    if BULK_DROP_COMMAND.fullmatch(request):
        return {**base_updates, "intent": "db_task", "db_action": "drop_multiple"}
    creation = parse_create_database(request)
    if creation:
        return {**base_updates, "intent": "db_task", "db_action": "create", "requested_db": creation[0]}

    if vague_winner or (ref['prior_context'] or {}).get('filter_refinement'):
        return {**base_updates, "intent": "data_question", "db_action": None,
                "requested_db": base_updates.get("requested_db") or ref["resolved_source"]}

    ranking_text = read_question_text(request)
    scoped_db = base_updates.get("requested_db")
    _has_read_cue = bool(
        READ_START.match(request)
        or (
            scoped_db
            and not ref.get("prior_context")
            and not ref.get("references_prior")
            and not re.search(r"\buse\s+[a-z][a-z0-9_]*\b", request, re.I)
            and not re.search(r"\b(?:last|previous|prior|earlier)\s+(?:query|question|result|run|turn)\b", request, re.I)
            and re.search(
                r"(?:^|[.:?!]\s+|\s+-\s+)(?:what|which|who|how many|how much|find|show|list|count|rank|top|give|calculate|compute|compare|select|display|return|among|for each|for all|for every)\b",
                request,
                re.I,
            )
        )
    )
    if (scoped_db and _has_read_cue and not WRITE_WORD.search(request)) or any(
        p.fullmatch(ranking_text) for p in (ENTITY_RANKING, HIGHEST_RATINGS, MOST_RATINGS)
    ):
        return {**base_updates, "intent": "data_question", "db_action": None}
    if RESULT_SUBSET.match(request):
        return {**base_updates, "intent": "data_question", "db_action": None, "requested_db": ref["resolved_source"]}
    if _is_explicit_join_command(request):
        return {**base_updates, "intent": "data_question", "db_action": None,
                "requested_db": base_updates.get("requested_db") or ref["resolved_source"]}

    _schema_now = state.get("live_schema") or state.get("schema") or {}
    _origin = origin_terms(request)
    if state.get("backend") == "sqlite" and len(scoped_dbs) == 1 and (
        film_origin_terms(request)
        or (_origin and resolve_origin_entity(_origin[2], _schema_now))
        or explicit_tag_terms(request)
    ):
        return {**base_updates, "intent": "data_question", "db_action": None}

    # Fast-path intent classification for clear unfiltered count questions when a source is already active/scoped.
    has_source_hint = bool(
        state.get("active_db")
        or state.get("selected_context")
        or state.get("selected_tables")
        or state.get("backend") == "postgres"
    )
    if has_source_hint and (_is_count_candidate(request) or (
        _schema_now and (
            parse_sample_rows_question(request, _schema_now)
            or parse_distinct_values_question(request, _schema_now)
            or parse_simple_top_n_question(request, _schema_now)
        )
    ) or looks_like_sample_or_values_intent(request) or looks_like_simple_top_n_intent(request)):
        return {**base_updates, "intent": "data_question", "db_action": None}

    instructions = prompts.POSTGRES_INTENT if state.get("backend") == "postgres" else prompts.INTENT
    instructions += "\nUse needs_schema for a possible data question whose terms need the selected catalog to interpret. Leave db_action empty for this outcome."
    payload = {
        "request": request,
        "recent_messages": state.get("messages", []),
        "selected_database": scoped_db or state["active_db"],
    }
    if state.get("backend") == "sqlite":
        allowed = state.get("allowed_databases")
        payload["available_databases"] = [name for name in manager.list_databases() if allowed is None or name in allowed]
    if ref["prior_context"]:
        payload["prior_run"] = ref["prior_context"]
    if state.get("selected_context"):
        payload["selected_context"] = state["selected_context"]
    elif state.get("selected_tables"):
        payload["selected_tables"] = state["selected_tables"]
    result, calls, error, route = invoke_structured(
        llm,
        IntentResult,
        instructions,
        payload,
        base_updates.get("model_calls", state["model_calls"]),
        base_updates.get("model_route", state.get("model_route")),
        deadline_mono=deadline_mono_of(telemetry),
        telemetry=telemetry,
    )
    base_updates.update(model_calls=calls, model_route=route)
    if stopped := _intent_stop(state, telemetry):
        return {**base_updates, **stopped}
    if error:
        return {**base_updates, **model_failure(error)}
    if source and result.db_action == 'use':
        # The source clause was already consumed. Selection cannot answer its remaining task.
        result = result.model_copy(update={'intent': 'db_task' if WRITE_WORD.search(request) else 'data_question',
                                           'db_action': None})
    multi_db_scope = len([k for k, v in (state.get("selected_context") or {}).items() if k]) > 1
    if (
        not multi_db_scope
        and result.intent in {"needs_schema", "data_question"}
        and not result.db_action
        and _EXPLICIT_WRITE_START.match(request)
        and not re.search(r"\b(?:what|which|who|how|why|explain|describe)\b|\?", request, re.IGNORECASE)
    ):
        result = result.model_copy(update={"intent": "db_task", "db_action": None})
    elif result.intent == "needs_schema":
        result = result.model_copy(update={"intent": "data_question", "db_action": None})
    requested_db = (scoped_db if scoped_db and not result.db_action else result.requested_db)
    # Do not let the intent model guess a different database name that the user never mentioned;
    # let schema-driven discover_context() pick the DB using actual column/table coverage.
    if (
        requested_db
        and not scoped_db
        and state.get("backend") == "sqlite"
        and state.get("auto_discover")
        and not ref["references_prior"]
        and not result.references_prior
        and not result.is_correction
        and not re.search(rf"\b{re.escape(requested_db.lower())}\b", request.lower())
    ):
        requested_db = None
    if (result.references_prior or result.is_correction) and result.intent == "data_question" and not ref["prior_context"]:
        inferred = resolve_references(request, state, implicit=True)
        sources = {requested_db} if requested_db else scoped_dbs
        if inferred["prior_context"] and (not sources or inferred["resolved_source"] in sources):
            ref = inferred
            base_updates.update(referenced_run_ids=ref["referenced_run_ids"], resolved_filters=ref["resolved_filters"],
                                prior_run=ref["prior_context"])
    if not requested_db and ref["resolved_source"] and (result.references_prior or result.is_correction or ref["references_prior"]):
        requested_db = ref["resolved_source"]
    return {
        **base_updates,
        "intent": result.intent,
        "requested_db": requested_db,
        "db_action": result.db_action,
    }
