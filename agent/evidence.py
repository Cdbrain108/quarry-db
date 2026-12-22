"""Deterministic evidence gate, fast-path classifiers, reference resolution, and narration guards."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from sqlglot import exp, parse_one
from sqlglot.errors import OptimizeError, SqlglotError
from sqlglot.optimizer.scope import Scope, traverse_scope, walk_in_scope

import config
from agent.grounding import grounding_text, words
from agent.metric_outputs import companion_outputs
from agent.sql_constraints import (
    _column_not_null, _entity_identity, _is_numeric_col, _projected_columns, amount_product_sum,
    check_read_requirements, column_owner, relation_name,
    grouped_fact_count_preserves_grain, requested_group_minimums, requested_only_column, requested_percentage_cohorts, requests_scalar_percentage, result_tables,
    branch_diagnosis, branch_shape, FanoutStop, sibling_aggregate_fanout, table_name_forms,
)
from agent.verification.aggregate_grain import fact_product_mean
from agent.verification.properties import (
    resolve_scope_sources,
    unreduced_derived_fanout_error,
)
from db.discovery import declared_foreign_keys, match_glossary_amount_product

# Patterns aligned with intent.py for compound subrequest detection
_QUERY_STARTER_RE = re.compile(
    r"^(?:(?:please|can you|could you|now|also|then)\s+)?(?:how\s+many|count|show|list|name|what|which|find|get|give|select|"
    r"sum|average|avg|min|max|total|tell\s+me|calculate|display|identify|fetch|use|delete|update|insert|drop|create|alter|"
    r"same\s+(?:query|filters?))\b",
    re.IGNORECASE,
)

_READ_STARTER_RE = re.compile(
    r"^(?:how\s+many|count|show|list|name|what|which|find|get|give|select|sum|average|avg|min|max|total|tell\s+me|calculate|display|identify|fetch)\b",
    re.IGNORECASE,
)

_METRIC_WORD = r"(?:count|sum|total|average|avg|mean|median|min(?:imum)?|max(?:imum)?)"
_METRIC_START_RE = re.compile(rf"^{_METRIC_WORD}\b", re.IGNORECASE)
_METRIC_END_RE = re.compile(rf"\b{_METRIC_WORD}\s*,?$", re.IGNORECASE)
_METRIC_COMMAND_RE = re.compile(r"^(?:count|sum)(?!\s+of\b)\s+\S", re.IGNORECASE)
_REQUESTED_METRIC_RE = re.compile(
    rf"^(?:(?:please|can you|could you)\s+)*(?:show|list|find|get|give|select|calculate|display|"
    rf"tell|what\s+(?:is|are))\s+(?:(?:me|us|both|the|a|an)\s+)*(?:{_METRIC_WORD}|number\s+of)\b",
    re.IGNORECASE,
)
_FIELD_REQUEST = (
    r"(?:show(?: me)?|include|return|give(?: me)?)\s+(?:(?:their|its|the)\s+)?"
    r"(?:(?!by\b|for\b|in\b|where\b|and\b)\w+\s+){0,2}\w+"
)
_TOTAL_FIELD = r"(?:the\s+)?total(?:\s+(?:spent|amount|value|revenue|count|order value))?"
_RANKING_QUESTION = re.compile(r"\b(?:top|bottom|highest|lowest|most|least)\b", re.I)
_COUNT_FIELD = re.compile(
    r"(?:also\s+)?(?:show(?: me)?|return|include|display|give me)\s+(?:(?:the|their|its)\s+)?"
    r"(?:(?:number|count) of (?P<plural>\w+)|(?P<singular>\w+)[ _]count)[.?!]*", re.I,
)
GROUPED_COUNT_OUTPUT = re.compile(
    r"(?:show(?: me)?|give(?: me)?|list|return|display|include)\s+(?:(?:just|only)\s+)?(?:(?:the|their)\s+)?"
    r"(?P<label>name|label|code|id)s?\s+and\s+(?:(?:the|their)\s+)?counts?"
    r"(?:,?\s+(?P<alphabetical>alphabetically|in alphabetical order))?"
    r"(?:,?\s+including\s+[\w -]+?\s+with none)?(?=\s*(?:[.?!;]|$|,?\s+(?:and|then|also)\b))", re.I,
)
_USE_DIRECTIVE = re.compile(r"^(?:(?:please|can you|could you|now|also)\s+)?use\s+", re.I)
_USE_SOURCE = re.compile(
    r"(?P<qualified>(?:the\s+)?(?:database|db)\s+)?(?:[a-z]\w*|_+)"
    r"(?:\s*[.;,?!]\s*(?:(?:and(?:\s+then)?|then|to)\s+)?|\s+(?:and(?:\s+then)?|then|to)\s+|\s*$)", re.I,
)
_TIED_PROJECTION = re.compile(r"\b(?:return|include|list|show)\s+(?:all|every)\b[^;?!.]*\btied\b", re.I)

_COUNT_DISQUALIFIERS_RE = re.compile(
    r"(?:['\"`]|!=|<>|<=|>=|[=<>]|\d|"
    r"\b(?:where|with|from|tagged|named|called|having|like|contains|containing|"
    r"by|per|each|group|grouped|distinct|unique|between|above|below|over|under|"
    r"more|less|greater|fewer|after|before|since|until|during|on|for|"
    r"average|avg|sum|min|max|join|only|active|inactive|top|bottom|first|last|"
    r"highest|lowest|sorted|ordered|matching|"
    r"is|are(?!\s+(?:there|in)\b)|was|were|have|has|had|can|could|will|would|should)\b)",
    re.IGNORECASE,
)

_COUNT_PATTERNS = (
    re.compile(
        r"^(?:please\s+|can\s+you\s+|could\s+you\s+|tell\s+me\s+)?"
        r"how\s+many\s+(?:rows|records)\s+(?:are\s+)?(?:in\s+)?(?:the\s+)?(?P<tbl>[A-Za-z_][A-Za-z0-9_\s]{0,60}?)"
        r"(?:\s+(?:table|are\s+there|exist))?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|can\s+you\s+|could\s+you\s+|tell\s+me\s+)?"
        r"how\s+many\s+(?P<tbl>[A-Za-z_][A-Za-z0-9_\s]{0,60}?)"
        r"(?:\s+(?:are\s+there|exist))?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|can\s+you\s+|could\s+you\s+)?"
        r"(?:count|get\s+the\s+count\s+of)\s+(?:all\s+|the\s+)?(?:(?:rows|records)\s+in\s+)?"
        r"(?:the\s+)?(?P<tbl>[A-Za-z_][A-Za-z0-9_\s]{0,60}?)(?:\s+table)?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:please\s+|can\s+you\s+|could\s+you\s+|what\s+is\s+the\s+)?"
        r"(?:total\s+(?:number\s+of|rows(?:\s+in)?|records(?:\s+in)?)|number\s+of(?:\s+(?:rows|records)\s+in)?)\s+"
        r"(?:the\s+)?(?P<tbl>[A-Za-z_][A-Za-z0-9_\s]{0,60}?)(?:\s+table)?$",
        re.IGNORECASE,
    ),
)

_NUMERIC_TYPE_TOKENS = ("int", "real", "doub", "floa", "num", "dec", "bigint", "smallint", "tinyint")


QUOTED_TEXT = r'''(?:"[^"]+"|“[^”]+”|'[^']+'|‘[^’]+’|`[^`]+`)'''


def read_question_text(request: str) -> str:
    """Remove conversational framing for full-question classifiers; preserve every content clause."""
    text = " ".join(request.strip().split()).rstrip(".?! ")
    if len(text) >= 2:
        pairs = {'"': '"', "'": "'", '“': '”', '‘': '’', '`': '`'}
        if pairs.get(text[0]) == text[-1]:
            text = text[1:-1].strip().rstrip(".?! ")
    text, framed = re.subn(r"^(?:(?:can|could|would) you |please[, ]+|do you know |"
                           r"tell me,? (?=(?:what|which|how|is|are|if|whether)\b)|"
                           r"i (?:was|am) wondering |i(?:'d| would) like to know )+", "", text, flags=re.I)
    if framed:
        text = re.sub(r"^(?:if|whether) there (is|are)\b", r"\1 there", text, flags=re.I)
    return re.sub(r",? please$", "", text, flags=re.I)


def count_question_text(request: str) -> str:
    text = read_question_text(request)
    if text.lower().startswith("how many "):
        text = re.sub(r"\s+in total$", "", text, flags=re.I)
        text = re.sub(r"\s+(?:do\s+)?we\s+have$", "", text, flags=re.I)
    return text


def asks_unspecified_winner(request: str, prior_columns: list[str] | None = None) -> bool:
    """Recognize a vague comparison; bind a named subject to the prior grid when available."""
    text = read_question_text(request)
    text = re.sub(r"^(?:(?:looking at|based on|from|in) (?:that|this|the previous) (?:comparison|result|table))[, ]+",
                  "", text, flags=re.I)
    if re.fullmatch(r"(?:who|which one) (?:would you (?:put|rank|place) first|comes? (?:first|out on top)|won)", text, re.I):
        return True
    match = re.fullmatch(r"(?:so[, ]+)?(?:which|what) (?P<subject>[\w-]+(?: [\w-]+){0,3}) "
                         r"(?:(?:did|performed|was|were|is|are) (?:the )?(?:best|worst)|"
                         r"came out (?:ahead|on top)|won)", text, re.I)
    if not match:
        return False
    subject = match["subject"].lower().replace("_", " ")
    if prior_columns is None or subject in {"one", "ones", "of them", "of those", "of these"}:
        return True
    return any(subject == name.replace("_", " ") for column in prior_columns for name in table_name_forms(column))


_NUMERIC_RANGE_RE = re.compile(
    r"(?:>=|<=|!=|<>|[<>]|"
    r"\b(?:between\s+-?\d+(?:\.\d+)?\s+and\s+-?\d+(?:\.\d+)?|"
    r"above|below|over|under|greater\s+than|less\s+than|at\s+least|at\s+most|more\s+than|fewer\s+than)\s+-?\d+(?:\.\d+)?\b)",
    re.IGNORECASE,
)

_CORRECTION_RE = re.compile(
    r"\b(?:actually|instead|rather|correction|make\s+(?:that|it)|"
    r"change\s+(?:that|it|the\s+filter)|replace\s+.*\s+with)\b",
    re.IGNORECASE,
)

_PRIOR_REF_RE = re.compile(
    r"\b(?:those|that\s+(?:query|result|sql|run|table)|the\s+(?:previous|last|earlier|other)\s+(?:query|result|sql|run)|"
    r"from\s+that|same\s+(?:query|filters?)|(?:those|previous|last)\s+filters?|above\s+(?:query|result)|"
    r"(?:of|for|by|with|from|to)\s+(?:that\s+[a-z_]\w*|him|her|them)|the\s+same\s+[a-z_]\w*)\b",
    re.IGNORECASE,
)
_SUBREQUEST_ANAPHOR_RE = re.compile(
    r"\b(?:that\s+(?!is\b|was\b|are\b|were\b|have\b|has\b|had\b|can\b|could\b|will\b|would\b|should\b|"
    r"may\b|might\b|must\b|do\b|does\b|did\b|which\b|who\b|whom\b|whose\b|what\b|where\b|when\b|why\b|how\b|than\b)[a-z_]\w*"
    r"|him|her|his|they|them|their|theirs|its)\b",
    re.IGNORECASE,
)
RESULT_SUBSET = re.compile(r"^(?:now\s+)?(?:show(?: me)?|keep|return|list)\s+only\s+those\b", re.I)
FILTER_FRAGMENT = re.compile(
    r"(?:now\s+)?(?:only\s+(?:[\w-]+\s+){0,3}(?:with|where|whose|during|from|in)|"
    r"(?:filter|restrict|narrow)\s+(?:(?:it|that|those|the results?)\s+)?(?:to|by)|where)\s+[^;?!]+[.!?]?", re.I,
)
NEXT_PAGE = re.compile(r"(?:please\s+)?(?:(?:show(?: me)?|give me|list|fetch)\s+)?(?:the\s+)?next"
                       r"(?:\s+(?P<size>[1-9]\d{0,5}))?(?:\s+(?P<subject>[\w-]+))?(?:,?\s+please)?[.?!]*", re.I)

_AMBIGUOUS_PRIOR_RE = re.compile(
    r"\b(?:the\s+(?:earlier|previous|other)\s+(?:query|run|result)|one\s+of\s+(?:those|the)\s+(?:queries|runs|results)|"
    r"re-?run\s+the\s+(?:previous|earlier)\s+one)\b",
    re.IGNORECASE,
)

HISTORY_QA = re.compile(
    r"^(?:please\s+)?(?:(?:which|what)\s+(?:tables?|databases?|quer(?:y|ies)|sql)\s+did\s+(?:i|we|you)\b"
    r"|what\s+did\s+(?:i|we)\s+(?:just\s+)?ask"
    r"|why\s+did\s+(?:that|it)\s+(?:fail|error|happen|time\s*out)"
    r"|(?:explain|summarize|repeat|show)\s+(?:that\s+|(?:the\s+)?(?:previous|last)\s+)(?:query|sql|result|answer|error))",
    re.IGNORECASE,
)


def resolve_table_name(candidate: str | None, visible_schema: dict | None) -> str | None:
    if not candidate or not visible_schema:
        return None
    cand = candidate.strip().strip('`"\'').lower()
    if not cand:
        return None
    cand_norm = re.sub(r"\s+", "_", cand)
    non_index = [name for name, meta in visible_schema.items() if meta.get("kind") != "index"]
    for name in non_index:
        if name.lower() in {cand, cand_norm}:
            return name
    if "." in cand and not any("." in name for name in non_index):
        prefix, stripped = cand.split(".", 1)
        if not any(name.lower() == prefix for name in non_index):
            stripped_norm = re.sub(r"\s+", "_", stripped)
            for name in non_index:
                if name.lower() in {stripped, stripped_norm}:
                    return name
            matches = [
                name for name in non_index
                if stripped in table_name_forms(name) or stripped_norm in table_name_forms(name)
            ]
            if len(matches) == 1:
                return matches[0]
    matches = [
        name for name in non_index
        if cand in table_name_forms(name) or cand_norm in table_name_forms(name)
    ]
    return matches[0] if len(matches) == 1 else None


def split_subrequests(request: str, *, outputs: list[str] | None = None) -> list[str]:
    """Split compound requests into ordered subrequests without breaking single-query clauses."""
    text = (request or "").strip()
    if not text:
        return []
    # Never split single create-database-with-table requests.
    if re.match(r"^(?:(?:yes|yeah|yep|sure|please|(?:can|could|would)\s+you)[,\s]+)*(?:(?:just|only)\s+)?create\s+(?:(?:an?\s+)?(?:new\s+)?(?:empty\s+)?(?:sqlite\s+)?)(?:database|db)\b", text, re.IGNORECASE):
        return [text]

    # Mask quoted names/values and parenthetical notes so punctuation and connectors inside them cannot split a request.
    masked = list(text)
    quote_char: str | None = None
    escaped = False
    paren_depth = 0
    for i, ch in enumerate(text):
        if quote_char is not None:
            masked[i] = "_"
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif quote_char == ch:
                quote_char = None
        elif ch in ("'", '"', "`") and not (ch == "'" and i and text[i - 1].isalnum()):
            quote_char = ch
            masked[i] = "_"
        elif ch == "(":
            paren_depth += 1
            masked[i] = " "
        elif ch == ")" and paren_depth > 0:
            paren_depth -= 1
            masked[i] = " "
        elif paren_depth > 0:
            masked[i] = " "

    parts = []
    start = 0
    projection_start = None
    outside_quotes = "".join(masked)
    connectors = r"(?P<punct>[;?])\s*|(?:,\s*|\s+)(?P<word>and(?:\s+(?:then|also|now))?|then|also)\s+"
    for match in re.finditer(connectors, outside_quotes, re.IGNORECASE):
        left = outside_quotes[start:match.start()].strip()
        right = outside_quotes[match.end():].lstrip()
        if not left or not (_QUERY_STARTER_RE.match(right) or HISTORY_QA.match(right)):
            continue
        if ((match["word"] or "").casefold() in {"and", "and also"}
                and _READ_STARTER_RE.match(left) and not HISTORY_QA.match(left)
                and not HISTORY_QA.match(right)):
            clause = re.split(r"[?;!]", right, maxsplit=1)[0]
            if metrics := companion_outputs(left, clause):
                if outputs is not None and not parts:
                    outputs.extend(m for m in metrics if m not in outputs)
                continue
        if (match['word'] and match['word'].casefold() == 'and' and re.search(r'\b(?:by|per)\s+\w+', left, re.I)
                and re.match(r'(?:count|sum|average|total)\b[^?.!;]*\b(?:in|for) each group\b', right, re.I)):
            continue  # This aggregate describes the groups named in the preceding clause.
        if (re.search(r"\b(?:keep|retain|select|choose|pick|filter|rank)\b", left, re.I) and re.match(
            r"(?:then\s+)?(?:sum|total|average|count)\s+(?:up\s+)?(?:the\s+)?(?:retained|selected|remaining|filtered)\b", right, re.I,
        )):
            continue  # This measure consumes the intermediate rows of the current calculation.
        if (match["punct"] == "?" and re.search(r"\b(?:percentage|percent|proportion|share)\b", left, re.I)
                and re.match(r"count\s+[\w ]+?,?\s+(?:not|rather than)\s+\w+", right, re.I)):
            continue  # The counted unit defines the preceding ratio.
        if use := _USE_DIRECTIVE.match(right):
            source = _USE_SOURCE.match(right, use.end())
            if not source or not (source["qualified"] or _QUERY_STARTER_RE.match(right[source.end():])):
                continue  # A filter, denominator, or relationship instruction belongs to the current result.
        if match["punct"] == ";" and _TIED_PROJECTION.search(left) and re.match(r"(?:show|include)\s+", right, re.I):
            fields = re.split(r"[.?;!]", right, maxsplit=1)[0]
            if re.search(r",|\band\b", fields, re.I) and not re.search(r"\b(?:from|where)\b", fields, re.I):
                projection_start = match.end()
                continue
        if match["punct"] == "?" and _RANKING_QUESTION.search(left) and re.fullmatch(
            rf"{_FIELD_REQUEST}\s+and\s+{_TOTAL_FIELD}[.?!]*", right, re.I,
        ):
            continue
        if count_field := _COUNT_FIELD.fullmatch(right):
            subject = count_field['plural'] or count_field['singular']
            if any(requested_group_minimums(left, {subject: {}})):
                continue  # Show the qualifying row count beside the ranked entity.
        if match["punct"] in {"?", ";"} and re.search(r"\b(?:per|by|for each)\b", left, re.I) and GROUPED_COUNT_OUTPUT.match(right):
            projection_start = match.end()
            continue
        if (match["word"] or "").lower() == "and" and "?" in left:
            question, details = left.rsplit("?", 1)
            if (_RANKING_QUESTION.search(question) and re.fullmatch(_FIELD_REQUEST, details.strip(), re.I)
                    and re.fullmatch(rf"{_TOTAL_FIELD}[.?!]*", right, re.I)):
                continue
        # A bare metric following "and" can share the measure or grouping of
        # the first metric. Keep the full request available to the planner.
        additive = (match["word"] or "").lower().endswith(("and", "also"))
        if additive and _METRIC_START_RE.match(right):
            if _METRIC_END_RE.search(left):
                continue
            in_projection = projection_start is not None and not re.search(
                r"[.?;!]", outside_quotes[projection_start:match.start()],
            )
            list_projection = bool(re.search(
                r"(?:^|[:,;]\s*|\b(?:for\s+(?:each|every)|per)\b[^?.!]*?\s+)(?:show|list|find|get|give|select|calculate|display|return|include)\b[^?.!]*,",
                left,
                re.I,
            ))
            with_projection = bool(re.search(
                r"\b(?:show|list|find|get|give|select|calculate|display|return|include)\b[^?.!;]*\bwith\b",
                left,
                re.I,
            ))
            if not _METRIC_COMMAND_RE.match(right) and (
                in_projection or list_projection or with_projection or _REQUESTED_METRIC_RE.match(left) or _METRIC_START_RE.match(left)
            ):
                continue
        if (
            additive
            and bool(re.search(r"\b(?:for\s+(?:each|every)|per|which\s+(?:\d+\s+)?\w+)\b", left, re.I))
            and not re.search(r"\b(?:top|bottom|first|last)\s+\d+\b", right, re.I)
            and bool(re.match(
                r"^(?:what\s+(?:is|are)\s+(?:the\s+|their\s+|its\s+|each\s+)|"
                r"how\s+many\s+[^?.!;]*\b(?:they|their|each|it)\b)",
                right,
                re.I,
            ))
        ):
            continue
        explicit = match.group().strip().lower() != "and"
        if explicit or HISTORY_QA.match(left) or HISTORY_QA.match(right) or (
            _READ_STARTER_RE.match(left) and _READ_STARTER_RE.match(right)
        ):
            end = match.start() + (1 if match["punct"] == "?" else 0)
            parts.append(text[start:end].strip())
            start = match.end()
            projection_start = None
    return [*parts, text[start:].strip()] if parts else [text]


def executed_sql(record: dict) -> list[str]:
    if record.get("status") != "done":
        return []
    if "actual_engine_sql" in record:
        return list(record["actual_engine_sql"] or [])
    return list(record.get("validated_sql") or record.get("sql") or [])


def _successful_runs_from_state(state: dict) -> list[dict]:
    records = list(state.get("run_history") or [])
    last_good = state.get("last_successful_run")
    if last_good and not any(r.get("run_id") == last_good.get("run_id") for r in records):
        records.insert(0, last_good)
    records.extend(state.get("subrequest_results") or [])
    if records:
        return [part for run in records for part in (run.get("subrequests") or [run]) if executed_sql(part)]
    # Reconstruct lightweight records from graph messages when run_history isn't passed (e.g. direct graph calls).
    synthesized: list[dict] = []
    messages = state.get("messages") or []
    for idx, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content") or ""
        db_match = re.search(r"\[db=([^\]]+)\]", content)
        sql_match = re.search(r"\[sql=(.+?)\](?:\s|$)", content, re.DOTALL)
        if sql_match:
            user_req = messages[idx - 1]["content"] if idx > 0 and messages[idx - 1].get("role") == "user" else ""
            sql_text = sql_match.group(1).strip() if sql_match else ""
            synthesized.append({
                "run_id": f"msg_{idx}",
                "database": db_match.group(1).strip() if db_match else state.get("active_db"),
                "request": user_req,
                "validated_sql": [sql_text] if sql_text else [],
                "status": "done",
                "resolved_filters": [],
            })
    return synthesized


def _extract_correction_filter(request: str) -> list[str]:
    patterns = (
        re.compile(r"(?:actually|instead|rather)[,\s]+(?:make\s+(?:that|it)|use|filter\s+(?:by|to)|for)?\s*(.+)$", re.IGNORECASE),
        re.compile(r"change\s+(?:that|it|the\s+filter)\s+(?:to|from\s+.+?\s+to)\s+(.+)$", re.IGNORECASE),
        re.compile(r"instead\s+of\s+[^,;]+[,;]?\s*(?:use|do|show|filter\s+by)?\s*(.+)$", re.IGNORECASE),
    )
    for pat in patterns:
        m = pat.search(request.strip())
        if m:
            cleaned = m.group(1).strip().rstrip(".!?")
            if cleaned:
                return [cleaned]
    return []


_EXPLICIT_HIST_QUERY_RE = re.compile(
    r"\b(?:the\s+(?:previous|last|earlier|other)\s+(?:turn|query|run|result)|from\s+earlier|earlier\s+turn)\b",
    re.IGNORECASE,
)
_ANAPHOR_NOUN_RE = re.compile(r"\b(?:that|those|the\s+same)\s+([a-z_][a-z0-9_]*)\b", re.IGNORECASE)
_GENERIC_ANAPHOR_NOUNS = {"query", "result", "sql", "run", "table", "filters", "filter", "one", "ones", "item", "items", "row", "rows"}


def _record_matches_anaphor_nouns(record: dict, nouns: list[str]) -> bool:
    if not nouns:
        return True
    binding = record.get("result_bindings") or extract_result_bindings(record) or {}
    role_keys = {k.casefold() for k in (binding.get("roles") or {}).keys()}
    sql_tables = set()
    for s in executed_sql(record):
        for m in re.finditer(r"\b(?:FROM|JOIN)\s+[`\"']?([A-Za-z_][A-Za-z0-9_]*)", s, re.I):
            sql_tables.update(f.casefold() for f in table_name_forms(m.group(1)))
    hay = role_keys | sql_tables
    if not hay:
        return True
    for noun in nouns:
        forms = {f.casefold() for f in table_name_forms(noun)}
        if hay & forms:
            return True
    return False


def resolve_references(request: str, state: dict, *, implicit=False) -> dict:
    """Resolve prior run references and explicit corrections before routing."""
    req = (request or "").strip()
    is_correction = bool(_CORRECTION_RE.search(req))
    is_history_qa = bool(HISTORY_QA.match(req))
    all_runs = list(state.get("run_history") or [])
    subrequest_recs = [r for r in (state.get("subrequest_results") or []) if isinstance(r, dict)]
    same_turn_good = [r for r in subrequest_recs if executed_sql(r)]
    good_runs = _successful_runs_from_state(state)
    latest_good = good_runs[-1] if good_runs else None
    has_prior_candidates = bool(subrequest_recs or good_runs)
    subrequest_anaphor = has_prior_candidates and bool(_SUBREQUEST_ANAPHOR_RE.search(req))
    explicit_hist = bool(_AMBIGUOUS_PRIOR_RE.search(req) or _EXPLICIT_HIST_QUERY_RE.search(req))
    has_prior_ref = (
        implicit
        or subrequest_anaphor
        or bool(_PRIOR_REF_RE.search(req))
        or bool(_AMBIGUOUS_PRIOR_RE.search(req))
        or is_correction
        or is_history_qa
    )

    out: dict[str, Any] = {
        "references_prior": has_prior_ref,
        "is_correction": is_correction,
        "is_pure_history_qa": is_history_qa,
        "unbound_same_turn_anaphor": False,
        "referenced_run_ids": [],
        "resolved_filters": [],
        "resolved_source": None,
        "ambiguous_options": [],
        "history_answer": None,
        "prior_context": None,
    }
    if not has_prior_ref:
        return out

    # Same-turn subrequest outputs always take precedence for anaphoric follow-ups;
    # if an earlier part in this turn failed/did not execute SQL, fail closed instead of leaking an old turn.
    if subrequest_recs and (subrequest_anaphor or _PRIOR_REF_RE.search(req)) and not explicit_hist and not is_history_qa:
        if not same_turn_good:
            out["unbound_same_turn_anaphor"] = True
            return out
        anaphor_nouns = [
            m.group(1).casefold()
            for m in _ANAPHOR_NOUN_RE.finditer(req)
            if m.group(1).casefold() not in _GENERIC_ANAPHOR_NOUNS
        ]
        matched = [r for r in reversed(same_turn_good) if _record_matches_anaphor_nouns(r, anaphor_nouns)]
        latest_good = matched[0] if matched else same_turn_good[-1]

    if is_history_qa:
        if re.search(r"\bwhat\s+did\s+(?:i|we)\s+(?:just\s+)?ask\b", req, re.I):
            preceding = list(state.get("subrequest_results") or []) or all_runs
            if preceding:
                target_rec = preceding[-1]
                previous = target_rec.get("original_request") or target_rec.get("request")
                out["history_answer"] = f"Your previous request was: {previous}"
                out["referenced_run_ids"] = [target_rec["run_id"]] if target_rec.get("run_id") else []
            else:
                previous = next((m["content"] for m in reversed(state.get("messages") or []) if m.get("role") == "user"), None)
                out["history_answer"] = f"Your previous request was: {previous}" if previous else "There is no earlier request in this session."
            return out
        if all_runs or good_runs or state.get("subrequest_results"):
            if re.search(r"\b(?:fail|error|happen|time\s*out)\b", req, re.IGNORECASE):
                records = [p for run in all_runs for p in (run.get("subrequests") or [run])]
                records.extend(state.get("subrequest_results") or [])
                target_rec = next((r for r in reversed(records) if r.get("status") in {"failed", "cancelled"}), None)
                if not target_rec:
                    out["history_answer"] = "There is no recorded failed request in this session."
                    return out
                err = target_rec.get("error") or target_rec.get("stop_reason") or "no error details recorded"
                out["history_answer"] = (
                    f"The earlier request (`{target_rec.get('request', '')}`) did not complete. {err.rstrip('.')}."
                )
                if target_rec.get("run_id"):
                    out["referenced_run_ids"] = [target_rec["run_id"]]
                return out
            target_rec = latest_good
            if target_rec:
                sql_list = executed_sql(target_rec)
                db_name = target_rec.get("resolved_source") or target_rec.get("database") or state.get("active_db")
                tables = []
                for s in sql_list:
                    for m in re.finditer(r"\b(?:FROM|JOIN)\s+[`\"']?([A-Za-z_][A-Za-z0-9_.]*)", s, re.IGNORECASE):
                        if m.group(1) not in tables:
                            tables.append(m.group(1))
                if target_rec.get("run_id"):
                    out["referenced_run_ids"] = [target_rec["run_id"]]
                full_sql = "; ".join(sql_list)
                out["history_answer"] = (
                    f"Your previous query on `{db_name or 'workspace'}`"
                    + (f" (tables: {', '.join(f'`{t}`' for t in tables)})" if tables else "")
                    + f" ran:\n```sql\n{full_sql}\n```"
                )
                return out
        out["history_answer"] = "There is no executed SQL in this session yet."
        return out

    # Ambiguity check across distinct successful runs
    if len(good_runs) >= 2 and _AMBIGUOUS_PRIOR_RE.search(req):
        distinct = []
        seen_sigs = set()
        for r in reversed(good_runs):
            sig = (r.get("database") or r.get("resolved_source"), tuple(r.get("validated_sql") or r.get("sql") or []))
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                distinct.append(r)
            if len(distinct) >= 3:
                break
        if len(distinct) >= 2:
            req_lower = req.lower()
            matching = [
                r for r in distinct
                if any(
                    tok in req_lower
                    for tok in re.findall(r"[a-z0-9_]{3,}", (r.get("request") or "").lower())
                    if tok not in {"show", "list", "count", "how", "many", "the", "from", "with", "query", "rows"}
                )
            ]
            if len(matching) != 1:
                out["ambiguous_options"] = distinct
                return out
            latest_good = matching[0]

    if latest_good:
        if latest_good.get("run_id"):
            out["referenced_run_ids"] = [latest_good["run_id"]]
        out["resolved_source"] = latest_good.get("resolved_source") or latest_good.get("database")
        prior_filters = list(latest_good.get("resolved_filters") or [])
        if is_correction:
            new_filters = _extract_correction_filter(req)
            out["resolved_filters"] = new_filters or prior_filters
        else:
            out["resolved_filters"] = prior_filters
        out["prior_context"] = prior_run_context(latest_good, req, out["resolved_filters"])
    return out


def extract_result_bindings(record: dict) -> dict | None:
    """Extract structured entity/value role bindings from one verified read result."""
    if not isinstance(record, dict):
        return None
    grids = record.get("result_sets") or []
    if len(grids) != 1:
        return None
    grid = grids[0]
    columns = list(grid.get("columns") or [])
    rows = list(grid.get("rows") or [])
    if not columns:
        return None
    truncated = bool(record.get("truncated") or grid.get("truncated"))
    spec = record.get("spec") if isinstance(record.get("spec"), dict) else {}
    sql_candidates = record.get("validated_sql") or record.get("sql") or ([grid["sql"]] if grid.get("sql") else [])
    last_sql = sql_candidates[-1] if sql_candidates else ""

    def _trace_col_owner(scope: Scope, col_node: exp.Column, depth: int = 0) -> tuple[str, str] | None:
        if depth > 6 or col_node.is_star:
            return None
        tbl_key = (col_node.table or "").casefold()
        if tbl_key and tbl_key in scope.selected_sources:
            candidates = [scope.selected_sources[tbl_key][1]]
        elif not tbl_key and len(scope.selected_sources) == 1:
            candidates = [next(iter(scope.selected_sources.values()))[1]]
        else:
            candidates = [src for _, (_, src) in scope.selected_sources.items()]
        matches: list[tuple[str, str]] = []
        for src in candidates:
            if isinstance(src, exp.Table) and src.name:
                matches.append((src.name, col_node.name))
            elif isinstance(src, Scope) and isinstance(src.expression, exp.Select):
                for inner_sel in src.expression.selects:
                    alias_name = inner_sel.alias_or_name or ""
                    if alias_name.casefold() != col_node.name.casefold():
                        continue
                    inner_u = inner_sel.unalias()
                    if isinstance(inner_u, exp.Column) and not inner_u.is_star:
                        traced = _trace_col_owner(src, inner_u, depth + 1)
                        if traced:
                            matches.append(traced)
        return matches[0] if len(set(matches)) == 1 else None

    col_sources: dict[int, tuple[str, str]] = {}
    if last_sql:
        try:
            ast = parse_one(last_sql, read="sqlite")
            scopes = traverse_scope(ast)
            root = scopes[-1] if scopes else None
            if root and isinstance(root.expression, exp.Select):
                for idx, item in enumerate(root.expression.selects):
                    if idx >= len(columns):
                        break
                    u = item.unalias()
                    if isinstance(u, exp.Column) and not u.is_star:
                        traced = _trace_col_owner(root, u)
                        if traced:
                            col_sources[idx] = traced
        except SqlglotError:
            pass

    def _singular(name: str) -> str:
        low = name.casefold()
        return low[:-1] if len(low) > 3 and low.endswith("s") and not low.endswith("ss") else low

    roles: dict[str, dict] = {}

    def _add_role(role_key: str, table: str, col_name: str, col_idx: int) -> None:
        if not role_key:
            return
        entry = roles.setdefault(role_key, {"table": table, "columns": [], "values": {}})
        if col_name not in entry["columns"]:
            entry["columns"].append(col_name)
        entry["values"][col_name] = [r[col_idx] for r in rows[:5] if col_idx < len(r)]

    spec_entity = str(spec.get("entity") or "").strip()
    for idx, col_name in enumerate(columns):
        src_t, _ = col_sources.get(idx, ("", ""))
        low_col = str(col_name).casefold()
        if src_t:
            _add_role(src_t.casefold(), src_t, col_name, idx)
            sing = _singular(src_t)
            if sing != src_t.casefold():
                _add_role(sing, src_t, col_name, idx)
        if "_" in low_col:
            prefix, suffix = low_col.split("_", 1)
            if prefix not in {"count", "sum", "avg", "min", "max", "total", "movie_count"} and (
                suffix in {"id", "name", "first_name", "last_name", "title", "key", "code", "label"}
                or suffix.endswith(("_id", "_name"))
            ):
                _add_role(prefix, src_t or prefix, col_name, idx)
    if not roles and spec_entity:
        for idx, col_name in enumerate(columns):
            _add_role(spec_entity.casefold(), spec_entity, col_name, idx)
            sing = _singular(spec_entity)
            if sing != spec_entity.casefold():
                _add_role(sing, spec_entity, col_name, idx)

    sample_rows = [
        {col: r[i] for i, col in enumerate(columns) if i < len(r)}
        for r in rows[:10]
    ]
    value_type = "row_set"
    if len(columns) == 1 and len(rows) == 1 and not truncated:
        value_type = "scalar"
    elif roles and len(rows) >= 1:
        value_type = "entity_id"
    binding: dict[str, Any] = {
        "columns": columns,
        "row_count": len(rows),
        "truncated": truncated,
        "complete": not truncated,
        "sample_rows": sample_rows,
        "roles": roles,
        "value_type": value_type,
    }
    if value_type == "scalar":
        binding["scalar_value"] = rows[0][0]
    return binding


def prior_run_context(record: dict, request: str, filters: list[str]) -> dict:
    reuse_filters = bool(re.search(r"\b(?:same|those|previous|last)\s+filters?\b", request, re.I))
    context = {
        "run_id": record.get("run_id"),
        "request": record.get("request") or record.get("original_request"),
        "database": record.get("resolved_source") or record.get("database"),
        "validated_sql": record.get("validated_sql") or record.get("sql") or [],
        "actual_engine_sql": executed_sql(record),
        "spec": record.get("spec"),
        "db_fingerprint": record.get("db_fingerprint"),
        "resolved_filters": filters,
        "reuse_filters": reuse_filters and not _CORRECTION_RE.search(request),
    }
    grids = record.get("result_sets") or []
    if len(grids) == 1:
        context['read_result'] = (record.get('risk') == 'read' and not record.get('changed_tables')
                                  and not record.get('federated_dbs') and record.get('backend', 'sqlite') == 'sqlite')
        context["result_columns"] = grids[0].get("columns", [])
        context["result_truncated"] = bool(record.get("truncated") or grids[0].get("truncated"))
        if bindings := extract_result_bindings(record):
            context["result_bindings"] = bindings
        if NEXT_PAGE.fullmatch(request.strip()) and not record.get("federated_dbs") and record.get("backend", "sqlite") == "sqlite":
            context["page_rows"] = len(grids[0].get("rows") or [])
            context["business_definitions"] = record.get("business_definitions") or []
    if RESULT_SUBSET.match(request) and len(grids) == 1 and not (record.get("truncated") or grids[0].get("truncated")):
        grid = grids[0]
        context["displayed_result"] = {"columns": grid.get("columns", []), "rows": grid.get("rows", [])}
    return context


def is_unambiguous_single_table_count(
    request: str,
    visible_schema: dict | None,
    federated_dbs: list[str] | None = None,
) -> tuple[bool, str | None]:
    """Return (True, table_name) ONLY for an unfiltered single-table row count matching exactly 1 table."""
    if federated_dbs or not visible_schema:
        return False, None
    cleaned = count_question_text(request or "")
    if not cleaned or _COUNT_DISQUALIFIERS_RE.search(cleaned):
        return False, None
    non_index = [name for name, meta in visible_schema.items() if meta.get("kind") != "index"]
    if not non_index:
        return False, None

    for pat in _COUNT_PATTERNS:
        m = pat.match(cleaned)
        if not m:
            continue
        phrase = m.group("tbl").strip().lower()
        phrase = re.sub(r"^(?:all|the)\s+", "", phrase)
        if not phrase:
            continue
        phrase_under = re.sub(r"\s+", "_", phrase)
        matches = [
            name for name in non_index
            if phrase in table_name_forms(name) or phrase_under in table_name_forms(name)
        ]
        if len(matches) == 1:
            return True, matches[0]
    return False, None


def is_numeric_range_on_verified_column(request: str, visible_schema: dict | None) -> bool:
    """Return True for straightforward numeric range predicates on schema-verified numeric columns."""
    req = (request or "").strip()
    if not req or not visible_schema:
        return False
    # If quoted string literals appear, value spelling may matter -> don't skip inspection.
    if re.search(r"['\"`][^'\"`]+['\"`]", req):
        return False
    if not _NUMERIC_RANGE_RE.search(req):
        return False
    req_low = req.lower()
    req_tokens = set(re.findall(r"[a-z0-9_]+", req_low))
    for tbl_name, meta in visible_schema.items():
        if meta.get("kind") == "index":
            continue
        for col in meta.get("columns", []):
            cname = col["name"].lower()
            ctype = (col.get("type") or "").lower()
            is_num_type = any(tok in ctype for tok in _NUMERIC_TYPE_TOKENS)
            if not is_num_type:
                continue
            cname_space = cname.replace("_", " ")
            if cname in req_tokens or re.search(rf"\b{re.escape(cname_space)}\b", req_low):
                return True
    return False


def _column_looks_like_free_text(observation: dict) -> bool:
    if observation.get("status") != "observed":
        return False
    values = [str(v) for v in (observation.get("values") or []) if v is not None]
    if not values:
        return False
    avg_len = sum(len(v) for v in values) / len(values)
    avg_words = sum(len(v.split()) for v in values) / len(values)
    return avg_len >= 48 and avg_words >= 7


def _tables_fk_connected(src_table: str, dst_table: str, fks: list[dict]) -> bool:
    """Return True when src_table and dst_table are connected via 1 or more declared FK hops."""
    src = src_table.casefold()
    dst = dst_table.casefold()
    if src == dst:
        return True
    adj: dict[str, set[str]] = {}
    for fk in fks or ():
        a = (fk.get("from") or "").split(".", 1)[0].casefold()
        b = (fk.get("to") or "").split(".", 1)[0].casefold()
        if a and b:
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
    visited = {src}
    queue = [src]
    while queue:
        cur = queue.pop(0)
        if cur == dst:
            return True
        for nxt in adj.get(cur, ()):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return False


def verify_plan_evidence(
    plan_result,
    visible_schema: dict,
    observations: list[dict],
    state: dict,
) -> dict:
    """Deterministically verify plan proposals against metadata, observations, and structural roles."""
    ledger = list(state.get("evidence_ledger") or [])
    uncertainty = list(state.get("uncertainty") or [])
    candidates: list[dict] = []

    non_index_tables = {
        name: meta for name, meta in (visible_schema or {}).items()
        if meta.get("kind") != "index"
    }
    fks = declared_foreign_keys(non_index_tables)
    if non_index_tables:
        ledger.append({
            "source": "tier0_schema",
            "target": ", ".join(sorted(non_index_tables)[:12]),
            "finding": f"{len(non_index_tables)} visible relations, {len(fks)} declared foreign keys",
            "supports": ["schema_grounding"],
            "contradicts": [],
        })

    req_entity_raw = getattr(plan_result, "requested_entity", None)
    req_fact = getattr(plan_result, "requested_fact", None)
    req_table = resolve_table_name(req_entity_raw, non_index_tables) if req_entity_raw else None
    rationale = (getattr(plan_result, "entity_rationale", None) or "").strip()
    is_proxy = bool(getattr(plan_result, "is_proxy_only", False))
    interpretations = list(getattr(plan_result, "candidate_interpretations", None) or [])

    for obs in observations:
        target_col = f"{obs.get('table')}.{obs.get('column')}"
        matched = obs.get("matching") or []
        vals = obs.get("values") or []
        contradicts = []
        supports = []
        if obs.get("status") == "observed":
            if matched and not vals:
                contradicts.append(f"no_matching_values_for_{target_col}")
                uncertainty.append(f"No stored values in {target_col} matched {matched}.")
            elif vals:
                supports.append(f"observed_values_in_{target_col}")
            if _column_looks_like_free_text(obs):
                contradicts.append(f"free_text_only_{target_col}")
        elif obs.get("status") in {"unavailable", "budget_exhausted", "outside_visible_schema"}:
            contradicts.append(f"inspection_{obs.get('status')}_{target_col}")
        ledger.append({
            "source": "tier1_value_inspection",
            "target": target_col,
            "finding": f"status={obs.get('status')} values={vals[:5]}",
            "supports": supports,
            "contradicts": contradicts,
            "proxy_only": is_proxy or _column_looks_like_free_text(obs),
        })

    steps = list(getattr(plan_result, "steps", None) or [])
    cannot_do = getattr(plan_result, "cannot_do_reason", None)
    questions = list(getattr(plan_result, "questions", None) or [])
    if not (questions or steps or is_proxy or cannot_do) and len(interpretations) >= 2:
        options = "; ".join(interpretations[:4])
        questions = [f"Multiple interpretations match this request ({options}). Which one do you mean?"]

    if questions:
        return {
            "verdict": "clarify",
            "requested_entity": req_table or req_entity_raw,
            "requested_fact": req_fact,
            "uncertainty": uncertainty + interpretations,
            "evidence_ledger": ledger,
            "candidate_claims": candidates,
            "questions": questions,
            "cannot_do_reason": None,
            "stop_reason": "clarification_needed",
        }

    if is_proxy:
        reason = cannot_do or (
            "Available columns only provide topical text mentions or proxy clues rather than a verified structured attribute for the requested fact."
        )
        candidates.append({
            "id": "proxy_candidate",
            "entity": req_table or req_entity_raw or "unknown",
            "columns": [f"{o.get('table')}.{o.get('column')}" for o in observations],
            "status": "rejected",
            "reason": "text_only_proxy",
        })
        return {
            "verdict": "abstain",
            "requested_entity": req_table or req_entity_raw,
            "requested_fact": req_fact,
            "uncertainty": uncertainty or ["missing_structured_attribute"],
            "evidence_ledger": ledger,
            "candidate_claims": candidates,
            "questions": [],
            "cannot_do_reason": reason,
            "stop_reason": "insufficient_evidence",
        }

    # Check entity alignment between requested_entity and step.target_entity
    free_text_obs = [obs for obs in observations if _column_looks_like_free_text(obs)]
    non_text_obs = [
        obs for obs in observations
        if obs.get("status") == "observed" and not _column_looks_like_free_text(obs) and (obs.get("values") or [])
    ]
    proxy_gate_flagged = False
    if free_text_obs and steps and not cannot_do:
        free_text_tables_lower: set[str] = set()
        free_text_cols_lower: set[tuple[str, str]] = set()
        free_text_targets: list[str] = []
        for obs in free_text_obs:
            obs_tbl = resolve_table_name(obs.get("table"), non_index_tables) or obs.get("table") or ""
            obs_col = obs.get("column") or ""
            if obs_tbl:
                free_text_tables_lower.add(obs_tbl.lower())
            if obs_tbl and obs_col:
                free_text_cols_lower.add((obs_tbl.lower(), obs_col.lower()))
                free_text_targets.append(f"{obs_tbl}.{obs_col}")

        step_targets_only_free_text = True
        for step in steps:
            st_raw = getattr(step, "target_entity", None)
            st_tbl = resolve_table_name(st_raw, non_index_tables) if st_raw else req_table
            if st_tbl:
                if st_tbl.lower() not in free_text_tables_lower:
                    step_targets_only_free_text = False
                    break
            else:
                desc_low = (getattr(step, "description", None) or "").lower()
                other_tbls = [
                    t for t in non_index_tables
                    if t.lower() not in free_text_tables_lower
                    and re.search(rf"\b{re.escape(t.lower())}\b", desc_low)
                ]
                if other_tbls:
                    step_targets_only_free_text = False
                    break

        has_non_text_justification = bool(non_text_obs)
        if not has_non_text_justification and step_targets_only_free_text:
            text_blobs = " ".join(
                [rationale] + [str(getattr(s, "description", None) or "") for s in steps]
            ).lower()
            for tbl_name, tbl_meta in non_index_tables.items():
                if tbl_name.lower() not in free_text_tables_lower:
                    continue
                for col in tbl_meta.get("columns", []):
                    cname = (col.get("name") or "").lower()
                    if not cname or col.get("pk") or (tbl_name.lower(), cname) in free_text_cols_lower:
                        continue
                    cname_space = cname.replace("_", " ")
                    if re.search(rf"\b{re.escape(cname)}\b", text_blobs) or (
                        cname_space != cname and re.search(rf"\b{re.escape(cname_space)}\b", text_blobs)
                    ):
                        has_non_text_justification = True
                        break
                if has_non_text_justification:
                    break

        if step_targets_only_free_text and not has_non_text_justification and free_text_targets:
            proxy_gate_flagged = True
            targets_str = ", ".join(dict.fromkeys(free_text_targets))
            ledger.append({
                "source": "tier1_proxy_gate",
                "target": targets_str,
                "finding": (
                    f"Steps target only free-text column(s) ({targets_str}) without a verified non-text structured "
                    "column; treat results as topical text mentions / proxy only (not verified)."
                ),
                "supports": [],
                "contradicts": [f"proxy_only_{t}" for t in dict.fromkeys(free_text_targets)],
                "proxy_only": True,
            })
            uncertainty.append(
                f"Only free-text proxy column(s) ({targets_str}) were observed without structured attribute verification."
            )

    sql_plan_steps = [s for s in steps if getattr(s, "kind", "sql") == "sql"]
    # Map producer step id / result_name -> downstream consumer target tables referenced via result_ref.
    producer_consumers: dict[tuple[str, Any], list[str | None]] = {}
    for c_idx, c_step in enumerate(sql_plan_steps):
        c_ref = getattr(c_step, "result_ref", None)
        if c_ref is None:
            continue
        ref_d = c_ref.model_dump() if hasattr(c_ref, "model_dump") else (c_ref if isinstance(c_ref, dict) else {})
        c_ent_raw = getattr(c_step, "target_entity", None)
        c_tbl = resolve_table_name(c_ent_raw, non_index_tables) if c_ent_raw else req_table
        ref_id = ref_d.get("source_step_id")
        ref_name = str(ref_d.get("source_name") or "").strip()
        for p_step in sql_plan_steps[:c_idx]:
            p_id = getattr(p_step, "id", None)
            p_name = str(getattr(p_step, "result_name", None) or "").strip()
            if (ref_id is not None and p_id == ref_id) or (ref_name and p_name == ref_name):
                if p_id is not None:
                    producer_consumers.setdefault(("id", p_id), []).append(c_tbl)
                if p_name:
                    producer_consumers.setdefault(("name", p_name), []).append(c_tbl)

    for step in steps:
        if getattr(step, "kind", "sql") != "sql":
            continue
        step_ent_raw = getattr(step, "target_entity", None)
        step_table = resolve_table_name(step_ent_raw, non_index_tables) if step_ent_raw else None
        cand_status = "supported"
        cand_reason = "aligned_with_requested_entity"
        bound_consumer_tables = (
            producer_consumers.get(("id", getattr(step, "id", None)), [])
            + producer_consumers.get(("name", str(getattr(step, "result_name", None) or "").strip()), [])
        )
        producer_connected = bool(
            bound_consumer_tables
            and step_table
            and any(
                ct and (ct == step_table or _tables_fk_connected(ct, step_table, fks))
                for ct in bound_consumer_tables
            )
        )
        if req_table and step_table and req_table != step_table and not producer_connected:
            # Verify whether step_table is reachable from req_table via declared FKs (1 or more hops)
            connected = _tables_fk_connected(req_table, step_table, fks)
            if not connected or not rationale:
                cand_status = "rejected"
                cand_reason = f"entity_mismatch:{step_table}!={req_table}"
                ledger.append({
                    "source": "tier0_entity_gate",
                    "target": f"{step_table} vs {req_table}",
                    "finding": f"Step targets `{step_table}` while requested entity is `{req_table}` without verified entity-preserving rationale.",
                    "supports": [],
                    "contradicts": [f"step_{getattr(step, 'id', 1)}"],
                })
                candidates.append({
                    "id": f"step_{getattr(step, 'id', 1)}",
                    "entity": step_table,
                    "columns": [],
                    "status": cand_status,
                    "reason": cand_reason,
                })
                return {
                    "verdict": "abstain",
                    "requested_entity": req_table,
                    "requested_fact": req_fact,
                    "uncertainty": uncertainty + [f"Entity mismatch between `{req_table}` and `{step_table}`."],
                    "evidence_ledger": ledger,
                    "candidate_claims": candidates,
                    "questions": [],
                    "cannot_do_reason": (
                        f"The proposed plan targets `{step_table}` instead of the requested entity `{req_table}`, "
                        "and there is insufficient verified evidence tying that field to the requested entity."
                    ),
                    "stop_reason": "insufficient_evidence",
                }
        cand_entry = {
            "id": f"step_{getattr(step, 'id', 1)}",
            "entity": step_table or req_table or step_ent_raw or "",
            "columns": [],
            "status": cand_status,
            "reason": "text_only_proxy_caveat" if proxy_gate_flagged else cand_reason,
        }
        if proxy_gate_flagged:
            cand_entry["proxy_only"] = True
        candidates.append(cand_entry)

    if cannot_do:
        return {
            "verdict": "abstain",
            "requested_entity": req_table or req_entity_raw,
            "requested_fact": req_fact,
            "uncertainty": uncertainty,
            "evidence_ledger": ledger,
            "candidate_claims": candidates,
            "questions": [],
            "cannot_do_reason": cannot_do,
            "stop_reason": "insufficient_evidence",
        }

    return {
        "verdict": "execute",
        "requested_entity": req_table or req_entity_raw,
        "requested_fact": req_fact,
        "uncertainty": uncertainty,
        "evidence_ledger": ledger,
        "candidate_claims": candidates,
        "questions": [],
        "cannot_do_reason": None,
        "stop_reason": None,
    }


def _pk_columns(schema_entry: dict) -> set[str]:
    return {col["name"].lower() for col in schema_entry.get("columns", []) if col.get("pk")}


def _col_names(schema_entry: dict) -> set[str]:
    return {col["name"].lower() for col in schema_entry.get("columns", [])}


def _uses_metric_link(scope, schema, link) -> bool:
    """Check a key equality on the result's FROM path, including grouped CTEs."""
    entity = (link["entity_table"], link["entity_column"])
    fact = (link["fact_table"], link["fact_column"])
    keys = {entity, fact}
    if scope.set_operation_scopes:
        return all(_uses_metric_link(branch, schema, link) for branch in scope.set_operation_scopes)

    def equals_keys(condition):
        if isinstance(condition, exp.Paren):
            return equals_keys(condition.this)
        if isinstance(condition, exp.And):
            return equals_keys(condition.this) or equals_keys(condition.expression)
        if isinstance(condition, exp.Or):
            return equals_keys(condition.this) and equals_keys(condition.expression)
        if isinstance(condition, exp.EQ) and all(isinstance(side, exp.Column) for side in
                                                  (condition.this, condition.expression)):
            return {column_owner(scope, side, schema) for side in (condition.this, condition.expression)} == keys
        return False

    joins = scope.expression.args.get("joins") or []
    for join in joins:
        if equals_keys(join.args.get("on")):
            return True
        if len(scope.selected_sources) == 2 and entity[1].casefold() == fact[1].casefold() and any(
            ident.name.casefold() == entity[1].casefold() for ident in join.args.get("using") or []
        ):
            if {column_owner(scope, exp.column(entity[1], table=alias), schema)
                    for alias in scope.selected_sources} == keys:
                return True
    where = scope.expression.args.get("where")
    if where and equals_keys(where.this):
        return True
    # A correlated EXISTS/NOT EXISTS equality associates the metric in a subquery
    # scope; inner references resolve in the subquery, outer ones in this scope.
    for sub in traverse_scope(scope.expression):
        if sub is scope:
            continue
        for node in walk_in_scope(sub.expression):
            if isinstance(node, exp.EQ) and all(isinstance(side, exp.Column)
                                                for side in (node.this, node.expression)):
                owners = {column_owner(sub, side, schema) or column_owner(scope, side, schema)
                          for side in (node.this, node.expression)}
                if owners == keys:
                    return True
    return any(isinstance(source, Scope) and _uses_metric_link(source, schema, link)
               for _, source in scope.selected_sources.values())


def _conjunctive_equalities(expr: exp.Expression | None) -> list[exp.EQ]:
    """Collect top-level conjunctive equality predicates without descending into OR/NOT/subqueries."""
    if expr is None:
        return []
    eqs: list[exp.EQ] = []
    stack = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, exp.Paren):
            stack.append(node.this)
        elif isinstance(node, exp.And):
            stack.append(node.left)
            stack.append(node.right)
        elif isinstance(node, exp.EQ):
            eqs.append(node)
    return eqs


def _has_conjunctive_fk_equality(
    select: exp.Select,
    alias_map: dict[str, str],
    child_low: str,
    parent_low: str,
    child_cols: set[str],
    parent_cols: set[str],
    required_pairs: set[tuple[str, str]],
    info_map: dict[str, Any] | None = None,
) -> bool:
    """Verify every component of the child->parent FK is equated conjunctively in ON/WHERE."""
    if not required_pairs:
        return False
    pred_roots = [select.args.get("where")]
    for join in select.args.get("joins") or []:
        if (join.args.get("kind") or "").upper() == "CROSS":
            return False
        pred_roots.append(join.args.get("on"))
    eq_nodes = [eq for root in pred_roots for eq in _conjunctive_equalities(root)]

    def _side_owner_col(node: exp.Expression) -> tuple[str | None, str | None]:
        if not isinstance(node, exp.Column):
            return None, None
        col = node.name.lower()
        if node.table:
            alow = node.table.lower()
            tbl = alias_map.get(alow)
            info = (info_map or {}).get(alow)
            mapped_col = info.col_to_base.get(col, col) if info else col
            return (tbl.lower() if tbl else None), mapped_col
        in_child = col in child_cols
        in_parent = col in parent_cols
        if in_child and not in_parent:
            return child_low, col
        if in_parent and not in_child:
            return parent_low, col
        return None, None

    matched: set[tuple[str, str]] = set()
    for eq in eq_nodes:
        t1, c1 = _side_owner_col(eq.left)
        t2, c2 = _side_owner_col(eq.right)
        if t1 == child_low and t2 == parent_low and c1 and c2:
            matched.add((c1, c2))
        elif t2 == child_low and t1 == parent_low and c1 and c2:
            matched.add((c2, c1))
    return required_pairs <= matched


def _equated_group_pairs(
    select: exp.Select,
    alias_map: dict[str, str],
    non_index: dict,
    info_map: dict[str, Any] | None = None,
) -> set[tuple[str, str]]:
    """Return (table_low, col_low) pairs in GROUP BY plus columns proved equal to them via conjunctive EQ."""
    group_clause = select.args.get("group")
    if group_clause is None:
        return set()
    cols_by_tbl = {t.lower(): _col_names(non_index[t]) for t in alias_map.values() if t in non_index}

    def _owner_col(node: exp.Expression) -> tuple[str | None, str | None]:
        if not isinstance(node, exp.Column):
            return None, None
        cname = node.name.lower()
        if node.table:
            alow = node.table.lower()
            tbl = alias_map.get(alow)
            info = (info_map or {}).get(alow)
            mapped = info.col_to_base.get(cname, cname) if info else cname
            return (tbl.lower() if tbl else None), mapped
        owners = [t for t, cset in cols_by_tbl.items() if cname in cset]
        return (owners[0], cname) if len(owners) == 1 else (None, None)

    seeds: set[tuple[str, str]] = set()
    for g_expr in group_clause.expressions:
        t, c = _owner_col(g_expr)
        if t and c:
            seeds.add((t, c))
    if not seeds:
        return set()

    adj: dict[tuple[str, str], set[tuple[str, str]]] = {}
    pred_roots = [select.args.get("where")]
    for join in select.args.get("joins") or []:
        if (join.args.get("kind") or "").upper() != "CROSS":
            pred_roots.append(join.args.get("on"))
    for eq in [e for r in pred_roots for e in _conjunctive_equalities(r)]:
        p1 = _owner_col(eq.left)
        p2 = _owner_col(eq.right)
        if p1[0] and p2[0]:
            adj.setdefault(p1, set()).add(p2)
            adj.setdefault(p2, set()).add(p1)

    visited = set(seeds)
    queue = list(seeds)
    while queue:
        cur = queue.pop(0)
        for nxt in adj.get(cur, ()):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return visited


def _direct_fact_key_satisfies_link(
    root: Scope,
    schema: dict,
    step: dict,
    req_table: str | None,
    link: dict,
) -> bool:
    """True when a declared/complete child->parent FK metric or self-join is computed on the child FK without unneeded parent columns."""
    entity_t = link.get("entity_table")
    entity_c = link.get("entity_column")
    fact_t = link.get("fact_table")
    fact_c = link.get("fact_column")
    if not (entity_t and entity_c and fact_t and fact_c):
        return False
    if entity_t == req_table or step.get("include_unmatched"):
        return False
    if link.get("source") != "declared_fk" and link.get("coverage") not in {"declared", "complete"}:
        return False
    # If the step itself predicates, groups, or sorts on non-key columns of entity_t, keep requiring the join.
    for item in [*(step.get("predicates") or []), *(step.get("group_by") or []), *(step.get("order_by") or [])]:
        if isinstance(item, dict) and item.get("table") == entity_t and item.get("column") != entity_c:
            return False
    all_scopes = traverse_scope(root.expression)
    used_tables = {
        real
        for sc in all_scopes
        for _, (_, src) in sc.selected_sources.items()
        if isinstance(src, exp.Table) and (real := relation_name(src, schema))
    }
    if entity_t in used_tables or fact_t not in used_tables:
        return False
    target_pair = (fact_t, fact_c)
    for sc in all_scopes:
        for col_node in walk_in_scope(sc.expression):
            if isinstance(col_node, exp.Column) and column_owner(sc, col_node, schema) == target_pair:
                if col_node.find_ancestor(exp.Count, exp.Group, exp.Join, exp.Select) is not None:
                    return True
    return False


def verify_sql_evidence(
    expressions: list[exp.Expression],
    visible_schema: dict,
    state: dict, *, witness=None, repair=None,
) -> tuple[bool, str | None]:
    """Structural AST check for wrong-entity filters, 1-to-many join fanout, and redundant joins."""
    if state.get("intent") != "data_question":
        return True, None
    if len(expressions) != 1:
        return False, "Return only one SELECT or WITH query for this result. Do not add separate checks or follow-up queries."
    if not visible_schema:
        return True, None
    non_index = {name: meta for name, meta in visible_schema.items() if meta.get("kind") != "index"}
    if not non_index:
        return True, None

    plan = state.get("plan") or []
    step = plan[state.get("step_index", 0)] if plan else {}
    threshold_facts = {item['column']['table'] for item in step.get('having') or []
                       if item['aggregate'] == 'COUNT' and item['column']['column'] == '*'}
    if len(plan) <= 1:
        threshold_facts.update(table for table, _ in requested_group_minimums(grounding_text(state), non_index))
    projected_counts = {item['table'] for item in step.get('aggregates') or []
                        if item['function'] == 'COUNT' and item['column'] == '*' and not item.get('distinct')}
    links = [*(step.get('metric_relationships') or []), *(step.get('required_joins') or [])]
    req_entity_raw = step.get("target_entity") or state.get("requested_entity")
    req_table = resolve_table_name(req_entity_raw, non_index) if req_entity_raw else None
    fks = declared_foreign_keys(non_index)
    # (child_table_lower, parent_table_lower)
    fk_pairs = {
        (fk["from"].split(".", 1)[0].lower(), fk["to"].split(".", 1)[0].lower()): (
            fk["from"].split(".", 1)[1].lower(),
            fk["to"].split(".", 1)[1].lower(),
        )
        for fk in fks
        if "." in fk["from"] and "." in fk["to"]
    }

    stated_table = req_table
    if not stated_table and not step.get("fast_count"):
        request = state.get("user_request") or ""
        named = re.search(r"\bwhich\s+(?:the\s+)?([\w]+)(?:\s+(?:names?|ids?|titles?|codes?))?\s+(?:has|have|had) no\b",
                          request, re.I)
        stated_table = resolve_table_name(named[1], non_index) if named else None
        if not stated_table and (single_field := requested_only_column(request, non_index)):
            stated_table = single_field[0]
        if not stated_table:
            mentioned = [name for name in non_index if any(
                re.search(rf"\b{re.escape(form)}\b", request, re.I) for form in table_name_forms(name)
            )]
            if len(mentioned) == 1:
                stated_table = mentioned[0]
    stated_names = table_name_forms(stated_table) if stated_table else set()
    scalar_percentage = (len(plan) <= 1 and state.get("backend", "sqlite") == "sqlite"
                         and not state.get("federated_dbs") and requests_scalar_percentage(state.get("user_request") or ""))
    percentage_cohort = requested_percentage_cohorts(state["user_request"], non_index) if scalar_percentage else None
    prior = state.get('prior_run') or {}
    inherits_product = prior.get('filter_refinement') and prior.get('database') == state.get('target_db')
    product = None if inherits_product else step.get("amount_product")
    if not product:
        # Glossary amount-product rules apply in both flows; no database name is special-cased.
        req_and_clar = ((prior.get('request') or '') if inherits_product else
                        " ".join([state.get("user_request") or "", *(state.get("clarifications") or [])]))
        _, product = match_glossary_amount_product(
            req_and_clar,
            state.get("target_db"),
            non_index,
        )

    for expr in expressions:
        try:
            scopes = traverse_scope(expr)
            tables = result_tables(scopes[-1], non_index) if scopes else set()
            if req_table and req_table not in tables and not (percentage_cohort and percentage_cohort.entity == req_table):
                return False, (
                    f"Evidence gate rejected SQL: requested entity `{req_table}` is missing from the outer "
                    f"FROM/JOIN sources (found only {', '.join(sorted(tables)) or 'empty'}). "
                    f"Join `{req_table}` directly in the outer query alongside any CTEs/tables instead of selecting only foreign-key IDs."
                )
            diagnosis = {}
            error = scopes and branch_diagnosis(scopes[-1], non_index, step, req_table, diagnosis)
            if diagnosis.get("edges") and (repair or (error and witness is not None)):
                shape = branch_shape(scopes[-1], non_index, step, diagnosis, repaired=bool(repair))
                diagnosis["shape"] = json.dumps(shape, sort_keys=True) if shape else None
            if error:
                if witness is not None:
                    witness.update(diagnosis)
                return False, error
            if repair and (not diagnosis.get("shape") or diagnosis["shape"] == repair["shape"]
                           or json.dumps(diagnosis["edges"], sort_keys=True) != json.dumps(repair["edges"], sort_keys=True)):
                return False, "Repair must independently aggregate each branch by the complete key."
            for link in [*step.get("metric_relationships", []), *step.get("required_joins", [])]:
                if not scopes or (
                    not _uses_metric_link(scopes[-1], non_index, link)
                    and not _direct_fact_key_satisfies_link(scopes[-1], non_index, step, req_table, link)
                ):
                    return False, (f"Join {link['entity_table']}.{link['entity_column']} to "
                                    f"{link['fact_table']}.{link['fact_column']} to associate the metric "
                                    "with the requested result entity.")
            proof = step.get("contribution_proof") or {}
            if proof.get("kind") == "shared_hub":
                e_links = proof.get("entity_links") or []
                f_links = proof.get("fact_links") or []
                via_hub = bool(scopes) and all(
                    any(_uses_metric_link(sc, non_index, lnk) for sc in scopes) for lnk in (*e_links, *f_links)
                )
                direct_equiv = (
                    bool(scopes)
                    and len(e_links) == 1
                    and len(f_links) == 1
                    and e_links[0].get("entity_table") == f_links[0].get("entity_table")
                    and e_links[0].get("entity_column") == f_links[0].get("entity_column")
                    and _uses_metric_link(
                        scopes[-1],
                        non_index,
                        {
                            "entity_table": e_links[0]["fact_table"],
                            "entity_column": e_links[0]["fact_column"],
                            "fact_table": f_links[0]["fact_table"],
                            "fact_column": f_links[0]["fact_column"],
                        },
                    )
                )
                if not (via_hub or direct_equiv) and e_links and f_links:
                    return False, (
                        f"Join {e_links[0]['fact_table']}.{e_links[0]['fact_column']} to "
                        f"{f_links[0]['fact_table']}.{f_links[0]['fact_column']} (or via {proof.get('hub_table')}) "
                        "to associate the metric with the requested result entity."
                    )
            if proof.get("kind") == "semi_join_cohort":
                # Never permit additive SUM/AVG over an undeclared cohort table (prevents M:N fanout).
                c_fact = proof.get("fact_table")
                if c_fact and scopes:
                    for sc in scopes:
                        for agg_node in sc.expression.find_all((exp.Sum, exp.Avg)):
                            for col_node in agg_node.find_all(exp.Column):
                                if column_owner(sc, col_node, non_index) and column_owner(sc, col_node, non_index)[0] == c_fact:
                                    return False, (
                                        f"Avoid additive SUM/AVG over undeclared cohort table `{c_fact}`; "
                                        "use EXISTS/NOT EXISTS/EXCEPT or COUNT(DISTINCT)."
                                    )
                    cohort_link = {
                        "entity_table": proof.get("entity_table"),
                        "entity_column": proof.get("entity_column"),
                        "fact_table": proof.get("fact_table"),
                        "fact_column": proof.get("fact_column"),
                    }
                    if not any(_uses_metric_link(sc, non_index, cohort_link) for sc in scopes):
                        return False, (
                            f"Join {cohort_link['entity_table']}.{cohort_link['entity_column']} to "
                            f"{cohort_link['fact_table']}.{cohort_link['fact_column']} inside EXISTS/NOT EXISTS/EXCEPT "
                            "or a deduplicated lookup."
                        )
            projected_cols = _projected_columns(scopes[-1], non_index) if scopes else set()
            group_clause = scopes[-1].expression.args.get("group") if scopes else None
            grouped_tables = {
                owner[0]
                for g in (group_clause.expressions if group_clause else ())
                if isinstance(g_expr := g.unnest(), exp.Column)
                and (owner := column_owner(scopes[-1], g_expr, non_index))
            }
            rel_links = step.get("metric_relationships") or []
            _outer_is_scalar_count = (
                bool(scopes)
                and not group_clause
                and not step.get("group_by")
                and len(scopes[-1].expression.selects or ()) == 1
                and isinstance(scopes[-1].expression.selects[0].unalias().unnest(), exp.Count)
            )
            for link in rel_links:
                if not scalar_percentage and not _outer_is_scalar_count and not any(
                    table == link["entity_table"] for table, _ in projected_cols
                ):
                    linked_children = {
                        lnk["fact_table"] for lnk in rel_links
                        if lnk.get("entity_table") == link["entity_table"]
                    }
                    grouped_dim = (
                        grouped_tables
                        & {table for table, _ in projected_cols}
                        & linked_children
                    ) - {link["entity_table"]}
                    # When SQL groups and projects a linked dimension/fact table itself without
                    # grouping by entity_table (e.g. top N genres by movie count / genre comparison),
                    # that grouped dimension column defines the row grain.
                    if grouped_dim and link["entity_table"] not in grouped_tables:
                        continue
                    return False, f"Return an identifying column from {link['entity_table']} alongside the chosen metric."
            requirement_error = check_read_requirements(scopes, non_index, state, step, stated_table, stated_names,
                                                        percentage_cohort=percentage_cohort)
            if requirement_error:
                return False, requirement_error
        except OptimizeError as exc:
            return False, f"Could not resolve SQL scope: {exc}."
        for scope in scopes:
            select = scope.expression
            if not isinstance(select, exp.Select):
                continue
            if error := sibling_aggregate_fanout(scope, non_index):
                return False, FanoutStop(error)
            alias_map, info_map = resolve_scope_sources(scope, non_index, fk_pairs)
            if derived_err := unreduced_derived_fanout_error(select, info_map, non_index):
                return False, FanoutStop(derived_err)
            sel_tables = list(alias_map.values())
            if not sel_tables:
                continue

            # 1. Wrong-entity check (structural):
            # If requested_entity resolves to req_table in schema:
            if req_table and req_table in sel_tables:
                where = select.args.get("where")
                if where is not None and len(sel_tables) >= 2:
                    req_cols = _col_names(non_index[req_table])
                    filters = {owner for col in walk_in_scope(where) if isinstance(col, exp.Column)
                               and (owner := column_owner(scope, col, non_index))}
                    filtered_req_cols = {col.lower() for owner, col in filters if owner == req_table}
                    planned_filters = {(p["table"], p["column"]) for p in step.get("predicates") or []}
                    step_links = [*(step.get("metric_relationships") or []), *(step.get("required_joins") or [])]
                    req_identity = {col.casefold() for _, col in _entity_identity(non_index, req_table, step_links)}
                    for owner, column in sorted(filters):
                        cname = column.lower()
                        # Ignore join predicates or PK/FK columns; focus on attribute columns shared by both entities
                        if (
                            owner != req_table
                            and (owner, column) not in planned_filters
                            and cname in req_cols
                            and cname not in filtered_req_cols
                            and cname not in _pk_columns(non_index[req_table])
                            and cname not in req_identity
                            and not any(
                                fk_col == cname and child == owner.lower() and parent == req_table.lower()
                                for (child, parent), (fk_col, _) in fk_pairs.items()
                            )
                        ):
                            return (
                                False,
                                f"Evidence gate rejected filter on `{owner}.{column}`: "
                                f"requested entity `{req_table}` has its own `{column}` column.",
                            )

            # 2. Redundant join check:
            joins = select.args.get("joins") or []
            if joins:
                # Collect column references outside each join's own ON clause
                has_unqualified_star = any(
                    isinstance(proj, exp.Star) or (isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star) and not proj.table)
                    for proj in (select.expressions or [])
                )
                for join in joins:
                    if not isinstance(join.this, exp.Table):
                        continue
                    jt_name = join.this.name
                    jt_real = alias_map.get(join.this.alias_or_name.lower())
                    if not jt_real:
                        continue
                    jt_aliases = {jt_name.lower(), jt_real.lower()}
                    if join.this.alias:
                        jt_aliases.add(join.this.alias.lower())

                    # Skip if SELECT * (unqualified) or SELECT alias.*
                    if has_unqualified_star or any(
                        isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star)
                        and proj.table and proj.table.lower() in jt_aliases
                        for proj in (select.expressions or [])
                    ):
                        continue

                    join_on = join.args.get("on")
                    used_outside_on = False
                    for col_node in walk_in_scope(select):
                        if not isinstance(col_node, exp.Column):
                            continue
                        # Check parent chain to see if col_node is inside join_on
                        cur = col_node.parent
                        in_this_on = False
                        while cur is not None and cur is not select:
                            if cur is join_on:
                                in_this_on = True
                                break
                            cur = cur.parent
                        if in_this_on:
                            continue
                        if col_node.table and col_node.table.lower() in jt_aliases:
                            used_outside_on = True
                            break
                        if not col_node.table and jt_real in non_index and col_node.name.lower() in _col_names(non_index[jt_real]):
                            # Unqualified column could belong to joined table if not in base table
                            other_cols = set()
                            for t in sel_tables:
                                if t.lower() != jt_real.lower() and t in non_index:
                                    other_cols |= _col_names(non_index[t])
                            if col_node.name.lower() not in other_cols:
                                used_outside_on = True
                                break

                    if not used_outside_on:
                        is_left = (join.args.get("side") or "").upper() == "LEFT"
                        # Also redundant if FK points from another table in select to jt_real's PK
                        fk_to_pk = any(
                            parent == jt_real.lower() and child in {t.lower() for t in sel_tables if t.lower() != jt_real.lower()}
                            for child, parent in fk_pairs
                        )
                        if is_left or fk_to_pk:
                            return (
                                False,
                                f"Redundant join to `{jt_real}`: no columns from `{jt_real}` are selected or filtered.",
                            )

            # 3. 1-to-many join fanout check (parent P joined to child C, including CTE/derived sources):
            if len(sel_tables) >= 2:
                sel_lower_set = {t.lower() for t in sel_tables}
                equated_groups = _equated_group_pairs(select, alias_map, non_index, info_map)
                for (child_low, parent_low), (child_key, parent_key) in fk_pairs.items():
                    if child_low not in sel_lower_set or parent_low not in sel_lower_set:
                        continue
                    parent_real = next((t for t in sel_tables if t.lower() == parent_low), parent_low)
                    child_real = next((t for t in sel_tables if t.lower() == child_low), child_low)
                    parent_cols = _col_names(non_index[parent_real]) if parent_real in non_index else set()
                    child_alias_low = next((a for a, t in alias_map.items() if t.lower() == child_low), None)
                    child_info = info_map.get(child_alias_low) if child_alias_low else None
                    child_cols = (
                        set(child_info.col_to_base.values())
                        if (child_info and not child_info.is_base_table and child_info.col_to_base)
                        else (_col_names(non_index[child_real]) if child_real in non_index else set())
                    )
                    parent_pks = _pk_columns(non_index[parent_real]) if parent_real in non_index else set()
                    child_pks = (
                        set(child_info.effective_pks)
                        if (child_info and child_info.effective_pks)
                        else (_pk_columns(non_index[child_real]) if child_real in non_index else set())
                    )
                    fk_pairs_for_link = {
                        (fk["from"].split(".", 1)[1].lower(), fk["to"].split(".", 1)[1].lower())
                        for fk in fks
                        if fk["from"].split(".", 1)[0].lower() == child_low
                        and fk["to"].split(".", 1)[0].lower() == parent_low
                    } or {(child_key.lower(), parent_key.lower())}
                    other_child_pks = child_pks - {ck for ck, _ in fk_pairs_for_link}
                    group_cols_on_child = {c for t, c in equated_groups if t == child_low}
                    other_tables_safe = True
                    for other_low in sel_lower_set - {child_low, parent_low}:
                        other_real = next((t for t in sel_tables if t.lower() == other_low), other_low)
                        other_pks = _pk_columns(non_index[other_real]) if other_real in non_index else set()
                        other_cols = _col_names(non_index[other_real]) if other_real in non_index else set()
                        other_fk_pairs = {
                            (fk["from"].split(".", 1)[1].lower(), fk["to"].split(".", 1)[1].lower())
                            for fk in fks
                            if fk["from"].split(".", 1)[0].lower() == child_low
                            and fk["to"].split(".", 1)[0].lower() == other_low
                        }
                        # Extra tables must be unique N:1 parent lookups of child, with no other 1:N child hanging off parent/child
                        has_child_fanout = any(
                            c2 == other_low and p2 in {parent_low, child_low}
                            for (c2, p2) in fk_pairs
                        )
                        if (
                            not other_fk_pairs
                            or not other_pks
                            or not other_pks <= {pk for _, pk in other_fk_pairs}
                            or has_child_fanout
                            or not _has_conjunctive_fk_equality(
                                select, alias_map, child_low, other_low, child_cols, other_cols, other_fk_pairs, info_map
                            )
                        ):
                            other_tables_safe = False
                            break
                    fk_proved = _has_conjunctive_fk_equality(
                        select, alias_map, child_low, parent_low, child_cols, parent_cols, fk_pairs_for_link, info_map
                    )
                    unique_sources = (len(scope.selected_sources) == len(sel_tables) == len(sel_lower_set)
                                      and other_tables_safe and fk_proved)
                    grouped_at_unique_child_slice = (
                        unique_sources and bool(other_child_pks) and other_child_pks <= group_cols_on_child
                    )
                    fact_lookup = (
                        unique_sources and bool(parent_pks) and parent_pks <= {pk for _, pk in fk_pairs_for_link}
                    )
                    child_unique_to_parent = bool(child_pks) and not other_child_pks and fk_proved
                    if child_unique_to_parent:
                        continue

                    # Inspect aggregates in SELECT projections (not inside subqueries)
                    for agg in select.find_all((exp.Count, exp.Sum, exp.Avg)):
                        # Ignore aggregates belonging to nested subqueries
                        if agg.find_ancestor(exp.Select) is not select:
                            continue
                        if isinstance(agg, exp.Count):
                            inner = agg.this
                            is_distinct = isinstance(inner, exp.Distinct)
                            if is_distinct:
                                continue
                            # Unmitigated COUNT(*) or COUNT(parent.col) when counting parent rows across 1:N join
                            target_is_star = isinstance(inner, exp.Star) or inner is None or isinstance(inner, exp.Literal)
                            in_having = agg.find_ancestor(exp.Having) is not None
                            counted_facts = threshold_facts if in_having else projected_counts
                            if (target_is_star and counted_facts == {child_real}
                                    and grouped_fact_count_preserves_grain(scope, non_index, child_real, links)):
                                continue
                            if in_having and target_is_star and counted_facts:
                                from agent.verification.contributions import count_preserves_fact_minimum
                                from agent.sql_constraints import _group_items

                                if any(
                                    cf == parent_real or any(
                                        (cf.lower(), parent_low) in fk_pairs or (child_low, cf.lower()) in fk_pairs
                                        for cf_item in (cf,)
                                    )
                                    for cf in counted_facts
                                ) and all(
                                    count_preserves_fact_minimum(
                                        scope, agg, cf, non_index, links, column_owner, relation_name, _entity_identity, _group_items
                                    )
                                    for cf in counted_facts
                                ):
                                    continue
                            target_is_parent = False
                            if isinstance(inner, exp.Column):
                                tbl = alias_map.get(inner.table.lower()) if inner.table else None
                                if tbl and tbl.lower() == parent_low:
                                    target_is_parent = True
                            if target_is_star or target_is_parent:
                                has_group = select.args.get("group") is not None
                                # If there is no GROUP BY (grand total) or requested_entity is the parent, fanout inflates the count!
                                if (not req_table and not has_group) or (req_table and req_table.lower() == parent_low):
                                    return (
                                        False,
                                        FanoutStop(f"Join fanout risk: joining parent `{parent_real}` to child `{child_real}` inflates `COUNT`. "
                                        f"Use `COUNT(DISTINCT {parent_real}.{next(iter(parent_pks), 'id')})` or pre-aggregate `{child_real}`."),
                                    )
                        elif isinstance(agg, (exp.Sum, exp.Avg)):
                            inner = agg.this
                            if isinstance(inner, exp.Distinct) or grouped_at_unique_child_slice:
                                continue
                            if fact_lookup:
                                if product and {col[0] for col in product} == {child_real, parent_real} and amount_product_sum(
                                    scope, agg, non_index, product
                                ):
                                    continue
                                if not product and {"avg", "average", "mean"}.intersection(words(grounding_text(state))) and fact_product_mean(
                                    scope, agg, non_index, child_real, parent_real, column_owner, _column_not_null, _is_numeric_col
                                ):
                                    continue
                            for col_node in agg.find_all(exp.Column):
                                owner = alias_map.get(col_node.table.lower()) if col_node.table else None
                                cname = col_node.name.lower()
                                is_parent_col = (
                                    (owner and owner.lower() == parent_low)
                                    or (not owner and cname in parent_cols and cname not in child_cols)
                                )
                                if is_parent_col:
                                    return (
                                        False,
                                        FanoutStop(f"Join fanout risk: `{agg.sql_name()}({col_node.sql()})` on parent `{parent_real}` "
                                        f"is inflated by 1-to-many join with `{child_real}`. Pre-aggregate `{child_real}` in a CTE first."),
                                    )

    return True, None


def compute_plan_hash(
    target_db: str | None,
    backend: str | None,
    step_sql: list[str] | None,
    sandbox_effects: list[str] | None,
    revision_rounds: int = 0,
) -> str:
    payload = json.dumps(
        {
            "target_db": target_db or "",
            "backend": backend or "sqlite",
            "step_sql": list(step_sql or []),
            "sandbox_effects": list(sandbox_effects or []),
            "revision_rounds": int(revision_rounds or 0),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _extract_numbers(text: str) -> set[str]:
    nums: set[str] = set()
    for raw in re.findall(r"(?<![A-Za-z_])(-?\d+(?:,\d{3})*(?:\.\d+)?)(?![A-Za-z_])", text or ""):
        clean = raw.replace(",", "")
        try:
            val = float(clean)
            if val.is_integer():
                nums.add(str(int(val)))
            else:
                nums.add(str(val))
        except ValueError:
            pass
    return nums


def validate_narration(
    message: str,
    results: dict | None,
    evidence_ledger: list[dict] | None = None,
) -> tuple[bool, str | None]:
    """Guard LLM narration against zero-row contradictions, invented numbers, proxy promotion, and truncation overclaims."""
    text = (message or "").strip()
    if not text:
        return False, "empty_narration"
    res = results or {}
    result_sets = list(res.get("result_sets") or [])
    if not result_sets and res.get("columns") is not None:
        result_sets = [{
            "columns": res.get("columns") or [],
            "rows": res.get("rows") or [],
            "truncated": bool(res.get("truncated")),
        }]

    total_rows = sum(len(rs.get("rows") or []) for rs in result_sets)
    has_columns = any(rs.get("columns") for rs in result_sets)

    # 1. Zero-row contradiction guard
    if has_columns and total_rows == 0:
        if re.search(
            r"\b(?:found|returned|there\s+(?:are|were|is)|total\s+(?:of|is)|count\s+(?:of|is)|matched)\s+[1-9]\d*(?:,\d{3})*\b",
            text,
            re.IGNORECASE,
        ):
            return False, "zero_row_contradiction"
        # Also reject claiming non-zero numeric findings unless negated/zero-qualified
        if not re.search(r"\b(?:0|zero|no\s+rows|no\s+matching|none|empty|no\s+records|no\s+results)\b", text, re.IGNORECASE):
            if _extract_numbers(text) - {"0"}:
                return False, "zero_row_contradiction"

    # 2. Invented number guard
    allowed_nums: set[str] = {"0", "1"}
    for rs in result_sets:
        rows = rs.get("rows") or []
        cols = rs.get("columns") or []
        allowed_nums.add(str(len(rows)))
        allowed_nums.add(str(len(cols)))
        for col in cols:
            allowed_nums |= _extract_numbers(str(col))
        for row in rows:
            for cell in row:
                allowed_nums |= _extract_numbers(str(cell))
    for eff in res.get("effects") or []:
        allowed_nums |= _extract_numbers(str(eff))
    for entry in evidence_ledger or []:
        allowed_nums |= _extract_numbers(str(entry.get("finding", "")))

    mentioned_nums = _extract_numbers(text)
    invented = mentioned_nums - allowed_nums
    if invented:
        return False, f"invented_numbers:{','.join(sorted(invented)[:5])}"

    # 3. Proxy promotion guard
    has_proxy = any(bool(entry.get("proxy_only")) for entry in (evidence_ledger or []))
    if has_proxy and not re.search(r"\b(?:proxy|mention|text|tag|not\s+verified|topical|caveat)\b", text, re.IGNORECASE):
        return False, "proxy_promotion"

    # 4. Truncated preview completeness overclaim guard
    any_truncated = bool(res.get("truncated")) or any(bool(rs.get("truncated")) for rs in result_sets)
    if any_truncated:
        if re.search(r"\b(?:all\s+(?:rows|records|results)|complete\s+list|entire\s+(?:table|dataset)|every\s+single)\b", text, re.IGNORECASE):
            if not re.search(r"\b(?:truncat|preview|sample|first|limit|partial)\b", text, re.IGNORECASE):
                return False, "truncation_completeness_claim"

    return True, None
