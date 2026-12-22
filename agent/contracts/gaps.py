"""Catalog-grounded concept-gap classification for reader missing_facts."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

SCHEMA_ABSENCE_RE = re.compile(
    r"\b(?:no\s+[^.]{0,40}\b(?:column|table|field|attribute|data|record|information)\b|"
    r"not\s+(?:present|stored|recorded|tracked|available|found|in)\s+in\s+(?:the\s+)?(?:database|schema|table)|"
    r"does\s+not\s+(?:contain|store|have|include|track)|has\s+no\b|lacks?\b|absent\s+from|"
    r"is\s+(?:unavailable|missing\s+from)|cannot\s+be\s+computed)\b",
    re.I,
)
SUBJECTIVE_DEFINITION_RE = re.compile(
    r"^(?:definition|meaning|interpretation|criteria)\s+of\b|\bsubjective\b|\bambiguous\s+(?:term|metric)\b"
    r"|\b(?:not\s+documented|undocumented)\b",
    re.I,
)
ABSENCE_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "table", "tables", "column", "columns",
    "field", "fields", "attribute", "attributes", "schema", "database", "data", "record", "records",
    "info", "information", "stored", "present", "available", "unavailable", "exists", "exist",
    "missing", "lacks", "lack", "none", "computed", "compute", "cannot", "does", "not", "found",
    "only", "some", "fact", "facts", "unit", "units", "unknown", "unclear", "ambiguous",
    "value", "values", "definition", "meaning", "interpretation", "criteria", "metric", "metrics",
    "term", "terms", "concept", "concepts", "requested", "actual", "separate", "required",
    "requires", "derivation", "documented", "having", "expression", "between", "over", "under",
    "calendar", "continuous", "series", "sequence", "mechanism", "generate", "year", "years",
}
_CONTRADICTORY_NULL_GAP_RE = re.compile(
    r"\bis\s+null\b.{0,80}\b(?:having|at\s+least|count)\b|\b(?:having|at\s+least|count)\b.{0,80}\bis\s+null\b",
    re.I,
)
_SPURIOUS_CALENDAR_GAP_RE = re.compile(
    r"\b(?:calendar\s+table|date\s+spine|calendar\s+spine|continuous\s+(?:list|series|sequence)\s+of\s+(?:years|months|dates)|"
    r"generate\s+a\s+continuous\s+list)\b",
    re.I,
)
_INCLUDE_ZERO_PERIODS_RE = re.compile(
    r"\b(?:even\s+if\s+(?:no|none|zero|there)|including\s+(?:empty|zero|missing)\s+(?:years|months|days)|with\s+zero\s+(?:ratings|rows|events|records))\b",
    re.I,
)
_SQL_IMPLEMENTATION_GAP_RE = re.compile(
    r"\b(?:requires?\s+planning|flat\s+filter(?:\s+set)?|single[- ]step|two[- ]step|multi[- ]stage|self[- ]join|"
    r"correlated\s+subquery|two\s+existence|without\s+a\s+subquery|subquery\s+or\s+cte|"
    r"only\s+top\s+\d+\s+sample\s+rows|"
    r"cannot\s+(?:be\s+)?express(?:ed)?\b[^.]{0,120}\b(?:without|flat|subquery|cte))\b",
    re.I,
)
_SUBSTITUTE_COL_CLAUSE_RE = re.compile(
    r"\b(?:other\s+than|except(?:\s+for)?|instead\s+of|apart\s+from|aside\s+from)\s+[`'\"]?([a-z_][a-z0-9_]*)[`'\"]?"
    r"|\b[`'\"]?([a-z_][a-z0-9_]*)[`'\"]?\s+(?:is|are|can\s+be|will\s+be)\s+used\s+as\b"
    r"|\busing\s+[`'\"]?([a-z_][a-z0-9_]*)[`'\"]?\s+as\b",
    re.I,
)


def _schema_column_names(schema: dict[str, Any] | None) -> set[str]:
    return {
        str(c.get("name") or "").strip().casefold()
        for meta in (schema or {}).values()
        if isinstance(meta, dict) and meta.get("kind") != "index"
        for c in (meta.get("columns") or [])
        if str(c.get("name") or "").strip()
    }


def _names_existing_substitute_column(text: str, schema: dict[str, Any] | None) -> bool:
    """True when a note mentions a real schema column as an exception/substitute already being used."""
    schema_cols = _schema_column_names(schema)
    if not schema_cols:
        return False
    for match in _SUBSTITUTE_COL_CLAUSE_RE.finditer(text or ""):
        cand = next((g for g in match.groups() if g), "").strip().casefold()
        if cand and cand in schema_cols and cand not in ABSENCE_STOPWORDS:
            return True
    return False


class GapAssessment(BaseModel):
    """Typed classification of missing_facts against the full inspected schema catalog."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    classification: Literal["none", "subjective_definition", "possible_schema_match", "schema_absence"]
    absent_tokens: tuple[str, ...] = ()
    matched_tokens: tuple[str, ...] = ()
    checked_targets: tuple[str, ...] = ()


def _identifier_subtokens(name: str) -> set[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name or "")).replace("_", " ")
    tokens = {tok.casefold() for tok in re.findall(r"[a-z0-9]{3,}", spaced)}
    out = set(tokens)
    for tok in tokens:
        if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            out.add(tok[:-1])
        elif len(tok) >= 3 and not tok.endswith("s"):
            out.add(tok + "s")
    return out


def catalog_domain_tokens(schema: dict[str, Any] | None, glossary: list[dict[str, Any]] | None = None) -> set[str]:
    """Extract normalized domain tokens from the full visible schema catalog and glossary."""
    tokens: set[str] = set()
    for tname, meta in (schema or {}).items():
        if not isinstance(meta, dict) or meta.get("kind") == "index":
            continue
        tokens |= _identifier_subtokens(tname)
        for col in meta.get("columns") or []:
            tokens |= _identifier_subtokens(str(col.get("name") or ""))
    for entry in glossary or []:
        if not isinstance(entry, dict):
            continue
        tokens |= _identifier_subtokens(str(entry.get("term") or ""))
        for alias in entry.get("aliases") or []:
            tokens |= _identifier_subtokens(str(alias))
    return tokens - ABSENCE_STOPWORDS


def _spec_used_tokens(other_spec: dict[str, Any] | None) -> set[str]:
    used: set[str] = set()
    if not other_spec:
        return used
    for t in other_spec.get("tables_needed") or []:
        used |= _identifier_subtokens(str(t))
    for item in [*(other_spec.get("filters") or []), *(other_spec.get("measures") or [])]:
        col = item.get("column") or {}
        used |= _identifier_subtokens(str(col.get("table") or ""))
        used |= _identifier_subtokens(str(col.get("column") or ""))
    return used


def is_spurious_gap_complaint(facts: list[str] | None, schema: dict[str, Any] | None, request: str | None = None) -> bool:
    """Detect false abstention rationales (invented IS NULL contradictions or unrequested calendar-spine complaints)."""
    req = str(request or "")
    has_date_col = any(
        re.search(r"date|time|year|month|day|rated_on|created|updated|started|closed|printed|ordered", str(c.get("name") or ""), re.I)
        or re.search(r"date|time|timestamp", str(c.get("type") or ""), re.I)
        for meta in (schema or {}).values()
        if isinstance(meta, dict) and meta.get("kind") != "index"
        for c in (meta.get("columns") or [])
    )
    for fact in facts or ():
        text = str(fact or "").strip()
        if not text:
            continue
        if _CONTRADICTORY_NULL_GAP_RE.search(text):
            return True
        if has_date_col and _SPURIOUS_CALENDAR_GAP_RE.search(text) and not _INCLUDE_ZERO_PERIODS_RE.search(req):
            return True
        if _SQL_IMPLEMENTATION_GAP_RE.search(text) and not is_explicit_schema_absence([text], schema):
            return True
        if _names_existing_substitute_column(text, schema):
            return True
    return False


def assess_missing_gap(
    missing_facts: list[str] | None,
    other_spec: dict[str, Any] | None,
    schema: dict[str, Any] | None,
    glossary: list[dict[str, Any]] | None = None,
    *,
    request: str | None = None,
) -> GapAssessment:
    """Classify reader missing_facts without relying on brittle boilerplate sentences alone."""
    facts = [str(f).strip() for f in (missing_facts or []) if str(f).strip()]
    if not facts:
        return GapAssessment(classification="none")
    checked = tuple(sorted(
        t for t, meta in (schema or {}).items()
        if isinstance(meta, dict) and meta.get("kind") != "index"
    )[:12])
    if is_spurious_gap_complaint(facts, schema, request):
        return GapAssessment(classification="possible_schema_match", checked_targets=checked)

    schema_tokens = catalog_domain_tokens(schema, glossary)
    explicit_absence = is_explicit_schema_absence(facts, schema)
    only_subjective = all(SUBJECTIVE_DEFINITION_RE.search(f) and not SCHEMA_ABSENCE_RE.search(f) for f in facts)
    if only_subjective:
        return GapAssessment(classification="subjective_definition")

    concept_tokens: set[str] = set()
    for fact in facts:
        if SUBJECTIVE_DEFINITION_RE.search(fact) and not SCHEMA_ABSENCE_RE.search(fact):
            continue
        if (
            re.search(r"\brequires?\s+derivation\b", fact, re.I)
            and (_identifier_subtokens(fact) & schema_tokens)
        ):
            continue
        for tok in re.findall(r"[a-z0-9]{3,}", fact.casefold()):
            sub = _identifier_subtokens(tok)
            if tok not in ABSENCE_STOPWORDS and not (sub & schema_tokens):
                concept_tokens.add(tok)

    if not explicit_absence and not concept_tokens:
        return GapAssessment(classification="subjective_definition")

    used_tokens = _spec_used_tokens(other_spec)
    overlap = concept_tokens & used_tokens & schema_tokens
    if overlap:
        return GapAssessment(
            classification="possible_schema_match",
            absent_tokens=tuple(sorted(concept_tokens)),
            matched_tokens=tuple(sorted(overlap)),
            checked_targets=checked,
        )
    if explicit_absence or concept_tokens:
        return GapAssessment(
            classification="schema_absence",
            absent_tokens=tuple(sorted(concept_tokens)),
            checked_targets=checked,
        )
    return GapAssessment(classification="subjective_definition", checked_targets=checked)


def is_explicit_schema_absence(facts: list[str] | None, schema: dict[str, Any] | None) -> bool:
    """Return True when missing_facts assert an absent domain concept rather than derivation on an existing column."""
    schema_cols = {
        str(c.get("name") or "").strip().casefold()
        for meta in (schema or {}).values()
        if isinstance(meta, dict)
        for c in (meta.get("columns") or [])
        if str(c.get("name") or "").strip()
    }
    schema_tokens = catalog_domain_tokens(schema)
    for fact in facts or ():
        text = str(fact).strip()
        if not text:
            continue
        if (
            re.search(r"\brequires?\s+derivation\b", text, re.I)
            and any(re.search(rf"\b{re.escape(col)}\b", text, re.I) for col in schema_cols)
        ):
            continue
        if _names_existing_substitute_column(text, schema):
            continue
        if SCHEMA_ABSENCE_RE.search(text):
            return True
        if not SUBJECTIVE_DEFINITION_RE.search(text) and len(text.split()) <= 6:
            non_schema = {
                tok
                for tok in re.findall(r"[a-z0-9]{3,}", text.casefold())
                if tok not in ABSENCE_STOPWORDS and not (_identifier_subtokens(tok) & schema_tokens)
            }
            if non_schema:
                return True
    return False
