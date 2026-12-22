"""Intelligent front-door route schema, scoped catalog packing, and deterministic job binding.

Implements strict complete-intent admission for route/1.
All decisions are schema-driven and free of hardcoded table/column/domain names.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from db.discovery import _tokenize
from db.join_probes import JoinType, inspect_join_candidates

RouteName = Literal["conversation", "schema", "inspection", "simple_read", "analysis", "management"]
PresentationMode = Literal["plain", "explain", "explain_and_show", "table_only"]
AdmissionDecision = Literal["admit", "clarify", "fallback"]


class SourceBinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    database: str
    origin: Literal["explicit", "checked", "prior", "active", "discovered"]
    catalog_revision: int = 0
    schema_generation: str | None = None


class InspectionJob(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["join_candidates", "join_profile", "grain_example"]
    left_table: str
    right_table: str | None = None
    join_type: JoinType = "left"
    compare_all_joins: bool = False
    key_pairs: list[tuple[str, str]] = Field(default_factory=list)
    key_basis: Literal["declared_fk", "explicit_on", "name_hypothesis", "none"] = "none"
    value_column: str | None = None
    key_columns: list[str] = Field(default_factory=list)
    grain_mode: Literal["example", "most_distinct"] = "example"


class RouteDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal["route/1"] = "route/1"
    route: RouteName
    presentation: PresentationMode = "explain"
    source: SourceBinding | None = None
    prior_run_id: str | None = None
    job: InspectionJob | None = None
    clarify_question: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    unresolved: list[str] = Field(default_factory=list)
    decision: AdmissionDecision = "fallback"
    rule_ids: list[str] = Field(default_factory=list)


_JOIN_WORD_RE = re.compile(
    r"\b(?:joins?|merge|combine|connect|link|common\s+(?:attributes?|columns?|fields?|keys?)|"
    r"join\s+keys?|shared\s+(?:columns?|attributes?|keys?)|match(?:es|ing)?\s+(?:between|with)|"
    r"duplicates?|fan[\s-]?out|unmatched)\b",
    re.IGNORECASE,
)

# Single-span join-type parser: most specific phrases matched first as ONE span so
# generic "outer join" can NEVER consume "left outer join" or "right outer join".
_JOIN_SPAN_RE = re.compile(
    r"\b(?:"
    r"(?P<left>left(?:\s+outer)?\s+join)"
    r"|(?P<right>right(?:\s+outer)?\s+join)"
    r"|(?P<full>full(?:\s+outer)?\s+join|outer\s+join)"
    r"|(?P<cross>cross\s+join|cartesian(?:\s+product)?)"
    r"|(?P<inner>inner\s+join)"
    r")\b",
    re.IGNORECASE,
)

_JOIN_COUNT_RE = re.compile(
    r"\b(?:how\s+many\s+rows?|row\s+count|result(?:ant|ing)?\s+(?:rows?|size|count)|"
    r"kitn[ie]\s+rows?|will\s+.+\s+return|will\s+(?:it|we)\s+get|output\s+rows?|"
    r"duplicates?|fan[\s-]?out|unmatched|(?:compare|all)\s+(?:\w+\s+)?joins?)\b",
    re.IGNORECASE,
)
_CANDIDATE_KEYS_RE = re.compile(
    r"\b(?:common\s+(?:attributes?|columns?|fields?|keys?)|shared\s+(?:attributes?|columns?|fields?|keys?)|"
    r"join\s+keys?|how\s+(?:can|do|should)\s+(?:i|we)\s+join|what\s+(?:do|does).*\bhave\s+in\s+common)\b",
    re.IGNORECASE,
)
_MUTATION_RE = re.compile(
    r"\b(?:create\s+(?:table|view|database|db)|insert\s+into|update\s+\w+\s+set|delete\s+from|drop\s+|alter\s+|truncate\s+|save\s+(?:as|into|the\s+merged))\b",
    re.IGNORECASE,
)
# Any material clause/obligation that the unfiltered histogram probe cannot represent MUST hand off
# intact to the protected SQL pipeline (never silently drop ON, WHERE, projections, aggregates, etc.).
_UNSUPPORTED_CLAUSE_RE = re.compile(
    r"\b(?:on|using|where|filter(?:ed|ing)?|group\s+by|having|order\s+by|sort(?:ed)?|limit|offset|top\s+\d+|"
    r"distinct|union|intersect|except|sum|avg|average|min|max|median|percent(?:age)?|ratio|exists|not\s+in|"
    r"show\s+(?:me\s+)?(?:the\s+)?(?:\w+\s+){0,4}columns?|list\s+(?:the\s+)?columns?|select\s+|"
    r"previous|prior|earlier|last\s+(?:query|result|turn)|only\s+those|excluding|except\s+for)\b",
    re.IGNORECASE,
)
_QUALIFIED_COL_RE = re.compile(r"\b[A-Za-z_][\w]*\.[A-Za-z_][\w]*\b")


def _extract_join_type(text: str) -> JoinType | None:
    """Parse the single most-specific join phrase as one span."""
    matches = list(_JOIN_SPAN_RE.finditer(text or ""))
    if len(matches) != 1:
        return None
    m = matches[0]
    for jt in ("left", "right", "full", "cross", "inner"):
        if m.group(jt):
            return jt  # type: ignore[return-value]
    return None


def _match_tables_in_request(request: str, schema: dict) -> list[str]:
    low = (request or "").casefold()
    hits: list[tuple[int, int, str]] = []
    for tbl, meta in (schema or {}).items():
        if meta.get("kind") == "index":
            continue
        tlow = tbl.casefold()
        variants = [tlow, tlow.replace("_", " ")]
        if tlow.endswith("ies") and len(tlow) > 4:
            variants.append(tlow[:-3] + "y")
        elif tlow.endswith("s") and len(tlow) > 3:
            variants.append(tlow[:-1])
        best_pos = None
        for v in variants:
            m = re.search(rf"\b{re.escape(v)}\b", low)
            if m and (best_pos is None or m.start() < best_pos):
                best_pos = m.start()
        if best_pos is not None:
            hits.append((best_pos, -len(tbl), tbl))
    hits.sort()
    return [t for _, _, t in hits]


def select_source(
    request: str,
    catalog: dict[str, dict],
    *,
    active_db: str | None = None,
    explicit_db: str | None = None,
    selected_context: dict[str, list[str]] | None = None,
    auto_discover: bool = True,
) -> tuple[SourceBinding | None, list[str]]:
    """Deterministic source binding following Astra §2 rules (no arbitrary first-DB fallback)."""
    available = sorted(catalog.keys())
    if not available:
        return None, ["no_authorized_sources"]

    if explicit_db:
        match = next((d for d in available if d.casefold() == explicit_db.casefold()), None)
        if match:
            return SourceBinding(database=match, origin="explicit"), ["scope.explicit.v1"]
        return None, [f"missing_explicit_source:{explicit_db}"]

    valid_checked = [d for d in (selected_context or {}) if d in catalog]
    if len(valid_checked) == 1:
        return SourceBinding(database=valid_checked[0], origin="checked"), ["scope.checked.v1"]

    if len(available) == 1:
        db = available[0]
        origin = "active" if db == active_db else "discovered"
        return SourceBinding(database=db, origin=origin), ["scope.sole_candidate.v1"]

    q_tokens = _tokenize(request)
    if not q_tokens:
        if active_db and active_db in catalog:
            return SourceBinding(database=active_db, origin="active"), ["scope.active_empty_tokens.v1"]
        return None, ["ambiguous_source"]

    coverages: list[tuple[int, int, str]] = []
    for db_name in available:
        schema = (catalog[db_name] or {}).get("schema") or {}
        toks = set(_tokenize(db_name.replace("_", " ")))
        for tbl_name, meta in schema.items():
            if meta.get("kind") == "index":
                continue
            toks |= _tokenize(tbl_name.replace("_", " "))
            for col in meta.get("columns") or []:
                toks |= _tokenize(str(col.get("name") or "").replace("_", " "))
        cov = len(q_tokens & toks)
        coverages.append((cov, 1 if db_name == active_db else 0, db_name))
    coverages.sort(reverse=True)
    top_cov, _, top_db = coverages[0]
    if top_cov == 0:
        if active_db and active_db in catalog:
            return SourceBinding(database=active_db, origin="active"), ["scope.active_no_token_match.v1"]
        return None, ["ambiguous_source"]
    tied_top = [d for c, _, d in coverages if c == top_cov]
    if len(tied_top) == 1:
        if not auto_discover and active_db and active_db != top_db:
            return SourceBinding(database=active_db, origin="active"), ["scope.auto_discover_disabled.v1"]
        origin = "active" if top_db == active_db else "discovered"
        return SourceBinding(database=top_db, origin=origin), ["scope.strict_coverage_winner.v1"]
    if active_db and active_db in tied_top:
        return SourceBinding(database=active_db, origin="active"), ["scope.active_tie.v1"]
    return None, ["ambiguous_source_tie"]


def build_catalog_slice(
    request: str,
    catalog: dict[str, dict],
    *,
    active_db: str | None = None,
    max_dbs: int = 3,
    max_tables: int = 4,
    max_cols: int = 6,
) -> dict[str, Any]:
    """Pack a compact, credential-free, sample-free catalog slice for optional LLM routing."""
    q_tokens = _tokenize(request)
    ranked_dbs: list[tuple[int, int, str]] = []
    for db_name, entry in (catalog or {}).items():
        schema = entry.get("schema") or {}
        toks = set(_tokenize(db_name.replace("_", " ")))
        for t, meta in schema.items():
            if meta.get("kind") != "index":
                toks |= _tokenize(t.replace("_", " "))
                for c in meta.get("columns") or []:
                    toks |= _tokenize(str(c.get("name") or "").replace("_", " "))
        ranked_dbs.append((1 if db_name == active_db else 0, len(q_tokens & toks), db_name))
    ranked_dbs.sort(reverse=True)
    out: list[dict[str, Any]] = []
    for _, _, db_name in ranked_dbs[:max_dbs]:
        schema = (catalog[db_name] or {}).get("schema") or {}
        tbl_scores: list[tuple[int, str, dict]] = []
        for t, meta in schema.items():
            if meta.get("kind") == "index":
                continue
            tt = _tokenize(t.replace("_", " "))
            ct = set()
            for c in meta.get("columns") or []:
                ct |= _tokenize(str(c.get("name") or "").replace("_", " "))
            tbl_scores.append((2 * len(q_tokens & tt) + len(q_tokens & ct), t, meta))
        tbl_scores.sort(key=lambda x: (-x[0], x[1]))
        packed_tables = []
        for _, t, meta in tbl_scores[:max_tables]:
            cols = [c["name"] for c in (meta.get("columns") or [])[:max_cols] if c.get("name")]
            packed_tables.append({
                "name": t,
                "columns": cols,
                "pk": [c["name"] for c in (meta.get("columns") or []) if c.get("pk")],
            })
        out.append({"database": db_name, "active": db_name == active_db, "tables": packed_tables})
    return {"databases": out}


def _allowed_tables_for_db(
    db_name: str | None,
    selected_context: dict[str, list[str]] | None,
    selected_tables: list[str] | None,
) -> set[str] | None:
    if db_name and selected_context and db_name in selected_context:
        ctx = [t.casefold() for t in (selected_context[db_name] or []) if t]
        if ctx:
            return set(ctx)
    if selected_tables:
        vals = [t.casefold() for t in selected_tables if t]
        if vals:
            return set(vals)
    return None


def propose_deterministic_route(
    request: str,
    schema: dict,
    *,
    source: SourceBinding | None = None,
    selected_context: dict[str, list[str]] | None = None,
    selected_tables: list[str] | None = None,
) -> RouteDecision | None:
    """Strictly complete-intent zero-LLM proposal for universal join-candidate / join-size questions.

    Hands off (returns None) whenever ON, USING, WHERE, column projections, aggregates,
    grouping, >2 tables, or ambiguous operations appear. Never defaults to LEFT, never
    silently uses a name-hypothesis key, and never reads tables outside the checked scope.
    """
    text = (request or "").strip()
    if not text or not schema or _MUTATION_RE.search(text):
        return None
    if not _JOIN_WORD_RE.search(text):
        return None
    # Hand off intact if ANY clause cannot be faithfully represented by the histogram probe!
    if _UNSUPPORTED_CLAUSE_RE.search(text) or _QUALIFIED_COL_RE.search(text):
        return None

    all_matched = _match_tables_in_request(text, schema)
    if len(all_matched) != 2:
        return None
    left, right = all_matched[0], all_matched[1]

    wants_candidates = bool(_CANDIDATE_KEYS_RE.search(text))
    wants_count = bool(_JOIN_COUNT_RE.search(text))
    explicit_join_type = _extract_join_type(text)

    # Check table-scope restriction BEFORE admitting any metadata or SQL probe!
    db_name = source.database if source else None
    scoped_tbls = _allowed_tables_for_db(db_name, selected_context, selected_tables)
    if scoped_tbls is not None:
        excluded = [t for t in (left, right) if t.casefold() not in scoped_tbls]
        if excluded:
            ex_list = ", ".join(f"`{t}`" for t in excluded)
            in_list = ", ".join(f"`{t}`" for t in (left, right) if t.casefold() in scoped_tbls) or "your selected scope"
            return RouteDecision(
                route="inspection",
                presentation="explain",
                source=source,
                clarify_question=(
                    f"{ex_list} {'is' if len(excluded) == 1 else 'are'} outside your currently selected table scope "
                    f"({in_list}). Should I expand scope to include {ex_list} for this request?"
                ),
                unresolved=["table_outside_selected_scope", *excluded],
                decision="clarify",
                rule_ids=["scope.table_excluded.v1"],
            )

    # Pure "what common attributes / join keys exist between X and Y?"
    if wants_candidates and not wants_count and explicit_join_type is None:
        return RouteDecision(
            route="inspection",
            presentation="explain_and_show",
            source=source,
            job=InspectionJob(kind="join_candidates", left_table=left, right_table=right),
            decision="admit",
            rule_ids=["inspection.join_candidates.v1"],
        )

    # Unfiltered join row-count / multiplicity check — requires an explicit inspection goal!
    if not wants_count:
        return None

    compare_all = bool(re.search(r"\b(?:compare|all\s+(?:\w+\s+)?joins?|vs\.?)\b", text, re.IGNORECASE))
    if explicit_join_type is None and not compare_all:
        # Never guess LEFT when the user didn't state which join type they mean!
        return None

    jtype: JoinType = explicit_join_type or "left"
    if jtype == "cross" and not compare_all:
        return RouteDecision(
            route="inspection",
            presentation="explain_and_show",
            source=source,
            job=InspectionJob(kind="join_profile", left_table=left, right_table=right, join_type="cross", key_basis="none"),
            decision="admit",
            rule_ids=["inspection.cross_count.v1"],
        )

    cand = inspect_join_candidates(left, right, schema)
    declared = [e for e in cand["edges"] if e["basis"] == "declared_fk"]
    hypotheses = [e for e in cand["edges"] if e["basis"] == "name_hypothesis"]
    if len(declared) == 1:
        pairs = [(a, b) for a, b in declared[0]["pairs"]]
        return RouteDecision(
            route="inspection",
            presentation="explain_and_show",
            source=source,
            job=InspectionJob(
                kind="join_profile",
                left_table=left,
                right_table=right,
                join_type=jtype,
                compare_all_joins=compare_all,
                key_pairs=pairs,
                key_basis="declared_fk",
            ),
            decision="admit",
            rule_ids=["inspection.join_profile.declared_fk.v1"],
        )

    if len(declared) > 1:
        opts = "; ".join(" AND ".join(f"`{left}.{a} = {right}.{b}`" for a, b in e["pairs"]) for e in declared[:4])
        return RouteDecision(
            route="inspection",
            presentation="explain",
            source=source,
            clarify_question=f"Multiple declared foreign keys connect `{left}` and `{right}`: {opts}. Which join key should I use?",
            unresolved=["multiple_join_key_candidates"],
            decision="clarify",
            rule_ids=["inspection.join_profile.ambiguous_fk.v1"],
        )

    if hypotheses:
        opts = ", ".join(f"`{e['pairs'][0][0]}`" for e in hypotheses[:4])
        return RouteDecision(
            route="inspection",
            presentation="explain",
            source=source,
            clarify_question=(
                f"No foreign key is declared between `{left}` and `{right}`, only matching column name(s): {opts}. "
                f"Confirm which columns to join on before I compute the count."
            ),
            unresolved=["hypothesis_key_confirmation_required"],
            decision="clarify",
            rule_ids=["inspection.join_profile.hypothesis_requires_confirm.v1"],
        )

    return RouteDecision(
        route="inspection",
        presentation="explain",
        source=source,
        clarify_question=(
            f"No foreign key or common column connects `{left}` and `{right}`. "
            f"Which columns should I join on (or reply **CROSS JOIN** for all pairs)?"
        ),
        unresolved=["no_join_key_found"],
        decision="clarify",
        rule_ids=["inspection.join_profile.missing_key.v1"],
    )
