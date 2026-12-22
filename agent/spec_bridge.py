"""Direct compiler from high-confidence converged TaskSpec into a validated planner Step."""
from __future__ import annotations

import re
import unicodedata

import config
from agent.analytical_dag import DagSchema, ForeignKeyProof, PlanError, TableMeta, compile_grouped_rank
from agent.definitions import known_definitions
from agent.evidence import asks_unspecified_winner, resolve_table_name
from agent.grouped_metrics import bind_catalog_rank, catalog_rank
from agent.grounding import contains_value, grounded_order_by, grounding_text, normalized_text, parse_in_values, stated_entity_tie_break
from agent.intent_ir import (
    ColRef, HavingPredicate, IntentIR, LiteralValue, MetricExpr, RankSpec, SpanEvidence, ValuePredicate,
    group_threshold, validate_ir_invariants,
)
from agent.schemas import ReadAggregate, ReadColumn, ReadOrderKey, ReadPredicate, ReadRequirement, Step
from agent.sql_constraints import (
    _column_not_null, _entity_identity, aggregate_heading, ground_spec_interval, requested_date_interval,
    requested_group_minimums, requested_only_column, requested_result_columns, requests_scalar_percentage,
)
from agent.telemetry import deadline_mono_of, get_cancel_event
from db.discovery import catalog_year_patterns, load_glossary_entries, load_trusted_metrics
from db.inspector import quote as quote_identifier
from db.manager import database_path
from db.relationships import declared_metric_paths, resolve_metric_relationship

_COMPARISON_OPS = {"=", "!=", ">", ">=", "<", "<="}
_MAX_SQLITE_INT64 = (1 << 63) - 1
_VALID_TIE_POLICIES = {"all_ties", "exact_limit", "deterministic_one"}
_VALID_INCLUSION_POLICIES = {"matched_only", "include_unmatched"}
_VALID_RESULT_DISTINCT = {"all", "distinct"}
_VALID_FILTER_OPS = {"=", "!=", ">", ">=", "<", "<=", "in", "like", "between", "is_null", "not_null"}
_VALID_HAVING_OPS = {"=", "!=", ">", ">=", "<", "<="}
_VALID_AGGREGATES = {"COUNT", "COUNT_DISTINCT", "SUM", "AVG", "MIN", "MAX", "MEDIAN", "STDDEV", "NONE"}


def _valid_bridge_enums_and_bounds(spec: dict) -> bool:
    """Fail-closed validation of enum and signed-int64 bounds on raw/dict specs."""
    for bound_key in ("limit", "offset"):
        val = spec.get(bound_key)
        if val is not None and (type(val) is not int or val < 0 or val > _MAX_SQLITE_INT64):
            return False
    if "tie_policy" in spec and spec["tie_policy"] is not None:
        if not isinstance(spec["tie_policy"], str) or spec["tie_policy"] not in _VALID_TIE_POLICIES:
            return False
    if "inclusion_policy" in spec and spec["inclusion_policy"] is not None:
        if not isinstance(spec["inclusion_policy"], str) or spec["inclusion_policy"] not in _VALID_INCLUSION_POLICIES:
            return False
    if "result_distinct" in spec and spec["result_distinct"] is not None:
        if not isinstance(spec["result_distinct"], str) or spec["result_distinct"] not in _VALID_RESULT_DISTINCT:
            return False
    for f in spec.get("filters") or []:
        if not isinstance(f, dict) or f.get("operator") not in _VALID_FILTER_OPS:
            return False
    for m in spec.get("measures") or []:
        if not isinstance(m, dict):
            return False
        if "aggregate" in m and m["aggregate"] is not None:
            if not isinstance(m["aggregate"], str) or m["aggregate"].upper() not in _VALID_AGGREGATES:
                return False
    for h in spec.get("having") or []:
        if not isinstance(h, dict) or h.get("operator") not in _VALID_HAVING_OPS:
            return False
        if not isinstance(h.get("aggregate"), str) or h["aggregate"].upper() not in (_VALID_AGGREGATES - {"MEDIAN", "STDDEV", "NONE"}):
            return False
    return True


_ORDER_RE = re.compile(
    r"^\s*(?:(?P<fn>COUNT|COUNT_DISTINCT|SUM|AVG|MIN|MAX|STDDEV(?:_SAMP|_POP)?)\s*\(\s*(?:(?P<distinct>DISTINCT)\s+)?)?"
    r"(?:(?P<table>[A-Za-z_][A-Za-z0-9_]*)\.)?(?P<column>[A-Za-z_][A-Za-z0-9_]*|\*)"
    r"(?(fn)\s*\)\s*|\s*)(?<![A-Za-z0-9_])(?P<dir>ASC|DESC)?\s*$",
    re.IGNORECASE,
)
_QUALIFIED_COL_REF_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)")


def _is_qualified_column_ref(raw_val: str, target_table: str, visible: dict) -> bool:
    m = _QUALIFIED_COL_REF_RE.fullmatch((raw_val or "").strip())
    if not m:
        return False
    alias_cf, other_col_cf = m.group(1).casefold(), m.group(2).casefold()
    col_meta = {
        (t.casefold(), str(c.get("name") or "").casefold())
        for t, meta in (visible or {}).items()
        for c in (meta.get("columns") or [])
    }
    if (alias_cf, other_col_cf) in col_meta:
        return True
    t_cf = target_table.casefold()
    if (t_cf, other_col_cf) not in col_meta:
        return False
    stem = t_cf[:-1] if len(t_cf) > 3 and t_cf.endswith("s") else t_cf
    return bool(
        alias_cf == t_cf
        or alias_cf.startswith(stem)
        or t_cf.startswith(alias_cf.rstrip("0123456789_"))
        or re.fullmatch(r"[a-z]_?[0-9]+|other(?:_[a-z0-9]+)?|prev|next|self|twin|peer", alias_cf)
    )


def _is_conditional_ratio_spec(spec: dict, request: str) -> bool:
    if requests_scalar_percentage(request) or not spec.get("filters"):
        return False
    if not re.search(r"\b(?:percentage|percent|proportion|share|ratio)\b|%\s+of\b", request, re.I):
        return False
    measures = spec.get("measures") or []
    if not measures:
        return True
    for m in measures:
        agg = str(m.get("aggregate") or "").upper()
        name = str(m.get("name") or "").casefold()
        formula = str(m.get("formula") or "")
        if agg == "NONE" or "/" in formula or any(tok in name for tok in ("percent", "pct", "share", "ratio", "proportion")):
            return True
    return False


def _visible_schema(state: dict | None, schema: dict | None) -> dict:
    """Return the active non-index tables visible for the current turn."""
    raw = schema or (state or {}).get("live_schema") or (state or {}).get("schema") or {}
    if not raw:
        return {}
    selected = list((state or {}).get("selected_tables") or [])
    if not selected:
        selected_ctx = (state or {}).get("selected_context") or {}
        target = (state or {}).get("target_db")
        if target and target in selected_ctx:
            selected = list(selected_ctx[target] or [])
    allowed = {t.casefold() for t in selected} if selected else None
    return {
        name: meta
        for name, meta in raw.items()
        if meta.get("kind") != "index" and (allowed is None or name.casefold() in allowed)
    }


def _resolve_column(table: str | None, column: str | None, schema: dict) -> tuple[str | None, str | None, dict | None]:
    """Resolve (table, column) against visible schema with exact case-preserved names."""
    if not table or not column:
        return None, None, None
    tbl = resolve_table_name(table, schema)
    if not tbl:
        return None, None, None
    wanted = column.strip().strip('`"\'').casefold()
    for meta in schema[tbl].get("columns", []):
        if meta["name"].casefold() == wanted:
            return tbl, meta["name"], meta
    return None, None, None


def _resolve_aggregate(aggregate, ref, schema, entity):
    if aggregate == "COUNT" and (not ref or ref["column"] == "*"):
        return resolve_table_name(ref["table"], schema) if ref else entity, "*", None
    return _resolve_column(ref.get("table"), ref.get("column"), schema) if ref else (None, None, None)


def _coerce_value(raw: str, col_meta: dict | None) -> str | int | float | bool:
    """Coerce numeric string literals to int/float when the column has numeric affinity."""
    text = str(raw).strip()
    kind = ((col_meta or {}).get("type") or "").upper()
    if "INT" in kind and re.fullmatch(r"-?\d+", text):
        return int(text)
    if any(tok in kind for tok in ("REAL", "FLOA", "DOUB", "NUM", "DEC")):
        if re.fullmatch(r"-?\d+", text):
            return int(text)
        if re.fullmatch(r"-?\d+\.\d+", text):
            return float(text)
    return text


def _source_text(state: dict | None) -> str:
    req = ((state or {}).get("user_request") or "").strip()
    clar = " ".join(str(c).strip() for c in ((state or {}).get("clarifications") or []) if str(c).strip())
    return f"{req} {clar}".strip()


def _find_quote(patterns: list[str], source: str) -> str | None:
    """Return an exact case-preserved substring from source matching any pattern."""
    if not source:
        return None
    for pat in patterns:
        if not pat:
            continue
        match = re.search(pat, source, re.IGNORECASE)
        if match:
            return match.group(0)[:240]
    return source[:200]


def _trusted_metric_keyword_hit(request: str, metrics: list[dict], definitions: list[dict]) -> bool:
    """Defer to planner when the request mentions an unconfirmed metric with structured bindings."""
    if not request or not metrics:
        return False
    confirmed_terms = {d.get("term", "").casefold() for d in definitions}
    lowered = request.casefold()
    for item in metrics:
        if not (item.get("aggregates") or item.get("predicates") or item.get("amount_product")):
            continue
        terms = [item.get("term") or item.get("name") or "", *(item.get("aliases") or [])]
        for term in terms:
            t = str(term).strip().casefold()
            if t and t not in confirmed_terms and re.search(rf"\b{re.escape(t)}\b", lowered):
                return True
    return False


def can_bridge_spec(spec: dict | None, schema: dict | None, state: dict | None = None) -> bool:
    """Return True iff a converged TaskSpec can safely bypass planner LLM."""
    if not config.NEW_FLOW or not isinstance(spec, dict):
        return False
    if not _valid_bridge_enums_and_bounds(spec):
        return False
    if spec.get("confidence") != "high":
        return False
    st = state or {}
    if st.get("intent", "data_question") != "data_question":
        return False
    if any(
        st.get(flag)
        for flag in ("db_action", "federated_dbs", "subrequests", "references_prior",
                     "is_correction", "questions", "last_error", "offered_definitions")
    ):
        return False
    if st.get('revision_rounds') and not st.get('reground'):
        return False
    if spec.get("unknowns") or spec.get("missing_facts"):
        return False
    if any(a.get("changes_rows") for a in (spec.get("assumptions") or [])):
        return False
    if any(f['operator'] in _COMPARISON_OPS and not str(f.get('value') or '').strip() for f in spec.get('filters') or []):
        return False  # A missing literal cannot be safely reduced to an untyped SQL instruction.

    visible = _visible_schema(st, schema)
    if not visible:
        return False
    if not any(spec.get(k) for k in ("measures", "filters", "group_by", "time_range", "tables_needed")):
        return False

    metrics = load_trusted_metrics()
    definitions, conflict = known_definitions(st, visible, metrics)
    if conflict or _trusted_metric_keyword_hit(st.get("user_request") or "", metrics, definitions):
        return False
    prior_cols = (st.get("prior_run") or {}).get("result_columns") or []
    if st.get("user_request") and not st.get("clarification_qa") and asks_unspecified_winner(st["user_request"], prior_cols):
        return False

    for m in spec.get("measures") or []:
        agg = (m.get("aggregate") or "NONE").upper()
        if agg == "MEDIAN":
            return False
        if formula := (m.get('formula') or '').strip():
            ref = m.get('column') or {}
            field = ref.get('column') or ('*' if agg == 'COUNT' else None)
            spellings = {field, f"{ref.get('table')}.{field}"} if field else set()
            if formula.casefold() not in {s.casefold() for name in spellings for s in (name, f'{agg}({name})')}:
                return False  # A single ReadAggregate column cannot represent a custom formula.
        if agg in {"SUM", "AVG", "MIN", "MAX", "STDDEV", "COUNT_DISTINCT"} and not m.get("column"):
            return False
    return True


def _resolve_joins(entity_table: str, referenced_tables: set[str], visible: dict, state: dict | None,
                   *, child_to_parent: bool = False) -> list[dict] | None:
    """Resolve unambiguous FK/verified joins from every non-entity table to entity_table."""
    db_path = None
    target = (state or {}).get("target_db")
    if target and (state or {}).get("backend", "sqlite") == "sqlite":
        candidate = database_path(target)
        if candidate.exists():
            db_path = candidate

    links: list[dict] = []
    seen_keys: set[tuple[str, str, str, str]] = set()
    for table in sorted(referenced_tables):
        if table == entity_table:
            continue
        paths = declared_metric_paths(visible, table, entity_table)
        if paths is None or len(paths) > 1:
            return None
        chosen = paths[0] if len(paths) == 1 else None
        if chosen is None:
            single = resolve_metric_relationship(visible, entity_table, table, db_path=db_path,
                                                 cancel_event=get_cancel_event(state or {}),
                                                 deadline_mono=deadline_mono_of((state or {}).get('telemetry') or {}))
            if not single or (child_to_parent and single['source'] != 'verified_key'):
                return None
            chosen = [single]
        for link in chosen:
            key = (link["entity_table"], link["entity_column"], link["fact_table"], link["fact_column"])
            if key not in seen_keys:
                seen_keys.add(key)
                links.append(link)
    return links


def matched_parent_key(groups, parent, schema, state):
    """Return the parent key only when the group is the whole matching key of one direct child."""
    if not groups or parent not in schema:
        return []
    child = resolve_table_name(groups[0]['table'], schema)
    if not child or child == parent or any(g['table'].casefold() != child.casefold() for g in groups):
        return []
    links = _resolve_joins(parent, {child}, schema, state, child_to_parent=True)
    if not links or any(link['fact_table'] != child or link['entity_table'] != parent for link in links):
        return []
    parent_key = {(parent, link['entity_column']) for link in links}
    if parent_key != _entity_identity(schema, parent, links) or {g['column'].casefold() for g in groups} != {
        link['fact_column'].casefold() for link in links
    }:
        return []
    return [{'table': parent, 'column': link['entity_column']} for link in links]


def spec_to_step(spec: dict, schema: dict, state: dict | None = None) -> dict | None:
    """Compile a high-confidence TaskSpec into one validated planner Step dict, or None to fall back."""
    st = state or {}
    visible = _visible_schema(st, schema)
    if not can_bridge_spec(spec, visible, st):
        return None
    if st.get('backend', 'sqlite') == 'sqlite' and (spec.get('time_range') or spec.get('filters')):
        spec = ground_spec_interval(spec, requested_date_interval(grounding_text(st), visible, st.get('target_db')))

    needed_tables: list[str] = []
    for raw_t in spec.get("tables_needed") or []:
        resolved = resolve_table_name(raw_t, visible)
        if not resolved:
            return None
        if resolved not in needed_tables:
            needed_tables.append(resolved)

    entity_table = resolve_table_name(spec.get("entity"), visible)
    if not entity_table and len(needed_tables) == 1:
        entity_table = needed_tables[0]
    if not entity_table:
        return None

    # If the reader put the child fact table in `entity` while `group_by` groups by a parent
    # dimension table (e.g. entity="firings", group_by=[kilns.site]), switch target_entity to
    # the grouped parent table so metric_relationships & evidence checks point child -> parent.
    group_tables = []
    for g in spec.get("group_by") or []:
        gt, _, _ = _resolve_column(g.get("table"), g.get("column"), visible)
        if gt and gt not in group_tables:
            group_tables.append(gt)
    if len(group_tables) == 1 and group_tables[0] != entity_table:
        if declared_metric_paths(visible, entity_table, group_tables[0]):
            entity_table = group_tables[0]

    referenced_tables: set[str] = {entity_table, *needed_tables}
    predicates: list[ReadPredicate] = []
    aggregates: list[ReadAggregate] = []
    group_by_cols: list[ReadColumn] = []
    requirements: list[dict] = []
    notes: list[str] = []
    src = _source_text(st)
    if _is_conditional_ratio_spec(spec, src):
        return None

    for g in spec.get("group_by") or []:
        t, c, _ = _resolve_column(g.get("table"), g.get("column"), visible)
        if not t or not c:
            return None
        referenced_tables.add(t)
        group_by_cols.append(ReadColumn(table=t, column=c))

    extra_filter_tables: set[str] = set()
    glossary = load_glossary_entries(st.get('target_db'))
    patterns = catalog_year_patterns(src, glossary)
    rank = catalog_rank(src, visible, glossary) if not st.get('clarifications') else None
    if rank:
        referenced_tables.add(rank[1]['table'])
    for f in spec.get("filters") or []:
        col_ref = f.get("column") or {}
        t, c, meta = _resolve_column(col_ref.get("table"), col_ref.get("column"), visible)
        if not t or not c:
            return None
        referenced_tables.add(t)
        extra_filter_tables.add(t)
        op = f.get("operator") or "="
        raw_val = str(f.get("value") or "").strip()
        if op in _COMPARISON_OPS and _is_qualified_column_ref(raw_val, t, visible):
            return None
        if op in {"in", "not_in"}:
            vals = parse_in_values(raw_val)
            if vals:
                sql_op = "IN" if op == "in" else "NOT IN"
                clause = f"{t}.{c} {sql_op} ({', '.join(repr(v) for v in vals)})"
                notes.append(f"Apply filter: {clause}.")
                if op == "in" and len(vals) <= max(0, 6 - len(predicates)):
                    for v in vals:
                        predicates.append(ReadPredicate(table=t, column=c, operator="=", value=_coerce_value(v, meta)))
                elif quote := _find_quote([re.escape(v) for v in vals], src):
                    requirements.append({
                        "quote": quote,
                        "rule": f"Apply filter {clause}.",
                        "columns": [ReadColumn(table=t, column=c)],
                    })
            else:
                clause = f"{t}.{c} {op.upper()} {raw_val}".strip()
                notes.append(f"Apply filter: {clause}.")
        elif op in {"is_null", "not_null"}:
            clause = f"{t}.{c} {'IS NULL' if op == 'is_null' else 'IS NOT NULL'}"
            notes.append(f"Apply filter: {clause}.")
        elif op in {'like', '='} and patterns.get((t.casefold(), c.casefold())) == raw_val:
            predicates.append(ReadPredicate(table=t, column=c, operator='like', value=raw_val))
        elif op in _COMPARISON_OPS and raw_val and raw_val.upper() != "NULL":
            predicates.append(ReadPredicate(table=t, column=c, operator=op, value=_coerce_value(raw_val, meta)))
        else:
            clause = f"{t}.{c} {op.upper()} {raw_val}".strip()
            notes.append(f"Apply filter: {clause}.")
            if quote := _find_quote([re.escape(raw_val)] if raw_val else [], src):
                requirements.append({
                    "quote": quote,
                    "rule": f"Apply filter {clause}.",
                    "columns": [ReadColumn(table=t, column=c)],
                })

    tr = spec.get("time_range")
    if tr:
        col_ref = tr.get("column") or {}
        t, c, meta = _resolve_column(col_ref.get("table"), col_ref.get("column"), visible)
        if not t or not c:
            return None
        referenced_tables.add(t)
        start, end = str(tr.get("start") or "").strip(), str(tr.get("end") or "").strip()
        years = [int(y) for y in re.findall(r"\b((?:19|20)\d{2})\b", src)]
        discrete_vs_years = (
            len(years) >= 2
            and max(years) - min(years) > 1
            and bool(re.search(r"\b(?:versus|vs\.?)\b", src, re.I))
            and not re.search(r"\b(?:between|from|through|until|to)\b", src, re.I)
            and start.startswith(f"{min(years)}-")
            and end.startswith(f"{max(years) + 1}-")
        )
        if discrete_vs_years:
            notes.append(f"Filter discrete comparison years {', '.join(map(str, sorted(set(years))))} on {t}.{c} separately (do not include intermediate years).")
        elif start or end:
            if start:
                predicates.append(ReadPredicate(table=t, column=c, operator=">=", value=_coerce_value(start, meta)))
            if end:
                predicates.append(ReadPredicate(table=t, column=c, operator="<", value=_coerce_value(end, meta)))
            bounds = " AND ".join(x for x in (f"{t}.{c} >= '{start}'" if start else "", f"{t}.{c} < '{end}'" if end else "") if x)
            notes.append(f"Use half-open time bounds: {bounds} ({tr.get('meaning', 'time range')}).")
            patterns = ([re.escape(start)] if start else []) + [r"\b(?:between|from|since|during|in\s+\d{4}|before|after)\b[^.?!]{0,60}"]
            if quote := _find_quote(patterns, src):
                requirements.append({
                    "quote": quote,
                    "rule": f"Filter {t}.{c} with half-open bounds {bounds}.",
                    "columns": [ReadColumn(table=t, column=c)],
                })

    for measure in [*(spec.get('measures') or []), *(spec.get('having') or [])]:
        ref = measure.get('column') or {}
        if table := resolve_table_name(ref.get('table') or '', visible):
            referenced_tables.add(table)
    joins = _resolve_joins(entity_table, referenced_tables, visible, st)
    if joins is None and len(referenced_tables) == 2 and not group_by_cols and len(predicates) == 1 and predicates[0].operator == 'like':
        joins = _resolve_joins(predicates[0].table, referenced_tables, visible, st)
    if joins is None:
        return None

    include_unmatched = spec.get("inclusion_policy") == "include_unmatched"
    aliases = {}
    for m in spec.get("measures") or []:
        agg = (m.get("aggregate") or "NONE").upper()
        if m.get("column") or agg == "COUNT":
            t, c, _ = _resolve_aggregate(agg, m.get("column"), visible, entity_table)
            if not t or not c:
                return None
            referenced_tables.add(t)
        else:
            t, c = entity_table, "*"
        if agg == "NONE":
            if m.get("formula"):
                notes.append(f"Compute {m.get('name') or 'metric'} as {m['formula']}.")
            continue
        if agg == "COUNT" and c == "*" and include_unmatched and joins:
            # Only this fact's match key excludes the null-extended row of its own branch.
            if not m.get('column'):
                facts = {link['fact_table'] for link in joins}
                if len(facts) != 1:
                    return None
                t, = facts
            match = next((link for link in joins if link['fact_table'] == t), None)
            if not match:
                return None
            c = match['fact_column']
        metric = ReadAggregate(
            table=t,
            column=c,
            function="COUNT" if agg == "COUNT_DISTINCT" else agg,
            distinct=True if agg == "COUNT_DISTINCT" else None,
        )
        aggregates.append(metric)
        if m.get("name"):
            aliases[m["name"].casefold()] = metric

    having = []
    for item in spec.get("having") or []:
        t, c, _ = _resolve_aggregate(item["aggregate"], item["column"], visible, entity_table)
        if not t or not c:
            return None
        having.append({**item, "column": {"table": t, "column": c}})

    if include_unmatched:
        notes.append(f"Preserve all {entity_table} rows even with no matching related rows (LEFT JOIN, 0 for unmatched counts/sums).")

    # V3 Phase-A carriers (transitional): offset / result mode pass through
    # unchanged (None stays None, distinct from explicit 0 / "all"). Invalid
    # values fail Step validation below and fall back to the planner.
    spec_offset = spec.get("offset")
    result_distinct = spec.get("result_distinct")
    if spec_offset:
        notes.append(f"Skip the first {spec_offset} rows (OFFSET {spec_offset}).")
    if result_distinct == "distinct":
        notes.append("Return each distinct value once (SELECT DISTINCT in the final result).")
    elif result_distinct == "all":
        notes.append("Preserve duplicate rows (no SELECT DISTINCT in the final result).")

    raw_tie_policy = spec.get("tie_policy") or "exact_limit"
    spec_limit = spec.get("limit")
    has_rank_signal = bool(
        spec_limit is not None
        or (spec.get("order_by") or [])
        or re.search(r"\b(?:ties?|tied|equal(?:ly)?|highest|most|top|lowest|least|best|worst|winners?|heaviest|lightest|largest|smallest|greatest|rank|ranking|ranked)\b", src, re.I)
    )
    tie_policy = "exact_limit" if (raw_tie_policy == "all_ties" and not has_rank_signal) else raw_tie_policy
    step_limit = None if tie_policy == "all_ties" else spec_limit
    if tie_policy == "all_ties":
        notes.append(f"Keep all ties at the cutoff{' (' + str(spec_limit) + ')' if spec_limit else ''} using DENSE_RANK or matching winning score.")
        order_col = group_by_cols[0] if group_by_cols else (ReadColumn(table=aggregates[0].table, column=aggregates[0].column) if aggregates and aggregates[0].column != "*" else None)
        if order_col and (quote := _find_quote([r"\b(?:ties?|tied|highest|most|top|lowest|least|best|winners?)\b[^.?!]{0,60}"], src)):
            requirements.append({
                "quote": quote,
                "rule": "Preserve all tied winners/cutoff rows without breaking ties arbitrarily.",
                "columns": [order_col],
            })

    order_keys: list[ReadOrderKey] = []
    for raw_ord in grounded_order_by(spec, grounding_text(st)):
        ord_str = str(raw_ord).strip()
        if lead_m := re.match(r"^(ASC|DESC)\s+(.+)$", ord_str, re.I):
            lead_dir, rest = lead_m.group(1).upper(), lead_m.group(2).strip()
            if trail_m := re.search(r"\s+(ASC|DESC)\s*$", rest, re.I):
                if trail_m.group(1).upper() == lead_dir:
                    ord_str = rest
            else:
                ord_str = f"{rest} {lead_dir}"
        m = _ORDER_RE.match(ord_str)
        if m:
            if m.group("table"):
                ot, oc, _ = _resolve_column(m.group("table"), m.group("column"), visible)
            else:
                hits = [_resolve_column(tbl, m.group("column"), visible) for tbl in sorted(referenced_tables)]
                hits = [h for h in hits if h[0] and h[1]]
                grouped = [hit for hit in hits if any((g.table, g.column) == hit[:2] for g in group_by_cols)]
                if not m.group('fn') and grouped:
                    hits = grouped
                ot, oc, _ = hits[0] if len(hits) == 1 else (None, None, None)
            fn = (m.group("fn") or "").upper()
            if fn in {"STDDEV_SAMP", "STDDEV_POP"}:
                fn = "STDDEV"
            is_distinct = bool(m.group("distinct")) or fn == "COUNT_DISTINCT"
            if is_distinct and fn not in {"COUNT", "COUNT_DISTINCT"}:
                return None
            direction = "DESC" if (m.group("dir") or "").upper() == "DESC" else "ASC"
            if not fn and not m.group("table") and (metric := aliases.get(m.group("column").casefold())):
                order_keys.append(ReadOrderKey(**metric.model_dump(), direction=direction))
            elif ot and oc and fn in {"", "COUNT", "COUNT_DISTINCT", "SUM", "AVG", "MIN", "MAX", "STDDEV"}:
                order_keys.append(ReadOrderKey(
                    table=ot,
                    column=oc,
                    direction=direction,
                    function=("COUNT" if fn == "COUNT_DISTINCT" else (fn or None)),
                    distinct=True if is_distinct else None,
                ))
        if not m:
            # Multi-word measure aliases ("total order value desc") cannot match
            # _ORDER_RE's single-token column; restore the metric key (exact alias
            # match only) instead of silently dropping the ranking key.
            text = " ".join(ord_str.casefold().split())
            direction = "ASC"
            if text.endswith(" desc"):
                direction, text = "DESC", text[:-5].strip()
            elif text.endswith(" asc"):
                text = text[:-4].strip()
            if metric := aliases.get(text):
                order_keys.append(ReadOrderKey(**metric.model_dump(), direction=direction))
        notes.append(f"Order by: {raw_ord}.")

    if group_by_cols or include_unmatched:
        expected_grain = "per_entity"
    elif aggregates:
        expected_grain = "scalar"
    else:
        expected_grain = None

    restated = (spec.get("restated_request") or st.get("user_request") or "Answer the query").strip()
    desc_parts = [restated] + notes
    description = " ".join(p for p in desc_parts if p)[:1200]

    try:
        step = Step.model_validate({
            "id": 1,
            "kind": "sql",
            "description": description,
            "target_entity": entity_table,
            "expected_grain": expected_grain,
            "include_unmatched": include_unmatched,
            "predicates": predicates,
            "aggregates": aggregates,
            "group_by": group_by_cols,
            "having": having,
            "order_by": order_keys,
            "limit": step_limit,
            "offset": spec_offset,
            "result_distinct": result_distinct,
        }).model_dump()
        validated_reqs = [ReadRequirement.model_validate(req).model_dump() for req in requirements if req.get("columns")]
    except Exception:
        return None

    bind_catalog_rank(step, rank)
    # Only used fact paths belong in the outer join; unused descendant tables would multiply measures.
    active_tables = {entity_table, *extra_filter_tables, *(h['column']['table'] for h in having)}
    for field in ('aggregates', 'predicates', 'group_by', 'order_by'):
        active_tables.update(item['table'] for item in step[field])
    while True:
        parents = {link['entity_table'] for link in joins if link['fact_table'] in active_tables}
        if parents <= active_tables:
            break
        active_tables.update(parents)
    joins = [link for link in joins if link['fact_table'] in active_tables]
    if joins:
        if expected_grain == "scalar":
            step["required_joins"] = joins
        else:
            step["metric_relationships"] = [link for link in joins if link['entity_table'] == entity_table]
            step["required_joins"] = [link for link in joins if link['entity_table'] != entity_table]
    if validated_reqs:
        step["read_requirements"] = validated_reqs
    step["step_source"] = "spec_bridge"
    step["tie_policy"] = tie_policy
    if include_unmatched and (sql := _compile_sibling_totals(spec, step, visible, st)):
        step["verified_read_sql"] = sql
    return step


def _compile_sibling_totals(spec, step, schema, state):
    """Preserve every parent. Reduce each declared child independently before joining."""
    from agent.sql_constraints import (
        _explicit_requirements, requests_fact_count, requests_include_unmatched, zero_on_empty_sum,
    )
    from sqlglot import exp

    request = grounding_text(state)
    links = step.get('metric_relationships') or []
    metrics, orders = step['aggregates'], step['order_by']
    if (state.get('backend', 'sqlite') != 'sqlite' or not requests_include_unmatched(request)
            or re.search(r'\b(?:distinct|unique|except|exclude\w*|without|not|offset|skip|page|limit|top)\b', request, re.I)
            or not zero_on_empty_sum(request) or step['tie_policy'] != 'exact_limit'
            or any(spec.get(k) for k in ('requires_planning', 'having', 'time_range', 'limit', 'offset', 'result_distinct'))
            or step.get('read_requirements') or step.get('required_joins')
            or len(links) != 2 or len(metrics) != 2 or len(spec['measures']) != 2
            or [m['function'] for m in metrics] != ['COUNT', 'SUM']
            or any(m.get('distinct') for m in metrics) or any(m.get('formula') for m in spec['measures'])
            or len(step['predicates']) != 1 or len(spec['filters']) != 1
            or not requests_fact_count(request, metrics[0]['table'])
            or not re.search(rf"\b(?:total|sum)(?: of)?\s+{re.escape(metrics[1]['column'])}\b", request, re.I)
            or len(orders) != 1 or len(spec.get('order_by') or []) != 1):
        return None
    parent = step['target_entity']
    keys = [c['name'] for c in schema[parent]['columns'] if c.get('pk')]

    # Coercion or different collations can split a text key into multiple child groups.
    def integer_key(table, column):
        return any(c['name'] == column and (c.get('type') or '').upper() == 'INTEGER'
                   for c in schema[table]['columns'])

    if len(keys) != 1 or not integer_key(parent, keys[0]):
        return None
    key = keys[0]
    order, pred = orders[0], step['predicates'][0]
    facts = {link['fact_table']: link for link in links}
    if (len(facts) != 2 or parent in facts or set(facts) != {m['table'] for m in metrics}
            or step['group_by'] != [{'table': parent, 'column': key}]
            or (order['table'], order['column'], order.get('function')) != (parent, key, None)
            or "''" in request or spec['filters'][0].get('origin') != 'user_words'
            or pred['operator'] != '=' or re.search(r'\bor\b', request, re.I)
            or pred['table'] != metrics[1]['table'] or not isinstance(pred['value'], str)
            or _explicit_requirements(request, schema, None)[0] != {
                (pred['table'], pred['column'], '=', pred['value'].casefold())}
            or re.findall(rf"\b{re.escape(pred['column'])}\s*=\s*'([^']+)'", request, re.I) != [pred['value']]):
        return None
    q = quote_identifier
    output, joins = [f'p.{q(key)}'], []
    names = {key.casefold()}
    for i, (metric, measure) in enumerate(zip(metrics, spec['measures'])):
        table, col = metric['table'], metric['column']
        link = facts[table]
        fk = link['fact_column']
        if (link['source'] != 'declared_fk' or (link['entity_table'], link['entity_column']) != (parent, key)
                or not integer_key(table, fk) or (i == 0 and col != fk) or not _column_not_null(schema, (table, col))):
            return None
        name = measure['name']
        if not name or name.casefold() in names:
            return None
        names.add(name.casefold())
        where = ''
        if table == pred['table']:
            literal = exp.Literal.string(pred['value']).sql(dialect='sqlite')
            where = f" WHERE {q(pred['column'])} = {literal}"
        branch = (f"SELECT {q(fk)} AS k, {metric['function']}({q(col)}) AS v "
                  f"FROM {q(table)}{where} GROUP BY {q(fk)}")
        joins.append(f"LEFT JOIN ({branch}) AS b{i} ON p.{q(key)} = b{i}.k")
        output.append(f"COALESCE(b{i}.v, 0) AS {q(name)}")
    return (f"SELECT {', '.join(output)} FROM {q(parent)} AS p {' '.join(joins)} "
            f"ORDER BY p.{q(key)} {order['direction']}")


def _compile_verified_ranking(spec, step, schema, state):
    """Compile a grounded per-entity rank with group eligibility or a filtered fact count."""
    if (not step.get("limit") or not step["order_by"]
            # V3 Phase-A carriers: the DAG emitter has no OFFSET / result-DISTINCT
            # stage, so emitting it here would silently drop either carrier.
            or step.get("offset") or step.get("result_distinct") == "distinct"
            or len(spec.get("order_by") or []) != len(step["order_by"]) or step["include_unmatched"]
            or state.get("backend", "sqlite") != "sqlite" or spec.get("time_range")
            or len(step["predicates"]) != len(spec.get("filters") or [])):
        return None

    source = unicodedata.normalize("NFKC", grounding_text(state))
    if (requested_only_column(source, schema)
            or requested_result_columns(source)
            or re.search(r"\bcolumns\s*:\s*[^.!?\n;]+", source, re.I)):
        return None  # The DAG currently projects the grouped entity and its measures together.
    if not step["having"]:
        if not step["predicates"] or len(step["aggregates"]) != 1:
            return None
        count = step["aggregates"][0]
        if count["function"] != "COUNT" or count.get("distinct"):
            return None
        counted = (count["table"], count["column"])
        compared = {(p["table"], p["column"]) for p in step["predicates"]}
        matched_keys = {(link['fact_table'], link['fact_column']) for link in step.get('metric_relationships', [])}
        if counted[1] != "*" and counted not in (compared | matched_keys) and not _column_not_null(schema, counted):
            return None  # A count of a nullable field need not count the filtered fact rows.

    entity = step["target_entity"]
    joins = [*step.get("metric_relationships", []), *step.get("required_joins", [])]
    identity = sorted(_entity_identity(schema, entity, joins))
    group = [(c["table"], c["column"]) for c in step["group_by"]]
    if not identity or not set(identity) <= set(group) or any(t != entity for t, _ in group):
        return None
    for measure in spec.get("measures") or []:
        if measure.get("formula"):
            return None
        if measure["aggregate"] == "NONE":
            t, c, _ = _resolve_column(**(measure.get("column") or {"table": None, "column": None}), schema=schema)
            if t != entity or c is None:
                return None
    if group == identity:
        labels = [c["name"] for c in schema[entity]["columns"] if c["name"].casefold() in {"title", "name"}]
        if len(labels) == 1:
            group.append((entity, labels[0]))
    secondary = {}
    hidden_keys = []
    stated_tie = stated_entity_tie_break(source, entity, schema)
    for item in step['order_by'][1:]:
        key = item['table'], item['column']
        if item.get('function') or key in secondary:
            return None
        if key not in group:
            if key[0] != entity or (key[1], item['direction']) != stated_tie:
                return None
            # The complete entity key determines this column. Keep it only for sorting.
            group.append(key)
            hidden_keys.append(key[1])
        secondary[key] = item['direction']
    for key in identity:
        secondary.setdefault(key, 'ASC')

    minimums = set(requested_group_minimums(source, schema))
    having = []
    for i, item in enumerate(step["having"], 1):
        col = ColRef.model_validate(item["column"])
        op, threshold = group_threshold(item["aggregate"], item["operator"], item["threshold"])
        if (item["aggregate"], col.column, op) != ("COUNT", "*", ">=") or (col.table, threshold) not in minimums:
            return None
        metric = MetricExpr(alias=f"_eligibility_{i}", agg="COUNT", column=col, projected=False)
        having.append(HavingPredicate(metric=metric, op=op, threshold=threshold))

    rank_key = step["order_by"][0]
    measures = []
    ranked_aliases = []
    for item, bound in zip((m for m in spec["measures"] if m["aggregate"] != "NONE"), step["aggregates"], strict=True):
        col = ColRef(table=bound["table"], column=bound["column"])
        agg = 'COUNT_DISTINCT' if bound.get('distinct') else bound['function']
        alias = aggregate_heading(agg, col.table, col.column, item['name'], source, single_metric=len(step['aggregates']) == 1)
        measures.append(MetricExpr(alias=alias, agg=agg, column=col))
        if all(rank_key.get(key) == value for key, value in bound.items()):
            ranked_aliases.append(alias)
    if len(ranked_aliases) != 1:
        return None

    predicates = []
    normalized = normalized_text(source)
    for item in step["predicates"]:
        col = ColRef(table=item["table"], column=item["column"])
        value = str(item["value"])
        match = re.search(re.escape(value), source, re.I) if contains_value(normalized, value) else None
        if not match:
            return None
        literal = LiteralValue(value=item["value"], source="user_span",
                               span=SpanEvidence(start=match.start(), end=match.end()))
        predicates.append(ValuePredicate(column=col, op=item["operator"], values=(literal,)))

    identifiers = set(identity) | {(link["fact_table"], link["fact_column"]) for link in joins}
    table_info = {}
    profile = {"tables": []}
    for t in {entity, *(m.column.table for m in measures), *(p.column.table for p in predicates),
              *(h.metric.column.table for h in having)}:
        if schema[t].get("kind") != "table":
            return None
        columns = [{**c, "role": "identifier" if (t, c["name"]) in identifiers or c.get("pk") else
                    "metric" if re.search(r"INT|REAL|FLOA|DOUB|NUM|DEC", c.get("type") or "", re.I) else "other"}
                   for c in schema[t]["columns"]]
        table_info[t] = TableMeta(t, {c["name"]: c["role"] for c in columns})
        profile["tables"].append({"name": t, "columns": columns})
    proofs = [ForeignKeyProof(link["fact_table"], link["fact_column"], link["entity_table"], link["entity_column"],
                              "declared_fk" if link["source"] == "declared_fk" else "verified_unique") for link in joins]
    if len({(p.child, p.parent) for p in proofs}) != len(proofs):
        return None  # The current DAG join takes one verified key pair per edge.
    ir = IntentIR(entity_table=entity, grain_columns=tuple(ColRef(table=t, column=c) for t, c in group),
                  measures=tuple(measures), filters=tuple(predicates), having=tuple(having),
                  rank=RankSpec(by_alias=ranked_aliases[0], direction=rank_key["direction"],
                                limit=step["limit"], ties="deterministic_one"))
    if validate_ir_invariants(ir, profile, request=source):
        return None
    try:
        return compile_grouped_rank(
            ir, DagSchema(tables=table_info, fks=proofs),
            secondary_order=tuple((c, direction) for (_, c), direction in secondary.items()),
            hidden_order_keys=tuple(hidden_keys),
        )
    except PlanError:
        return None


def _compile_catalog_count(spec, step, state):
    """Compile one distinct count filtered through a verified join and a bound catalog pattern."""
    if (state.get('backend', 'sqlite') != 'sqlite' or step['expected_grain'] != 'scalar' or step['include_unmatched']
            or step.get("offset") or step.get("result_distinct") == "distinct"
            or any(spec.get(k) for k in ('having', 'limit', 'order_by', 'time_range')) or step.get('read_requirements')
            or any(len(spec.get(k) or []) != 1 for k in ('measures', 'filters')) or len(step['predicates']) != 1):
        return None
    measure, predicate = spec['measures'][0], step['predicates'][0]
    joins = step.get('required_joins') or []
    if measure['aggregate'] != 'COUNT_DISTINCT' or measure.get('formula') or predicate['operator'] != 'like' or len(joins) != 1:
        return None
    metric, link = step['aggregates'][0], joins[0]
    parent, child = link['entity_table'], link['fact_table']
    if {parent, child} != {predicate['table'], metric['table']}:
        return None
    def field(t, c):
        return f'{quote_identifier(t)}.{quote_identifier(c)}'
    import sqlglot
    pattern = sqlglot.exp.Literal.string(predicate['value']).sql(dialect='sqlite')
    alias = aggregate_heading('COUNT_DISTINCT', metric['table'], metric['column'], measure['name'],
                              grounding_text(state), single_metric=True)
    return (f"SELECT COUNT(DISTINCT {field(metric['table'], metric['column'])}) AS {quote_identifier(alias)} "
            f"FROM {quote_identifier(child)} JOIN {quote_identifier(parent)} ON {field(parent, link['entity_column'])} = "
            f"{field(child, link['fact_column'])} WHERE {field(predicate['table'], predicate['column'])} LIKE {pattern}")


def _compile_distinct_listing(spec, step, schema, state):
    """Deterministic flat SELECT DISTINCT for result_distinct='distinct' specs.

    Narrow by design (fail-closed): flat listing only -- no aggregates,
    HAVING, or aggregate ordering (those keep the planner/LLM path, which
    receives the step's result_distinct instruction and checker enforcement).
    Returns None whenever any binding cannot be emitted exactly.
    """
    if (state.get('backend', 'sqlite') != 'sqlite' or step.get('result_distinct') != 'distinct'
            or step.get('aggregates') or step.get('having')):
        return None
    entity = step.get('target_entity')
    if (not entity or schema.get(entity, {}).get('kind') != 'table'
            or any(step.get(k) for k in ('required_joins', 'metric_relationships', 'include_unmatched',
                                          'read_requirements', 'group_by'))
            or any(spec.get(k) for k in ('requires_planning', 'having', 'time_range', 'group_by'))
            or step.get('tie_policy') != 'exact_limit'
            or len(step.get('predicates') or []) != len(spec.get('filters') or [])
            or len(step.get('order_by') or []) != len(spec.get('order_by') or [])):
        return None

    def field(t, c):
        return f'{quote_identifier(t)}.{quote_identifier(c)}'

    projection = []
    for m in spec.get('measures') or []:
        if m.get('aggregate') != 'NONE' or m.get('formula') or not m.get('column'):
            return None
        t, c, _ = _resolve_column(m['column'].get('table'), m['column'].get('column'), schema)
        if t != entity or not c or c == '*' or (t, c) in projection:
            return None
        projection.append((t, c))
    orders = step.get('order_by') or []
    ordered = {(o['table'], o['column']) for o in orders}
    if (not projection or not ordered <= set(projection) or any(o.get('function') for o in orders)
            or len(ordered) != len(orders)
            or ((step.get('limit') is not None or step.get('offset')) and ordered != set(projection))
            or any(p['table'] != entity for p in step.get('predicates') or [])):
        return None

    import sqlglot

    def literal(value):
        if isinstance(value, bool):
            return '1' if value else '0'
        if isinstance(value, (int, float)):
            return repr(value)
        return sqlglot.exp.Literal.string(str(value)).sql(dialect='sqlite')

    clauses = []
    for p in step.get('predicates') or []:
        if p['operator'] not in {'=', '!=', '>', '>=', '<', '<=', 'like'}:
            return None
        op = 'LIKE' if p['operator'] == 'like' else p['operator']
        clauses.append(f"{field(p['table'], p['column'])} {op} {literal(p['value'])}")

    sql = f"SELECT DISTINCT {', '.join(field(t, c) for t, c in projection)} FROM {quote_identifier(entity)}"
    if clauses:
        sql += ' WHERE ' + ' AND '.join(clauses)
    if step.get('order_by'):
        sql += ' ORDER BY ' + ', '.join(
            f"{field(o['table'], o['column'])} {o['direction']}" for o in step['order_by'])
    limit, offset = step.get('limit'), step.get('offset')
    if limit is not None:
        sql += f' LIMIT {int(limit)}'
        if offset:
            sql += f' OFFSET {int(offset)}'
    elif offset:
        sql += f' LIMIT -1 OFFSET {int(offset)}'
    return sql


def bridge_spec_to_plan(spec: dict, state: dict) -> dict | None:
    """Compile converged TaskSpec into a validated single-step execution plan state update."""
    visible = _visible_schema(state, None)
    step = spec_to_step(spec, visible, state)
    if step is None:
        return None
    sql = (_compile_verified_ranking(spec, step, visible, state) or _compile_catalog_count(spec, step, state)
           or _compile_distinct_listing(spec, step, visible, state))
    if not sql and config.get_setting("QUARRY_COMPILE_GROUPED_THRESHOLD", "0") == "1":
        if not spec.get("requires_planning") and not spec.get("time_range"):
            sql = compile_grouped_threshold_select(step, visible, dialect=state.get("backend", "sqlite"))
    if sql:
        step["verified_read_sql"] = sql
    elif spec.get("requires_planning"):
        return None  # Planner-owned spec without deterministic SQL proof.
    target = state.get("target_db")
    if target:
        from db.backends import get_backend

        backend = get_backend(state.get("backend", "sqlite"))
        try:
            backend.validate_plan(target, [step])
        except ValueError:
            return None

    ledger = list(state.get("evidence_ledger") or [])
    for link in [*(step.get("metric_relationships") or []), *(step.get("required_joins") or [])]:
        ledger.append({
            "source": link["source"],
            "target": link["entity_table"],
            "coverage": link["coverage"],
            "finding": f"{link['fact_table']}.{link['fact_column']} joins {link['entity_table']}.{link['entity_column']}.",
            "supports": ["join_grounding"],
            "contradicts": [],
        })
    ledger.append({
        "source": "spec_bridge",
        "target": step.get("target_entity") or "query",
        "finding": "Compiled high-confidence TaskSpec directly into validated Step, bypassing planner LLM.",
        "supports": ["direct_spec_step"],
        "contradicts": [],
    })
    return {
        "plan": [step],
        "requested_entity": step.get("target_entity") or state.get("requested_entity"),
        "decision_verdict": "execute",
        "questions": [],
        "evidence_ledger": ledger,
        "uncertainty": [],
        "last_error": None,
    }


def compile_grouped_threshold_select(
    step: dict,
    schema: dict,
    *,
    dialect: str = "sqlite",
) -> str | None:
    """Deterministically compile a single-table canonical Step grouped-threshold SELECT via SQLGlot AST.

    Consumes ONLY canonical agent.schemas.Step fields (predicates, group_by, aggregates without alias,
    having with column:{table,column}, structured order_by dicts, result_distinct, limit, offset).
    Fails closed (returns None) for joins, formulas, legacy alternate keys, unconsumed material fields,
    tie_policy='all_ties', STDDEV on sqlite, or any unproved obligation.
    """
    import math
    from sqlglot import exp as sexp

    if not isinstance(step, dict) or not isinstance(schema, dict):
        return None
    # Fail closed on ANY unsupported or unconsumed material field
    for forbidden in (
        "required_joins", "metric_relationships", "include_unmatched",
        "write_actions", "result_ref", "definition_terms",
        "read_requirements", "formula_order_by", "filters", "fast_count",
        "amount_product", "rank_amount_product", "prior_result_order",
        "time_range", "bucket_groups", "prior_run_id", "subquery",
    ):
        if step.get(forbidden):
            return None
    tie_policy = step.get("tie_policy")
    if tie_policy not in (None, "exact_limit", "deterministic_one"):
        return None
    if step.get("result_distinct") not in (None, "all", "distinct"):
        return None
    if step.get("kind") not in (None, "sql"):
        return None

    entity = step.get("target_entity")
    if not entity or entity not in schema or not isinstance(schema[entity], dict):
        return None
    ent_meta = schema[entity]
    if ent_meta.get("kind") in {"view", "index"}:
        return None
    col_types = {
        str(c.get("name")): str(c.get("type") or "")
        for c in (ent_meta.get("columns") or [])
        if isinstance(c, dict) and c.get("name")
    }
    if not col_types:
        return None

    group_by = step.get("group_by") or []
    having = step.get("having") or []
    aggs = step.get("aggregates") or []
    predicates = step.get("predicates") or []
    order_by = step.get("order_by") or []
    if not group_by or not having:
        return None

    out_dialect = "postgres" if dialect == "postgres" else "duckdb" if dialect == "duckdb" else "sqlite"

    def _qcol(tbl: str | None, col: str | None) -> sexp.Column | None:
        if tbl != entity:
            return None
        if not col or col not in col_types:
            return None
        return sexp.column(col, quoted=True)

    def _build_agg(fn_raw: str, tbl: str | None, cname: str | None, is_dist: bool) -> tuple[sexp.Expression, tuple[str, bool, str]] | None:
        fn = str(fn_raw or "").upper()
        if fn == "COUNT_DISTINCT":
            fn = "COUNT"
            is_dist = True
        if fn == "COUNT" and cname == "*":
            if tbl != entity or is_dist:
                return None
            return sexp.Count(this=sexp.Star()), ("COUNT", False, "*")
        if fn == "STDDEV" and out_dialect == "sqlite":
            return None
        cnode = _qcol(tbl, cname)
        if cnode is None:
            return None
        inner: sexp.Expression = sexp.Distinct(expressions=[cnode]) if is_dist else cnode
        cls_map = {
            "COUNT": sexp.Count,
            "SUM": sexp.Sum,
            "AVG": sexp.Avg,
            "MIN": sexp.Min,
            "MAX": sexp.Max,
            "STDDEV": sexp.Stddev,
        }
        cls = cls_map.get(fn)
        if cls is None:
            return None
        return cls(this=inner), (fn, is_dist, str(cname).casefold())

    select_exprs: list[sexp.Expression] = []
    group_exprs: list[sexp.Expression] = []
    order_targets: dict[tuple[str, str, str, bool], sexp.Expression] = {}
    expected_groups: list[tuple[str, str]] = []

    for g in group_by:
        if not isinstance(g, dict) or set(g.keys()) - {"table", "column"}:
            return None
        gnode = _qcol(g.get("table"), g.get("column"))
        if gnode is None:
            return None
        select_exprs.append(gnode)
        group_exprs.append(gnode.copy())
        col_name = str(g["column"])
        expected_groups.append((entity, col_name))
        order_targets[(entity.casefold(), col_name.casefold(), "", False)] = gnode.copy()

    expected_aggregates: list[dict] = []
    for idx_a, agg in enumerate(aggs):
        # Canonical ReadAggregate has {table, column, function, distinct?} — NO alias/formula!
        if not isinstance(agg, dict) or set(agg.keys()) - {"table", "column", "function", "distinct"}:
            return None
        if not isinstance(agg.get("table"), str) or not isinstance(agg.get("column"), str):
            return None
        fn = str(agg.get("function") or "").upper()
        is_dist = bool(agg.get("distinct"))
        built = _build_agg(fn, agg["table"], agg["column"], is_dist)
        if built is None:
            return None
        aexpr, sig = built
        alias = f"metric_{idx_a + 1}"
        select_exprs.append(sexp.alias_(aexpr, alias, quoted=True))
        expected_aggregates.append({"table": agg["table"], "column": agg["column"], "function": sig[0], "distinct": sig[1]})
        order_targets[(agg["table"].casefold(), agg["column"].casefold(), sig[0], sig[1])] = aexpr.copy()

    stmt = sexp.select(*select_exprs).from_(sexp.table_(entity, quoted=True))
    if step.get("result_distinct") == "distinct":
        stmt = stmt.distinct()

    # Canonical ReadPredicate: {table, column, operator, value}
    op_map = {"=": sexp.EQ, "!=": sexp.NEQ, ">": sexp.GT, ">=": sexp.GTE, "<": sexp.LT, "<=": sexp.LTE}
    expected_predicates: list[dict] = []
    for flt in predicates:
        if not isinstance(flt, dict) or set(flt.keys()) - {"table", "column", "operator", "value"}:
            return None
        fnode = _qcol(flt.get("table"), flt.get("column"))
        if fnode is None:
            return None
        fop = str(flt.get("operator") or "").lower()
        val = flt.get("value")
        if isinstance(val, bool):
            lit = sexp.Literal.number(1 if val else 0) if out_dialect == "sqlite" else sexp.Boolean(this=val)
        elif isinstance(val, (int, float)):
            if not math.isfinite(float(val)):
                return None
            lit = sexp.Literal.number(val)
        elif isinstance(val, str):
            lit = sexp.Literal.string(val)
        else:
            return None
        if fop == "like":
            if not isinstance(val, str):
                return None
            pred = sexp.Like(this=fnode, expression=lit)
        elif fop in op_map:
            pred = op_map[fop](this=fnode, expression=lit)
        else:
            return None
        stmt = stmt.where(pred)
        expected_predicates.append({"table": flt["table"], "column": flt["column"], "operator": fop, "value": val})

    stmt = stmt.group_by(*group_exprs)

    # Canonical Having: {aggregate, column: {table, column}, operator, threshold}
    expected_having: list[dict] = []
    for hv in having:
        if not isinstance(hv, dict) or set(hv.keys()) - {"aggregate", "column", "operator", "threshold"}:
            return None
        hcol = hv.get("column")
        if not isinstance(hcol, dict) or set(hcol.keys()) - {"table", "column"}:
            return None
        built = _build_agg(str(hv.get("aggregate") or ""), hcol.get("table"), hcol.get("column"), False)
        if built is None:
            return None
        hexpr, hsig = built
        hop = str(hv.get("operator") or "")
        thr = hv.get("threshold")
        if hop not in op_map or isinstance(thr, bool) or not isinstance(thr, (int, float)) or not math.isfinite(float(thr)):
            return None
        stmt = stmt.having(op_map[hop](this=hexpr, expression=sexp.Literal.number(thr)))
        expected_having.append({
            "aggregate": hsig[0],
            "distinct": hsig[1],
            "column": {"table": hcol["table"], "column": hcol["column"]},
            "operator": hop,
            "threshold": thr,
        })

    # Canonical ReadOrderKey dicts ONLY (never string order parsing)
    order_nodes: list[sexp.Expression] = []
    for ord_item in order_by:
        if not isinstance(ord_item, dict) or set(ord_item.keys()) - {"table", "column", "direction", "function", "distinct"}:
            return None
        otbl = str(ord_item.get("table") or "").casefold()
        ocol = str(ord_item.get("column") or "").casefold()
        ofn = str(ord_item.get("function") or "").upper()
        odist = bool(ord_item.get("distinct"))
        odir = str(ord_item.get("direction") or "").upper()
        if odir not in {"ASC", "DESC"}:
            return None
        if ofn == "COUNT_DISTINCT":
            ofn, odist = "COUNT", True
        target = order_targets.get((otbl, ocol, ofn, odist))
        if target is None:
            return None
        order_nodes.append(sexp.Ordered(this=target.copy(), desc=(odir == "DESC")))
    if order_nodes:
        stmt = stmt.order_by(*order_nodes)

    limit = step.get("limit")
    offset = step.get("offset")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
        return None
    if offset is not None and (isinstance(offset, bool) or not isinstance(offset, int) or offset < 0):
        return None
    if limit is not None:
        stmt = stmt.limit(limit)
        if offset and offset > 0:
            stmt = stmt.offset(offset)
    elif offset and offset > 0:
        if out_dialect == "sqlite":
            stmt = stmt.limit(-1).offset(offset)
        else:
            stmt = stmt.offset(offset)

    # Full obligation proof before returning SQL (shape alone never passes!)
    try:
        from agent.verification.proofs import build_proof_context, prove_grouped_threshold

        proof = prove_grouped_threshold(
            build_proof_context(stmt),
            required_group_count=len(group_by),
            expected_source=entity,
            expected_groups=expected_groups,
            expected_predicates=expected_predicates,
            expected_aggregates=expected_aggregates,
            expected_having=expected_having,
            expected_result_distinct=(step.get("result_distinct") == "distinct"),
        )
        if not proof.is_proved:
            return None
    except Exception:
        return None

    return stmt.sql(dialect=out_dialect)
