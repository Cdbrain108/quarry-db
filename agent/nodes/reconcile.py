"""Deterministic-first semantic reconciler comparing independent Reader A and Reader B specs."""
import json
import logging
import re
from datetime import date, timedelta
from typing import Any

from sqlglot import exp, parse_one
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import build_scope

import config
from agent.contracts import (
    assess_missing_gap,
    is_explicit_schema_absence,
    repeated_clarification_answer,
    resolve_secondary_order_and_ties,
)
from agent.contracts.gaps import is_spurious_gap_complaint
from agent.contracts.equivalence import align_pair_identity, normalize_count_population, requests_full_population
from agent.evidence import _SUBREQUEST_ANAPHOR_RE, resolve_table_name
from agent.failures import build_failure_updates
from agent.grouped_metrics import RANK_BY, catalog_rank
from agent.grounding import contains_value, grounded_order_by, grounding_text, normalized_text, parse_in_values, stated_entity_tie_break
from agent.intent_ir import group_threshold
from agent.spec_bridge import _resolve_joins, bridge_spec_to_plan, matched_parent_key
from agent.sql_constraints import (
    TIED_RESULTS, _column_not_null, _comparison, _distinct_day_minimum, _entity_identity, _explicit_requirements, _has_per_entity_grain,
    _request_shape, _requested_absence_link, _requested_month, _signed_total, _sql_literal, _stated_entity_labels, column_owner,
    filtered_row_field, ground_spec_interval, is_month_formula, requested_absence_parent, requested_calendar_day_eligibility,
    explicit_calendar_month, requested_date_interval, requested_distinct_id, requested_group_minimums, requested_only_column, requested_positive_sum,
    requested_slot_overlap, requests_fact_count, requests_include_unmatched, requests_scalar_percentage, stated_group_sum_difference, stated_sum_status,
    table_name_forms, zero_on_empty_sum,
)
from db.discovery import catalog_year_patterns, load_glossary_entries, match_glossary_amount_product
from db.relationships import declared_metric_paths
from agent.spec_schemas import Difference, Reconciliation, TaskSpec


def _valid_columns(schema: dict) -> set[tuple[str, str]]:
    cols = set()
    for table, meta in (schema or {}).items():
        if meta.get("kind") == "index":
            continue
        for col in meta.get("columns", []):
            cols.add((table.casefold(), col["name"].casefold()))
    return cols


def validate_spec_columns(spec: dict, schema: dict) -> list[str]:
    """Deterministically reject any table/column not present in the live schema."""
    valid = _valid_columns(schema)
    valid_tables = {t for t, _ in valid}
    errors = []
    for table in spec.get("tables_needed") or []:
        if table.casefold() not in valid_tables:
            errors.append(f"Unknown table: {table}")
    for flt in spec.get("filters") or []:
        ref = flt.get("column") or {}
        pair = (str(ref.get("table", "")).casefold(), str(ref.get("column", "")).casefold())
        if pair not in valid:
            errors.append(f"Unknown filter column: {ref.get('table')}.{ref.get('column')}")
    for grp in spec.get("group_by") or []:
        pair = (str(grp.get("table", "")).casefold(), str(grp.get("column", "")).casefold())
        if pair not in valid:
            errors.append(f"Unknown group_by column: {grp.get('table')}.{grp.get('column')}")
    aggregates = [*(spec.get("measures") or []), *(spec.get("having") or [])]
    for measure in aggregates:
        if ref := measure.get("column"):
            table, column = ref["table"].casefold(), ref["column"].casefold()
            if (table, column) not in valid and not (
                table in valid_tables and column == "*" and measure.get("aggregate") == "COUNT"
            ):
                errors.append(f"Unknown aggregate column: {ref['table']}.{ref['column']}")
    tr = spec.get("time_range")
    if tr and isinstance(tr, dict):
        ref = tr.get("column") or {}
        pair = (str(ref.get("table", "")).casefold(), str(ref.get("column", "")).casefold())
        if pair not in valid:
            errors.append(f"Unknown time_range column: {ref.get('table')}.{ref.get('column')}")

    import config as _cfg
    if _cfg.get_setting("QUARRY_STRICT_SPEC_GUARDS", "1") != "0":
        col_meta = {
            (t.casefold(), str(c.get("name") or "").casefold()): c
            for t, meta in (schema or {}).items()
            for c in (meta.get("columns") or [])
        }
        all_col_names = {c for _, c in col_meta}
        pk_cols = _table_keys(schema)
        # M1 guard: reject non-numeric literal on numeric column or literal matching a column name
        for flt in spec.get("filters") or []:
            ref = flt.get("column") or {}
            t_cf, c_cf = str(ref.get("table", "")).casefold(), str(ref.get("column", "")).casefold()
            cmeta = col_meta.get((t_cf, c_cf))
            if not cmeta:
                continue
            ctype = str(cmeta.get("type") or "").upper()
            is_num = any(tok in ctype for tok in ("INT", "REAL", "FLOAT", "DOUBLE", "NUM", "DEC"))
            val = str(flt.get("value") or "").strip()
            op = str(flt.get("operator") or "").lower()
            if op in {"=", "!=", ">", ">=", "<", "<="} and _is_qualified_column_ref(val, t_cf, col_meta):
                continue
            if is_num and val and op in {"=", "!=", ">", ">=", "<", "<="}:
                try:
                    float(val)
                except ValueError:
                    errors.append(f"Invalid non-numeric filter literal {val!r} on numeric column {ref.get('table')}.{ref.get('column')}")
            if is_num and val and val.casefold() in all_col_names:
                errors.append(f"Filter literal {val!r} equals a column name on {ref.get('table')}.{ref.get('column')}")
        # R3 guard: reject SUM/AVG/MEDIAN/STDDEV on primary-key / identifier columns
        for measure in aggregates:
            agg = str(measure.get("aggregate") or "").upper()
            ref = measure.get("column")
            if agg in {"SUM", "AVG", "MEDIAN", "STDDEV"} and isinstance(ref, dict):
                t_cf, c_cf = str(ref.get("table", "")).casefold(), str(ref.get("column", "")).casefold()
                if c_cf in pk_cols.get(t_cf, set()):
                    errors.append(f"Invalid {agg} on identifier column {ref.get('table')}.{ref.get('column')}")
    return errors


_QUALIFIED_COL_REF_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)")


def _is_qualified_column_ref(val: str, target_table_cf: str, col_meta: dict) -> bool:
    """Return True when val is a schema-verified alias.col reference (not a literal)."""
    m = _QUALIFIED_COL_REF_RE.fullmatch((val or "").strip())
    if not m:
        return False
    alias_cf, other_col_cf = m.group(1).casefold(), m.group(2).casefold()
    if (alias_cf, other_col_cf) in col_meta:
        return True
    if (target_table_cf, other_col_cf) not in col_meta:
        return False
    stem = target_table_cf[:-1] if len(target_table_cf) > 3 and target_table_cf.endswith("s") else target_table_cf
    return bool(
        alias_cf == target_table_cf
        or alias_cf.startswith(stem)
        or target_table_cf.startswith(alias_cf.rstrip("0123456789_"))
        or re.fullmatch(r"[a-z]_?[0-9]+|other(?:_[a-z0-9]+)?|prev|next|self|twin|peer", alias_cf)
    )


def _declared_fk_links(schema: dict) -> list[tuple[str, str, str, str]]:
    """Declared FK edges as (child_table, child_col, parent_table, parent_col), casefolded."""
    links = []
    for table, meta in (schema or {}).items():
        if meta.get("kind") == "index":
            continue
        for fk in meta.get("foreign_keys") or []:
            child_col = str(fk.get("from") or "").casefold()
            parent_col = str(fk.get("to") or "").casefold()
            parent = str(fk.get("table") or "")
            if child_col and parent and parent_col:
                links.append((table.casefold(), child_col, parent.casefold(), parent_col))
    return links


def _ground_parent_key_owner(spec: dict, schema: dict) -> dict:
    """Rebind a group_by naming a parent key under the child table that FK-references it.

    Representation-only: applies only when exactly one declared FK from the named
    (child) table targets the named column on a parent already in tables_needed.
    Ambiguous or unproven owners are left untouched so validate_spec_columns
    still rejects them strictly.
    """
    if not spec or not schema:
        return spec
    valid = _valid_columns(schema)
    tables = {str(t).casefold() for t in spec.get("tables_needed") or []}
    links = _declared_fk_links(schema)
    groups, changed = [], False
    for grp in spec.get("group_by") or []:
        pair = (str(grp.get("table") or "").casefold(), str(grp.get("column") or "").casefold())
        if pair in valid:
            groups.append(grp)
            continue
        candidates = {(pt, pc) for ct, _cc, pt, pc in links
                      if ct == pair[0] and pc == pair[1] and pt in tables and (pt, pc) in valid}
        if len(candidates) != 1:
            return spec
        pt, pc = next(iter(candidates))
        canon_t = next(t for t in schema if t.casefold() == pt)
        canon_c = next(c["name"] for c in schema[canon_t].get("columns") or []
                       if str(c.get("name") or "").casefold() == pc)
        groups.append({"table": canon_t, "column": canon_c})
        changed = True
    return {**spec, "group_by": groups} if changed else spec


_PREDECESSOR_EXPR = re.compile(
    r"^\s*(?:(?P<num>\d+(?:\.\d+)?)\s*\*\s*preceding(?:[._](?P<col_a>\w+))?"
    r"|preceding(?:[._](?P<col_b>\w+))?\s*\*\s*(?P<num2>\d+(?:\.\d+)?))\s*$", re.I)


def _ground_predecessor_comparison(spec: dict, request: str, schema: dict) -> dict:
    """Hand an explicitly predecessor-relative comparison to planning as a nested read.

    A flat TaskSpec filter value must be a literal, so e.g. ``0.5 * preceding.copies``
    is not encodable there. When (and only when) the request states a preceding-row
    comparison with an explicit sequence ordering, the group partition is a single
    declared-FK parent key, and the referenced column is on the filtered table,
    drop that one filter, preserve the original comparison verbatim in an
    assumption, and set requires_planning. Every other non-numeric literal is
    left untouched for the strict validator to reject.
    """
    if not spec or not schema or not re.search(r"\b(?:preceding|predecessor|previous)\b", request, re.I):
        return spec
    seq = re.search(r"\b(?:sequence|sequenced|ordered|order)\b[^.]*?\bby\b\s*([^.]+)", request, re.I)
    if not seq:
        return spec
    clause = seq.group(1)
    col_meta = {(t.casefold(), str(c.get("name") or "").casefold()): c
                for t, meta in (schema or {}).items() for c in (meta.get("columns") or [])}
    groups = [(str(g.get("table") or "").casefold(), str(g.get("column") or "").casefold())
              for g in spec.get("group_by") or []]
    links = _declared_fk_links(schema)
    filters, assumptions, changed = [], list(spec.get("assumptions") or []), False
    for flt in spec.get("filters") or []:
        val = str(flt.get("value") or "").strip()
        match = _PREDECESSOR_EXPR.match(val)
        ref = flt.get("column") or {}
        pair = (str(ref.get("table") or "").casefold(), str(ref.get("column") or "").casefold())
        meta = col_meta.get(pair)
        ctype = str((meta or {}).get("type") or "").upper()
        is_num = any(tok in ctype for tok in ("INT", "REAL", "FLOAT", "DOUBLE", "NUM", "DEC"))
        try:
            float(val)
            literal = True
        except ValueError:
            literal = False
        if not match or not is_num or literal or str(flt.get("operator") or "").casefold() not in {
                "=", "!=", ">", ">=", "<", "<="}:
            filters.append(flt)
            continue
        pred_col = (match.group("col_a") or match.group("col_b") or "").casefold()
        table_cols = {c for t, c in col_meta if t == pair[0]}
        if pred_col and pred_col not in table_cols:
            return spec
        # Sequence columns: this table's columns named in the stated ordering clause, in order.
        hits = sorted((clause.casefold().find(c), c) for c in table_cols
                      if re.search(rf"\b{re.escape(c)}\b", clause, re.I))
        order = [c for pos, c in hits if pos >= 0]
        partition = [link for link in links if link[0] == pair[0] and (link[2], link[3]) in groups]
        if not order or len(groups) != 1 or len(partition) != 1 or len(assumptions) >= 6:
            return spec
        changed = True
        assumptions.append({
            "text": (f"Predecessor comparison is a nested read, not a flat literal: "
                     f"{pair[0]}.{pair[1]} {flt.get('operator')} {val} against the immediately preceding "
                     f"eligible row in the same {groups[0][0]}.{groups[0][1]} partition, sequenced by "
                     f"{', '.join(order)} as stated; filter to the eligible sequence before computing the "
                     f"predecessor and exclude first rows."),
            "changes_rows": True,
        })
    if not changed:
        return spec
    return {**spec, "filters": filters, "assumptions": assumptions, "requires_planning": True}


def _norm_entity(value: str | None, schema: dict | None = None) -> str:
    raw = str(value or "").strip()
    if schema:
        if resolved := resolve_table_name(raw, schema):
            return resolved.casefold()
        # Dotted key label (e.g. entity="movies.movieId") denotes its table's
        # grain when the qualifier resolves and the column exists there;
        # anything else keeps the raw spelling and stays distinct.
        if '.' in raw:
            _tbl, _, _col = raw.rpartition('.')
            if (resolved := resolve_table_name(_tbl.strip().strip('`"\'') , schema)) and any(
                    str(c.get('name') or '').casefold() == _col.strip().strip('`"\'').casefold()
                    for c in schema[resolved].get('columns') or []):
                return resolved.casefold()
    norm = raw.casefold()
    return norm[:-1] if len(norm) > 3 and norm.endswith("s") and not norm.endswith("ss") else norm


def _norm_tie_policy(spec: dict) -> str:
    tp = str(spec.get("tie_policy") or "exact_limit").strip().casefold()
    if tp == "deterministic_one" and spec.get("limit") == 1:
        return "exact_limit"
    return tp


def _canon_order_arith(inner: str) -> str:
    txt = re.sub(r"\s*([*/+-])\s*", r" \1 ", str(inner or "").strip())
    for cop, other_ops in ((" * ", ("(", ")", " / ", " - ", " + ")), (" + ", ("(", ")", " / ", " - ", " * "))):
        if cop in txt and not any(op in txt for op in other_ops):
            return cop.join(sorted(p.strip() for p in txt.split(cop)))
    return txt


def _norm_order_item(item: str, spec: dict | None = None, schema: dict | None = None) -> str:
    text = " ".join(str(item or "").strip().casefold().split())
    if not text:
        return ""
    # Replace measure alias with its canonical expression (`total_weight_kg` -> `sum(weight_kg)`).
    alias_map = {}
    for m in (spec or {}).get("measures") or []:
        name = str(m.get("name") or "").strip().casefold()
        agg, _, col, formula = _measure_key(m, spec, schema)
        agg = agg.casefold()
        if name and agg and agg != "none" and formula:
            inner = formula
            if inner.startswith(f"{agg}(") and inner.endswith(")"):
                inner = inner[len(agg) + 1:-1].strip()
            inner = re.sub(r"\b[a-z_][a-z0-9_]*\.([a-z_][a-z0-9_]*)", r"\1", inner)
            inner = _canon_order_arith(inner)
            alias_map[name] = f"{agg}({inner})"
            continue
        if name and agg and agg != "none":
            alias_map[name] = f"{agg}({col})"
        elif name and agg == "none" and col and not formula:
            alias_map[name] = col
    parts = text.split()
    dir_map = {"ascending": "asc", "descending": "desc"}
    parts = [dir_map.get(p, p) for p in parts]
    direction = None
    if len(parts) >= 2 and parts[-1] in {"asc", "desc"}:
        direction = parts.pop()
    if len(parts) >= 2 and parts[0] in {"asc", "desc"} and direction in (None, parts[0]):
        direction = parts.pop(0)
    expr = " ".join(parts) if parts else text
    # Strip table prefix (`shipments.weight_kg` -> `weight_kg`, `sum(shipments.weight_kg)` -> `sum(weight_kg)`)
    expr = re.sub(r"\b[a-z_][a-z0-9_]*\.([a-z_][a-z0-9_]*)", r"\1", expr)
    expr = re.sub(r"\bcount\s*\(\s*distinct\s+([^)]+?)\s*\)", r"count_distinct(\1)", expr)
    expr = re.sub(r"\bstddev(?:_samp|_pop)?\s*\(\s*([^)]+?)\s*\)", r"stddev(\1)", expr)
    expr = re.sub(
        r"\b(count|count_distinct|sum|avg|stddev|min|max)\s*\(\s*([^)]+?)\s*\)",
        lambda m: f"{m.group(1)}({_canon_order_arith(m.group(2))})",
        expr,
    )
    expr = alias_map.get(expr, expr)
    return f"{expr} {direction or 'asc'}"


def _ground_self_join_comparison(spec: dict, schema: dict) -> dict:
    """Move qualified column-to-column filter comparisons (e.g. a1.id != a2.id) into planning."""
    if not spec or not schema or not spec.get("filters"):
        return spec
    col_meta = {
        (t.casefold(), str(c.get("name") or "").casefold()): c
        for t, meta in (schema or {}).items()
        for c in (meta.get("columns") or [])
    }
    filters, assumptions, changed = [], list(spec.get("assumptions") or []), False
    for flt in spec.get("filters") or []:
        ref = flt.get("column") or {}
        t_cf = str(ref.get("table") or "").casefold()
        op = str(flt.get("operator") or "").casefold()
        val = str(flt.get("value") or "").strip()
        if op in {"=", "!=", ">", ">=", "<", "<="} and _is_qualified_column_ref(val, t_cf, col_meta):
            changed = True
            if len(assumptions) < 6:
                assumptions.append({
                    "text": (
                        f"Column comparison requires a join or self-join, not a flat literal: "
                        f"{ref.get('table')}.{ref.get('column')} {flt.get('operator')} {val}."
                    ),
                    "changes_rows": True,
                })
            continue
        filters.append(flt)
    if not changed:
        return spec
    return {**spec, "filters": filters, "assumptions": assumptions, "requires_planning": True}


_FIELD = r'(?:[a-z_]\w*\.)?[a-z_]\w*'
_ARITH_OP_RE = re.compile(r'(\s*[*/+-]\s*)')
_WRAPPED_AGG = re.compile(rf'(count|sum|avg|min|max)\s*\(\s*(\*|{_FIELD}(?:\s*[*/+-]\s*{_FIELD})?)\s*\)', re.I)
_COALESCE_ZERO_RE = re.compile(r'^coalesce\s*\((.+),\s*0(?:\.0+)?\s*\)$', re.I | re.S)
_SUM_COALESCE_ZERO_RE = re.compile(r'^sum\s*\(\s*coalesce\s*\((.+),\s*0(?:\.0+)?\s*\)\s*\)$', re.I | re.S)


def _strip_balanced_parens(formula: str) -> str:
    while len(formula) >= 2 and formula[0] == '(' and formula[-1] == ')':
        depth = 0
        wraps = True
        for index, char in enumerate(formula):
            depth += char == '('
            depth -= char == ')'
            if depth == 0 and index < len(formula) - 1:
                wraps = False
                break
        if not wraps or depth != 0:
            break
        formula = formula[1:-1].strip()
    return formula


def _qualify_arith_terms(formula: str, spec: dict, schema: dict | None) -> str:
    parts = _ARITH_OP_RE.split(formula.strip())
    if len(parts) < 3:
        return formula
    valid = _valid_columns(schema) if schema else set()
    scope = {str(t).casefold() for t in (spec or {}).get('tables_needed') or []}
    terms, ops = [], []
    for idx, piece in enumerate(parts):
        if idx % 2 == 1:
            ops.append(piece.strip())
            continue
        term = piece.strip()
        if '.' not in term and valid:
            column = term.casefold()
            owners = sorted({t for t, c in valid if c == column and (not scope or t in scope)})
            if len(owners) == 1:
                term = f'{owners[0]}.{column}'
        terms.append(term.casefold())
    if len(set(ops)) == 1 and ops[0] in {'*', '+'}:
        return f' {ops[0]} '.join(sorted(terms))
    out = [terms[0]]
    for op, term in zip(ops, terms[1:]):
        out.append(f'{op} {term}')
    return ' '.join(out)


def _qualify_product_terms(formula: str, spec: dict, schema: dict | None) -> str:
    return _qualify_arith_terms(formula, spec, schema)


def _conditional_sum_column(formula, spec):
    """Typed (table, column) for SUM(CASE WHEN <filter in spec> THEN col ELSE 0 END),
    optionally wrapped in COALESCE(..., 0); None otherwise.
    The CASE guard must duplicate a filter already in this spec, so the flat
    SUM(col) + that filter and the conditional spelling are the same measure.
    A different literal/column, a non-zero/non-null ELSE, or multiple WHENs
    never canonicalize (genuine different measures still diff)."""
    try:
        node = parse_one(formula, read='sqlite')
    except SqlglotError:
        return None
    if isinstance(node, exp.Coalesce):
        rest = node.args.get('expressions') or []
        if len(rest) != 1 or not isinstance(rest[0], exp.Literal) or rest[0].name != '0':
            return None
        node = node.this.unnest() if node.this else None
    if not isinstance(node, exp.Sum):
        return None
    arg = node.this.unnest() if node.this else None
    if isinstance(arg, exp.Column):
        return (arg.table.casefold(), arg.name.casefold()) if arg.table else None
    if not isinstance(arg, exp.Case) or arg.this is not None:
        return None
    ifs = arg.args.get('ifs') or []
    if len(ifs) != 1:
        return None
    default = arg.args.get('default')
    if default is not None and not isinstance(default.unnest(), exp.Null) \
            and not (isinstance(default.unnest(), exp.Literal) and default.unnest().name == '0'):
        return None
    cond = ifs[0].args.get('this')
    true = ifs[0].args.get('true')
    if not isinstance(cond, (exp.EQ, exp.NEQ)) or true is None:
        return None
    col_node, lit_node = cond.this.unnest(), cond.expression.unnest()
    if isinstance(lit_node, exp.Literal) and isinstance(col_node, exp.Column):
        pass
    elif isinstance(col_node, exp.Literal) and isinstance(lit_node, exp.Column):
        col_node, lit_node = lit_node, col_node
    else:
        return None
    if not lit_node.is_string or not col_node.table:
        return None
    op = '=' if isinstance(cond, exp.EQ) else '!='
    guard = (col_node.table.casefold(), col_node.name.casefold(), op,
             str(lit_node.name).casefold())
    if guard not in _effective_filters(spec or {}):
        return None
    true = true.unnest()
    if not isinstance(true, exp.Column) or not true.table:
        return None
    return true.table.casefold(), true.name.casefold()


def _conditional_unit_count_table(formula: str, spec: dict) -> str | None:
    """Return guarded table name when formula is [COALESCE(]SUM(CASE WHEN <spec filter> THEN 1 ELSE 0 END)[, 0)]."""
    try:
        node = parse_one(formula, read="sqlite")
    except SqlglotError:
        return None
    if isinstance(node, exp.Coalesce):
        rest = node.args.get("expressions") or []
        if len(rest) != 1 or not isinstance(rest[0], exp.Literal) or rest[0].name != "0":
            return None
        node = node.this.unnest() if node.this else None
    if not isinstance(node, exp.Sum):
        return None
    arg = node.this.unnest() if node.this else None
    if not isinstance(arg, exp.Case) or arg.this is not None:
        return None
    ifs = arg.args.get("ifs") or []
    if len(ifs) != 1:
        return None
    default = arg.args.get("default")
    if default is not None and not isinstance(default.unnest(), exp.Null) and not (
        isinstance(default.unnest(), exp.Literal) and default.unnest().name == "0"
    ):
        return None
    cond = ifs[0].args.get("this")
    true = ifs[0].args.get("true")
    if true is None or not isinstance(true.unnest(), exp.Literal) or true.unnest().name != "1":
        return None
    if not isinstance(cond, (exp.EQ, exp.NEQ)):
        return None
    col_node, lit_node = cond.this.unnest(), cond.expression.unnest()
    if isinstance(lit_node, exp.Literal) and isinstance(col_node, exp.Column):
        pass
    elif isinstance(col_node, exp.Literal) and isinstance(lit_node, exp.Column):
        col_node, lit_node = lit_node, col_node
    else:
        return None
    if not lit_node.is_string or not col_node.table:
        return None
    op = "=" if isinstance(cond, exp.EQ) else "!="
    guard = (col_node.table.casefold(), col_node.name.casefold(), op, str(lit_node.name).casefold())
    if guard not in _effective_filters(spec or {}):
        return None
    return col_node.table.casefold()


def _measure_key(measure, spec, schema):
    """Compare typed and formula spellings without conflating distinct or nullable counts."""
    agg = str(measure.get('aggregate') or 'NONE').upper()
    ref = measure.get('column') or {}
    table, column = ref.get('table', '').casefold(), ref.get('column', '').casefold()
    formula = (measure.get('formula') or '').strip()
    formula = _strip_balanced_parens(formula)
    if str((spec or {}).get('inclusion_policy') or '').casefold() == 'include_unmatched':
        if m_coal := _COALESCE_ZERO_RE.fullmatch(formula):
            formula = _strip_balanced_parens(m_coal.group(1).strip())
        if agg in {'NONE', 'SUM'} and (m_sc := _SUM_COALESCE_ZERO_RE.fullmatch(formula)):
            inner_sc = _strip_balanced_parens(m_sc.group(1).strip())
            if ',' not in inner_sc:
                formula = f'SUM({inner_sc})'
    wrapped = _WRAPPED_AGG.fullmatch(formula)
    if wrapped and agg in {'NONE', wrapped[1].upper()}:
        agg, formula = wrapped[1].upper(), _strip_balanced_parens(wrapped[2]).casefold()
        if str((spec or {}).get('inclusion_policy') or '').casefold() == 'include_unmatched':
            if m_coal_in := _COALESCE_ZERO_RE.fullmatch(formula):
                formula = _strip_balanced_parens(m_coal_in.group(1).strip())
    if formula and column and formula.casefold() in {column, f'{table}.{column}'}:
        formula = ''
    if formula and re.fullmatch(rf'{_FIELD}(?:\s*[*/+-]\s*{_FIELD})+', formula, re.I):
        formula = _qualify_arith_terms(formula, spec, schema)
    if formula and agg == 'SUM' and (canon := _conditional_sum_column(formula, spec)) \
            and (not column or canon == (table, column)):
        table, column = canon if not column else (table, column)
        formula = ''
    if formula:
        return agg, '', '', formula
    if agg == 'COUNT':
        return (*_threshold_metric(spec, {**measure, 'aggregate': agg}, schema), '')
    return agg, table, column, ''


def _table_keys(schema: dict | None) -> dict[str, set[str]]:
    """Return complete declared primary keys. A column's name cannot prove uniqueness."""
    keys: dict[str, set[str]] = {}
    for table, meta in (schema or {}).items():
        if meta.get("kind") == "index":
            continue
        t_cf = table.casefold()
        cols = meta.get("columns") or []
        pks = {c['name'].casefold() for c in cols if c.get('pk') or c.get('primary_key')}
        if pks:
            keys[t_cf] = pks
    return keys


def _material_measures(spec: dict, schema: dict | None = None, *, request: str = "") -> list[tuple[str, str, str, str]]:
    """Return only aggregating or formula measures; normalize formulas, eligibility counts, and entity PK counts."""
    out = []
    eligibility_counts = {key[:3] for key in _having_keys(spec, schema) if key[0] in {"COUNT", "COUNT_DISTINCT"}}
    measures = spec.get("measures") or []
    ranked = {_norm_order_item(item, spec, schema) for item in spec.get("order_by") or []}
    pks = _table_keys(schema)
    for m in measures:
        agg, tbl, cname, formula = _measure_key(m, spec, schema)
        if agg == "NONE" and not formula:
            continue
        if agg in {"COUNT", "COUNT_DISTINCT"} and not formula and _threshold_metric(spec, m, schema) in eligibility_counts:
            order = _norm_order_item(m.get("name"), spec, schema).rsplit(" ", 1)[0]
            in_order = any(key.rsplit(" ", 1)[0] == order for key in ranked)
            explicit_out = bool(request and tbl and requests_fact_count(request, tbl))
            if not in_order and (len(measures) > 1 or not explicit_out):
                continue
        if agg in {"COUNT", "COUNT_DISTINCT"} and not formula:
            is_pk = tbl in pks and len(pks[tbl]) == 1 and cname in pks[tbl]
            actual_tbl = resolve_table_name(tbl, schema) if schema and tbl else None
            entity_tbl = resolve_table_name(spec.get("entity"), schema) if schema else None
            col_meta = (
                next((c for c in (schema.get(actual_tbl) or {}).get("columns", [])
                      if str(c.get("name") or "").casefold() == cname), None)
                if actual_tbl else None
            )
            is_not_null = bool(col_meta and (col_meta.get("not_null") or col_meta.get("notnull")))
            wants_known = bool(re.search(r"\b(?:non[- ]?null|not null|known)\b", request or "", re.I))
            if agg == "COUNT" and (cname == "*" or is_pk or (is_not_null and not wants_known)):
                out.append(("COUNT_ENTITY", tbl, "*", ""))
                continue
            if agg == "COUNT_DISTINCT" and is_pk and actual_tbl and actual_tbl == entity_tbl and not spec.get("group_by"):
                # At the entity table's own ungrouped PK grain, COUNT(DISTINCT pk) and COUNT(pk)/COUNT(*) agree.
                out.append(("COUNT_ENTITY", tbl, "*", ""))
                continue
        if agg == "SUM" and formula:
            # Canonicalize SUM(CASE WHEN <guard_in_filters> THEN 1 ELSE 0 END) to COUNT_ENTITY on the guarded table.
            cond_tbl = _conditional_unit_count_table(formula, spec)
            if cond_tbl:
                out.append(("COUNT_ENTITY", cond_tbl, "*", ""))
                continue
        out.append((agg, tbl, cname, formula))
    return sorted(set(out))


def _threshold_metric(spec, measure, schema):
    agg = measure["aggregate"]
    ref = measure.get("column") or {}
    table = ref.get("table") or spec.get("entity") or ""
    column = ref.get("column") or "*"
    if agg == "COUNT" and schema and (actual := resolve_table_name(table, schema)):
        entity = resolve_table_name(spec.get("entity"), schema)
        joined_keys = set()
        if entity and entity != actual:
            paths = declared_metric_paths(schema, actual, entity)
            if paths and len(paths) == 1:
                joined_keys = {link['fact_column'].casefold() for link in paths[0] if link['fact_table'] == actual}
        filtered = any(f.get('column') == ref and f['operator'] in {'=', '!=', '<', '<=', '>', '>=', 'not_null'}
                       for f in spec.get('filters') or [])
        # A count of the matched child key excludes no rows in an inner join.
        if spec.get("inclusion_policy", "matched_only") == "matched_only" and (
            _column_not_null(schema, (actual, column)) or filtered or column.casefold() in joined_keys
        ):
            column = "*"
        table = actual
    return agg, table.casefold(), column.casefold()


def _having_keys(spec, schema):
    return sorted({
        (*_threshold_metric(spec, h, schema), *group_threshold(h["aggregate"], h["operator"], h["threshold"]))
        for h in spec.get("having") or []
    })


def _bind_scalar_count(spec, request, schema, state):
    """LIMIT 1 cannot reduce a scalar aggregate. Anti-join counts apply to the surviving entities."""
    measures = spec.get('measures') or []
    if not measures or any(spec.get(field) for field in ('group_by', 'having', 'order_by')):
        return spec
    if spec.get('limit') == 1 and all(m['aggregate'] != 'NONE' for m in measures):
        spec = {**spec, 'limit': None}
    if len(measures) != 1 or measures[0]['aggregate'] not in {'COUNT', 'COUNT_DISTINCT'}:
        return spec
    entity = resolve_table_name(spec.get('entity'), schema)
    if not entity or not requests_fact_count(request, entity) or re.search(r'\b(?:distinct|unique)\b', request, re.I):
        return spec
    measure = measures[0]
    ref = measure.get('column') or {'table': entity, 'column': '*'}
    if ref['table'].casefold() != entity.casefold() or measure.get('formula'):
        return spec
    for fact, meta in schema.items():
        if fact == entity or meta.get('kind') == 'index' or requested_absence_parent(request, schema, entity, fact) != entity:
            continue
        links = _resolve_joins(entity, {fact}, schema, state, child_to_parent=True)
        if not links or any(link['entity_table'] != entity or link['fact_table'] != fact for link in links):
            continue
        if ref['column'] == '*' or _entity_identity(schema, entity, links) == {(entity, ref['column'])}:
            tables = list(dict.fromkeys([*(spec.get('tables_needed') or []), entity, fact]))
            return {**spec, 'tables_needed': tables, 'measures': [
                {**measure, 'aggregate': 'COUNT', 'column': {'table': entity, 'column': '*'}}]}
    return spec


def _ground_entity_groups(spec, request, schema, state):
    entity = resolve_table_name(spec.get('entity'), schema)
    if not entity:
        return spec
    measures = list(spec.get('measures') or [])
    if spec.get('inclusion_policy') == 'include_unmatched' and not re.search(
        r'\b(?:distinct|unique|known|non[ -]?null|not null|non[ -]?missing)\b', request, re.I,
    ):
        for index, measure in enumerate(measures):
            ref = measure.get('column') or {}
            child = resolve_table_name(ref.get('table'), schema)
            if (measure.get('aggregate') != 'COUNT' or measure.get('formula') or not child or child == entity
                    or not requests_fact_count(request, child) or not ref.get('column')
                    or re.search(rf"\b{re.escape(ref['column'])}\b", request, re.I)):
                continue
            actual = next((c['name'] for c in schema[child]['columns'] if c['name'].casefold() == ref['column'].casefold()), None)
            if actual and not _column_not_null(schema, (child, actual)):
                continue
            links = _resolve_joins(entity, {child}, schema, state, child_to_parent=True) or []
            if links and all(link['entity_table'] == entity and link['fact_table'] == child for link in links):
                # Any component of a matched equality is non-NULL; an unmatched LEFT row has none.
                measures[index] = {**measure, 'column': {'table': child, 'column': links[0]['fact_column']}}
    groups = spec.get('group_by') or []
    labels = _stated_entity_labels(request, schema, entity)
    identity = _entity_identity(schema, entity, ())
    if (groups and identity and labels and _has_per_entity_grain(request, schema, entity, table_name_forms(entity))
            and not re.search(r'\b(?:group(?:ed)? by|broken down by)\b', request, re.I)
            and all((g['table'], g['column']) in identity | labels for g in groups)):
        missing = identity - {(g['table'], g['column']) for g in groups}
        if len(missing) + len(groups) <= 6:
            groups = [*({'table': t, 'column': c} for t, c in sorted(missing)), *groups]
    return {**spec, 'measures': measures, 'group_by': groups}


def _ground_calendar_grain(spec, request, schema):
    groups = [(g['table'], g['column']) for g in spec.get('group_by') or []]
    day = requested_calendar_day_eligibility(request, schema)
    minimum = _distinct_day_minimum(request) if day else None
    if minimum is not None and (key := requested_distinct_id(request, schema)):
        measures = spec.get('measures') or []
        counted_id = ('COUNT_DISTINCT', *map(str.casefold, key), '')
        if len(measures) == 1 and _measure_key(measures[0], spec, schema) == counted_id and set(groups) <= {key, day}:
            # These groups describe input eligibility, not the projection of the scalar count.
            spec = {**spec, 'group_by': [], 'requires_planning': True}
            having = spec.get('having') or []
            missing = spec.get('missing_facts') or []
            if (day[0] == key[0] and groups == [key] and len(having) == len(missing) == 1
                    and _having_keys(spec, schema) == [(*counted_id[:3], '>=', minimum)]
                    and re.search(r'\b(?:first (?:10|ten) characters|date (?:column|derivation))\b', missing[0], re.I)
                    and re.search(rf'\b{re.escape(day[1])}\b', missing[0], re.I)
                    and re.search(r'\bderiv(?:e|ed|ation)\b', missing[0], re.I)):
                # The user supplied the derivation. The inner group identifies the operator;
                # the nested threshold counts its different dates, not the group key itself.
                spec = {**spec, 'having': [{**having[0], 'column': {'table': day[0], 'column': day[1]}}],
                        'missing_facts': []}
    month = _requested_month(request, schema)
    if month and groups == [month]:
        spec = {**spec, 'measures': [m for m in spec.get('measures') or [] if not (
            m['aggregate'] == 'NONE' and m.get('formula') and is_month_formula(m['formula'], month))]}
    if (spec.get('tie_policy') == 'all_ties' and spec.get('limit') == 1 and TIED_RESULTS.search(request)
            and re.search(r'\btied for first\b', request, re.I)):
        spec = {**spec, 'limit': None}
    # A lone reader's invented all_ties (no cap, no tie wording) on a singular
    # "which/who ... highest/most ..." winner is the same slip the dual-reader
    # sole-tie rescue already resolves to exact_limit; normalize per-reader so a
    # missing second reader cannot strand the spec without a verified rank.
    # Explicit tie wording or an explicit cap (top/bottom N, exactly one) preserves it.
    entity = resolve_table_name(spec.get('entity'), schema)
    if (entity and spec.get("limit") is None and spec.get("order_by")
            and requests_full_population(request, table_name_forms(entity))
            and not TIED_RESULTS.search(request)):
        return {**spec, "tie_policy": "exact_limit"}
    if (spec.get('limit') is None and spec.get('order_by')
            and not TIED_RESULTS.search(request)
            and not re.search(r'\b(?:tie|ties|tied|jointly)\b', request, re.I)
            and not re.search(r'\b(?:top|bottom|first|exactly|only)\s+(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\b',
                              request, re.I)):
        if (spec.get('tie_policy') == 'all_ties'
                and re.search(r'\b(?:which|who)\b[^.!?;]*\b(?:highest|lowest|most|least|largest|greatest|smallest|best|worst|maximum|minimum)\b',
                              request, re.I)):
            spec = {**spec, 'tie_policy': 'exact_limit', 'limit': 1}
        elif (spec.get('tie_policy') == 'exact_limit' and spec.get('group_by')
              and not re.search(r'\b(?:per|each|every|list|all)\b', request, re.I)):
            _ent = resolve_table_name(spec.get('entity'), schema)
            _sing = {f for f in table_name_forms(_ent) if not f.casefold().endswith('s')} if _ent else set()
            _noun = '|'.join(re.escape(f) for f in sorted(_sing, key=len, reverse=True))
            if _noun and re.search(
                rf'\b(?:which\s+(?:single\s+|one\s+)?(?:{_noun})|who)\b[^.!?;]*\b(?:has|had|with|earned|spent|got|received)\b[^.!?;]*'
                rf'\b(?:highest|lowest|most|least|largest|greatest|smallest|best|worst|maximum|minimum)\b',
                request, re.I,
            ):
                spec = {**spec, 'limit': 1}
    return spec


def _ground_explicit_month(spec, request):
    """Normalize a whole-calendar-month upper bound spelled as its last day.

    requested_date_interval cannot bind the field when the request names the
    month but not the date column; the reader has already bound that column.
    When the request explicitly names one calendar month (no ISO date, no
    fiscal/quarter/exclusion, via explicit_calendar_month) and this spec
    already bounds that same column from the month's first day, a
    ``< last_day`` / ``<= last_day`` upper bound (filter or time_range end)
    is the same slip ground_spec_interval already treats as the half-open
    month. Mid-month bounds, a missing lower bound, and cut-off wording
    (before/until/through/excluding...) are left untouched.
    """
    if not spec or re.search(r"\b(?:before|until|through|up to|excluding|except|not including)\b",
                             request or "", re.I):
        return spec
    cal = explicit_calendar_month(request or "")
    if not cal:
        return spec
    start, end = cal
    last = (date.fromisoformat(end) - timedelta(days=1)).isoformat()
    if last == start:
        return spec

    def _pair(raw):
        if not isinstance(raw, dict):
            return None
        ref = raw.get("column") or raw
        table, column = str(ref.get("table") or "").casefold(), str(ref.get("column") or "").casefold()
        return (table, column) if table and column else None

    cols = set()
    for f in spec.get("filters") or []:
        if str(f.get("operator") or "").casefold() == ">=" and str(f.get("value") or "") == start:
            if (pair := _pair(f)):
                cols.add(pair)
    timed = spec.get("time_range") or {}
    if isinstance(timed, dict) and str(timed.get("start") or "") == start and (pair := _pair(timed)):
        cols.add(pair)
    if len(cols) != 1:
        return spec
    col = next(iter(cols))
    filters, changed = [], False
    for f in spec.get("filters") or []:
        if (_pair(f) == col and str(f.get("operator") or "").casefold() in {"<", "<="}
                and str(f.get("value") or "") == last):
            filters.append({**f, "operator": "<", "value": end})
            changed = True
        else:
            filters.append(f)
    if isinstance(timed, dict) and _pair(timed) == col and str(timed.get("end") or "") == last:
        timed = {**timed, "end": end}
        changed = True
    return {**spec, "filters": filters, "time_range": timed} if changed else spec


def _complete_rank_order(spec, request, schema, entity, identity):
    keys = spec.get('order_by') or []
    if not keys or spec.get('tie_policy') == 'all_ties' or TIED_RESULTS.search(request):
        return keys
    by_key = [f'{table}.{column} ASC' for table, column in identity]
    if len(keys) == 1 and (tie := stated_entity_tie_break(request, entity, schema)):
        column, direction = tie
        return [*keys, f'{entity}.{column} {direction}']
    if re.search(r'\b(?:tie|ties|tied|order(?:ed)? by|sort(?:ed)? by|then)\b', request, re.I):
        return keys
    # Complete parent identity is the compiler's default for an exact rank cutoff.
    # Only the full ASC tail can stand in for an omitted tie-break.
    names = {column.casefold() for _, column in identity}
    canonical = [f'{column.casefold()} asc' for _, column in identity]
    tail = []
    for item in keys[1:]:
        match = re.fullmatch(r'(?:(\w+)\.)?(\w+)\s+(ASC|DESC)', item, re.I)
        if (not match or match[2].casefold() not in names or
                (match[1] and match[1].casefold() != entity.casefold())):
            return keys
        tail.append(f'{match[2].casefold()} {match[3].casefold()}')
    return [keys[0], *by_key] if not tail or tail == canonical else keys


def _ground_grouped_rank(spec, request, schema, state, minimums, group_keys):
    """Bind named event counts and group keys only along a verified fact-to-entity edge."""
    groups = spec.get('group_by') or []
    measures = [m for m in spec.get('measures') or [] if m['aggregate'] != 'NONE']
    if not (groups and measures and spec.get('limit')):
        return spec
    rank = RANK_BY.search(request)
    entity = resolve_table_name(rank['entity'] if rank else spec.get('entity'), schema)
    facts = {m['column']['table'] for m in measures if m.get('column')}
    if not entity or len(facts) != 1 or not all(g['table'] == entity for g in groups):
        return spec
    fact = resolve_table_name(next(iter(facts)), schema)
    minimum = dict(minimums).get(fact, 0)
    if not fact or fact == entity or not (rank or minimum):
        return spec
    links = _resolve_joins(entity, {fact}, schema, state, child_to_parent=True)
    if not links:
        return spec
    identity = sorted(_entity_identity(schema, entity, links))
    if not identity:
        return spec
    if minimum > 0:
        spec = {**spec, 'inclusion_policy': 'matched_only'}  # Zero-event entities fail the user's positive eligibility.
    if spec.get('inclusion_policy', 'matched_only') != 'matched_only':
        return spec
    group_keys[entity.casefold()] = {c.casefold() for _, c in identity}
    if not re.search(r'\b(?:group(?:ed)? by|broken down by)\b', request, re.I):
        if rank:
            group_columns = [(g['table'], g['column']) for g in groups]
            if all((t.casefold(), c.casefold()) in _valid_columns(schema) for t, c in group_columns):
                labels = _stated_entity_labels(request, schema, entity)
                conventional = {(entity, c['name']) for c in schema[entity]['columns'] if c['name'].casefold() in {'title', 'name'}}
                # A complete entity key fixes the grain; only a requested or conventional label is displayed.
                if len(conventional) == 1:
                    group_columns = [*conventional, *sorted(labels - conventional)]
                elif labels:
                    group_columns = sorted(labels)
                keys = list(dict.fromkeys([*identity, *group_columns]))
                if len(keys) <= 6:
                    groups = [{'table': t, 'column': c} for t, c in keys]
                    spec = {**spec, 'group_by': groups}
        if set(identity) <= {(g['table'], g['column']) for g in groups}:
            spec = {**spec, 'order_by': _complete_rank_order(spec, request, schema, entity, identity)}
    if not rank or len(measures) != 1 or measures[0]['aggregate'] != 'COUNT' or measures[0].get('formula'):
        return spec
    names = '|'.join(re.escape(n) for n in table_name_forms(fact))
    count = re.match(rf'(?:the )?(?:number|count) of (?:[\w]+(?:-[\w]+)+ )?(?:{names})\b', request[rank.end():], re.I)
    if not count or re.search(r'\b(?:non[ -]?null|known|distinct|unique|not null|non[ -]?missing)\b', request, re.I):
        return spec
    if any(f['column']['table'] != fact for f in spec.get('filters') or []) or set(spec.get('tables_needed') or []) - {entity, fact}:
        return spec
    measure = measures[0]
    rows = {**measure, 'column': {'table': fact, 'column': '*'}}
    group = [*identity, *((g['table'], g['column']) for g in groups)]
    if len(set(group)) > 6:
        return spec
    return {**spec, 'entity': entity, 'measures': [rows if m == measure else m for m in spec['measures']],
            'group_by': [{'table': t, 'column': c} for t, c in dict.fromkeys(group)]}


def _bind_explicit_minimums(spec, minimums, schema, request):
    if not spec or not spec.get("group_by"):
        return spec
    having = list(spec.get("having") or [])
    measures = list(spec.get('measures') or [])
    tables = {(m.get('column') or {}).get('table', '').casefold() for m in [*measures, *having]}
    for table, minimum in minimums:
        if table.casefold() not in tables:
            continue
        key = ('COUNT', table.casefold(), '*')
        count = {'aggregate': 'COUNT', 'column': {'table': table, 'column': '*'}}
        def is_row_minimum(h):
            if h['aggregate'] != 'COUNT' or h['column']['table'].casefold() != table.casefold() or h['operator'] not in {'>', '>='}:
                return False
            if _threshold_metric(spec, h, schema) == key:
                return True
            # A reader may put the measured column in the row minimum. Only replace that
            # spelling for the stated threshold, without losing a separately requested non-null count.
            return (group_threshold('COUNT', h['operator'], h['threshold']) == ('>=', minimum)
                    and not re.search(r'\b(?:non[ -]?null|not null|known|non[ -]?missing|recorded)\b', request, re.I))

        having = [h for h in having if not is_row_minimum(h)]
        having.append({**count, 'operator': '>=', 'threshold': minimum})
        counts = [m for m in measures if not m.get('formula') and _threshold_metric(spec, m, schema) == key]
        if requests_fact_count(request, table):
            if counts:
                measures = [{**m, **count} if m in counts else m for m in measures]
            else:
                measures.append({**count, 'name': f'{table}_count'})
        elif any(m['aggregate'] not in {'NONE', 'COUNT'} for m in measures):
            # A minimum counts rows. A reader may also project COUNT(measured_column) even though
            # that counts only known values. Drop this extra projection only in the absence of a count request.
            if not re.search(r'\b(?:counts?|how many|number of|non[ -]?null|known|not null|non[ -]?missing)\b', request, re.I):
                def _formula_count_on_table(m):
                    # Formula spelling of the same row-count projection the typed
                    # branch below drops (e.g. COUNT(ratings.movieId) for a
                    # ratings>=N eligibility having). DISTINCT/compound formulas
                    # never match: the argument is a single field or *.
                    formula = (m.get('formula') or '').strip()
                    if not re.fullmatch(r"COUNT\(\s*(?:\*|\w+(?:\.\w+)?)\s*\)", formula, re.I):
                        return False
                    inner = re.search(r"\(([^()]*)\)", formula).group(1).strip()
                    if '.' in inner:
                        return inner.split('.', 1)[0].casefold() == table.casefold()
                    return (m.get('column') or {}).get('table', '').casefold() == table.casefold()
                counts = [m for m in measures if m['aggregate'] == 'COUNT'
                          and ((not m.get('formula')
                                and (m.get('column') or {}).get('table', '').casefold() == table.casefold())
                               or _formula_count_on_table(m))]
            ranked = {_norm_order_item(o, spec).rsplit(' ', 1)[0] for o in spec.get('order_by') or []}
            measures = [m for m in measures if m not in counts or _norm_order_item(m['name'], spec).rsplit(' ', 1)[0] in ranked]
    if len(having) > 6 or len(measures) > 6:
        return None  # Let the planner handle a request outside TaskSpec's bounds.
    return {**spec, 'having': having, 'measures': measures}


def _iso_date(value: str) -> date | None:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _next_month(day: date) -> str:
    return day.replace(year=day.year + (day.month == 12), month=day.month % 12 + 1).isoformat()


def _effective_filters(spec: dict) -> list[tuple[str, str, str, str]]:
    """Combine filters and time_range bounds so representations agree semantically."""
    out = []
    for f in (spec.get("filters") or []):
        ref = f.get("column") or {}
        t = str(ref.get("table") or "").casefold()
        c = str(ref.get("column") or "").casefold()
        op = str(f.get("operator") or "").casefold()
        if op in {"is_null", "not_null"}:
            val = ""
        elif op in {"in", "not_in"}:
            vals = sorted({v.casefold() for v in parse_in_values(f.get("value"))})
            val = "|".join(vals) if vals else str(f.get("value") or "").strip().casefold()
        else:
            val = str(f.get("value") or "").strip().casefold()
            if op in {"=", "!=", "<", "<=", ">", ">="} and re.fullmatch(r"-?\d+\.0+", val):
                val = val.split(".", 1)[0]
            if op == ">=":
                val = re.sub(r"[ t]00:00:00(?:\.0+)?$", "", val)
        if op == "between":
            val_clean = val.strip("[]() ")
            if "|" in val_clean:
                parts = [p.strip() for p in val_clean.split("|")]
            elif "," in val_clean:
                parts = [p.strip() for p in val_clean.split(",")]
            elif ".." in val_clean:
                parts = [p.strip() for p in val_clean.split("..")]
            else:
                parts = [p.strip() for p in re.split(r"\s+(?:and|to)\s+", val_clean)]
            if len(parts) >= 1:
                parts[0] = re.sub(r"[ t]00:00:00(?:\.0+)?$", "", parts[0])
            if len(parts) == 2:
                parts[1] = re.sub(r"[ t]23:59:59(?:\.9+)?$", "", parts[1])
            days = [_iso_date(p) for p in parts]
            if len(parts) == 2 and all(days):
                start, end = days
                out.append((t, c, ">=", parts[0]))
                # Period boundaries (first-of-month..first-of-month) are half-open;
                # other inclusive date ranges end through the final day.
                out.append((t, c, "<", parts[1] if start.day == 1 and end.day == 1 else (end + timedelta(days=1)).isoformat()))
                continue
            if len(parts) == 1 and days[0] is not None and days[0].day == 1:
                out.append((t, c, ">=", parts[0]))
                out.append((t, c, "<", _next_month(days[0])))
                continue
            if len(parts) == 2 and all(re.fullmatch(r"\d{4}", p) for p in parts):
                out.append((t, c, ">=", f"{parts[0]}-01-01"))
                out.append((t, c, "<", f"{int(parts[1]) + 1:04d}-01-01"))
                continue
        if op == "<=":
            val_day = re.sub(r"[ t]23:59:59(?:\.9+)?$", "", val)
            if day := _iso_date(val_day):
                out.append((t, c, "<", (day + timedelta(days=1)).isoformat()))
                continue
        if op in {">=", "<="} and re.fullmatch(r"\d{4}", val) and re.search(r"date|time|rated_on|started|closed|printed|ordered", c):
            if op == ">=":
                out.append((t, c, ">=", f"{val}-01-01"))
            else:
                out.append((t, c, "<", f"{int(val) + 1:04d}-01-01"))
            continue
        out.append((t, c, op, val))
    measures = spec.get('measures') or []
    if not spec.get('group_by') and len(measures) == 1 and measures[0]['aggregate'] == 'COUNT_DISTINCT' and not measures[0].get('formula'):
        ref = measures[0].get('column') or {}
        # A scalar distinct count excludes NULL. A projected group, or IS NULL itself, is material.
        redundant = (ref.get('table', '').casefold(), ref.get('column', '').casefold(), 'not_null', '')
        out = [item for item in out if item != redundant]
    # Any comparison filter (=, !=, <, <=, >, >=, like, in) strictly implies NOT NULL on that same column.
    implied_nonnull = {(t, c) for t, c, op, _ in out if op in {"=", "!=", "<", "<=", ">", ">=", "like", "in"}}
    if implied_nonnull:
        out = [item for item in out if not (item[2] == "not_null" and not item[3] and (item[0], item[1]) in implied_nonnull)]
    tr = spec.get("time_range") or {}
    if isinstance(tr, dict) and tr.get("column"):
        ref = tr.get("column") or {}
        t = str(ref.get("table") or "").casefold()
        c = str(ref.get("column") or "").casefold()
        start = str(tr.get("start") or "").strip().casefold()
        end = str(tr.get("end") or "").strip().casefold()
        if start:
            if re.fullmatch(r"\d{4}", start):
                start = f"{start}-01-01"
            else:
                start = re.sub(r"[ t]00:00:00(?:\.0+)?$", "", start)
            out.append((t, c, ">=", start))
        if end:
            if re.fullmatch(r"\d{4}", end):
                end = f"{int(end) + 1:04d}-01-01"
            elif m_eod := re.fullmatch(r"(\d{4}-\d{2}-\d{2})([ t]23:59:59(?:\.9+)?)?", end):
                d_end = _iso_date(m_eod.group(1))
                if d_end and (m_eod.group(2) or (d_end + timedelta(days=1)).day == 1):
                    end = (d_end + timedelta(days=1)).isoformat()
            out.append((t, c, "<", end))
    return sorted(set(out))


def _ground_sum_sign(spec, amount, request, schema):
    measures = spec.get('measures') or []
    if not amount or len(measures) != 1:
        return spec
    measure = measures[0]
    table, column = amount
    ref = {'table': table, 'column': column}
    if measure['aggregate'] != 'SUM' or measure.get('column') != ref or (*map(str.casefold, amount), '<', '0') not in _effective_filters(spec):
        return spec
    zero = zero_on_empty_sum(request)
    formula = (measure.get('formula') or '').strip()
    if formula and formula.casefold() not in {column.casefold(), f'{table}.{column}'.casefold()}:
        try:
            expression = parse_one(formula, read='sqlite', into=exp.Condition)
        except SqlglotError:
            return spec
        if isinstance(expression, (exp.Abs, exp.Neg)) and isinstance(expression.this.unnest(), exp.Column):
            expression = exp.Sum(this=expression)  # SUM with its scalar operand supplied in formula.
        scope = build_scope(exp.select(expression).from_(exp.Table(this=exp.to_identifier(table))))
        total = _signed_total(scope, expression, schema, amount, {scope})
        if not total:
            return spec
        zero = zero or total[1]
    result = f'ABS(SUM({table}.{column}))'
    return {**spec, 'measures': [{**measure, 'formula': f'COALESCE({result}, 0)' if zero else result}]}


def _reads_group_sum_difference(spec, amount, allocation, status, value, schema):
    """Confirm a flat TaskSpec represents just the supplied formula and its planner-owned eligibility."""
    missing = spec.get('missing_facts') or []
    if any(not all(re.search(pattern, item, re.I) for pattern in (
        r'\bhaving\b', r'\bliteral numeric threshold\b', r'\b(?:column comparisons?|dynamic calculation)\b',
    )) for item in missing):
        return False
    measures = [m for m in spec.get('measures') or [] if m.get('formula') or m['aggregate'] != 'NONE']
    if len(measures) != 1 or not measures[0].get('formula'):
        return False
    try:
        expression = parse_one(measures[0]['formula'], read='sqlite', into=exp.Condition).unnest()
    except SqlglotError:
        return False
    if not isinstance(expression, exp.Sub) or not isinstance(total := expression.this.unnest(), exp.Sum):
        return False
    sources = {amount[0], allocation[0]}
    fact, entity = (exp.Table(this=exp.to_identifier(key[0], quoted=True)) for key in (amount, allocation))
    scope = build_scope(exp.select(expression).from_(fact).join(entity, join_type='CROSS'))
    argument = total.this.unnest()
    if isinstance(argument, exp.Case) and not argument.this:
        branches, default = argument.args.get('ifs') or [], argument.args.get('default')
        if len(branches) != 1 or (default is not None and not isinstance(default, exp.Null) and _sql_literal(default) != 0):
            return False
        branch = branches[0]
        guard = branch.this.unnest()
        if not isinstance(guard, (exp.EQ, exp.NEQ)):
            return False
        op = '=' if isinstance(guard, exp.EQ) else '!='
        if not any((table, column) == status and isinstance(literal, str) and (literal == value) == (op == '=')
                   for table, column, _, literal in _comparison(scope, guard.this, op, guard.expression, schema)):
            return False
        # The planner will first apply the stated positive status filter, making this branch unconditional.
        argument = branch.args['true'].unnest()
    if not all(isinstance(node, exp.Column) and column_owner(scope, node, schema) == key for node, key in (
        (argument, amount), (expression.expression.unnest(), allocation),
    )):
        return False
    return (all(g['table'] == allocation[0] for g in spec.get('group_by') or [])
            and set(spec.get('tables_needed') or []) <= sources
            and all(_threshold_metric(spec, h, schema) == ('SUM', *map(str.casefold, amount))
                    and h['operator'] == '>' and h['threshold'] == 0 for h in spec.get('having') or []))


def _planner_literal_slots(readers, request, stated, schema):
    """A blank reader slot can defer to the original request, never to a guessed value."""
    if (not all(s.get('requires_planning') and not s.get('time_range') and not s.get('unknowns')
                and s.get('inclusion_policy') == 'matched_only' for s in readers)
            or re.search(r"\b(?:or|not|except|without|exclude\w*|empty|blank)\b|''|\"\"", request, re.I)):
        return False
    slots = []
    for spec in readers:
        facts = {m['column']['table'].casefold() for m in spec.get('measures') or []
                 if m.get('column') and m['aggregate'] != 'NONE'}
        if any((agg, col, op, n) != ('COUNT', '*', '>=', 1) or table not in facts
               for agg, table, col, op, n in _having_keys(spec, schema)):
            return False
        values = {}
        for f in spec.get('filters') or []:
            ref = f['column']
            key = ref['table'].casefold(), ref['column'].casefold()
            if f.get('origin') != 'user_words' or f['operator'] != '=' or key in values:
                return False
            values[key] = f['value']
        slots.append(values)
    left, right = slots
    if left.keys() != right.keys() or '' not in (*left.values(), *right.values()):
        return False
    for key, value in left.items():
        other = right[key]
        literal = value or other
        if (not literal or (value and other and value != other)
                or [item[2:] for item in stated if item[:2] == key] != [('=', literal.casefold())]
                or re.findall(rf"\b{re.escape(key[1])}\s*=\s*'([^']+)'", request, re.I) != [literal]):
            return False
    return True


def _material_carrier_agreement(a, b):
    """Both readers agreeing on offset/result_distinct must not be silently dropped."""
    if not a or not b:
        return False
    off = (a.get("offset") or 0) == (b.get("offset") or 0) and bool(a.get("offset") or b.get("offset"))
    rd_a, rd_b = (str(a.get("result_distinct") or "").strip().casefold(),
                  str(b.get("result_distinct") or "").strip().casefold())
    return off or (bool(rd_a) and rd_a == rd_b)


def _planning_filters(spec, schema, stated):
    """Compare unresolved input predicates when a flat reader needs a nested query."""
    filters = set(_effective_filters(spec))
    # Every actual row of a relation constrained by a comparison must exist. A
    # NOT NULL check on its required key adds nothing, even in an absence match.
    constrained = {table for table, _, op, _ in filters if op in {'=', '!=', '<', '<=', '>', '>='}}
    for t, meta in schema.items():
        if t.casefold() in constrained and spec.get('inclusion_policy', 'matched_only') == 'matched_only':
            for col in meta.get('columns', []):
                if _column_not_null(schema, (t, col['name'])):
                    filters.discard((t.casefold(), col['name'].casefold(), 'not_null', ''))
    return filters - stated


def _stated_tie_break(spec, request, schema):
    keys = spec.get('order_by') or []
    clause = re.search(r'\bbreak(?:ing)? (?:any )?ties (?:by|using)\s+([^.!?;]+)', request, re.I)
    if not clause or len(keys) != 2 or TIED_RESULTS.search(request):
        return None
    key = re.fullmatch(r'(?:(\w+)\.)?(\w+)\s+(ASC|DESC)', keys[1], re.I)
    if not key or not re.search(rf'\b{re.escape(key[2]).replace("_", "[_ ]")}\b', clause[1], re.I):
        return None
    directions = re.findall(r'\b(asc|desc)(?:ending)?\b', clause[1], re.I)
    if [d.upper() for d in directions] != [key[3].upper()]:
        return None
    tables = {t.casefold() for t in spec.get('tables_needed') or []}
    owners = [(t, c) for t, c in _valid_columns(schema) if c == key[2].casefold() and t in tables
              and (not key[1] or t == key[1].casefold())]
    return owners[0] if len(owners) == 1 else None


def _matched_parent_group(spec, other, schema, state):
    """Rebind a matched fact's entire join key to the entity grain identified by the other reader."""
    groups = spec.get('group_by') or []
    other_groups = other.get('group_by') or []
    if not schema or not groups or not other_groups or any(
        s.get('inclusion_policy', 'matched_only') != 'matched_only' for s in (spec, other)
    ):
        return spec
    child = resolve_table_name(groups[0]['table'], schema)
    parent = resolve_table_name(other.get('entity'), schema)
    if not child or not parent or child == parent or resolve_table_name(spec.get('entity'), schema) not in (child, parent):
        return spec
    if any(g['table'].casefold() != parent.casefold() for g in other_groups) or any(
        not {child.casefold(), parent.casefold()} <= {t.casefold() for t in s.get('tables_needed') or []} for s in (spec, other)
    ):
        return spec
    # Mixed fact-FK + entity-label groups (e.g. [ratings.movieId, movies.title]
    # against the other reader's [movies.movieId]) rebind the same way: only
    # the child groups must be the whole matching key, and every parent-table
    # group must be a stated/conventional label (title/name). Any other
    # parent column is a genuine grain split and stays unrebound.
    child_groups = [g for g in groups if g['table'].casefold() == child.casefold()]
    label_groups = [g for g in groups if g['table'].casefold() == parent.casefold()]
    if not child_groups or len(child_groups) + len(label_groups) != len(groups):
        return spec
    _labels_cf = {(str(t).casefold(), str(c).casefold())
                  for t, c in _stated_entity_labels(grounding_text(state) if state else '', schema, parent)}
    _labels_cf |= {(parent.casefold(), str(c.get('name') or '').casefold())
                   for c in schema[parent].get('columns') or []
                   if str(c.get('name') or '').casefold() in {'title', 'name'}}
    if any((str(g.get('table') or '').casefold(), str(g.get('column') or '').casefold()) not in _labels_cf
           for g in label_groups):
        return spec
    parent_key = matched_parent_key(child_groups, parent, schema, state)
    if not parent_key or not {g['column'].casefold() for g in parent_key} <= {
        g['column'].casefold() for g in other_groups
    }:
        return spec
    rebound = {**spec, 'entity': parent, 'group_by': [*parent_key, *label_groups]}
    if state and spec.get('limit'):
        identity = sorted((g['table'], g['column']) for g in parent_key)
        rebound['order_by'] = _complete_rank_order(spec, grounding_text(state), schema, parent, identity)
    return rebound


def _canonicalize_int_bounds(schema, filters):
    """Canonicalize strict integer bounds (col > N -> col >= N+1, col < N -> col <= N-1)."""
    if not schema:
        return filters
    tables = {t.casefold(): t for t in schema}
    out = []
    for t, c, op, val in filters:
        if op in {">", "<"} and re.fullmatch(r"-?\d+", val) and (actual := tables.get(t)):
            ctype = next(
                (str(x.get("type") or "").upper() for x in (schema[actual].get("columns") or []) if str(x.get("name") or "").casefold() == c),
                "",
            )
            if any(tok in ctype for tok in ("INT",)):
                n = int(val)
                if op == ">":
                    op, val = ">=", str(n + 1)
                else:
                    op, val = "<=", str(n - 1)
        out.append((t, c, op, val))
    return sorted(out)


def _drop_proven_not_null(spec, schema, filters):
    """P1: in a matched_only reading, a NOT NULL test on a schema-proven NOT NULL
    column (e.g. an INTEGER PK) cannot change rows; drop it before diffing."""
    filters = _canonicalize_int_bounds(schema, filters)
    if not schema or str(spec.get("inclusion_policy") or "matched_only").strip().casefold() != "matched_only":
        return filters
    tables = {t.casefold(): t for t in schema}
    out = []
    for t, c, op, val in filters:
        if op == "not_null" and not val and (actual := tables.get(t)):
            col = next((x["name"] for x in schema[actual].get("columns", []) if x["name"].casefold() == c), None)
            if col and _column_not_null(schema, (actual, col)):
                continue
        out.append((t, c, op, val))
    return out


def diff_specs(a: dict, b: dict, schema: dict | None = None, *, group_keys=None) -> list[Difference]:
    """Compare two TaskSpec dicts on row-affecting semantic fields."""
    diffs: list[Difference] = []
    va = "" if a.get("limit") is None else str(a.get("limit")).strip().casefold()
    vb = "" if b.get("limit") is None else str(b.get("limit")).strip().casefold()
    if va != vb:
        diffs.append(Difference(field="limit", reader_a=str(a.get("limit")), reader_b=str(b.get("limit")), changes_rows=True))

    # V3 Phase-A carriers (default None on both sides = no diff, as before).
    # Offset None/0 normalize together here (limit precedent); the bridge
    # carrier itself preserves the raw value. Result mode defaults equally.
    if (a.get("offset") or 0) != (b.get("offset") or 0):
        diffs.append(Difference(field="offset", reader_a=str(a.get("offset")), reader_b=str(b.get("offset")), changes_rows=True))
    ma = _material_measures(a, schema)
    mb = _material_measures(b, schema)
    _scalar_aggs = {"COUNT", "COUNT_ENTITY", "COUNT_DISTINCT", "SUM", "AVG", "MIN", "MAX", "MEDIAN", "STDDEV"}
    scalar_agg = bool(
        ma and mb
        and not a.get("group_by") and not b.get("group_by")
        and a.get("limit") in (None, 1) and b.get("limit") in (None, 1)
        and all(m[0] in _scalar_aggs for m in [*ma, *mb])
    )
    tkeys = group_keys or _table_keys(schema)
    ga = sorted((str(g.get("table", "")).casefold(), str(g.get("column", "")).casefold()) for g in (a.get("group_by") or []))
    gb = sorted((str(g.get("table", "")).casefold(), str(g.get("column", "")).casefold()) for g in (b.get("group_by") or []))
    if (not scalar_agg
            and str(a.get("result_distinct") or "").strip().casefold() != str(b.get("result_distinct") or "").strip().casefold()):
        diffs.append(Difference(field="result_distinct", reader_a=str(a.get("result_distinct")), reader_b=str(b.get("result_distinct")), changes_rows=True))

    if _norm_tie_policy(a) != _norm_tie_policy(b) and (a.get("limit") is not None or b.get("limit") is not None):
        diffs.append(Difference(field="tie_policy", reader_a=str(a.get("tie_policy")), reader_b=str(b.get("tie_policy")), changes_rows=True))

    if ma != mb:
        diffs.append(Difference(field="measures", reader_a=str(ma), reader_b=str(mb), changes_rows=True))

    ha, hb = _having_keys(a, schema), _having_keys(b, schema)
    if ha != hb:
        diffs.append(Difference(field="having", reader_a=str(ha), reader_b=str(hb), changes_rows=True))

    fa = _drop_proven_not_null(a, schema, _effective_filters(a))
    fb = _drop_proven_not_null(b, schema, _effective_filters(b))
    if fa != fb:
        diffs.append(Difference(field="filters", reader_a=str(fa), reader_b=str(fb), changes_rows=True))

    # inclusion_policy only changes rows when aggregating/grouping related child records per entity,
    # NOT on a scalar entity count like "how many movies have never received a rating?".
    ia = str(a.get("inclusion_policy") or "matched_only").strip().casefold()
    ib = str(b.get("inclusion_policy") or "matched_only").strip().casefold()
    has_child_or_group = bool(a.get("group_by") or b.get("group_by")) or any(
        m[0] not in {"COUNT_ENTITY"} for m in [*ma, *mb]
    )
    # Inclusion policy is vacuous when neither spec references any table but
    # the entity itself: there is no related row to be unmatched against
    # (e.g. a flat single-table listing). A child/fact reference on either
    # side keeps the diff.
    _entity_cf = _norm_entity(a.get("entity"), schema)
    _referenced_cf = (
        {item[1] for item in [*ma, *mb] if item[1]}
        | {item[0] for item in [*fa, *fb] if item[0]}
        | {str(g.get("table") or "").casefold() for s in (a, b) for g in (s.get("group_by") or [])}
    )
    if ia != ib and has_child_or_group and not (_referenced_cf and _referenced_cf <= {_entity_cf}):
        # An outer population can introduce a whole dimension value even without an entity key in GROUP BY.
        diffs.append(Difference(field="inclusion_policy", reader_a=ia, reader_b=ib, changes_rows=True))

    def _normalize_group_pair(grp_a: list[tuple[str, str]], grp_b: list[tuple[str, str]]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        if not tkeys:
            return grp_a, grp_b
        sa, sb = set(grp_a), set(grp_b)
        for tbl, key_cols in tkeys.items():
            key_pairs = {(tbl, k) for k in key_cols}
            nonkey_a = {p for p in sa if p[0] == tbl and p not in key_pairs}
            nonkey_b = {p for p in sb if p[0] == tbl and p not in key_pairs}
            if key_pairs <= sa and key_pairs <= sb:
                sa -= nonkey_a
                sb -= nonkey_b
        return sorted(sa), sorted(sb)

    na, nb = _normalize_group_pair(ga, gb)
    if na != nb and bool(na) != bool(nb) \
            and (ia == ib == "include_unmatched" or a.get("limit") == 1 or b.get("limit") == 1 or (not ma and not mb and not (ha or hb))) \
            and _norm_entity(a.get("entity"), schema) == _norm_entity(b.get("entity"), schema):
        # include_unmatched (or a limit-1 winner / unaggregated anti-join entity check) already fixes one row per entity;
        # an omitted group_by and that entity's identifying column encode the same grain.
        single = na or nb
        entity = _norm_entity(a.get('entity'), schema)
        keys = (group_keys or _table_keys(schema)).get(entity, set())
        if keys and set(single) == {(entity, k) for k in keys}:
            na = nb = single
        elif not ma and not mb and not (ha or hb) and all(t == entity for t, _ in single):
            na = nb = single
    if na != nb:
        diffs.append(Difference(field="group_by", reader_a=str(ga), reader_b=str(gb), changes_rows=True))

    ta = sorted(t.casefold() for t in (a.get("tables_needed") or []))
    tb = sorted(t.casefold() for t in (b.get("tables_needed") or []))
    if ta != tb:
        # Extra unreferenced bridge tables in tables_needed don't change rows if measures/filters/group_by match.
        referenced_a = {item[1] for item in [*ma, *fa, *((None, g[0]) for g in na)] if item[1]}
        referenced_b = {item[1] for item in [*mb, *fb, *((None, g[0]) for g in nb)] if item[1]}
        if referenced_a != referenced_b or not (referenced_a and referenced_b):
            diffs.append(Difference(field="tables_needed", reader_a=", ".join(ta), reader_b=", ".join(tb), changes_rows=True))

    if _norm_entity(a.get("entity"), schema) != _norm_entity(b.get("entity"), schema):
        # Entity prose label (`shipment` vs `depot`) does not change rows when referenced tables and group_by agree.
        referenced_a = {item[1] for item in [*ma, *fa, *((None, g[0]) for g in na)] if item[1]}
        referenced_b = {item[1] for item in [*mb, *fb, *((None, g[0]) for g in nb)] if item[1]}
        if referenced_a != referenced_b or not referenced_a:
            diffs.append(Difference(field="entity", reader_a=str(a.get("entity")), reader_b=str(b.get("entity")), changes_rows=True))

    oa = [_norm_order_item(o, a, schema) for o in grounded_order_by(a)]
    ob = [_norm_order_item(o, b, schema) for o in grounded_order_by(b)]
    if oa != ob and (a.get("limit") is not None or b.get("limit") is not None):
        diffs.append(Difference(field="order_by", reader_a=str(oa), reader_b=str(ob), changes_rows=True))

    return diffs


def _uses_text_proxy(spec: dict) -> bool:
    proxy_cols = ("tag", "note", "notes", "title", "description", "comment", "review", "bio", "summary")
    for flt in (spec.get("filters") or []):
        col = ((flt.get("column") or {}).get("column") or "").casefold()
        tbl = ((flt.get("column") or {}).get("table") or "").casefold()
        op = (flt.get("operator") or "").casefold()
        val = str(flt.get("value") or "").strip()
        is_date_or_code_prefix = bool(re.fullmatch(r"\d+(?:[-/]\d+)*%+", val))
        if (op == "like" and not is_date_or_code_prefix) or any(p in col or p in tbl for p in proxy_cols):
            return True
    return False


_NONCOMPUTABLE_OPTION_RE = re.compile(
    r"not present|no [^.]{0,40}column|no glossary evidence|requiring a new|implicit column|no other [^.]{0,30}source|"
    r"not (?:found |available |existing )?in (?:the )?(?:provided |database )?schema|"
    r"absent from (?:the )?schema|none exists in (?:the )?schema|no [^.]{0,30}evidence|"
    r"^\s*(?:clarify|ask\s+(?:the\s+)?user|confirm\s+with\s+(?:the\s+)?user|request\s+clarification|prompt\s+(?:the\s+)?user)\b",
    re.I,
)


def _computable_options(options) -> list[str]:
    return [str(o) for o in (options or []) if not _NONCOMPUTABLE_OPTION_RE.search(str(o))]


def _documented_membership(unknown, filters, glossary, schema, state):
    """Resolve only exact membership vs a substring of its documented packed representation."""
    value = unknown.get('term') or ''
    request = grounding_text(state)
    if not contains_value(normalized_text(request), value) or re.search(r'\b(?:substring|contains?|like|partial match)\b', request, re.I):
        return False
    options = unknown.get('options') or []
    if len(options) != 2:
        return False
    columns = {f'{t.casefold()}.{c["name"].casefold()}': t for t, meta in schema.items() for c in meta.get('columns', [])}
    for entry in glossary:
        binding = entry.get('membership') or {}
        member = str(binding.get('member') or '').casefold()
        packed = str(binding.get('packed') or '').casefold()
        if member not in columns or packed not in columns or (*member.rsplit('.', 1), '=', value.casefold()) not in filters:
            continue
        # All options must state just these two predicates on the very same literal.
        literal = re.escape(value)
        exact = rf'''{re.escape(member)}\s*=\s*['"]{literal}['"](?:\s*\(exact match\))?'''
        substring = rf'''{re.escape(packed)}\s+(?:contains\s+['"]{literal}['"]|like\s+['"]%{literal}%['"])(?:\s*\(string match with like\))?'''
        if not all(any(re.fullmatch(pattern, opt.strip(), re.I) for opt in options) for pattern in (exact, substring)):
            continue
        child, parent = columns[member], columns[packed]
        if child != parent and _resolve_joins(parent, {child}, schema, state, child_to_parent=True):
            return True
    return False


def _recover_membership_literal(flt, spec, request, glossary, schema, state):
    """Bind an omitted exact membership value from the user's stated cohort."""
    if (flt.get('value') or flt['operator'] != '=' or flt['origin'] != 'user_words'
            or flt.get('evidence_type') not in {'catalog_definition', 'schema_fact'}):
        return flt
    col = flt['column']
    entity = resolve_table_name(spec.get('entity'), schema)
    child = resolve_table_name(col['table'], schema)
    if not (entity and child and child != entity):
        return flt
    member = f"{child}.{col['column']}".casefold()
    target = (state.get('target_db') or '').casefold()
    entries = [entry for entry in glossary if target and entry.get('database', '').casefold() == target
               and str((entry.get('membership') or {}).get('member')).casefold() == member]
    if len(entries) != 1:
        return flt
    entry = entries[0]
    packed = str(entry['membership'].get('packed') or '').casefold()
    if not any(f"{entity}.{field['name']}".casefold() == packed for field in schema[entity]['columns']):
        return flt
    names = '|'.join(sorted(map(re.escape, table_name_forms(entity)), key=len, reverse=True))
    cohort = re.match(rf'''\s*among\s+(?:the\s+)?(?:(?P<quote>['"])(?P<quoted>[^\r\n]+?)(?P=quote)|'''
                      rf'''(?P<bare>[\w-]+))\s+(?:{names})\b(?=\s*(?:[,.?!;]|with\b|which\b|that\b|$))''', request, re.I)
    if not cohort or re.search(r'\b(?:substring|partial match|contains)\b', request, re.I):
        return flt
    value = cohort['quoted'] or cohort['bare']
    if not cohort['quoted'] and value.casefold() in {'all', 'any', 'each', 'every', 'no', 'some', 'the', 'those'}:
        return flt
    links = _resolve_joins(entity, {child}, schema, state, child_to_parent=True) or []
    if not links or not all(link['fact_table'] == child and link['entity_table'] == entity for link in links):
        return flt
    return {**flt, 'value': value, 'evidence_type': 'catalog_definition'}


def _glossary_covers_filter(flt: dict, glossary) -> bool:
    ref = flt.get("column") or {}
    table, column = str(ref.get("table") or "").casefold(), str(ref.get("column") or "").casefold()
    operator = str(flt.get("operator") or "").casefold()
    value = str(flt.get("value") or "").strip()
    for entry in glossary or []:
        match = re.search(r"(\w+)\.(\w+)\s+(LIKE|=)\s+'([^']*)'", str(entry.get("formula") or ""), re.I)
        if not match:
            continue
        if (match.group(1).casefold(), match.group(2).casefold(), match.group(3).casefold()) != (table, column, operator):
            continue
        pattern = re.escape(match.group(4)).replace("YYYY", r"\d{4}")
        if re.fullmatch(pattern, value, re.I):
            return True
    return False


def _glossary_filter_rich_spec(a: dict, b: dict, glossary, diffs: list[Difference]) -> dict | None:
    """One reader omitted only a documented catalog-encoding filter the other grounded."""
    if not glossary or len(diffs) != 1 or diffs[0].field != "filters":
        return None
    for rich, poor in ((a, b), (b, a)):
        catalog = [f for f in (rich.get("filters") or [])
                   if str(f.get("evidence_type") or "").casefold() == "catalog_definition"]
        extra = set(_effective_filters(rich)) - set(_effective_filters(poor))
        grounded = [f for f in catalog if _glossary_covers_filter(f, glossary)]
        if extra and extra <= set(_effective_filters({'filters': grounded})) and set(_effective_filters(poor)) <= set(_effective_filters(rich)):
            return rich
    return None


def _scalar_filter_choice(a, b, schema, glossary, diffs, state):
    """Resolve one disputed flag on a fresh, single-table scalar lookup."""
    documented = _glossary_filter_rich_spec(a, b, glossary, diffs)
    if (not state or [d.field for d in diffs] != ['filters']
            or state.get('intent') != 'data_question' or not state.get('target_db')
            or state.get('backend', 'sqlite') != 'sqlite' or any(state.get(k) for k in (
                'prior_run', 'references_prior', 'clarifications', 'clarification_qa',
                'subrequests', 'federated_dbs', 'is_correction', 'confirmed_definitions'))):
        return documented
    rich, lean = sorted((a, b), key=lambda s: -len(s.get('filters') or []))
    table = lean.get('entity')
    if (not table or len(rich.get('filters') or []) != 2 or len(lean.get('filters') or []) != 1
            or any(s.get('entity') != table or s.get('tables_needed') != [table]
                   or s.get('inclusion_policy') != 'matched_only' or len(s.get('measures') or []) != 1
                   or s['measures'][0].get('formula') or s.get('limit') is not None
                   or any(s.get(k) for k in ('group_by', 'having', 'time_range', 'order_by',
                                              'requires_planning', 'unknowns', 'missing_facts'))
                   for s in (a, b))):
        return documented
    key = lean['filters'][0]
    shared = [f for f in rich['filters'] if all(f.get(k) == key.get(k) for k in ('column', 'operator', 'value'))]
    if len(shared) != 1 or key.get('origin') != 'user_words' or shared[0].get('origin') != 'user_words':
        return documented
    extra = next(f for f in rich['filters'] if f is not shared[0])
    col, value = extra['column']['column'], extra.get('value')
    if (extra['operator'] != '=' or value not in ('0', '1')
            or any(f['column']['table'] != table for f in rich['filters'])):
        return documented
    request = grounding_text(state).strip()
    name = rf'(?:{re.escape(table)}\.)?{re.escape(col)}'
    if col.casefold() == key['column']['column'].casefold():
        return None
    # Conflicting definitions can disappear from the normalized glossary.
    from db.discovery import load_trusted_metrics
    raw = [e for e in load_trusted_metrics() if e.get('database') in (None, '', state['target_db'])]
    if glossary or raw:
        # Require a complete definition, never a formula substring.
        def relevant(e):
            return any(t and re.search(rf'(?<!\w){re.escape(t)}(?!\w)', request, re.I)
                       for t in (e.get('term'), *(e.get('aliases') or [])))
        hits = [e for e in glossary or [] if relevant(e)]
        if len(hits) != 1 or sum(map(relevant, raw)) > 1:
            return None
        entry = hits[0]
        entry_db = entry.get('database')
        if entry_db is None or not str(entry_db).strip():
            # Database-less entries keep the pre-existing glossary rescue
            # (pristine continues rich); catalog precedence below applies
            # only to entries scoped to the current database.
            return documented
        if str(entry_db).casefold() != str(state['target_db']).casefold():
            return None
        if (not re.fullmatch(rf"\s*{name}\s*=\s*(?:{value}|'{value}')\s*", entry.get('formula') or '', re.I)
                or re.search(r'\b(?:no|not|except|without|inactive|excluding|ignore|or|instead|exclude|unless)\b', request, re.I)
                or re.search(rf'\b{name}\s*(?:[!<>]|=(?!\s*{value}\b))', request, re.I)):
            return None
        bound = {**extra, 'evidence_type': 'catalog_definition'}
        # One canonical filter list for either reader order. Preserve raw evidence.
        return {**lean, 'filters': [key, bound]}
    if glossary is None or lean.get('assumptions') or lean.get('confidence') != 'high':
        return None
    metric = lean['measures'][0]
    ref = metric.get('column') or {}
    k = key['column']['column']
    if (metric['aggregate'] not in ('SUM', 'AVG', 'MAX', 'MIN') or ref.get('table') != table
            or key['operator'] != '=' or not re.fullmatch(r'\d+', key['value'])
            or _table_keys(schema).get(table.casefold()) != {k.casefold()}):
        return None
    # Account for the whole request. Unconsumed qualifiers can encode the flag.
    source = rf'(?:database|dataset|table|catalog|inventory|{re.escape(table)})'
    noun = rf"(?:item|row|record|{re.escape(table.removesuffix('s'))})"
    read = (rf'(?:(?:in|from) (?:the )?(?:current |selected )?{source},? )?'
            rf'(?:(?:give|show|return|get) )?(?:just )?(?:the )?{metric["aggregate"]} '
            rf'(?:of )?{re.escape(ref["column"])} (?:for|where) (?:{noun} )?'
            rf'{re.escape(k)}(?:\s*=\s*| ){key["value"]}(?: as \w+)?')
    if extra.get('origin') == 'user_words':
        return rich if re.fullmatch(rf'{read} (?:and|where|with) {name}\s*=\s*{value}[.?]?', request, re.I) else None
    # Casefold-safe schema lookup (entity may arrive as e.g. 'Stock' vs
    # schema 'stock'): unresolved/missing columns fail closed to the
    # pre-existing rescue (None here -> ask), never raise.
    resolved_table = resolve_table_name(table, schema)
    if resolved_table is None:
        resolved_table = {str(n).casefold(): n for n in (schema or {})}.get(str(table).casefold())
    table_meta = (schema or {}).get(resolved_table) if resolved_table else None
    if not isinstance(table_meta, dict):
        return documented
    col_cf = str(col).casefold()
    flag = next((c for c in table_meta.get('columns') or []
                 if isinstance(c, dict) and str(c.get('name') or '').casefold() == col_cf), None)
    if flag is None:
        return documented
    # Scope guard: only a flag/status-semantics column may be dropped as an
    # invented inference. A plain integer category (region=1) or FK link
    # (warehouse_id=1) is a material row choice, not a flag (verification
    # P2c/R4); that dispute stays unresolved -> ask.
    flag_like = (col_cf in ('active', 'status', 'enabled', 'approved', 'published',
                            'visible', 'verified', 'available', 'featured', 'flag')
                 or col_cf.startswith(('is_', 'has_', 'can_'))
                 or col_cf.endswith(('_active', '_enabled', '_flag', '_status')))
    fk_from = {str(fk.get('from') or '').casefold()
               for fk in table_meta.get('foreign_keys') or [] if isinstance(fk, dict)}
    if (extra.get('origin') == 'default' and extra.get('evidence_type') == 'inference'
            and flag_like and col_cf not in fk_from
            and str(flag.get('type') or '').upper() in ('INTEGER', 'INT', 'BOOLEAN')
            and not any(flag.get(k) for k in ('pk', 'primary_key', 'meaning', 'description'))
            and flag.get('default') is None and flag.get('dflt_value') is None
            and not any(re.search(rf'\b{re.escape(word)}\b', request, re.I) for word in col.split('_'))
            and re.fullmatch(read + r'[.?]?', request, re.I)):
        return lean
    return None


def _catalog_product_winner(a, b, request, schema, state):
    """Resolve a money metric against its row-product definition and verified fact grain."""
    target = state.get('target_db')
    if (not a or not b or not target or state.get('backend', 'sqlite') != 'sqlite' or state.get('federated_dbs')
            or state.get('clarifications') or re.search(r'\b(?:instead|rather|versus|or|ties?|sort(?:ed)?|ordered)\b', request, re.I)):
        return None
    question = re.match(r'\s*which\s+(\w+)\s+[^.?!;]*\b(?:most|highest|largest|greatest)\b', request, re.I)
    entity = resolve_table_name(question[1], schema) if question else None
    if not entity:
        return None
    entry, operands = match_glossary_amount_product(request, target, schema)
    if not operands or entry['database'].casefold() != target.casefold():
        return None
    factor, lookup = operands
    product_formula = ' * '.join(sorted('.'.join(column).casefold() for column in operands))
    product_key = ('SUM', '', '', product_formula)
    factor_key = ('SUM', *map(str.casefold, factor), '')
    if _measure_key({'aggregate': 'SUM', 'formula': entry['formula']}, {}, schema) != product_key:
        return None
    if any(validate_spec_columns(s, schema) or resolve_table_name(s.get('entity'), schema) != entity
           or s.get('missing_facts') or s.get('limit') not in (None, 1) or s.get('inclusion_policy') != 'matched_only'
           or s.get('tie_policy') == 'all_ties' or s.get('having') or s.get('requires_planning')
           or not set(s.get('tables_needed') or []) <= {entity, factor[0], lookup[0]} for s in (a, b)):
        return None
    if _effective_filters(a) != _effective_filters(b):
        return None
    paths = [declared_metric_paths(schema, factor[0], parent) for parent in (entity, lookup[0])]
    if entity in {factor[0], lookup[0]} or any(not path or len(path) != 1 or not all(
        link['fact_table'] == factor[0] for link in path[0]
    ) for path in paths):
        return None
    identity = _entity_identity(schema, entity, paths[0][0])
    labels = _stated_entity_labels(request, schema, entity)
    groups = [{(g['table'], g['column']) for g in s.get('group_by') or []} for s in (a, b)]
    if not identity or not all(group <= identity | labels for group in groups):
        return None
    terms = {str(term).strip().casefold() for term in (entry['term'], *entry['aliases'])}
    for ranked, other in ((a, b), (b, a)):
        unknowns = other.get('unknowns') or []
        if (ranked.get('limit') != 1 or ranked.get('unknowns') or len(unknowns) != 1
                or _material_measures(ranked, schema) != [product_key] or _material_measures(other, schema) != [factor_key]):
            continue
        unknown = unknowns[0]
        term = unknown['term'].strip().casefold()
        if term not in terms or not contains_value(normalized_text(request), term):
            continue
        choices = set()
        for option in unknown.get('options') or []:
            if expression := re.search(rf'\b(SUM\s*\(\s*{_FIELD}(?:\s*\*\s*{_FIELD})?\s*\))\)?\s*$', option, re.I):
                choices.add(_measure_key({'aggregate': 'SUM', 'formula': expression[1]}, {}, schema))
        # Formula-only SUM(field) is spelled differently from the typed column in TaskSpec.
        if len(unknown.get('options') or []) != 2 or choices != {product_key, ('SUM', '', '', '.'.join(factor).casefold())}:
            continue
        key, *secondary = ranked.get('order_by') or ['']
        if not _norm_order_item(key, ranked, schema).endswith(' desc') or (set(secondary) and other.get('order_by', [])[1:]):
            continue
        return {**ranked, 'order_by': [key, *(f'{table}.{column} ASC' for table, column in sorted(identity))]}
    return None


_RANK_SECONDARY_RE = re.compile(
    r"\b(?:then by|order(?:ed)? by|sort(?:ed)? by|alphabetical\w*|secondar\w*)\b", re.I)


def _rank_request_guarded(request) -> bool:
    """Explicit tie/secondary wording is genuine ambiguity: never auto-resolve it."""
    text = request or ""
    return bool(TIED_RESULTS.search(text) or re.search(r"\b(?:tie|ties|tied)\b", text, re.I)
                or re.search(r"\bbreak(?:ing)?\s+(?:any\s+)?ties\b", text, re.I)
                or _RANK_SECONDARY_RE.search(text))


def _eligibility_keys(spec, schema):
    return {k[:3] for k in _having_keys(spec, schema) if k[0] == "COUNT"}


def _measure_elig_key(key):
    return ("COUNT", key[1], key[2]) if key[0] == "COUNT_ENTITY" else key[:3]


def _shared_order_prefix(oa, ob) -> int:
    shared = 0
    while shared < min(len(oa), len(ob)) and oa[shared] == ob[shared]:
        shared += 1
    return shared


def _order_extra_ok(item, identity_cols, *, allow_plain_column=False) -> bool:
    if re.fullmatch(r"count\(\*\) (?:asc|desc)", item):
        return True
    expr, _, direction = item.rpartition(" ")
    if expr in {"asc", "desc"}:  # bare direction token from a split order_by entry
        return True
    if direction == "asc" and expr.casefold() in identity_cols:
        return True
    return bool(allow_plain_column and re.fullmatch(r"[a-z_][\w]*", expr))


def _entity_identity_pairs(schema, entity):
    pairs = _entity_identity(schema, entity, ()) if entity else set()
    if pairs:
        return pairs
    if entity and entity in schema:
        return {(entity, c["name"]) for c in schema[entity].get("columns", [])
                if c.get("pk") or c.get("primary_key")}
    return set()


def _identity_pairs(schema, entity, group_keys=None):
    """Declared-PK identity, falling back to the verified identity _ground_grouped_rank
    recorded in group_keys (sampled verified_key links on schemas with no declared PK,
    e.g. MovieLens). Identity columns are re-canonicalized against the live schema."""
    pairs = _entity_identity_pairs(schema, entity)
    if pairs or not entity or not group_keys:
        return pairs
    wanted = {str(c).casefold() for c in group_keys.get(entity.casefold(), ())}
    if not wanted or entity not in schema:
        return pairs
    by_fold = {str(c["name"]).casefold(): c["name"] for c in schema[entity].get("columns", [])}
    return {(entity, by_fold[c]) for c in wanted if c in by_fold}


def _rank_companion_rescue(a, b, rec, request, schema, group_keys=None, state=None):
    """Eligibility-count / canonical-tail companions defeating sole-tie guards.

    Covers the candidate-09 M1 shape without a tie split (eligibility COUNT ranked
    by one reader vs the canonical entity-key tail from the other) and the T4 shape
    (tie_policy-only split whose exact_limit side gained the PK tail that
    _complete_rank_order withholds from all_ties). Explicit tie/secondary wording,
    unequal limits, a different primary, or a non-eligibility extra all stay ask_user.
    """
    fields = {d.field for d in rec.differences or []}
    if not a or not b or not fields or not fields <= {"tie_policy", "measures", "order_by"}:
        return None
    if a.get("limit") is None or a.get("limit") != b.get("limit"):
        return None
    if _rank_request_guarded(request):
        return None
    policies = {_norm_tie_policy(a), _norm_tie_policy(b)}
    if len(policies) > 1 and policies not in ({"all_ties", "exact_limit"},
                                              {"exact_limit", "deterministic_one"}):
        return None
    eff_a = _matched_parent_group(a, b, schema, state)
    eff_b = _matched_parent_group(b, a, schema, state)
    _groups_of = lambda s: {(str(g.get("table") or "").casefold(), str(g.get("column") or "").casefold())
                            for g in s.get("group_by") or []}
    if _norm_entity(eff_a.get("entity"), schema) == _norm_entity(eff_b.get("entity"), schema):
        entity = resolve_table_name(eff_a.get("entity"), schema) or resolve_table_name(eff_b.get("entity"), schema)
    else:
        # diff_specs omitted entity when both readers share referenced tables and groups;
        # pick the unique entity whose complete key is present in both effective groupings.
        ga, gb = _groups_of(eff_a), _groups_of(eff_b)
        candidates_ent = {resolve_table_name(s.get("entity"), schema) for s in (eff_a, eff_b)} - {None}
        matched_ents = [
            ent for ent in candidates_ent
            if (pairs := {(t.casefold(), c.casefold()) for t, c in _identity_pairs(schema, ent, group_keys)})
            and pairs <= ga and pairs <= gb
        ]
        if len(matched_ents) != 1:
            return None
        entity = matched_ents[0]
    elig_a, elig_b = _eligibility_keys(eff_a, schema), _eligibility_keys(eff_b, schema)
    if elig_a != elig_b:
        return None
    extra = {_measure_elig_key(k) for k in
             set(_material_measures(eff_a, schema)) ^ set(_material_measures(eff_b, schema))}
    if not extra <= elig_a:
        return None
    identity = _identity_pairs(schema, entity, group_keys) if entity else set()
    idcols = {c.casefold() for _, c in identity}
    oa = [_norm_order_item(o, eff_a, schema) for o in grounded_order_by(eff_a)]
    ob = [_norm_order_item(o, eff_b, schema) for o in grounded_order_by(eff_b)]
    if not oa or not ob:
        return None
    shared = _shared_order_prefix(oa, ob)
    _id_cf = {(t.casefold(), c.casefold()) for t, c in identity}
    _both_complete = bool(_id_cf) and all(_id_cf <= _groups_of(s) for s in (eff_a, eff_b))
    _grouped_labels = {c for s in (eff_a, eff_b) for t, c in _groups_of(s)
                       if entity and t == entity.casefold()} - idcols if _both_complete else set()
    def _extra_ok(item):
        if _order_extra_ok(item, idcols):
            return True
        expr, _, direction = item.rpartition(" ")
        return direction == "asc" and expr.casefold() in _grouped_labels
    if not shared or any(not _extra_ok(i) for i in [*oa[shared:], *ob[shared:]]):
        return None
    candidates = [s for s in (eff_a, eff_b) if _norm_tie_policy(s) != "all_ties"] or [eff_a, eff_b]

    def _complete_group(spec):
        groups = {(str(g.get("table") or "").casefold(), str(g.get("column") or "").casefold())
                  for g in spec.get("group_by") or []}
        id_cf = {(t.casefold(), c.casefold()) for t, c in identity}
        return bool(id_cf and id_cf <= groups)

    preferred = min(candidates, key=lambda s: (
        0 if entity and _norm_entity(s.get("entity"), schema) == entity.casefold() else 1,
        0 if _complete_group(s) else 1,
        0 if _norm_tie_policy(s) == "exact_limit" else 1,
        len(_material_measures(s, schema)),
    ))
    measures = [m for m in preferred.get("measures") or []
                if _measure_elig_key(_measure_key(m, preferred, schema)) not in elig_a]
    if (preferred.get("measures") or []) and not measures:
        return None
    rescued = {**preferred, "measures": measures,
               "order_by": grounded_order_by(preferred)[:shared]}
    if len(policies) > 1 and policies == {"exact_limit", "deterministic_one"} and rescued.get("tie_policy") == "deterministic_one":
        rescued["tie_policy"] = "exact_limit"
    if entity and identity:
        rescued["order_by"] = _complete_rank_order(rescued, request, schema, entity, sorted(identity))
    return rescued


def _complete_key_grain_rescue(a, b, rec, request, schema, state, group_keys=None):
    """One reader grouped at the complete entity key; the other at a fact FK or a label.

    The complete-key spec wins (documented default: rank named entities at their
    complete key). Companion tables/entity/tie/inclusion/order diffs are allowed
    only under the guards below; explicit grain or tie wording, all_ties, unequal
    limits/having/filters, or a non-column secondary all stay ask_user.
    """
    fields = {d.field for d in rec.differences or []}
    if not a or not b or "group_by" not in fields or not fields <= {
            "group_by", "tables_needed", "entity", "order_by",
            "tie_policy", "inclusion_policy", "measures"}:
        return None
    if a.get("limit") is None or a.get("limit") != b.get("limit"):
        return None
    if _rank_request_guarded(request):
        return None
    policies = {_norm_tie_policy(a), _norm_tie_policy(b)}
    if "all_ties" in policies:
        return None
    if len(policies) > 1 and policies != {"exact_limit", "deterministic_one"}:
        return None
    incl = {str(s.get("inclusion_policy") or "matched_only").strip().casefold() for s in (a, b)}
    if len(incl) > 1 and (incl != {"matched_only", "include_unmatched"}
                          or requests_include_unmatched(request or "")):
        return None
    if _having_keys(a, schema) != _having_keys(b, schema):
        return None
    if _effective_filters(a) != _effective_filters(b):
        return None
    elig_a, elig_b = _eligibility_keys(a, schema), _eligibility_keys(b, schema)
    if elig_a != elig_b:
        return None
    extra = {_measure_elig_key(k) for k in
             set(_material_measures(a, schema)) ^ set(_material_measures(b, schema))}
    if not extra <= elig_a:
        return None
    oa = [_norm_order_item(o, a, schema) for o in grounded_order_by(a)]
    ob = [_norm_order_item(o, b, schema) for o in grounded_order_by(b)]
    shared = _shared_order_prefix(oa, ob) if oa and ob else 0
    if not shared:
        return None
    for pref, other in ((a, b), (b, a)):
        pent = resolve_table_name(pref.get("entity"), schema)
        if not pent:
            continue
        identity = _identity_pairs(schema, pent, group_keys)
        if not identity:
            continue
        id_cf = {(t.casefold(), c.casefold()) for t, c in identity}
        pgroups = {(str(g.get("table") or "").casefold(), str(g.get("column") or "").casefold())
                   for g in pref.get("group_by") or []}
        ogroups = {(str(g.get("table") or "").casefold(), str(g.get("column") or "").casefold())
                   for g in other.get("group_by") or []}
        if not id_cf <= pgroups:
            continue
        if any(re.search(rf"\b(?:group(?:ed)? by|per|each|for each)\s+(?:\w+\s+){{0,2}}{re.escape(c)}\b",
                         request or "", re.I) for _, c in ogroups):
            continue
        shape = bool(ogroups and ogroups < pgroups
                     and all(t == pent.casefold() for t, _ in ogroups) and not id_cf & ogroups)
        empty_shape = False
        if not shape:
            pk = matched_parent_key(other.get("group_by") or [], pent, schema, state)
            pk_cf = {(pent.casefold(), str(g.get("column") or "").casefold()) for g in pk or []}
            shape = bool(pk and pk_cf == id_cf)
        if not shape and not ogroups:
            # Empty group_by on the same entity encodes the per-entity grain
            # implicitly when a limit-1 winner or a shared include_unmatched
            # population already fixes one row per entity (the diff_specs
            # comment at the group normalization). The complete-key side may
            # add only identity + stated/conventional labels (title/name);
            # inclusions and tables must agree exactly, so a scalar total vs
            # per-entity rows, a zero-row population split, or an arbitrary
            # extra grouping column still clarifies.
            labels = {(str(t).casefold(), str(c).casefold())
                      for t, c in _stated_entity_labels(request or "", schema, pent)}
            labels |= {(pent.casefold(), str(c.get("name") or "").casefold())
                       for c in schema[pent].get("columns") or []
                       if str(c.get("name") or "").casefold() in {"title", "name"}}
            _incl = lambda s: str(s.get("inclusion_policy") or "matched_only").strip().casefold()
            empty_shape = bool(
                _norm_entity(other.get("entity"), schema) == pent.casefold()
                and pgroups <= (id_cf | labels)
                and _incl(pref) == _incl(other)
                and {str(t).casefold() for t in pref.get("tables_needed") or []}
                    == {str(t).casefold() for t in other.get("tables_needed") or []}
                and (pref.get("limit") == 1 or _incl(pref) == "include_unmatched"))
            shape = empty_shape
        if not shape:
            continue
        idcols = {c.casefold() for _, c in identity}
        if any(not _order_extra_ok(i, idcols, allow_plain_column=True)
               for i in [*oa[shared:], *ob[shared:]]):
            continue
        measures = [m for m in pref.get("measures") or []
                    if _measure_elig_key(_measure_key(m, pref, schema)) not in elig_a]
        if (pref.get("measures") or []) and not measures:
            continue
        rescued = {**pref, "measures": measures,
                   "inclusion_policy": (pref.get("inclusion_policy") if empty_shape else "matched_only"),
                   "order_by": grounded_order_by(pref)[:shared]}
        if len(policies) > 1:
            rescued["tie_policy"] = "exact_limit"
        rescued["order_by"] = _complete_rank_order(rescued, request, schema, pent, sorted(identity))
        return rescued
    return None


def _redundant_notnull_rescue(a, b, rec, request, schema, state, group_keys=None):
    """Sole filters diff: a not_null test on the single fact->entity join column.

    Both specs are matched_only, group at the complete entity key, and share the
    same material measures, so the inner join already excludes null join rows in
    both readings. Known/non-null/distinct wording or include_unmatched stays ask_user.
    """
    fields = {d.field for d in rec.differences or []}
    if not a or not b or fields != {"filters"}:
        return None
    if a.get("limit") != b.get("limit"):
        return None
    if re.search(r"\b(?:non[ -]?null|not null|known|non[ -]?missing|distinct|unique)\b",
                 request or "", re.I) or requests_include_unmatched(request or ""):
        return None
    if any(str(s.get("inclusion_policy") or "matched_only").strip().casefold() != "matched_only"
           for s in (a, b)):
        return None
    fa, fb = set(_effective_filters(a)), set(_effective_filters(b))
    extra = fa ^ fb
    if not extra or any(op != "not_null" or val for _, _, op, val in extra):
        return None
    poor, rich = (a, b) if len(fa) < len(fb) else (b, a)
    if _material_measures(a, schema) != _material_measures(b, schema):
        return None
    pent = resolve_table_name(poor.get("entity"), schema) or resolve_table_name(rich.get("entity"), schema)
    if not pent:
        return None
    # Declared-PK identity first; the group_keys fallback is the verified-key
    # identity _ground_grouped_rank recorded from a sampled join proof
    # (schemas with no declared PK, e.g. MovieLens). No recorded proof, no rescue.
    identity = {(t.casefold(), c.casefold()) for t, c in _identity_pairs(schema, pent, group_keys)}
    if not identity:
        return None
    for spec, other in ((a, b), (b, a)):
        # DET diffs are computed after _matched_parent_group rebound a fact-FK
        # (+label) grouping to the parent key, but this rescue receives the
        # pre-rebound specs. Re-derive that same rebound proof here: a spec
        # counts as complete-key only if rebounding it against the other
        # reader (verified link, whole-key child groups, label-only parent
        # groups) puts the identity in its effective groups.
        effective = _matched_parent_group(spec, other, schema, state)
        groups = {(str(g.get("table") or "").casefold(), str(g.get("column") or "").casefold())
                  for g in effective.get("group_by") or []}
        if not identity <= groups:
            return None
    for t, c, _op, _val in extra:
        actual = resolve_table_name(t, schema)
        if not actual:
            return None
        links = _resolve_joins(pent, {actual}, schema, state, child_to_parent=True)
        if links and len(links) == 1:
            link = links[0]
            if (link.get("fact_table") == actual and str(link.get("entity_table") or "").casefold() == pent.casefold()
                    and str(link.get("fact_column") or "").casefold() == c):
                continue
        # A NOT NULL test on a column both readers aggregate with a
        # null-ignoring aggregate (AVG/SUM/MIN/MAX/COUNT(col)) cannot change
        # the accepted measure; the unstated restriction is reader-invented.
        def _measure_arg(spec):
            return any(
                str(m.get("aggregate") or "").casefold() in {"avg", "sum", "min", "max", "count"}
                and (m.get("column") or {}).get("table") is not None
                and str((m.get("column") or {}).get("table") or "").casefold() == actual.casefold()
                and str((m.get("column") or {}).get("column") or "").casefold() == c
                for m in (spec.get("measures") or []))
        if not all(_measure_arg(spec) for spec in (a, b)):
            return None
    return poor


def _tie_notnull_rescue(a, b, rec, request, schema, state=None, group_keys=None):
    """Tie split whose only other diff is a proven-redundant NOT NULL filter.

    Cand16 01/M5 shape: all_ties(limit 1) vs deterministic_one(limit 1), plus
    one reader's default-origin NOT NULL on the AVG-aggregated column. The
    sole-tie carry needs tie_policy alone; _redundant_notnull needs filters
    alone; the eligibility/rank envelopes exclude filters. This admits the
    union only under both proofs: every extra filter is not_null-only and
    proven redundant (single FK join column, or aggregated by both readers
    with a null-ignoring aggregate), measures/having agree, limits equal,
    no tie/secondary/known/distinct wording, matched_only, complete-key
    groups, and order extras are only the canonical tail/count.
    """
    fields = {d.field for d in rec.differences or []}
    if not a or not b or "tie_policy" not in fields or "filters" not in fields \
            or not fields <= {"tie_policy", "filters", "order_by", "measures"}:
        return None
    if a.get("limit") is None or a.get("limit") != b.get("limit"):
        return None
    if _rank_request_guarded(request or ""):
        return None
    if re.search(r"\b(?:non[ -]?null|not null|known|non[ -]?missing|distinct|unique)\b",
                 request or "", re.I):
        return None
    if {_norm_tie_policy(a), _norm_tie_policy(b)} != {"all_ties", "exact_limit"}:
        return None
    if any(str(s.get("inclusion_policy") or "matched_only").strip().casefold() != "matched_only"
           for s in (a, b)):
        return None
    if _material_measures(a, schema) != _material_measures(b, schema):
        return None
    if _having_keys(a, schema) != _having_keys(b, schema):
        return None
    fa, fb = set(_effective_filters(a)), set(_effective_filters(b))
    extra = fa ^ fb
    if not extra or any(op != "not_null" or val for _, _, op, val in extra):
        return None
    poor, rich = (a, b) if len(fa) < len(fb) else (b, a)
    pent = resolve_table_name(poor.get("entity"), schema) or resolve_table_name(rich.get("entity"), schema)
    if not pent:
        return None
    identity = _identity_pairs(schema, pent, group_keys)
    if not identity:
        return None
    id_cf = {(t.casefold(), c.casefold()) for t, c in identity}
    for spec in (a, b):
        groups = {(str(g.get("table") or "").casefold(), str(g.get("column") or "").casefold())
                  for g in spec.get("group_by") or []}
        if not id_cf <= groups:
            return None
    for t, c, _op, _val in extra:
        actual = resolve_table_name(t, schema)
        if not actual:
            return None
        links = _resolve_joins(pent, {actual}, schema, state, child_to_parent=True) if state else []
        join_ok = bool(links and len(links) == 1
                       and links[0].get("fact_table") == actual
                       and str(links[0].get("entity_table") or "").casefold() == pent.casefold()
                       and str(links[0].get("fact_column") or "").casefold() == c)

        def _measure_arg(spec):
            return any(
                str(m.get("aggregate") or "").casefold() in {"avg", "sum", "min", "max", "count"}
                and (m.get("column") or {}).get("table") is not None
                and str((m.get("column") or {}).get("table") or "").casefold() == actual.casefold()
                and str((m.get("column") or {}).get("column") or "").casefold() == c
                for m in (spec.get("measures") or []))

        if not join_ok and not all(_measure_arg(spec) for spec in (a, b)):
            return None
    oa = [_norm_order_item(o, a, schema) for o in grounded_order_by(a)]
    ob = [_norm_order_item(o, b, schema) for o in grounded_order_by(b)]
    if not oa or not ob:
        return None
    shared = _shared_order_prefix(oa, ob)
    if not shared:
        return None
    idcols = {c.casefold() for _, c in identity}
    if any(not _order_extra_ok(i, idcols) for i in [*oa[shared:], *ob[shared:]]):
        return None
    rescued = {**poor, "tie_policy": "exact_limit",
               "order_by": grounded_order_by(poor)[:shared]}
    rescued["order_by"] = _complete_rank_order(rescued, request, schema, pent, sorted(identity))
    return rescued


def _explicit_stated_rescue(a, b, rec, request, schema, group_keys=None):
    """SEPARATE-FREEZE EXPERIMENT (candidate-14): stated-filter precedence.

    One reader omits a predicate the request literally states (extracted by
    _explicit_requirements from the request text, e.g. ``rating = 5``) and
    replaces it with default-origin NOT NULL guards plus a COUNT >= 1 having;
    the other reader carries the stated predicate. The specs are NOT
    equivalent, so this is precedence, not canonicalization: the stated
    spec wins only when every other slot agrees (measures, complete-key
    groups, tables, limits, matched_only), the loser's unique filters are
    all default-origin NOT NULLs, its having is only the tautological
    COUNT(*) >= 1 of an inner-join grouping, and order extras are only the
    canonical identity tail or a grouped label. Negation/known/distinct/
    tie wording, a real eligibility having, or a different primary blocks.
    """
    fields = {d.field for d in rec.differences or []}
    # Original shape needs a having diff (loser's tautological COUNT>=1).
    # The filters-only variant below is admitted only for the empty-value
    # spelling: the loser carries the stated column/op with value '' where
    # the winner carries the request's literal (e.g. rating = '' vs
    # rating = 5). NOT NULL-only filters-only splits keep clarifying here;
    # they belong to _redundant_notnull_rescue's envelope, not this one.
    if not a or not b or "filters" not in fields or not fields <= {"filters", "having", "order_by"}:
        return None
    if a.get("limit") is None or a.get("limit") != b.get("limit"):
        return None
    if _rank_request_guarded(request or ""):
        return None
    if re.search(r"\b(?:exclud\w*|except|not|never|without|no|besides|unless|barring)\b"
                 r"|\b(?:other than|aside from|rather than|instead of|apart from|save for)\b"
                 r"|\w+n't\b", request or "", re.I):
        return None
    if re.search(r"\b(?:non[ -]?null|not null|known|non[ -]?missing|distinct|unique)\b",
                 request or "", re.I):
        return None
    if _norm_tie_policy(a) != _norm_tie_policy(b):
        return None
    if any(str(s.get("inclusion_policy") or "matched_only").strip().casefold() != "matched_only"
           for s in (a, b)):
        return None
    if any(s.get("unknowns") or s.get("missing_facts") or validate_spec_columns(s, schema)
           for s in (a, b)):
        return None
    if _norm_entity(a.get("entity"), schema) != _norm_entity(b.get("entity"), schema):
        return None
    if {str(t).casefold() for t in a.get("tables_needed") or []} != {
            str(t).casefold() for t in b.get("tables_needed") or []}:
        return None
    if _material_measures(a, schema) != _material_measures(b, schema):
        return None
    entity = resolve_table_name(a.get("entity"), schema)
    if not entity:
        return None
    identity = _identity_pairs(schema, entity, group_keys)
    if not identity:
        return None
    id_cf = {(t.casefold(), c.casefold()) for t, c in identity}
    _groups = lambda s: {(str(g.get("table") or "").casefold(), str(g.get("column") or "").casefold())
                          for g in s.get("group_by") or []}
    if _groups(a) != _groups(b) or not all(id_cf <= _groups(s) for s in (a, b)):
        return None
    _req_nc = request or ""
    # Mask quoted spans not acting as an operator's literal (e.g. an example in quotes).
    def _mask(m):
        head = _req_nc[:m.start()].rstrip()
        return m.group(0) if re.search(r"(?:>=|<=|!=|<>|=|>|<|\bis\b|\bequals?\b)$", head, re.I) else " "
    _req_nc = re.sub(r"'[^']*'|\"[^\"]*\"", _mask, _req_nc)
    stated = {(str(t).casefold(), str(c).casefold(), str(op).casefold(), str(v).casefold())
              for t, c, op, v in _explicit_requirements(_req_nc, schema, None)[0]
              if not any(resolve_table_name(q, schema) is not None
                         and resolve_table_name(q, schema).casefold() != str(t).casefold()
                         for q in (_m.group(1) for _m in re.finditer(
                             rf"\b(\w+)\s*\.\s*{re.escape(str(c))}\b", request or "", re.I)))}
    # F4 (candidate-15): a stated predicate counts only if at least one
    # operator-mention of it sits outside a definitional/conditional clause.
    # Clauses are delimited by . ; ! ? , newline; a dot flanked by a word
    # character (qualifier "ratings.rating", decimal "5.0") is not a boundary,
    # and colon/parentheses are transparent, so "Note: rating = 5 ..." and
    # "(rating = 5)" stay in their governing clause. A clause containing
    # note/means/if/when/otherwise/assuming is definitional/conditional;
    # mentions there never establish precedence. Fail-closed: a predicate
    # with no clean mention is dropped, and dropping every stated predicate
    # makes this rescue return None (ask the user).
    _f4_governors = re.compile(r"\b(?:note|means|if|when|otherwise|assuming)\b", re.I)
    _f4_ops = {
        "is": "=", "equals": "=", "equal to": "=", "is not": "!=", "not equal to": "!=",
        "<>": "!=", "at least": ">=", "at most": "<=",
        "greater than or equal to": ">=", "less than or equal to": "<=",
        "greater than": ">", "more than": ">", "above": ">", "over": ">",
        "less than": "<", "below": "<", "under": "<",
        ">=": ">=", "<=": "<=", "!=": "!=", "=": "=", ">": ">", "<": "<",
    }
    _f4_op_pat = (r"(?:>=|<=|!=|<>|=|>|<|is not|not equal to|greater than or equal to"
                  r"|less than or equal to|equal to|at least|at most|greater than"
                  r"|more than|less than|equals|is|above|over|below|under)")
    _f4_bounds = [m.start() for m in re.finditer(r"\.(?!\w)|[;!?,\n]", _req_nc)]

    def _f4_clause(pos):
        start = 0
        for bnd in _f4_bounds:
            if bnd < pos:
                start = bnd + 1
            else:
                break
        end = len(_req_nc)
        for bnd in _f4_bounds:
            if bnd >= pos:
                end = bnd
                break
        return _req_nc[start:end]

    def _f4_value(raw):
        val = str(raw).strip().strip("'\"").casefold()
        try:
            num = float(val)
        except ValueError:
            return val
        return str(int(num)) if num == int(num) else ("%f" % num).rstrip("0").rstrip(".")

    _f4_kept = set()
    for _t, _c, _op, _v in stated:
        _mention = re.compile(
            rf"\b{re.escape(_c).replace('_', '[_ ]')}\b\s*(?P<f4op>{_f4_op_pat})\s*"
            r"(?P<f4lit>\"[^\"]*\"|'[^']*'|[-+]?\d+(?:\.\d+)?)", re.I)
        for _m in _mention.finditer(_req_nc):
            if _f4_ops.get(_m.group("f4op").casefold(), _m.group("f4op").casefold()) != _op:
                continue
            if _f4_value(_m.group("f4lit")) != _f4_value(_v):
                continue
            if not _f4_governors.search(_f4_clause(_m.start())):
                _f4_kept.add((_t, _c, _op, _v))
                break
    stated = _f4_kept
    if not stated:
        return None
    for winner, loser in ((a, b), (b, a)):
        eff_w, eff_l = set(_effective_filters(winner)), set(_effective_filters(loser))
        if not stated <= eff_w or stated <= eff_l:
            continue
        if (eff_w - eff_l) - stated:
            continue
        if _having_keys(winner, schema):
            continue
        if any(not (agg == "COUNT" and col == "*" and op == ">=" and thr == 1)
               for agg, _tbl, col, op, thr in _having_keys(loser, schema)):
            continue
        loser_raw = {}
        for f in loser.get("filters") or []:
            ref = f.get("column") or {}
            key = (str(ref.get("table") or "").casefold(), str(ref.get("column") or "").casefold(),
                   str(f.get("operator") or "").casefold(),
                   "" if str(f.get("operator") or "").casefold() in {"is_null", "not_null"}
                   else str(f.get("value") or "").strip().casefold())
            loser_raw[key] = str(f.get("origin") or "").casefold()
        extra_l = eff_l - eff_w
        _stated_triples = {(t, c, op) for t, c, op, _v in stated}
        _empty_stated = any(not v and (t, c, op) in _stated_triples for t, c, op, v in extra_l)
        if "having" not in fields and not _empty_stated:
            continue
        if not extra_l or any(not ((op == "not_null" and loser_raw.get((t, c, op, v)) == "default")
                                   or (not v and (t, c, op) in _stated_triples))
                              for t, c, op, v in extra_l):
            continue
        oa = [_norm_order_item(o, winner, schema) for o in grounded_order_by(winner)]
        ob = [_norm_order_item(o, loser, schema) for o in grounded_order_by(loser)]
        shared = _shared_order_prefix(oa, ob)
        if not shared:
            continue
        idcols = {c.casefold() for _, c in identity}
        grouped_labels = {c for t, c in _groups(winner) if t == entity.casefold()} - idcols

        def _extra_ok(item):
            if _order_extra_ok(item, idcols):
                return True
            expr, _, direction = item.rpartition(" ")
            return direction == "asc" and expr.casefold() in grouped_labels

        if any(not _extra_ok(i) for i in [*oa[shared:], *ob[shared:]]):
            continue
        rescued = {**winner, "having": [],
                   "order_by": grounded_order_by(winner)[:shared]}
        rescued["order_by"] = _complete_rank_order(rescued, request, schema, entity, sorted(identity))
        return rescued
    return None


def _preferred_spec(a: dict, b: dict, schema: dict) -> dict:
    if bool(a.get("group_by")) != bool(b.get("group_by")) \
            and _norm_entity(a.get("entity"), schema) == _norm_entity(b.get("entity"), schema):
        return a if a.get("group_by") else b
    groups = [{(str(g.get("table", "")).casefold(), str(g.get("column", "")).casefold()) for g in (s.get("group_by") or [])}
              for s in (a, b)]
    if len(groups[0]) == len(groups[1]) == 1:
        (ta, ca), (tb, cb) = next(iter(groups[0])), next(iter(groups[1]))
        if ta == tb and _norm_entity(a.get("entity"), schema) == _norm_entity(b.get("entity"), schema) == ta:
            key_cols = _table_keys(schema).get(ta, set())
            if (ca in key_cols) != (cb in key_cols):
                return a if ca in key_cols else b
    if groups[0] < groups[1]:
        return a
    if groups[1] < groups[0]:
        return b
    policies = [str(s.get("inclusion_policy") or "matched_only").casefold() for s in (a, b)]
    if policies[0] != policies[1]:
        tkeys = _table_keys(schema)

        def _groups_entity_key(spec: dict) -> bool:
            entity_cf = _norm_entity(spec.get("entity"), schema)
            return any(str(g.get("table", "")).casefold() == entity_cf
                       and str(g.get("column", "")).casefold() in tkeys.get(entity_cf, set())
                       for g in (spec.get("group_by") or []))

        if not _groups_entity_key(a) and not _groups_entity_key(b):
            return a if policies[0] == "matched_only" else b

    def measure_tables(spec: dict) -> set[str]:
        return {str((m.get("column") or {}).get("table") or "").casefold() for m in (spec.get("measures") or [])}
    parents = [s for s in (a, b) if _norm_entity(s.get("entity"), schema) not in measure_tables(s)]
    if _norm_entity(a.get("entity"), schema) != _norm_entity(b.get("entity"), schema) and len(parents) == 1:
        return parents[0]
    for timed, filtered in ((a, b), (b, a)):
        if timed.get("time_range") and any(str(f.get("operator") or "").casefold() == "between" for f in (filtered.get("filters") or [])):
            return timed
    if bool(a.get('unknowns')) != bool(b.get('unknowns')):
        return b if a.get('unknowns') else a
    return a if not a.get("missing_facts") and (a.get("order_by") or not b.get("order_by")) else b


def _carry_prior_refinement(spec: dict, prior_spec, *, filter_only=False, request: str = "") -> dict:
    """A filter-only follow-up inherits the prior run's measures and grain."""
    if (not isinstance(prior_spec, dict) or (not filter_only and (spec.get("measures") or spec.get("group_by")))
            or not (spec.get('filters') or spec.get('time_range'))):
        return spec
    if (not filter_only and request
            and re.search(r"\b(?:all|every|each|list)\b", request, re.I)
            and not re.search(r"\b(?:top|bottom|first|last|limit|only\s+\d+|single|one)\b", request, re.I)):
        return spec
    merged = dict(spec)
    if prior_spec.get("entity"):
        # A filter-only refinement names the filter table; the prior result entity owns the carried measures.
        merged["entity"] = prior_spec["entity"]
    for key in ("measures", "group_by", "having", "inclusion_policy", "tie_policy", "order_by", "limit"):
        if filter_only and key in prior_spec or not merged.get(key) and prior_spec.get(key) not in (None, "", []):
            merged[key] = prior_spec[key]
    if filter_only:
        filters = list(prior_spec.get('filters') or [])
        seen_filters = set(_effective_filters({'filters': filters}))
        for item in spec.get('filters') or []:
            if not set(_effective_filters({'filters': [item]})) <= seen_filters:
                filters.append(item)
        merged['filters'] = filters
        merged['time_range'] = spec.get('time_range') or prior_spec.get('time_range')
    tables, seen = [], set()
    for table in [*(merged.get("tables_needed") or []), *(prior_spec.get("tables_needed") or [])]:
        if str(table).casefold() not in seen:
            seen.add(str(table).casefold())
            tables.append(table)
    merged["tables_needed"] = tables
    return merged


_SCHEMA_ABSENCE_RE = re.compile(
    r"\b(?:no\s+[^.]{0,40}\b(?:column|table|field|attribute|data|record|information|award\w*)\b|"
    r"not\s+(?:present|stored|recorded|tracked|available|found|in)\s+in\s+(?:the\s+)?(?:database|schema|table)|"
    r"does\s+not\s+(?:contain|store|have|include|track)|has\s+no\b|lacks?\b|absent\s+from|cannot\s+be\s+computed)\b",
    re.I,
)
_SUBJECTIVE_DEFINITION_RE = re.compile(
    r"^(?:definition|meaning|interpretation|criteria)\s+of\b|\bsubjective\b|\bambiguous\s+(?:term|metric)\b",
    re.I,
)
_ABSENCE_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "table", "column", "field",
    "schema", "database", "data", "record", "records", "stored", "present", "available",
    "exists", "exist", "missing", "lacks", "lack", "none", "computed", "cannot", "does",
}


def _classify_missing_gap(
    missing_facts: list[str],
    other_spec: dict | None,
    schema: dict | None,
) -> str:
    """Classify missing_facts as 'schema_absence' vs 'subjective_definition' via full catalog assessment."""
    return assess_missing_gap(missing_facts, other_spec, schema).classification


def _has_explicit_schema_absence(facts: list[str], schema: dict | None) -> bool:
    """Return True when missing_facts assert an absent domain field rather than expression derivation on an existing column."""
    return is_explicit_schema_absence(facts, schema)


def _should_abstain_single_reader_gap(miss_facts: list[str], missing_spec: dict, other_spec: dict, schema: dict | None) -> bool:
    """Abstain on single-reader schema gaps when the competing reader uses a proxy, unknown, or drops all filters."""
    explicit_absence = _has_explicit_schema_absence(miss_facts, schema)
    proxy_only = all(
        str(m.get("aggregate") or "").upper() in {"COUNT", "COUNT_DISTINCT", "NONE"}
        for m in (other_spec.get("measures") or [])
    )
    return (
        (_classify_missing_gap(miss_facts, other_spec, schema) == "schema_absence" and (
            (not other_spec.get("filters") and not other_spec.get("time_range") and not other_spec.get("having"))
            or bool(other_spec.get("unknowns"))
            or _uses_text_proxy(other_spec)
            or (explicit_absence and proxy_only)
        ))
        or (not missing_spec.get("measures") and not missing_spec.get("filters"))
        or _uses_text_proxy(other_spec)
    )


def reconcile_deterministic(interp_a: dict | None, interp_b: dict | None, schema: dict, glossary=None, *, group_keys=None, state=None) -> Reconciliation:
    """Resolve Reader A and Reader B deterministically with zero LLM calls whenever possible."""
    if not interp_a and not interp_b:
        return Reconciliation(decision="cannot_answer", missing_facts=["Neither reader produced a valid TaskSpec."])

    err_a = validate_spec_columns(interp_a, schema) if interp_a else ["missing"]
    err_b = validate_spec_columns(interp_b, schema) if interp_b else ["missing"]

    if not (err_a or err_b):
        interp_a, interp_b = align_pair_identity(
            interp_a, interp_b, grounding_text(state or {}), _table_keys(schema), table_name_forms,
        )
        if interp_a.get("filters") != interp_b.get("filters"):
            normalized = tuple(normalize_count_population(s) for s in (interp_a, interp_b))
            if not diff_specs(*normalized, schema, group_keys=group_keys):
                interp_a, interp_b = normalized
        interp_a, interp_b = (_matched_parent_group(interp_a, interp_b, schema, state),
                              _matched_parent_group(interp_b, interp_a, schema, state))

    if err_a and err_b:
        return Reconciliation(decision="cannot_answer", missing_facts=sorted(set(err_a + err_b))[:4])

    miss_a = [m for m in ((interp_a or {}).get("missing_facts") or []) if not is_spurious_gap_complaint([m], schema, grounding_text(state) if state else None)]
    miss_b = [m for m in ((interp_b or {}).get("missing_facts") or []) if not is_spurious_gap_complaint([m], schema, grounding_text(state) if state else None)]
    if miss_a and miss_b:
        req_text = grounding_text(state) if state else ""
        gap_a_obj = assess_missing_gap(miss_a, interp_b, schema, glossary=glossary, request=req_text)
        gap_b_obj = assess_missing_gap(miss_b, interp_a, schema, glossary=glossary, request=req_text)
        gap_a, gap_b = gap_a_obj.classification, gap_b_obj.classification
        diffs = diff_specs(interp_a, interp_b, schema, group_keys=group_keys) if (not err_a and not err_b) else []
        both_unknowns = list((interp_a or {}).get("unknowns") or []) + list((interp_b or {}).get("unknowns") or [])
        req_text = grounding_text(state) if state else ""
        req_tokens = set(re.findall(r"[a-z0-9]{3,}", req_text.casefold()))
        req_gap_confirmed = bool(
            req_tokens
            and ((set(gap_a_obj.absent_tokens) | set(gap_b_obj.absent_tokens)) & req_tokens)
        )
        if gap_a == "schema_absence" and gap_b == "schema_absence" and (
            both_unknowns
            or not diffs
            or not (interp_a.get("measures") and interp_b.get("measures"))
            or req_gap_confirmed
        ):
            return Reconciliation(decision="cannot_answer", missing_facts=list(dict.fromkeys(miss_a + miss_b))[:4])
        # Subjective/ambiguous definition (or two readers with distinct computable measures and no unknowns):
        # if each reader binds a distinct computable measure to real columns, ask the user which metric they mean.
        if (not err_a and not err_b and interp_a.get("measures") and interp_b.get("measures")):
            if diffs:
                missing = "; ".join(list(dict.fromkeys(miss_a + miss_b))[:2])
                return Reconciliation(
                    decision="ask_user",
                    differences=diffs[:8],
                    question=(f"Both readings are missing a fact ({missing}), but they suggest different "
                              "computable interpretations. Which one do you want?"),
                    options=[
                        (interp_a.get("restated_request") or f"Interpretation A ({diffs[0].reader_a})")[:160],
                        (interp_b.get("restated_request") or f"Interpretation B ({diffs[0].reader_b})")[:160],
                    ],
                )
        # If either reader also identified a subjective/ambiguous term with >=2 computable
        # options in `unknowns` (without a confirmed schema absence), clarify instead of abstaining.
        combined_unknowns = []
        for u in both_unknowns:
            options = _computable_options(u.get("options") or [])
            if len(options) >= 2:
                combined_unknowns.append({**u, "options": options})
        if combined_unknowns:
            first = combined_unknowns[0]
            return Reconciliation(
                decision="ask_user",
                question=f"How should I define '{first.get('term', 'this metric')}'?",
                options=list(first.get("options") or [])[:4],
            )
        return Reconciliation(decision="cannot_answer", missing_facts=list(dict.fromkeys(miss_a + miss_b))[:4])

    if err_a and not err_b:
        if miss_b:
            return Reconciliation(decision="cannot_answer", missing_facts=miss_b[:4])
        return Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(interp_b))
    if err_b and not err_a:
        if miss_a:
            return Reconciliation(decision="cannot_answer", missing_facts=miss_a[:4])
        return Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(interp_a))

    diffs = diff_specs(interp_a, interp_b, schema, group_keys=group_keys)
    if rich := _scalar_filter_choice(interp_a, interp_b, schema, glossary, diffs, state):
        if not rich.get("missing_facts"):
            return Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(rich))
    if miss_b and not miss_a:
        # Respect abstention if Reader B identified a schema absence (and Reader A used proxy/unknowns/unfiltered fallback)
        if _should_abstain_single_reader_gap(miss_b, interp_b, interp_a, schema):
            return Reconciliation(decision="cannot_answer", missing_facts=miss_b[:4])
        if not diffs:
            return Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(interp_a))
    if miss_a and not miss_b:
        if _should_abstain_single_reader_gap(miss_a, interp_a, interp_b, schema):
            return Reconciliation(decision="cannot_answer", missing_facts=miss_a[:4])
        if not diffs:
            return Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(interp_b))

    unknowns = list(interp_a.get("unknowns") or []) + list(interp_b.get("unknowns") or [])
    if unknowns and not (diffs or miss_a or miss_b) and glossary and state and all(
        _documented_membership(u, _effective_filters(interp_a), glossary, schema, state) for u in unknowns
    ):
        chosen = next((s for s in (interp_a, interp_b) if not s.get('unknowns')), None) or _preferred_spec(interp_a, interp_b, schema)
        return Reconciliation(decision='continue', final_spec=TaskSpec.model_validate({**chosen, 'unknowns': []}))
    if unknowns and not (diffs or miss_a or miss_b) and glossary and state:
        # Both readers already encode the same material measure, and a glossary
        # entry names the unknown term (term or alias) with exactly that formula:
        # the unknown is one reader's hesitation, not a genuine split.
        _req = grounding_text(state)
        _chosen = next((s for s in (interp_a, interp_b) if not s.get('unknowns')), None)
        if _chosen is not None:
            _mat = _material_measures(_chosen, schema)
            def _glossary_unknown_ok(u):
                _term = str(u.get('term') or '').strip().casefold()
                if not _term or not contains_value(normalized_text(_req), _term):
                    return False
                for _entry in glossary or []:
                    _terms = {str(_entry.get('term') or '').strip().casefold(),
                              *(str(a).strip().casefold() for a in (_entry.get('aliases') or []))}
                    if _term not in _terms or not _entry.get('formula'):
                        continue
                    if _measure_key({'aggregate': 'SUM', 'formula': _entry['formula']}, {}, schema) in _mat:
                        return True
                return False
            if all(_glossary_unknown_ok(u) for u in unknowns):
                return Reconciliation(decision='continue',
                                      final_spec=TaskSpec.model_validate({**_chosen, 'unknowns': []}))
    if unknowns and not (diffs or miss_a or miss_b):
        # Label-spelling hesitation already resolved identically by both
        # readers: diffs are empty, so both encode the same effective filters,
        # and the reader without unknowns grounds the shared literal as a
        # catalog_definition. Discharge only when that exact literal is one
        # of the unknown's options verbatim (case variants do not discharge).
        _chosen = next((s for s in (interp_a, interp_b) if not s.get('unknowns')), None)
        _hesitant = [s for s in (interp_a, interp_b) if s.get('unknowns')]
        if _chosen is not None and len(_hesitant) == 1:
            _shared = set(_effective_filters(_chosen)) & set(_effective_filters(_hesitant[0]))
            _catalog_values = {
                str(f.get('value') or '').strip()
                for f in (_chosen.get('filters') or [])
                if str(f.get('evidence_type') or '').casefold() == 'catalog_definition'
                and (str((f.get('column') or {}).get('table') or '').casefold(),
                     str((f.get('column') or {}).get('column') or '').casefold(),
                     str(f.get('operator') or '').casefold(),
                     str(f.get('value') or '').strip().casefold()) in _shared}
            if _catalog_values and all(
                    any(value in [str(o) for o in (u.get('options') or [])] for value in _catalog_values)
                    for u in unknowns):
                return Reconciliation(decision='continue',
                                      final_spec=TaskSpec.model_validate({**_chosen, 'unknowns': []}))
            # Metric/ranking hesitation already resolved identically by both readers (`diffs == []`):
            # if _chosen already binds an explicit order/measure column matching one of the unknown's options,
            # discharge the nervous unknown instead of asking an extra HITL turn.
            def _norm_tok(s: str) -> str:
                return re.sub(r"[^a-z0-9]", "", str(s or "").casefold())
            bound_cols: set[str] = set()
            for m in _chosen.get("measures") or []:
                mc = (m.get("column") or {}).get("column") if isinstance(m, dict) else None
                if mc and mc != "*":
                    bound_cols.add(_norm_tok(mc))
                if isinstance(m, dict) and m.get("name"):
                    bound_cols.add(_norm_tok(m["name"]))
            for o in _chosen.get("order_by") or []:
                otok = str(o or "").strip().rsplit(None, 1)[0]
                bound_cols.add(_norm_tok(otok.split(".")[-1]))
            bound_cols.discard("")
            if bound_cols and all(
                any(_norm_tok(opt) in bound_cols for opt in (u.get("options") or []))
                for u in unknowns
            ):
                return Reconciliation(decision="continue",
                                      final_spec=TaskSpec.model_validate({**_chosen, "unknowns": []}))
            # Also discharge a hesitant reader's single unknown when the user's request literally names
            # one bound measure phrase (e.g. "total spend") that uniquely matches one option.
            _req_norm_ws = " ".join(re.findall(r"[a-z0-9]+", (grounding_text(state) if state else "").casefold()))
            _explicit_phrases = {
                " ".join(re.findall(r"[a-z0-9]+", str(m.get("name") or "").casefold()))
                for m in (_chosen.get("measures") or [])
                if isinstance(m, dict) and m.get("name")
            }
            _explicit_phrases = {
                ph for ph in _explicit_phrases
                if len(ph.split()) >= 2 and re.search(rf"\b{re.escape(ph)}\b", _req_norm_ws)
            }
            if _explicit_phrases and all(
                len([
                    opt for opt in (u.get("options") or [])
                    if any(
                        re.search(rf"\b{re.escape(ph)}\b", " ".join(re.findall(r"[a-z0-9]+", str(opt or "").casefold())))
                        for ph in _explicit_phrases
                    )
                ]) == 1
                for u in unknowns
            ):
                return Reconciliation(decision="continue",
                                      final_spec=TaskSpec.model_validate({**_chosen, "unknowns": []}))
    req_text_low = (grounding_text(state) if state else "").casefold()
    _policy_terms = {
        "tiebreaker", "tiebreaking", "tiebreakingmethod", "tiebreak", "tiepolicy", "ties",
        "sorting", "ordering", "sortorder", "explaininterpretation", "interpretation", "outputformat", "format",
    }
    filtered_unknowns = []
    for unknown in unknowns:
        opts = _computable_options(unknown.get("options") or [])[:4]
        if len(opts) < 2:
            continue
        term_raw = str(unknown.get("term") or "").strip()
        term_norm = re.sub(r"[^a-z0-9]", "", term_raw.casefold())
        # Ignore hallucinated SQL mechanics (e.g. 'Tie-breaker', 'explain interpretation', 'Peak concurrency calculation method').
        if term_norm in _policy_terms and term_raw.casefold() not in req_text_low:
            continue
        if re.search(
            r"\b(?:calculation\s+method|algorithm|implementation\s+(?:method|approach|strategy)|sweep[\s-]+line|query\s+strategy)\b",
            f"{term_raw} {' '.join(opts)}",
            re.I,
        ) and term_raw.casefold() not in req_text_low:
            continue
        filtered_unknowns.append((unknown, opts))
    for unknown, opts in filtered_unknowns:
        return Reconciliation(
            decision="ask_user",
            question=f"How should I interpret '{unknown.get('term', 'this term')}'?",
            options=opts,
        )

    if not diffs:
        chosen = _preferred_spec(interp_a, interp_b, schema)
        if interp_a.get('requires_planning') or interp_b.get('requires_planning'):
            chosen = {**chosen, 'requires_planning': True}
        return Reconciliation(decision="continue", final_spec=TaskSpec.model_validate({**chosen, "unknowns": []}))

    def _clean_opt(txt: str, limit: int = 220) -> str:
        s = " ".join(str(txt or "").split())
        if len(s) <= limit:
            return s
        cut = s[:limit].rsplit(" ", 1)[0].rstrip(",;:")
        return (cut or s[:limit]) + "..."

    summary_a = interp_a.get("restated_request") or f"Interpretation A ({diffs[0].reader_a})"
    summary_b = interp_b.get("restated_request") or f"Interpretation B ({diffs[0].reader_b})"
    opt_a, opt_b = _clean_opt(summary_a), _clean_opt(summary_b)
    if opt_a.casefold() == opt_b.casefold():
        diff_field = diffs[0].field
        opt_a = f"{_clean_opt(summary_a, 150)} [{diff_field}: {diffs[0].reader_a[:40]}]"
        opt_b = f"{_clean_opt(summary_b, 150)} [{diff_field}: {diffs[0].reader_b[:40]}]"
    return Reconciliation(
        decision="ask_user",
        differences=diffs[:8],
        question=f"There are two valid ways to read this ({diffs[0].field}). Which one do you want?",
        options=[opt_a, opt_b],
    )


def _eligibility_tie_rescue(interp_a, interp_b, rec, request, schema, group_keys=None):
    """Resolve an all_ties/exact_limit split whose only other material differences
    are a reader-invented secondary ranking by the shared eligibility count.

    Both readers must already agree on the limit, the primary ranking key, the
    having threshold, and every other row-affecting slot (diff_specs has
    normalized those). The request must not mention ties: a stated tie-break
    or an explicit ties request stays a clarification. The surviving spec
    ranks by the agreed keys plus the canonical entity-key tail
    (_complete_rank_order), and the eligibility count stays in having only.
    """
    fields = {d.field for d in rec.differences or []}
    if not interp_a or not interp_b or "tie_policy" not in fields \
            or not fields <= {"tie_policy", "measures", "order_by"}:
        return None
    if interp_a.get("limit") is None or interp_a.get("limit") != interp_b.get("limit"):
        return None
    if _rank_request_guarded(request):
        return None
    if {_norm_tie_policy(interp_a), _norm_tie_policy(interp_b)} != {"all_ties", "exact_limit"}:
        return None
    elig_a = {k[:3] for k in _having_keys(interp_a, schema) if k[0] == "COUNT"}
    elig_b = {k[:3] for k in _having_keys(interp_b, schema) if k[0] == "COUNT"}
    if elig_a != elig_b or len(elig_a) != 1:
        return None

    def _elig_key(key):
        # _material_measures rewrites COUNT(*) to COUNT_ENTITY.
        return ("COUNT", key[1], key[2]) if key[0] == "COUNT_ENTITY" else key[:3]

    extra = {_elig_key(k) for k in
             set(_material_measures(interp_a, schema)) ^ set(_material_measures(interp_b, schema))}
    if not extra <= elig_a:
        return None
    oa = [_norm_order_item(o, interp_a, schema) for o in grounded_order_by(interp_a)]
    ob = [_norm_order_item(o, interp_b, schema) for o in grounded_order_by(interp_b)]
    if not oa or not ob or oa[0] != ob[0]:
        return None
    shared = 0
    while shared < min(len(oa), len(ob)) and oa[shared] == ob[shared]:
        shared += 1
    if any(not re.fullmatch(r"count\(\*\) (?:asc|desc)", item) for item in [*oa[shared:], *ob[shared:]]):
        return None
    preferred = interp_a if _norm_tie_policy(interp_a) != "all_ties" else interp_b
    measures = [m for m in preferred.get("measures") or []
                if _elig_key(_measure_key(m, preferred, schema)) not in elig_a]
    if not measures:
        return None
    rescued = {**preferred, "measures": measures,
               "order_by": grounded_order_by(preferred)[:shared]}
    entity = resolve_table_name(preferred.get("entity"), schema)
    identity = _identity_pairs(schema, entity, group_keys)
    if entity and identity:
        rescued["order_by"] = _complete_rank_order(rescued, request, schema, entity, sorted(identity))
    return rescued


def _explicit_single_winner(readers, unknown, request, schema):
    """Only a one-versus-all-ties question on an explicitly singular entity."""
    entity = resolve_table_name(readers[0].get("entity"), schema)
    term = " ".join(unknown.get("term", "").casefold().split())
    if (not entity or term not in {f"single {name}" for name in table_name_forms(entity)}
            or not re.search(rf"\bwhich\s+{re.escape(term)}\b", request, re.I)
            or _rank_request_guarded(request) or re.search(r"\b(?:jointly|each|per|then)\b", request, re.I)):
        return None
    directions = re.findall(r"\b(highest|lowest|largest|smallest|greatest)\b", request, re.I)
    if len(directions) != 1:
        return None
    direction = "asc" if directions[0].casefold() in {"lowest", "smallest"} else "desc"
    options = [o.strip().casefold() for o in unknown.get("options", [])]
    names = "|".join(map(re.escape, table_name_forms(entity) | {"winners", "rows"}))
    if (len(options) != 2 or not any(re.fullmatch(r"exact(?:ly)? (?:limit )?(?:1|one)(?: winner)?", o) for o in options)
            or not any(re.fullmatch(rf"(?:include )?all tied (?:{names})(?: for (?:rank|round|place) 1)?", o)
                       for o in options)):
        return None
    if any(s.get("limit") != 1 or _norm_tie_policy(s) != "exact_limit" or s.get("requires_planning")
           or s.get("confidence") != "high" or not s.get("having") or not s.get("order_by")
           or not _norm_order_item(s["order_by"][0], s, schema).endswith(" " + direction)
           or resolve_table_name(s.get("entity"), schema) != entity
           or any(a.get("changes_rows") for a in s.get("assumptions", [])) for s in readers):
        return None
    return next(s for s in readers if not s.get("unknowns"))


def _normalize_candidate_spec(spec: dict | None, schema: dict) -> dict | None:
    """Validate a candidate TaskSpec without ever erasing missing_facts or unknowns."""
    if not spec or spec.get("missing_facts") or spec.get("unknowns"):
        return None
    if validate_spec_columns(spec, schema):
        return None
    cleaned_filters = []
    for flt in spec.get("filters") or []:
        item = dict(flt)
        op = str(item.get("operator") or "").casefold()
        if op in {"is_null", "not_null"} and isinstance(item.get("value"), bool):
            item["value"] = ""
        cleaned_filters.append(item)
    normalized = {**spec, "filters": cleaned_filters}
    try:
        return TaskSpec.model_validate(normalized).model_dump()
    except Exception:
        return None


_TIE_UNKNOWN_TERM_RE = re.compile(
    r"^tie(?:s|d|[- ]?break(?:ing|er|ers)?|[- ]?polic(?:y|ies))?"
    r"(?:\s+(?:for|at|on|in|handling|policy|policies|rule|rules|behavior|resolution)\b.*"
    r"|\s+[\w-]+(?:\s+[\w-]+){0,3}\s+(?:handling|policy|policies|rule|rules|behavior|resolution|break(?:ing|er|ers)?)\b.*)?$",
    re.I,
)
_SINGLE_ENTITY_TERM_RE = re.compile(r"^single\s+\w+$", re.I)
_TIE_UNKNOWN_OPT_RE = re.compile(r"\b(?:tie|ties|tied)\b", re.I)
_TIE_LIMIT_OPT_RE = re.compile(r"\b(?:exact|limit|single|one|arbitrar\w*|id|asc|desc|first)\b", re.I)
_UNRANKED_TIE_WORDING_RE = re.compile(
    r"\b(?:tie|ties|tied|equal(?:ly)?|highest|most|top|lowest|least|best|worst|winners?|heaviest|lightest|largest|smallest|greatest|rank|ranking|ranked)\b",
    re.I,
)
_QUALIFIER_NUM_WORDS = {
    0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
    6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
    11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen",
    16: "sixteen", 17: "seventeen", 18: "eighteen", 19: "nineteen", 20: "twenty",
}


def _is_tie_policy_unknown(unknown: dict | None, *, allow_single: bool = True) -> bool:
    """Return True when an unknown asks solely whether to keep or break ranking ties."""
    if not isinstance(unknown, dict):
        return False
    term = " ".join(str(unknown.get("term") or "").split())
    options = [o.strip() for o in _computable_options(unknown.get("options") or []) if o.strip()]
    term_ok = bool(_TIE_UNKNOWN_TERM_RE.match(term)) or (allow_single and bool(_SINGLE_ENTITY_TERM_RE.match(term)))
    return bool(
        len(options) == 2
        and term_ok
        and any(_TIE_UNKNOWN_OPT_RE.search(o) for o in options)
        and any(_TIE_LIMIT_OPT_RE.search(o) for o in options)
    )


def _desc_count_ranking_inclusion_equivalent(a: dict, b: dict, request: str, schema: dict | None) -> bool:
    """Return True when matched_only vs include_unmatched cannot change a descending count top-N ranking.

    For any non-empty relation, unmatched entities carry count 0 and sort strictly after every
    matched entity under ORDER BY <count> DESC LIMIT k (k >= 1), unless the user or a HAVING
    clause explicitly asks for zero/unmatched rows.
    """
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False
    if {str(a.get("inclusion_policy") or "matched_only").strip().casefold(),
        str(b.get("inclusion_policy") or "matched_only").strip().casefold()} != {"matched_only", "include_unmatched"}:
        return False
    if requests_include_unmatched(request or "") or re.search(
        r"\b(?:zero|no\s+matching|never|without|missing|unmatched)\b", request or "", re.I
    ):
        return False
    lim_a, lim_b = a.get("limit"), b.get("limit")
    if not (isinstance(lim_a, int) and not isinstance(lim_a, bool) and lim_a >= 1 and lim_a == lim_b):
        return False
    ent_a, ent_b = _norm_entity(a.get("entity"), schema), _norm_entity(b.get("entity"), schema)
    if not ent_a or ent_a != ent_b:
        return False
    a_matched = {**a, "inclusion_policy": "matched_only"}
    b_matched = {**b, "inclusion_policy": "matched_only"}
    ma, mb = _material_measures(a_matched, schema), _material_measures(b_matched, schema)
    if not ma or ma != mb or not all(m[0] in {"COUNT", "COUNT_ENTITY", "COUNT_DISTINCT"} for m in ma):
        return False
    # Reject any HAVING predicate that could admit zero-count unmatched rows.
    for s in (a, b):
        for h in (s.get("having") or []):
            op = str((h or {}).get("operator") or "").strip()
            val = (h or {}).get("threshold")
            if val is None:
                val = (h or {}).get("value")
            if op in {"=", "<=", "<", "between", "BETWEEN"}:
                try:
                    if float(val) <= 0:
                        return False
                except (TypeError, ValueError):
                    return False
    # Under matched_only normalization, both readers must share identical DESC ordering.
    ob_a = [_norm_order_item(item, a_matched, schema) for item in (a.get("order_by") or [])]
    ob_b = [_norm_order_item(item, b_matched, schema) for item in (b.get("order_by") or [])]
    if not ob_a or ob_a != ob_b or not ob_a[0].endswith(" desc"):
        return False
    return True


def _has_unranked_spurious_all_ties(spec_dict: dict | None, request: str) -> bool:
    """Return True when a plain unranked query mistakenly carries tie_policy='all_ties'."""
    if not isinstance(spec_dict, dict):
        return False
    if _norm_tie_policy(spec_dict) != "all_ties":
        return False
    if spec_dict.get("limit") is not None or (spec_dict.get("order_by") or []):
        return False
    text = request or ""
    return not (TIED_RESULTS.search(text) or _UNRANKED_TIE_WORDING_RE.search(text))


def _canonical_col_name(table: str, col: str, schema: dict) -> str:
    meta = schema.get(table) or {}
    want = str(col or "").strip().casefold()
    for cdef in meta.get("columns") or []:
        cname = str(cdef.get("name") or "")
        if cname.casefold() == want:
            return cname
    return str(col or "").strip()


def _missing_superlative_order_rescue(
    interp_a: dict,
    interp_b: dict,
    rec: Reconciliation,
    grounded_diffs: list,
    request: str,
    schema: dict,
    group_keys: dict,
) -> dict | None:
    """When one reader leaves order_by empty on a single-metric limit-1 superlative query, accept the ordered reader."""
    if rec.decision != "ask_user" or {d.field for d in grounded_diffs} != {"order_by"}:
        return None
    if (interp_a.get("unknowns") or interp_b.get("unknowns")
            or interp_a.get("missing_facts") or interp_b.get("missing_facts")):
        return None
    if any(s.get("requires_planning") or _norm_tie_policy(s) != "exact_limit" or s.get("limit") != 1 for s in (interp_a, interp_b)):
        return None
    req = request or ""
    if _rank_request_guarded(req) or re.search(r"\b(?:tie|ties|tied|then)\b", req, re.I):
        return None
    dirs = re.findall(r"\b(highest|most|largest|greatest|lowest|least|smallest)\b", req, re.I)
    if len(dirs) != 1:
        return None
    want_dir = "asc" if dirs[0].casefold() in {"lowest", "least", "smallest"} else "desc"
    ma, mb = _material_measures(interp_a, schema), _material_measures(interp_b, schema)
    if not ma or ma != mb or len(ma) != 1:
        return None
    oa = [_norm_order_item(o, interp_a, schema) for o in grounded_order_by(interp_a)]
    ob = [_norm_order_item(o, interp_b, schema) for o in grounded_order_by(interp_b)]
    if oa and ob:
        return None
    ordered, ordered_norm = (interp_a, oa) if oa and not ob else ((interp_b, ob) if ob and not oa else (None, []))
    if not ordered or not ordered_norm or len(ordered_norm) > 2:
        return None
    agg_prefix = f"{str(ma[0][0] or '').casefold()}("
    if not ordered_norm[0].endswith(" " + want_dir) or (agg_prefix != "(" and not ordered_norm[0].startswith(agg_prefix)):
        return None
    entity = resolve_table_name(ordered.get("entity"), schema)
    if len(ordered_norm) == 2:
        pk_cols = {f"{col.casefold()} asc" for _, col in _identity_pairs(schema, entity, group_keys)}
        if ordered_norm[1] not in pk_cols:
            return None
    return ordered


def _redundant_matched_having_rescue(
    interp_a: dict,
    interp_b: dict,
    rec: Reconciliation,
    grounded_diffs: list,
    schema: dict,
) -> dict | None:
    """Under matched_only INNER JOIN, HAVING COUNT(child.*) >= 1 is implied by joining child to entity."""
    if rec.decision != "ask_user" or {d.field for d in grounded_diffs} != {"having"}:
        return None
    if (interp_a.get("unknowns") or interp_b.get("unknowns")
            or interp_a.get("missing_facts") or interp_b.get("missing_facts")):
        return None
    if any(str(s.get("inclusion_policy") or "matched_only").casefold() != "matched_only" for s in (interp_a, interp_b)):
        return None
    ent = resolve_table_name(interp_a.get("entity"), schema)
    if not ent or ent != resolve_table_name(interp_b.get("entity"), schema):
        return None

    def _hkeys(spec: dict) -> set[tuple[str, str, str, str, float]]:
        out: set[tuple[str, str, str, str, float]] = set()
        for h in spec.get("having") or []:
            col = h.get("column") or {}
            t = resolve_table_name(col.get("table"), schema) or str(col.get("table") or "").casefold()
            c = str(col.get("column") or "*").casefold()
            agg = str(h.get("aggregate") or "").upper()
            op = str(h.get("operator") or "")
            try:
                thr = float(h.get("threshold"))
            except (TypeError, ValueError):
                return set()
            out.add((agg, t, c, op, thr))
        return out

    ha, hb = _hkeys(interp_a), _hkeys(interp_b)
    if ha < hb:
        slim, full, extra = interp_a, interp_b, hb - ha
    elif hb < ha:
        slim, full, extra = interp_b, interp_a, ha - hb
    else:
        return None
    tables_both = {resolve_table_name(t, schema) for t in (slim.get("tables_needed") or [])}
    if not tables_both or not all(
        agg == "COUNT" and op == ">=" and thr == 1.0 and tbl != ent and tbl in tables_both and col in {"*", *(
            c["name"].casefold() for c in (schema.get(tbl, {}).get("columns") or []) if c.get("not_null") or c.get("pk")
        )}
        for agg, tbl, col, op, thr in extra
    ):
        return None
    return slim


def _cross_join_unaggregated_rescue(
    interp_a: dict,
    interp_b: dict,
    rec: Reconciliation,
    grounded_diffs: list,
    request: str,
    schema: dict,
) -> dict | None:
    """When user explicitly asks for CROSS JOIN pairs without aggregation, accept group_by=[] over synthetic grouping."""
    from agent.join_support import detect_join_directives

    if rec.decision != "ask_user" or {d.field for d in grounded_diffs} != {"group_by"}:
        return None
    if (interp_a.get("unknowns") or interp_b.get("unknowns")
            or interp_a.get("missing_facts") or interp_b.get("missing_facts")):
        return None
    if not detect_join_directives(request or "")["cross"] or re.search(r"\b(?:distinct|unique)\b", request or "", re.I):
        return None
    if _material_measures(interp_a, schema) or _material_measures(interp_b, schema):
        return None
    ga, gb = list(interp_a.get("group_by") or []), list(interp_b.get("group_by") or [])
    if not ga and gb:
        return interp_a
    if not gb and ga:
        return interp_b
    return None


def _unmatched_conditional_filter_rescue(
    interp_a: dict,
    interp_b: dict,
    rec: Reconciliation,
    grounded_diffs: list,
    schema: dict,
) -> dict | None:
    """Under include_unmatched, SUM(CASE WHEN child.col = lit THEN child.val ELSE 0 END) equals flat SUM + child filter."""
    if rec.decision != "ask_user" or not ({d.field for d in grounded_diffs} <= {"filters", "measures"}):
        return None
    if (interp_a.get("unknowns") or interp_b.get("unknowns")
            or interp_a.get("missing_facts") or interp_b.get("missing_facts")):
        return None
    if any(str(s.get("inclusion_policy") or "").casefold() != "include_unmatched" for s in (interp_a, interp_b)):
        return None
    ent = resolve_table_name(interp_a.get("entity"), schema)
    if not ent or ent != resolve_table_name(interp_b.get("entity"), schema):
        return None
    ent_cf = ent.casefold()

    def _extract_conditional(cond_spec: dict, flat_spec: dict) -> dict | None:
        extra_filters: list[dict] = []
        flat_measures: list[dict] = []
        saw_case = False
        for m in cond_spec.get("measures") or []:
            formula = (m.get("formula") or "").strip()
            if not formula:
                flat_measures.append(m)
                continue
            try:
                node = parse_one(formula, read="sqlite")
            except SqlglotError:
                return None
            if isinstance(node, exp.Coalesce):
                rest = node.args.get("expressions") or []
                if len(rest) != 1 or not isinstance(rest[0], exp.Literal) or rest[0].name != "0":
                    flat_measures.append(m)
                    continue
                node = node.this.unnest() if node.this else None
            if not isinstance(node, exp.Sum) or not node.this:
                flat_measures.append(m)
                continue
            arg = node.this.unnest()
            if not isinstance(arg, exp.Case) or arg.this is not None:
                flat_measures.append(m)
                continue
            ifs = arg.args.get("ifs") or []
            default = arg.args.get("default")
            if len(ifs) != 1 or (
                default is not None
                and not isinstance(default.unnest(), exp.Null)
                and not (isinstance(default.unnest(), exp.Literal) and default.unnest().name == "0")
            ):
                flat_measures.append(m)
                continue
            cond = ifs[0].args.get("this")
            true_expr = ifs[0].args.get("true")
            if not isinstance(cond, (exp.EQ, exp.NEQ)) or true_expr is None:
                flat_measures.append(m)
                continue
            col_node, lit_node = cond.this.unnest(), cond.expression.unnest()
            if isinstance(lit_node, exp.Literal) and isinstance(col_node, exp.Column):
                pass
            elif isinstance(col_node, exp.Literal) and isinstance(lit_node, exp.Column):
                col_node, lit_node = lit_node, col_node
            else:
                flat_measures.append(m)
                continue
            if not (lit_node.is_string or lit_node.is_number) or not col_node.table or col_node.table.casefold() == ent_cf:
                flat_measures.append(m)
                continue
            t_col = true_expr.unnest()
            if not isinstance(t_col, exp.Column) or not t_col.table:
                flat_measures.append(m)
                continue
            op = "=" if isinstance(cond, exp.EQ) else "!="
            saw_case = True
            extra_filters.append({
                "column": {"table": col_node.table, "column": col_node.name},
                "operator": op,
                "value": str(lit_node.name),
                "origin": "user_words",
            })
            flat_measures.append({
                "name": m.get("name") or t_col.name,
                "aggregate": "SUM",
                "column": {"table": t_col.table, "column": t_col.name},
                "formula": "",
            })
        if not saw_case:
            return None
        probe = {
            **cond_spec,
            "filters": [*(cond_spec.get("filters") or []), *extra_filters],
            "measures": flat_measures,
        }
        if (_effective_filters(probe) == _effective_filters(flat_spec)
                and _material_measures(probe, schema) == _material_measures(flat_spec, schema)):
            return cond_spec
        return None

    return _extract_conditional(interp_a, interp_b) or _extract_conditional(interp_b, interp_a)


def _numeric_qualifier_filter_rescue(
    interp_a: dict,
    interp_b: dict,
    rec: Reconciliation,
    grounded_diffs: list,
    request: str,
    schema: dict,
) -> dict | None:
    """Resolve one-sided dropped equality filter when an explicit hyphenated numeric qualifier appears in the request."""
    if rec.decision != "ask_user" or {d.field for d in grounded_diffs} != {"filters"}:
        return None
    if (interp_a.get("unknowns") or interp_b.get("unknowns")
            or interp_a.get("missing_facts") or interp_b.get("missing_facts")):
        return None

    def _flt_sig(spec: dict) -> set[tuple[str, str, str, str]]:
        out: set[tuple[str, str, str, str]] = set()
        for flt in spec.get("filters") or []:
            col_ref = flt.get("column")
            if isinstance(col_ref, dict):
                raw_tbl = flt.get("table") or col_ref.get("table") or ""
                raw_col = col_ref.get("column") or ""
            else:
                raw_tbl = flt.get("table") or ""
                raw_col = col_ref or ""
            tbl = resolve_table_name(raw_tbl, schema) or str(raw_tbl).strip().casefold()
            col = _canonical_col_name(tbl, str(raw_col), schema)
            op_raw = str(flt.get("operator") or "=").strip().casefold()
            op = "=" if op_raw in {"=", "==", "eq"} else op_raw
            if op in {"is_not_null", "not_null"}:
                continue
            val = flt.get("value")
            if isinstance(val, bool):
                val_s = str(val).lower()
            elif isinstance(val, (int, float)):
                val_s = str(int(val)) if float(val).is_integer() else str(val)
            else:
                val_s = str(val or "").strip().strip("'\"")
                if re.fullmatch(r"\d+\.0+", val_s):
                    val_s = val_s.split(".", 1)[0]
            out.add((tbl, col, op, val_s))
        return out

    fa = _flt_sig(interp_a)
    fb = _flt_sig(interp_b)
    if fb < fa:
        rich, poor, extra = interp_a, interp_b, fa - fb
        rich_set, poor_set = fa, fb
    elif fa < fb:
        rich, poor, extra = interp_b, interp_a, fb - fa
        rich_set, poor_set = fb, fa
    else:
        return None
    if len(extra) != 1 or not rich_set > poor_set:
        return None

    tbl, col, op, val_s = next(iter(extra))
    if op != "=" or tbl not in schema or not re.fullmatch(r"\d+", val_s):
        return None
    num_val = int(val_s)
    if num_val > 100:
        return None
    if any(ft == tbl and fc == col for ft, fc, _, _ in poor_set):
        return None

    num_alts = [re.escape(val_s)]
    if num_val in _QUALIFIER_NUM_WORDS:
        num_alts.append(_QUALIFIER_NUM_WORDS[num_val])
    num_pat = f"(?:{'|'.join(num_alts)})"
    all_num_pat = "(?:" + "|".join([r"\d+", *sorted(_QUALIFIER_NUM_WORDS.values())]) + ")"

    col_low = col.casefold()
    stems = {s.casefold() for s in table_name_forms(tbl) if len(s) >= 3}
    stems.add(col_low)
    if len(col_low) > 4 and col_low.endswith("s"):
        stems.add(col_low[:-1])
    if len(col_low) >= 5:
        stems.add(col_low[:4])
    target_pat = "(?:" + "|".join(re.escape(s) for s in sorted(stems)) + r")\w*"

    req = request or ""
    if re.search(rf"\b(?:or|to|and|between)\s+{num_pat}\s*-|\b{num_pat}\s*(?:-|to|or)\s*{all_num_pat}\s+(?:star\w*|tier\w*|level\w*|{target_pat})\b", req, re.I):
        return None
    hyphen_match = re.search(rf"\b{num_pat}\s*-\s*[a-z]+\s+{target_pat}\b", req, re.I)
    direct_attr = re.search(rf"\b{target_pat}\s*(?:-|of|is|=|:)\s*{num_pat}\b|\b{num_pat}\s*-\s*{target_pat}\b", req, re.I)
    if not (hyphen_match or direct_attr):
        return None
    poor_restated = str(poor.get("restated_request") or "")
    if not re.search(rf"\b{num_pat}\s*-|\b{target_pat}\s*(?:-|of|is|=|:|\s)\s*{num_pat}\b", poor_restated, re.I):
        return None
    return rich


def _is_peer_order_unique(
    interp_a: dict | None,
    interp_b: dict | None,
    ent_name: str | None,
    group_keys: dict,
) -> bool:
    """Prove uniqueness ONLY when the actual primary peer-order key covers the full entity PK at result grain.

    Secondary display tie-breaker keys (order_by[1:]) and aggregate measures (e.g. SUM/COUNT)
    are NEVER treated as unique peer keys!
    """
    from agent.contracts.bindings import _parse_order_entry

    if not ent_name:
        return False
    ent_l = ent_name.casefold()
    pk_cols = {str(c).casefold() for c in (group_keys.get(ent_l) or ())}
    if not pk_cols:
        return False
    readers = [s for s in (interp_a, interp_b) if isinstance(s, dict)]
    if not readers:
        return False
    for spec in readers:
        if spec.get("limit") is None:
            return False
        ord_list = spec.get("order_by") or []
        if not ord_list:
            return False
        measure_names = {
            str(m.get("name") or "").strip().casefold()
            for m in (spec.get("measures") or ())
            if isinstance(m, dict) and m.get("name")
        }
        g_cols = {
            str(g.get("column") or "").casefold()
            for g in (spec.get("group_by") or ())
            if isinstance(g, dict) and str(g.get("table") or "").casefold() == ent_l
        }
        if not (pk_cols <= g_cols):
            return False
        key0, _ = _parse_order_entry(ord_list[0])
        k_low = key0.strip().casefold()
        if not k_low or "(" in k_low or k_low in measure_names:
            return False
        if "." in k_low:
            tbl0, col0 = k_low.split(".", 1)
            if tbl0 != ent_l:
                return False
        else:
            col0 = k_low
        # Leading peer-order key itself must cover the complete PK (composite PK cannot be covered by 1 column!)
        if pk_cols != {col0}:
            return False
    return True


def _run_v4_shadow_and_trace(
    state: dict,
    raw_a: dict | None,
    raw_b: dict | None,
    interp_a: dict | None,
    interp_b: dict | None,
    legacy_rec: Reconciliation,
    schema: dict,
    glossary: Any,
    request: str,
    group_keys: dict,
    *,
    final_action: str,
    final_reason: str | None = None,
    contract: dict | None = None,
    bridged_plan: list[dict] | None = None,
    bridged_sql: str | None = None,
) -> dict:
    """Pure side-effect-free v4 shadow comparison + versioned replayable decision trace events.

    Keeps authoritative legacy reconcile decisions separate from v4 shadow comparisons,
    and records plan_check / sql_proof events using shared versioned input schemas.
    """
    from copy import deepcopy
    from agent.contracts.bindings import GroundingFacts, bind_candidate, intent_mode, intent_mode_status
    from agent.contracts.equivalence import compare, requests_full_population
    from agent.decision_trace import (
        PlanCheckInputV1,
        ReconcileInputV1,
        ShadowReconcileInputV1,
        SqlProofInputV1,
        append_event,
        trace_mode,
    )

    imode = intent_mode()
    tmode = trace_mode()
    if imode == "legacy" and tmode == "off":
        return {}

    upd: dict = {}
    legacy_action = (
        "continue" if legacy_rec.decision == "continue"
        else ("clarify" if legacy_rec.decision == "ask_user" else "abstain")
    )
    legacy_rules = [
        {"id": f"legacy.diff.{d.field}", "path": f"/{d.field}", "verdict": "conflict"}
        for d in (legacy_rec.differences or ())
    ]
    legacy_diff_paths = [f"/{d.field}" for d in (legacy_rec.differences or ())]

    # 1. Capture authoritative legacy reconcile event FIRST (distinct from shadow!)
    cur_state = dict(state)
    if tmode != "off":
        rec_input = None
        if tmode == "private":
            rec_input = ReconcileInputV1(
                reader_a=deepcopy(interp_a),
                reader_b=deepcopy(interp_b),
                db_schema=deepcopy(schema or {}),
                glossary=deepcopy(list(glossary or ())),
                group_keys={k: sorted(str(x) for x in v) for k, v in (group_keys or {}).items()},
                request=str(request or ""),
                intent=str(state.get("intent") or "data_question"),
                backend=str(state.get("backend") or "sqlite"),
                target_db=state.get("target_db"),
                source_fingerprint=state.get("source_fingerprint"),
                prior_run=deepcopy(state.get("prior_run")),
                clarifications=list(state.get("clarifications") or ()),
                required_outputs=list(state.get("required_outputs") or ()),
                resolved_filters=deepcopy(list(state.get("resolved_filters") or ())),
                subrequest_results=deepcopy(list(state.get("subrequest_results") or ())),
                clarify_rounds=int(state.get("clarify_rounds") or 0),
                new_flow=bool(config.NEW_FLOW),
            ).model_dump(mode="python")
        ev_rec = append_event(
            cur_state,
            "reconcile",
            action=legacy_action,
            kind="decision",
            reason=final_reason,
            rules=legacy_rules,
            diff_paths=legacy_diff_paths,
            inputs=rec_input,
            outputs={"legacy_decision": legacy_rec.decision, "action": legacy_action} if tmode == "private" else None,
        )
        if ev_rec:
            upd.update(ev_rec)
            cur_state.update(ev_rec)

    # 2. Pure observational IntentIR v4 shadow comparison (separate event & schema!)
    if imode in {"shadow", "enforce"}:
        try:
            ca = bind_candidate(deepcopy(interp_a), role="A") if interp_a else None
            cb = bind_candidate(deepcopy(interp_b), role="B") if interp_b else None
            ent_name = resolve_table_name((interp_a or interp_b or {}).get("entity"), schema) if (interp_a or interp_b) else None
            ent_forms = table_name_forms(ent_name) if ent_name else set()
            req_full = bool(ent_forms and requests_full_population(request, ent_forms))
            has_part_sel = bool(re.search(
                r"\b(?:per|each|every)\b.*\b(?:top|bottom|first|last|highest|lowest|best|worst|\d+)\b",
                str(request or ""),
                re.I,
            ))
            approved_maps: dict[str, dict[str, str]] = {}
            for entry in glossary or ():
                if isinstance(entry, dict) and entry.get("column") and isinstance(entry.get("value_map"), dict):
                    col_k = str(entry["column"]).casefold()
                    approved_maps[col_k] = {str(k).casefold(): str(v) for k, v in entry["value_map"].items()}
            peer_unique = (not has_part_sel) and _is_peer_order_unique(interp_a, interp_b, ent_name, group_keys)
            schema_cols = frozenset(
                f"{t.casefold()}.{str(c.get('name') or '').casefold()}"
                for t, meta in (schema or {}).items()
                if isinstance(meta, dict) and meta.get("kind") != "index"
                for c in (meta.get("columns") or ())
                if isinstance(c, dict) and c.get("name")
            )
            facts = GroundingFacts(
                request_full_population=req_full,
                has_partition_selection=has_part_sel,
                peer_key_unique=peer_unique,
                approved_value_mappings=approved_maps,
                schema_columns=schema_cols,
            )
            cmp_res = compare(ca, cb, facts)
            v4_action = cmp_res.action
            v4_trace_action = "clarify" if v4_action == "clarify" else ("abstain" if v4_action == "abstain" else "continue")
            diverged = (
                (legacy_action == "continue" and v4_action not in {"agree", "resolve"})
                or (legacy_action == "clarify" and v4_action != "clarify")
                or (legacy_action == "abstain" and v4_action != "abstain")
            )
            shadow_diff_paths = [d.path for d in cmp_res.diffs]
            shadow_rules = [{"id": r["id"], "path": r["path"], "verdict": r["verdict"]} for r in cmp_res.rules]
            for d in cmp_res.diffs:
                shadow_rules.append({"id": d.rule_id, "path": d.path, "verdict": "conflict"})
            shadow_summary = {
                "intent_mode": intent_mode_status(),
                "old_action": "done" if legacy_action == "continue" else legacy_action,
                "new_action": v4_action,
                "diverged": diverged,
                "changed_fields": shadow_diff_paths,
                "rule_ids": sorted({r["id"] for r in shadow_rules}),
                "first_divergent_boundary": "reconcile_v4_shadow" if diverged else None,
            }
            logging.getLogger(__name__).info("intent_v4_shadow %s", json.dumps(shadow_summary, sort_keys=True))
            if tmode != "off":
                sh_input = None
                if tmode == "private":
                    sh_input = ShadowReconcileInputV1(
                        reader_a=deepcopy(interp_a),
                        reader_b=deepcopy(interp_b),
                        facts=facts.model_dump(mode="json"),
                    ).model_dump(mode="python")
                ev_sh = append_event(
                    cur_state,
                    "reconcile_v4_shadow",
                    action=v4_trace_action,
                    kind="decision",
                    reason=cmp_res.diffs[0].rule_id if cmp_res.diffs else None,
                    rules=shadow_rules,
                    diff_paths=shadow_diff_paths,
                    inputs=sh_input,
                    outputs={"v4_action": v4_action, "diverged": diverged} if tmode == "private" else None,
                )
                if ev_sh:
                    upd.update(ev_sh)
                    cur_state.update(ev_sh)
        except Exception as exc:
            shadow_summary = {"intent_mode": intent_mode_status(), "error": type(exc).__name__}
            logging.getLogger(__name__).info("intent_v4_shadow %s", json.dumps(shadow_summary, sort_keys=True))

    # 3. Record post-bridge plan_check and grouped sql_proof decision events
    if tmode != "off" and contract and bridged_plan:
        pc_input = None
        if tmode == "private":
            pc_input = PlanCheckInputV1(
                contract=deepcopy(contract),
                plan=deepcopy(bridged_plan),
                db_schema=deepcopy(schema or {}),
                require_entity=False,
                backend=str(state.get("backend") or "sqlite"),
                target_db=state.get("target_db"),
                source_fingerprint=state.get("source_fingerprint"),
            ).model_dump(mode="python")
        ev_pc = append_event(
            cur_state,
            "plan_check",
            action="validated",
            kind="decision",
            rules=[{"id": "contract.plan.v1", "path": "/plan", "verdict": "proved"}],
            inputs=pc_input,
        )
        if ev_pc:
            upd.update(ev_pc)
            cur_state.update(ev_pc)

        step0 = bridged_plan[0] if isinstance(bridged_plan[0], dict) else {}
        if (
            bridged_sql
            and step0.get("group_by")
            and step0.get("having")
            and not step0.get("required_joins")
            and not step0.get("metric_relationships")
            and step0.get("target_entity")
        ):
            sp_input = None
            if tmode == "private":
                ent0 = str(step0["target_entity"])
                sp_input = SqlProofInputV1(
                    proof_kind="grouped_threshold",
                    sql=str(bridged_sql),
                    dialect=str(state.get("backend") or "sqlite"),
                    db_schema=deepcopy(schema or {}),
                    target_db=state.get("target_db"),
                    source_fingerprint=state.get("source_fingerprint"),
                    required_group_count=len(step0.get("group_by") or ()),
                    expected_source=ent0,
                    expected_groups=[[str(g["table"]), str(g["column"])] for g in (step0.get("group_by") or ())],
                    expected_predicates=deepcopy(list(step0.get("predicates") or ())),
                    expected_aggregates=deepcopy(list(step0.get("aggregates") or ())),
                    expected_having=deepcopy(list(step0.get("having") or ())),
                    expected_result_distinct=(step0.get("result_distinct") == "distinct"),
                ).model_dump(mode="python")
            ev_sp = append_event(
                cur_state,
                "sql_proof",
                action="validated",
                kind="decision",
                sql_phase="validated",
                sql=bridged_sql,
                rules=[{"id": "grain.group_threshold.v1", "path": "/sql", "verdict": "proved"}],
                inputs=sp_input,
            )
            if ev_sp:
                upd.update(ev_sp)
    return upd


def reconcile_node(state: dict) -> dict:
    """LangGraph node: reconcile dual-lens interpretations and route cleanly."""
    if state.get("status") == "failed":
        return {}
    interp_a = state.get("interp_a")
    interp_b = state.get("interp_b")
    _raw_a, _raw_b = interp_a, interp_b
    if not interp_a and not interp_b:
        # Graceful fallback to planner if both parallel readers timed out or failed.
        return {"spec": None}

    schema = state.get("live_schema") or state.get("schema") or {}
    request = grounding_text(state)
    glossary = load_glossary_entries(state.get('target_db'))
    patterns = catalog_year_patterns(request, glossary)
    minimums = list(requested_group_minimums(request, schema))
    group_keys = _table_keys(schema)
    target = state.get('target_db') if state.get('backend', 'sqlite') == 'sqlite' and not state.get('federated_dbs') else None
    interval = requested_date_interval(request, schema, target)
    amount = requested_positive_sum(request, _explicit_requirements(request, schema, None)[0]) if 'positive' in request.casefold() else None
    row_field = filtered_row_field(request, schema, requested_only_column(request, schema))

    def ground_reader(spec):
        if not spec:
            return None
        prior = state.get('prior_run') or {}
        carried = _carry_prior_refinement(
            spec,
            prior.get('spec'),
            filter_only=prior.get('filter_refinement', False),
            request=request,
        )
        if carried is not spec:
            try:
                spec = TaskSpec.model_validate(carried).model_dump()
            except ValueError:
                return None
        if _has_unranked_spurious_all_ties(spec, request):
            spec = {**spec, "tie_policy": "exact_limit"}
        filters = []
        for f in spec.get('filters') or []:
            # A single-bound between on the time_range column/start is a truncated
            # duplicate of the half-open time_range; its implied month bound would
            # silently narrow the requested period. Drop the duplicate only.
            _tr = spec.get('time_range') or {}
            _fcol = (f.get('column') or {})
            _fval = str(f.get('value') or '').strip()
            if (str(f.get('operator') or '').casefold() == 'between' and _tr.get('column')
                    and str(_fcol.get('table') or '').casefold() == str((_tr.get('column') or {}).get('table') or '').casefold()
                    and str(_fcol.get('column') or '').casefold() == str((_tr.get('column') or {}).get('column') or '').casefold()
                    and _fval == str(_tr.get('start') or '').strip()
                    and '|' not in _fval and not re.search(r'\s+and\s+', _fval, re.I)):
                continue
            # Only discard a generated year prefix when the request and the
            # reader independently bind the same full year on the same field.
            if (interval and state.get('backend', 'sqlite') == 'sqlite' and not state.get('federated_dbs')
                    and len(spec['filters']) == 1 and f.get('operator') == 'like'
                    and f.get('origin') == 'user_words' and f.get('evidence_type') == 'schema_fact'
                    and _fcol == _tr.get('column') and not patterns):
                table, column, start, end = interval
                if (_fcol == {'table': table, 'column': column} and (_tr.get('start'), _tr.get('end')) == (start, end)
                        and start.endswith('-01-01') and end == f'{int(start[:4]) + 1:04d}-01-01'
                        and f.get('value') == start[:4] + '%'
                        and not re.search(r'%|\b(?:like|prefix\w*|pattern\w*|wildcard\w*|contain\w*|(?:start|begin)\w*(?:\s|-)+with)\b',
                                          request, re.I)):
                    continue
            f = _recover_membership_literal(f, spec, request, glossary, schema, state)
            col = f['column']
            pattern = patterns.get((col['table'].casefold(), col['column'].casefold()))
            if (pattern and f.get('operator') == 'like' and f.get('value') == f'{pattern}%'
                    and not re.search(r'\b(?:contain\w*|substring|partial\w*|wildcard|pattern)\b', request, re.I)):
                f = {**f, 'value': pattern, 'operator': 'like', 'evidence_type': 'catalog_definition'}
            elif pattern and f.get('value') == pattern and f['operator'] in {'=', 'like'}:
                f = {**f, 'operator': 'like', 'evidence_type': 'catalog_definition'}
            filters.append(f)
        spec = {**spec, 'order_by': grounded_order_by(spec, request), 'filters': filters}
        spec = _ground_explicit_month(_ground_sum_sign(ground_spec_interval(spec, interval), amount, request, schema), request)
        # Reader-invented caps are not a meaning split: documented defaults say
        # display order ("lowest first") leaves limit unset unless a winner or
        # subset is separately requested, and _request_shape is the existing
        # grounded size extractor. A limit the request never states (and that
        # is not a limit-1 winner or a having cutoff) is dropped here, in the
        # grounding stage, so diff_specs never sees it. Request-stated sizes
        # (top/first/limit N) survive untouched and still diff.
        _ground_entity = resolve_table_name(spec.get('entity'), schema)
        _prior_lim_keep = ((state.get('prior_run') or {}).get('spec') or {}).get('limit')
        _keeps_prior_lim = bool(
            isinstance(_prior_lim_keep, int) and not isinstance(_prior_lim_keep, bool)
            and _prior_lim_keep >= 1 and spec.get('limit') == _prior_lim_keep
            and not re.search(r'\b(?:all|every|without\s+limit|no\s+limit)\b', request or '', re.I)
        )
        if (spec.get('limit') is not None and spec.get('limit') != 1 and not spec.get('having')
                and not _keeps_prior_lim
                and _ground_entity
                and _request_shape(request, schema, _ground_entity, table_name_forms(_ground_entity))[2] is None):
            spec = {**spec, 'limit': None}
        # Flat-listing encoding: grouping a single entity table by a set that
        # includes its complete key, with no material measure or having, is
        # the same rows as the NONE-measure projection encoding. Normalize
        # the grouped spelling away here (the row_field strip below is the
        # single-column special case); a group without the complete key, or
        # any aggregate/having, keeps its grain and still diffs.
        if _ground_entity and not spec.get('having') and not _material_measures(spec, schema):
            _groups_cf = {(str(g.get('table') or '').casefold(), str(g.get('column') or '').casefold())
                          for g in spec.get('group_by') or []}
            _identity_cf = {(t.casefold(), c.casefold()) for t, c in _identity_pairs(schema, _ground_entity, group_keys)}
            if _groups_cf and _identity_cf and _identity_cf <= _groups_cf and all(t == _ground_entity.casefold() for t, _ in _groups_cf):
                spec = {**spec, 'group_by': []}
        if row_field and not (spec.get('having') or spec.get('limit') or _material_measures(spec, schema)) and all(
            (g['table'], g['column']) == row_field for g in spec.get('group_by') or []
        ):
            spec = {**spec, 'group_by': []}
        if spec.get('inclusion_policy') == 'include_unmatched' and not requests_include_unmatched(request):
            entity = resolve_table_name(spec.get('entity'), schema)
            children = set(spec.get('tables_needed') or []) - {entity}
            if entity and len(children) == 1:
                child = next(iter(children))
                if child in schema and _requested_absence_link(request, schema, entity, child):
                    spec = {**spec, 'inclusion_policy': 'matched_only'}
        spec = _ground_calendar_grain(spec, request, schema)
        spec = _ground_entity_groups(spec, request, schema, state)
        spec = _bind_scalar_count(spec, request, schema, state)
        spec = _ground_predecessor_comparison(_ground_parent_key_owner(spec, schema), request, schema)
        spec = _ground_self_join_comparison(spec, schema)
        return _ground_grouped_rank(spec, request, schema, state, minimums, group_keys)

    interp_a, interp_b = ground_reader(interp_a), ground_reader(interp_b)
    if minimums:
        interp_a = _bind_explicit_minimums(interp_a, minimums, schema, request)
        interp_b = _bind_explicit_minimums(interp_b, minimums, schema, request)
        if not interp_a and not interp_b:
            return {'spec': None}
    rec = reconcile_deterministic(interp_a, interp_b, schema, glossary=glossary, group_keys=group_keys, state=state)
    if (rec.decision == 'ask_user' and state.get('intent', 'data_question') == 'data_question'
            and (grounded := _catalog_product_winner(interp_a, interp_b, request, schema, state))):
        rec = Reconciliation(decision='continue', final_spec=TaskSpec.model_validate(grounded))
    readers = [s for s in (interp_a, interp_b) if s]
    differences = {d.field for d in rec.differences}
    if state.get('intent', 'data_question') == 'data_question' and not any(s.get('unknowns') for s in readers):
        sum_status = stated_sum_status(request, schema)
        if (comparison := stated_group_sum_difference(request, schema, sum_status)) and not requests_include_unmatched(request):
            amount, allocation = comparison
            _, status, value = sum_status
            fact, entity = amount[0], allocation[0]
            if (differences <= {'group_by', 'having', 'measures', 'inclusion_policy', 'filters'}
                    and all(resolve_table_name(s.get('entity'), schema) == entity and not validate_spec_columns(s, schema)
                            and _reads_group_sum_difference(s, amount, allocation, status, value, schema) for s in readers)
                    and _resolve_joins(entity, {fact}, schema, state, child_to_parent=True)):
                status_key = tuple(part.casefold() for part in status)
                remaining = []
                for reader in readers:
                    filters = set(_effective_filters(reader))
                    filters.discard((*status_key, '=', value))
                    # An explicit named status implies exclusion of any different status the user asked to ignore.
                    remaining.append({item for item in filters if not (
                        item[:2] == status_key and item[2] == '!=' and item[3] != value
                        and re.search(rf'\b(?:ignore|exclude)\s+{re.escape(item[3])}\b', request, re.I)
                    )})
                if all(filters == remaining[0] for filters in remaining) \
                        and not _material_carrier_agreement(interp_a, interp_b):
                    return {'spec': None}
    # Strict-slot reconstruction only: a reader unknown may be discharged here solely when its
    # single computable option states every strict-overlap predicate derived from the request,
    # and any COUNT = 0 having is over '*' or a schema-proven non-null same-child column
    # (COUNT(nullable_column) = 0 does not prove absence). All other rescues keep the ban below.
    slot_filters_proven: set = set()
    slot_filters_stated: set = set()
    slot_unknowns_ok = False
    if (state.get('intent', 'data_question') == 'data_question' and rec.decision == 'ask_user'
            and len(readers) == 2 and not requests_include_unmatched(request)):
        _slot_entities = {resolve_table_name(s.get('entity'), schema) for s in readers}
        if len(_slot_entities) == 1 and None not in _slot_entities and (
                _slot := requested_slot_overlap(request, schema, next(iter(_slot_entities)))):
            _link, _slot_filters = _slot
            slot_filters_stated = {(t.casefold(), c.casefold(), op, str(v).casefold())
                                   for t, c, op, v in _slot_filters}
            _fact_table, _fact = _link['fact_table'], _link['fact_table'].casefold()
            _nonnull_cols = {c['name'].casefold() for c in schema.get(_fact_table, {}).get('columns', [])
                             if _column_not_null(schema, (_fact_table, c['name']))}
            _join_cols = {str(_link.get('fact_column') or '').casefold()}

            def _absence_having_ok(_reader):
                for _agg, _tbl, _col, _op, _thr in _having_keys(_reader, schema):
                    if not (_agg == 'COUNT' and _tbl == _fact and _op == '=' and _thr == 0):
                        return False
                    if _col == '*' or _col in _nonnull_cols or _col in _join_cols:
                        continue
                    if any((f.get('column') or {}).get('table', '').casefold() == _fact
                           and (f.get('column') or {}).get('column', '').casefold() == _col
                           and f.get('operator') == '=' for f in (_reader.get('filters') or [])):
                        continue
                    return False  # Nullable/unproven column: COUNT(col) = 0 is not absence.
                return True

            if all(_absence_having_ok(s) for s in readers):
                def _option_states_slot(_option):
                    _text = ' '.join(str(_option).casefold().split())
                    return all(f'{c} {op} {v}'.casefold() in _text
                               or f"{c} {op} '{v}'".casefold() in _text
                               for _, c, op, v in _slot_filters)

                if all(len(_opts := _computable_options(u.get('options') or [])) == 1
                       and _option_states_slot(_opts[0])
                       for s in readers for u in (s.get('unknowns') or [])):
                    slot_unknowns_ok = True
                    slot_filters_proven = {(t.casefold(), c.casefold(), op, str(v).casefold())
                                           for t, c, op, v in _slot_filters}
    if (state.get('intent', 'data_question') == 'data_question' and rec.decision == 'ask_user'
            and any(s.get('requires_planning') for s in readers)
            and (not any(s.get('unknowns') for s in readers) or slot_unknowns_ok)
            and not any(s.get('missing_facts') or validate_spec_columns(s, schema) for s in readers)):
        if 'filters' in differences and len(readers) == 2:
            # The SQL gate independently enforces explicit comparisons in their proper scope.
            stated = {(t.casefold(), c.casefold(), op, str(v).casefold())
                      for t, c, op, v in _explicit_requirements(request, schema, None)[0]}
            stated |= slot_filters_proven
            if slot_filters_stated and not any(s.get('unknowns') for s in readers):
                stated |= slot_filters_stated
            fa_eff, fb_eff = set(_effective_filters(interp_a)), set(_effective_filters(interp_b))
            subset_deferred = (fa_eff <= fb_eff and not fa_eff) or (fb_eff <= fa_eff and not fb_eff)
            if ((differences <= {'filters', 'having'} and _planner_literal_slots(readers, request, stated, schema))
                    or _planning_filters(interp_a, schema, stated) == _planning_filters(interp_b, schema, stated)
                    or _effective_filters({**interp_a, 'measures': []}) == _effective_filters({**interp_b, 'measures': []})
                    or (subset_deferred and interp_a.get('requires_planning') and interp_b.get('requires_planning')
                        and not _material_carrier_agreement(interp_a, interp_b))):
                differences.discard('filters')
        if ('result_distinct' in differences and len(readers) == 2
                and interp_a.get('requires_planning') and interp_b.get('requires_planning')
                and not _material_carrier_agreement(interp_a, interp_b)
                and _norm_entity(interp_a.get('entity'), schema) == _norm_entity(interp_b.get('entity'), schema)):
            differences.discard('result_distinct')
        if differences <= {'group_by', 'having', 'measures'} \
                and not _material_carrier_agreement(interp_a, interp_b):
            return {'spec': None, **_run_v4_shadow_and_trace(state, _raw_a, _raw_b, interp_a, interp_b, rec, schema, glossary, request, group_keys, final_action='plan', final_reason='handoff_to_planner')}  # Plan from the request rather than either incomplete flat projection.
    if rec.decision == 'ask_user' and rec.differences and not any(
        s.get('unknowns') or s.get('missing_facts') for s in (interp_a, interp_b) if s
    ):
        differences = {d.field for d in rec.differences}
        if differences == {'having'} and not _material_carrier_agreement(interp_a, interp_b) and any(
            s.get('group_by') and set(s.get('tables_needed') or []) == {s['entity']} and
            any(h['aggregate'] == 'COUNT' and h['column'] == {'table': s['entity'], 'column': '*'} and
                h['operator'] == '=' and h['threshold'] == 0 for h in s.get('having') or []) for s in readers
        ):
            # A group of rows from one table cannot contain zero rows. Let the planner express the comparison.
            return {'spec': None}
    unverified_choice = None
    # An unknowns-only ask can still be a sole tie-policy split in disguise: one
    # reader chose exact_limit (limit set) and flagged the singular term, the
    # other chose all_ties with no unknown, and every other row-affecting slot
    # already agrees after identity normalization (diff_specs with the grounded
    # group_keys). The unknowns branch in reconcile_deterministic returns
    # ask_user with no differences, so the sole-tie/eligibility rescues below
    # never see it. Recompute the grounded diffs here and, only for that narrow
    # shape (exactly one unknown, tie_policy present, no field outside the
    # eligibility envelope), let those same rescues decide; discharge the
    # unknown by stripping it from the rescued spec.
    if (rec.decision == "ask_user" and not rec.differences
            and state.get('intent', 'data_question') == 'data_question'
            and len(readers) == 2 and interp_a and interp_b
            and not any(s.get('missing_facts') for s in readers)):
        _unknowns = [u for s in readers for u in (s.get('unknowns') or [])]
        _grounded_diffs = diff_specs(interp_a, interp_b, schema, group_keys=group_keys)
        _fields = {d.field for d in _grounded_diffs}
        if _fields <= {"inclusion_policy", "order_by"} and "inclusion_policy" in _fields and _desc_count_ranking_inclusion_equivalent(interp_a, interp_b, request, schema):
            _fields = set()
        if (not _fields and len(_unknowns) == 1 and config.NEW_FLOW
                and (winner := _explicit_single_winner(readers, _unknowns[0], request, schema))):
            # Do not route an unresolved question into an unconstrained planner.
            unverified_choice = rec
            rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(winner))
        elif (not _fields and 1 <= len(_unknowns) <= 2 and config.NEW_FLOW
              and all(_is_tie_policy_unknown(u, allow_single=False) for u in _unknowns)
              and not _rank_request_guarded(request)
              and not re.search(r"\b(?:tie|ties|tied|jointly|each|per|then)\b", request or "", re.I)
              and all(s.get("limit") == 1 and _norm_tie_policy(s) == "exact_limit"
                      and not s.get("requires_planning") and s.get("confidence") == "high"
                      and bool(s.get("order_by")) and not s.get("missing_facts")
                      and not any(a.get("changes_rows") for a in (s.get("assumptions") or []))
                      for s in readers)):
            _tie_entity = resolve_table_name(readers[0].get("entity"), schema)
            _dirs = re.findall(r"\b(highest|most|lowest|fewest|(?<!at\s)least|largest|smallest|greatest)\b", request or "", re.I)
            _dir_want = ("asc" if _dirs[0].casefold() in {"lowest", "smallest", "fewest", "least"} else "desc") if len(_dirs) == 1 else ""
            _dirs_ok = (not _dirs) or (len(_dirs) == 1 and all(
                _norm_order_item(s["order_by"][0], s, schema).endswith(" " + _dir_want) for s in readers
            ))
            if _tie_entity and _dirs_ok and _identity_pairs(schema, _tie_entity, group_keys):
                _chosen_tie = (
                    _preferred_spec({**interp_a, "unknowns": []}, {**interp_b, "unknowns": []}, schema)
                    if len(readers) >= 2 else {**readers[0], "unknowns": []}
                )
                # Prefer matched_only when readers only differed on DESC-count inclusion_policy.
                if _desc_count_ranking_inclusion_equivalent(interp_a, interp_b, request, schema):
                    _m_pref = next(
                        (s for s in readers if str(s.get("inclusion_policy") or "matched_only").strip().casefold() == "matched_only"),
                        None,
                    )
                    if _m_pref is not None:
                        _chosen_tie = {**_m_pref, "unknowns": []}
                rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(_chosen_tie))
        if (rec.decision == "ask_user" and 1 <= len(_unknowns) <= 2 and "tie_policy" in _fields
                and _fields <= {"tie_policy", "measures", "order_by"}
                and not _rank_request_guarded(request)
                and all(_is_tie_policy_unknown(u) for u in _unknowns)):
            _synthetic = Reconciliation(decision="ask_user", differences=_grounded_diffs,
                                          question=rec.question, options=list(rec.options or []))
            _rescued = (_eligibility_tie_rescue(interp_a, interp_b, _synthetic, request, schema, group_keys)
                        or _rank_companion_rescue(interp_a, interp_b, _synthetic, request, schema, group_keys, state))
            if _rescued is None and _fields == {"tie_policy"}:
                _preferred = interp_a if _norm_tie_policy(interp_a) != "all_ties" else interp_b
                if (_preferred.get("limit") is not None
                        and interp_a.get("limit") == interp_b.get("limit")
                        and not re.search(r"\b(?:tie|ties|tied)\b", request or "", re.I)):
                    _rescued = _preferred
            if _rescued is not None:
                rec = Reconciliation(decision="continue",
                                     final_spec=TaskSpec.model_validate({**_rescued, 'unknowns': []}))
    if (rec.decision == "ask_user" and rec.differences and len(readers) == 2 and interp_a and interp_b
            and state.get('intent', 'data_question') == 'data_question'):
        if (_flt_rescued := _numeric_qualifier_filter_rescue(interp_a, interp_b, rec, list(rec.differences), request, schema)):
            rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(_flt_rescued))
        elif (_ord_rescued := _missing_superlative_order_rescue(interp_a, interp_b, rec, list(rec.differences), request, schema, group_keys)):
            rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(_ord_rescued))
        elif (_hav_rescued := _redundant_matched_having_rescue(interp_a, interp_b, rec, list(rec.differences), schema)):
            rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(_hav_rescued))
        elif (_um_cond_rescued := _unmatched_conditional_filter_rescue(interp_a, interp_b, rec, list(rec.differences), schema)):
            rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(_um_cond_rescued))
        elif (_cj_rescued := _cross_join_unaggregated_rescue(interp_a, interp_b, rec, list(rec.differences), request, schema)):
            rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(_cj_rescued))
    if rec.decision == "continue" and rec.final_spec is not None:
        _final_dump = rec.final_spec.model_dump()
        if _has_unranked_spurious_all_ties(_final_dump, request):
            rec = Reconciliation(decision="continue", final_spec=rec.final_spec.model_copy(update={"tie_policy": "exact_limit"}))
    if (
        rec.decision == "ask_user"
        and len(rec.differences) == 1
        and rec.differences[0].field == "tie_policy"
        and (interp_a or {}).get("limit") is not None
        and (interp_b or {}).get("limit") is not None
        and (not re.search(r"\b(?:tie|ties|tied)\b", request, re.I) or (
            (secondary := _stated_tie_break(interp_a, request, schema)) and secondary == _stated_tie_break(interp_b, request, schema)))
    ):
        preferred = interp_a if (interp_a or {}).get("tie_policy") != "all_ties" else interp_b
        if preferred:
            rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(preferred))

    if rec.decision == "ask_user" and rec.differences and (rescued := _eligibility_tie_rescue(
            interp_a, interp_b, rec, request, schema, group_keys)):
        rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(rescued))

    if rec.decision == "ask_user" and rec.differences and len(rec.differences) == 1 and rec.differences[0].field == "filters" \
            and interp_a and interp_b and re.search(r"\b(?:never|without|no matching|no)\b", state.get("user_request") or "", re.I):
        for rich, poor in ((interp_a, interp_b), (interp_b, interp_a)):
            extra = set(_effective_filters(rich)) - set(_effective_filters(poor))
            if extra and set(_effective_filters(poor)) <= set(_effective_filters(rich)) \
                    and all(op in {"is_null", "not_null"} and not val for _, _, op, val in extra):
                rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(rich))
                break

    if (rec.decision == 'ask_user' and rec.differences and not state.get('clarifications')
            and {d.field for d in rec.differences} <= {'measures', 'tables_needed', 'order_by'}
            and (rank := catalog_rank(request, schema, glossary))):
        entity, metric, direction = rank
        key = (metric['function'], metric['table'].casefold(), metric['column'].casefold(), '')
        candidates = [s for s in (interp_a, interp_b) if s and not s.get('missing_facts') and not s.get('unknowns')
                      and resolve_table_name(s.get('entity'), schema) == entity and _material_measures(s, schema) == [key]
                      and [_norm_order_item(o, s, schema) for o in s.get('order_by') or []] ==
                      [f'{key[0]}({key[2]}) {direction}'.casefold()]]
        if len(candidates) == 1:
            rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(candidates[0]))

    if rec.decision == "ask_user" and rec.differences and not any(
            s.get('unknowns') or s.get('missing_facts') for s in (interp_a, interp_b) if s):
        rescued = (_complete_key_grain_rescue(interp_a, interp_b, rec, request, schema, state, group_keys)
                   or _rank_companion_rescue(interp_a, interp_b, rec, request, schema, group_keys, state)
                   or _redundant_notnull_rescue(interp_a, interp_b, rec, request, schema, state, group_keys)
                   or _tie_notnull_rescue(interp_a, interp_b, rec, request, schema, state, group_keys)
                   or resolve_secondary_order_and_ties(
                       interp_a, interp_b, rec.differences, request, schema,
                       norm_order_fn=_norm_order_item, grounded_order_fn=grounded_order_by,
                       norm_tie_fn=_norm_tie_policy, identity_pairs_fn=_identity_pairs,
                       resolve_table_fn=resolve_table_name,
                   )
                   or _explicit_stated_rescue(interp_a, interp_b, rec, request, schema, group_keys))
        if rescued:
            rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(rescued))

    if (rec.decision == "ask_user" and rec.differences and interp_a and interp_b
            and (state.get("intent") or "data_question") == "data_question"
            and not any(s.get("unknowns") or s.get("missing_facts") for s in readers)):
        _diffs_set = {d.field for d in rec.differences}
        _ma, _mb = _material_measures(interp_a, schema), _material_measures(interp_b, schema)
        _ent_a, _ent_b = _norm_entity(interp_a.get("entity"), schema), _norm_entity(interp_b.get("entity"), schema)
        _ta = {t.casefold() for t in (interp_a.get("tables_needed") or []) if t}
        _tb = {t.casefold() for t in (interp_b.get("tables_needed") or []) if t}
        _ga = sorted((str(g.get("table", "")).casefold(), str(g.get("column", "")).casefold()) for g in (interp_a.get("group_by") or []))
        _gb = sorted((str(g.get("table", "")).casefold(), str(g.get("column", "")).casefold()) for g in (interp_b.get("group_by") or []))
        # Collapse vacuous result_distinct paraphrases without weakening diff_specs() unit contract.
        _rd_set = {str(interp_a.get("result_distinct") or "").casefold(), str(interp_b.get("result_distinct") or "").casefold()}
        _single_pk = not _ma and not _mb and not _ga and not _gb and _ta == _tb and len(_ta) == 1 and next(iter(_ta)) in group_keys
        # Note: if "group_by" did not diff in rec.differences, both readers already agreed at entity grain.
        _grouped_eq = bool("group_by" not in _diffs_set and _ma and _ma == _mb and _rd_set != {"all", "distinct"})
        _entity_set = not _ma and not _mb and _ent_a and _ent_a == _ent_b and _rd_set != {"all", "distinct"}
        _plan_eq = bool(any(s.get("requires_planning") for s in readers) and _ent_a == _ent_b and _rd_set != {"all", "distinct"})
        if _diffs_set <= {"result_distinct"} and (_single_pk or _grouped_eq or _entity_set or _plan_eq):
            _pref = _preferred_spec(interp_a, interp_b, schema)
            if (_grouped_eq and _ent_a == _ent_b and _ent_a and "" in _rd_set and "distinct" in _rd_set
                    and requests_full_population(request, table_name_forms(_ent_a))
                    and not re.search(r"\b(?:distinct|unique)\b", request, re.I)):
                _pref = {**_pref, "result_distinct": None}
            elif (_entity_set or _plan_eq) and "distinct" in _rd_set and "" in _rd_set:
                _pref = {**_pref, "result_distinct": "distinct"}
            elif "" in _rd_set and "all" in _rd_set:
                _pref = {**_pref, "result_distinct": None}
            rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(_pref))
        elif (_diffs_set <= {"inclusion_policy"} and _ent_a and _ent_a == _ent_b and _ma == _mb
              and ((state.get("prior_run") or {}).get("spec") or {}).get("inclusion_policy") == "include_unmatched"):
            _inc_pref = next((s for s in readers if s.get("inclusion_policy") == "include_unmatched"), None)
            if _inc_pref is not None:
                rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(_inc_pref))
        elif (_diffs_set <= {"inclusion_policy", "order_by"} and "inclusion_policy" in _diffs_set
              and _desc_count_ranking_inclusion_equivalent(interp_a, interp_b, request, schema)):
            _inc_pref = next((s for s in readers if str(s.get("inclusion_policy") or "matched_only").strip().casefold() == "matched_only"), None)
            if _inc_pref is not None:
                rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(_inc_pref))
        elif (_diffs_set <= {"measures"} and _ent_a and _ent_a == _ent_b
              and re.search(r"\b(?:last|latest|most recent|earliest|first)\b", request, re.I)
              and not re.search(r"\b(?:count|how many|sum|total|average|avg|median)\b", request, re.I)
              and any(not m_list for m_list in (_ma, _mb))):
            _latest_pref = next((s for s in readers if not _material_measures(s, schema)), None) or _preferred_spec(interp_a, interp_b, schema)
            rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate({**_latest_pref, "requires_planning": True}))
        elif (_diffs_set <= {"group_by", "having", "measures"} and not _ma and not _mb
              and not _material_carrier_agreement(interp_a, interp_b)
              and re.search(
                  r"\b(?:second|third|fourth|fifth|\d+(?:st|nd|rd|th))[- ]+(?:largest|highest|biggest|smallest|lowest|oldest|newest|most|least)\b",
                  request, re.I,
              )):
            return {"spec": None}
        elif (_diffs_set <= {"filters", "tables_needed"} and _ent_a and _ent_a == _ent_b and _ma == _mb
              and isinstance(state.get("prior_run"), dict)
              and (_SUBREQUEST_ANAPHOR_RE.search(request or "") or state.get("resolved_filters"))):
            # On an anaphoric follow-up, if one reader bound grounded prior-turn filters matching
            # actual values from prior_run.result_bindings.sample_rows (even if it omitted
            # origin='prior_turn') and the other simply dropped the pronoun reference (keeping no
            # conflicting non-prior filter), keep the grounded reader.
            _bindings = (state["prior_run"].get("result_bindings") or {})
            _sample_vals = {
                str(v).strip().casefold()
                for row in (_bindings.get("sample_rows") or [])
                if isinstance(row, dict)
                for v in row.values()
                if v is not None and str(v).strip()
            }
            _req_cf = (request or "").casefold()

            def _is_prior_bound(flt: dict) -> bool:
                if flt.get("origin") == "prior_turn":
                    return True
                val_cf = str(flt.get("value") or "").strip().casefold()
                return bool(
                    str(flt.get("operator") or "").casefold() == "="
                    and val_cf
                    and val_cf in _sample_vals
                    and val_cf not in _req_cf
                )

            _pt_a = [f for f in (interp_a.get("filters") or []) if _is_prior_bound(f)]
            _pt_b = [f for f in (interp_b.get("filters") or []) if _is_prior_bound(f)]
            if bool(_pt_a) != bool(_pt_b) and _sample_vals:
                _pt_rich, _pt_poor = (interp_a, interp_b) if _pt_a else (interp_b, interp_a)
                _pt_filters = _pt_a or _pt_b
                _pt_vals_ok = all(
                    str(f.get("operator") or "").casefold() == "="
                    and str(f.get("value") or "").strip().casefold() in _sample_vals
                    for f in _pt_filters
                )
                _poor_eff = set(_effective_filters(_pt_poor))
                _rich_eff = set(_effective_filters(_pt_rich))
                if _pt_vals_ok and _poor_eff <= _rich_eff:
                    rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(_pt_rich))
        elif (_diffs_set == {"filters"} and _ent_a and _ent_a == _ent_b and _ma and _ma == _mb
              and isinstance(interp_a.get("limit"), int) and not isinstance(interp_a.get("limit"), bool)
              and interp_a.get("limit") >= 1 and interp_a.get("limit") == interp_b.get("limit")):
            # Redundant NOT NULL on a NULL-ignoring aggregate column (AVG/SUM/MIN/MAX) cannot
            # alter non-null top-N DESC rankings.
            _null_ignoring = {
                (t, c) for agg, t, c, _ in _ma
                if agg in {"AVG", "SUM", "MIN", "MAX", "MEDIAN", "STDDEV"} and t and c
            }
            _fa_eff = set(_drop_proven_not_null(interp_a, schema, _effective_filters(interp_a)))
            _fb_eff = set(_drop_proven_not_null(interp_b, schema, _effective_filters(interp_b)))
            _sym = _fa_eff ^ _fb_eff
            if _null_ignoring and _sym and all(op == "not_null" and (t, c) in _null_ignoring for t, c, op, _ in _sym):
                _ob_a = [_norm_order_item(o, interp_a, schema) for o in (interp_a.get("order_by") or [])]
                _ob_b = [_norm_order_item(o, interp_b, schema) for o in (interp_b.get("order_by") or [])]
                if _ob_a and _ob_a == _ob_b and _ob_a[0].endswith(" desc"):
                    _clean_pref = interp_a if len(_fa_eff) <= len(_fb_eff) else interp_b
                    rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(_clean_pref))
        elif (_diffs_set == {"limit"} and _ent_a and _ent_a == _ent_b and _ma == _mb
              and isinstance(state.get("prior_run"), dict)):
            _prior_lim = (state["prior_run"].get("spec") or {}).get("limit")
            if (isinstance(_prior_lim, int) and not isinstance(_prior_lim, bool) and _prior_lim >= 1
                    and {interp_a.get("limit"), interp_b.get("limit")} == {_prior_lim, None}
                    and not re.search(r"\b(?:all|every|without\s+limit|no\s+limit)\b", request or "", re.I)):
                _lim_pref = interp_a if interp_a.get("limit") == _prior_lim else interp_b
                rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(_lim_pref))
        elif (_diffs_set <= {"limit", "tie_policy"} and _ent_a and _ent_a == _ent_b
              and _ma == _mb and not _ga != _gb
              and {interp_a.get("limit"), interp_b.get("limit")} == {None, 1}
              and {_norm_tie_policy(interp_a), _norm_tie_policy(interp_b)} == {"all_ties", "exact_limit"}
              and re.search(r"^\s*(?:which|who)\b", request or "", re.I)
              and not re.search(r"\b(?:tie|ties|tied|all|every|list|plural)\b", request or "", re.I)):
            _lim1_pref = interp_a if interp_a.get("limit") == 1 else interp_b
            rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(_lim1_pref))
        elif (_diffs_set <= {"measures", "tables_needed", "order_by", "tie_policy"} and _ent_a and _ent_a == _ent_b
              and bool(_ma) != bool(_mb)
              and ("tie_policy" not in _diffs_set or not re.search(r"\b(?:tie|ties|tied)\b", request or "", re.I))
              and re.search(r"\b(?:most|highest\s+number|largest\s+number|greatest\s+number|fewest|lowest\s+number|least\s+number)\b", request or "", re.I)):
            _m_rich, _m_list = (interp_a, _ma) if _ma else (interp_b, _mb)
            if len(_m_list) == 1 and _m_list[0][0] in {"COUNT", "COUNT_ENTITY", "COUNT_DISTINCT"}:
                rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(_m_rich))
        elif (_diffs_set <= {"measures", "filters", "inclusion_policy"} and _ent_a and _ent_a == _ent_b
              and not _ga and not _gb and requests_scalar_percentage(request)):
            # One reader wrote a pseudo-formula (e.g. "numerator / denominator * 100") whose
            # identifiers are not in the schema while the other stayed schema-grounded on the
            # same entity & percentage question. Let the planner emit verified SQL.
            _schema_cols_cf = {
                str(c.get("name") or "").casefold()
                for meta in (schema or {}).values()
                if isinstance(meta, dict) and meta.get("kind") != "index"
                for c in (meta.get("columns") or [])
            }
            _schema_tbls_cf = {
                t.casefold() for t, meta in (schema or {}).items()
                if isinstance(meta, dict) and meta.get("kind") != "index"
            }
            def _has_pseudo_formula(spec_d):
                for m_d in spec_d.get("measures") or []:
                    fm = str(m_d.get("formula") or "").strip()
                    if not fm or "(" in fm:
                        continue
                    toks = set(re.findall(r"[a-z_][a-z0-9_]*", fm.casefold())) - {"as", "and", "or", "null", "case", "when", "then", "else", "end", "cast", "real", "float"}
                    if toks and not (toks & (_schema_cols_cf | _schema_tbls_cf)):
                        return True
                return False
            if _has_pseudo_formula(interp_a) != _has_pseudo_formula(interp_b):
                return {"spec": None}
        elif (_diffs_set <= {"measures"} and _ent_a and _ent_a == _ent_b and not _ga and not _gb
              and len(_ma) == len(_mb) == 1 and len(group_keys.get(_ent_a, ())) == 1):
            _pk_col = next(iter(group_keys[_ent_a]))
            if {_ma[0], _mb[0]} == {("COUNT_ENTITY", _ent_a, "*", ""), ("COUNT_DISTINCT", _ent_a, _pk_col, "")}:
                rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(_preferred_spec(interp_a, interp_b, schema)))
        elif _diffs_set <= {"group_by"} and _ent_a and _ent_a == _ent_b and _ma == _mb:
            # Strip functional label columns (e.g. name/title alongside complete PK) when one or both sides include complete PK.
            _ka = {(g[0], g[1]) for g in _ga}
            _kb = {(g[0], g[1]) for g in _gb}
            _pk_a = {(_ent_a, k) for k in group_keys.get(_ent_a, ())}
            _pk_b = {(_ent_b, k) for k in group_keys.get(_ent_b, ())}
            _ent_cols_a = _pk_a | {(_ent_a, c["name"].casefold()) for c in (schema.get(resolve_table_name(_ent_a, schema)) or {}).get("columns", [])}
            _ent_cols_b = _pk_b | {(_ent_b, c["name"].casefold()) for c in (schema.get(resolve_table_name(_ent_b, schema)) or {}).get("columns", [])}
            if _pk_a and _pk_a <= _ka <= _ent_cols_a and _pk_b <= _kb <= _ent_cols_b:
                _gb_pref = interp_a if len(_ka) > len(_kb) else (interp_b if len(_kb) > len(_ka) else _preferred_spec(interp_a, interp_b, schema))
                rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(_gb_pref))
            elif _pk_a and _pk_a <= _ka <= _ent_cols_a and (_kb == _pk_b or not _kb):
                rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(_preferred_spec(interp_a, interp_b, schema)))
            elif _pk_b and _pk_b <= _kb <= _ent_cols_b and (_ka == _pk_a or not _ka):
                rec = Reconciliation(decision="continue", final_spec=TaskSpec.model_validate(_preferred_spec(interp_a, interp_b, schema)))

    if rec.decision == "continue" and rec.final_spec:
        from agent.intent_ir import bind_read_contract, validate_plan_against_contract

        spec_dict = rec.final_spec.model_dump()
        if set(state.get("required_outputs") or ()) - {m["aggregate"] for m in spec_dict["measures"]}:
            # A flat spec may omit a companion or encode it as a formula. Let
            # the planner see the full request before sealing an incomplete plan.
            return {"spec": None}
        # Safety net against silent wrong answers on compound anaphoric follow-ups:
        # if this subrequest contains a pronoun/anaphor ("their", "his", "that X") and
        # prior_run returned sample rows, do not lock a filter-less global spec that drops
        # the prior entity completely; hand off to the planner with full prior_run context.
        if (state.get("subrequest_results") and isinstance(state.get("prior_run"), dict)
                and _SUBREQUEST_ANAPHOR_RE.search(request or "")
                and not state.get("resolved_filters")
                and not spec_dict.get("requires_planning")):
            _pr_rows = ((state["prior_run"].get("result_bindings") or {}).get("sample_rows") or [])
            _pr_vals = {
                str(v).strip().casefold()
                for row in _pr_rows
                if isinstance(row, dict)
                for v in row.values()
                if v is not None and str(v).strip()
            }
            if _pr_vals and not any(
                f.get("origin") == "prior_turn"
                or str(f.get("value") or "").strip().casefold() in _pr_vals
                for f in (spec_dict.get("filters") or [])
            ):
                return {"spec": None}
        contract = bind_read_contract(
            spec_dict,
            schema=schema,
            source_fingerprint=state.get("source_fingerprint"),
            target_db=state.get("target_db"),
            revision=int(state.get("contract_revision") or 0),
        )
        ledger = list(state.get("evidence_ledger") or [])
        ledger.append({
            "source": "dual_reconcile",
            "target": spec_dict.get("entity") or "query",
            "finding": f"Dual readers converged: {spec_dict.get('restated_request', '')}",
            "supports": ["task_spec_grounded"],
            "contradicts": [],
        })
        out = {
            "spec": spec_dict,
            "read_contract": contract,
            "requested_entity": (contract or {}).get("entity") or spec_dict.get("entity") or state.get("requested_entity"),
            "evidence_ledger": ledger,
            "last_error": None,
        }
        if bridged := bridge_spec_to_plan(spec_dict, {**state, **out}):
            if not validate_plan_against_contract(contract, bridged.get("plan") or [], schema=schema, state=state):
                out.update(bridged)
        if unverified_choice is None or (bridged and bridged["plan"][0].get("verified_read_sql")):
            _bp = bridged.get("plan") if (bridged and out.get("plan")) else None
            _bsql = _bp[0].get("verified_read_sql") if (_bp and isinstance(_bp[0], dict)) else None
            out.update(_run_v4_shadow_and_trace(
                state, _raw_a, _raw_b, interp_a, interp_b, rec, schema, glossary, request, group_keys,
                final_action="continue", final_reason="reconciled",
                contract=contract, bridged_plan=_bp, bridged_sql=_bsql,
            ))
            return out
        rec = unverified_choice

    if rec.decision == "ask_user":
        numbered = "\n".join(f"{i + 1}. {opt}" for i, opt in enumerate(rec.options))
        prompt_q = f"{rec.question}\n{numbered}" if numbered else rec.question
        if int(state.get("clarify_rounds") or 0) >= config.MAX_CLARIFY_ROUNDS:
            return {
                "status": "failed",
                "decision_verdict": "abstain",
                "stop_reason": "clarification_needed",
                "execution_status": "cannot_answer",
                "cannot_do_reason": (
                    f"I still need clarification before running this query. Please rephrase or specify which reading you meant:\n{prompt_q}"
                    if rec.question
                    else "Clarification limit reached."
                ),
            }
        candidates = None
        if rec.differences and len(rec.options or []) == 2:
            cand_a = _normalize_candidate_spec(interp_a, schema)
            cand_b = _normalize_candidate_spec(interp_b, schema)
            if cand_a is not None and cand_b is not None:
                candidates = [cand_a, cand_b]
        is_repeat, chosen_idx, _ = repeated_clarification_answer(prompt_q, list(rec.options or []), state)
        if is_repeat:
            if chosen_idx is not None and candidates and chosen_idx < len(candidates):
                chosen_spec = candidates[chosen_idx]
                from agent.intent_ir import bind_read_contract, validate_plan_against_contract

                contract = bind_read_contract(
                    chosen_spec,
                    schema=schema,
                    source_fingerprint=state.get("source_fingerprint"),
                    target_db=state.get("target_db"),
                    revision=int(state.get("contract_revision") or 0),
                )
                out = {
                    "spec": chosen_spec,
                    "read_contract": contract,
                    "requested_entity": (contract or {}).get("entity") or chosen_spec.get("entity") or state.get("requested_entity"),
                    "last_error": None,
                }
                if bridged := bridge_spec_to_plan(chosen_spec, {**state, **out}):
                    if not validate_plan_against_contract(contract, bridged.get("plan") or [], schema=schema, state=state):
                        out.update(bridged)
                out.update(_run_v4_shadow_and_trace(
                    state, _raw_a, _raw_b, interp_a, interp_b, rec, schema, glossary, request, group_keys,
                    final_action="continue", final_reason="repeated_clarification_choice",
                ))
                return out
            return {
                "status": "failed",
                "decision_verdict": "abstain",
                "stop_reason": "clarification_needed",
                "execution_status": "cannot_answer",
                "cannot_do_reason": (
                    f"I still need clarification before running this query. Please choose one option or rephrase:\n{prompt_q}"
                    if rec.question
                    else "Unable to resolve repeated clarification without new evidence."
                ),
            }
        return {
            "questions": [prompt_q],
            "reground": True,
            "reconcile_candidates": candidates,
            "decision_verdict": "clarify",
            "stop_reason": "clarification_needed",
            **_run_v4_shadow_and_trace(
                state, _raw_a, _raw_b, interp_a, interp_b, rec, schema, glossary, request, group_keys,
                final_action="clarify", final_reason="clarification_needed",
            ),
        }

    reason = "; ".join(rec.missing_facts) if rec.missing_facts else "The database lacks the required fields to answer this."
    inspected_tables = sorted(t for t, meta in schema.items() if meta.get("kind") != "index")[:8]
    if inspected_tables and "checked" not in reason.casefold():
        reason = f"{reason} (Inspected tables: {', '.join(inspected_tables)})"
    return {
        "status": "failed",
        "decision_verdict": "abstain",
        "stop_reason": "insufficient_evidence",
        "execution_status": "cannot_answer",
        "cannot_do_reason": reason,
        **build_failure_updates(
            state,
            stage="reconcile",
            error=reason,
            stop_reason="insufficient_evidence",
            cannot_do_reason=reason,
            evidence_pointers=[f"table:{t}" for t in inspected_tables],
            checker_verdict="abstain",
            repairable=False,
        ),
        **_run_v4_shadow_and_trace(
            state, _raw_a, _raw_b, interp_a, interp_b, rec, schema, glossary, request, group_keys,
            final_action="abstain", final_reason="insufficient_evidence",
        ),
    }
