"""Semantic equivalence helpers for reader convergence and anti-repeat clarification guards."""

from __future__ import annotations

import re
from typing import Any

from agent.contracts.gaps import ABSENCE_STOPWORDS
from agent.grounding import words


def requests_full_population(request, entity_names):
    """An explicit output quantifier overrides the implicit single-winner default."""
    tokens = words(re.sub(r"""'[^']*'|"[^"]*"|`[^`]*`""", " ", request))
    return any(tokens[i] in {"every", "all", "each"} and tokens[i + 1] in entity_names
               and (not i or tokens[i - 1] in {"show", "list", "return", "include", "display", "for"})
               for i in range(len(tokens) - 1))


def normalize_count_population(spec):
    """Remove a redundant null restriction only if no output or surviving group can change.

    COUNT(x) > 0 eliminates all-null groups. Each remaining aggregate must ignore
    exactly those rows. In particular, COUNT(*) and COUNT(DISTINCT y) are unsafe.
    """
    if (not spec.get("group_by") or spec.get("requires_planning")
            or spec.get("inclusion_policy", "matched_only") != "matched_only"):
        return spec
    having = spec.get("having") or []
    metrics = [*(spec.get("measures") or []), *having]
    for h in having:
        col = h["column"]
        if (h["aggregate"] != "COUNT" or col["column"] == "*"
                or not (h["operator"] == ">" and h["threshold"] >= 0
                        or h["operator"] in {">=", "="} and h["threshold"] > 0)):
            continue
        if any(m.get("formula") or m.get("column") != col
               or m["aggregate"] not in {"COUNT", "COUNT_DISTINCT", "AVG", "SUM", "MIN", "MAX"}
               for m in metrics):
            return spec
        filters = spec.get("filters") or []
        keep = [f for f in filters if not (f["operator"] == "not_null" and f["column"] == col
                                           and f.get("origin") != "prior_turn")]
        return {**spec, "filters": keep} if len(keep) != len(filters) else spec
    return spec


def align_pair_identity(a, b, request, primary_keys, table_forms):
    """Prefer complete keys for an explicitly named pair of entities.

    Labels alone may collapse different entities. Require one reader to bind
    both full keys and both to agree on the labels and participating tables.
    """
    tokens = words(re.sub(r"""'[^']*'|"[^"]*"|`[^`]*`""", " ", request))
    if (not {"pair", "pairs"}.intersection(tokens)
            or re.search(r"\bgroup(?:ed)? by\b", request, re.I)
            or set(a.get("tables_needed") or []) != set(b.get("tables_needed") or [])):
        return a, b
    groups = [{(g["table"].casefold(), g["column"].casefold()) for g in s.get("group_by") or []}
              for s in (a, b)]
    tables = {t for t, _ in groups[0]} & {t for t, _ in groups[1]}
    if len(tables) != 2 or not all(primary_keys.get(t) for t in tables):
        return a, b
    # The nouns immediately modifying "pair" must denote the two entities.
    def named_pair(nouns):
        owners = [{t for t in tables if noun in table_forms(t)} for noun in nouns]
        return all(len(s) == 1 for s in owners) and set.union(*owners) == tables

    if not any(i >= 2 and token in {"pair", "pairs"} and named_pair(tokens[i - 2:i])
               for i, token in enumerate(tokens)):
        return a, b
    keys = {(t, c) for t in tables for c in primary_keys[t]}
    if groups[0] - keys != groups[1] - keys or {t for t, _ in groups[0] - keys} != tables:
        return a, b
    if keys <= groups[0] and not keys <= groups[1]:
        b = {**b, "group_by": a["group_by"], "entity": a["entity"]}
    elif keys <= groups[1] and not keys <= groups[0]:
        a = {**a, "group_by": b["group_by"], "entity": b["entity"]}
    return a, b


_ORDER_WORDS_RE = re.compile(r"\b(?:tie|ties|tied|alphabetical(?:ly)?|by\s+name|then\s+by)\b", re.I)


def _parse_question_block(text: str) -> tuple[str, list[str]]:
    lines = [ln.strip() for ln in str(text or "").splitlines() if ln.strip()]
    if not lines:
        return "", []
    stem = " ".join(lines[0].casefold().split())
    opts: list[str] = []
    for ln in lines[1:]:
        cleaned = re.sub(r"^\d+[.)]\s*", "", ln).strip()
        if cleaned:
            opts.append(" ".join(cleaned.casefold().split()))
    return stem, opts


def prior_clarification_pairs(state: dict[str, Any] | None) -> list[tuple[str, list[str], str]]:
    """Extract normalized (question_stem, option_lines, answer) records from state.clarification_qa."""
    pairs: list[tuple[str, list[str], str]] = []
    for item in (state or {}).get("clarification_qa") or []:
        raw = str(item or "")
        if " -> A: " in raw:
            q_part, a_part = raw.split(" -> A: ", 1)
            q_clean = q_part[2:].strip() if q_part.startswith("Q:") else q_part.strip()
            stem, opts = _parse_question_block(q_clean)
            pairs.append((stem, opts, a_part.strip()))
    return pairs


def repeated_clarification_answer(
    question: str,
    options: list[str] | None,
    state: dict[str, Any] | None,
) -> tuple[bool, int | None, str | None]:
    """Detect if an identical clarification prompt (with matching options) was already answered.

    Returns (is_repeat, chosen_index_zero_based_or_None, prior_answer_or_None).
    """
    if not state or not question:
        return False, None, None
    stem, parsed_opts = _parse_question_block(question)
    norm_opts = [" ".join(str(o).casefold().split()) for o in (options or [])] or parsed_opts
    for q_stem, q_opts, ans in reversed(prior_clarification_pairs(state)):
        if q_stem != stem:
            continue
        if q_opts and norm_opts and q_opts != norm_opts:
            continue
        ans_norm = ans.strip().casefold()
        if ans_norm in {"1", "option 1", "choice 1", "first"} and norm_opts:
            return True, 0, ans
        if ans_norm in {"2", "option 2", "choice 2", "second"} and len(norm_opts) >= 2:
            return True, 1, ans
        for idx, opt in enumerate(norm_opts):
            if ans_norm == opt:
                return True, idx, ans
        return True, None, ans
    return False, None, None


def resolve_secondary_order_and_ties(
    interp_a: dict[str, Any] | None,
    interp_b: dict[str, Any] | None,
    differences: list[Any],
    request: str,
    schema: dict[str, Any] | None,
    *,
    norm_order_fn: Any,
    grounded_order_fn: Any,
    norm_tie_fn: Any,
    identity_pairs_fn: Any,
    resolve_table_fn: Any,
) -> dict[str, Any] | None:
    """Resolve benign differences limited to tie_policy and redundant entity tie-breaker order keys."""
    if not interp_a or not interp_b or not differences or not schema:
        return None
    fields = {getattr(d, "field", None) for d in differences}
    if not fields <= {"order_by", "tie_policy"}:
        return None
    if interp_a.get("limit") is None or interp_a.get("limit") != interp_b.get("limit"):
        return None
    if interp_a.get("missing_facts") or interp_b.get("missing_facts"):
        return None
    if interp_a.get("unknowns") or interp_b.get("unknowns"):
        return None
    if _ORDER_WORDS_RE.search(request or ""):
        return None

    ent_a = resolve_table_fn(interp_a.get("entity"), schema)
    ent_b = resolve_table_fn(interp_b.get("entity"), schema)
    if not ent_a or ent_a != ent_b:
        return None
    ent_cols = {
        str(c.get("name") or "").casefold()
        for c in (schema.get(ent_a, {}).get("columns") or [])
        if str(c.get("name") or "").strip()
    }
    id_pairs = identity_pairs_fn(schema, ent_a) or set()
    id_cols = {col.casefold() for _, col in id_pairs}
    shared_grouped_a = {
        str(g.get("column") or "").casefold()
        for g in (interp_a.get("group_by") or [])
        if resolve_table_fn(g.get("table"), schema) == ent_a and g.get("column")
    }
    shared_grouped_b = {
        str(g.get("column") or "").casefold()
        for g in (interp_b.get("group_by") or [])
        if resolve_table_fn(g.get("table"), schema) == ent_a and g.get("column")
    }
    allowed_order_cols = id_cols | (shared_grouped_a & shared_grouped_b)

    oa = [norm_order_fn(o, interp_a, schema) for o in grounded_order_fn(interp_a)]
    ob = [norm_order_fn(o, interp_b, schema) for o in grounded_order_fn(interp_b)]
    if not oa or not ob or oa[0] != ob[0]:
        return None

    shared = 0
    while shared < min(len(oa), len(ob)) and oa[shared] == ob[shared]:
        shared += 1
    if shared == 0:
        return None

    # Every divergent trailing order item must strictly reference an entity PK or shared grouped column
    # (never ungrouped attributes or unrelated metrics) and not be requested explicitly unless id/key
    # or the sole shared entity grouping column when no explicit secondary sort/tie wording is present.
    shared_cols = shared_grouped_a & shared_grouped_b
    sole_shared_group = len(shared_cols) == 1
    explicit_sort_wording = bool(re.search(r"\b(?:order(?:ed)?\s+by|sort(?:ed)?\s+by)\b", request or "", re.I))
    for item in [*oa[shared:], *ob[shared:]]:
        col_part = item.rsplit(" ", 1)[0].strip()
        if "(" in col_part:
            return None
        leaf_col = col_part.split(".", 1)[-1].casefold()
        if leaf_col not in ent_cols or leaf_col not in allowed_order_cols:
            return None
        is_key_col = leaf_col in id_cols or (
            not id_cols and leaf_col in shared_cols
            and bool(re.search(r"(?:^id$|_?id$|_?key$|_?code$)", leaf_col, re.I))
        )
        if leaf_col not in ABSENCE_STOPWORDS and re.search(rf"\b{re.escape(leaf_col)}\b", request or "", re.I):
            # If user explicitly named a trailing sort column (except id/key or the sole shared group key
            # without sort wording), require agreement.
            if not is_key_col and (not sole_shared_group or explicit_sort_wording):
                return None

    pref = interp_a if norm_tie_fn(interp_a) != "all_ties" else interp_b
    # Prefer the variant carrying entity identity tie-breakers if available.
    if norm_tie_fn(interp_a) == norm_tie_fn(interp_b):
        pref = interp_a if len(oa) >= len(ob) else interp_b
    return pref


def is_redundant_single_clause_limit_equivalent(
    a_limit: int | None,
    b_limit: int | None,
    a_tie: str | None,
    b_tie: str | None,
    request: str,
) -> bool:
    """True when both readers share an explicit positive limit without tie language."""
    if a_limit is None or a_limit != b_limit:
        return False
    if re.search(r"\b(?:tie|ties|tied)\b", request or "", re.I):
        return False
    return str(a_tie or "exact_limit").casefold() != str(b_tie or "exact_limit").casefold()


def _canon_ir_v4(ir: Any, facts: Any, rules: list[dict[str, str]]) -> Any:
    """Apply only witnessed, pure normalizations to an IntentIRV4 using pre-grounded facts."""
    from agent.intent_ir import LiteralValue, nfkc_casefold
    from agent.intent_ir_v4 import SelectionV4

    updates: dict[str, Any] = {}
    sel = ir.selection

    # Q1: selection.full_population.v1 — explicit complete-population request overrides reader-inferred caps
    if (
        facts.request_full_population
        and not facts.has_partition_selection
        and sel.mode in {"exact_n", "with_ties", "one"}
        and sel.take != 0
    ):
        updates["selection"] = SelectionV4(mode="all", take=None, skip=0 if sel.skip == 0 else None, origin_ref=sel.origin_ref)
        rules.append({"id": "selection.full_population.v1", "path": "/selection", "verdict": "applied"})
        sel = updates["selection"]

    # F2: selection.inactive_ties.v1 — ignore tie policy when no cutoff exists or peer key is unique
    if sel.mode == "with_ties" and (sel.take is None or facts.peer_key_unique):
        if sel.take is None:
            updates["selection"] = SelectionV4(mode="all", take=None, skip=0 if sel.skip == 0 else None, origin_ref=sel.origin_ref)
        else:
            updates["selection"] = SelectionV4(
                mode="exact_n",
                take=sel.take,
                skip=sel.skip,
                partition_refs=sel.partition_refs,
                peer_order=sel.peer_order,
                tiebreak_order=sel.tiebreak_order,
                origin_ref=sel.origin_ref,
            )
        rules.append({"id": "selection.inactive_ties.v1", "path": "/selection/mode", "verdict": "applied"})

    # Q5: filter.bound_value.v1 — canonicalize literals ONLY via approved mappings or proven case-insensitive comparison
    expr_map = {e.id: e for e in ir.exprs}
    new_filters = []
    changed_filter = False
    for flt in ir.filters:
        lhs = expr_map.get(flt.lhs_ref)
        if lhs is not None and lhs.column is not None and flt.op in {"=", "!=", "in", "not_in"}:
            col_key = f"{nfkc_casefold(lhs.column.table)}.{nfkc_casefold(lhs.column.column)}"
            mapping = facts.approved_value_mappings.get(col_key) or {}
            ci_allowed = col_key in facts.case_insensitive_columns
            new_vals = []
            for lv in flt.values:
                if isinstance(lv.value, str):
                    low = nfkc_casefold(lv.value)
                    if low in mapping:
                        mapped = mapping[low]
                        if mapped != lv.value:
                            changed_filter = True
                            rules.append({"id": "filter.bound_value.v1", "path": f"/filters/{flt.id}", "verdict": "applied"})
                        new_vals.append(LiteralValue(value=mapped, source="glossary", value_id=low))
                        continue
                    if ci_allowed:
                        if low != lv.value:
                            changed_filter = True
                            rules.append({"id": "filter.bound_value.v1", "path": f"/filters/{flt.id}", "verdict": "applied"})
                        new_vals.append(LiteralValue(value=low, source=lv.source, span=lv.span, value_id=low))
                        continue
                new_vals.append(lv)
            new_filters.append(flt.model_copy(update={"values": tuple(new_vals)}))
        else:
            new_filters.append(flt)
    if changed_filter:
        updates["filters"] = tuple(new_filters)

    # G1: order.bound_sequence.v1 — reconstruct omitted display_order ONLY from a unique grounded binding
    if not ir.display_order and facts.bound_display_order:
        from agent.intent_ir import ColRef
        from agent.intent_ir_v4 import ExpressionV4, OrderKeyV4

        extra_exprs = list(ir.exprs)
        alias_map: dict[str, str] = {}
        for e in ir.exprs:
            if e.column:
                alias_map[nfkc_casefold(f"{e.column.table}.{e.column.column}")] = e.id
                alias_map.setdefault(nfkc_casefold(e.column.column), e.id)
            if e.label:
                alias_map[nfkc_casefold(e.label)] = e.id
            if e.formula_tag:
                alias_map[nfkc_casefold(e.formula_tag)] = e.id
        rebuilt_order = []
        for expr_key, direction in facts.bound_display_order:
            nk = nfkc_casefold(expr_key)
            eid = alias_map.get(nk) or alias_map.get(nk.split(".")[-1])
            if eid is None:
                eid = f"eg{len(extra_exprs) + 1}"
                if "." in expr_key:
                    t, c = expr_key.split(".", 1)
                    extra_exprs.append(ExpressionV4(id=eid, op="column", column=ColRef(table=t, column=c), source_role=t))
                else:
                    extra_exprs.append(ExpressionV4(id=eid, op="formula", formula_tag=expr_key, source_role=ir.entity_table))
                alias_map[nk] = eid
            rebuilt_order.append(
                OrderKeyV4(expr_ref=eid, direction="DESC" if direction.upper() == "DESC" else "ASC")
            )
        if rebuilt_order:
            updates["exprs"] = tuple(extra_exprs)
            updates["display_order"] = tuple(rebuilt_order)
            rules.append({"id": "order.bound_sequence.v1", "path": "/display_order", "verdict": "applied"})

    return ir.model_copy(update=updates) if updates else ir


def compare(a: Any, b: Any, facts: Any) -> Any:
    """Pure semantic comparator over two IntentIRV4 Candidates using immutable GroundingFacts.

    No graph state, clock, config, database, LLM, regex on request text, or planner callbacks.
    """
    from agent.contracts.bindings import ComparisonDifference, ComparisonResult
    from agent.intent_ir_v4 import canonical_v4_semantic_body

    rules: list[dict[str, str]] = []
    if a is None or b is None:
        return ComparisonResult(
            action="abstain" if (a is None and b is None) else "clarify",
            merged_ir=None,
            diffs=(ComparisonDifference(path="/readers", left=a is not None, right=b is not None, materiality="population", rule_id="reader.missing.v1"),),
            rules=tuple(rules),
        )

    ir_a = _canon_ir_v4(a.ir, facts, rules)
    ir_b = _canon_ir_v4(b.ir, facts, rules)
    body_a = canonical_v4_semantic_body(ir_a)
    body_b = canonical_v4_semantic_body(ir_b)

    materiality_map = {
        "entity": "population",
        "role_bindings": "population",
        "grain": "population",
        "bucket_groups": "population",
        "populations": "population",
        "inclusion": "population",
        "outputs": "output",
        "filters": "membership",
        "having": "membership",
        "time_window": "membership",
        "selection": "membership",
        "result_distinct": "membership",
        "display_order": "order",
        "dependencies": "membership",
        "unresolved": "population",
    }
    rule_map = {
        "outputs": "output.required_slot.v1",
        "display_order": "order.bound_sequence.v1",
        "selection": "selection.conflict.v1",
        "filters": "filter.bound_value.v1",
        "time_window": "filter.time_window.v1",
        "unresolved": "intent.unresolved.v1",
    }

    diffs: list[ComparisonDifference] = []
    for key in sorted(body_a.keys()):
        if body_a[key] != body_b[key]:
            diffs.append(
                ComparisonDifference(
                    path=f"/{key}",
                    left=body_a[key],
                    right=body_b[key],
                    materiality=materiality_map.get(key, "value"),  # type: ignore[arg-type]
                    rule_id=rule_map.get(key, "semantic.diff.v1"),
                )
            )

    if ir_a.unresolved or ir_b.unresolved:
        missing_only = all(str(u).startswith("missing_fact:") for u in (*ir_a.unresolved, *ir_b.unresolved))
        if not any(d.path == "/unresolved" for d in diffs):
            diffs.append(
                ComparisonDifference(
                    path="/unresolved",
                    left=list(ir_a.unresolved),
                    right=list(ir_b.unresolved),
                    materiality="population",
                    rule_id="intent.unresolved.v1",
                )
            )
        return ComparisonResult(
            action="abstain" if missing_only else "clarify",
            merged_ir=None,
            diffs=tuple(diffs),
            rules=tuple(rules),
        )

    if not diffs:
        action = "resolve" if rules else "agree"
        return ComparisonResult(action=action, merged_ir=ir_a, diffs=(), rules=tuple(rules))

    return ComparisonResult(
        action="clarify",
        merged_ir=None,
        diffs=tuple(diffs),
        rules=tuple(rules),
    )
