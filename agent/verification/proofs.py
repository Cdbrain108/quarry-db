"""Unified relational Proof and statement-scoped ProofContext abstractions.

Computes immutable bottom-up scope facts once per checked statement and caches by
scope identity within that statement only. Rebuild after any AST rewrite; a repeated
CTE reference keeps its own relation instance identity. `unknown` never authorizes execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict
from sqlglot import exp
from sqlglot.errors import OptimizeError
from sqlglot.optimizer.scope import Scope, build_scope, traverse_scope

ProofStatus = Literal["proved", "disproved", "unknown"]


class Proof(BaseModel):
    """Structured verdict for a single relational verification obligation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: ProofStatus
    rule_id: str
    obligation_id: str
    scope_id: str
    facts: dict[str, Any] = {}
    dependencies: tuple[str, ...] = ()
    witness: dict[str, Any] | None = None

    @property
    def is_proved(self) -> bool:
        return self.status == "proved"


@dataclass(frozen=True)
class ScopeFacts:
    scope_id: str
    has_group_by: bool
    has_having: bool
    has_aggregates: bool
    has_limit: bool
    limit_value: int | None
    has_offset: bool
    has_distinct: bool
    has_window: bool
    has_correlated_scalar: bool
    min_rows: int
    max_rows: int | None  # None means unbounded
    source_count: int
    group_key_count: int


@dataclass
class ProofContext:
    """Statement-scoped immutable cache over a single guarded SQLGlot AST."""

    expression: exp.Expression
    scopes: list[Scope] = field(default_factory=list)
    _facts_by_scope_id: dict[int, ScopeFacts] = field(default_factory=dict)

    def scope_facts(self, scope: Scope) -> ScopeFacts:
        sid = id(scope)
        if sid in self._facts_by_scope_id:
            return self._facts_by_scope_id[sid]
        expr = scope.expression
        facts = _compute_scope_facts(scope, expr, f"s{len(self._facts_by_scope_id)}")
        self._facts_by_scope_id[sid] = facts
        return facts

    def outer_facts(self) -> ScopeFacts | None:
        if not self.scopes:
            return None
        return self.scope_facts(self.scopes[-1])

    def has_correlated_scalar_subquery(self) -> bool:
        return any(self.scope_facts(s).has_correlated_scalar for s in self.scopes)


def _extract_limit_int(select_expr: exp.Expression) -> int | None:
    if not isinstance(select_expr, exp.Select):
        return None
    lim = select_expr.args.get("limit")
    if not isinstance(lim, exp.Limit) or lim.expression is None:
        return None
    lit = lim.expression
    if isinstance(lit, exp.Literal) and lit.is_int:
        try:
            return int(str(lit.this))
        except ValueError:
            return None
    return None


def _contains_correlated_scalar(select_expr: exp.Expression, outer_aliases: set[str]) -> bool:
    if not isinstance(select_expr, exp.Select) or not outer_aliases:
        return False
    for sub in select_expr.find_all(exp.Subquery):
        # Skip FROM/JOIN subqueries — only inspect scalar expression subqueries in SELECT/WHERE/HAVING
        if isinstance(sub.parent, (exp.From, exp.Join)):
            continue
        inner = sub.this
        if not isinstance(inner, exp.Select):
            continue
        inner_aliases = {
            (tbl.alias_or_name or "").casefold()
            for tbl in inner.find_all(exp.Table)
            if tbl.parent and tbl.parent is inner.args.get("from") or isinstance(tbl.parent, exp.Join)
        }
        for col in inner.find_all(exp.Column):
            tbl_ref = (col.table or "").casefold()
            if tbl_ref and tbl_ref in outer_aliases and tbl_ref not in inner_aliases:
                return True
    return False


def _compute_scope_facts(scope: Scope, expr: exp.Expression, scope_id: str) -> ScopeFacts:
    is_select = isinstance(expr, exp.Select)
    has_group = bool(is_select and expr.args.get("group"))
    has_having = bool(is_select and expr.args.get("having"))
    has_distinct = bool(is_select and expr.args.get("distinct"))
    has_offset = bool(is_select and expr.args.get("offset"))
    limit_val = _extract_limit_int(expr)
    has_limit = limit_val is not None
    has_window = bool(is_select and any(True for _ in expr.find_all(exp.Window)))
    has_aggs = bool(
        is_select
        and any(
            not w_parent
            for agg in expr.find_all(exp.AggFunc)
            for w_parent in [agg.find_ancestor(exp.Window)]
        )
    )
    outer_aliases = {alias.casefold() for alias in (scope.selected_sources or {}).keys()}
    has_corr = _contains_correlated_scalar(expr, outer_aliases)

    # Conservative row bounds:
    # - Global aggregate with no HAVING/QUALIFY/OFFSET/LIMIT 0 yields [1, 1] even on empty input.
    # - HAVING/QUALIFY/OFFSET or outer filters may reduce minimum to 0.
    # - LIMIT N alone gives upper bound N at best.
    if has_aggs and not has_group:
        min_rows = 0 if (has_having or has_offset or limit_val == 0) else 1
        max_rows: int | None = 0 if limit_val == 0 else 1
    else:
        min_rows = 0
        max_rows = limit_val

    group_count = 0
    if is_select and isinstance(expr.args.get("group"), exp.Group):
        group_count = len(expr.args["group"].expressions or ())

    return ScopeFacts(
        scope_id=scope_id,
        has_group_by=has_group,
        has_having=has_having,
        has_aggregates=has_aggs,
        has_limit=has_limit,
        limit_value=limit_val,
        has_offset=has_offset,
        has_distinct=has_distinct,
        has_window=has_window,
        has_correlated_scalar=has_corr,
        min_rows=min_rows,
        max_rows=max_rows,
        source_count=len(scope.selected_sources or {}),
        group_key_count=group_count,
    )


def build_proof_context(expression: exp.Expression) -> ProofContext:
    """Build a statement-scoped ProofContext without re-parsing SQL."""
    try:
        scopes = traverse_scope(expression)
    except OptimizeError:
        root = build_scope(expression)
        scopes = [root] if root is not None else []
    ctx = ProofContext(expression=expression, scopes=scopes)
    for sc in scopes:
        ctx.scope_facts(sc)
    return ctx


def _split_and(node: exp.Expression | None) -> tuple[list[exp.Expression], bool]:
    """Split a boolean expression into AND conjuncts; returns (conjuncts, has_unsupported_connective)."""
    if node is None:
        return [], False
    if isinstance(node, exp.Paren):
        return _split_and(node.this)
    if isinstance(node, exp.And):
        left, l_bad = _split_and(node.this)
        right, r_bad = _split_and(node.expression)
        return [*left, *right], (l_bad or r_bad)
    if isinstance(node, (exp.Or, exp.Not, exp.Exists, exp.Subquery)):
        return [node], True
    return [node], False


def _extract_agg_sig(node: exp.Expression) -> tuple[str, bool, str, str] | None:
    """Return (FUNC, is_distinct, table_qualifier_lower, col_lower) or None."""
    if isinstance(node, exp.Paren):
        return _extract_agg_sig(node.this)
    if isinstance(node, exp.Count):
        is_dist = isinstance(node.this, exp.Distinct)
        arg = node.this.expressions[0] if (is_dist and node.this.expressions) else node.this
        if isinstance(arg, exp.Column):
            return ("COUNT", is_dist, (arg.table or "").casefold(), arg.name.casefold())
        if isinstance(arg, exp.Star):
            return ("COUNT", False, "", "*")
        return None
    if isinstance(node, exp.AggFunc):
        is_dist = isinstance(node.this, exp.Distinct)
        arg = node.this.expressions[0] if (is_dist and node.this.expressions) else node.this
        if isinstance(arg, exp.Column):
            return (node.key.upper(), is_dist, (arg.table or "").casefold(), arg.name.casefold())
        return None
    return None


def _literal_value(node: exp.Expression) -> Any:
    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal) and node.this.is_number:
        raw = "-" + str(node.this.this)
        return float(raw) if "." in raw else int(raw)
    if isinstance(node, exp.Literal):
        if node.is_string:
            return str(node.this)
        if node.is_number:
            raw = str(node.this)
            return float(raw) if "." in raw else int(raw)
    if isinstance(node, exp.Boolean):
        return bool(node.this)
    return object()  # sentinel for non-literal


_CMP_OPS: tuple[tuple[type[exp.Expression], str], ...] = (
    (exp.EQ, "="),
    (exp.NEQ, "!="),
    (exp.GT, ">"),
    (exp.GTE, ">="),
    (exp.LT, "<"),
    (exp.LTE, "<="),
    (exp.Like, "like"),
)


def _norm_num(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    return float(val)


def _values_equal(expected: Any, actual: Any) -> bool:
    if isinstance(expected, bool):
        return actual is expected or actual == (1 if expected else 0)
    en, an = _norm_num(expected), _norm_num(actual)
    if en is not None and an is not None:
        return en == an
    if isinstance(expected, str) and isinstance(actual, str):
        return expected == actual
    return False


def _expected_agg_tuple(item: dict[str, Any], default_source: str = "") -> tuple[str, bool, str, str] | None:
    fn = str(item.get("function") or item.get("aggregate") or "").strip().upper()
    is_dist = bool(item.get("distinct")) or fn == "COUNT_DISTINCT"
    if fn == "COUNT_DISTINCT":
        fn = "COUNT"
    col_raw = item.get("column")
    if isinstance(col_raw, dict):
        tbl = str(col_raw.get("table") or default_source or "").strip()
        cname = str(col_raw.get("column") or "").strip()
    else:
        tbl = str(item.get("table") or default_source or "").strip()
        cname = str(col_raw or "").strip()
    if not fn or not cname:
        return None
    if cname == "*":
        return (fn, False, tbl.casefold(), "*") if fn == "COUNT" else None
    return (fn, is_dist, tbl.casefold(), cname.casefold())


def _agg_sig_matches(
    want: tuple[str, bool, str, str],
    actual: tuple[str, bool, str, str],
    source_aliases: dict[str, str],
) -> bool:
    wf, wd, wt, wc = want
    af, ad, at, ac = actual
    if wf != af or wd != ad or wc != ac:
        return False
    if wc == "*":
        return True
    actual_tbl = source_aliases.get(at, at) if at else ""
    if wt and actual_tbl and wt != actual_tbl:
        return False
    return True


def _resolve_single_source(sel: exp.Select) -> tuple[str | None, dict[str, str], str | None]:
    """Return (table_name_lower, alias_to_table_map, error_reason)."""
    from_clause = sel.args.get("from_") or sel.args.get("from")
    joins = sel.args.get("joins") or []
    if from_clause is None:
        return None, {}, "missing_from"
    if joins:
        return None, {}, "unexpected_join"
    src = from_clause.this
    if not isinstance(src, exp.Table) or not src.name:
        return None, {}, "non_table_source"
    real = src.name.casefold()
    alias = (src.alias_or_name or src.name).casefold()
    return real, {real: real, alias: real}, None


def prove_grouped_threshold(
    ctx: ProofContext,
    *,
    required_group_count: int = 1,
    obligation_id: str = "h1",
    expected_source: str | None = None,
    expected_groups: list[tuple[str, str]] | None = None,
    expected_predicates: list[dict[str, Any]] | None = None,
    expected_aggregates: list[dict[str, Any]] | None = None,
    expected_having: list[dict[str, Any]] | None = None,
    expected_result_distinct: bool = False,
) -> Proof:
    """Verify grouped aggregate + HAVING against complete source, population, projection, and threshold obligations."""
    outer = ctx.outer_facts()
    if outer is None or not ctx.scopes:
        return Proof(
            status="unknown",
            rule_id="grain.group_threshold.v1",
            obligation_id=obligation_id,
            scope_id="none",
            witness={"reason": "no_outer_scope"},
        )
    if outer.has_correlated_scalar:
        return Proof(
            status="disproved",
            rule_id="grain.group_threshold.v1",
            obligation_id=obligation_id,
            scope_id=outer.scope_id,
            facts={"shape": "correlated_scalar", "has_group_by": outer.has_group_by, "has_having": outer.has_having},
            witness={"shape": "correlated_scalar", "unproved": ["one_row_per_key", "same_population"]},
        )
    if not (outer.has_group_by and outer.has_having and outer.group_key_count >= max(1, required_group_count)):
        return Proof(
            status="unknown",
            rule_id="grain.group_threshold.v1",
            obligation_id=obligation_id,
            scope_id=outer.scope_id,
            facts={"has_group_by": outer.has_group_by, "has_having": outer.has_having, "group_key_count": outer.group_key_count},
            witness={"reason": "missing_group_or_having"},
        )

    has_obligations = any(
        x is not None for x in (expected_source, expected_groups, expected_predicates, expected_aggregates, expected_having)
    )
    if not has_obligations:
        return Proof(
            status="unknown",
            rule_id="grain.group_threshold.v1",
            obligation_id=obligation_id,
            scope_id=outer.scope_id,
            facts={"shape_only": True, "shape_matches": True, "group_key_count": outer.group_key_count, "has_having": True},
            witness={"reason": "shape_only_missing_obligations"},
        )

    sel = ctx.scopes[-1].expression
    if not isinstance(sel, exp.Select):
        return Proof(
            status="unknown",
            rule_id="grain.group_threshold.v1",
            obligation_id=obligation_id,
            scope_id=outer.scope_id,
            witness={"reason": "outer_not_select"},
        )
    if sel.args.get("with_") or sel.args.get("with"):
        return Proof(
            status="unknown",
            rule_id="grain.group_threshold.v1",
            obligation_id=obligation_id,
            scope_id=outer.scope_id,
            witness={"reason": "unsupported_cte_shape"},
        )

    # 0. Exact single-table source resolution
    actual_source, src_aliases, src_err = _resolve_single_source(sel)
    if src_err is not None or actual_source is None:
        return Proof(
            status="unknown" if src_err in {"non_table_source"} else "disproved",
            rule_id="grain.group_threshold.v1",
            obligation_id=obligation_id,
            scope_id=outer.scope_id,
            witness={"reason": src_err or "missing_source"},
        )
    inferred_sources = {
        str(t).casefold()
        for t in (
            ([expected_source] if expected_source else [])
            + [g[0] for g in (expected_groups or ()) if g and g[0]]
            + [str(p.get("table") or "") for p in (expected_predicates or ()) if p.get("table")]
            + [str(a.get("table") or "") for a in (expected_aggregates or ()) if a.get("table")]
            + [str((h.get("column") or {}).get("table") or "") for h in (expected_having or ()) if isinstance(h.get("column"), dict) and (h.get("column") or {}).get("table")]
        )
        if t
    }
    if len(inferred_sources) > 1:
        return Proof(
            status="unknown",
            rule_id="grain.group_threshold.v1",
            obligation_id=obligation_id,
            scope_id=outer.scope_id,
            witness={"reason": "multiple_expected_sources", "sources": sorted(inferred_sources)},
        )
    want_source = next(iter(inferred_sources), None)
    if want_source and actual_source != want_source:
        return Proof(
            status="disproved",
            rule_id="grain.group_threshold.v1",
            obligation_id=obligation_id,
            scope_id=outer.scope_id,
            witness={"reason": "source_mismatch", "expected": want_source, "actual": actual_source},
        )

    if expected_result_distinct and not bool(sel.args.get("distinct")):
        return Proof(
            status="disproved",
            rule_id="grain.group_threshold.v1",
            obligation_id=obligation_id,
            scope_id=outer.scope_id,
            witness={"reason": "missing_result_distinct"},
        )

    # 1. COMPLETE GROUP BY key identities (no missing or extra keys; source role checked)
    if expected_groups is not None:
        actual_groups: list[tuple[str, str]] = []
        grp_clause = sel.args.get("group")
        for gexpr in (grp_clause.expressions if isinstance(grp_clause, exp.Group) else ()):
            if not isinstance(gexpr, exp.Column):
                return Proof(
                    status="unknown",
                    rule_id="grain.group_threshold.v1",
                    obligation_id=obligation_id,
                    scope_id=outer.scope_id,
                    witness={"reason": "non_column_group_key"},
                )
            gtbl = src_aliases.get((gexpr.table or "").casefold(), (gexpr.table or "").casefold()) if gexpr.table else actual_source
            if gtbl != actual_source:
                return Proof(
                    status="disproved",
                    rule_id="grain.group_threshold.v1",
                    obligation_id=obligation_id,
                    scope_id=outer.scope_id,
                    witness={"reason": "group_source_mismatch", "table": gtbl},
                )
            actual_groups.append((gtbl, gexpr.name.casefold()))
        want_groups = [(str(t).casefold(), str(c).casefold()) for t, c in expected_groups]
        if sorted(actual_groups) != sorted(want_groups):
            return Proof(
                status="disproved",
                rule_id="grain.group_threshold.v1",
                obligation_id=obligation_id,
                scope_id=outer.scope_id,
                witness={"reason": "group_key_mismatch", "expected": want_groups, "actual": actual_groups},
            )

    # 2. COMPLETE WHERE predicate set (reject extra unrequested filters AND missing/altered filters!)
    if expected_predicates is not None:
        where_clause = sel.args.get("where")
        conjuncts, has_bad_conn = _split_and(where_clause.this if isinstance(where_clause, exp.Where) else None)
        if has_bad_conn:
            return Proof(
                status="unknown",
                rule_id="grain.group_threshold.v1",
                obligation_id=obligation_id,
                scope_id=outer.scope_id,
                witness={"reason": "unsupported_where_connective"},
            )
        actual_preds: list[tuple[str, str, str, Any]] = []
        for cexpr in conjuncts:
            matched = False
            for cls, op_sym in _CMP_OPS:
                if isinstance(cexpr, cls) and isinstance(cexpr.this, exp.Column):
                    ptbl = src_aliases.get((cexpr.this.table or "").casefold(), (cexpr.this.table or "").casefold()) if cexpr.this.table else actual_source
                    val = _literal_value(cexpr.expression)
                    if not isinstance(val, (bool, int, float, str)):
                        return Proof(
                            status="unknown",
                            rule_id="grain.group_threshold.v1",
                            obligation_id=obligation_id,
                            scope_id=outer.scope_id,
                            witness={"reason": "unsupported_where_rhs"},
                        )
                    actual_preds.append((ptbl, cexpr.this.name.casefold(), op_sym, val))
                    matched = True
                    break
            if not matched:
                return Proof(
                    status="unknown",
                    rule_id="grain.group_threshold.v1",
                    obligation_id=obligation_id,
                    scope_id=outer.scope_id,
                    witness={"reason": "unsupported_where_predicate"},
                )
        if len(actual_preds) != len(expected_predicates):
            return Proof(
                status="disproved",
                rule_id="grain.group_threshold.v1",
                obligation_id=obligation_id,
                scope_id=outer.scope_id,
                witness={"reason": "predicate_count_mismatch", "expected": len(expected_predicates), "actual": len(actual_preds)},
            )
        used_p = [False] * len(actual_preds)
        for ep in expected_predicates:
            wt = str(ep.get("table") or actual_source).casefold()
            wc = str(ep.get("column") or "").casefold()
            wop = str(ep.get("operator") or "").casefold()
            wval = ep.get("value")
            hit = next(
                (i for i, (at, ac, aop, av) in enumerate(actual_preds)
                 if not used_p[i] and at == wt and ac == wc and aop == wop and _values_equal(wval, av)),
                None,
            )
            if hit is None:
                return Proof(
                    status="disproved",
                    rule_id="grain.group_threshold.v1",
                    obligation_id=obligation_id,
                    scope_id=outer.scope_id,
                    witness={"reason": "missing_or_altered_predicate", "missing": {"table": wt, "column": wc, "operator": wop}},
                )
            used_p[hit] = True

    # 3. COMPLETE visible SELECT projection multiplicity (group keys + expected aggregates — no extra/dup cols!)
    if expected_aggregates is not None:
        actual_proj_cols: list[tuple[str, str]] = []
        actual_aggs: list[tuple[str, bool, str, str]] = []
        for proj in sel.expressions:
            target = proj.this if isinstance(proj, exp.Alias) else proj
            sig = _extract_agg_sig(target)
            if sig is not None:
                actual_aggs.append(sig)
            elif isinstance(target, exp.Column):
                ctbl = src_aliases.get((target.table or "").casefold(), (target.table or "").casefold()) if target.table else actual_source
                actual_proj_cols.append((ctbl, target.name.casefold()))
            else:
                return Proof(
                    status="unknown",
                    rule_id="grain.group_threshold.v1",
                    obligation_id=obligation_id,
                    scope_id=outer.scope_id,
                    witness={"reason": "unsupported_select_projection"},
                )
        if expected_groups is not None:
            want_g_pairs = sorted((str(t).casefold(), str(c).casefold()) for t, c in expected_groups)
            if sorted(actual_proj_cols) != want_g_pairs:
                return Proof(
                    status="disproved",
                    rule_id="grain.group_threshold.v1",
                    obligation_id=obligation_id,
                    scope_id=outer.scope_id,
                    witness={"reason": "projection_group_multiplicity_mismatch", "expected": want_g_pairs, "actual": actual_proj_cols},
                )
        if len(actual_aggs) != len(expected_aggregates):
            return Proof(
                status="disproved",
                rule_id="grain.group_threshold.v1",
                obligation_id=obligation_id,
                scope_id=outer.scope_id,
                witness={"reason": "aggregate_count_mismatch", "expected": len(expected_aggregates), "actual": len(actual_aggs)},
            )
        used_a = [False] * len(actual_aggs)
        for ea in expected_aggregates:
            want_sig = _expected_agg_tuple(ea, actual_source)
            hit = None if want_sig is None else next(
                (i for i, asig in enumerate(actual_aggs) if not used_a[i] and _agg_sig_matches(want_sig, asig, src_aliases)),
                None,
            )
            if hit is None:
                return Proof(
                    status="disproved",
                    rule_id="grain.group_threshold.v1",
                    obligation_id=obligation_id,
                    scope_id=outer.scope_id,
                    witness={"reason": "aggregate_mismatch", "expected": want_sig, "actual": actual_aggs},
                )
            used_a[hit] = True

    # 4. COMPLETE HAVING conjunct set (no missing, altered, or extra unrequested thresholds!)
    if expected_having is not None:
        hav_clause = sel.args.get("having")
        h_conjuncts, h_bad = _split_and(hav_clause.this if isinstance(hav_clause, exp.Having) else None)
        if h_bad:
            return Proof(
                status="unknown",
                rule_id="grain.group_threshold.v1",
                obligation_id=obligation_id,
                scope_id=outer.scope_id,
                witness={"reason": "unsupported_having_connective"},
            )
        actual_having: list[tuple[tuple[str, bool, str, str], str, Any]] = []
        for hc in h_conjuncts:
            matched = False
            for cls, op_sym in _CMP_OPS:
                if isinstance(hc, cls) and op_sym != "like":
                    sig = _extract_agg_sig(hc.this)
                    val = _literal_value(hc.expression)
                    if sig is None or not isinstance(val, (int, float)) or isinstance(val, bool):
                        return Proof(
                            status="unknown",
                            rule_id="grain.group_threshold.v1",
                            obligation_id=obligation_id,
                            scope_id=outer.scope_id,
                            witness={"reason": "unsupported_having_predicate"},
                        )
                    actual_having.append((sig, op_sym, val))
                    matched = True
                    break
            if not matched:
                return Proof(
                    status="unknown",
                    rule_id="grain.group_threshold.v1",
                    obligation_id=obligation_id,
                    scope_id=outer.scope_id,
                    witness={"reason": "unsupported_having_expression"},
                )
        if len(actual_having) != len(expected_having):
            return Proof(
                status="disproved",
                rule_id="grain.group_threshold.v1",
                obligation_id=obligation_id,
                scope_id=outer.scope_id,
                witness={"reason": "having_count_mismatch", "expected": len(expected_having), "actual": len(actual_having)},
            )
        used_h = [False] * len(actual_having)
        for eh in expected_having:
            want_sig = _expected_agg_tuple(eh, actual_source)
            want_op = str(eh.get("operator") or "")
            want_thr = eh.get("threshold")
            hit = None if want_sig is None else next(
                (i for i, (asig, aop, av) in enumerate(actual_having)
                 if not used_h[i] and _agg_sig_matches(want_sig, asig, src_aliases) and aop == want_op and _values_equal(want_thr, av)),
                None,
            )
            if hit is None:
                return Proof(
                    status="disproved",
                    rule_id="grain.group_threshold.v1",
                    obligation_id=obligation_id,
                    scope_id=outer.scope_id,
                    witness={"reason": "having_mismatch", "expected": {"agg": want_sig, "op": want_op, "threshold": want_thr}},
                )
            used_h[hit] = True

    return Proof(
        status="proved",
        rule_id="grain.group_threshold.v1",
        obligation_id=obligation_id,
        scope_id=outer.scope_id,
        facts={
            "shape_only": False,
            "source": actual_source,
            "group_key_count": outer.group_key_count,
            "has_having": True,
            "predicates_checked": len(expected_predicates or ()),
            "aggregates_checked": len(expected_aggregates or ()),
            "having_checked": len(expected_having or ()),
        },
    )
