"""Local cardinality proofs for aggregation and final projection."""

from sqlglot import exp
from sqlglot.optimizer.scope import Scope, walk_in_scope


def missing_outputs(root, required, derived_expressions):
    """Follow returned fields, excluding aggregate inputs used only for ordering or eligibility."""
    def _unwrap(node):
        node = node.unnest()
        while isinstance(node, (exp.Round, exp.Cast, exp.Coalesce, exp.Filter, exp.Nullif)):
            node = node.this.unnest()
        return node

    def _is_hundred(node):
        n = _unwrap(node)
        return isinstance(n, exp.Literal) and n.is_number and float(n.this) == 100.0

    def _has_agg(node, agg_types):
        return any(isinstance(sub, agg_types) for sub in node.find_all(agg_types))

    def _classify_ratio(left, right):
        l_raw, r_raw = _unwrap(left), _unwrap(right)
        if isinstance(l_raw, exp.Sum) and isinstance(r_raw, exp.Count):
            return "AVG"
        is_pct_num = (
            isinstance(l_raw, exp.Mul)
            and any(_is_hundred(arg) for arg in (l_raw.left, l_raw.right))
        )
        if is_pct_num and (_has_agg(r_raw, (exp.Count, exp.Sum)) or isinstance(r_raw, (exp.Subquery, exp.Column))):
            return "PCT"
        if isinstance(l_raw, (exp.Count, exp.Sum)) and (
            isinstance(r_raw, (exp.Count, exp.Sum, exp.Subquery))
        ):
            return "PCT"
        return None

    def metric(scope, node, seen):
        node = node.unnest()
        while isinstance(node, (exp.Round, exp.Cast, exp.Coalesce, exp.Filter)):
            node = node.this.unnest()
        if isinstance(node, exp.Count):
            return "COUNT_DISTINCT" if isinstance(node.this, exp.Distinct) else "COUNT"
        if isinstance(node, exp.Avg):
            return "AVG"
        if isinstance(node, exp.Sum):
            return "SUM"
        if isinstance(node, exp.Mul):
            if _is_hundred(node.left) and isinstance(_unwrap(node.right), exp.Div):
                div = _unwrap(node.right)
                if _classify_ratio(div.left, div.right) in {"PCT", "AVG"}:
                    return "PCT"
            if _is_hundred(node.right) and isinstance(_unwrap(node.left), exp.Div):
                div = _unwrap(node.left)
                if _classify_ratio(div.left, div.right) in {"PCT", "AVG"}:
                    return "PCT"
        if isinstance(node, exp.Div):
            ratio_kind = _classify_ratio(node.left, node.right)
            if ratio_kind:
                return ratio_kind
        if isinstance(node, exp.Column):
            sources = list(derived_expressions(scope, node, seen))
            if len(sources) == 1:
                return metric(*sources[0])
        return None

    found = {metric(root, item.unalias(), {root}) for item in root.expression.selects}
    return [name for name in required if name not in found]


def grouped_source_with_total(scope: Scope) -> Scope | None:
    """A global aggregate on the same grouped CTE contributes exactly one row.

    This proof is only for group cardinality. Do not unwrap joins in predicate,
    projection, aggregate lineage or ordering checks.
    """
    query = scope.expression
    joins = query.args.get("joins") or []
    if (len(joins) != 1 or len(scope.selected_sources) != 2 or joins[0].kind != "CROSS"
            or any(joins[0].args.get(k) for k in ("on", "using", "side", "method"))
            or any(query.args.get(k) for k in ("group", "having", "qualify", "where", "distinct"))
            or any(isinstance(n, (exp.AggFunc, exp.UDTF, exp.Explode))
                   for item in query.selects for n in walk_in_scope(item))):
        return None
    sources = [source for _, source in scope.selected_sources.values()]
    if not all(isinstance(s, Scope) and isinstance(s.expression, exp.Select) for s in sources):
        return None
    grouped = [s for s in sources if s.expression.args.get("group")]
    if len(grouped) != 1:
        return None
    detail = grouped[0]
    total = next(s for s in sources if s is not detail)
    scalar = total.expression
    if (len(scalar.selects) != 1 or len(total.selected_sources) != 1
            or next(iter(total.selected_sources.values()))[1] is not detail
            or any(scalar.args.get(k) for k in ("having", "qualify", "limit", "offset", "where", "joins"))):
        return None
    agg = scalar.selects[0].unalias().unnest()
    if not isinstance(agg, exp.Sum) or not isinstance(agg.this, exp.Column):
        return None
    # The total must actually sum a grouped metric, not a label or a constant.
    matches = [item.unalias().unnest() for item in detail.expression.selects
               if item.alias_or_name.casefold() == agg.this.name.casefold()]
    return detail if len(matches) == 1 and isinstance(matches[0], (exp.Sum, exp.Count)) else None


def returns_group_percentage(root, detail, percentage_ratio):
    """The displayed numerator must be the exact grouped field summed by the denominator."""
    total = next(s for _, s in root.selected_sources.values() if s is not detail)
    projection = total.expression.selects[0]
    field = projection.unalias().unnest().this.name

    def references(node, source, name):
        if not isinstance(node, exp.Column) or node.name.casefold() != name.casefold():
            return False
        candidates = [s for alias, (_, s) in root.selected_sources.items()
                      if (not node.table or node.table.casefold() == alias.casefold())
                      and any(item.alias_or_name.casefold() == name.casefold() for item in s.expression.selects)]
        return candidates == [source]

    for item in root.expression.selects:
        ratio = percentage_ratio(root, item.unalias(), None, False, {root})
        if not ratio or ratio[0] is not root:
            continue
        division = ratio[1]
        denominator = division.right.unnest()
        if isinstance(denominator, exp.Nullif) and denominator.expression.is_int and denominator.expression.this == "0":
            denominator = denominator.this.unnest()
        if references(denominator, total, projection.alias_or_name) and any(
            references(arg.unnest(), detail, field) for arg in division.left.unnest().iter_expressions()
        ):
            return True
    return False


def fact_product_mean(scope, agg, schema, child, parent, owner, non_null, numeric):
    """Prove a direct row product averaged over its fact rows, without plan hints.

    Caller has proved the declared FK equality and uniqueness of its target.
    Reject extra sources, nested projections and non-fact denominators.
    """
    if (not isinstance(agg, (exp.Sum, exp.Avg)) or len(scope.selected_sources) != 2
            or not all(isinstance(src, exp.Table) for _, src in scope.selected_sources.values())):
        return False
    product = agg.this.unnest()
    if not isinstance(product, exp.Mul):
        return False
    args = [product.left.unnest(), product.right.unnest()]
    if not all(isinstance(arg, exp.Column) for arg in args):
        return False
    fields = [owner(scope, arg, schema) for arg in args]
    if (not all(field and numeric(schema, *field) for field in fields)
            or {field[0] for field in fields} != {child, parent}):
        return False
    for table, name in fields:
        if (any(col.get("pk") and col["name"] == name for col in schema[table]["columns"])
                or any(fk["from"] == name for fk in schema[table].get("foreign_keys", []))):
            return False
    if isinstance(agg, exp.Avg):
        return True
    if any(join.side for join in scope.expression.args.get("joins") or []) or not all(
        non_null(schema, field) for field in fields
    ):
        return False
    ratio = agg.parent
    while isinstance(ratio, (exp.Paren, exp.Cast)):
        ratio = ratio.parent
    if not isinstance(ratio, exp.Div) or ratio.this.unnest().find(exp.Sum) is not agg:
        return False
    count = ratio.expression.unnest()
    if isinstance(count, exp.Nullif) and count.expression.is_int and count.expression.this == "0":
        count = count.this.unnest()
    if not isinstance(count, exp.Count):
        return False
    if isinstance(count.this, exp.Star):
        return True
    key = owner(scope, count.this, schema) if isinstance(count.this, exp.Column) else None
    return bool(key and key[0] == child and non_null(schema, key))
