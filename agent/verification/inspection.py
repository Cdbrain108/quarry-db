"""Independent SQLGlot AST verification for deterministic inspection probes."""

from __future__ import annotations

import sqlglot
from sqlglot import exp

from safety.sql_guard import check


def _collect_union_arms(node: exp.Expression) -> tuple[list[exp.Expression], bool]:
    """Flatten nested UNION/UNION ALL left-to-right and report whether any arm used distinct UNION."""
    if isinstance(node, exp.Union):
        has_distinct = bool(node.args.get("distinct"))
        left_arms, l_dist = _collect_union_arms(node.this)
        right_arms, r_dist = _collect_union_arms(node.expression)
        return left_arms + right_arms, (has_distinct or l_dist or r_dist)
    return [node], False


def _cte_table_and_keys(cte_expr: exp.Expression) -> tuple[str | None, list[str] | None]:
    if not isinstance(cte_expr, exp.Select):
        return None, None
    if cte_expr.args.get("joins") or cte_expr.args.get("where") or cte_expr.args.get("having"):
        return None, None
    from_clause = cte_expr.args.get("from_")
    if from_clause is None or not isinstance(from_clause.this, exp.Table):
        return None, None
    tbl_name = from_clause.this.name
    grp = cte_expr.args.get("group")
    if grp is None or not grp.expressions:
        return tbl_name, []
    keys = []
    for g in grp.expressions:
        inner = g.unnest()
        if not isinstance(inner, exp.Column):
            return tbl_name, None
        keys.append(inner.name.casefold())
    return tbl_name, keys


def _arm_tag(arm: exp.Expression) -> int | None:
    if not isinstance(arm, exp.Select) or not arm.selects:
        return None
    first = arm.selects[0].unalias().unnest()
    if isinstance(first, exp.Literal) and first.is_int:
        try:
            return int(first.this)
        except ValueError:
            return None
    return None


def verify_inspection_sql(
    sql_text: str,
    schema: dict,
    *,
    expected_tables: tuple[str, ...],
    job_kind: str,
    key_pairs: list[tuple[str, str]] | None = None,
    dialect: str = "sqlite",
    target_schema: str | None = None,
) -> tuple[bool, str | None]:
    """Independently verify exact probe shape, tables, keys, tags, NULL handling, and read-only safety."""
    if dialect == "postgres" and not target_schema:
        return False, "PostgreSQL inspection verification requires an explicit target_schema."
    guard = check([sql_text], schema, dialect=dialect, target_schema=target_schema)
    if not guard.ok:
        return False, guard.error
    if guard.risk != "read":
        return False, f"Inspection probe must be read-only (got risk={guard.risk})."
    try:
        tree = sqlglot.parse_one(sql_text, read=dialect)
    except Exception as exc:
        return False, f"Could not parse inspection SQL: {exc}"

    allowed_tables = {t.casefold() for t in expected_tables}
    ctes = list(tree.find_all(exp.CTE))
    cte_map = {cte.alias_or_name.casefold(): cte.this for cte in ctes if cte.alias_or_name}
    referenced = {
        tbl.name.casefold()
        for tbl in tree.find_all(exp.Table)
        if tbl.name and tbl.name.casefold() not in cte_map
    }
    unexpected = referenced - allowed_tables
    if unexpected:
        return False, f"Inspection probe referenced unauthorized tables: {sorted(unexpected)}"
    if not referenced:
        return False, "Inspection probe did not reference any authorized source table."

    if job_kind == "join_profile":
        if len(expected_tables) != 2 or referenced != allowed_tables:
            return False, "Join histogram probe must reference both expected tables."
        arms, has_distinct_union = _collect_union_arms(tree)
        if has_distinct_union:
            return False, "Join histogram probe must use UNION ALL (not deduplicating UNION)."
        if len(arms) != 3:
            return False, f"Join histogram probe must contain exactly three UNION ALL arms (got {len(arms)})."
        tags = [_arm_tag(a) for a in arms]
        if tags != [0, 1, 2]:
            return False, f"Join histogram arms must have literal tags [0, 1, 2] (got {tags})."
        if len(ctes) != 2:
            return False, "Join histogram probe must define exactly two frequency CTEs."
        left_cte, right_cte = ctes[0].this, ctes[1].this
        lt_actual, lk_actual = _cte_table_and_keys(left_cte)
        rt_actual, rk_actual = _cte_table_and_keys(right_cte)
        if lt_actual is None or rt_actual is None:
            return False, "Join histogram CTEs must be unfiltered single-table GROUP BY queries."
        if lt_actual.casefold() != expected_tables[0].casefold() or rt_actual.casefold() != expected_tables[1].casefold():
            return False, f"Join histogram CTE tables ({lt_actual}, {rt_actual}) do not match bound orientation {expected_tables}."
        if key_pairs is not None:
            expected_l = [a.casefold() for a, _ in key_pairs]
            expected_r = [b.casefold() for _, b in key_pairs]
            if lk_actual != expected_l or rk_actual != expected_r:
                return False, f"Join histogram keys ({lk_actual}, {rk_actual}) do not match bound key_pairs ({expected_l}, {expected_r})."
        # Require NULL check expressions in both total arms (arms 0 & 1)
        for arm_idx in (0, 1):
            if not any(isinstance(n, exp.Is) and isinstance(n.expression, exp.Null) for n in arms[arm_idx].find_all(exp.Is)):
                return False, f"Histogram total arm {arm_idx} is missing NULL key handling."
        # Require exact INNER JOIN equality predicate in arm 2 matching key count
        arm2_joins = list(arms[2].find_all(exp.Join)) if isinstance(arms[2], exp.Select) else []
        if len(arm2_joins) != 1 or (arm2_joins[0].args.get("kind") or "").upper() not in {"INNER", ""}:
            return False, "Histogram frequency arm must contain exactly one INNER JOIN."
        on_expr = arm2_joins[0].args.get("on")
        eq_nodes = list(on_expr.find_all(exp.EQ)) if on_expr is not None else []
        if key_pairs is not None and len(eq_nodes) != len(key_pairs):
            return False, f"Histogram INNER JOIN predicate has {len(eq_nodes)} equality checks; expected {len(key_pairs)}."
        return True, None

    if job_kind == "cross_count":
        if len(expected_tables) != 2 or referenced != allowed_tables:
            return False, "Cross-count probe must reference both expected tables."
        arms, has_distinct_union = _collect_union_arms(tree)
        if has_distinct_union:
            return False, "Cross-count probe must use UNION ALL."
        if len(arms) != 2 or [_arm_tag(a) for a in arms] != [0, 1]:
            return False, "Cross-count probe must contain exactly two UNION ALL arms tagged [0, 1]."
        for idx, arm in enumerate(arms):
            if not isinstance(arm, exp.Select) or arm.args.get("where") or arm.args.get("joins"):
                return False, f"Cross-count arm {idx} must be an unfiltered single-table COUNT(*)."
            fc = arm.args.get("from_")
            if fc is None or not isinstance(fc.this, exp.Table) or fc.this.name.casefold() != expected_tables[idx].casefold():
                return False, f"Cross-count arm {idx} does not match expected table `{expected_tables[idx]}`."
        return True, None

    if job_kind == "grain_example":
        if not isinstance(tree, exp.Select):
            return False, "Grain example probe must be a single SELECT statement."
        if tree.args.get("limit") is None:
            return False, "Grain example probe must include a row LIMIT."
        return True, None

    return False, f"Unknown inspection job kind: {job_kind}"
