"""General SQL join planning, connectivity proof, Cartesian guard, and SQLite outer-join AST rewrites."""

from __future__ import annotations

import re
from typing import Any

from sqlglot import exp, parse_one

_CROSS_DIRECTIVE_RE = re.compile(
    r"\b(?:cross\s+join|cartesian\s+(?:product|join)|every\s+combination|"
    r"all\s+(?:possible\s+)?pairs?\s+of|pair\s+every\b|combine\s+every\s+\w+\s+with\s+every)\b",
    re.I,
)
_RIGHT_DIRECTIVE_RE = re.compile(r"\bright\s+(?:outer\s+)?join\b", re.I)
_FULL_DIRECTIVE_RE = re.compile(
    r"\bfull\s+(?:outer\s+)?join\b|\b(?:unmatched|all)\s+rows?\s+from\s+both\b|\bpreserve\s+both\s+(?:sides|tables)\b",
    re.I,
)
_LEFT_DIRECTIVE_RE = re.compile(
    r"\bleft\s+(?:outer\s+)?join\b|\bincluding\s+(?:those|ones|rows|entities)\s+with\s+(?:no|zero)\b|"
    r"\beven\s+(?:if|when|with)\s+no\b|\bpreserve\s+all\b",
    re.I,
)
_SELF_JOIN_DIRECTIVE_RE = re.compile(
    r"\b(?:self[\s-]join|same\s+table|managers?|supervisors?|reports\s+to|"
    r"parent\s+\w+\s+and\s+(?:child|sub\w*)|pairs?\s+of\s+\w+\s+(?:in|with|from|under)\s+the\s+same)\b",
    re.I,
)

_ID_COL_SUFFIX_RE = re.compile(r"^(?:[a-z][a-z0-9_]*_?(?:id|key|code)|.*Id)$")


def detect_join_directives(request: str) -> dict[str, bool]:
    """Detect explicit natural-language join semantics without schema hardcoding."""
    txt = str(request or "")
    return {
        "cross": bool(_CROSS_DIRECTIVE_RE.search(txt)),
        "right": bool(_RIGHT_DIRECTIVE_RE.search(txt)),
        "full": bool(_FULL_DIRECTIVE_RE.search(txt)),
        "left": bool(_LEFT_DIRECTIVE_RE.search(txt)),
        "self_join": bool(_SELF_JOIN_DIRECTIVE_RE.search(txt)),
    }


def _non_index_tables(schema: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    return {
        name: meta
        for name, meta in (schema or {}).items()
        if isinstance(meta, dict) and meta.get("kind") != "index"
    }


def _unique_columns(schema: dict[str, Any], non_index: dict[str, dict[str, Any]]) -> dict[str, set[str]]:
    uniq: dict[str, set[str]] = {t: set() for t in non_index}
    for tbl, meta in non_index.items():
        for c in meta.get("columns") or []:
            if c.get("pk") and c.get("name"):
                uniq[tbl].add(str(c["name"]).casefold())
    for idx_meta in (schema or {}).values():
        if not isinstance(idx_meta, dict) or idx_meta.get("kind") != "index" or not idx_meta.get("unique"):
            continue
        tbl = idx_meta.get("table")
        cols = [str(c).casefold() for c in (idx_meta.get("columns") or []) if c]
        if tbl in uniq and len(cols) == 1:
            uniq[tbl].add(cols[0])
    return uniq


def schema_connectivity_graph(
    schema: dict[str, Any] | None,
    *,
    db_path: Any = None,
) -> dict[str, list[tuple[str, str]]]:
    """Build undirected connectivity graph across schema tables via declared FKs or verified/unique key matches."""
    non_index = _non_index_tables(schema)
    adj: dict[str, list[tuple[str, str]]] = {t: [] for t in non_index}
    seen_edges: set[tuple[str, str, str]] = set()
    by_cf = {t.casefold(): t for t in non_index}

    def _add_edge(a: str, b: str, label: str) -> None:
        if a == b:
            return
        pair = (a, b, label)
        rev = (b, a, label)
        if pair not in seen_edges:
            seen_edges.add(pair)
            adj.setdefault(a, []).append((b, label))
        if rev not in seen_edges:
            seen_edges.add(rev)
            adj.setdefault(b, []).append((a, label))

    for tbl, meta in non_index.items():
        for fk in meta.get("foreign_keys") or []:
            parent = by_cf.get(str(fk.get("table") or "").casefold())
            from_col = fk.get("from")
            to_col = fk.get("to")
            if not parent or not from_col:
                continue
            if not to_col:
                pks = [c["name"] for c in (non_index[parent].get("columns") or []) if c.get("pk")]
                to_col = pks[0] if len(pks) == 1 else "pk"
            _add_edge(tbl, parent, f"{tbl}.{from_col} = {parent}.{to_col}")

    # Shared unique/PK/FK-shaped identifiers for FK-less schemas (exclude generic lone 'id').
    uniq = _unique_columns(schema or {}, non_index)
    col_owners: dict[str, list[tuple[str, str]]] = {}
    for tbl, meta in non_index.items():
        for c in meta.get("columns") or []:
            cname = str(c.get("name") or "")
            if cname:
                col_owners.setdefault(cname.casefold(), []).append((tbl, cname))

    for col_cf, owners in col_owners.items():
        if len(owners) < 2 or col_cf == "id":
            continue
        is_key_shaped = bool(_ID_COL_SUFFIX_RE.match(owners[0][1]))
        has_unique_owner = any(col_cf in uniq.get(t, ()) for t, _ in owners)
        if not (has_unique_owner or is_key_shaped):
            continue
        for i, (t1, c1) in enumerate(owners):
            for t2, c2 in owners[i + 1 :]:
                if has_unique_owner and not (col_cf in uniq.get(t1, ()) or col_cf in uniq.get(t2, ()) or is_key_shaped):
                    continue
                _add_edge(t1, t2, f"{t1}.{c1} = {t2}.{c2}")

    # Last-resort cached verified relationships when db_path is supplied
    if db_path is not None and len(non_index) <= 12:
        try:
            from db.relationships import resolve_metric_relationship

            tbl_list = sorted(non_index)
            for i, t1 in enumerate(tbl_list):
                if adj.get(t1):
                    continue
                for t2 in tbl_list[i + 1 :]:
                    link = resolve_metric_relationship(schema, t1, t2, db_path=db_path)
                    if link:
                        _add_edge(
                            link["fact_table"],
                            link["entity_table"],
                            f"{link['fact_table']}.{link['fact_column']} = {link['entity_table']}.{link['entity_column']}",
                        )
        except Exception:
            pass

    return adj


def check_schema_join_connectivity(
    tables: list[str] | set[str],
    schema: dict[str, Any] | None,
    *,
    allow_cross: bool = False,
    db_path: Any = None,
) -> tuple[bool, str | None, list[str]]:
    """Verify tables belong to a single connected schema graph unless CROSS JOIN was requested."""
    non_index = _non_index_tables(schema)
    by_cf = {t.casefold(): t for t in non_index}
    resolved: list[str] = []
    for raw in tables:
        real = by_cf.get(str(raw or "").casefold())
        if real and real not in resolved:
            resolved.append(real)
    if len(resolved) < 2 or allow_cross:
        return True, None, []

    adj = schema_connectivity_graph(schema, db_path=db_path)
    anchor = resolved[0]
    hints: list[str] = []
    for target in resolved[1:]:
        queue: list[tuple[str, list[tuple[str, str]]]] = [(anchor, [])]
        visited = {anchor}
        found: list[tuple[str, str]] | None = None
        while queue:
            cur, path = queue.pop(0)
            if cur == target:
                found = path
                break
            for nxt, edge in adj.get(cur, ()):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, [*path, (nxt, edge)]))
        if found is None:
            return (
                False,
                f"No join path connects `{anchor}` and `{target}` in this schema without an unrequested Cartesian join.",
                [],
            )
        if len(found) >= 2:
            hops = " -> ".join([anchor, *(step_tbl for step_tbl, _ in found)])
            conds = ", ".join(edge for _, edge in found)
            hints.append(f"{hops} ({conds})")
    return True, None, hints


def _is_helper_grid_or_scalar_cte(cte: exp.CTE) -> bool:
    """True for 1-col DISTINCT grids (e.g. concurrent instant ticks) or ungrouped 1-row scalar aggregate CTEs."""
    query = cte.this
    if not isinstance(query, exp.Select):
        return False
    projs = list(query.expressions or ())
    if len(projs) == 1:
        if query.args.get("distinct") is not None:
            return True
        if not query.args.get("group") and any(isinstance(n, exp.AggFunc) for n in projs[0].walk()):
            return True
    return False


def _col_aliases_from_predicates(node: exp.Expression | None) -> list[tuple[str | None, str | None]]:
    """Collect cross-source column comparisons (left_alias, right_alias) from conjunctive/general conditions."""
    if node is None:
        return []
    pairs: list[tuple[str | None, str | None]] = []
    for cmp_node in node.find_all((exp.EQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.NEQ)):
        left_cols = [c for c in cmp_node.left.find_all(exp.Column)] if cmp_node.left else []
        right_cols = [c for c in cmp_node.right.find_all(exp.Column)] if cmp_node.right else []
        if not left_cols or not right_cols:
            continue
        for lc in left_cols:
            for rc in right_cols:
                la = lc.table.lower() if lc.table else None
                ra = rc.table.lower() if rc.table else None
                if la != ra or (la is None and ra is None):
                    pairs.append((la, ra))
    return pairs


def unrequested_cartesian_join_error(
    expressions: list[exp.Expression],
    schema: dict[str, Any] | None,
    request: str,
) -> str | None:
    """Reject accidental CROSS JOIN / unjoined comma-joins / constant ON joins unless requested."""
    if detect_join_directives(request)["cross"]:
        return None
    non_index = _non_index_tables(schema)
    base_cf = {t.casefold(): t for t in non_index}

    for tree in expressions or []:
        helper_ctes: set[str] = set()
        with_clause = tree.args.get("with_")
        if isinstance(with_clause, exp.With):
            for cte in with_clause.expressions or ():
                if isinstance(cte, exp.CTE) and _is_helper_grid_or_scalar_cte(cte):
                    helper_ctes.add(cte.alias_or_name.lower())

        for sel in tree.find_all(exp.Select):
            joins = sel.args.get("joins") or []
            if not joins:
                continue
            from_node = sel.args.get("from_")
            base_src = from_node.this if from_node else None
            base_alias = base_src.alias_or_name.lower() if isinstance(base_src, exp.Table) else (
                base_src.alias.lower() if hasattr(base_src, "alias") and base_src.alias else ""
            )
            where_pairs = _col_aliases_from_predicates(sel.args.get("where"))
            later_pairs = []
            for j in joins:
                later_pairs.extend(_col_aliases_from_predicates(j.args.get("on")))

            seen_aliases = {base_alias} if base_alias else set()
            for join in joins:
                j_src = join.this
                j_alias = j_src.alias_or_name.lower() if isinstance(j_src, exp.Table) else (
                    j_src.alias.lower() if hasattr(j_src, "alias") and j_src.alias else ""
                )
                kind = (join.args.get("kind") or "").upper()
                side = (join.args.get("side") or "").upper()
                on_expr = join.args.get("on")
                using_expr = join.args.get("using")

                # 1. Explicit CROSS JOIN or SQL-89 comma-join
                if kind == "CROSS" or (not kind and not side and not on_expr and not using_expr):
                    is_helper_cte = isinstance(j_src, exp.Table) and j_src.name.lower() in helper_ctes
                    if not is_helper_cte:
                        has_where_link = any(
                            (la == j_alias and ra in seen_aliases)
                            or (ra == j_alias and la in seen_aliases)
                            or (la is None and ra is None)
                            for la, ra in where_pairs
                        )
                        if not has_where_link:
                            target_label = j_src.name if isinstance(j_src, exp.Table) else (j_alias or "subquery")
                            base_label = base_src.name if isinstance(base_src, exp.Table) else (base_alias or "table")
                            return (
                                f"Unrequested Cartesian join with `{target_label}` (from `{base_label}`): "
                                "connect tables with an explicit `JOIN ... ON ...` key, or explain if no join path exists."
                            )
                # 2. JOIN with constant ON (e.g. ON 1=1 or ON a.id = a.id) and no column link across sources
                elif on_expr is not None:
                    on_pairs = _col_aliases_from_predicates(on_expr)
                    links_new = any(
                        (la == j_alias and ra in seen_aliases)
                        or (ra == j_alias and la in seen_aliases)
                        or (la is None or ra is None)
                        for la, ra in on_pairs
                    )
                    if not links_new and not any(True for _ in on_expr.find_all(exp.Column)):
                        target_label = j_src.name if isinstance(j_src, exp.Table) else (j_alias or "subquery")
                        return (
                            f"Unrequested Cartesian join (`JOIN {target_label} ON <constant>`): "
                            "use a real key equality in `ON` connecting the joined tables."
                        )

                if j_alias:
                    seen_aliases.add(j_alias)
    return None


def has_sqlite_unsupported_join(expression: exp.Expression) -> bool:
    """Return True if any SELECT contains RIGHT JOIN or FULL [OUTER] JOIN."""
    for join in expression.find_all(exp.Join):
        if (join.args.get("side") or "").upper() in {"RIGHT", "FULL"}:
            return True
    return False


def _table_column_names(
    src: exp.Expression,
    schema: dict[str, Any] | None,
    cte_columns: dict[str, list[str]],
    outer_refs: list[str],
) -> list[str]:
    non_index = _non_index_tables(schema)
    by_cf = {t.casefold(): t for t in non_index}
    cols: list[str] = []
    seen_cf: set[str] = set()

    def _add(name: str) -> None:
        if name and name != "*" and name.casefold() not in seen_cf:
            seen_cf.add(name.casefold())
            cols.append(name)

    if isinstance(src, exp.Table):
        real = by_cf.get(src.name.casefold())
        if real:
            for c in non_index[real].get("columns") or []:
                _add(str(c.get("name") or ""))
        elif src.name.lower() in cte_columns:
            for c in cte_columns[src.name.lower()]:
                _add(c)
    elif isinstance(src, exp.Subquery) and isinstance(src.this, exp.Select):
        inner = src.this
        for p in inner.expressions or ():
            if isinstance(p, exp.Alias):
                _add(p.alias)
            elif isinstance(p, exp.Column):
                _add(p.name)
            elif isinstance(p, exp.Star):
                inner_from = inner.args.get("from_")
                if inner_from and inner_from.this:
                    for c in _table_column_names(inner_from.this, schema, cte_columns, []):
                        _add(c)
    for c in outer_refs:
        _add(c)
    return cols


def _build_join_on(join: exp.Join, left_alias: str, right_alias: str) -> tuple[exp.Expression, list[str]]:
    if join.args.get("on") is not None:
        return join.args["on"].copy(), []
    using = join.args.get("using")
    using_cols: list[str] = []
    terms: list[exp.Expression] = []
    if using is not None:
        items = using if isinstance(using, list) else getattr(using, "expressions", [using])
        for item in items:
            cname = item.name if hasattr(item, "name") else str(item)
            if not cname:
                continue
            using_cols.append(cname)
            left_ref = exp.column(cname, table=left_alias)
            right_ref = exp.column(cname, table=right_alias)
            terms.append(exp.EQ(this=left_ref, expression=right_ref))
    if not terms:
        return exp.true(), using_cols
    cond = terms[0]
    for nxt in terms[1:]:
        cond = exp.And(this=cond, expression=nxt)
    return cond, using_cols


def _source_no_alias(src: exp.Expression) -> exp.Expression:
    clone = src.copy()
    clone.set("alias", None)
    return clone


def _strip_alias_prefix_expr(src: exp.Expression, cols: list[str], alias_name: str, marker: str) -> exp.Subquery:
    """Wrap source in (SELECT 1 AS <marker>, <cols or *> FROM <src>) AS <alias_name> for anti-join detection."""
    if isinstance(src, exp.Table):
        inner_from_tbl = exp.Table(this=src.this.copy(), db=src.args.get("db").copy() if src.args.get("db") else None)
        inner_sel = exp.Select(expressions=[exp.alias_(exp.Literal.number(1), marker), exp.Star()])
        inner_sel.set("from_", exp.From(this=inner_from_tbl))
    else:
        inner_sel = exp.Select(expressions=[exp.alias_(exp.Literal.number(1), marker), exp.Star()])
        inner_from_sub = _source_no_alias(src)
        inner_from_sub.set("alias", exp.TableAlias(this=exp.to_identifier("_fj_sub")))
        inner_sel.set("from_", exp.From(this=inner_from_sub))
    sub = exp.Subquery(this=inner_sel, alias=exp.TableAlias(this=exp.to_identifier(alias_name)))
    return sub


def _rewrite_select_joins(
    sel: exp.Select,
    root_tree: exp.Expression,
    schema: dict[str, Any] | None,
    cte_columns: dict[str, list[str]],
    counter: list[int],
) -> None:
    """Rewrite RIGHT and FULL OUTER JOINs bottom-up inside one Select node."""
    # Recurse first into nested subqueries inside WHERE/SELECT/FROM/JOINs
    for sub in list(sel.find_all(exp.Subquery)):
        if sub.find_ancestor(exp.Select) is not sel:
            continue
        if isinstance(sub.this, exp.Select):
            _rewrite_select_joins(sub.this, root_tree, schema, cte_columns, counter)
        elif isinstance(sub.this, exp.Union):
            for branch in (sub.this.left, sub.this.right):
                if isinstance(branch, exp.Select):
                    _rewrite_select_joins(branch, root_tree, schema, cte_columns, counter)

    while True:
        joins = list(sel.args.get("joins") or [])
        target_idx = next(
            (i for i, j in enumerate(joins) if (j.args.get("side") or "").upper() in {"RIGHT", "FULL"}),
            None,
        )
        if target_idx is None:
            return
        join = joins[target_idx]
        side = (join.args.get("side") or "").upper()
        from_clause = sel.args.get("from_")
        if from_clause is None or from_clause.this is None:
            return

        # Fast swap for base-pair RIGHT JOIN (FROM L RIGHT JOIN R ON ... -> FROM R LEFT JOIN L ON ...)
        if side == "RIGHT" and target_idx == 0:
            left_src = from_clause.this
            right_src = join.this
            l_alias = left_src.alias_or_name if isinstance(left_src, exp.Table) else (left_src.alias or "_rj_l")
            r_alias = right_src.alias_or_name if isinstance(right_src, exp.Table) else (right_src.alias or "_rj_r")
            on_cond, _ = _build_join_on(join, l_alias, r_alias)
            from_clause.set("this", right_src)
            join.set("this", left_src)
            join.set("side", "LEFT")
            join.set("using", None)
            join.set("on", on_cond)
            continue

        # Collapse prefix [from_ + joins[:target_idx]] cleanly into CTE and expand RIGHT/FULL
        cte_name = f"_quarry_j_{counter[0]}"
        counter[0] += 1

        right_src = join.this
        r_alias = (
            right_src.alias_or_name if isinstance(right_src, exp.Table)
            else (right_src.alias or f"_r_{counter[0]}")
        )
        if not isinstance(right_src, exp.Table) and not right_src.alias:
            right_src.set("alias", exp.TableAlias(this=exp.to_identifier(r_alias)))

        if target_idx == 0:
            left_src = from_clause.this
            l_alias = (
                left_src.alias_or_name if isinstance(left_src, exp.Table)
                else (left_src.alias or f"_l_{counter[0]}")
            )
            if not isinstance(left_src, exp.Table) and not left_src.alias:
                left_src.set("alias", exp.TableAlias(this=exp.to_identifier(l_alias)))
        else:
            # Wrap prefix (FROM + joins[:target_idx]) as a named CTE first so multi-hop joins preserve namespaces
            prefix_cte = f"_quarry_pref_{counter[0]}"
            pref_sel = exp.Select(expressions=[])
            pref_from = sel.args["from_"].copy()
            pref_sel.set("from_", pref_from)
            pref_sel.set("joins", [j.copy() for j in joins[:target_idx]])
            # Project distinct prefixes from each source in prefix
            pref_aliases: list[tuple[str, exp.Expression]] = []
            p_base = pref_from.this
            pb_alias = p_base.alias_or_name if isinstance(p_base, exp.Table) else (p_base.alias or "t0")
            pref_aliases.append((pb_alias, p_base))
            for pj in pref_sel.args["joins"]:
                ps = pj.this
                pa = ps.alias_or_name if isinstance(ps, exp.Table) else (ps.alias or f"t{len(pref_aliases)}")
                pref_aliases.append((pa, ps))
            pref_col_map: dict[tuple[str, str], str] = {}
            pref_proj_cols: list[str] = []
            for pa, p_node in pref_aliases:
                refs = [
                    c.name for c in sel.find_all(exp.Column)
                    if c.table and c.table.lower() == pa.lower()
                ]
                for cn in _table_column_names(p_node, schema, cte_columns, refs):
                    out_col = f"__{pa}_{cn}"
                    pref_col_map[(pa.lower(), cn.casefold())] = out_col
                    pref_proj_cols.append(out_col)
                    pref_sel.append("expressions", exp.alias_(exp.column(cn, table=pa), out_col, quoted=True))
            if not pref_sel.expressions:
                pref_sel.append("expressions", exp.Star())
            _append_cte(root_tree, prefix_cte, pref_sel)
            cte_columns[prefix_cte.lower()] = pref_proj_cols

            # Rewrite outer references to prefix sources (including current join.on and outer expressions/where/group/order)
            def _remap_prefix(node: exp.Expression) -> None:
                for col in list(node.find_all(exp.Column)):
                    if col.table:
                        mapped = pref_col_map.get((col.table.lower(), col.name.casefold()))
                        if mapped:
                            col.set("table", exp.to_identifier(prefix_cte))
                            col.set("this", exp.to_identifier(mapped))

            for part in (
                *(sel.expressions or ()),
                sel.args.get("where"),
                sel.args.get("group"),
                sel.args.get("having"),
                sel.args.get("order"),
                *joins[target_idx:],
            ):
                if isinstance(part, exp.Expression):
                    _remap_prefix(part)

            left_src = exp.Table(this=exp.to_identifier(prefix_cte))
            l_alias = prefix_cte
            joins = joins[target_idx:]
            target_idx = 0
            join = joins[0]
            from_clause.set("this", left_src)
            sel.set("joins", joins)

        l_refs = [c.name for c in sel.find_all(exp.Column) if c.table and c.table.lower() == l_alias.lower()]
        r_refs = [c.name for c in sel.find_all(exp.Column) if c.table and c.table.lower() == r_alias.lower()]
        l_cols = _table_column_names(left_src, schema, cte_columns, l_refs)
        r_cols = _table_column_names(right_src, schema, cte_columns, r_refs)
        if not l_cols or not r_cols:
            # Should not happen on schema-backed queries; leave untouched to avoid broken SQL
            return

        on_cond, using_cols = _build_join_on(join, l_alias, r_alias)
        proj_exprs_b1: list[exp.Expression] = []
        proj_exprs_b2: list[exp.Expression] = []
        l_out_map: dict[str, str] = {}
        r_out_map: dict[str, str] = {}
        cte_out_cols: list[str] = []
        for c in l_cols:
            alias_c = f"__l_{c}"
            l_out_map[c.casefold()] = alias_c
            cte_out_cols.append(alias_c)
            proj_exprs_b1.append(exp.alias_(exp.column(c, table=l_alias, quoted=True), alias_c, quoted=True))
            proj_exprs_b2.append(exp.alias_(exp.column(c, table=l_alias, quoted=True), alias_c, quoted=True))
        for c in r_cols:
            alias_c = f"__r_{c}"
            r_out_map[c.casefold()] = alias_c
            cte_out_cols.append(alias_c)
            proj_exprs_b1.append(exp.alias_(exp.column(c, table=r_alias, quoted=True), alias_c, quoted=True))
            proj_exprs_b2.append(exp.alias_(exp.column(c, table=r_alias, quoted=True), alias_c, quoted=True))

        # Branch 2 preserves unmatched rows on R: FROM right LEFT JOIN marked_left ON cond WHERE marker IS NULL
        marker = "__quarry_fj_present"
        marked_left = _strip_alias_prefix_expr(left_src, l_cols, l_alias, marker)
        j_b2 = exp.Join(this=marked_left, side="LEFT", on=on_cond.copy())
        b2 = exp.Select(expressions=proj_exprs_b2)
        b2.set("from_", exp.From(this=right_src.copy()))
        b2.set("joins", [j_b2])
        b2.set("where", exp.Where(this=exp.Is(this=exp.column(marker, table=l_alias), expression=exp.Null())))

        if side == "RIGHT":
            cte_query: exp.Expression = b2
            # Wait: for multi-hop RIGHT JOIN (idx > 0 wrapped in _quarry_pref_), keep ALL matched rows too via Branch 1, or simply swap prefix RIGHT R -> R LEFT _quarry_pref_!
            b1 = exp.Select(expressions=proj_exprs_b1)
            b1.set("from_", exp.From(this=right_src.copy()))
            b1.set("joins", [exp.Join(this=left_src.copy(), side="LEFT", on=on_cond.copy())])
            cte_query = b1
        else:
            # FULL [OUTER] JOIN = (L LEFT JOIN R) UNION ALL (R LEFT JOIN marked_L WHERE marked_L.present IS NULL)
            b1 = exp.Select(expressions=proj_exprs_b1)
            b1.set("from_", exp.From(this=left_src.copy()))
            b1.set("joins", [exp.Join(this=right_src.copy(), side="LEFT", on=on_cond.copy())])
            cte_query = exp.Union(this=b1, expression=b2, distinct=False)

        _append_cte(root_tree, cte_name, cte_query)
        cte_columns[cte_name.lower()] = cte_out_cols

        # Replace FROM <cte_name> and drop the rewritten join from outer sel
        from_clause.set("this", exp.Table(this=exp.to_identifier(cte_name)))
        remaining_joins = joins[1:]
        sel.set("joins", remaining_joins if remaining_joins else None)

        # Expand SELECT stars if needed before rewriting column references
        l_cf_set = {c.casefold(): c for c in l_cols}
        r_cf_set = {c.casefold(): c for c in r_cols}
        using_cf = {u.casefold() for u in using_cols}

        new_select_exprs: list[exp.Expression] = []
        for expr in list(sel.expressions or ()):
            if isinstance(expr, exp.Star):
                for c in l_cols:
                    new_select_exprs.append(exp.alias_(exp.column(l_out_map[c.casefold()], table=cte_name, quoted=True), c, quoted=True))
                for c in r_cols:
                    new_select_exprs.append(exp.alias_(exp.column(r_out_map[c.casefold()], table=cte_name, quoted=True), c, quoted=True))
            elif isinstance(expr, exp.Column) and isinstance(expr.this, exp.Star) and expr.table:
                tl = expr.table.lower()
                if tl == l_alias.lower():
                    for c in l_cols:
                        new_select_exprs.append(exp.alias_(exp.column(l_out_map[c.casefold()], table=cte_name, quoted=True), c, quoted=True))
                elif tl == r_alias.lower():
                    for c in r_cols:
                        new_select_exprs.append(exp.alias_(exp.column(r_out_map[c.casefold()], table=cte_name, quoted=True), c, quoted=True))
                else:
                    new_select_exprs.append(expr)
            else:
                new_select_exprs.append(expr)
        sel.set("expressions", new_select_exprs)

        def _rewrite_refs(node: exp.Expression) -> None:
            for col in list(node.find_all(exp.Column)):
                # Skip SELECT alias definitions we just created if nested; only inspect real column refs
                cname_cf = col.name.casefold()
                if col.table:
                    tl = col.table.lower()
                    if tl == l_alias.lower() and cname_cf in l_out_map:
                        col.set("table", exp.to_identifier(cte_name))
                        col.set("this", exp.to_identifier(l_out_map[cname_cf], quoted=True))
                    elif tl == r_alias.lower() and cname_cf in r_out_map:
                        col.set("table", exp.to_identifier(cte_name))
                        col.set("this", exp.to_identifier(r_out_map[cname_cf], quoted=True))
                else:
                    if cname_cf in using_cf and cname_cf in l_out_map and cname_cf in r_out_map:
                        coalesce_node = exp.Coalesce(
                            this=exp.column(l_out_map[cname_cf], table=cte_name, quoted=True),
                            expressions=[exp.column(r_out_map[cname_cf], table=cte_name, quoted=True)],
                        )
                        col.replace(coalesce_node)
                    elif cname_cf in l_out_map and cname_cf not in r_out_map:
                        col.set("table", exp.to_identifier(cte_name))
                        col.set("this", exp.to_identifier(l_out_map[cname_cf], quoted=True))
                    elif cname_cf in r_out_map and cname_cf not in l_out_map:
                        col.set("table", exp.to_identifier(cte_name))
                        col.set("this", exp.to_identifier(r_out_map[cname_cf], quoted=True))

        for part in (
            *(sel.expressions or ()),
            sel.args.get("where"),
            sel.args.get("group"),
            sel.args.get("having"),
            sel.args.get("order"),
            *(sel.args.get("joins") or ()),
        ):
            if isinstance(part, exp.Expression):
                _rewrite_refs(part)


def _append_cte(root_tree: exp.Expression, cte_name: str, cte_query: exp.Expression) -> None:
    cte = exp.CTE(this=cte_query, alias=exp.TableAlias(this=exp.to_identifier(cte_name)))
    with_clause = root_tree.args.get("with_")
    if with_clause is None:
        root_tree.set("with_", exp.With(expressions=[cte]))
    else:
        exprs = list(with_clause.expressions or ())
        exprs.append(cte)
        with_clause.set("expressions", exprs)


def rewrite_sqlite_joins(expression: exp.Expression, schema: dict[str, Any] | None = None) -> exp.Expression:
    """Rewrite RIGHT JOIN and FULL [OUTER] JOIN into portable SQLite LEFT JOIN / UNION ALL AST."""
    if not has_sqlite_unsupported_join(expression):
        return expression
    tree = expression.copy()
    cte_columns: dict[str, list[str]] = {}
    counter = [0]

    # Collect & process existing CTEs first (iterating snapshot since _rewrite_select_joins prepends/appends CTEs)
    existing_with = tree.args.get("with_")
    if isinstance(existing_with, exp.With):
        for cte in list(existing_with.expressions or ()):
            if isinstance(cte, exp.CTE):
                if isinstance(cte.this, exp.Select):
                    _rewrite_select_joins(cte.this, tree, schema, cte_columns, counter)
                    cols = []
                    for p in cte.this.expressions or ():
                        if isinstance(p, exp.Alias):
                            cols.append(p.alias)
                        elif isinstance(p, exp.Column):
                            cols.append(p.name)
                    if cols:
                        cte_columns[cte.alias_or_name.lower()] = cols
                elif isinstance(cte.this, exp.Union):
                    for branch in (cte.this.left, cte.this.right):
                        if isinstance(branch, exp.Select):
                            _rewrite_select_joins(branch, tree, schema, cte_columns, counter)

    if isinstance(tree, exp.Select):
        _rewrite_select_joins(tree, tree, schema, cte_columns, counter)
    elif isinstance(tree, exp.Union):
        for branch in (tree.left, tree.right):
            if isinstance(branch, exp.Select):
                _rewrite_select_joins(branch, tree, schema, cte_columns, counter)
    return tree


def rewrite_sqlite_sql(sql: str, schema: dict[str, Any] | None = None) -> str:
    """Parse one SQL string and rewrite RIGHT/FULL joins into SQLite-compatible SQL when needed."""
    parsed = parse_one(sql, read="sqlite")
    if not has_sqlite_unsupported_join(parsed):
        return sql
    rewritten = rewrite_sqlite_joins(parsed, schema)
    return rewritten.sql(dialect="sqlite")
