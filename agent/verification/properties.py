"""Derived-source key-lineage and multiplicity propagation for SQLGlot AST verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sqlglot import exp
from sqlglot.optimizer.scope import Scope

from agent.sql_constraints import column_owner, relation_name


def _schema_pk_columns(table_meta: dict[str, Any] | None) -> set[str]:
    if not isinstance(table_meta, dict):
        return set()
    return {
        str(col["name"]).lower()
        for col in (table_meta.get("columns") or [])
        if col.get("pk")
    }


def _schema_col_names(table_meta: dict[str, Any] | None) -> set[str]:
    if not isinstance(table_meta, dict):
        return set()
    return {str(col["name"]).lower() for col in (table_meta.get("columns") or [])}


@dataclass(frozen=True)
class DerivedSourceInfo:
    """Lineage and row-uniqueness proof for a FROM/JOIN source in a SQLGlot Scope."""

    alias_low: str
    real_table: str | None
    is_base_table: bool
    effective_pks: set[str] = field(default_factory=set)
    # Maps lowercased output column name in this source -> lowercased column name on real_table
    col_to_base: dict[str, str] = field(default_factory=dict)
    # Exported output column name -> (underlying_table_low, underlying_col_low)
    exported_origins: dict[str, tuple[str, str]] = field(default_factory=dict)
    # Inner (child_low, parent_low) 1:N joins inside an unreduced multi-table derived source
    unreduced_bridges: tuple[tuple[str, str, str], ...] = ()
    # Child aliases inside an ungrouped multi-source derived source whose row key was neither matched 1:1 nor exported
    hidden_multiplicity: tuple[str, ...] = ()
    # Exported ROW_NUMBER() window aliases reducing the CTE to 1 row per partition when outer WHERE constrains <rn> = 1
    row_number_aliases: tuple[str, ...] = ()
    unproved: bool = False
    unproved_set_op: bool = False


def _resolve_expr_origin(
    node: exp.Expression,
    sub_scope: Scope,
    child_sources: dict[str, DerivedSourceInfo],
    non_index: dict[str, dict[str, Any]],
) -> tuple[str | None, str | None]:
    """Resolve an AST expression inside `sub_scope` to `(child_alias_low, orig_col_low)` when single-column."""
    unwrapped = node.unnest() if isinstance(node, exp.Expression) else node
    if not isinstance(unwrapped, exp.Column):
        return None, None
    cname = unwrapped.name.lower()
    if unwrapped.table:
        calias = unwrapped.table.lower()
        info = child_sources.get(calias)
        if info and info.col_to_base:
            return calias, info.col_to_base.get(cname, cname)
        if info and info.real_table and cname in _schema_col_names(non_index.get(info.real_table)):
            return calias, cname
        return calias, cname
    # Unqualified column in sub_scope
    matches: list[tuple[str, str]] = []
    for calias, info in child_sources.items():
        if cname in info.col_to_base:
            matches.append((calias, info.col_to_base[cname]))
        elif info.real_table and cname in _schema_col_names(non_index.get(info.real_table)):
            matches.append((calias, cname))
    if len(matches) == 1:
        return matches[0]
    if len(child_sources) == 1:
        only_alias, info = next(iter(child_sources.items()))
        return only_alias, info.col_to_base.get(cname, cname)
    return None, None


def _analyze_scope_source(
    alias_low: str,
    source: exp.Expression | Scope,
    non_index: dict[str, dict[str, Any]],
    fk_pairs: dict[tuple[str, str], tuple[str, str]],
    seen_ids: set[int],
) -> DerivedSourceInfo:
    if isinstance(source, exp.Table):
        name = relation_name(source, non_index)
        if not name:
            return DerivedSourceInfo(alias_low=alias_low, real_table=None, is_base_table=True, unproved=True)
        cols = _schema_col_names(non_index.get(name))
        pks = _schema_pk_columns(non_index.get(name))
        tlow = name.lower()
        return DerivedSourceInfo(
            alias_low=alias_low,
            real_table=name,
            is_base_table=True,
            effective_pks=set(pks),
            col_to_base={c: c for c in cols},
            exported_origins={c: (tlow, c) for c in cols},
        )

    if not isinstance(source, Scope) or id(source) in seen_ids:
        return DerivedSourceInfo(alias_low=alias_low, real_table=None, is_base_table=False, unproved=True)

    next_seen = seen_ids | {id(source)}
    if source.set_operation_scopes:
        set_expr = source.expression
        is_distinct_union = isinstance(set_expr, exp.Union) and bool(set_expr.args.get("distinct", True))
        # Examine child scopes to capture table names/exports and propagate unreduced bridges for UNION ALL.
        sub_infos = [
            _analyze_scope_source(f"branch_{i}", branch, non_index, fk_pairs, next_seen)
            for i, branch in enumerate(source.set_operation_scopes)
        ]
        all_bridges = tuple(b for info in sub_infos for b in info.unreduced_bridges)
        merged_origins: dict[str, tuple[str, str]] = {}
        for info in sub_infos:
            merged_origins.update(info.exported_origins)
        first_sel = set_expr.find(exp.Select)
        outputs = [
            (item.output_name or "").lower()
            for item in (first_sel.selects if first_sel else [])
        ]
        if is_distinct_union and outputs and "" not in outputs and "*" not in outputs:
            return DerivedSourceInfo(
                alias_low=alias_low,
                real_table=None,
                is_base_table=False,
                effective_pks=set(outputs),
                exported_origins=merged_origins,
                unreduced_bridges=(),
                unproved=False,
            )
        return DerivedSourceInfo(
            alias_low=alias_low,
            real_table=None,
            is_base_table=False,
            exported_origins=merged_origins,
            unreduced_bridges=all_bridges,
            unproved=True,
            unproved_set_op=not is_distinct_union,
        )

    sub_select = source.expression
    if not isinstance(sub_select, exp.Select):
        return DerivedSourceInfo(alias_low=alias_low, real_table=None, is_base_table=False, unproved=True)

    child_sources = {
        calias.lower(): _analyze_scope_source(calias.lower(), csrc, non_index, fk_pairs, next_seen)
        for calias, (_, csrc) in source.selected_sources.items()
    }
    if not child_sources:
        return DerivedSourceInfo(alias_low=alias_low, real_table=None, is_base_table=False, unproved=True)

    distinct_node = sub_select.args.get("distinct")
    has_simple_distinct = bool(distinct_node and not distinct_node.args.get("on"))
    group_clause = sub_select.args.get("group")
    has_simple_group = bool(
        group_clause and not any(group_clause.args.get(k) for k in ("cube", "rollup", "grouping_sets", "totals"))
    )

    # Collect projections (handling SELECT * / SELECT alias.* / SELECT col [AS out])
    col_to_base: dict[str, str] = {}
    exported_origins: dict[str, tuple[str, str]] = {}
    projected_bases: list[tuple[str | None, str | None, str]] = []
    exported_child_cols: dict[str, set[str]] = {}
    exported_expr_nodes: list[tuple[str, exp.Expression]] = []
    has_star = False
    has_complex_distinct_expr = False
    rn_aliases: list[str] = []
    for idx, item in enumerate(sub_select.expressions or ()):
        proj = item.unalias() if isinstance(item, exp.Alias) else item
        out_name = (
            (item.alias_or_name if hasattr(item, "alias_or_name") else "")
            or (source.outer_columns[idx] if idx < len(source.outer_columns or ()) else "")
        ).lower()
        if out_name:
            exported_expr_nodes.append((out_name, proj))
        if isinstance(proj, exp.Star) or (isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star)):
            has_star = True
            star_tbl = proj.table.lower() if isinstance(proj, exp.Column) and proj.table else None
            targets = (
                {star_tbl: child_sources[star_tbl]}
                if star_tbl and star_tbl in child_sources
                else child_sources
            )
            for t_alias, t_info in targets.items():
                exported_child_cols.setdefault(t_alias, set()).update(t_info.col_to_base.keys())
                exported_child_cols[t_alias].update(t_info.exported_origins.keys())
                exported_child_cols[t_alias].update(t_info.effective_pks)
                for out_c, base_c in t_info.col_to_base.items():
                    col_to_base.setdefault(out_c, base_c)
                for out_c, orig in t_info.exported_origins.items():
                    exported_origins.setdefault(out_c, orig)
                    projected_bases.append((orig[0], orig[1], out_c))
        elif isinstance(proj, exp.Column):
            raw_cname = proj.name.lower()
            calias, base_col = _resolve_expr_origin(proj, source, child_sources, non_index)
            eff_out = out_name or (base_col or raw_cname)
            if calias:
                exported_child_cols.setdefault(calias, set()).add(raw_cname)
            if calias and base_col:
                cinfo = child_sources.get(calias)
                if cinfo and cinfo.real_table:
                    col_to_base[eff_out] = base_col
                    exported_origins[eff_out] = (cinfo.real_table.lower(), base_col)
                    projected_bases.append((cinfo.real_table.lower(), base_col, eff_out))
                elif cinfo and base_col in cinfo.exported_origins:
                    col_to_base[eff_out] = base_col
                    exported_origins[eff_out] = cinfo.exported_origins[base_col]
                    projected_bases.append((*cinfo.exported_origins[base_col], eff_out))
                elif cinfo:
                    col_to_base.setdefault(eff_out, raw_cname)
        else:
            has_complex_distinct_expr = True
            if isinstance(proj, exp.Window) and isinstance(proj.this, exp.RowNumber) and out_name:
                rn_aliases.append(out_name)
            if out_name:
                # Non-aggregated wrapped column references (e.g. COALESCE(s.score, 0) AS score) inherit origin lineage
                if not any(proj.find_all(exp.AggFunc)):
                    cols = list(proj.find_all(exp.Column))
                    if len(cols) == 1:
                        calias, base_col = _resolve_expr_origin(cols[0], source, child_sources, non_index)
                        cinfo = child_sources.get(calias or "")
                        if cinfo and cinfo.real_table and base_col:
                            exported_origins[out_name] = (cinfo.real_table.lower(), base_col)
                        elif cinfo and base_col and base_col in cinfo.exported_origins:
                            exported_origins[out_name] = cinfo.exported_origins[base_col]

    # Single-underlying-table derived source (supports chained CTEs WITH a AS (...), b AS (... FROM a))
    single_child = next(iter(child_sources.values())) if len(child_sources) == 1 else None
    if single_child and single_child.real_table and not single_child.unreduced_bridges:
        real_tbl = single_child.real_table
        tlow = real_tbl.lower()
        base_cols = _schema_col_names(non_index.get(real_tbl))
        if has_simple_group:
            grouped_cols: set[str] = set()
            all_grouped_resolved = True
            for g in group_clause.expressions:
                calias, bcol = _resolve_expr_origin(g, source, child_sources, non_index)
                if not calias or not bcol:
                    all_grouped_resolved = False
                    break
                grouped_cols.add(bcol)
            if all_grouped_resolved and grouped_cols:
                exported_group_cols = {
                    base_c for base_c in grouped_cols if base_c in col_to_base.values()
                }
                if grouped_cols <= exported_group_cols:
                    return DerivedSourceInfo(
                        alias_low=alias_low,
                        real_table=real_tbl,
                        is_base_table=False,
                        effective_pks=set(grouped_cols),
                        col_to_base=col_to_base,
                        exported_origins=exported_origins,
                    )
        if has_simple_distinct and not has_star and not has_complex_distinct_expr:
            distinct_base_cols = {
                base_c for orig_t, base_c, _ in projected_bases if orig_t == tlow and base_c in base_cols
            }
            if distinct_base_cols and len(distinct_base_cols) == len(projected_bases):
                # Explicit SELECT DISTINCT of columns from the single underlying table reduces key to those columns.
                return DerivedSourceInfo(
                    alias_low=alias_low,
                    real_table=real_tbl,
                    is_base_table=False,
                    effective_pks=distinct_base_cols,
                    col_to_base=col_to_base,
                    exported_origins=exported_origins,
                )
        # Passthrough or SELECT DISTINCT * / SELECT DISTINCT including full PK -> preserve underlying effective_pks.
        preserved_pks = set(single_child.effective_pks)
        if not preserved_pks and has_simple_distinct:
            preserved_pks = {base_c for _, base_c, _ in projected_bases if base_c}
        return DerivedSourceInfo(
            alias_low=alias_low,
            real_table=real_tbl,
            is_base_table=False,
            effective_pks=preserved_pks,
            col_to_base=col_to_base,
            exported_origins=exported_origins,
            unproved=single_child.unproved,
        )

    # Multi-table derived source: check if unreduced 1:N join bridges or hidden finer-grain keys flow out unaggregated.
    hidden_mult: list[str] = [
        tag for info in child_sources.values() for tag in info.hidden_multiplicity
    ]
    if not has_simple_group and not has_simple_distinct and len(child_sources) >= 2:
        eq_out_cols: dict[str, set[str]] = {}
        join_nodes = list(sub_select.find_all(exp.Join))
        cond_roots = [j.args.get("on") for j in join_nodes if j.args.get("on") is not None]
        if (where_node := sub_select.args.get("where")) is not None:
            cond_roots.append(where_node.this)
        for cond_root in cond_roots:
            for eq in cond_root.find_all(exp.EQ):
                l_col, r_col = eq.this.unnest(), eq.expression.unnest()
                if isinstance(l_col, exp.Column) and isinstance(r_col, exp.Column):
                    la, _ = _resolve_expr_origin(l_col, source, child_sources, non_index)
                    ra, _ = _resolve_expr_origin(r_col, source, child_sources, non_index)
                    if la and ra and la != ra:
                        eq_out_cols.setdefault(la, set()).add(l_col.name.lower())
                        eq_out_cols.setdefault(ra, set()).add(r_col.name.lower())
        for calias, cinfo in child_sources.items():
            if not cinfo.effective_pks:
                continue
            all_eq = cinfo.effective_pks <= eq_out_cols.get(calias, set())
            all_exported = cinfo.effective_pks <= exported_child_cols.get(calias, set())
            if not all_eq and not all_exported:
                hidden_mult.append(f"{alias_low}.{calias}")

    derived_grouped_pks: set[str] = set()
    if has_simple_group and not any(info.unproved for info in child_sources.values()):
        g_refs: list[tuple[str | None, str | None]] = []
        ok_g = True
        for g in group_clause.expressions:
            g_col = g.unnest()
            if not isinstance(g_col, exp.Column):
                ok_g = False
                break
            ca, _ = _resolve_expr_origin(g_col, source, child_sources, non_index)
            g_refs.append((ca, g_col.name.lower()))
        if ok_g and g_refs:
            proj_by_child = {}
            for out_n, p_expr in exported_expr_nodes:
                if isinstance(p_expr, exp.Column):
                    pa, _ = _resolve_expr_origin(p_expr, source, child_sources, non_index)
                    proj_by_child.setdefault((pa, p_expr.name.lower()), out_n)
            if all(pair in proj_by_child for pair in g_refs):
                derived_grouped_pks = {proj_by_child[pair] for pair in g_refs}

    inner_tables = {
        info.real_table.lower(): info
        for info in child_sources.values()
        if info.real_table
    }
    bridges: list[tuple[str, str, str]] = [
        b for info in child_sources.values() for b in info.unreduced_bridges
    ]
    if not has_simple_group and len(inner_tables) >= 2:
        for (child_low, parent_low), (fk_col, _) in fk_pairs.items():
            if child_low in inner_tables and parent_low in inner_tables:
                cinfo = inner_tables[child_low]
                other_pks = cinfo.effective_pks - {fk_col.lower()}
                if has_simple_distinct and not has_star and not has_complex_distinct_expr:
                    distinct_child_cols = {
                        base_c for orig_t, base_c, _ in projected_bases if orig_t == child_low
                    }
                    # Multi-table DISTINCT with no un-deduplicated PK cols remaining (like DISTINCT lab_id, sample_id)
                    if other_pks <= distinct_child_cols and len(distinct_child_cols) <= len(other_pks | {fk_col.lower()}):
                        extra_pks = cinfo.effective_pks - distinct_child_cols - {fk_col.lower()}
                        if not extra_pks:
                            continue
                if other_pks:
                    bridges.append((child_low, parent_low, fk_col.lower()))

    # If sub_select grouped by some key tuple, clear parent->child bridges only when grouped on child's remaining PKs
    if has_simple_group and bridges:
        grouped_pairs = {
            (child_sources[calias].real_table.lower(), bcol)
            for g in group_clause.expressions
            if (resolved := _resolve_expr_origin(g, source, child_sources, non_index))[0]
            and resolved[1]
            and resolved[0] in child_sources
            and child_sources[resolved[0]].real_table
            for calias, bcol in (resolved,)
        }
        remaining: list[tuple[str, str, str]] = []
        for child_low, parent_low, fk_col in bridges:
            cinfo = inner_tables.get(child_low)
            other_pks = (cinfo.effective_pks - {fk_col}) if cinfo else set()
            grouped_on_child = {c for t, c in grouped_pairs if t == child_low}
            if not (cinfo and other_pks and other_pks <= grouped_on_child):
                remaining.append((child_low, parent_low, fk_col))
        bridges = remaining

    return DerivedSourceInfo(
        alias_low=alias_low,
        real_table=None,
        is_base_table=False,
        effective_pks=derived_grouped_pks,
        col_to_base=col_to_base,
        exported_origins=exported_origins,
        unreduced_bridges=tuple(dict.fromkeys(bridges)),
        hidden_multiplicity=tuple(dict.fromkeys(hidden_mult)),
        row_number_aliases=tuple(dict.fromkeys(rn_aliases)),
        unproved=any(info.unproved for info in child_sources.values()) or bool(bridges) or bool(hidden_mult),
    )


def resolve_scope_sources(
    scope: Scope,
    non_index: dict[str, dict[str, Any]],
    fk_pairs: dict[tuple[str, str], tuple[str, str]],
) -> tuple[dict[str, str], dict[str, DerivedSourceInfo]]:
    """Resolve both direct `exp.Table` sources and derived/CTE `Scope` sources in `scope`."""
    alias_map: dict[str, str] = {}
    info_map: dict[str, DerivedSourceInfo] = {}
    for alias, (_, source) in scope.selected_sources.items():
        alow = alias.lower()
        info = _analyze_scope_source(alow, source, non_index, fk_pairs, set())
        info_map[alow] = info
        if info.real_table:
            alias_map[alow] = info.real_table
    return alias_map, info_map


def _filtered_row_number_one(select: exp.Select, alias_low: str, rn_aliases: tuple[str, ...]) -> bool:
    if not rn_aliases:
        return False
    where = select.args.get("where")
    if where is None:
        return False
    for eq in where.find_all(exp.EQ):
        l_expr, r_expr = eq.this.unnest(), eq.expression.unnest()
        for col_node, lit_node in ((l_expr, r_expr), (r_expr, l_expr)):
            if (isinstance(col_node, exp.Column)
                    and (not col_node.table or col_node.table.lower() == alias_low)
                    and col_node.name.lower() in rn_aliases
                    and isinstance(lit_node, exp.Literal)
                    and str(lit_node.this) == "1"):
                return True
    return False


def unreduced_derived_fanout_error(
    select: exp.Select,
    info_map: dict[str, DerivedSourceInfo],
    non_index: dict[str, dict[str, Any]],
) -> str | None:
    """Reject SUM/AVG/COUNT(*) on an outer query whose CTE/subquery carries an unreduced 1:N join."""
    has_unreduced = any(info.unreduced_bridges for info in info_map.values())
    has_unproved_union_join = len(info_map) >= 2 and any(info.unproved_set_op for info in info_map.values())
    hidden_sources = [
        a for a, i in info_map.items()
        if i.hidden_multiplicity and not _filtered_row_number_one(select, a, i.row_number_aliases)
    ]
    if len(info_map) >= 2 and hidden_sources and not select.args.get("distinct"):
        src_alias = hidden_sources[0]
        return (
            f"Join fanout risk: CTE `{src_alias}` joins multiple sources without GROUP BY while dropping "
            "finer-grain key columns, which multiplies outer rows when joined on a non-unique key. "
            "Compute the peer aggregate directly or include and join on the full entity key."
        )
    if not has_unreduced and not has_unproved_union_join:
        return None
    for agg in select.find_all((exp.Count, exp.Sum, exp.Avg)):
        if agg.find_ancestor(exp.Select) is not select:
            continue
        if isinstance(agg, exp.Count) and isinstance(agg.this, exp.Distinct):
            continue
        if has_unproved_union_join:
            union_alias = next(a for a, i in info_map.items() if i.unproved_set_op)
            return (
                f"Join fanout risk: `{agg.sql_name()}(...)` across un-deduplicated set operation "
                f"`{union_alias}` joined with other tables can multiply contributions."
            )
        for col_node in agg.find_all(exp.Column):
            alow = col_node.table.lower() if col_node.table else (
                next(iter(info_map)) if len(info_map) == 1 else None
            )
            info = info_map.get(alow or "")
            if not info or not info.unreduced_bridges:
                continue
            cname = col_node.name.lower()
            origin = info.exported_origins.get(cname)
            if origin and any(origin[0] == parent_low for _, parent_low, _ in info.unreduced_bridges):
                child_low, parent_low, _ = next(
                    b for b in info.unreduced_bridges if b[1] == origin[0]
                )
                return (
                    f"Join fanout risk: `{agg.sql_name()}({col_node.sql()})` on derived source `{alow}` "
                    f"inherits repeated `{parent_low}` rows from unreduced `{child_low}`."
                )
        if isinstance(agg, exp.Count) and (
            isinstance(agg.this, exp.Star) or agg.this is None or isinstance(agg.this, exp.Literal)
        ):
            child_low, parent_low, _ = next(
                b for info in info_map.values() for b in info.unreduced_bridges
            )
            return (
                f"Join fanout risk: `COUNT(*)` over derived source inherits repeated `{parent_low}` "
                f"rows from unreduced `{child_low}`."
            )
    return None
