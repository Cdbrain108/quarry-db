"""Deterministic grain and multi-child join-fanout invariant checks."""

from __future__ import annotations

from collections import deque
from typing import Any


def _child_to_parent_edges(schema: dict[str, Any]) -> dict[str, set[str]]:
    """Map each child table to its declared parent tables via foreign keys."""
    cf_map = {t.casefold(): t for t, m in (schema or {}).items() if m.get("kind") != "index"}
    parents: dict[str, set[str]] = {t: set() for t in cf_map.values()}
    for t, meta in (schema or {}).items():
        if meta.get("kind") == "index":
            continue
        for fk in meta.get("foreign_keys") or []:
            parent = cf_map.get(str(fk.get("table") or "").casefold())
            if parent and parent != t:
                parents[t].add(parent)
    return parents


def _path_to_entity(parents: dict[str, set[str]], start: str, entity: str) -> list[str] | None:
    """Return shortest child->...->entity FK chain if one exists."""
    if start == entity:
        return [start]
    queue = deque([[start]])
    visited = {start}
    while queue:
        path = queue.popleft()
        cur = path[-1]
        for p in sorted(parents.get(cur, ())):
            if p == entity:
                return [*path, p]
            if p not in visited:
                visited.add(p)
                queue.append([*path, p])
    return None


def detect_multi_child_fanout(
    schema: dict[str, Any],
    entity_table: str | None,
    aggregate_tables: set[str] | list[str],
) -> dict[str, Any]:
    """Detect whether 2+ aggregate tables sit on independent many-to-one child branches of entity_table.

    Joining two independent child branches (e.g. order_items->orders->customers AND tickets->customers)
    in a single flat FROM/JOIN multiplies rows and silently inflates SUM/COUNT results.
    """
    agg_set = sorted({t for t in aggregate_tables if t and t != entity_table})
    if not entity_table or len(agg_set) < 2 or entity_table not in (schema or {}):
        return {"fanout_risk": False, "branches": [], "invariant": ""}

    parents = _child_to_parent_edges(schema)
    paths: dict[str, list[str]] = {}
    for tbl in agg_set:
        path = _path_to_entity(parents, tbl, entity_table)
        if path:
            paths[tbl] = path
        else:
            # Even without declared FKs, two distinct non-entity aggregate tables pose a fanout risk.
            paths[tbl] = [tbl, entity_table]

    # Check if one aggregate table is an ancestor of another (same linear chain -> single branch).
    independent: list[list[str]] = []
    for tbl, path in paths.items():
        is_ancestor_of_other = any(
            other != tbl and tbl in other_path
            for other, other_path in paths.items()
        )
        if not is_ancestor_of_other:
            independent.append(path)

    if len(independent) < 2:
        return {"fanout_risk": False, "branches": [], "invariant": ""}

    branch_labels = [" -> ".join(p) for p in independent]
    invariant = (
        f"MANDATORY ANTI-FANOUT INVARIANT: Independent child branches ({'; '.join(branch_labels)}) "
        f"MUST each be pre-aggregated by `{entity_table}` key in separate CTEs/subqueries before joining "
        f"to `{entity_table}` so rows never multiply."
    )
    return {"fanout_risk": True, "branches": independent, "invariant": invariant}


def verify_grain_contract(spec: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    """Return a list of deterministic grain/schema violations for a TaskSpec prior to SQL generation."""
    violations: list[str] = []
    if not spec or not schema:
        return violations
    valid_tables = {t.casefold(): t for t, m in schema.items() if m.get("kind") != "index"}
    valid_cols = {
        (t.casefold(), c["name"].casefold())
        for t, m in schema.items()
        if m.get("kind") != "index"
        for c in (m.get("columns") or [])
    }
    entity_raw = str(spec.get("entity") or "").strip().casefold()
    entity_table = valid_tables.get(entity_raw)

    agg_tables: set[str] = set()
    for m in spec.get("measures") or []:
        col = m.get("column") or {}
        t_cf = str(col.get("table") or "").casefold()
        c_cf = str(col.get("column") or "").casefold()
        if t_cf and c_cf and c_cf != "*":
            if (t_cf, c_cf) not in valid_cols:
                violations.append(f"Measure column `{col.get('table')}.{col.get('column')}` does not exist in schema.")
            elif t_cf in valid_tables:
                agg_tables.add(valid_tables[t_cf])

    if entity_table and len(agg_tables - {entity_table}) >= 2:
        fanout = detect_multi_child_fanout(schema, entity_table, agg_tables)
        if fanout["fanout_risk"]:
            violations.append(fanout["invariant"])
    return violations
