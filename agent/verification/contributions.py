"""Unified M:N metric contribution proofs and composite-grain verification helpers (Phase 2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlglot import exp
from sqlglot.optimizer.scope import Scope

from agent.verification.properties import resolve_scope_sources
from db.discovery import declared_foreign_keys
from db.relationships import resolve_contribution_plan


@dataclass(frozen=True)
class GrainSpec:
    """Immutable relational grain over one or more bound `(table, column)` identity columns."""

    keys: tuple[tuple[str, str], ...]
    kind: str = "entity"  # "entity" | "composite_pair" | "ranked_expansion"


def effective_entity_identity(
    schema: dict[str, Any],
    entity: str,
    links: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    step: dict[str, Any] | None = None,
    raw_identity: set[tuple[str, str]] | None = None,
) -> set[tuple[str, str]]:
    """Return entity PK columns excluding composite PK columns explicitly aggregated as measures/HAVING."""
    identity = set(raw_identity or set())
    if len(identity) < 2 or not step:
        return identity
    measured: set[tuple[str, str]] = set()
    for agg in step.get("aggregates") or ():
        if agg.get("table") == entity and agg.get("column") and agg.get("column") != "*":
            measured.add((entity, str(agg["column"])))
    for h in step.get("having") or ():
        col = h.get("column") or {}
        if col.get("table") == entity and col.get("column") and col.get("column") != "*":
            measured.add((entity, str(col["column"])))
    for ob in step.get("order_by") or ():
        if ob.get("function") and ob.get("table") == entity and ob.get("column") and ob.get("column") != "*":
            measured.add((entity, str(ob["column"])))
    reduced = {
        (t, c) for t, c in identity
        if (t.casefold(), c.casefold()) not in {(mt.casefold(), mc.casefold()) for mt, mc in measured}
    }
    return reduced if reduced else identity


def count_preserves_fact_minimum(
    scope: Scope,
    node: exp.Count,
    fact_table: str,
    schema: dict[str, Any],
    links: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    column_owner_fn: Any,
    relation_name_fn: Any,
    entity_identity_fn: Any,
    group_items_fn: Any,
) -> bool:
    """Prove COUNT(DISTINCT fact.pk) or GROUP-fixed 1:1 bridge COUNT counts `fact_table` without fanout."""
    inner = node.this
    is_distinct = isinstance(inner, exp.Distinct)
    non_index = {k: v for k, v in (schema or {}).items() if isinstance(v, dict) and v.get("kind") != "index"}
    if fact_table not in non_index:
        return False
    fact_id = entity_identity_fn(non_index, fact_table, links)

    # 1. COUNT(DISTINCT col) over fact's single-column PK or uniquely linked bridge FK to fact
    if is_distinct:
        distinct_exprs = list(inner.expressions or ())
        if len(distinct_exprs) != 1 or not isinstance(distinct_exprs[0].unnest(), exp.Column):
            return False
        arg_col = distinct_exprs[0].unnest()
        owner = column_owner_fn(scope, arg_col, non_index)
        if not owner:
            return False
        if fact_id == {owner}:
            return True
        # Bridge FK pointing strictly to single-PK fact_table (e.g. COUNT(DISTINCT md.movie_id))
        fks = [
            fk for fk in (non_index.get(owner[0]) or {}).get("foreign_keys") or []
            if fk.get("from", "").casefold() == owner[1].casefold()
            and str(fk.get("table") or "").casefold() == fact_table.casefold()
        ]
        if fks and len(fact_id) == 1 and next(iter(fact_id))[1].casefold() == str(fks[0].get("to") or "").casefold():
            if any(
                relation_name_fn(src, non_index) == fact_table
                for _, src in scope.selected_sources.values()
                if isinstance(src, exp.Table)
            ):
                return True
        return False

    # 2. Grouped COUNT(*) / COUNT(col) where bridge entity<->fact needs_dedup=False and group fixes entity key
    if not scope.expression.args.get("group"):
        return False
    fks = declared_foreign_keys(non_index)
    fk_pairs = {
        (fk["from"].split(".", 1)[0].lower(), fk["to"].split(".", 1)[0].lower()): (
            fk["from"].split(".", 1)[1].lower(),
            fk["to"].split(".", 1)[1].lower(),
        )
        for fk in fks
        if "." in fk["from"] and "." in fk["to"]
    }
    alias_map, info_map = resolve_scope_sources(scope, non_index, fk_pairs)
    sel_tables = list(alias_map.values())
    if fact_table not in sel_tables or len(set(t.lower() for t in sel_tables)) != len(sel_tables):
        return False

    # Reject if any unreduced multi-table fanout exists in derived sources
    if any(info.unreduced_bridges or info.unproved_set_op for info in info_map.values()):
        return False

    group_owners = {
        owner
        for item in group_items_fn(scope, non_index)
        if isinstance(item, exp.Column) and (owner := column_owner_fn(scope, item, non_index))
    }
    group_tables = {t for t, _ in group_owners}
    if len(group_tables) != 1:
        return False
    group_entity = next(iter(group_tables))
    entity_id = entity_identity_fn(non_index, group_entity, links)
    if not entity_id or not (entity_id <= group_owners):
        return False

    contrib = resolve_contribution_plan(non_index, group_entity, fact_table)
    if contrib.get("outcome") != "ok" or contrib.get("needs_dedup"):
        return False
    allowed = {group_entity, fact_table}
    if bridge := contrib.get("bridge_table"):
        allowed.add(bridge)
    if hub := contrib.get("hub_table"):
        allowed.add(hub)
    if not set(sel_tables) <= allowed:
        return False
    # For bridge joins (e.g. directors <- movies_directors -> movies), verify each bridge PK <= fk_to_entity + fk_to_fact
    if bridge and bridge in non_index:
        bridge_info = next((i for i in info_map.values() if i.real_table == bridge), None)
        if not bridge_info or not bridge_info.effective_pks:
            return False
        bridge_fks = {
            fk["from"].lower()
            for fk in (non_index[bridge].get("foreign_keys") or [])
            if fk.get("table") in {group_entity, fact_table, hub}
        }
        if not (bridge_info.effective_pks <= bridge_fks):
            return False
    return True


def extra_columns_functionally_determined(
    extra: set[tuple[str, str]],
    grouped: set[tuple[str, str]],
    owner: str,
    groups: set[tuple[str, str]],
    schema: dict[str, Any],
    links: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    linked_keys_fn: Any,
    entity_identity_fn: Any,
    *,
    require_owner_pk: bool = False,
) -> bool:
    """Allow extra GROUP BY columns from `owner` (when authorized) or any table whose complete PK is already in `grouped`."""
    owner_pk = entity_identity_fn(schema, owner, links) if require_owner_pk else set()
    owner_ok = not require_owner_pk or (bool(owner_pk) and owner_pk <= groups)
    for table, col in extra:
        if table == owner:
            if not owner_ok:
                return False
            continue
        tbl_id = entity_identity_fn(schema, table, links)
        if not tbl_id:
            return False
        mapped = linked_keys_fn(grouped, schema, table, links)
        grouped_for_table = {mapped.get(k, k) for k in grouped}
        if not (tbl_id <= grouped_for_table):
            return False
    return True


def _has_grouped_inner_source(scope: Scope, seen: set[int] | None = None) -> bool:
    seen_ids = (seen or set()) | {id(scope)}
    expr = scope.expression
    if not isinstance(expr, exp.Select):
        return False
    if expr.args.get("group"):
        return True
    for _, (_, src) in scope.selected_sources.items():
        if isinstance(src, Scope) and id(src) not in seen_ids and _has_grouped_inner_source(src, seen_ids):
            return True
    return False


def supports_ranked_expansion_shape(
    root: Scope,
    groups: set[tuple[str, str]],
    complete: bool,
    limit: int | None,
    schema: dict[str, Any],
    projected_columns_fn: Any,
    relation_name_fn: Any,
) -> bool:
    """Recognize rank-before-expansion CTEs (e.g. top K entities in CTE, then LEFT JOIN display associations)."""
    if complete or limit is None:
        return False
    projected = projected_columns_fn(root, schema)
    if groups and not (groups <= projected):
        return False
    for _, (_, source) in root.selected_sources.items():
        if not isinstance(source, Scope):
            continue
        expr = source.expression
        if not isinstance(expr, exp.Select):
            continue
        inner_limit = expr.args.get("limit")
        if inner_limit is not None and _has_grouped_inner_source(source):
            cnt = inner_limit.expression
            if isinstance(cnt, exp.Literal) and cnt.is_int and int(str(cnt.this)) == int(limit):
                return True
    return False


def composite_fk_labels_projected(
    groups: set[tuple[str, str]],
    projected: set[tuple[str, str]],
    schema: dict[str, Any],
) -> bool:
    """Allow composite FK key grains (e.g. roles(actor_id, movie_id)) when every FK's parent labels are projected."""
    unprojected = groups - projected
    if not unprojected or len(groups) < 2 or len({t for t, _ in groups}) != 1:
        return False
    projected_tables = {t.casefold() for t, _ in projected}
    for tbl, col in unprojected:
        fks = (schema.get(tbl) or {}).get("foreign_keys") or []
        parents = {
            str(fk.get("table") or "").casefold()
            for fk in fks
            if str(fk.get("from") or "").casefold() == col.casefold()
        }
        if not parents:
            return False
        if not (parents & projected_tables):
            return False
    return True


_COHORT_STOP_COLS = {
    "id", "uuid", "created_at", "updated_at", "deleted_at",
    "state", "status", "outcome", "result", "disposition", "decision",
    "name", "title", "description", "notes", "note", "comment", "comments",
}


def _col_type_family(col_type: str | None) -> str:
    t = str(col_type or "").strip().casefold()
    if any(tok in t for tok in ("int",)):
        return "int"
    if any(tok in t for tok in ("real", "float", "double", "dec", "num")):
        return "num"
    if any(tok in t for tok in ("char", "text", "clob", "str")):
        return "text"
    if any(tok in t for tok in ("date", "time")):
        return "time"
    return t or "any"


def resolve_semi_join_cohort(
    schema: dict[str, Any] | None,
    entity_table: str,
    fact_table: str,
    *,
    db_path: Any = None,
) -> dict[str, Any] | None:
    """Prove an undeclared shared cohort key safe strictly for existence/semi-join/COUNT(DISTINCT) lookups."""
    if not schema or not entity_table or not fact_table or entity_table == fact_table:
        return None
    ent_meta = schema.get(entity_table)
    fact_meta = schema.get(fact_table)
    if not isinstance(ent_meta, dict) or not isinstance(fact_meta, dict):
        return None
    if ent_meta.get("kind") == "index" or fact_meta.get("kind") == "index":
        return None
    ent_cols = {
        str(c.get("name")).casefold(): c
        for c in (ent_meta.get("columns") or [])
        if c.get("name")
    }
    fact_cols = {
        str(c.get("name")).casefold(): c
        for c in (fact_meta.get("columns") or [])
        if c.get("name")
    }
    ent_pks = {k for k, c in ent_cols.items() if c.get("pk") or c.get("primary_key")}
    fact_pks = {k for k, c in fact_cols.items() if c.get("pk") or c.get("primary_key")}
    candidates: list[str] = []
    for key in sorted(set(ent_cols) & set(fact_cols)):
        if key in _COHORT_STOP_COLS:
            continue
        ec, fc = ent_cols[key], fact_cols[key]
        ef, ff = _col_type_family(ec.get("type")), _col_type_family(fc.get("type"))
        if ef != "any" and ff != "any" and ef != ff:
            continue
        # Require at least one side to use the column as part of a composite reference key
        # (e.g. procedures(class, stage) matched against instruments.class), preventing accidental joins
        # on unrelated plain attributes.
        composite_on_fact = len(fact_pks) >= 2 and key in fact_pks
        composite_on_ent = len(ent_pks) >= 2 and key in ent_pks
        if composite_on_fact or composite_on_ent:
            candidates.append(str(ec.get("name")))
    if len(candidates) != 1:
        return None
    join_col = candidates[0]
    fact_col = str(fact_cols[join_col.casefold()].get("name"))
    coverage = "schema_cohort"
    if db_path is not None:
        import sqlite3
        from contextlib import closing
        try:
            with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=1.0)) as conn:
                q_ent = entity_table.replace('"', '""')
                q_fact = fact_table.replace('"', '""')
                q_ec = join_col.replace('"', '""')
                q_fc = fact_col.replace('"', '""')
                row = conn.execute(
                    f'SELECT 1 FROM "{q_ent}" e JOIN "{q_fact}" f ON e."{q_ec}" = f."{q_fc}" '
                    f'WHERE e."{q_ec}" IS NOT NULL LIMIT 1'
                ).fetchone()
                if not row:
                    return None
                coverage = "sampled_overlap"
        except Exception:
            return None
    return {
        "outcome": "ok",
        "kind": "semi_join_cohort",
        "entity_table": entity_table,
        "fact_table": fact_table,
        "entity_column": join_col,
        "fact_column": fact_col,
        "source": "shared_cohort_key",
        "coverage": coverage,
    }
