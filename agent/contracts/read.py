"""Frozen Phase 1 ReadContract lifecycle: bind, plan verification, and SQL AST contract verification."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from sqlglot import exp
from sqlglot.errors import OptimizeError
from sqlglot.optimizer.scope import Scope, traverse_scope

from agent.sql_constraints import relation_name
from agent.evidence import resolve_table_name


class _FrozenContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ContractColumn(_FrozenContractModel):
    table: str
    column: str


class ContractMeasure(_FrozenContractModel):
    name: str
    aggregate: str
    table: str | None = None
    column: str | None = None
    formula: str | None = None


class ContractFilter(_FrozenContractModel):
    table: str
    column: str
    operator: str
    value: Any = None


class ContractHaving(_FrozenContractModel):
    aggregate: str
    table: str | None = None
    column: str | None = None
    operator: str
    threshold: float | int


class ReadContract(_FrozenContractModel):
    """Immutable semantic obligations locked across reconcile -> clarify -> planner -> SQL checks."""

    version: str = "v3"
    stage_id: str = "stage_1"
    revision: int = 0
    source_fingerprint: str | None = None
    target_db: str | None = None
    entity: str | None = None
    requires_planning: bool = False
    limit: int | None = None
    offset: int | None = None
    result_distinct: str | None = None
    inclusion_policy: str = "matched_only"
    tie_policy: str = "exact_limit"
    group_by: tuple[ContractColumn, ...] = ()
    measures: tuple[ContractMeasure, ...] = ()
    filters: tuple[ContractFilter, ...] = ()
    having: tuple[ContractHaving, ...] = ()
    having_count: int = 0
    order_by: tuple[str, ...] = ()
    bucket_groups: tuple[str, ...] = ()
    contract_hash: str = Field(default="")


def _norm_entity(name: str | None, schema: dict[str, Any] | None = None) -> str | None:
    raw = str(name or "").strip()
    if not raw:
        return None
    if schema:
        resolved = resolve_table_name(raw, schema)
        if resolved:
            return resolved
    return raw


def _canonical_entities_equal(a: str | None, b: str | None, schema: dict[str, Any] | None = None) -> bool:
    if not a or not b:
        return a == b
    na = _norm_entity(a, schema) or a
    nb = _norm_entity(b, schema) or b
    return na.casefold() == nb.casefold()


def build_read_contract(
    spec_dict: dict[str, Any] | None,
    *,
    stage_id: str = "stage_1",
    schema: dict[str, Any] | None = None,
    source_fingerprint: str | None = None,
    target_db: str | None = None,
    revision: int = 0,
) -> dict[str, Any] | None:
    """Create a canonical frozen ReadContract dict projection with deterministic SHA-256 contract_hash."""
    if not isinstance(spec_dict, dict):
        return None
    entity = _norm_entity(spec_dict.get("entity"), schema)
    groups = tuple(
        ContractColumn(table=str(g["table"]), column=str(g["column"]))
        for g in (spec_dict.get("group_by") or [])
        if isinstance(g, dict) and g.get("table") and g.get("column")
    )
    measures = tuple(
        ContractMeasure(
            name=str(m.get("name") or ""),
            aggregate=str(m.get("aggregate") or "NONE").upper(),
            table=str((m.get("column") or {}).get("table")) if isinstance(m.get("column"), dict) and (m.get("column") or {}).get("table") else None,
            column=str((m.get("column") or {}).get("column")) if isinstance(m.get("column"), dict) and (m.get("column") or {}).get("column") else None,
            formula=str(m["formula"]) if m.get("formula") else None,
        )
        for m in (spec_dict.get("measures") or [])
        if isinstance(m, dict)
    )
    filters = tuple(
        ContractFilter(
            table=str((f.get("column") or {}).get("table") or ""),
            column=str((f.get("column") or {}).get("column") or ""),
            operator=str(f.get("operator") or "="),
            value=f.get("value"),
        )
        for f in (spec_dict.get("filters") or [])
        if isinstance(f, dict) and isinstance(f.get("column"), dict)
    )
    having = tuple(
        ContractHaving(
            aggregate=str(h.get("aggregate") or "COUNT").upper(),
            table=str((h.get("column") or {}).get("table")) if isinstance(h.get("column"), dict) and (h.get("column") or {}).get("table") else None,
            column=str((h.get("column") or {}).get("column")) if isinstance(h.get("column"), dict) and (h.get("column") or {}).get("column") else None,
            operator=str(h.get("operator") or ">="),
            threshold=h.get("threshold") if h.get("threshold") is not None else 0,
        )
        for h in (spec_dict.get("having") or [])
        if isinstance(h, dict)
    )
    buckets = tuple(str(b) for b in (spec_dict.get("bucket_groups") or ()))
    raw_body = {
        "version": "v3",
        "stage_id": stage_id,
        "revision": int(revision or 0),
        "source_fingerprint": source_fingerprint,
        "target_db": target_db,
        "entity": entity,
        "requires_planning": bool(spec_dict.get("requires_planning")),
        "limit": spec_dict.get("limit"),
        "offset": spec_dict.get("offset"),
        "result_distinct": spec_dict.get("result_distinct"),
        "inclusion_policy": spec_dict.get("inclusion_policy") or "matched_only",
        "tie_policy": spec_dict.get("tie_policy") or "exact_limit",
        "group_by": [g.model_dump() for g in groups],
        "measures": [m.model_dump() for m in measures],
        "filters": [f.model_dump() for f in filters],
        "having": [h.model_dump() for h in having],
        "having_count": len(having),
        "order_by": [str(o) for o in (spec_dict.get("order_by") or [])],
        "bucket_groups": list(buckets),
    }
    digest = hashlib.sha256(
        json.dumps(raw_body, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()[:16]
    contract = ReadContract(**raw_body, contract_hash=digest)
    out = contract.model_dump()
    out["group_by"] = [{"table": g.table, "column": g.column} for g in groups]
    out["measures"] = [m.model_dump() for m in measures]
    out["filters"] = [f.model_dump() for f in filters]
    out["having"] = [h.model_dump() for h in having]
    out["order_by"] = list(contract.order_by)
    out["bucket_groups"] = list(contract.bucket_groups)
    return out


def verify_plan_against_contract(
    contract: dict[str, Any] | None,
    plan: list[dict[str, Any]],
    *,
    require_entity: bool = False,
    schema: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
) -> list[str]:
    """Validate planner/bridge steps against the locked ReadContract without permitting silent drift."""
    if not contract or not plan:
        return []
    st = state or {}
    errors: list[str] = []
    if (
        contract.get("source_fingerprint")
        and st.get("source_fingerprint")
        and contract["source_fingerprint"] != st["source_fingerprint"]
    ):
        errors.append("Contract invalidated: active database source changed after reconciliation.")
    if (
        contract.get("target_db")
        and st.get("target_db")
        and contract["target_db"] != st["target_db"]
    ):
        errors.append("Contract invalidated: active database changed after reconciliation.")

    sql_steps = [s for s in plan if isinstance(s, dict) and s.get("kind") == "sql"]
    if not sql_steps:
        if contract.get("entity"):
            errors.append("Contract obligation lost: read plan contains no SQL step.")
        return errors

    # If step[1+] has explicit result_ref to step[0], stage_1 locks sql_steps[0]; single-step locks sql_steps[0].
    has_chained_consumer = len(sql_steps) > 1 and any(s.get("result_ref") for s in sql_steps[1:])
    if len(sql_steps) > 1 and not has_chained_consumer:
        # Unlinked multi-step read: check target alignment on final/matching step as well as stage_1 obligations.
        target_step = sql_steps[-1]
    else:
        target_step = sql_steps[0]

    c_entity = contract.get("entity")
    s_entity = target_step.get("target_entity")
    if c_entity:
        if s_entity:
            if not _canonical_entities_equal(c_entity, s_entity, schema):
                errors.append(f"Contract obligation lost: target_entity drifted from '{c_entity}' to '{s_entity}'.")
        elif require_entity:
            errors.append(f"Contract obligation lost: target_entity '{c_entity}' was dropped from plan step.")

    c_limit = contract.get("limit")
    s_limit = target_step.get("limit")
    if c_limit == 0 and s_limit != 0:
        errors.append("Contract obligation lost: explicit limit=0 was dropped.")
    elif isinstance(c_limit, int) and c_limit > 0:
        if s_limit is not None and s_limit != c_limit:
            errors.append(f"Contract obligation lost: limit={c_limit} changed to {s_limit}.")
        elif require_entity and not contract.get("requires_planning") and s_limit is None:
            errors.append(f"Contract obligation lost: explicit limit={c_limit} was dropped.")

    if contract.get("offset") is not None and (target_step.get("offset") or 0) != (contract.get("offset") or 0):
        errors.append("Contract obligation lost: result offset was dropped or altered.")
    if contract.get("result_distinct") == "distinct" and target_step.get("result_distinct") != "distinct":
        errors.append("Contract obligation lost: result_distinct='distinct' was dropped.")

    # G1 guard: check ordered sequence before early returns, including outer AST ORDER BY for verified_read_sql!
    from agent.contracts.bindings import order_sequence_from_step, verify_order_sequence_against_contract, verify_sql_order_sequence

    if contract.get("order_by") and not contract.get("requires_planning") and not target_step.get("prior_result_order"):
        has_step_order = bool(order_sequence_from_step(target_step))
        vsql = target_step.get("verified_read_sql")
        is_product_step = bool(target_step.get("amount_product") or target_step.get("rank_amount_product"))
        if has_step_order:
            errors.extend(
                verify_order_sequence_against_contract(
                    contract["order_by"],
                    target_step,
                    measures=contract.get("measures"),
                )
            )
        elif vsql:
            errors.extend(
                verify_sql_order_sequence(
                    contract["order_by"],
                    str(vsql),
                    dialect=str(st.get("backend") or "sqlite"),
                    measures=contract.get("measures"),
                )
            )
        elif not is_product_step:
            errors.extend(
                verify_order_sequence_against_contract(
                    contract["order_by"],
                    target_step,
                    measures=contract.get("measures"),
                )
            )

    if target_step.get("verified_read_sql") or target_step.get("amount_product") or target_step.get("rank_amount_product"):
        return errors

    if not contract.get("requires_planning"):
        if contract.get("having_count", 0) > 0 and len(target_step.get("having") or []) < contract["having_count"]:
            errors.append("Contract obligation lost: HAVING threshold was dropped.")
        step_aggs = target_step.get("aggregates") or []
        for cm in contract.get("measures") or []:
            if str(cm.get("aggregate") or "").upper() == "COUNT_DISTINCT" and cm.get("table") and cm.get("column"):
                tbl_l, col_l = cm["table"].casefold(), cm["column"].casefold()
                downgraded = any(
                    str(sa.get("table") or "").casefold() == tbl_l
                    and str(sa.get("column") or "").casefold() == col_l
                    and str(sa.get("function") or "").upper() == "COUNT"
                    and not sa.get("distinct")
                    for sa in step_aggs
                )
                if downgraded:
                    errors.append(
                        f"Contract obligation lost: COUNT(DISTINCT {cm['table']}.{cm['column']}) was downgraded to non-distinct COUNT."
                    )
    return errors


def _reachable_tables_from_scope(
    scope: Scope,
    non_index: dict[str, Any],
    seen: set[int] | None = None,
) -> set[str]:
    """Return physical tables actually reachable from `scope`'s FROM/JOIN graph (excluding dead/unused CTEs)."""
    seen_ids = (seen or set()) | {id(scope)}
    tables: set[str] = set()
    for _, (_, source) in scope.selected_sources.items():
        if isinstance(source, exp.Table):
            if real := relation_name(source, non_index):
                tables.add(real)
        elif isinstance(source, Scope) and id(source) not in seen_ids:
            if source.set_operation_scopes:
                for branch in source.set_operation_scopes:
                    if id(branch) not in seen_ids:
                        tables |= _reachable_tables_from_scope(branch, non_index, seen_ids)
            else:
                tables |= _reachable_tables_from_scope(source, non_index, seen_ids)
    return tables


def _extract_limit_int(select_expr: exp.Select) -> int | None:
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


def verify_sql_against_contract(
    contract: dict[str, Any] | None,
    expressions: list[exp.Expression],
    schema: dict[str, Any] | None,
    step: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
) -> list[str]:
    """Verify the drafted SQL AST itself honors frozen contract subject, live reachability, limit, and distinctness."""
    if not contract or not expressions or not schema:
        return []
    st = state or {}
    step = step or {}
    # Downstream consumer stages with an explicit result_ref follow their producer edge, not stage_1's subject.
    if step.get("result_ref"):
        return []
    plan = st.get("plan") or []
    sql_indices = [i for i, s in enumerate(plan) if isinstance(s, dict) and s.get("kind") == "sql"]
    cur_idx = int(st.get("step_index") or 0)
    if sql_indices and cur_idx != sql_indices[0] and step.get("contract_hash") != contract.get("contract_hash"):
        return []

    non_index = {k: v for k, v in schema.items() if isinstance(v, dict) and v.get("kind") != "index"}
    if not non_index:
        return []
    if (
        contract.get("source_fingerprint")
        and st.get("source_fingerprint")
        and contract["source_fingerprint"] != st["source_fingerprint"]
    ):
        return [f"Contract {contract.get('contract_hash', '')}: active source changed mid-turn."]
    if (
        contract.get("target_db")
        and st.get("target_db")
        and contract["target_db"] != st["target_db"]
    ):
        return [f"Contract {contract.get('contract_hash', '')}: active database changed mid-turn."]

    expr = expressions[-1]
    if not isinstance(expr, (exp.Select, exp.Union)):
        return []
    try:
        scopes = traverse_scope(expr)
    except OptimizeError:
        return []
    if not scopes:
        return []
    outer = scopes[-1]
    outer_sel = outer.expression
    errors: list[str] = []
    c_hash = contract.get("contract_hash") or "none"

    c_entity = _norm_entity(contract.get("entity"), non_index)
    if c_entity and c_entity in non_index:
        live_tables = _reachable_tables_from_scope(outer, non_index)
        if c_entity not in live_tables:
            errors.append(
                f"[contract={c_hash} role=entity] Target entity `{c_entity}` is unreachable from live FROM/JOIN "
                f"sources ({', '.join(sorted(live_tables)) or 'none'}); do not isolate `{c_entity}` in a dead CTE."
            )

    if isinstance(outer_sel, exp.Select):
        c_limit = contract.get("limit")
        sql_limit = _extract_limit_int(outer_sel)
        has_rank_cutoff = bool(
            re.search(r"\b(?:ROW_NUMBER|RANK|DENSE_RANK)\s*\(", expr.sql(dialect="sqlite"), re.I)
            and re.search(r"<=\s*\d+|=\s*1\b", expr.sql(dialect="sqlite"), re.I)
        )
        if c_limit == 0 and sql_limit != 0:
            errors.append(f"[contract={c_hash} role=limit] Contract requires LIMIT 0.")
        elif isinstance(c_limit, int) and c_limit > 0:
            if sql_limit is not None and sql_limit != c_limit:
                errors.append(f"[contract={c_hash} role=limit] SQL LIMIT {sql_limit} violates contract limit {c_limit}.")
            elif (
                sql_limit is None
                and c_limit > 1
                and contract.get("tie_policy") != "all_ties"
                and not has_rank_cutoff
            ):
                errors.append(f"[contract={c_hash} role=limit] SQL must enforce LIMIT {c_limit}.")

        if contract.get("result_distinct") == "distinct":
            has_distinct = bool(outer_sel.args.get("distinct"))
            has_group = bool(outer_sel.args.get("group"))
            if not has_distinct and not has_group:
                errors.append(f"[contract={c_hash} role=distinct] Contract requires SELECT DISTINCT.")

        if (
            contract.get("order_by")
            and not contract.get("requires_planning")
            and not step.get("prior_result_order")
            and not step.get("amount_product")
            and not step.get("rank_amount_product")
        ):
            from agent.contracts.bindings import verify_sql_order_sequence
            errors.extend(
                verify_sql_order_sequence(
                    contract["order_by"],
                    expr.sql(dialect=str(st.get("backend") or "sqlite")),
                    dialect=str(st.get("backend") or "sqlite"),
                    measures=contract.get("measures"),
                )
            )

        if not contract.get("requires_planning"):
            for cm in contract.get("measures") or []:
                if str(cm.get("aggregate") or "").upper() == "COUNT_DISTINCT" and cm.get("column"):
                    col_l = str(cm["column"]).lower()
                    distinct_counts = [
                        c for c in outer_sel.find_all(exp.Count)
                        if isinstance(c.this, exp.Distinct)
                        and any(col.name.lower() == col_l for col in c.find_all(exp.Column))
                    ]
                    plain_counts = [
                        c for c in outer_sel.find_all(exp.Count)
                        if not isinstance(c.this, exp.Distinct)
                        and isinstance(c.this, exp.Column)
                        and c.this.name.lower() == col_l
                    ]
                    if plain_counts and not distinct_counts:
                        errors.append(
                            f"[contract={c_hash} role=measure] Aggregate COUNT({cm['column']}) must be COUNT(DISTINCT {cm['column']})."
                        )
    return errors
