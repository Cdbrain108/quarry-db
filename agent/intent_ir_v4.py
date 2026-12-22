"""Authoritative IntentIR v4 and ReadContractV4 models with strict carrier invariants.

Coexists cleanly beside v3 IntentIR/TaskSpec so legacy tests and shadow diffs run side by side.
Separate namespace (`v4:`) prevents comparing v3 and v4 contract hashes directly.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent.intent_ir import ColRef, FollowUpMeta, LiteralValue, SpanEvidence, TimeWindow, nfkc_casefold

SelectionMode = Literal["all", "exact_n", "with_ties", "one", "offset_only", "unresolved"]
OrderDir = Literal["ASC", "DESC"]
NullsOrder = Literal["FIRST", "LAST", "UNSPECIFIED"]
SlotRole = Literal["label", "metric", "identity"]
ProvenanceKind = Literal[
    "user_span", "clarification", "prior_run", "glossary",
    "schema", "documented_default", "reader_inference",
]
ExprOp = Literal[
    "column", "literal", "row_count", "count", "count_distinct",
    "sum", "avg", "min", "max", "median", "stddev",
    "product", "ratio", "percentage", "coalesce", "calendar_bucket", "formula",
]


class _FrozenV4(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ProvenanceV4(_FrozenV4):
    id: str
    kind: ProvenanceKind
    span: SpanEvidence | None = None
    evidence_refs: tuple[str, ...] = ()
    rule_id: str | None = None


class PopulationV4(_FrozenV4):
    id: str
    source_role: str
    contribution_key: tuple[str, ...] = ()
    join_edges: tuple[str, ...] = ()
    predicate_ids: tuple[str, ...] = ()
    inclusion: Literal["matched_only", "include_unmatched"] = "matched_only"
    group_refs: tuple[str, ...] = ()


class ExpressionV4(_FrozenV4):
    id: str
    op: ExprOp
    args: tuple[str, ...] = ()
    source_role: str | None = None
    column: ColRef | None = None
    literal: LiteralValue | None = None
    distinct: bool = False
    population_id: str | None = None
    type: str | None = None
    null_policy: str | None = None
    denominator_population_id: str | None = None
    scale: float | None = None
    round_digits: int | None = None
    bucket_unit: str | None = None
    timezone: str | None = None
    glossary_revision: str | None = None
    formula_tag: str | None = None
    label: str | None = None  # Informational alias only; excluded from semantic hash


class OutputSlotV4(_FrozenV4):
    id: str
    expr_ref: str
    source_refs: tuple[str, ...] = ()
    population_id: str | None = None
    grain_refs: tuple[str, ...] = ()
    role: SlotRole = "metric"
    required: bool = True
    span: SpanEvidence | None = None
    origin_ref: str | None = None


class FilterV4(_FrozenV4):
    id: str
    lhs_ref: str
    op: Literal["=", "!=", ">", ">=", "<", "<=", "in", "not_in", "between", "like", "is_null", "not_null"]
    values: tuple[LiteralValue, ...] = ()
    comparison: str | None = None
    scope: Literal["where", "join_on", "aggregate"] = "where"
    edge_id: str | None = None
    origin_ref: str | None = None


class HavingV4(_FrozenV4):
    id: str
    expr_ref: str
    op: Literal[">", ">=", "<", "<=", "=", "!="]
    threshold: int | float
    grain_refs: tuple[str, ...] = ()
    origin_ref: str | None = None


class OrderKeyV4(_FrozenV4):
    expr_ref: str
    direction: OrderDir = "DESC"
    nulls: NullsOrder = "UNSPECIFIED"
    collation_id: str | None = None
    origin_ref: str | None = None


class SelectionV4(_FrozenV4):
    mode: SelectionMode = "all"
    take: int | None = Field(default=None, ge=0)
    skip: int | None = Field(default=None, ge=0)
    partition_refs: tuple[str, ...] = ()
    peer_order: tuple[OrderKeyV4, ...] = ()
    tiebreak_order: tuple[OrderKeyV4, ...] = ()
    origin_ref: str | None = None

    @model_validator(mode="after")
    def _validate_carrier_invariants(self) -> "SelectionV4":
        if self.mode == "all":
            if self.take is not None or self.skip not in (None, 0):
                raise ValueError("Selection mode 'all' requires take=None and skip in (None, 0).")
        elif self.mode == "one":
            if self.take != 1:
                raise ValueError("Selection mode 'one' requires take=1.")
        elif self.mode == "exact_n":
            if self.take is None or self.take < 0:
                raise ValueError("Selection mode 'exact_n' requires take >= 0.")
        elif self.mode == "with_ties":
            if self.take is None or self.take <= 0 or not self.peer_order:
                raise ValueError("Selection mode 'with_ties' requires take > 0 and nonempty peer_order.")
        elif self.mode == "offset_only":
            if self.take is not None or self.skip is None or self.skip <= 0 or not self.peer_order:
                raise ValueError("Selection mode 'offset_only' requires take=None, skip > 0, and nonempty peer_order.")
        return self


class DependencyV4(_FrozenV4):
    producer_stage_id: str
    result_name: str
    output_ref: str
    consumer_stage_id: str
    role: str = "filter"
    value_type: str | None = None
    prior_run_id: str | None = None


class IntentIRV4(_FrozenV4):
    version: Literal["v4"] = "v4"
    act: Literal["read"] = "read"
    stage_id: str = "stage_1"
    entity_table: str
    role_bindings: tuple[tuple[str, str], ...] = ()
    grain_columns: tuple[ColRef, ...] = ()
    bucket_groups: tuple[str, ...] = ()
    populations: tuple[PopulationV4, ...] = ()
    exprs: tuple[ExpressionV4, ...] = ()
    outputs: tuple[OutputSlotV4, ...] = ()
    filters: tuple[FilterV4, ...] = ()
    having: tuple[HavingV4, ...] = ()
    time_window: TimeWindow | None = None
    inclusion_policy: Literal["matched_only", "include_unmatched"] = "matched_only"
    result_distinct: Literal["all", "distinct"] | None = None
    display_order: tuple[OrderKeyV4, ...] = ()
    selection: SelectionV4 = Field(default_factory=SelectionV4)
    follow_up: FollowUpMeta = Field(default_factory=FollowUpMeta)
    dependencies: tuple[DependencyV4, ...] = ()
    unresolved: tuple[str, ...] = ()
    provenance: tuple[ProvenanceV4, ...] = ()

    @model_validator(mode="after")
    def _validate_refs_and_cycles(self) -> "IntentIRV4":
        expr_map = {e.id: e for e in self.exprs}
        if len(expr_map) != len(self.exprs):
            raise ValueError("Duplicate ExpressionV4 IDs are forbidden.")
        # Cycle check on expression args
        visiting: set[str] = set()
        visited: set[str] = set()

        def _visit(eid: str) -> None:
            if eid in visited:
                return
            if eid in visiting:
                raise ValueError(f"Cycle detected in ExpressionV4 graph at {eid!r}.")
            visiting.add(eid)
            expr = expr_map.get(eid)
            if expr is not None:
                for arg in expr.args:
                    if arg in expr_map:
                        _visit(arg)
            visiting.remove(eid)
            visited.add(eid)

        for eid in expr_map:
            _visit(eid)

        for out in self.outputs:
            if out.expr_ref not in expr_map:
                raise ValueError(f"OutputSlotV4 {out.id!r} references missing expr_ref {out.expr_ref!r}.")
        for ok in self.display_order:
            if ok.expr_ref not in expr_map:
                raise ValueError(f"display_order references missing expr_ref {ok.expr_ref!r}.")
        for h in self.having:
            if h.expr_ref not in expr_map:
                raise ValueError(f"HavingV4 {h.id!r} references missing expr_ref {h.expr_ref!r}.")
        return self


class ReadContractV4(_FrozenV4):
    version: Literal["v4"] = "v4"
    stage_id: str = "stage_1"
    revision: int = 0
    target_db: str | None = None
    source_fingerprint: str | None = None
    schema_sha256: str | None = None
    glossary_sha256: str | None = None
    ir: IntentIRV4
    semantic_hash: str = ""
    contract_hash: str = ""


def _canonical_expr_tuple(expr_id: str, expr_map: dict[str, ExpressionV4]) -> tuple[Any, ...]:
    expr = expr_map.get(expr_id)
    if expr is None:
        return ("unresolved", expr_id)
    col_key = (
        nfkc_casefold(expr.column.table),
        nfkc_casefold(expr.column.column),
    ) if expr.column else None
    lit_key = repr(expr.literal.value) if expr.literal else None
    arg_keys = tuple(_canonical_expr_tuple(a, expr_map) for a in expr.args)
    return (
        expr.op,
        nfkc_casefold(expr.source_role),
        col_key,
        lit_key,
        bool(expr.distinct),
        nfkc_casefold(expr.population_id),
        nfkc_casefold(expr.denominator_population_id),
        nfkc_casefold(expr.type),
        nfkc_casefold(expr.glossary_revision),
        arg_keys,
        nfkc_casefold(expr.formula_tag),
        nfkc_casefold(expr.bucket_unit),
        expr.scale,
        expr.round_digits,
        nfkc_casefold(expr.null_policy),
        nfkc_casefold(expr.timezone),
    )


def canonical_v4_semantic_body(ir: IntentIRV4) -> dict[str, Any]:
    """ID-independent canonical semantic structure for hashing and comparison."""
    expr_map = {e.id: e for e in ir.exprs}
    outputs = sorted(
        [
            {
                "expr": _canonical_expr_tuple(o.expr_ref, expr_map),
                "role": o.role,
                "required": bool(o.required),
            }
            for o in ir.outputs
        ],
        key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=False),
    )
    filters = sorted(
        [
            {
                "lhs": _canonical_expr_tuple(f.lhs_ref, expr_map),
                "op": f.op,
                "values": sorted(repr(v.value) for v in f.values) if f.op in {"in", "not_in"} else [repr(v.value) for v in f.values],
                "comparison": f.comparison,
                "scope": f.scope,
                "edge_id": nfkc_casefold(f.edge_id),
            }
            for f in ir.filters
        ],
        key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=False),
    )
    having = sorted(
        [
            {
                "expr": _canonical_expr_tuple(h.expr_ref, expr_map),
                "op": h.op,
                "threshold": float(h.threshold) if isinstance(h.threshold, (int, float)) else h.threshold,
            }
            for h in ir.having
        ],
        key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=False),
    )
    display_order = [
        {
            "expr": _canonical_expr_tuple(ok.expr_ref, expr_map),
            "direction": ok.direction,
            "nulls": ok.nulls,
            "collation_id": ok.collation_id,
        }
        for ok in ir.display_order
    ]
    sel = ir.selection
    selection = {
        "mode": sel.mode,
        "take": sel.take,
        "skip": 0 if sel.skip is None else sel.skip,
        "partition": sorted(_canonical_expr_tuple(r, expr_map) for r in sel.partition_refs),
        "peer_order": [
            {
                "expr": _canonical_expr_tuple(ok.expr_ref, expr_map),
                "direction": ok.direction,
                "nulls": ok.nulls,
                "collation_id": ok.collation_id,
            }
            for ok in sel.peer_order
        ],
        "tiebreak_order": [
            {
                "expr": _canonical_expr_tuple(ok.expr_ref, expr_map),
                "direction": ok.direction,
                "nulls": ok.nulls,
                "collation_id": ok.collation_id,
            }
            for ok in sel.tiebreak_order
        ],
    }
    time_window = (
        {
            "column": (
                nfkc_casefold(ir.time_window.column.table),
                nfkc_casefold(ir.time_window.column.column),
            ),
            "start_inclusive": ir.time_window.start_inclusive,
            "end_exclusive": ir.time_window.end_exclusive,
        }
        if ir.time_window is not None
        else None
    )
    role_bindings = sorted(
        (nfkc_casefold(role), nfkc_casefold(target))
        for role, target in ir.role_bindings
    )
    populations = sorted(
        [
            {
                "source_role": nfkc_casefold(p.source_role),
                "contribution_key": sorted(nfkc_casefold(k) for k in p.contribution_key),
                "join_edges": sorted(nfkc_casefold(e) for e in p.join_edges),
                "predicate_count": len(p.predicate_ids),
                "inclusion": p.inclusion,
                "group_count": len(p.group_refs),
            }
            for p in ir.populations
        ],
        key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=False),
    )
    dependencies = sorted(
        [
            {
                "producer_stage_id": nfkc_casefold(d.producer_stage_id),
                "result_name": nfkc_casefold(d.result_name),
                "output_ref": nfkc_casefold(d.output_ref),
                "consumer_stage_id": nfkc_casefold(d.consumer_stage_id),
                "role": nfkc_casefold(d.role),
                "value_type": nfkc_casefold(d.value_type),
                "prior_run_id": d.prior_run_id,
            }
            for d in ir.dependencies
        ],
        key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=False),
    )
    unresolved = sorted(nfkc_casefold(u) for u in ir.unresolved)
    return {
        "version": "v4",
        "entity": nfkc_casefold(ir.entity_table),
        "role_bindings": role_bindings,
        "grain": sorted(f"{nfkc_casefold(c.table)}.{nfkc_casefold(c.column)}" for c in ir.grain_columns),
        "bucket_groups": sorted(nfkc_casefold(b) for b in ir.bucket_groups),
        "populations": populations,
        "outputs": outputs,
        "filters": filters,
        "having": having,
        "time_window": time_window,
        "inclusion": ir.inclusion_policy,
        "result_distinct": ir.result_distinct or "all",
        "display_order": display_order,
        "selection": selection,
        "dependencies": dependencies,
        "unresolved": unresolved,
    }


def v4_semantic_hash(ir: IntentIRV4) -> str:
    blob = json.dumps(canonical_v4_semantic_body(ir), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "v4s:" + hashlib.sha256(blob).hexdigest()[:20]


def v4_contract_hash(contract_body: dict[str, Any]) -> str:
    blob = json.dumps(contract_body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "v4c:" + hashlib.sha256(blob).hexdigest()[:20]
