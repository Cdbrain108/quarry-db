"""Binding layer for IntentIR v4: GroundingFacts, Candidate conversion, contract sealing, and order checks."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

import config
from agent.intent_ir import ColRef, LiteralValue, TimeWindow, nfkc_casefold
from agent.intent_ir_v4 import (
    ExpressionV4,
    FilterV4,
    HavingV4,
    IntentIRV4,
    OrderKeyV4,
    OutputSlotV4,
    PopulationV4,
    ProvenanceV4,
    ReadContractV4,
    SelectionV4,
    v4_contract_hash,
    v4_semantic_hash,
)

IntentMode = Literal["legacy", "shadow", "enforce"]

_AGG_TO_OP: dict[str, str] = {
    "COUNT": "count",
    "COUNT_DISTINCT": "count_distinct",
    "SUM": "sum",
    "AVG": "avg",
    "MIN": "min",
    "MAX": "max",
    "MEDIAN": "median",
    "STDDEV": "stddev",
    "RATIO": "ratio",
    "PERCENTAGE": "percentage",
    "NONE": "column",
}


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class GroundingFacts(_Frozen):
    """Immutable, pre-grounded evidence passed into pure semantic equivalence."""

    request_full_population: bool = False
    has_partition_selection: bool = False
    peer_key_unique: bool = False
    # Approved explicit literal mappings keyed by "table.column" -> {lower_alias: canonical_stored_value}
    approved_value_mappings: dict[str, dict[str, str]] = Field(default_factory=dict)
    # Columns explicitly proven case-insensitive under the active engine/collation for the requested comparison
    case_insensitive_columns: frozenset[str] = frozenset()
    # Explicitly bound ordered keys from user request/clarification (only when uniquely resolved)
    bound_display_order: tuple[tuple[str, str], ...] = ()  # ((expr_key, ASC|DESC), ...)
    schema_columns: frozenset[str] = frozenset()


class Candidate(_Frozen):
    role: Literal["A", "B", "choice", "prior"]
    ir: IntentIRV4
    provenance_tags: tuple[str, ...] = ()
    valid: bool = True
    error_code: str | None = None


class ComparisonDifference(_Frozen):
    path: str
    left: Any = None
    right: Any = None
    materiality: Literal["output", "population", "membership", "order", "value"] = "membership"
    rule_id: str = "legacy.unclassified.v1"
    evidence_refs: tuple[str, ...] = ()


class ComparisonResult(_Frozen):
    action: Literal["agree", "resolve", "clarify", "abstain", "needs_plan"]
    merged_ir: IntentIRV4 | None = None
    diffs: tuple[ComparisonDifference, ...] = ()
    rules: tuple[dict[str, str], ...] = ()


def intent_mode() -> IntentMode:
    raw = str(config.get_setting("QUARRY_INTENT_MODE", "legacy") or "legacy").strip().lower()
    if raw in {"shadow", "enforce"}:
        return raw  # type: ignore[return-value]
    return "legacy"


def intent_mode_status() -> dict[str, Any]:
    """Explicitly report requested vs active intent mode so unpromoted 'enforce' is never disguised as active."""
    requested = intent_mode()
    if requested == "enforce":
        return {
            "requested_mode": "enforce",
            "effective_mode": "legacy",
            "shadow_active": True,
            "enforce_available": False,
            "note": "IntentIR v4 enforcement is not promoted; running legacy authoritative with shadow diff only.",
        }
    return {
        "requested_mode": requested,
        "effective_mode": "legacy",
        "shadow_active": requested == "shadow",
        "enforce_available": False,
        "note": None,
    }


def _parse_order_entry(raw: Any) -> tuple[str, str]:
    """Parse an order string or Step dict (preserving aggregate function & distinctness) into (expr_key, dir)."""
    if isinstance(raw, dict):
        col = str(raw.get("column") or raw.get("expr") or raw.get("name") or "").strip()
        tbl = str(raw.get("table") or "").strip()
        base = f"{tbl}.{col}" if tbl and col and "." not in col else col
        fn = str(raw.get("function") or raw.get("aggregate") or "").strip().upper()
        if fn and fn != "NONE":
            if fn == "COUNT" and raw.get("distinct"):
                fn = "COUNT_DISTINCT"
            key = f"{fn}({base})" if base else fn
        else:
            key = base
        direction = str(raw.get("direction") or "ASC").strip().upper()
        return (key, "DESC" if direction == "DESC" else "ASC")
    text = str(raw or "").strip()
    if not text:
        return ("", "ASC")
    m = re.match(r"^(.*?)\s+(ASC|DESC)(?:\s+NULLS\s+(?:FIRST|LAST))?$", text, re.I)
    if m:
        return (m.group(1).strip(), m.group(2).upper())
    return (text, "ASC")


def bind_candidate(
    spec_dict: dict[str, Any] | None,
    *,
    role: Literal["A", "B", "choice", "prior"] = "A",
    stage_id: str = "stage_1",
) -> Candidate | None:
    """Convert a raw TaskSpec dictionary into an immutable IntentIRV4 without destructive defaults."""
    if not isinstance(spec_dict, dict):
        return None
    entity = str(spec_dict.get("entity") or "").strip()
    if not entity:
        return None

    exprs: list[ExpressionV4] = []
    outputs: list[OutputSlotV4] = []
    provenance: list[ProvenanceV4] = []
    alias_to_expr: dict[str, str] = {}

    def _add_prov(kind: str, rule_id: str | None = None) -> str:
        pid = f"p{len(provenance) + 1}"
        provenance.append(ProvenanceV4(id=pid, kind=kind, rule_id=rule_id))  # type: ignore[arg-type]
        return pid

    def _add_expr(**kwargs: Any) -> str:
        eid = f"e{len(exprs) + 1}"
        exprs.append(ExpressionV4(id=eid, **kwargs))
        return eid

    group_cols: list[ColRef] = []
    for g in spec_dict.get("group_by") or []:
        if isinstance(g, dict) and g.get("table") and g.get("column"):
            ref = ColRef(table=str(g["table"]), column=str(g["column"]))
            group_cols.append(ref)
            eid = _add_expr(op="column", column=ref, source_role=ref.table)
            alias_to_expr[nfkc_casefold(f"{ref.table}.{ref.column}")] = eid
            alias_to_expr.setdefault(nfkc_casefold(ref.column), eid)
            outputs.append(
                OutputSlotV4(
                    id=f"o{len(outputs) + 1}",
                    expr_ref=eid,
                    role="identity",
                    required=True,
                    origin_ref=_add_prov("reader_inference"),
                )
            )

    for m in spec_dict.get("measures") or []:
        if not isinstance(m, dict):
            continue
        agg_raw = str(m.get("aggregate") or "NONE").upper()
        op = _AGG_TO_OP.get(agg_raw, "formula" if m.get("formula") else "column")
        col_dict = m.get("column") if isinstance(m.get("column"), dict) else None
        col_ref = (
            ColRef(table=str(col_dict["table"]), column=str(col_dict["column"]))
            if col_dict and col_dict.get("table") and col_dict.get("column")
            else None
        )
        eid = _add_expr(
            op=op,
            column=col_ref,
            source_role=col_ref.table if col_ref else entity,
            distinct=(agg_raw == "COUNT_DISTINCT" or bool(m.get("distinct"))),
            formula_tag=str(m.get("formula")) if m.get("formula") else None,
            round_digits=m.get("round_digits") if isinstance(m.get("round_digits"), int) else None,
            label=str(m.get("name") or "").strip() or None,
        )
        name = str(m.get("name") or "").strip()
        if name:
            alias_to_expr[nfkc_casefold(name)] = eid
        if col_ref:
            alias_to_expr.setdefault(nfkc_casefold(f"{col_ref.table}.{col_ref.column}"), eid)
            alias_to_expr.setdefault(nfkc_casefold(col_ref.column), eid)
        outputs.append(
            OutputSlotV4(
                id=f"o{len(outputs) + 1}",
                expr_ref=eid,
                role="metric",
                required=bool(m.get("projected", True)),
                origin_ref=_add_prov("reader_inference"),
            )
        )

    filters: list[FilterV4] = []
    unresolved: list[str] = []
    for f in spec_dict.get("filters") or []:
        if not isinstance(f, dict) or not isinstance(f.get("column"), dict):
            unresolved.append("unrepresentable_filter:malformed")
            continue
        fc = f["column"]
        if not fc.get("table") or not fc.get("column"):
            unresolved.append("unrepresentable_filter:missing_column")
            continue
        col_ref = ColRef(table=str(fc["table"]), column=str(fc["column"]))
        lhs_id = alias_to_expr.get(nfkc_casefold(f"{col_ref.table}.{col_ref.column}"))
        if lhs_id is None:
            lhs_id = _add_expr(op="column", column=col_ref, source_role=col_ref.table)
            alias_to_expr[nfkc_casefold(f"{col_ref.table}.{col_ref.column}")] = lhs_id
        raw_op = str(f.get("operator") or "=").lower()
        allowed_ops = {"=", "!=", ">", ">=", "<", "<=", "in", "not_in", "between", "like", "is_null", "not_null"}
        if raw_op not in allowed_ops:
            unresolved.append(f"unrepresentable_filter_op:{raw_op}:{col_ref.table}.{col_ref.column}")
            continue
        op = raw_op
        raw_val = f.get("value")
        val_tuple: tuple[LiteralValue, ...]
        if op in {"is_null", "not_null"}:
            val_tuple = ()
        elif isinstance(raw_val, list):
            val_tuple = tuple(LiteralValue(value=v, source="user_span") for v in raw_val)
        else:
            val_tuple = (LiteralValue(value=raw_val, source="user_span"),)
        raw_scope = str(f.get("scope") or "where").lower()
        scope = raw_scope if raw_scope in {"where", "join_on", "aggregate"} else "where"
        filters.append(
            FilterV4(
                id=f"f{len(filters) + 1}",
                lhs_ref=lhs_id,
                op=op,  # type: ignore[arg-type]
                values=val_tuple,
                comparison=str(f["comparison"]) if f.get("comparison") else None,
                scope=scope,  # type: ignore[arg-type]
                edge_id=str(f["edge_id"]) if f.get("edge_id") else None,
                origin_ref=_add_prov("reader_inference"),
            )
        )

    having_list: list[HavingV4] = []
    for h in spec_dict.get("having") or []:
        if not isinstance(h, dict):
            unresolved.append("unrepresentable_having:malformed")
            continue
        agg_raw = str(h.get("aggregate") or "COUNT").upper()
        if agg_raw not in _AGG_TO_OP:
            unresolved.append(f"unrepresentable_having_agg:{agg_raw}")
            continue
        op = _AGG_TO_OP[agg_raw]
        hcol = h.get("column") if isinstance(h.get("column"), dict) else None
        col_ref = (
            ColRef(table=str(hcol["table"]), column=str(hcol["column"]))
            if hcol and hcol.get("table") and hcol.get("column")
            else None
        )
        eid = _add_expr(
            op=op,
            column=col_ref,
            source_role=col_ref.table if col_ref else entity,
            distinct=(agg_raw == "COUNT_DISTINCT"),
        )
        raw_hop = str(h.get("operator") or ">=")
        if raw_hop not in {">", ">=", "<", "<=", "=", "!="}:
            unresolved.append(f"unrepresentable_having_op:{raw_hop}")
            continue
        raw_thr = h.get("threshold")
        if not isinstance(raw_thr, (int, float)) or isinstance(raw_thr, bool):
            unresolved.append(f"unrepresentable_having_threshold:{raw_thr!r}")
            continue
        having_list.append(
            HavingV4(
                id=f"h{len(having_list) + 1}",
                expr_ref=eid,
                op=raw_hop,  # type: ignore[arg-type]
                threshold=raw_thr,
                origin_ref=_add_prov("reader_inference"),
            )
        )

    display_order: list[OrderKeyV4] = []
    for raw_ord in spec_dict.get("order_by") or []:
        key, direction = _parse_order_entry(raw_ord)
        if not key:
            continue
        norm_key = nfkc_casefold(key)
        eid = alias_to_expr.get(norm_key) or alias_to_expr.get(norm_key.split(".")[-1])
        if eid is None:
            if "." in key:
                t, c = key.split(".", 1)
                eid = _add_expr(op="column", column=ColRef(table=t, column=c), source_role=t)
            else:
                eid = _add_expr(op="formula", formula_tag=key, source_role=entity)
            alias_to_expr[norm_key] = eid
        display_order.append(
            OrderKeyV4(
                expr_ref=eid,
                direction=direction,  # type: ignore[arg-type]
                origin_ref=_add_prov("reader_inference"),
            )
        )

    raw_limit = spec_dict.get("limit")
    raw_offset = spec_dict.get("offset")
    tie_policy = str(spec_dict.get("tie_policy") or "exact_limit").lower()
    prov_sel = _add_prov("reader_inference")
    if raw_limit is None:
        if isinstance(raw_offset, int) and raw_offset > 0:
            if display_order:
                selection = SelectionV4(
                    mode="offset_only",
                    take=None,
                    skip=raw_offset,
                    peer_order=tuple(display_order[:1]),
                    origin_ref=prov_sel,
                )
            else:
                unresolved.append(f"unresolved_offset_without_order:{raw_offset}")
                selection = SelectionV4(mode="unresolved", take=None, skip=raw_offset, origin_ref=prov_sel)
        else:
            selection = SelectionV4(mode="all", take=None, skip=0 if raw_offset == 0 else None, origin_ref=prov_sel)
    elif raw_limit == 0:
        selection = SelectionV4(mode="exact_n", take=0, skip=raw_offset, origin_ref=prov_sel)
    elif raw_limit == 1 and tie_policy == "deterministic_one":
        selection = SelectionV4(mode="one", take=1, skip=raw_offset, peer_order=tuple(display_order[:1]), origin_ref=prov_sel)
    elif tie_policy == "all_ties":
        if display_order:
            selection = SelectionV4(
                mode="with_ties",
                take=int(raw_limit),
                skip=raw_offset,
                peer_order=tuple(display_order[:1]),
                origin_ref=prov_sel,
            )
        else:
            unresolved.append("unresolved_ties_without_order")
            selection = SelectionV4(mode="unresolved", take=int(raw_limit), skip=raw_offset, origin_ref=prov_sel)
    else:
        selection = SelectionV4(
            mode="exact_n",
            take=int(raw_limit),
            skip=raw_offset,
            peer_order=tuple(display_order[:1]),
            origin_ref=prov_sel,
        )

    time_window: TimeWindow | None = None
    tr = spec_dict.get("time_range")
    if isinstance(tr, dict):
        tr_col = tr.get("column")
        if isinstance(tr_col, dict) and tr_col.get("table") and tr_col.get("column"):
            time_window = TimeWindow(
                column=ColRef(table=str(tr_col["table"]), column=str(tr_col["column"])),
                start_inclusive=str(tr["start"]) if tr.get("start") is not None else (
                    str(tr["start_inclusive"]) if tr.get("start_inclusive") is not None else None
                ),
                end_exclusive=str(tr["end"]) if tr.get("end") is not None else (
                    str(tr["end_exclusive"]) if tr.get("end_exclusive") is not None else None
                ),
            )
        else:
            unresolved.append("unrepresentable_time_range:missing_column")

    role_bindings: list[tuple[str, str]] = []
    raw_roles = spec_dict.get("role_bindings")
    if isinstance(raw_roles, dict):
        role_bindings = [(str(k), str(v)) for k, v in sorted(raw_roles.items())]
    elif isinstance(raw_roles, (list, tuple)):
        for item in raw_roles:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                role_bindings.append((str(item[0]), str(item[1])))

    for mf in spec_dict.get("missing_facts") or ():
        if mf:
            unresolved.append(f"missing_fact:{str(mf).strip()}")
    for unk in spec_dict.get("unknowns") or ():
        if isinstance(unk, dict):
            key = unk.get("question") or unk.get("topic") or unk.get("field") or str(unk)
            unresolved.append(f"unknown:{str(key).strip()}")
        elif unk:
            unresolved.append(f"unknown:{str(unk).strip()}")

    ir = IntentIRV4(
        stage_id=stage_id,
        entity_table=entity,
        role_bindings=tuple(role_bindings),
        grain_columns=tuple(group_cols),
        bucket_groups=tuple(str(b) for b in (spec_dict.get("bucket_groups") or ())),
        populations=(
            PopulationV4(
                id="pop1",
                source_role=entity,
                inclusion=spec_dict.get("inclusion_policy") if spec_dict.get("inclusion_policy") in {"matched_only", "include_unmatched"} else "matched_only",
            ),
        ),
        exprs=tuple(exprs),
        outputs=tuple(outputs),
        filters=tuple(filters),
        having=tuple(having_list),
        time_window=time_window,
        inclusion_policy=spec_dict.get("inclusion_policy") if spec_dict.get("inclusion_policy") in {"matched_only", "include_unmatched"} else "matched_only",
        result_distinct=spec_dict.get("result_distinct") if spec_dict.get("result_distinct") in {"all", "distinct"} else None,
        display_order=tuple(display_order),
        selection=selection,
        unresolved=tuple(unresolved),
        provenance=tuple(provenance),
    )
    return Candidate(role=role, ir=ir)


def seal_v4_contract(
    ir: IntentIRV4,
    *,
    stage_id: str = "stage_1",
    revision: int = 0,
    target_db: str | None = None,
    source_fingerprint: str | None = None,
    schema_sha256: str | None = None,
    glossary_sha256: str | None = None,
) -> ReadContractV4:
    """Seal an immutable ReadContractV4 with distinct semantic and contract hashes."""
    sem_hash = v4_semantic_hash(ir)
    body = {
        "version": "v4",
        "stage_id": stage_id,
        "revision": int(revision),
        "target_db": target_db,
        "source_fingerprint": source_fingerprint,
        "schema_sha256": schema_sha256,
        "glossary_sha256": glossary_sha256,
        "semantic_hash": sem_hash,
        "provenance_count": len(ir.provenance),
    }
    return ReadContractV4(
        stage_id=stage_id,
        revision=int(revision),
        target_db=target_db,
        source_fingerprint=source_fingerprint,
        schema_sha256=schema_sha256,
        glossary_sha256=glossary_sha256,
        ir=ir,
        semantic_hash=sem_hash,
        contract_hash=v4_contract_hash(body),
    )


def order_sequence_from_step(step: dict[str, Any]) -> list[tuple[str, str]]:
    """Extract normalized ordered (key, ASC|DESC) sequence across ordinary and formula order fields."""
    seq: list[tuple[str, str]] = []
    for raw in step.get("order_by") or []:
        key, direction = _parse_order_entry(raw)
        if key:
            seq.append((nfkc_casefold(key), direction))
    for raw in step.get("formula_order_by") or []:
        key, direction = _parse_order_entry(raw)
        if key:
            seq.append((nfkc_casefold(key), direction))
    return seq


def _normalize_agg_key(raw: str) -> str:
    text = nfkc_casefold(raw).replace("count(distinct ", "count_distinct(")
    return re.sub(r"\s+", "", text)


def _measure_alias_keys(measures: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None) -> dict[str, set[str]]:
    """Map lowercased measure names strictly to their exact bound expression (never conflate DISTINCT/bare cols)."""
    mapping: dict[str, set[str]] = {}
    for m in measures or ():
        if not isinstance(m, dict):
            continue
        name = nfkc_casefold(m.get("name"))
        if not name:
            continue
        targets: set[str] = {name}
        agg = str(m.get("aggregate") or "").upper()
        tbl = str(m.get("table") or "").strip()
        col = str(m.get("column") or "").strip()
        if isinstance(m.get("column"), dict):
            tbl = str(m["column"].get("table") or "").strip()
            col = str(m["column"].get("column") or "").strip()
        base = f"{tbl}.{col}" if tbl and col else col
        if agg and agg != "NONE":
            # Aggregate alias maps ONLY to the exact aggregate + distinctness (NEVER bare col or COUNT vs COUNT_DISTINCT!)
            if base:
                targets.add(_normalize_agg_key(f"{agg}({base})"))
            else:
                targets.add(_normalize_agg_key(f"{agg}(*)"))
        elif base:
            targets.add(_normalize_agg_key(base))
        if m.get("formula"):
            targets.add(_normalize_agg_key(str(m["formula"])))
        mapping[name] = targets
    return mapping


def _keys_compatible(
    contract_key: str,
    step_key: str,
    alias_map: dict[str, set[str]] | None = None,
) -> bool:
    ck = _normalize_agg_key(contract_key)
    sk = _normalize_agg_key(step_key)
    if ck == sk:
        return True
    # Check exact measure alias lineage (preserves table role, aggregate function, and DISTINCT!)
    if alias_map:
        ck_targets = alias_map.get(ck)
        if ck_targets:
            if sk in ck_targets:
                return True
            # Allow unqualified aggregate target ONLY if target had same tableless shape (or row-count *)
            mc_s = re.match(r"^([a-z_]+)\(([^)]+)\)$", sk)
            for tgt in ck_targets:
                mc_t = re.match(r"^([a-z_]+)\(([^)]+)\)$", tgt)
                if mc_s and mc_t and mc_s.group(1) == mc_t.group(1):
                    ta, sa = mc_t.group(2), mc_s.group(2)
                    if mc_s.group(1) == "count" and ta.split(".")[-1] == "*" and sa.split(".")[-1] == "*":
                        return True
                    if ta == sa or (ta.split(".")[-1] == sa.split(".")[-1] and ("." not in ta or "." not in sa)):
                        return True
            return False
    # Non-alias bare column: require exact table match if both side qualify table roles!
    if "(" not in ck and "(" not in sk:
        if "." in ck and "." in sk:
            return ck == sk
        return ck.split(".")[-1] == sk.split(".")[-1]
    # Aggregate comparison: exact function name (count != count_distinct!) and compatible arg
    mc = re.match(r"^([a-z_]+)\(([^)]+)\)$", ck)
    ms = re.match(r"^([a-z_]+)\(([^)]+)\)$", sk)
    if mc and ms and mc.group(1) == ms.group(1):
        ca, sa = mc.group(2), ms.group(2)
        if mc.group(1) == "count" and ca.split(".")[-1] == "*" and sa.split(".")[-1] == "*":
            return True
        if "." in ca and "." in sa:
            return ca == sa
        return ca.split(".")[-1] == sa.split(".")[-1]
    return False


def verify_sql_order_sequence(
    contract_order: list[str] | tuple[str, ...],
    sql_text: str,
    *,
    dialect: str = "sqlite",
    measures: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
) -> list[str]:
    """Independently verify the OUTER SELECT's ORDER BY sequence against contract_order (CTE-only order fails)."""
    if not contract_order:
        return []
    import sqlglot
    from sqlglot import exp as sexp

    try:
        expr = sqlglot.parse_one(sql_text, read=dialect)
    except Exception:
        return ["Contract obligation lost: could not parse verified_read_sql to verify outer ORDER BY."]
    if not isinstance(expr, (sexp.Select, sexp.Union)):
        return ["Contract obligation lost: verified_read_sql is not a SELECT statement."]
    order_clause = expr.args.get("order")
    if not isinstance(order_clause, sexp.Order) or not order_clause.expressions:
        return ["Contract obligation lost: outer query is missing required ORDER BY clause."]

    # Resolve expression lineage across outer SELECT aliases AND single-source derived subqueries / CTEs.
    # Outer ORDER BY clause itself is STILL strictly required (inner/CTE ORDER BY is never accepted!).
    cte_map: dict[str, sexp.Expression] = {}
    with_clause = expr.args.get("with_") or expr.args.get("with")
    if isinstance(with_clause, sexp.With):
        for cte in with_clause.expressions:
            if isinstance(cte, sexp.CTE) and cte.alias:
                cte_map[nfkc_casefold(cte.alias)] = cte.this

    def _lineage_map(sel_node: sexp.Expression, depth: int = 0) -> tuple[dict[str, sexp.Expression], set[str], dict[str, sexp.Expression]]:
        """Return (unqualified_alias_map, derived_source_aliases, derived_map) without hijacking physical table columns."""
        if depth > 6 or not isinstance(sel_node, sexp.Select):
            return {}, set(), {}
        out: dict[str, sexp.Expression] = {}
        derived_aliases: set[str] = set()
        from_clause = sel_node.args.get("from_") or sel_node.args.get("from")
        joins = sel_node.args.get("joins") or []
        sub_map: dict[str, sexp.Expression] = {}
        if from_clause is not None and not joins:
            src = from_clause.this
            if isinstance(src, sexp.Subquery) and isinstance(src.this, sexp.Select):
                sub_map, _, _ = _lineage_map(src.this, depth + 1)
                if src.alias:
                    derived_aliases.add(nfkc_casefold(src.alias))
            elif isinstance(src, sexp.Table) and nfkc_casefold(src.name) in cte_map:
                sub_map, _, _ = _lineage_map(cte_map[nfkc_casefold(src.name)], depth + 1)
                derived_aliases.add(nfkc_casefold(src.alias_or_name))
        has_star = any(isinstance(p, sexp.Star) for p in sel_node.expressions)
        if has_star and sub_map:
            out.update(sub_map)
        for proj in sel_node.expressions:
            if isinstance(proj, sexp.Alias) and proj.alias:
                target = proj.this
                if isinstance(target, sexp.Column):
                    if not target.table and nfkc_casefold(target.name) in sub_map:
                        target = sub_map[nfkc_casefold(target.name)]
                    elif target.table and nfkc_casefold(target.table) in derived_aliases and nfkc_casefold(target.name) in sub_map:
                        target = sub_map[nfkc_casefold(target.name)]
                out[nfkc_casefold(proj.alias)] = target
            elif isinstance(proj, sexp.Column) and proj.name:
                if not proj.table and nfkc_casefold(proj.name) in sub_map:
                    out.setdefault(nfkc_casefold(proj.name), sub_map[nfkc_casefold(proj.name)])
                elif proj.table and nfkc_casefold(proj.table) in derived_aliases and nfkc_casefold(proj.name) in sub_map:
                    out.setdefault(nfkc_casefold(proj.name), sub_map[nfkc_casefold(proj.name)])
                else:
                    out.setdefault(nfkc_casefold(proj.name), proj)
        return out, derived_aliases, sub_map

    projected_aliases, derived_source_aliases, derived_col_map = (
        _lineage_map(expr) if isinstance(expr, sexp.Select) else ({}, set(), {})
    )

    # Map unambiguous SQL table aliases (e.g. "aw") to their physical table names ("author_works")
    # so verified measure lineage matches regardless of SQL alias spelling.
    # Skip self-joined tables (count > 1) so distinct alias roles remain distinguishable.
    table_alias_map: dict[str, str] = {}
    if isinstance(expr, sexp.Select):
        _from = expr.args.get("from_") or expr.args.get("from")
        _sources: list[sexp.Expression] = []
        if _from is not None and _from.this is not None:
            _sources.append(_from.this)
        for _j in expr.args.get("joins") or []:
            if _j.this is not None:
                _sources.append(_j.this)
        _tbl_counts: dict[str, int] = {}
        for _src in _sources:
            if isinstance(_src, sexp.Table) and _src.name:
                _real = nfkc_casefold(_src.name)
                if _real not in cte_map:
                    _tbl_counts[_real] = _tbl_counts.get(_real, 0) + 1
        for _src in _sources:
            if isinstance(_src, sexp.Table) and _src.name:
                _real = nfkc_casefold(_src.name)
                if _real not in cte_map and _src.alias and _tbl_counts.get(_real, 0) == 1:
                    table_alias_map[nfkc_casefold(_src.alias)] = _src.name

    def _phys_table(tbl: str) -> str:
        if not tbl:
            return ""
        return table_alias_map.get(nfkc_casefold(tbl), tbl)

    actual_items: list[dict[str, Any]] = []
    for ordered in order_clause.expressions:
        inner = ordered.this
        if isinstance(inner, sexp.Column):
            if not inner.table:
                # Unqualified sort key resolves via outer SELECT projection alias / single-source lineage
                resolved = projected_aliases.get(nfkc_casefold(inner.name))
                if resolved is not None:
                    inner = resolved
            elif nfkc_casefold(inner.table) in derived_source_aliases:
                # Qualified sort key resolves ONLY against its own derived subquery/CTE source binding,
                # NEVER against an unrelated projection alias with the same spelling!
                resolved = derived_col_map.get(nfkc_casefold(inner.name))
                if resolved is not None:
                    inner = resolved
            # Physical table-qualified column (e.g. events.n) stays events.n — never rewritten to alias n!
        direction = "DESC" if ordered.args.get("desc") else "ASC"
        if isinstance(inner, sexp.Count):
            is_dist = isinstance(inner.this, sexp.Distinct)
            arg_expr = inner.this.expressions[0] if (is_dist and inner.this.expressions) else inner.this
            if isinstance(arg_expr, sexp.Column):
                actual_items.append({
                    "table": _phys_table(arg_expr.table),
                    "column": arg_expr.name,
                    "function": "COUNT",
                    "distinct": is_dist,
                    "direction": direction,
                })
            else:
                actual_items.append({"column": "*", "function": "COUNT", "distinct": is_dist, "direction": direction})
        elif isinstance(inner, sexp.AggFunc):
            col_node = inner.this if isinstance(inner.this, sexp.Column) else None
            actual_items.append({
                "table": _phys_table(col_node.table) if col_node else "",
                "column": col_node.name if col_node else inner.this.sql(dialect=dialect),
                "function": inner.key.upper(),
                "distinct": False,
                "direction": direction,
            })
        elif isinstance(inner, sexp.Column):
            actual_items.append({
                "table": _phys_table(inner.table),
                "column": inner.name,
                "direction": direction,
            })
        else:
            actual_items.append({"column": inner.sql(dialect=dialect), "direction": direction})
    return verify_order_sequence_against_contract(contract_order, {"order_by": actual_items}, measures=measures)


def verify_order_sequence_against_contract(
    contract_order: list[str] | tuple[str, ...],
    step: dict[str, Any],
    *,
    measures: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
) -> list[str]:
    """Validate the complete ordered key/direction sequence against a plan step (G1 guard)."""
    if not contract_order:
        return []
    expected = [_parse_order_entry(o) for o in contract_order if str(o).strip()]
    actual = order_sequence_from_step(step)
    if not actual:
        return ["Contract obligation lost: requested order_by keys were dropped."]
    if len(actual) < len(expected):
        return [
            f"Contract obligation lost: order_by truncated from {len(expected)} keys to {len(actual)} keys."
        ]
    alias_map = _measure_alias_keys(measures)
    for idx, ((ck, cd), (sk, sd)) in enumerate(zip(expected, actual)):
        if not _keys_compatible(ck, sk, alias_map):
            return [
                f"Contract obligation lost: order_by position {idx + 1} drifted from '{ck}' to '{sk}'."
            ]
        if cd != sd:
            return [
                f"Contract obligation lost: order_by direction at position {idx + 1} ({ck}) changed from {cd} to {sd}."
            ]
    return []
