"""Language-agnostic IntentIR, deterministic grounding checks, canonical equivalence, and follow-up patches."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def nfkc_casefold(text: str | None) -> str:
    """Unicode-safe NFKC + casefold normalization without stripping non-ASCII scripts."""
    return unicodedata.normalize("NFKC", text or "").casefold().strip()


class StrictIR(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ColRef(StrictIR):
    table: str
    column: str


class SpanEvidence(StrictIR):
    """Character offsets into the NFKC-normalized original user request (any script)."""
    start: int = Field(ge=0)
    end: int = Field(gt=0)


class LiteralValue(StrictIR):
    value: str | int | float | bool | None
    source: Literal["user_span", "observed_value", "glossary", "prior_run", "clarification"]
    span: SpanEvidence | None = None
    value_id: str | None = None


class ValuePredicate(StrictIR):
    column: ColRef
    op: Literal["=", "!=", ">", ">=", "<", "<=", "in", "not_in", "between", "like", "is_null", "not_null"]
    values: tuple[LiteralValue, ...] = ()
    negated: bool = False


class MetricExpr(StrictIR):
    alias: str
    agg: Literal["COUNT", "COUNT_DISTINCT", "SUM", "AVG", "MIN", "MAX", "MEDIAN", "STDDEV", "RATIO", "NONE"]
    column: ColRef | None = None
    glossary_id: str | None = None
    formula_ast: str = ""
    projected: bool = True  # Presentation-only toggle; excluded when duplicated by HAVING
    distinct: bool = False
    denominator_scope: str | None = None
    round_digits: int | None = None


class HavingPredicate(StrictIR):
    metric: MetricExpr
    op: Literal[">", ">=", "<", "<=", "=", "!="]
    threshold: int | float


class RankSpec(StrictIR):
    by_alias: str
    direction: Literal["ASC", "DESC"] = "DESC"
    limit: int | None = Field(default=None, ge=0)
    # V3 Phase-A carrier: rows to skip before `limit`; None (absent) preserved
    # distinct from 0 at the carrier layer (signature normalizes, see below).
    offset: int | None = Field(default=None, ge=0)
    ties: Literal["exact_limit", "all_ties", "deterministic_one"] = "exact_limit"


class TimeWindow(StrictIR):
    column: ColRef
    start_inclusive: str | None = None
    end_exclusive: str | None = None


class FollowUpMeta(StrictIR):
    mode: Literal["new_question", "refine_prior", "pivot_topic", "answer_clarification", "cancel"] = "new_question"
    base_run_id: str | None = None
    target_language: str = "und"  # Informational for narration only; never branched on in SQL logic


class IntentIR(StrictIR):
    version: Literal["v3"] = "v3"
    act: Literal["read", "write", "schema", "chitchat", "unclear"] = "read"
    entity_table: str
    grain_columns: tuple[ColRef, ...] = ()
    measures: tuple[MetricExpr, ...] = ()
    filters: tuple[ValuePredicate, ...] = ()
    having: tuple[HavingPredicate, ...] = ()
    time_window: TimeWindow | None = None
    rank: RankSpec | None = None
    # V3 Phase-A carrier: result-stage mode, separate from aggregate DISTINCT.
    # None = no result-level requirement (current behavior); see TaskSpec.
    result_distinct: Literal["all", "distinct"] | None = None
    inclusion_policy: Literal["matched_only", "include_unmatched"] = "matched_only"
    follow_up: FollowUpMeta = Field(default_factory=FollowUpMeta)
    show_measure_columns: bool = True  # Presentation-only; excluded from semantic equivalence
    unresolved: tuple[str, ...] = ()
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    stage_id: str | None = None
    bucket_groups: tuple[str, ...] = ()
    role_bindings: tuple[tuple[str, str], ...] = ()

    @model_validator(mode="after")
    def _validate_follow_up(self) -> "IntentIR":
        if self.follow_up.mode == "refine_prior" and not self.follow_up.base_run_id:
            raise ValueError("refine_prior IntentIR must reference follow_up.base_run_id")
        return self


class IntentPatch(StrictIR):
    """Typed delta applied deterministically to a prior IntentIR for elliptical follow-ups."""
    base_run_id: str
    replace_time_window: TimeWindow | None = None
    add_filters: tuple[ValuePredicate, ...] = ()
    drop_filter_columns: tuple[ColRef, ...] = ()
    replace_rank: RankSpec | None = None
    replace_measures: tuple[MetricExpr, ...] | None = None
    pivot_to_new_intent: bool = False


def _profile_column_index(profile: dict[str, Any]) -> tuple[dict[tuple[str, str], dict[str, Any]], set[str]]:
    cols: dict[tuple[str, str], dict[str, Any]] = {}
    col_names: set[str] = set()
    for table in profile.get("tables") or []:
        tname = str(table.get("name") or "")
        for col in table.get("columns") or []:
            cname = str(col.get("name") or "")
            if tname and cname:
                cols[(nfkc_casefold(tname), nfkc_casefold(cname))] = col
                col_names.add(nfkc_casefold(cname))
    return cols, col_names


def _is_numeric_type(col_meta: dict[str, Any]) -> bool:
    ctype = str(col_meta.get("type") or "").upper()
    role = str(col_meta.get("role") or "").lower()
    if role == "metric":
        return True
    return any(tok in ctype for tok in ("INT", "REAL", "FLOAT", "DOUBLE", "NUM", "DEC"))


def _parses_numeric(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, float)):
        return True
    try:
        float(str(val).strip())
        return True
    except (TypeError, ValueError):
        return False


def validate_ir_invariants(
    ir: IntentIR,
    profile: dict[str, Any],
    *,
    request: str | None = None,
    observed_values: dict[tuple[str, str], set[str]] | None = None,
) -> list[str]:
    """Deterministic, language-agnostic structural and grounding checks."""
    errors: list[str] = []
    cols, all_col_names = _profile_column_index(profile)
    norm_req = unicodedata.normalize("NFKC", request or "")

    tables = {table for table, _ in cols}
    for m in (*ir.measures, *(h.metric for h in ir.having)):
        if m.column is None:
            continue
        key = (nfkc_casefold(m.column.table), nfkc_casefold(m.column.column))
        if m.agg == 'COUNT' and key[1] == '*' and key[0] in tables:
            continue
        meta = cols.get(key)
        if meta is None:
            errors.append(f"unknown_column:{m.column.table}.{m.column.column}")
            continue
        # R3 invariant: never SUM/AVG/MEDIAN/STDDEV an identifier/key column
        if str(meta.get("role") or "").lower() in {"identifier", "key"} and m.agg in {"SUM", "AVG", "MEDIAN", "STDDEV"}:
            errors.append(f"invalid_agg_on_identifier:{m.agg}({m.column.table}.{m.column.column})")

    for flt in ir.filters:
        key = (nfkc_casefold(flt.column.table), nfkc_casefold(flt.column.column))
        meta = cols.get(key)
        if meta is None:
            errors.append(f"unknown_filter_column:{flt.column.table}.{flt.column.column}")
            continue
        is_num = _is_numeric_type(meta)
        top_vals = {nfkc_casefold(str(v)) for v in (meta.get("top_values") or [])}
        if observed_values and key in observed_values:
            top_vals |= {nfkc_casefold(str(v)) for v in observed_values[key]}

        for lit in flt.values:
            if lit.source == "user_span" and request is not None:
                if (
                    lit.span is None
                    or lit.span.end > len(norm_req)
                    or nfkc_casefold(norm_req[lit.span.start : lit.span.end]) != nfkc_casefold(str(lit.value))
                ):
                    errors.append(f"span_mismatch:{lit.value!r}")
            if lit.source == "observed_value" and top_vals:
                if nfkc_casefold(str(lit.value)) not in top_vals:
                    errors.append(f"unobserved_value:{flt.column.table}.{flt.column.column}={lit.value!r}")
            if is_num and flt.op in {"=", "!=", ">", ">=", "<", "<=", "in", "not_in", "between"}:
                if not _parses_numeric(lit.value):
                    errors.append(f"non_numeric_literal:{flt.column.table}.{flt.column.column}={lit.value!r}")
            # M1 invariant: string literal equals a column name on a numeric column or unobserved filter
            if isinstance(lit.value, str) and nfkc_casefold(lit.value) in all_col_names:
                if is_num or (top_vals and nfkc_casefold(lit.value) not in top_vals):
                    errors.append(f"literal_is_column_name:{flt.column.table}.{flt.column.column}={lit.value!r}")

    return errors


def _schema_nonnull_cols(schema: dict[str, Any] | None) -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    for tname, meta in (schema or {}).items():
        if not isinstance(meta, dict) or meta.get("kind") == "index":
            continue
        t_cf = nfkc_casefold(tname)
        for col in meta.get("columns") or []:
            cname = str(col.get("name") or "")
            if cname and (col.get("not_null") or col.get("pk") or col.get("primary_key")):
                out.add((t_cf, nfkc_casefold(cname)))
    return out


def _norm_metric_tuple(
    m: MetricExpr,
    *,
    nonnull_cols: set[tuple[str, str]] | None = None,
    inclusion_policy: str = "matched_only",
) -> tuple[str, str, str, str]:
    col = ""
    if m.column:
        t_cf = nfkc_casefold(m.column.table)
        c_cf = nfkc_casefold(m.column.column)
        if m.agg == "COUNT" and inclusion_policy == "matched_only" and nonnull_cols and (t_cf, c_cf) in nonnull_cols:
            c_cf = "*"
        col = f"{t_cf}.{c_cf}"
    formula = "".join(nfkc_casefold(m.formula_ast).split())
    return (m.agg, col, nfkc_casefold(m.glossary_id), formula)


def group_threshold(aggregate, operator, threshold):
    """Integer counts have the same cutoff at > n and >= n + 1 (likewise for <)."""
    if aggregate in {"COUNT", "COUNT_DISTINCT"} and int(threshold) == threshold:
        if operator == ">":
            return ">=", int(threshold) + 1
        if operator == "<":
            return "<=", int(threshold) - 1
    return operator, threshold


def _canonical_literal(val: Any) -> tuple[str, Any]:
    if isinstance(val, str):
        return ("str", unicodedata.normalize("NFKC", val))
    return (type(val).__name__, val)


def canonical_ir_signature(ir: IntentIR, *, schema: dict[str, Any] | None = None) -> dict[str, Any]:
    """Canonical semantic signature ignoring presentation-only differences (e.g. M5 COUNT in SELECT vs HAVING)."""
    nonnull_cols = _schema_nonnull_cols(schema) if schema else None
    having_sigs = sorted(
        (
            _norm_metric_tuple(h.metric, nonnull_cols=nonnull_cols, inclusion_policy=ir.inclusion_policy),
            *group_threshold(h.metric.agg, h.op, h.threshold),
        )
        for h in ir.having
    )
    having_metric_keys = {sig[0] for sig in having_sigs}

    material_measures = sorted(
        _norm_metric_tuple(m, nonnull_cols=nonnull_cols, inclusion_policy=ir.inclusion_policy)
        for m in ir.measures
        if m.projected
        and not (
            m.agg == "COUNT"
            and _norm_metric_tuple(m, nonnull_cols=nonnull_cols, inclusion_policy=ir.inclusion_policy) in having_metric_keys
        )
    )
    filters = sorted(
        (
            nfkc_casefold(f.column.table),
            nfkc_casefold(f.column.column),
            f.op,
            tuple(
                sorted((_canonical_literal(v.value) for v in f.values), key=lambda p: (p[0], str(p[1])))
                if f.op in {"in", "not_in"}
                else (_canonical_literal(v.value) for v in f.values)
            ),
            bool(f.negated),
        )
        for f in ir.filters
    )
    tw = None
    if ir.time_window is not None:
        tw = (
            nfkc_casefold(ir.time_window.column.table),
            nfkc_casefold(ir.time_window.column.column),
            ir.time_window.start_inclusive or "",
            ir.time_window.end_exclusive or "",
        )
    rank = None
    if ir.rank is not None:
        # `offset or 0`: absent (None) and explicit 0-skip are semantically the
        # same skip for equivalence; the carrier fields keep the raw None/0
        # distinction (Phase B seals it). Likewise result_distinct None == "all".
        rank = (
            nfkc_casefold(ir.rank.by_alias),
            ir.rank.direction,
            ir.rank.limit,
            ir.rank.ties,
            ir.rank.offset or 0,
        )

    is_scalar_agg = bool(
        not ir.grain_columns
        and ir.measures
        and all(m.agg in {"COUNT", "COUNT_DISTINCT", "SUM", "AVG", "MIN", "MAX", "MEDIAN", "STDDEV"} for m in ir.measures)
        and (ir.rank is None or ir.rank.limit in (None, 1))
    )
    eff_distinct = "all" if is_scalar_agg else (ir.result_distinct or "all")

    return {
        "act": ir.act,
        "entity": nfkc_casefold(ir.entity_table),
        "grain": sorted(f"{nfkc_casefold(c.table)}.{nfkc_casefold(c.column)}" for c in ir.grain_columns),
        "bucket_groups": sorted(nfkc_casefold(b) for b in ir.bucket_groups),
        "measures": material_measures,
        "filters": filters,
        "having": having_sigs,
        "time_window": tw,
        "rank": rank,
        "result_distinct": eff_distinct,
        "inclusion": ir.inclusion_policy,
    }


def semantic_fingerprint(ir: IntentIR) -> str:
    blob = json.dumps(canonical_ir_signature(ir), ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def equivalent_ir(a: IntentIR, b: IntentIR, *, schema: dict[str, Any] | None = None) -> tuple[bool, list[str]]:
    """Compare two IntentIR objects semantically; return (is_equal, differing_semantic_fields)."""
    ca = canonical_ir_signature(a, schema=schema)
    cb = canonical_ir_signature(b, schema=schema)
    diffs = [key for key in ca if ca[key] != cb[key]]
    return (not diffs, diffs)


def apply_intent_patch(base: IntentIR, patch: IntentPatch) -> IntentIR:
    """Deterministically apply a typed follow-up patch to a prior IntentIR."""
    drop_keys = {(nfkc_casefold(c.table), nfkc_casefold(c.column)) for c in patch.drop_filter_columns}
    kept_filters = tuple(
        f for f in base.filters
        if (nfkc_casefold(f.column.table), nfkc_casefold(f.column.column)) not in drop_keys
    )
    return base.model_copy(
        update={
            "filters": kept_filters + patch.add_filters,
            "time_window": patch.replace_time_window if patch.replace_time_window is not None else base.time_window,
            "rank": patch.replace_rank if patch.replace_rank is not None else base.rank,
            "measures": patch.replace_measures if patch.replace_measures is not None else base.measures,
            "follow_up": FollowUpMeta(
                mode="refine_prior",
                base_run_id=patch.base_run_id,
                target_language=base.follow_up.target_language,
            ),
        }
    )


def bind_read_contract(
    spec_dict: dict[str, Any] | None,
    *,
    stage_id: str = "stage_1",
    schema: dict[str, Any] | None = None,
    source_fingerprint: str | None = None,
    target_db: str | None = None,
    revision: int = 0,
) -> dict[str, Any] | None:
    """Create an immutable lossless contract projection of converged read obligations."""
    from agent.contracts.read import build_read_contract

    return build_read_contract(
        spec_dict,
        stage_id=stage_id,
        schema=schema,
        source_fingerprint=source_fingerprint,
        target_db=target_db,
        revision=revision,
    )


def validate_plan_against_contract(
    contract: dict[str, Any] | None,
    plan: list[dict[str, Any]],
    *,
    require_entity: bool = False,
    schema: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
) -> list[str]:
    """Detect silent loss or drift of converged read obligations in compiled plans."""
    from agent.contracts.read import verify_plan_against_contract

    return verify_plan_against_contract(
        contract,
        plan,
        require_entity=require_entity,
        schema=schema,
        state=state,
    )


def validate_sql_against_contract(
    contract: dict[str, Any] | None,
    expressions: list[Any],
    schema: dict[str, Any] | None,
    step: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
) -> list[str]:
    """Verify drafted SQL AST against the frozen ReadContract."""
    from agent.contracts.read import verify_sql_against_contract

    return verify_sql_against_contract(contract, expressions, schema, step, state)
