"""Flat, legacy-model-friendly Pydantic contracts for Quarry DB V2."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictInt


_MAX_SQLITE_INT64 = (1 << 63) - 1


class SpecModelOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ColumnProfile(SpecModelOutput):
    name: str
    type: str
    role: Literal["identifier", "metric", "dimension", "time", "text", "flag", "other"]
    null_ratio: float | None = None
    distinct_count: int | None = None
    min_value: str | None = None
    max_value: str | None = None
    top_values: list[str] = Field(default_factory=list, max_length=30)
    sample_values: list[str] = Field(default_factory=list, max_length=5)
    value_format: str = ""
    meaning: str = ""


class TableProfile(SpecModelOutput):
    name: str
    row_count: int | None = None
    grain: str = ""
    primary_key: list[str] = Field(default_factory=list)
    columns: list[ColumnProfile]


class RelationshipProfile(SpecModelOutput):
    from_table: str
    from_column: str
    to_table: str
    to_column: str
    source: Literal["declared", "probed"]
    cardinality: Literal["one_to_one", "one_to_many", "many_to_many", "unknown"]


class GlossaryTerm(SpecModelOutput):
    term: str
    meaning: str
    binding: str = ""
    counterexamples: list[str] = Field(default_factory=list, max_length=4)


class DatabaseProfile(SpecModelOutput):
    database: str
    fingerprint: str
    tables: list[TableProfile]
    relationships: list[RelationshipProfile] = Field(default_factory=list)
    glossary: list[GlossaryTerm] = Field(default_factory=list)


class ColumnRef(SpecModelOutput):
    table: str
    column: str


class Filter(SpecModelOutput):
    column: ColumnRef
    operator: Literal["=", "!=", ">", ">=", "<", "<=", "in", "like", "between", "is_null", "not_null"]
    value: str = ""
    origin: Literal["user_words", "clarification", "prior_turn", "default"]
    evidence_type: Literal["schema_fact", "observed_value", "catalog_definition", "user_assertion", "inference"] = "schema_fact"
    why: str = ""


class Measure(SpecModelOutput):
    name: str
    aggregate: Literal["COUNT", "COUNT_DISTINCT", "SUM", "AVG", "MIN", "MAX", "MEDIAN", "STDDEV", "NONE"]
    column: ColumnRef | None = None
    formula: str = ""


class Having(SpecModelOutput):
    aggregate: Literal["COUNT", "COUNT_DISTINCT", "SUM", "AVG", "MIN", "MAX"]
    column: ColumnRef = Field(description="Use the fact table and column '*' for COUNT of rows.")
    operator: Literal["=", "!=", ">", ">=", "<", "<="]
    threshold: int | FiniteFloat


class TimeRange(SpecModelOutput):
    column: ColumnRef
    meaning: str
    start: str = ""
    end: str = ""


class Assumption(SpecModelOutput):
    text: str
    changes_rows: bool


class Unknown(SpecModelOutput):
    term: str
    options: list[str] = Field(default_factory=list, max_length=4)


class TaskSpec(SpecModelOutput):
    restated_request: str
    entity: str
    measures: list[Measure] = Field(default_factory=list, max_length=6)
    filters: list[Filter] = Field(default_factory=list, max_length=10)
    group_by: list[ColumnRef] = Field(default_factory=list, max_length=6)
    having: list[Having] = Field(default_factory=list, max_length=6)
    time_range: TimeRange | None = None
    order_by: list[str] = Field(default_factory=list, max_length=4)
    limit: StrictInt | None = Field(default=None, ge=0, le=_MAX_SQLITE_INT64)
    # V3 Phase-A carrier (transitional, not the frozen contract): rows to skip
    # before `limit` applies. None (absent) is preserved distinct from 0 until
    # Phase B seals semantics; existing specs without the field are unchanged.
    offset: StrictInt | None = Field(default=None, ge=0, le=_MAX_SQLITE_INT64)
    # V3 Phase-A carrier: result-stage mode, separate from per-aggregate
    # DISTINCT (Measure.aggregate == "COUNT_DISTINCT"). None = current
    # behavior (no result-level requirement); "distinct" = each requested
    # value once in the final result; "all" = preserve duplicate rows.
    result_distinct: Literal["all", "distinct"] | None = None
    inclusion_policy: Literal["matched_only", "include_unmatched"] = "matched_only"
    tie_policy: Literal["all_ties", "exact_limit", "deterministic_one"] = "exact_limit"
    tables_needed: list[str] = Field(default_factory=list, max_length=8)
    assumptions: list[Assumption] = Field(default_factory=list, max_length=6)
    unknowns: list[Unknown] = Field(default_factory=list, max_length=4)
    missing_facts: list[str] = Field(default_factory=list, max_length=4, description='Source facts needed but unavailable; exclude derived values computable from the stated inputs.')
    requires_planning: bool = Field(default=False, description='True if a calculation is grounded but its grouping stages or comparison cannot be expressed by this flat spec.')
    confidence: Literal["high", "medium", "low"] = "medium"


class Interpretation(SpecModelOutput):
    reader: Literal["A", "B"]
    spec: TaskSpec


class Difference(SpecModelOutput):
    field: str
    reader_a: str
    reader_b: str
    changes_rows: bool


class ProbeRequest(SpecModelOutput):
    tool: Literal["distinct_like", "check_cardinality"]
    table: str
    column: str
    pattern: str = ""
    target_table: str = ""
    target_column: str = ""


class Reconciliation(SpecModelOutput):
    decision: Literal["continue", "probe_data", "ask_user", "cannot_answer"]
    final_spec: TaskSpec | None = None
    differences: list[Difference] = Field(default_factory=list, max_length=8)
    probes: list[ProbeRequest] = Field(default_factory=list, max_length=2)
    question: str = ""
    options: list[str] = Field(default_factory=list, max_length=4)
    missing_facts: list[str] = Field(default_factory=list, max_length=4)


class Check(SpecModelOutput):
    name: str
    passed: bool
    detail: str = ""


class ResultReview(SpecModelOutput):
    verdict: Literal["accept", "retry", "ask_user", "cannot_answer"]
    checks: list[Check] = Field(default_factory=list, max_length=10)
    retry_reason: str = ""
