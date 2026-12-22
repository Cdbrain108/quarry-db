from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from agent.spec_schemas import Having


_MAX_SQLITE_INT64 = (1 << 63) - 1


class ModelOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReadBoundary(ModelOutput):
    same_result: bool


class IntentResult(ModelOutput):
    intent: Literal["db_task", "data_question", "not_db", "needs_schema"]
    requested_db: str | None = None
    db_action: Literal["use", "create", "drop", "drop_multiple", "list", "list_tables", "explain_schema"] | None = None
    reason: str = ""
    subrequests: list[str] = Field(default_factory=list, max_length=6)
    references_prior: bool = False
    is_correction: bool = False


class WriteAction(ModelOutput):
    operation: Literal["INSERT", "UPDATE", "DELETE", "CREATE TABLE", "CREATE VIEW", "CREATE INDEX",
                       "ALTER TABLE", "DROP TABLE", "DROP VIEW", "DROP INDEX"]
    object_name: str = Field(min_length=1)


class ReadColumn(ModelOutput):
    table: str = Field(min_length=1)
    column: str = Field(min_length=1)


AggregateFunction = Literal["COUNT", "SUM", "AVG", "MIN", "MAX", "STDDEV"]


class ReadPredicate(ReadColumn):
    operator: Literal["=", "!=", ">", ">=", "<", "<=", "like"]
    value: str | bool | int | float


class ReadAggregate(ReadColumn):
    function: AggregateFunction
    distinct: bool | None = None


class ReadOrderKey(ReadColumn):
    direction: Literal["ASC", "DESC"]
    function: AggregateFunction | None = None
    distinct: bool | None = None


class DefinitionOption(ModelOutput):
    label: str = Field(min_length=1, max_length=160)
    aliases: list[Annotated[str, Field(min_length=1, max_length=80)]] = Field(default_factory=list, max_length=4)
    predicates: list[ReadPredicate] = Field(default_factory=list, max_length=6)
    aggregates: list[ReadAggregate] = Field(default_factory=list, max_length=4)


class DefinitionQuestion(ModelOutput):
    term: str = Field(min_length=1, max_length=100)
    options: list[DefinitionOption] = Field(min_length=2, max_length=4)


class ClarificationSelection(ModelOutput):
    option: int = Field(ge=0, le=4, description="One-based offered option, or zero if the reply is unclear.")
    quote: str = Field(max_length=300, description="Exact words in the reply that distinguish this option.")


class ResultRef(ModelOutput):
    source_step_id: int | None = None
    source_run_id: str | None = None
    source_name: str = ""
    column: str = ""
    role: str = ""
    value_type: Literal["", "scalar", "entity_id", "row_set"] = ""


class Step(ModelOutput):
    id: int
    kind: Literal["create_database", "drop_database", "select_database", "sql"]
    target_db: str | None = None
    description: str = Field(min_length=1, max_length=1200)
    write_actions: list[WriteAction] = Field(default_factory=list)
    explain_result: bool = False
    target_entity: str | None = None
    expected_grain: str | None = None
    include_unmatched: bool = False
    fast_count: bool = False
    result_name: str | None = None
    predicates: list[ReadPredicate] = Field(default_factory=list, max_length=12)
    aggregates: list[ReadAggregate] = Field(default_factory=list, max_length=6)
    group_by: list[ReadColumn] = Field(default_factory=list)
    having: list[Having] = Field(default_factory=list, max_length=6)
    order_by: list[ReadOrderKey] = Field(default_factory=list)
    limit: StrictInt | None = Field(default=None, ge=0, le=_MAX_SQLITE_INT64)
    offset: StrictInt | None = Field(default=None, ge=0, le=_MAX_SQLITE_INT64)
    # V3 Phase-A carrier: result-stage mode (final SELECT DISTINCT), separate
    # from ReadAggregate.distinct / ReadOrderKey.distinct. None = current
    # behavior; "distinct" = each requested value once; "all" = keep duplicates.
    result_distinct: Literal["all", "distinct"] | None = None
    definition_terms: list[str] = Field(default_factory=list, max_length=4)
    result_ref: ResultRef | None = None


class ColumnInspection(ModelOutput):
    table: str = Field(min_length=1, max_length=250)
    column: str = Field(min_length=1, max_length=250)
    match_values: list[Annotated[str, Field(min_length=1, max_length=100)]] = Field(default_factory=list, max_length=6)


class ReadRequirement(ModelOutput):
    quote: str = Field(min_length=1, max_length=240)
    rule: str = Field(min_length=1, max_length=450)
    columns: list[ReadColumn] = Field(min_length=1, max_length=8)


class RequirementFinding(ModelOutput):
    index: int = Field(ge=1, le=8)
    outcome: Literal["supported", "repair", "clarify", "unavailable"]
    detail: str = Field(min_length=1, max_length=450)
    sql_fragment: str = Field(default="", max_length=1000)


class ReadReview(ModelOutput):
    findings: list[RequirementFinding] = Field(min_length=1, max_length=8)
    missing_request_detail: str | None = Field(default=None, max_length=400)


class PlanResult(ModelOutput):
    read_requirements: list[ReadRequirement] = Field(default_factory=list, max_length=8)
    questions: list[str] = Field(default_factory=list, max_length=6)
    steps: list[Step] = Field(default_factory=list)
    inspect_columns: list[ColumnInspection] = Field(default_factory=list, max_length=2)
    cannot_do_reason: str | None = Field(default=None, max_length=1200)
    requested_entity: str | None = None
    requested_fact: str | None = None
    entity_rationale: str | None = None
    is_proxy_only: bool = False
    candidate_interpretations: list[str] = Field(default_factory=list, max_length=4)
    definition_question: DefinitionQuestion | None = None


class SqlResult(ModelOutput):
    statements: list[str] = Field(default_factory=list, max_length=25)
    cannot_do_reason: str | None = None


class ResponseResult(ModelOutput):
    message: str = Field(min_length=1, max_length=4000)


class ResultCell(ModelOutput):
    row: int = Field(ge=0)
    column: int = Field(ge=0)


class ReadExplanation(ModelOutput):
    cells: list[ResultCell] = Field(default_factory=list, max_length=12)
