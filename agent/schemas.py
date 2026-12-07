from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ModelOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IntentResult(ModelOutput):
    intent: Literal["db_task", "data_question", "not_db"]
    requested_db: str | None = None
    db_action: Literal["use", "create", "drop", "drop_multiple", "list", "list_tables"] | None = None
    reason: str = ""


class WriteAction(ModelOutput):
    operation: Literal["INSERT", "UPDATE", "DELETE", "CREATE TABLE", "CREATE VIEW", "CREATE INDEX",
                       "ALTER TABLE", "DROP TABLE", "DROP VIEW", "DROP INDEX"]
    object_name: str = Field(min_length=1)


class Step(ModelOutput):
    id: int
    kind: Literal["create_database", "drop_database", "select_database", "sql"]
    target_db: str | None = None
    description: str = Field(min_length=1, max_length=1200)
    write_actions: list[WriteAction] = Field(default_factory=list)


class PlanResult(ModelOutput):
    questions: list[str] = Field(default_factory=list, max_length=6)
    steps: list[Step] = Field(default_factory=list)


class SqlResult(ModelOutput):
    statements: list[str] = Field(default_factory=list, max_length=25)
    cannot_do_reason: str | None = None


class ResponseResult(ModelOutput):
    message: str = Field(min_length=1, max_length=4000)
