from dataclasses import dataclass
from threading import Event
from typing import Protocol

from db.executor import ExecResult
from db.sandbox import SandboxResult


class BackendError(ValueError):
    """A database operation failed with a message suitable for the user."""


@dataclass(frozen=True)
class PreviewContext:
    schema: dict
    path: str | None = None
    source_fingerprint: str | None = None
    risk: str = "read"
    expected_insert_count: int | None = None
    readonly_mode: bool = False


class DatabaseBackend(Protocol):
    dialect: str
    label: str

    def list_databases(self) -> list[str]: ...
    def get_schema(self, target: str, *, cancel_event: Event | None = None, deadline_mono: float | None = None) -> dict: ...
    def row_count(self, target: str, table: str) -> int: ...
    def read_table(self, target: str, table: str, limit: int) -> tuple[list[str], list[tuple]]: ...
    def validate_plan(self, target: str, plan: list[dict]) -> None: ...
    def prepare(self, target: str, *, creating: bool, inspected_schema: dict | None = None,
                cancel_event: Event | None = None, deadline_mono: float | None = None) -> PreviewContext: ...
    def preview(self, statements: list[str], target: str, *, context: PreviewContext,
                prior_batches: list[list[str]], insert_budget: int,
                cancel_event: Event | None = None, deadline_mono: float | None = None) -> tuple[SandboxResult, dict]: ...
    def execute(self, target: str, plan: list[dict], batches: list[list[str]], risk: str, *,
                source_fingerprint: str | None, expected_effects: list[str], approved: bool,
                cancel_event: Event | None = None, deadline_mono: float | None = None) -> ExecResult: ...
    def auto_prepare(self, target: str, *, max_seconds: float = 2.0, schema: dict | None = None,
                     cancel_event: Event | None = None, deadline_mono: float | None = None) -> dict: ...
    def cached_samples(self, target: str, schema: dict) -> list[dict]: ...
    def value_hits(self, target: str, request: str, *, schema: dict | None = None) -> list[dict]: ...
    def probe_distinct_like(self, target: str, table: str, column: str, term: str, *, limit: int = 10,
                            deadline_mono: float | None = None) -> list[str]: ...
