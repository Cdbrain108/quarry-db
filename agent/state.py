from typing import TypedDict


class AgentState(TypedDict, total=False):
    messages: list[dict]
    active_db: str | None
    backend: str
    last_backup_path: str | None
    user_request: str
    intent: str
    requested_db: str | None
    db_action: str | None
    target_db: str | None
    available_dbs: list[str]
    schema: dict
    live_schema: dict
    env_status: str
    questions: list[str]
    clarifications: list[str]
    clarify_rounds: int
    plan: list[dict]
    step_index: int
    current_sql: list[str]
    cannot_do_reason: str | None
    step_sql: list[str]
    sql_batches: list[list[str]]
    sandbox_effects: list[str]
    warnings: list[str]
    attempts: int
    last_error: str | None
    sandbox_path: str | None
    source_fingerprint: str | None
    risk: str
    approval: str
    revision_rounds: int
    model_calls: int
    model_route: str | None
    results: dict | None
    read_preview: dict | None
    changed_tables: dict[str, str]
    final_message: str
    status: str
    inserted: int
    revision_requires_approval: bool
    selected_tables: list[str]
    selected_context: dict[str, list[str]]
    auto_discover: bool
    auto_discovered: bool
    federated_dbs: list[str]
    federated_schema: dict
    cross_db_links: list[dict]
    read_only_direct: bool
    guardian_report: dict | None


def new_turn_state(
    user_request: str,
    active_db: str | None,
    backend: str = "sqlite",
    selected_tables: list[str] | None = None,
    selected_context: dict[str, list[str]] | None = None,
    auto_discover: bool = False,
) -> AgentState:
    return {
        "user_request": user_request, "active_db": active_db, "backend": backend,
        "intent": "", "requested_db": None, "db_action": None, "target_db": None,
        "available_dbs": [], "schema": {}, "live_schema": {}, "env_status": "ok", "questions": [],
        "clarifications": [], "clarify_rounds": 0, "plan": [], "step_index": 0,
        "current_sql": [], "cannot_do_reason": None, "step_sql": [], "sql_batches": [],
        "sandbox_effects": [], "warnings": [], "attempts": 0, "last_error": None,
        "sandbox_path": None, "source_fingerprint": None, "risk": "read",
        "approval": "pending", "revision_rounds": 0, "model_calls": 0, "model_route": None,
        "results": None, "read_preview": None, "changed_tables": {}, "final_message": "", "status": "running",
        "inserted": 0, "revision_requires_approval": False,
        "selected_tables": list(selected_tables or []),
        "selected_context": {k: list(v) for k, v in (selected_context or {}).items()},
        "auto_discover": auto_discover,
        "auto_discovered": False,
        "federated_dbs": [],
        "federated_schema": {},
        "cross_db_links": [],
        "read_only_direct": False,
        "guardian_report": None,
    }
