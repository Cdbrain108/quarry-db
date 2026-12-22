from typing import TypedDict

from agent.telemetry import init_telemetry, register_cancel_event
from agent.decision_trace import mint_turn_id


class AgentState(TypedDict, total=False):
    owner_id: str | None
    review_id: str | None
    review_expires: float
    review_sandbox_stamp: list[int] | None
    operation_id: str | None
    reground: bool
    review_edit_index: int | None
    messages: list[dict]
    active_db: str | None
    backend: str
    last_backup_path: str | None
    user_request: str
    required_outputs: list[str]
    original_request: str | None
    intent: str
    requested_db: str | None
    explicit_read_db: str | None
    db_action: str | None
    route_decision: dict | None
    inspection_result: dict | None
    target_db: str | None
    available_dbs: list[str]
    allowed_databases: list[str] | None
    schema: dict
    live_schema: dict
    column_observations: list[dict]
    env_status: str
    questions: list[str]
    clarifications: list[str]
    clarification_qa: list[str]
    clarify_rounds: int
    definition_question: dict | None
    definition_choices: list[dict]
    confirmed_definitions: list[dict]
    plan: list[dict]
    step_index: int
    current_sql: list[str]
    cannot_do_reason: str | None
    step_sql: list[str]
    sql_batches: list[list[str]]
    actual_engine_sql: list[str]
    sandbox_effects: list[str]
    warnings: list[str]
    attempts: int
    last_error: str | None
    sandbox_path: str | None
    source_fingerprint: str | None
    db_fingerprint: str | None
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
    discovered_tables: list[str]
    federated_dbs: list[str]
    federated_schema: dict
    cross_db_links: list[dict]
    read_only_direct: bool
    deferred_delete_preview: bool
    guardian_report: dict | None
    requested_entity: str | None
    requested_fact: str | None
    uncertainty: list[str]
    evidence_ledger: list[dict]
    candidate_claims: list[dict]
    decision_verdict: str | None
    stop_reason: str | None
    execution_status: str | None
    telemetry: dict
    subrequests: list[str]
    subrequest_index: int
    subrequest_results: list[dict]
    stage_bindings: list[dict]
    run_history: list[dict]
    last_successful_run: dict | None
    referenced_run_ids: list[str]
    resolved_filters: list[str]
    prior_run: dict | None
    ambiguous_reference_options: list[dict]
    cancel_token: str | None
    plan_hash: str | None
    fast_count_table: str | None
    profile_value_hits: list[dict]
    interp_a: dict | None
    interp_b: dict | None
    spec: dict | None
    read_contract: dict | None
    contract_revision: int
    reconcile_candidates: list[dict] | None
    result_review: dict | None
    critic_rounds: int
    review_findings: dict | None
    review_findings_history: list[dict]
    failure_outcome: dict | None
    rejected_sql: list[str]
    trace_turn_id: str | None
    trace_segment: int
    read_events: list[dict]


def new_turn_state(
    user_request: str,
    active_db: str | None,
    backend: str = "sqlite",
    selected_tables: list[str] | None = None,
    selected_context: dict[str, list[str]] | None = None,
    auto_discover: bool = False,
    *,
    run_history: list[dict] | None = None,
    last_successful_run: dict | None = None,
    confirmed_definitions: list[dict] | None = None,
    cancel_token: str | None = None,
    cancel_event: object | None = None,
    turn_deadline_sec: float | None = None,
) -> AgentState:
    tok = cancel_token
    if cancel_event is not None:
        tok, _ = register_cancel_event(cancel_token, cancel_event)
    return {
        "user_request": user_request,
        'owner_id': None, 'review_id': None, 'review_expires': 0.0, 'review_sandbox_stamp': None,
        'operation_id': None, 'reground': False, 'review_edit_index': None,
        "original_request": user_request,
        "active_db": active_db,
        "backend": backend,
        "intent": "",
        "requested_db": None,
        "explicit_read_db": None,
        "db_action": None,
        "target_db": None,
        "available_dbs": [],
        "allowed_databases": None,
        "schema": {},
        "live_schema": {},
        "column_observations": [],
        "env_status": "ok",
        "questions": [],
        "clarifications": [],
        "clarification_qa": [],
        "clarify_rounds": 0,
        "definition_question": None,
        "definition_choices": [],
        "confirmed_definitions": list(confirmed_definitions or []),
        "plan": [],
        "step_index": 0,
        "current_sql": [],
        "cannot_do_reason": None,
        "step_sql": [],
        "sql_batches": [],
        "actual_engine_sql": [],
        "sandbox_effects": [],
        "warnings": [],
        "attempts": 0,
        "last_error": None,
        "failure_outcome": None,
        "rejected_sql": [],
        "sandbox_path": None,
        "source_fingerprint": None,
        "db_fingerprint": None,
        "risk": "read",
        "approval": "pending",
        "revision_rounds": 0,
        "model_calls": 0,
        "model_route": None,
        "results": None,
        "read_preview": None,
        "changed_tables": {},
        "final_message": "",
        "status": "running",
        "inserted": 0,
        "revision_requires_approval": False,
        "selected_tables": list(selected_tables or []),
        "selected_context": {k: list(v) for k, v in (selected_context or {}).items()},
        "auto_discover": auto_discover,
        "auto_discovered": False,
        "discovered_tables": [],
        "federated_dbs": [],
        "federated_schema": {},
        "cross_db_links": [],
        "read_only_direct": False,
        "deferred_delete_preview": False,
        "guardian_report": None,
        "requested_entity": None,
        "requested_fact": None,
        "uncertainty": [],
        "evidence_ledger": [],
        "candidate_claims": [],
        "decision_verdict": None,
        "stop_reason": None,
        "execution_status": None,
        "telemetry": init_telemetry(turn_deadline_sec),
        "subrequests": [],
        "subrequest_index": 0,
        "subrequest_results": [],
        "stage_bindings": [],
        "run_history": list(run_history or []),
        "last_successful_run": last_successful_run,
        "referenced_run_ids": [],
        "resolved_filters": [],
        "prior_run": None,
        "ambiguous_reference_options": [],
        "cancel_token": tok,
        "plan_hash": None,
        "fast_count_table": None,
        "profile_value_hits": [],
        "interp_a": None,
        "interp_b": None,
        "spec": None,
        "read_contract": None,
        "contract_revision": 0,
        "reconcile_candidates": None,
        "result_review": None,
        "critic_rounds": 0,
        "review_findings": None,
        "review_findings_history": [],
        "trace_turn_id": mint_turn_id(),
        "trace_segment": 0,
        "read_events": [],
    }
