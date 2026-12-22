from functools import wraps
from pathlib import Path

from langgraph.graph import END, START, StateGraph

import config
from agent import routing
from agent.definitions import remembered_after_read
from agent.nodes.clarify import clarify
from agent.nodes.confirm import confirm
from agent.nodes.dual_interpret import dual_interpret
from agent.nodes.execute_real import execute_real
from agent.nodes.generate_sql import generate_sql
from agent.nodes.inspect_env import inspect_env
from agent.nodes.intent import intent_check
from agent.nodes.plan_inspection import plan_inspection
from agent.nodes.planner import planner
from agent.nodes.prepare_sandbox import prepare_sandbox
from agent.nodes.reconcile import reconcile_node
from agent.nodes.respond import _render_single_subrequest, respond, subrequest_outcome
from agent.nodes.review_read import review_read
from agent.nodes.review_result import review_result
from agent.nodes.risk_gate import risk_gate
from agent.nodes.sandbox_run import sandbox_run
from agent.nodes.static_check import static_check
from agent.state import AgentState
from agent.telemetry import ensure_telemetry, record_boundary_event
from db.sandbox import drop_sandbox


def advance_subrequest(state, llm):
    """Checkpoint completed subrequest outcome and advance to the next subrequest under the same TurnBudget."""
    if state.get("sandbox_path"):
        drop_sandbox(Path(state["sandbox_path"]))
    telemetry = ensure_telemetry(state)
    calls = state["model_calls"]
    route = state.get("model_route")
    message, sub_status, exec_status, calls, route, cur_results, active_db = _render_single_subrequest(
        state, llm, calls, route, telemetry
    )
    subs = list(state.get("subrequests") or [])
    idx = int(state.get("subrequest_index") or 0)
    next_idx = idx + 1
    entry = subrequest_outcome(state, message, sub_status, exec_status, cur_results, active_db)
    record_boundary_event(
        telemetry,
        stage="advance_subrequest",
        state=state,
        evidence_code=exec_status or sub_status,
        extra={"next_part": next_idx},
    )
    prior_results = list(state.get("subrequest_results") or []) + [entry]
    return {
        "active_db": active_db,
        "user_request": subs[next_idx],
        "required_outputs": [],
        "subrequest_index": next_idx,
        "subrequest_results": prior_results,
        "confirmed_definitions": remembered_after_read(state, sub_status),
        "model_calls": calls,
        "model_route": route,
        "telemetry": telemetry,
        # Reset per-subrequest working fields cleanly
        "status": "running",
        "intent": "",
        "requested_db": None,
        "db_action": None,
        "target_db": None,
        "env_status": "ok",
        "schema": {},
        "live_schema": {},
        "auto_discovered": False,
        "discovered_tables": [],
        "plan": [],
        "step_index": 0,
        "current_sql": [],
        "step_sql": [],
        "sql_batches": [],
        "actual_engine_sql": [],
        "sandbox_effects": [],
        "warnings": [],
        "attempts": 0,
        "last_error": None,
        "cannot_do_reason": None,
        "column_observations": [],
        "questions": [],
        "clarifications": [],
        "clarification_qa": [],
        "clarify_rounds": 0,
        "definition_question": None,
        "definition_choices": [],
        "sandbox_path": None,
        "source_fingerprint": None,
        "db_fingerprint": None,
        "approval": "pending",
        "risk": "read",
        "revision_rounds": 0,
        "revision_requires_approval": False,
        "read_preview": None,
        "stage_bindings": [],
        "results": None,
        "changed_tables": {},
        "inserted": 0,
        "guardian_report": None,
        "plan_hash": None,
        'operation_id': None, 'review_id': None, 'reground': False, 'review_edit_index': None, 'review_sandbox_stamp': None,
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
        "requested_entity": None,
        "requested_fact": None,
        "uncertainty": [],
        "evidence_ledger": [],
        "candidate_claims": [],
        "decision_verdict": None,
        "stop_reason": None,
        "execution_status": None,
        "federated_dbs": [],
        "federated_schema": {},
        "cross_db_links": [],
        "read_only_direct": False,
        "deferred_delete_preview": False,
        "ambiguous_reference_options": [],
        "prior_run": None,
        "referenced_run_ids": [],
        "resolved_filters": [],
    }


def build_graph(checkpointer, llm=None):
    def with_llm(node):
        @wraps(node)
        def invoke(state):
            return node(state, llm)
        return invoke

    graph = StateGraph(AgentState)
    edges = [
        (with_llm(intent_check), routing.after_intent, ("inspect_env", "advance_subrequest", "respond")),
        (inspect_env, routing.after_inspect, ("dual_interpret", "clarify", "plan_inspection", "planner", "advance_subrequest", "respond")),
        (plan_inspection, routing.after_plan_inspection, ("prepare_sandbox", "advance_subrequest", "respond")),
        (reconcile_node, routing.after_reconcile, ("planner", "prepare_sandbox", "clarify", "advance_subrequest", "respond")),
        (with_llm(planner), routing.after_planner, ("clarify", "prepare_sandbox", "advance_subrequest", "respond")),
        (with_llm(clarify), routing.after_clarify, ("inspect_env", "planner", "prepare_sandbox", "clarify", "respond")),
        (prepare_sandbox, routing.after_prepare_sandbox, ("generate_sql", "sandbox_run", "advance_subrequest", "respond")),
        (with_llm(generate_sql), routing.after_generate_sql, ("generate_sql", "static_check", "advance_subrequest", "respond")),
        (static_check, routing.after_static_check, ("generate_sql", "review_read", "sandbox_run", "advance_subrequest", "respond")),
        (with_llm(review_read), routing.after_read_review, ("generate_sql", "clarify", "sandbox_run", "advance_subrequest", "respond")),
        (sandbox_run, routing.after_sandbox, ("generate_sql", "review_result", "sandbox_run", "risk_gate", "advance_subrequest", "respond")),
        (review_result, routing.after_review_result, ("generate_sql", "sandbox_run", "risk_gate", "advance_subrequest", "respond")),
        (risk_gate, routing.after_risk_gate, ("confirm", "execute_real")),
        (with_llm(confirm), routing.after_confirm, ('confirm', 'intent_check', 'execute_real', 'inspect_env', 'planner', 'clarify', 'respond')),
        (execute_real, routing.after_execute, ("advance_subrequest", "respond")),
    ]
    graph.add_node("dual_interpret", with_llm(dual_interpret))
    graph.add_edge("dual_interpret", "reconcile_node")
    for node, route, destinations in edges:
        graph.add_node(node.__name__, node)
        graph.add_conditional_edges(node.__name__, route, list(destinations))
    graph.add_node("advance_subrequest", with_llm(advance_subrequest))
    graph.add_node("respond", with_llm(respond))
    graph.add_edge(START, "intent_check")
    graph.add_edge("advance_subrequest", "intent_check")
    graph.add_edge("respond", END)
    return graph.compile(checkpointer=checkpointer)


def thread_config(thread_id: str) -> dict:
    # Each SQL attempt can run up to four nodes. Leave room for pauses, revisions and finalization.
    recursion_limit = 5 * config.MAX_MODEL_CALLS + 2 * config.MAX_CLARIFY_ROUNDS + 5 * config.MAX_REVISION_ROUNDS + 15
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit}


def pending_interrupt(snapshot) -> dict | None:
    for task in snapshot.tasks:
        for item in task.interrupts:
            return {'id': item.id, **item.value, 'checkpoint_interrupt_id': item.id}
    return None


def discard_thread(graph, options: dict) -> None:
    snapshot = graph.get_state(options)
    if snapshot.values.get("sandbox_path"):
        drop_sandbox(Path(snapshot.values["sandbox_path"]))
    graph.checkpointer.delete_thread(options["configurable"]["thread_id"])
