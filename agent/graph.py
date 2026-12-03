from functools import wraps
from pathlib import Path

from langgraph.graph import END, START, StateGraph

import config
from agent import routing
from agent.nodes.clarify import clarify
from agent.nodes.confirm import confirm
from agent.nodes.execute_real import execute_real
from agent.nodes.generate_sql import generate_sql
from agent.nodes.inspect_env import inspect_env
from agent.nodes.intent import intent_check
from agent.nodes.planner import planner
from agent.nodes.prepare_sandbox import prepare_sandbox
from agent.nodes.respond import respond
from agent.nodes.risk_gate import risk_gate
from agent.nodes.sandbox_run import sandbox_run
from agent.nodes.static_check import static_check
from agent.state import AgentState
from db.sandbox import drop_sandbox


def build_graph(checkpointer, llm=None):
    def with_llm(node):
        @wraps(node)
        def invoke(state):
            return node(state, llm)
        return invoke

    graph = StateGraph(AgentState)
    edges = [
        (with_llm(intent_check), routing.after_intent, ("inspect_env", "respond")),
        (inspect_env, routing.after_inspect, ("clarify", "planner", "respond")),
        (with_llm(planner), routing.after_planner, ("clarify", "prepare_sandbox", "respond")),
        (clarify, routing.after_clarify, ("inspect_env", "planner", "respond")),
        (prepare_sandbox, routing.after_prepare_sandbox, ("generate_sql", "sandbox_run", "respond")),
        (with_llm(generate_sql), routing.after_generate_sql, ("static_check", "respond")),
        (static_check, routing.after_static_check, ("generate_sql", "sandbox_run", "respond")),
        (sandbox_run, routing.after_sandbox, ("generate_sql", "sandbox_run", "risk_gate", "respond")),
        (risk_gate, routing.after_risk_gate, ("confirm", "execute_real")),
        (confirm, routing.after_confirm, ("execute_real", "inspect_env", "planner", "clarify", "respond")),
    ]
    for node, route, destinations in edges:
        graph.add_node(node.__name__, node)
        graph.add_conditional_edges(node.__name__, route, list(destinations))
    graph.add_node("execute_real", execute_real)
    graph.add_node("respond", with_llm(respond))
    graph.add_edge(START, "intent_check")
    graph.add_edge("execute_real", "respond")
    graph.add_edge("respond", END)
    return graph.compile(checkpointer=checkpointer)


def thread_config(thread_id: str) -> dict:
    # Each SQL attempt can run three nodes. Leave room for pauses, revisions and finalization.
    recursion_limit = 3 * config.MAX_MODEL_CALLS + 2 * config.MAX_CLARIFY_ROUNDS + 5 * config.MAX_REVISION_ROUNDS + 10
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit}


def pending_interrupt(snapshot) -> dict | None:
    return next((item.value for task in snapshot.tasks for item in task.interrupts), None)


def discard_thread(graph, options: dict) -> None:
    snapshot = graph.get_state(options)
    if snapshot.values.get("sandbox_path"):
        drop_sandbox(Path(snapshot.values["sandbox_path"]))
    graph.checkpointer.delete_thread(options["configurable"]["thread_id"])
