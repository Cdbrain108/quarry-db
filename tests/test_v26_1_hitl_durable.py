"""V2.6.1 tests for durable SqliteSaver HITL checkpoints, bounded LRU sessions, unified plan_hash, and HITL router."""

from __future__ import annotations

from time import monotonic, time

from langgraph.types import Command, interrupt

from agent.evidence import compute_plan_hash as evidence_plan_hash
from agent.hitl import PendingGate, ReplyAct, compute_plan_token, route_hitl_reply, verify_plan_token
from agent.telemetry import init_telemetry, pause_turn_clock, resume_turn_clock
from web.session import Workspaces, compute_plan_hash as session_plan_hash


def test_unified_plan_hash_matches_between_evidence_and_session():
    h1 = evidence_plan_hash("sales", "sqlite", ["DELETE FROM orders WHERE id = 1"], ["1 row deleted"], 2)
    h2 = session_plan_hash(
        {
            "database": "sales",
            "backend": "sqlite",
            "statements": ["DELETE FROM orders WHERE id = 1"],
            "effects": ["1 row deleted"],
            "revision": 2,
        }
    )
    assert h1 == h2


def test_restart_safe_turn_clock_preserves_remaining_budget():
    t = init_telemetry(deadline_sec=25.0)
    paused = pause_turn_clock(t)
    assert paused["budget_left_sec"] is not None
    assert 20.0 < paused["budget_left_sec"] <= 25.0

    # Simulate process restart where new monotonic() clock is smaller than paused_at_mono
    paused["paused_at_mono"] = monotonic() + 5000.0
    resumed = resume_turn_clock(paused)
    remaining = resumed["deadline_mono"] - monotonic()
    assert 20.0 < remaining <= 25.5
    assert resumed["paused_at_mono"] is None


def test_blocking_work_leaves_time_to_finish_and_overdue_queue_time_remains_visible(monkeypatch):
    from agent import telemetry

    now = 100.0
    monkeypatch.setattr(telemetry, 'monotonic', lambda: now)
    monkeypatch.setattr(telemetry, 'time', lambda: now + 1000)
    turn = init_telemetry(25)
    work_deadline = telemetry.deadline_mono_of(turn)
    assert now < work_deadline < turn['deadline_mono']
    now += 4
    paused = pause_turn_clock(turn)
    assert paused['budget_left_sec'] == 21
    now += 300  # Human wait ends when the reply is accepted.
    claimed = now + 1000
    resumed = resume_turn_clock(paused, claimed_at=claimed)
    assert telemetry.deadline_mono_of(resumed) == work_deadline + 300
    now += 22  # The worker opens the checkpoint after the remaining budget was spent in queue.
    overdue = resume_turn_clock(paused, claimed_at=claimed)
    assert telemetry.deadline_exhausted(overdue)
    assert telemetry.finalize_telemetry(overdue)['timings_ms']['total_active_ms'] == 26000


def test_120_persisted_sessions_no_503_and_lazy_reload_works(tmp_path):
    store_path = tmp_path / "sessions.sqlite"
    cp_path = tmp_path / "checkpoints.sqlite"

    ws1 = Workspaces(store_path=store_path, checkpoint_path=cp_path)
    created_ids = []
    for i in range(120):
        s = ws1.create(title=f"Session {i}", owner_id="u1")
        assert s is not None, f"Hit 503 ceiling at session {i}"
        s.updated_at = time() - (200 - i)
        ws1._persist(s)
        created_ids.append(s.session_id)
    ws1.close()

    # Restart against the same store with 120 historical sessions
    ws2 = Workspaces(store_path=store_path, checkpoint_path=cp_path)
    assert len(ws2.sessions) <= ws2.max_hot_sessions

    # Creating a 121st session must succeed (never HTTP 503)
    fresh = ws2.create(title="Session 121", owner_id="u1")
    assert fresh is not None

    # Evicted oldest session must lazy-reload instead of returning None (404)
    oldest = ws2.find(created_ids[0], owner_id="u1")
    assert oldest is not None
    assert oldest.title == "Session 0"

    # Summaries must include all 121 persisted sessions
    summaries = ws2.list_summaries(owner_id="u1")
    assert len(summaries) == 121
    ws2.close()


def test_sqlite_checkpointer_survives_process_restart(tmp_path):
    from langgraph.graph import END, START, StateGraph
    from typing import TypedDict

    class MiniState(TypedDict):
        plan: str
        approved: bool

    def confirm_node(state: MiniState):
        decision = interrupt({"type": "confirm", "plan": state["plan"]})
        return {"approved": bool(decision.get("approved"))}

    def build_mini(cp):
        g = StateGraph(MiniState)
        g.add_node("confirm", confirm_node)
        g.add_edge(START, "confirm")
        g.add_edge("confirm", END)
        return g.compile(checkpointer=cp)

    store_path = tmp_path / "s.sqlite"
    cp_path = tmp_path / "cp.sqlite"

    ws1 = Workspaces(store_path=store_path, checkpoint_path=cp_path)
    g1 = build_mini(ws1.graph.checkpointer)
    cfg = {"configurable": {"thread_id": "thread-restart-1"}}
    g1.invoke({"plan": "DELETE FROM orders", "approved": False}, cfg)
    snap1 = g1.get_state(cfg)
    assert snap1.tasks and snap1.tasks[0].interrupts
    ws1.close()

    # Re-open fresh Workspaces pointing to the same checkpoint SQLite file
    ws2 = Workspaces(store_path=store_path, checkpoint_path=cp_path)
    g2 = build_mini(ws2.graph.checkpointer)
    snap2 = g2.get_state(cfg)
    assert snap2.tasks and snap2.tasks[0].interrupts
    out = g2.invoke(Command(resume={"approved": True}), cfg)
    assert out["approved"] is True
    ws2.close()


def test_multilingual_hitl_router_and_hmac_token():
    secret = b"quarry-test-secret"
    gate_write = PendingGate(kind="confirm", plan_hash="abc123", risk="write", database="retail", revision=1)
    gate_destructive = PendingGate(kind="confirm", plan_hash="def456", risk="destructive", database="retail", revision=1)

    tok = compute_plan_token(secret, gate_write, "t-1")
    assert verify_plan_token(secret, gate_write, "t-1", tok) is True
    assert verify_plan_token(secret, gate_write, "t-2", tok) is False

    # Valid button click executes
    assert route_hitl_reply(gate_write, button={"act": "approve"}, token_ok=True).target == "execute"
    # Stale token asks for fresh button
    assert route_hitl_reply(gate_write, button={"act": "approve"}, token_ok=False).target == "ask_button"
    # Ordinary chat cannot authorize even a non-destructive write.
    assert route_hitl_reply(gate_write, text_act=ReplyAct(act="approve", confidence=0.95)).target == 'ask_button'
    # Destructive plan NEVER approves on free text alone, even at 0.99 confidence
    assert route_hitl_reply(gate_destructive, text_act=ReplyAct(act="approve", confidence=0.99)).target == "ask_button"
    # Mid-turn pivot re-enters interpretation
    assert route_hitl_reply(gate_write, text_act=ReplyAct(act="pivot", confidence=0.9)).target == "reinterpret_ir"
    # Low-confidence reply re-asks cleanly instead of guessing
    assert route_hitl_reply(gate_write, text_act=ReplyAct(act="approve", confidence=0.45)).target == "reask"
