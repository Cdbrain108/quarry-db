"""Integration tests for V2.6.1 live call-site wiring (API health, strict plan_hash, owner_id memory, M1/R3 reconcile, confirm HITL)."""

from typing import Any, TypedDict

from fastapi.testclient import TestClient

from agent.hitl import ReplyAct
from agent.memory_store import record_approved_example, retrieve_examples
from agent.nodes.confirm import confirm
from agent.nodes.reconcile import validate_spec_columns
from web.api import create_app


class _DummyConfirmState(TypedDict, total=False):
    target_db: str
    backend: str
    plan: list[dict[str, Any]]
    step_sql: list[str]
    sandbox_effects: list[str]
    warnings: list[str]
    revision_rounds: int
    clarify_rounds: int
    clarifications: list[str]
    db_action: str | None
    risk: str
    approval: str
    questions: list[str]
    telemetry: dict[str, Any]
    model_calls: int
    model_route: str | None
    plan_hash: str | None


def test_api_health_and_diagnostics_expose_olap_status():
    with TestClient(create_app(), base_url="http://localhost") as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        body = h.json()
        assert body["status"] == "ok"
        assert "olap" in body and "ready" in body["olap"]

        d = client.get("/api/diagnostics")
        assert d.status_code == 200
        assert "olap" in d.json()


def test_memory_store_isolates_approved_examples_by_owner_id(tmp_path, monkeypatch):
    import config

    monkeypatch.setattr(config, "WORKSPACE_DIR", tmp_path)
    monkeypatch.setattr(config, "MEMORY_DIR", tmp_path / ".memory")

    assert record_approved_example(
        "shared_db",
        "total revenue by region",
        spec={"entity": "orders"},
        validated_sql="SELECT region, SUM(amount) FROM orders GROUP BY region",
        db_fingerprint="v26:sharedfp",
        approval_source="explicit_approval",
        owner_id="alice",
    )

    alice_hits = retrieve_examples("shared_db", "total revenue by region", db_fingerprint="v26:sharedfp", owner_id="alice")
    bob_hits = retrieve_examples("shared_db", "total revenue by region", db_fingerprint="v26:sharedfp", owner_id="bob")
    assert len(alice_hits) == 1
    assert len(bob_hits) == 0


def test_reconcile_validate_spec_columns_blocks_m1_and_r3():
    schema = {
        "ratings": {
            "columns": [
                {"name": "movieId", "type": "INTEGER", "primary_key": True},
                {"name": "rating", "type": "REAL", "primary_key": False},
            ]
        },
        "orders": {
            "columns": [
                {"name": "id", "type": "INTEGER", "primary_key": True},
                {"name": "amount", "type": "REAL", "primary_key": False},
            ]
        },
    }
    m1_spec = {
        "tables_needed": ["ratings"],
        "filters": [{"column": {"table": "ratings", "column": "rating"}, "operator": "=", "value": "rating"}],
    }
    m1_errs = validate_spec_columns(m1_spec, schema)
    assert any("non-numeric" in e for e in m1_errs)
    assert any("column name" in e for e in m1_errs)

    r3_spec = {
        "tables_needed": ["orders"],
        "measures": [{"name": "bad", "aggregate": "SUM", "column": {"table": "orders", "column": "id"}}],
    }
    r3_errs = validate_spec_columns(r3_spec, schema)
    assert any("Invalid SUM on identifier column" in e for e in r3_errs)


def test_confirm_node_typed_multilingual_hitl_blocks_destructive_text(monkeypatch):
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command

    monkeypatch.setattr(
        'agent.nodes.confirm.classify_reply',
        lambda text, state, llm, tel: (ReplyAct(act='approve', confidence=0.96), {}),
    )

    def build():
        g = StateGraph(_DummyConfirmState)
        g.add_node("confirm", lambda s: confirm(s, llm=object()))
        g.add_edge(START, "confirm")
        g.add_edge("confirm", END)
        return g.compile(checkpointer=InMemorySaver())

    base_state = {
        "target_db": "retail",
        "backend": "sqlite",
        "plan": [{"kind": "sql", "target_db": "retail"}],
        "step_sql": ["DELETE FROM orders"],
        "sandbox_effects": ["10 rows deleted"],
        "warnings": [],
        "revision_rounds": 0,
        "clarify_rounds": 0,
        "clarifications": [],
        "db_action": None,
        "model_calls": 0,
    }

    # Both risk classes require an explicit review decision, regardless of language.
    g_write = build()
    cfg_w = {"configurable": {"thread_id": "t-w"}}
    g_write.invoke({**base_state, "risk": "write"}, cfg_w)
    res_w = g_write.invoke(Command(resume="haan kar do"), cfg_w)
    assert res_w['approval'] == 'pending'

    # Destructive write: Hindi "haan kar do" is blocked and asks for explicit button click
    g_dest = build()
    cfg_d = {"configurable": {"thread_id": "t-d"}}
    g_dest.invoke({**base_state, "risk": "destructive"}, cfg_d)
    res_d = g_dest.invoke(Command(resume="haan kar do"), cfg_d)
    assert res_d['approval'] == 'pending'
