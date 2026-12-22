"""Regression tests for prior_run prose leak, clarification option preservation, and degenerate memory guard."""
from __future__ import annotations

from agent.memory_store import record_turn_success
from agent.nodes.dual_interpret import _format_untrusted_payload
from agent.nodes.reconcile import reconcile_node
import config


def test_dual_interpret_strips_prior_restated_request_prose():
    state = {
        "user_request": "How many shipments per carrier by region?",
        "target_db": "logistics_unseen",
        "backend": "sqlite",
        "live_schema": {
            "shipments": {
                "kind": "table",
                "columns": [
                    {"name": "id", "type": "INTEGER", "pk": True},
                    {"name": "carrier", "type": "TEXT", "pk": False},
                    {"name": "region", "type": "TEXT", "pk": False},
                ],
                "foreign_keys": [],
            }
        },
        "clarifications": [],
        "prior_run": {
            "run_id": "r-prev",
            "database": "logistics_unseen",
            "validated_sql": ["SELECT * FROM shipments LIMIT 10"],
            "result_columns": ["id", "carrier", "region"],
            "spec": {
                "entity": "shipments",
                "measures": [{"op": "COUNT", "column": "id"}],
                "group_by": [{"table": "shipments", "column": "carrier"}],
                "filters": [],
                "restated_request": "PRIOR TURN PROSE THAT MUST NEVER LEAK VERBATIM",
            },
        },
    }
    payload = _format_untrusted_payload(state, hits=[], examples=[])
    assert payload["prior_run"] is not None
    spec = payload["prior_run"]["spec"]
    assert "restated_request" not in spec
    assert spec["entity"] == "shipments"
    assert spec["measures"] == [{"op": "COUNT", "column": "id"}]
    assert payload["prior_run"]["validated_sql"] == ["SELECT * FROM shipments LIMIT 10"]


def test_reconcile_clarify_limit_preserves_numbered_options(monkeypatch):
    monkeypatch.setattr(config, "MAX_CLARIFY_ROUNDS", 2)
    schema = {
        "widgets": {
            "kind": "table",
            "columns": [
                {"name": "id", "type": "INTEGER", "pk": True},
                {"name": "weight", "type": "REAL", "pk": False},
                {"name": "price", "type": "REAL", "pk": False},
            ],
            "foreign_keys": [],
        }
    }
    base = {
        "entity": "widgets",
        "filters": [],
        "group_by": [],
        "having": [],
        "order_by": [],
        "limit": None,
        "offset": None,
        "result_distinct": None,
        "inclusion_policy": "matched_only",
        "tie_policy": "exact_limit",
        "requires_planning": False,
        "unknowns": [],
        "missing_facts": [],
        "assumptions": [],
        "confidence": "high",
    }
    state = {
        "user_request": "Show best widget score",
        "target_db": "unseen_shop",
        "backend": "sqlite",
        "live_schema": schema,
        "clarify_rounds": 2,
        "clarifications": [],
        "interp_a": {
            **base,
            "restated_request": "Rank widgets by average weight.",
            "measures": [{"aggregate": "AVG", "column": {"table": "widgets", "column": "weight"}, "alias": "avg_weight"}],
        },
        "interp_b": {
            **base,
            "restated_request": "Rank widgets by average price.",
            "measures": [{"aggregate": "AVG", "column": {"table": "widgets", "column": "price"}, "alias": "avg_price"}],
        },
    }
    out = reconcile_node(state)
    assert out["status"] == "failed"
    assert out["stop_reason"] == "clarification_needed"
    reason = out["cannot_do_reason"]
    assert "1. Rank widgets by average weight." in reason
    assert "2. Rank widgets by average price." in reason


def test_memory_store_skips_degenerate_empty_spec(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "NEW_FLOW", True)
    monkeypatch.setattr(config, "WORKSPACE_DIR", tmp_path)
    state = {
        "target_db": "unseen_db",
        "db_fingerprint": "fp-1",
        "risk": "read",
        "clarifications": ["1"],
        "plan": [{"kind": "sql"}],
        "step_sql": ["SELECT * FROM a JOIN b ON b.a_id = a.id"],
        "spec": {
            "entity": "N/A",
            "measures": [],
            "group_by": [],
            "filters": [],
            "having": [],
            "restated_request": "Join related tables to each other",
        },
        "user_request": "join tables",
    }
    assert record_turn_success(state, {"status": "done"}) is False
