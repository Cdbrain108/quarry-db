"""Tests for agent/front_door.py and end-to-end zero-LLM hybrid inspection turns."""

from __future__ import annotations

import sqlite3
from contextlib import closing

from fastapi.testclient import TestClient

import config
from agent.front_door import build_catalog_slice, propose_deterministic_route, select_source
from web.api import create_app


def _make_catalog():
    return {
        "distractor_db": {
            "schema": {
                "orders": {"kind": "table", "columns": [{"name": "id", "type": "INTEGER", "pk": 1}], "foreign_keys": []},
                "orders_archive": {"kind": "table", "columns": [{"name": "order_id", "type": "INTEGER"}], "foreign_keys": []},
            }
        },
        "target_ops": {
            "schema": {
                "orders": {"kind": "table", "columns": [{"name": "order_id", "type": "INTEGER", "pk": 1}], "foreign_keys": []},
                "shipments": {
                    "kind": "table",
                    "columns": [{"name": "ship_id", "type": "INTEGER", "pk": 1}, {"name": "order_id", "type": "INTEGER"}],
                    "foreign_keys": [{"id": 0, "seq": 0, "from": "order_id", "table": "orders", "to": "order_id"}],
                },
            }
        },
    }


def test_select_source_coverage_tie_and_no_arbitrary_fallback():
    cat = _make_catalog()
    # Essential table "shipments" uniquely picks target_ops even from distractor_db active
    binding, _ = select_source("If I left join orders and shipments how many rows?", cat, active_db="distractor_db")
    assert binding is not None and binding.database == "target_ops"

    # No matching tokens + no active_db must NOT arbitrarily pick first database
    binding_none, reasons = select_source("totally unrelated words", cat, active_db=None)
    assert binding_none is None and "ambiguous_source" in reasons

    # Catalog slice contains no passwords/samples
    sliced = build_catalog_slice("join orders and shipments", cat, active_db="target_ops")
    assert len(sliced["databases"]) == 2
    assert "sample" not in str(sliced).lower()


def test_propose_deterministic_route_shapes():
    schema = _make_catalog()["target_ops"]["schema"]
    # Join candidates
    c = propose_deterministic_route("What common attributes exist between orders and shipments?", schema)
    assert c is not None and c.route == "inspection" and c.job.kind == "join_candidates" and c.decision == "admit"

    # Hinglish join-size question
    h = propose_deterministic_route("orders aur shipments ko left join karun toh kitni rows aayengi?", schema)
    assert h is not None and h.route == "inspection" and h.job.kind == "join_profile"
    assert h.job.join_type == "left" and h.job.key_pairs == [("order_id", "order_id")] and h.decision == "admit"

    # Compare all join types
    cmp_q = propose_deterministic_route("Compare all joins between orders and shipments", schema)
    assert cmp_q is not None and cmp_q.route == "inspection" and cmp_q.job.kind == "join_profile"
    assert cmp_q.job.compare_all_joins is True and cmp_q.decision == "admit"

    # Cross join
    x = propose_deterministic_route("What is the cross join row count of orders and shipments?", schema)
    assert x is not None and x.job.kind == "join_profile" and x.job.join_type == "cross" and x.decision == "admit"

    # Mutation must NEVER route to read-only inspection
    m = propose_deterministic_route("Create table merged as left join orders and shipments", schema)
    assert m is None


def test_end_to_end_front_door_zero_llm_join_profile(tmp_path, monkeypatch, scripted_model):
    db_file = config.WORKSPACE_DIR / "unseen_join_demo.db"
    with closing(sqlite3.connect(db_file)) as conn:
        conn.execute("CREATE TABLE hubs (hub_id INTEGER PRIMARY KEY, region TEXT)")
        conn.execute("CREATE TABLE trips (trip_id INTEGER PRIMARY KEY, hub_id INTEGER, FOREIGN KEY (hub_id) REFERENCES hubs(hub_id))")
        conn.executemany("INSERT INTO hubs VALUES (?, ?)", [(1, "N"), (2, "S"), (3, "E")])
        conn.executemany("INSERT INTO trips VALUES (?, ?)", [(10, 1), (11, 1), (12, 1), (13, None)])
        conn.commit()

    monkeypatch.setenv("QUARRY_FRONT_DOOR", "on")
    monkeypatch.setenv("QUARRY_INSPECTION_CAPS", "metadata,join_profile,grain_example")
    model = scripted_model([])  # Fails if ANY LLM call is made!

    with TestClient(create_app(model), base_url="http://localhost") as client:
        sess = client.post("/api/session").json()
        headers = {"X-Workspace-Session": sess["id"]}
        assert client.put("/api/session/database", headers=headers, json={"database": "unseen_join_demo"}).is_success

        # 1. Join candidate metadata check (0 LLM calls, 0 SQL)
        resp = client.post("/api/session/turns", headers=headers, json={"text": "What common attributes exist between hubs and trips?"})
        assert resp.status_code == 202
        from time import sleep, monotonic
        dl = monotonic() + 10
        while monotonic() < dl:
            if not client.get("/api/session/activity", headers=headers).json()["busy"]:
                break
            sleep(0.02)
        out1 = client.get("/api/session", headers=headers).json()
        assert out1["messages"][-1]["status"] == "done"
        assert "hub_id" in out1["messages"][-1]["text"]
        assert "declared foreign-key relationship" in out1["messages"][-1]["text"]

        # 2. Exact LEFT JOIN row count + unmatched + multiplicity (0 LLM calls!)
        resp2 = client.post("/api/session/turns", headers=headers, json={"text": "If I left join hubs and trips how many rows will I get?"})
        assert resp2.status_code == 202
        dl = monotonic() + 10
        while monotonic() < dl:
            if not client.get("/api/session/activity", headers=headers).json()["busy"]:
                break
            sleep(0.02)
        out2 = client.get("/api/session", headers=headers).json()
        assert out2["messages"][-1]["status"] == "done"
        # hubs: 1(x3 matches), 2(unmatched), 3(unmatched) => LEFT = 3 + 2 = 5 rows!
        assert "**5 rows**" in out2["messages"][-1]["text"]
        assert "**2** left rows stay unmatched" in out2["messages"][-1]["text"]
        assert not model.calls
