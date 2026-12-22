"""Tests for IntentIR v4 carrier invariants, semantic preservation, shadow wiring, and order proofs."""

from __future__ import annotations

import logging

import pytest

from agent.contracts.bindings import (
    GroundingFacts,
    bind_candidate,
    intent_mode_status,
    seal_v4_contract,
    verify_order_sequence_against_contract,
    verify_sql_order_sequence,
)
from agent.contracts.equivalence import compare
from agent.contracts.read import build_read_contract, verify_plan_against_contract, verify_sql_against_contract
from agent.intent_ir_v4 import SelectionV4, v4_semantic_hash
from agent.nodes.reconcile import reconcile_node
import sqlglot


def test_selection_v4_carrier_invariants():
    assert SelectionV4(mode="all", take=None, skip=None).mode == "all"
    assert SelectionV4(mode="exact_n", take=0).take == 0
    with pytest.raises(ValueError):
        SelectionV4(mode="all", take=5)
    with pytest.raises(ValueError):
        SelectionV4(mode="one", take=2)
    with pytest.raises(ValueError):
        SelectionV4(mode="with_ties", take=3, peer_order=())
    with pytest.raises(ValueError):
        SelectionV4(mode="offset_only", skip=5, peer_order=())


def test_p0_time_range_2023_vs_2024_and_unresolved_fields_must_not_agree():
    base = {
        "entity": "events",
        "measures": [{"name": "n", "aggregate": "COUNT"}],
    }
    y2023 = bind_candidate({
        **base,
        "time_range": {"column": {"table": "events", "column": "dt"}, "start": "2023-01-01", "end": "2024-01-01"},
    }, role="A")
    y2024 = bind_candidate({
        **base,
        "time_range": {"column": {"table": "events", "column": "dt"}, "start": "2024-01-01", "end": "2025-01-01"},
    }, role="B")
    res = compare(y2023, y2024, GroundingFacts())
    assert res.action == "clarify"
    assert any(d.path == "/time_window" for d in res.diffs)

    # Missing facts -> abstain; unknowns / unrepresentable filter op -> clarify (never silently drop!)
    mf_a = bind_candidate({**base, "missing_facts": ["no year column"]}, role="A")
    mf_b = bind_candidate({**base, "missing_facts": ["no year column"]}, role="B")
    assert compare(mf_a, mf_b, GroundingFacts()).action == "abstain"

    unk_op = bind_candidate({
        **base,
        "filters": [{"column": {"table": "events", "column": "dt"}, "operator": "regex_magic", "value": "^202"}],
    }, role="A")
    assert any("unrepresentable_filter_op" in u for u in unk_op.ir.unresolved)
    assert compare(unk_op, bind_candidate(base, role="B"), GroundingFacts()).action == "clarify"

    # Positive offset without order MUST be marked unresolved rather than dropped into mode='all'
    off_no_ord = bind_candidate({**base, "offset": 5, "order_by": []}, role="A")
    assert off_no_ord.ir.selection.mode == "unresolved"
    assert any("unresolved_offset_without_order" in u for u in off_no_ord.ir.unresolved)


def test_q1_full_population_overrides_reader_inferred_cap_symmetrically():
    base = {
        "entity": "products",
        "group_by": [{"table": "products", "column": "product_id"}],
        "measures": [{"name": "total_sales", "aggregate": "SUM", "column": {"table": "sales", "column": "amount"}}],
        "order_by": ["total_sales DESC"],
    }
    a = bind_candidate({**base, "limit": None}, role="A")
    b = bind_candidate({**base, "limit": 1, "tie_policy": "deterministic_one"}, role="B")
    facts = GroundingFacts(request_full_population=True, has_partition_selection=False)

    res_ab = compare(a, b, facts)
    res_ba = compare(b, a, facts)
    assert res_ab.action == "resolve" and res_ba.action == "resolve"
    assert res_ab.merged_ir.selection.mode == "all"
    assert v4_semantic_hash(res_ab.merged_ir) == v4_semantic_hash(res_ba.merged_ir)

    # Explicit limit=0 MUST remain exact_n(0), never stripped!
    z = bind_candidate({**base, "limit": 0}, role="B")
    assert compare(a, z, facts).action == "clarify"


def test_f2_inactive_ties_ignored_when_peer_unique_or_unbounded():
    base = {
        "entity": "orders",
        "group_by": [{"table": "orders", "column": "customer_id"}],
        "measures": [{"name": "rev", "aggregate": "SUM", "column": {"table": "orders", "column": "total"}}],
        "order_by": ["rev DESC"],
        "limit": 5,
    }
    a = bind_candidate({**base, "tie_policy": "exact_limit"}, role="A")
    b = bind_candidate({**base, "tie_policy": "all_ties"}, role="B")

    assert compare(a, b, GroundingFacts(peer_key_unique=False)).action == "clarify"
    res = compare(a, b, GroundingFacts(peer_key_unique=True))
    assert res.action == "resolve"
    assert any(r["id"] == "selection.inactive_ties.v1" for r in res.rules)


def test_q5_literal_canonicalization_requires_explicit_mapping_or_collation():
    base = {"entity": "people", "measures": [{"name": "n", "aggregate": "COUNT"}]}
    a = bind_candidate({**base, "filters": [{"column": {"table": "people", "column": "gender"}, "operator": "=", "value": "Female"}]}, role="A")
    b = bind_candidate({**base, "filters": [{"column": {"table": "people", "column": "gender"}, "operator": "=", "value": "F"}]}, role="B")

    assert compare(a, b, GroundingFacts()).action == "clarify"
    facts = GroundingFacts(approved_value_mappings={"people.gender": {"female": "F", "f": "F"}})
    res = compare(a, b, facts)
    assert res.action == "resolve"
    assert any(r["id"] == "filter.bound_value.v1" for r in res.rules)


def test_g1_order_sequence_distinct_alias_and_verified_sql_outer_order():
    # P0-4a: alias n = COUNT_DISTINCT(events.id) MUST reject non-distinct COUNT(events.id)
    measures = [{"name": "n", "aggregate": "COUNT_DISTINCT", "column": {"table": "events", "column": "id"}}]
    wrong_step = {"order_by": [{"table": "events", "column": "id", "function": "COUNT", "distinct": False, "direction": "DESC"}]}
    assert verify_order_sequence_against_contract(["n DESC"], wrong_step, measures=measures)

    right_step = {"order_by": [{"table": "events", "column": "id", "function": "COUNT", "distinct": True, "direction": "DESC"}]}
    assert verify_order_sequence_against_contract(["n DESC"], right_step, measures=measures) == []

    # Valid SQL alias ORDER BY passes; non-distinct alias or missing/CTE-only ORDER BY fails!
    assert verify_sql_order_sequence(
        ["n DESC"],
        "SELECT COUNT(DISTINCT events.id) AS n FROM events ORDER BY n DESC",
        measures=measures,
    ) == []
    assert verify_sql_order_sequence(
        ["n DESC"],
        "SELECT COUNT(events.id) AS n FROM events ORDER BY n DESC",
        measures=measures,
    )
    assert verify_sql_order_sequence(
        ["events.id DESC"],
        "WITH cte AS (SELECT id FROM events ORDER BY id DESC) SELECT id FROM cte",
    )

    # P0-4b: verified_read_sql special step with NO outer ORDER BY must fail verify_plan_against_contract!
    c_ord = build_read_contract({"entity": "events", "order_by": ["events.id DESC"]}, target_db="demo")
    bad_vsql = {"kind": "sql", "target_entity": "events", "verified_read_sql": "SELECT id FROM events"}
    assert verify_plan_against_contract(c_ord, [bad_vsql])
    good_vsql = {"kind": "sql", "target_entity": "events", "verified_read_sql": "SELECT id FROM events ORDER BY id DESC"}
    assert verify_plan_against_contract(c_ord, [good_vsql]) == []

    # verify_sql_against_contract also enforces outer ORDER BY
    schema = {"events": {"kind": "table", "columns": [{"name": "id", "type": "INTEGER"}]}}
    bad_expr = [sqlglot.parse_one("SELECT id FROM events", read="sqlite")]
    assert verify_sql_against_contract(c_ord, bad_expr, schema, step={"kind": "sql", "target_entity": "events"})
    good_expr = [sqlglot.parse_one("SELECT id FROM events ORDER BY id DESC", read="sqlite")]
    assert verify_sql_against_contract(c_ord, good_expr, schema, step={"kind": "sql", "target_entity": "events"}) == []


def test_reconcile_shadow_mode_parity_and_enforce_honesty(monkeypatch, caplog):
    schema = {
        "events": {
            "kind": "table",
            "columns": [
                {"name": "grp", "type": "INTEGER", "pk": 1},
                {"name": "id", "type": "INTEGER"},
            ],
        }
    }
    reader = {
        "entity": "events",
        "restated_request": "Count events per group",
        "tables_needed": ["events"],
        "group_by": [{"table": "events", "column": "grp"}],
        "measures": [{"name": "n", "aggregate": "COUNT", "column": {"table": "events", "column": "id"}}],
        "filters": [],
        "having": [],
        "order_by": [],
        "limit": None,
        "offset": None,
        "tie_policy": "exact_limit",
        "inclusion_policy": "matched_only",
        "confidence": "high",
        "missing_facts": [],
        "unknowns": [],
        "assumptions": [],
        "requires_planning": False,
    }
    state = {
        "user_request": "Count events per group",
        "intent": "data_question",
        "backend": "sqlite",
        "schema": schema,
        "live_schema": schema,
        "interp_a": reader,
        "interp_b": reader,
    }

    monkeypatch.setenv("QUARRY_READ_TRACE", "off")
    monkeypatch.setenv("QUARRY_INTENT_MODE", "legacy")
    out_legacy = reconcile_node(state)

    monkeypatch.setenv("QUARRY_INTENT_MODE", "shadow")
    caplog.set_level(logging.INFO)
    out_shadow = reconcile_node(state)
    assert out_shadow["spec"] == out_legacy["spec"]
    assert out_shadow["read_contract"] == out_legacy["read_contract"]
    assert any("intent_v4_shadow" in rec.message for rec in caplog.records)

    # Unpromoted 'enforce' MUST honestly report enforce_available=False and effective_mode='legacy'
    monkeypatch.setenv("QUARRY_INTENT_MODE", "enforce")
    st = intent_mode_status()
    assert st["requested_mode"] == "enforce"
    assert st["effective_mode"] == "legacy"
    assert st["enforce_available"] is False
    assert st["shadow_active"] is True


def test_pr3_rank_tie_peer_key_uniqueness_and_order_alias_collision(monkeypatch, caplog):
    import sqlite3
    from agent.nodes.reconcile import _is_peer_order_unique

    # PK grp grouped by grp, ordered by SUM total DESC (witness totals 10, 9, 9) -> NOT unique!
    schema = {
        "events": {
            "kind": "table",
            "columns": [
                {"name": "grp", "type": "INTEGER", "pk": 1},
                {"name": "val", "type": "INTEGER"},
            ],
        }
    }
    base = {
        "entity": "events",
        "restated_request": "top 2 grp by total",
        "tables_needed": ["events"],
        "group_by": [{"table": "events", "column": "grp"}],
        "measures": [{"name": "total", "aggregate": "SUM", "column": {"table": "events", "column": "val"}}],
        "filters": [],
        "having": [],
        "order_by": ["total DESC"],
        "limit": 2,
        "offset": None,
        "inclusion_policy": "matched_only",
        "confidence": "high",
        "missing_facts": [],
        "unknowns": [],
        "assumptions": [],
        "requires_planning": False,
    }
    spec_exact = {**base, "tie_policy": "exact_limit"}
    spec_ties = {**base, "tie_policy": "all_ties"}
    assert _is_peer_order_unique(spec_exact, spec_ties, "events", {"events": {"grp"}}) is False
    # Secondary PK display key MUST NOT make peer order unique!
    assert _is_peer_order_unique({**spec_exact, "order_by": ["total DESC", "grp ASC"]}, {**spec_ties, "order_by": ["total DESC", "grp ASC"]}, "events", {"events": {"grp"}}) is False
    # Primary peer-order key equal to complete single-col PK IS unique!
    assert _is_peer_order_unique({**spec_exact, "order_by": ["grp DESC"]}, {**spec_ties, "order_by": ["grp DESC"]}, "events", {"events": {"grp"}}) is True
    # Composite PK only partially covered by order_by[0] -> NOT unique!
    assert _is_peer_order_unique({**spec_exact, "order_by": ["grp DESC"]}, {**spec_ties, "order_by": ["grp DESC"]}, "events", {"events": {"grp", "val"}}) is False

    # Verify both reader orders in reconcile_node shadow mode report clarify (NEVER selection.inactive_ties.v1!)
    monkeypatch.setenv("QUARRY_INTENT_MODE", "shadow")
    monkeypatch.setenv("QUARRY_READ_TRACE", "off")
    for ra, rb in ((spec_exact, spec_ties), (spec_ties, spec_exact)):
        caplog.clear()
        caplog.set_level(logging.INFO)
        reconcile_node({
            "user_request": "top 2 grp by total",
            "intent": "data_question",
            "backend": "sqlite",
            "target_db": None,
            "schema": schema,
            "live_schema": schema,
            "interp_a": ra,
            "interp_b": rb,
        })
        logs = [r.message for r in caplog.records if "intent_v4_shadow" in r.message]
        assert logs and '"new_action": "clarify"' in logs[-1]
        assert "selection.inactive_ties.v1" not in logs[-1]

    # PR 3 alias-collision order lineage check (paired positive & negative on both validators!)
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE events(grp INT, id INT, n INT)")
    conn.executemany("INSERT INTO events VALUES (?,?,?)", [(1, 1, 0), (1, 2, 0), (2, 3, 9)])
    q_good = "SELECT grp, events.n AS label, COUNT(DISTINCT events.id) AS n FROM events GROUP BY grp, events.n ORDER BY n DESC"
    q_bad = "SELECT grp, events.n AS label, COUNT(DISTINCT events.id) AS n FROM events GROUP BY grp, events.n ORDER BY events.n DESC"
    assert conn.execute(q_good).fetchall() == [(1, 0, 2), (2, 9, 1)]
    assert conn.execute(q_bad).fetchall() == [(2, 9, 1), (1, 0, 2)]
    conn.close()

    ms = [{"name": "n", "aggregate": "COUNT_DISTINCT", "column": {"table": "events", "column": "id"}}]
    assert verify_sql_order_sequence(["n DESC"], q_good, measures=ms) == []
    assert verify_sql_order_sequence(["n DESC"], q_bad, measures=ms)

    c_ord = build_read_contract({"entity": "events", "measures": ms, "order_by": ["n DESC"]}, target_db="demo")
    sch = {"events": {"kind": "table", "columns": [{"name": "grp", "type": "INT"}, {"name": "id", "type": "INT"}, {"name": "n", "type": "INT"}]}}
    assert verify_sql_against_contract(c_ord, [sqlglot.parse_one(q_good, read="sqlite")], sch, step={"kind": "sql", "target_entity": "events"}) == []
    assert verify_sql_against_contract(c_ord, [sqlglot.parse_one(q_bad, read="sqlite")], sch, step={"kind": "sql", "target_entity": "events"})
