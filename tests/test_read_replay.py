"""Phase 0 replay infrastructure and derived-source fanout containment regression tests."""

from __future__ import annotations

import sqlite3
from contextlib import closing

import duckdb
import pytest
from sqlglot import parse_one

from agent.evidence import verify_sql_evidence
from agent.nodes.static_check import static_check
from agent.state import new_turn_state
from agent.telemetry import ensure_telemetry, init_telemetry, record_boundary_event
from evals.read_replay import (
    ReplayOutcome,
    check_sql_evidence_matrix,
    classify_replay_outcome,
    diff_replay_outcomes,
)


def _relation(keys: tuple[str, ...], extra: tuple[str, ...] = (), links: tuple[tuple[str, str], ...] = ()) -> dict:
    return {
        "kind": "table",
        "columns": [{"name": k, "type": "INTEGER", "pk": k in keys} for k in (*keys, *extra)],
        "foreign_keys": [{"from": k, "to": "id", "table": t} for k, t in links],
    }


def _reproducer_fixture():
    schema = {
        "labs": _relation(("id",)),
        "samples": _relation(("id",), ("score",)),
        "events": _relation(("lab_id", "sample_id", "trial"), links=(("lab_id", "labs"), ("sample_id", "samples"))),
    }
    step = {
        "kind": "sql",
        "target_entity": "labs",
        "aggregates": [{"table": "samples", "column": "score", "function": "AVG"}],
        "group_by": [{"table": "labs", "column": "id"}],
    }
    state = {"intent": "data_question", "user_request": "Show average sample score per lab.", "plan": [step], "step_index": 0}
    return schema, state


def test_wrapped_cte_cannot_hide_bridge_fanout_on_sqlite_or_duckdb():
    schema, state = _reproducer_fixture()
    setup = [
        "CREATE TABLE labs(id INTEGER PRIMARY KEY)",
        "CREATE TABLE samples(id INTEGER PRIMARY KEY, score INTEGER)",
        "CREATE TABLE events(lab_id INTEGER REFERENCES labs(id), sample_id INTEGER REFERENCES samples(id), trial INTEGER, PRIMARY KEY(lab_id, sample_id, trial))",
        "INSERT INTO labs VALUES (1)",
        "INSERT INTO samples VALUES (1, 2), (2, 8)",
        "INSERT INTO events VALUES (1, 1, 1), (1, 1, 2), (1, 2, 1)",
    ]
    base_tail = """SELECT l.id, AVG(s.score) AS mean_score
        FROM labs l JOIN {source} e ON l.id = e.lab_id
        JOIN samples s ON s.id = e.sample_id GROUP BY l.id"""

    cases = {
        "flat": base_tail.format(source="events"),
        "wrapped_star": "WITH x AS (SELECT * FROM events) " + base_tail.format(source="x"),
        "wrapped_distinct_star": "WITH x AS (SELECT DISTINCT * FROM events) " + base_tail.format(source="x"),
        "wrapped_nested": "WITH a AS (SELECT * FROM events), b AS (SELECT lab_id, sample_id FROM a) " + base_tail.format(source="b"),
        "wrapped_alias_no_distinct": "WITH x AS (SELECT lab_id AS lid, sample_id AS sid FROM events) "
        + "SELECT l.id, AVG(s.score) AS mean_score FROM labs l JOIN x e ON l.id = e.lid JOIN samples s ON s.id = e.sid GROUP BY l.id",
        "joined_in_cte": "WITH j AS (SELECT l.id AS lab_id, s.score AS score FROM labs l JOIN events e ON l.id = e.lab_id JOIN samples s ON s.id = e.sample_id) "
        + "SELECT lab_id, AVG(score) AS mean_score FROM j GROUP BY lab_id",
        "dedup_pairs": "WITH x AS (SELECT DISTINCT lab_id, sample_id FROM events) " + base_tail.format(source="x"),
        "dedup_pairs_renamed": "WITH x AS (SELECT DISTINCT lab_id AS lid, sample_id AS sid FROM events) "
        + "SELECT l.id, AVG(s.score) AS mean_score FROM labs l JOIN x e ON l.id = e.lid JOIN samples s ON s.id = e.sid GROUP BY l.id",
    }

    verdicts = check_sql_evidence_matrix(schema, state, cases)
    for bad in ("flat", "wrapped_star", "wrapped_distinct_star", "wrapped_nested", "wrapped_alias_no_distinct", "joined_in_cte"):
        ok, err = verdicts[bad]
        assert not ok, f"Expected fanout rejection for {bad}, got ok=True"
        assert "fanout" in (err or "").lower(), (bad, err)
    for good in ("dedup_pairs", "dedup_pairs_renamed"):
        ok, err = verdicts[good]
        assert ok, f"Expected safe pass for {good}, got {err}"

    for engine in (sqlite3, duckdb):
        con = engine.connect(":memory:")
        try:
            for stmt in setup:
                con.execute(stmt)
            assert con.execute(cases["wrapped_star"]).fetchall() == [(1, 4.0)]
            assert con.execute(cases["dedup_pairs"]).fetchall() == [(1, 5.0)]
        finally:
            con.close()


def test_union_all_cannot_bypass_bridge_fanout():
    schema, state = _reproducer_fixture()
    sql = (
        "WITH x AS (SELECT lab_id, sample_id FROM events UNION ALL SELECT lab_id, sample_id FROM events) "
        "SELECT l.id, AVG(s.score) FROM labs l JOIN x e ON l.id = e.lab_id "
        "JOIN samples s ON s.id = e.sample_id GROUP BY l.id"
    )
    ok, err = verify_sql_evidence([parse_one(sql, read="sqlite")], schema, state)
    assert not ok
    assert "fanout" in (err or "").lower()


def test_boundary_events_telemetry_and_replay_diff():
    schema, state = _reproducer_fixture()
    tel = init_telemetry(30.0)
    st = new_turn_state("Show average sample score per lab.", "labdb")
    st.update(
        intent="data_question",
        schema=schema,
        live_schema=schema,
        telemetry=tel,
        model_route="groq",
        plan=[{**state["plan"][0], "id": 1}],
        current_sql=["WITH x AS (SELECT * FROM events) SELECT l.id, AVG(s.score) FROM labs l JOIN x e ON l.id=e.lab_id JOIN samples s ON s.id=e.sample_id GROUP BY l.id"],
    )
    res = static_check(st)
    assert "fanout" in (res.get("last_error") or "").lower()
    events = ensure_telemetry(res).get("boundary_events") or []
    assert events and events[-1]["stage"] == "static_check"
    assert events[-1]["sql_phase"] == "rejected"
    assert events[-1]["evidence_code"] == "fanout_stop"
    assert events[-1]["target_entity"] == "labs"
    assert events[-1]["sql_digest"]

    assert classify_replay_outcome({"status": "failed", "execution_status": "cannot_answer"}, expected_abstain=True) == "correct_abstention"
    assert classify_replay_outcome({"status": "done", "execution_status": "cannot_answer"}, expected_abstain=False) == "false_abstention"
    assert classify_replay_outcome({"status": "done", "execution_status": "partial_success"}) == "incomplete_result"
    assert classify_replay_outcome({"status": "failed", "stop_reason": "model_error"}) == "transport_failure"
    assert classify_replay_outcome({"status": "failed", "stop_reason": "budget_deadline"}) == "budget_exhausted"
    assert classify_replay_outcome({"status": "failed", "stop_reason": "validation_error"}) == "invalid_plan"
    assert classify_replay_outcome({"status": "done", "execution_status": "done"}, expected_abstain=True) == "wrong_answer"
    assert classify_replay_outcome({"status": "done", "execution_status": "done"}, oracle_matched=False) == "wrong_answer"
    assert classify_replay_outcome({"status": "done", "execution_status": "done"}, oracle_matched=True) == "completed"

    record_boundary_event(tel, stage="respond", state=st, sql_phase="displayed", sql=["SELECT 1"], evidence_code="ok")
    a = ReplayOutcome(case_id="T1", category="completed", status="done", execution_status="done", stop_reason="completed", target_entity="directors")
    b = ReplayOutcome(case_id="T1", category="incomplete_result", status="done", execution_status="partial_success", stop_reason="execution_error", target_entity="actors")
    diffs = diff_replay_outcomes(a, b)
    assert any("target_entity" in d for d in diffs)
    assert any("category" in d for d in diffs)
