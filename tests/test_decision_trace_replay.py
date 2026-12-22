"""Tests for versioned decision traces, real graph->store->CLI replay round trips, and side-effect isolation."""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from agent.decision_trace import (
    ShadowReconcileInputV1,
    TRACE_VERSION,
    append_event,
    build_trace_segment,
    canonical_json,
    digest_object,
    pop_private_objects,
    redact_trace_for_summary,
    validate_trace_envelope,
)
from agent.graph import build_graph, thread_config
from agent.nodes.static_check import retry_sql
from agent.schemas import IntentResult
from agent.spec_schemas import ColumnRef, Filter, Having, Interpretation, Measure, TaskSpec
from agent.state import new_turn_state
from evals.decision_replay import (
    BASELINE_EVALUATORS,
    main as replay_main,
    replay_fixture,
    validate_fixture,
)
from web.session_store import SessionConflict, SessionStore


def _make_shadow_fixture() -> dict:
    """Build a real complete private trace fixture evaluated by BASELINE_EVALUATORS['reconcile_v4_shadow']."""
    saved_input = ShadowReconcileInputV1(
        reader_a={
            "entity": "orders",
            "group_by": [{"table": "orders", "column": "customer_id"}],
            "measures": [{"name": "rev", "aggregate": "SUM", "column": {"table": "orders", "column": "amount"}}],
            "limit": None,
        },
        reader_b={
            "entity": "orders",
            "group_by": [{"table": "orders", "column": "customer_id"}],
            "measures": [{"name": "rev", "aggregate": "SUM", "column": {"table": "orders", "column": "amount"}}],
            "limit": 1,
            "tie_policy": "deterministic_one",
        },
        facts={"request_full_population": True, "has_partition_selection": False},
    ).model_dump(mode="python")
    expected_obs = BASELINE_EVALUATORS["reconcile_v4_shadow"](saved_input)
    sha, enc = digest_object(saved_input)
    return {
        "version": TRACE_VERSION,
        "turn_id": "t-cli-1",
        "segment": 0,
        "build": {"revision": "test", "ruleset": "r1", "sqlglot": "0", "flow": 1, "flags": {}},
        "capture": {"mode": "private", "complete": True, "omissions": [], "route_kind": "reconcile_shadow", "required_stages": ["reconcile_v4_shadow"]},
        "events": [
            {
                "seq": 0, "part": 0, "revision": 0, "stage_id": "stage_1", "stage": "reconcile_v4_shadow",
                "kind": "decision", "attempt": 0, "input_ref": sha,
                "observed": {
                    "action": expected_obs["action"],
                    "reason": expected_obs["reason"],
                    "rules": expected_obs["rules"],
                    "diff_paths": expected_obs["diff_paths"],
                    "contract_hash": None,
                    "output_ref": None,
                    "sql_phase": expected_obs["sql_phase"],
                    "sql_digest": None,
                },
                "elapsed_ms": 2, "remaining_ms": 1000,
            }
        ],
        "objects": {sha: enc},
        "attempts": [],
        "outcome": {
            "action": "done", "stop_reason": "completed", "execution_status": "done",
            "actual_model_requests": 0, "active_ms": 2, "wall_ms": 5,
        },
    }


def test_canonical_json_tags_types_and_rejects_nan():
    raw = canonical_json({
        "b": Decimal("12.50"),
        "a": date(2025, 1, 2),
        "c": datetime(2025, 1, 2, 3, 4, tzinfo=timezone.utc),
    })
    assert '"a":{"$date":"2025-01-02"}' in raw
    assert '"b":{"$decimal":"12.50"}' in raw
    assert '"c":{"$datetime":"2025-01-02T03:04:00+00:00"}' in raw
    with pytest.raises(ValueError):
        canonical_json({"bad": float("nan")})
    with pytest.raises(ValueError):
        canonical_json({"bad": math.inf})


def test_real_graph_to_store_to_cli_replay_round_trip(tmp_path: Path, monkeypatch):
    """Real graph -> SessionStore -> saved JSON -> CLI baseline/candidate replay with ZERO manual edits."""
    db_path = tmp_path / "grp_demo.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE events(grp INTEGER, id INTEGER, flag TEXT)")
    conn.executemany("INSERT INTO events VALUES (?, ?, ?)", [(1, 1, "yes"), (1, 2, "no"), (2, 3, "yes"), (2, 4, "yes")])
    conn.commit()
    conn.close()

    class ScriptedModel:
        def __init__(self, responses):
            self.responses = list(responses)

        def invoke(self, *args, **kwargs):
            return self.responses.pop(0)

        def with_structured_output(self, schema, **kwargs):
            return self

    spec = TaskSpec(
        entity="events",
        restated_request="groups with at least 2 yes events",
        tables_needed=["events"],
        group_by=[ColumnRef(table="events", column="grp")],
        measures=[Measure(name="cnt", aggregate="COUNT", column=ColumnRef(table="events", column="id"))],
        filters=[Filter(column=ColumnRef(table="events", column="flag"), operator="=", value="yes", origin="user_words")],
        having=[Having(aggregate="COUNT", column=ColumnRef(table="events", column="id"), operator=">=", threshold=2)],
        order_by=[], limit=None, offset=None, tie_policy="exact_limit", inclusion_policy="matched_only",
        confidence="high", missing_facts=[], unknowns=[], assumptions=[], requires_planning=False,
    )

    store = SessionStore(tmp_path / "sessions.sqlite")
    sess = SimpleNamespace(
        session_id="s-rt", thread_id="th-rt", owner_id="alice", allowed_dbs=None, title="t",
        backend="sqlite", active_db="grp_demo", selected_context={}, messages=[], graph_messages=[],
        pending=None, inbox=None, busy=False, last_turn_id=None, last_run=None, last_failed_run=None,
        run_history=[], confirmed_definitions=[], timings={}, counters={},
        stop_reason=None, turn_counter=0, catalog_revision=0, updated_at=1.0, store_revision=0,
    )

    for imode, expected_stages in (
        ("legacy", ["reconcile", "plan_check", "sql_proof"]),
        ("shadow", ["reconcile", "reconcile_v4_shadow", "plan_check", "sql_proof"]),
    ):
        monkeypatch.setenv("QUARRY_READ_TRACE", "private")
        monkeypatch.setenv("QUARRY_INTENT_MODE", imode)
        monkeypatch.setenv("QUARRY_COMPILE_GROUPED_THRESHOLD", "1")
        with patch("config.WORKSPACE_DIR", tmp_path), patch("config.NEW_FLOW", True):
            model = ScriptedModel([
                IntentResult(intent="data_question"),
                Interpretation(reader="A", spec=spec),
                Interpretation(reader="B", spec=spec),
            ])
            out = build_graph(InMemorySaver(), model).invoke(
                new_turn_state("Which groups have at least 2 yes events?", "grp_demo"),
                thread_config(f"rt-{imode}"),
            )
            assert out["status"] == "done" and out["results"]["rows"] == [[2, 2]]
            trace = build_trace_segment(out, mode="private", consume_sink=True)
            assert trace["capture"]["complete"] is True, trace["capture"]
            # Telemetry 'intent' MUST precede decision 'reconcile' chronologically!
            all_stages = [e["stage"] for e in trace["events"]]
            assert all_stages.index("intent") < all_stages.index("reconcile")
            # Persist through real SessionStore savepoint and reload verbatim
            assert store.save(sess, decision_trace=trace) == "saved"
            loaded = store.get_decision_trace("s-rt", "alice", trace["turn_id"], segment=0)[0]
            fix_path = tmp_path / f"trace_{imode}.json"
            fix_path.write_text(json.dumps(loaded), encoding="utf-8")
            assert replay_main([str(fix_path), "--mode", "baseline"]) == 0
            rep = replay_fixture(loaded, mode="baseline")
            assert rep["ok"] is True and rep["status"] == "matched"
            assert rep["evaluated_stages"] == expected_stages
            assert rep["skipped_telemetry"] >= 1
            # Browser redaction MUST remove private objects, refs, and sql_digest
            redacted = redact_trace_for_summary(loaded)
            assert redacted["objects"] == {}
            assert all(ev["input_ref"] is None and ev["observed"]["sql_digest"] is None for ev in redacted["events"])

            if imode == "shadow":
                # Mutate one decision input + recompute valid digest -> CLI MUST detect first divergence!
                tampered = json.loads(json.dumps(loaded))
                sh_ev = next(e for e in tampered["events"] if e["stage"] == "reconcile_v4_shadow")
                old_ref = sh_ev["input_ref"]
                alt_inp = dict(tampered["objects"][old_ref])
                alt_inp["reader_b"] = {**alt_inp["reader_b"], "limit": 99}
                new_sha, new_enc = digest_object(alt_inp)
                tampered["objects"][new_sha] = new_enc
                sh_ev["input_ref"] = new_sha
                t_path = tmp_path / "tampered_shadow.json"
                t_path.write_text(json.dumps(tampered), encoding="utf-8")
                assert replay_main([str(t_path), "--mode", "baseline"]) != 0
                div = replay_fixture(tampered, mode="baseline")
                assert div["first_divergence"]["stage"] == "reconcile_v4_shadow"


def test_static_check_retry_emits_replayable_sql_proof_rejection(monkeypatch):
    monkeypatch.setenv("QUARRY_READ_TRACE", "private")
    pop_private_objects("t-rej-1")
    schema = {"events": {"kind": "table", "columns": [{"name": "id", "type": "INTEGER"}]}}
    state = {
        "trace_turn_id": "t-rej-1",
        "backend": "sqlite",
        "attempts": 0,
        "step_index": 0,
        "plan": [{"kind": "sql", "target_entity": "events", "description": "list"}],
        "read_contract": {"entity": "events", "order_by": ["events.id DESC"], "contract_hash": "c1", "stage_id": "stage_1"},
        "schema": schema,
        "live_schema": schema,
        "current_sql": ["SELECT id FROM events"],
    }
    upd = retry_sql(state, "Contract obligation lost: missing ORDER BY")
    trace = build_trace_segment({**state, **upd}, mode="private", consume_sink=True)
    assert trace["capture"]["complete"] is True
    rep = replay_fixture(trace, mode="baseline")
    assert rep["ok"] is True and rep["evaluated_stages"] == ["sql_proof"]


def test_trace_modes_write_approval_vs_clarify_and_partial_diagnostic(monkeypatch):
    state = {
        "trace_turn_id": "t-mode-test",
        "subrequest_index": 0,
        "contract_revision": 0,
        "attempts": 0,
        "read_contract": {"stage_id": "stage_1", "contract_hash": "abc"},
        "telemetry": {"boundary_events": [{"stage": "intent", "part": 0, "attempt": 0, "elapsed_ms": 0}]},
    }
    monkeypatch.setenv("QUARRY_READ_TRACE", "off")
    assert append_event(state, "reconcile", action="clarify") == {}
    assert build_trace_segment(state, mode="off") is None

    monkeypatch.setenv("QUARRY_READ_TRACE", "summary")
    upd = append_event(state, "reconcile", action="clarify", sql=["SELECT secret FROM tbl"])
    confirm_seg = build_trace_segment({**state, **upd}, mode="summary", pending=True, pending_kind="confirm", active_ms=10, wall_ms=500)
    assert confirm_seg["outcome"]["action"] == "validated"
    assert confirm_seg["outcome"]["stop_reason"] == "awaiting_approval"
    assert confirm_seg["capture"]["complete"] is False

    # Partial diagnostic NEVER certifies ok=True!
    empty_priv = build_trace_segment({"trace_turn_id": "t-empty"}, mode="private")
    diag = replay_fixture(empty_priv, mode="baseline", partial_diagnostic=True)
    assert diag["ok"] is False and diag["status"] == "partial_diagnostic"


def test_decision_replay_cli_without_test_lambdas(tmp_path: Path):
    good = _make_shadow_fixture()
    good_file = tmp_path / "good.json"
    good_file.write_text(json.dumps(good), encoding="utf-8")

    assert replay_main([str(good_file), "--mode", "baseline"]) == 0
    val = validate_fixture(good)
    assert val["ok"] is True and val["status"] == "validated_only"
    assert replay_main([str(good_file), "--validate-only"]) == 0

    mutated = json.loads(json.dumps(good))
    mutated["events"][0]["observed"]["action"] = "clarify"
    mut_file = tmp_path / "mutated.json"
    mut_file.write_text(json.dumps(mutated), encoding="utf-8")
    assert replay_main([str(mut_file), "--mode", "baseline"]) != 0

    bad_obj = json.loads(json.dumps(good))
    bad_obj["objects"] = {k: {"tampered": True} for k in bad_obj["objects"]}
    bo_file = tmp_path / "bad_obj.json"
    bo_file.write_text(json.dumps(bad_obj), encoding="utf-8")
    assert replay_main([str(bo_file), "--mode", "baseline"]) != 0

    unk_fix = json.loads(json.dumps(good))
    unk_fix["events"][0]["stage"] = "unknown_stage_xyz"
    uk_file = tmp_path / "unknown.json"
    uk_file.write_text(json.dumps(unk_fix), encoding="utf-8")
    assert replay_main([str(uk_file), "--mode", "baseline"]) != 0

    # Missing required facts field inside evaluator MUST fail (never default silently!)
    miss_facts = json.loads(json.dumps(good))
    old_sha = miss_facts["events"][0]["input_ref"]
    stripped = {k: v for k, v in miss_facts["objects"][old_sha].items() if k != "facts"}
    ns, ne = digest_object(stripped)
    miss_facts["objects"] = {ns: ne}
    miss_facts["events"][0]["input_ref"] = ns
    mf_file = tmp_path / "missing_facts.json"
    mf_file.write_text(json.dumps(miss_facts), encoding="utf-8")
    assert replay_main([str(mf_file), "--mode", "baseline"]) != 0


def test_session_store_savepoint_atomicity_isolation_and_cascade(tmp_path: Path):
    store = SessionStore(tmp_path / "sessions.sqlite")
    sess_a = SimpleNamespace(
        session_id="s1", thread_id="th1", owner_id="alice", allowed_dbs=None, title="t",
        backend="sqlite", active_db=None, selected_context={}, messages=[], graph_messages=[],
        pending=None, inbox=None, busy=False, last_turn_id=None, last_run=None, last_failed_run=None,
        run_history=[], confirmed_definitions=[], timings={}, counters={},
        stop_reason=None, turn_counter=0, catalog_revision=0, updated_at=1.0, store_revision=0,
    )
    trace = _make_shadow_fixture()
    assert store.save(sess_a, decision_trace=trace) == "saved"
    assert store.save_decision_trace("s1", "alice", trace) == "duplicate"

    stale = SimpleNamespace(**{**sess_a.__dict__, "store_revision": 99})
    with pytest.raises(SessionConflict):
        store.save(stale, decision_trace={**trace, "segment": 1})
    assert store.get_decision_trace("s1", "alice", "t-cli-1", segment=1) == []

    assert store.get_decision_trace("s1", "bob", "t-cli-1") == []
    assert store.clear_decision_traces("s1", "bob") == 0
    with pytest.raises(SessionConflict):
        store.delete("s1", revision=sess_a.store_revision, owner_id="bob")
    assert len(store.get_decision_trace("s1", "alice", "t-cli-1")) == 1

    store.delete("s1", revision=sess_a.store_revision, owner_id="alice")
    assert store.get_decision_trace("s1", "alice", "t-cli-1") == []
