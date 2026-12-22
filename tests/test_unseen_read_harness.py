"""Offline and in-process FastAPI checks for the 10-slot unseen-schema benchmark harness."""

from __future__ import annotations

import sqlite3
from decimal import Decimal
from unittest.mock import patch
from urllib.error import URLError

import evals.unseen_read as ur
from evals.unseen_read import (
    UnseenCase,
    classify_candidate_turn,
    generate_unseen_suite,
    manifest_hash,
    prepare_fixture_workspace,
    run_candidate_suite,
    run_oracle_self_check,
    score_rows,
    verify_fixture_identity,
)


def test_unseen_read_oracle_only_never_reports_candidate_accuracy(monkeypatch):
    monkeypatch.setattr(ur, "score_rows", lambda *a, **kw: False)
    for seed in (7, 42, 99):
        report = run_oracle_self_check(seed=seed)
        assert report["mode"] == "oracle_only"
        assert report["references_executed"] == 10
        assert report["errors"] == []
        assert "exact" not in report
        assert "silent_wrong" not in report
        assert "cases_total" not in report


def test_setup_urlerror_counts_zero_posts_zero_accepted_and_fails():
    def _boom(*args, **kwargs):
        raise URLError("connection refused")

    report = run_candidate_suite(
        base_url="http://127.0.0.1:1",
        database="missing_db",
        seed=42,
        request_fn=_boom,
        run_kind="scripted",
    )
    assert report["ok"] is False
    assert report["mode"] == "candidate_scripted"
    assert report["scheduled_cases"] == 10
    assert report["attempted_turn_posts"] == 0
    assert report["accepted_submissions"] == 0
    assert report["completed_turns"] == 0
    assert report["scored_results"] == 0
    assert report["setup_failures"] == 10


def test_prepare_and_verify_fixture_identity_detects_tampering(tmp_path):
    prep = prepare_fixture_workspace(tmp_path, database="unseen_demo", seed=42)
    assert prep["mode"] == "prepare_only"
    conn, meta, cases = generate_unseen_suite(seed=42)
    try:
        ok_check = verify_fixture_identity(tmp_path, "unseen_demo", conn)
        assert ok_check["ok"] is True
        # Mutate a row in the seeded file — verify_fixture_identity MUST catch it!
        tbl = meta["names"]["zone"]
        c2 = sqlite3.connect(prep["db_path"])
        c2.execute(f'DELETE FROM "{tbl}" WHERE 1=1')
        c2.commit()
        c2.close()
        bad_check = verify_fixture_identity(tmp_path, "unseen_demo", conn)
        assert bad_check["ok"] is False and any("data_mismatch" in e for e in bad_check["errors"])
        assert manifest_hash(meta, cases) == prep["manifest_sha256"]
    finally:
        conn.close()


def test_score_rows_strict_typing_duplicates_nulls_and_order():
    assert score_rows([(1, "a"), (2, "b")], [(2, "b"), (1, "a")], ordered=False) is True
    assert score_rows([(1, "a"), (2, "b")], [(2, "b"), (1, "a")], ordered=True) is False
    assert score_rows([(1, "a"), (1, "a")], [(1, "a")], ordered=False) is False
    assert score_rows([(1, None)], [(1, None)], ordered=True) is True
    assert score_rows([(1, None)], [(1, "")], ordered=True) is False
    assert score_rows([(True,)], [(1,)], ordered=True) is False
    assert score_rows([(False,)], [(0,)], ordered=True) is False
    assert score_rows([(Decimal("1.00001"),)], [(Decimal("1.00002"),)], ordered=True) is False
    assert score_rows([(Decimal("1.00001"),)], [(Decimal("1.00001"),)], ordered=True) is True
    assert score_rows([(1.0000001,)], [(1.0000002,)], ordered=True, tol=1e-6) is True
    assert score_rows([(1.00001,)], [(1.00002,)], ordered=True, tol=1e-6) is False


def test_classify_candidate_turn_real_result_sets_and_negative_controls():
    case = UnseenCase(
        case_id="c1",
        slot=1,
        question="Count items",
        reference_sql="SELECT 1",
        ordered=True,
        expected_columns=("cnt", "label"),
        expected_engine="sqlite",
    )

    def _run(**overrides):
        grid = {
            "name": "Result 1",
            "columns": ["cnt", "label"],
            "rows": [[2, "a"], [2, "b"]],
            "truncated": False,
            "row_count": 2,
            "execution_status": "ok",
            "engine": "sqlite",
        }
        grid.update(overrides.pop("grid", {}))
        base = {
            "session_id": "s1",
            "status": "done",
            "execution_status": "done",
            "resolved_source": "real_db",
            "backend": "sqlite",
            "truncated": False,
            "result_sets": [grid],
        }
        base.update(overrides)
        return base

    # Good control
    assert classify_candidate_turn(case, [(2, "a"), (2, "b")], _run(), expected_source="real_db", expected_session_id="s1")[0] == "exact"
    # Wrong source even with matching rows!
    assert classify_candidate_turn(case, [(2, "a"), (2, "b")], _run(resolved_source="other_db"), expected_source="real_db")[0] == "technical_failure"
    # Wrong grid engine (duckdb) even when backend='sqlite'!
    assert classify_candidate_turn(case, [(2, "a"), (2, "b")], _run(grid={"engine": "duckdb"}), expected_source="real_db")[0] == "technical_failure"
    # Missing grid engine (NEVER substitute backend='sqlite'!)
    assert classify_candidate_turn(case, [(2, "a"), (2, "b")], _run(grid={"engine": None}), expected_source="real_db")[0] == "technical_failure"
    # Session ID mismatch & stale turn
    assert classify_candidate_turn(case, [(2, "a"), (2, "b")], _run(session_id="wrong"), expected_session_id="s1")[0] == "technical_failure"
    assert classify_candidate_turn(case, [(2, "a"), (2, "b")], _run(stale_turn=True))[0] == "technical_failure"
    # Extra result set / truncated / wrong columns on empty result
    assert classify_candidate_turn(case, [(2, "a"), (2, "b")], _run(result_sets=[_run()["result_sets"][0], _run()["result_sets"][0]]))[0] == "partial"
    assert classify_candidate_turn(case, [(2, "a"), (2, "b")], _run(grid={"truncated": True, "execution_status": "truncated_preview"}))[0] == "partial"
    assert classify_candidate_turn(case, [], _run(grid={"columns": ["only_one"], "rows": [], "row_count": 0, "execution_status": "zero_row_success"}))[0] == "silent_wrong"
    # Unexpected approval interrupt vs spurious clarify vs false abstain vs timeout
    assert classify_candidate_turn(case, [(2, "a")], {"status": "pending", "pending": {"type": "confirm"}})[0] == "unexpected_interrupt"
    assert classify_candidate_turn(case, [(2, "a")], {"status": "pending", "pending": {"type": "clarify"}})[0] == "spurious_clarify"
    assert classify_candidate_turn(case, [(2, "a")], {"status": "failed", "execution_status": "cannot_answer"})[0] == "false_abstain"
    assert classify_candidate_turn(case, [(2, "a")], {"status": "timeout", "stop_reason": "budget_deadline"})[0] == "technical_failure"
    # Wrong count / dropped duplicate / reversed order
    assert classify_candidate_turn(case, [(2, "a"), (2, "b")], _run(grid={"rows": [[3, "a"], [2, "b"]]}))[0] == "silent_wrong"
    assert classify_candidate_turn(case, [(2, "a"), (2, "b")], _run(grid={"rows": [[2, "b"], [2, "a"]]}))[0] == "silent_wrong"


def test_run_candidate_suite_end_to_end_in_process_fastapi_and_scripted_graph(tmp_path, monkeypatch):
    """Full HTTP transport -> real seeded SQLite DB -> scripted LangGraph -> real build_run_record -> scorer."""
    from fastapi.testclient import TestClient
    from agent.schemas import IntentResult, SqlResult
    from agent.spec_schemas import ColumnRef, Filter, Interpretation, Measure, TaskSpec
    from web.api import create_app

    prep = prepare_fixture_workspace(tmp_path, database="unseen_demo", seed=42)
    conn, meta, cases = generate_unseen_suite(seed=42)
    try:
        names = meta["names"]
        child, amt = names["child"], names["amount"]
        good_case = cases[0]  # U01: COUNT(*) where amt IS NULL -> 1 row [(1,)]

        class ScriptedModel:
            def __init__(self, responses):
                self.responses = list(responses)

            def invoke(self, *args, **kwargs):
                return self.responses.pop(0)

            def with_structured_output(self, schema, **kwargs):
                return self

        spec = TaskSpec(
            entity=child,
            restated_request=good_case.question,
            tables_needed=[child],
            group_by=[],
            measures=[Measure(name="cnt", aggregate="COUNT", column=ColumnRef(table=child, column="*"))],
            filters=[Filter(column=ColumnRef(table=child, column=amt), operator="is_null", value="NULL", origin="user_words")],
            having=[],
            order_by=[],
            limit=None,
            offset=None,
            tie_policy="exact_limit",
            inclusion_policy="matched_only",
            confidence="high",
            missing_facts=[],
            unknowns=[],
            assumptions=[],
            requires_planning=False,
        )

        # Case 1: full valid HTTP turn executes real SQLite file and scores exact!
        monkeypatch.setenv("QUARRY_PERSIST_SESSIONS", "0")
        monkeypatch.setenv("QUARRY_READ_TRACE", "off")
        monkeypatch.setenv("QUARRY_INTENT_MODE", "legacy")
        model_ok = ScriptedModel([
            IntentResult(intent="data_question"),
            Interpretation(reader="A", spec=spec),
            Interpretation(reader="B", spec=spec),
            SqlResult(statements=[f'SELECT COUNT(*) AS cnt FROM "{child}" WHERE "{amt}" IS NULL']),
        ])
        with patch("config.WORKSPACE_DIR", tmp_path), patch("config.NEW_FLOW", True):
            app = create_app(llm=model_ok)
            with TestClient(app, base_url="http://127.0.0.1") as client:
                def req_fn(method, path, payload, headers, timeout):
                    resp = client.request(method, path, json=payload, headers=headers or {})
                    return resp.status_code, resp.json()

                rep_ok = run_candidate_suite(
                    database="unseen_demo",
                    seed=42,
                    expected_engine="sqlite",
                    verify_workspace_dir=tmp_path,
                    request_fn=req_fn,
                    run_kind="scripted",
                    cases_override=[good_case],
                )
        assert rep_ok["mode"] == "candidate_scripted"
        assert rep_ok["ok"] is True, rep_ok
        assert rep_ok["accepted_submissions"] == 1
        assert rep_ok["completed_turns"] == 1
        assert rep_ok["scored_results"] == 1
        assert rep_ok["observed_engines"] == ["sqlite"]
        assert rep_ok["counts"]["exact"] == 1
        assert rep_ok["fixture_verification"]["ok"] is True

        # Negative probe: forcing score_rows=False MUST flip exact -> silent_wrong and ok -> False!
        model_neg = ScriptedModel([
            IntentResult(intent="data_question"),
            Interpretation(reader="A", spec=spec),
            Interpretation(reader="B", spec=spec),
            SqlResult(statements=[f'SELECT COUNT(*) AS cnt FROM "{child}" WHERE "{amt}" IS NULL']),
        ])
        with patch("config.WORKSPACE_DIR", tmp_path), patch("config.NEW_FLOW", True), patch.object(ur, "score_rows", lambda *a, **kw: False):
            app2 = create_app(llm=model_neg)
            with TestClient(app2, base_url="http://127.0.0.1") as client2:
                def req_fn2(method, path, payload, headers, timeout):
                    resp = client2.request(method, path, json=payload, headers=headers or {})
                    return resp.status_code, resp.json()

                rep_neg = run_candidate_suite(
                    database="unseen_demo",
                    seed=42,
                    expected_engine="sqlite",
                    verify_workspace_dir=tmp_path,
                    request_fn=req_fn2,
                    run_kind="scripted",
                    cases_override=[good_case],
                )
        assert rep_neg["ok"] is False
        assert rep_neg["counts"]["silent_wrong"] == 1
    finally:
        conn.close()


def test_cli_requires_explicit_mode():
    try:
        rc = ur.main([])
    except SystemExit as exc:
        assert exc.code != 0
    else:
        assert rc != 0
