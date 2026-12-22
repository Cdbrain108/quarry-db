"""Unseen/random-schema tests for Mission 4 join coverage: INNER, LEFT, RIGHT, FULL, CROSS, multi-hop, self, federated."""

from __future__ import annotations

import sqlite3
from collections import deque
from pathlib import Path

import duckdb
import pytest
from langgraph.checkpoint.memory import InMemorySaver

import config
from agent.failures import FailureCode
from agent.graph import build_graph, thread_config
from agent.join_support import (
    check_schema_join_connectivity,
    detect_join_directives,
    has_sqlite_unsupported_join,
    rewrite_sqlite_sql,
    unrequested_cartesian_join_error,
)
from agent.nodes.planner import planner
from agent.nodes.sandbox_run import sandbox_run
from agent.nodes.static_check import static_check
from agent.schemas import IntentResult, PlanResult, SqlResult, Step
from agent.state import new_turn_state
from db.inspector import get_schema
from tests.conftest import v2_interp


class _SeqLLM:
    def __init__(self, responses):
        self.responses = deque(responses)

    def with_structured_output(self, schema, **_kw):
        parent = self

        class _Caller:
            def invoke(self, _msgs):
                item = parent.responses.popleft()
                assert isinstance(item, schema)
                return item

        return _Caller()


def _create_join_workspace(tmp_path: Path, monkeypatch) -> tuple[Path, Path, dict]:
    ws = tmp_path / "ws_m4"
    ws.mkdir()
    monkeypatch.setattr(config, "WORKSPACE_DIR", ws)
    p1 = ws / "clinic_core.db"
    con1 = sqlite3.connect(p1)
    con1.executescript(
        """
        CREATE TABLE networks (id INTEGER PRIMARY KEY, net_name TEXT NOT NULL);
        CREATE TABLE clinics (id INTEGER PRIMARY KEY, network_id INTEGER REFERENCES networks(id), clinic_name TEXT NOT NULL);
        CREATE TABLE doctors (
            id INTEGER PRIMARY KEY,
            clinic_id INTEGER REFERENCES clinics(id),
            mentor_id INTEGER REFERENCES doctors(id),
            doc_name TEXT NOT NULL
        );
        CREATE TABLE shifts (id INTEGER PRIMARY KEY, clinic_id INTEGER REFERENCES clinics(id), shift_code TEXT, hours REAL);
        CREATE TABLE holidays (id INTEGER PRIMARY KEY, holiday_label TEXT NOT NULL);

        INSERT INTO networks VALUES (1, 'Metro'), (2, 'Rural');
        INSERT INTO clinics VALUES (10, 1, 'NorthCare'), (20, 1, 'SouthCare'), (30, 2, 'ValleyMed');
        INSERT INTO doctors VALUES
            (100, 10, NULL, 'Dr. Rao'),
            (101, 10, 100, 'Dr. Lin'),
            (102, NULL, 100, 'Dr. Vega');
        INSERT INTO shifts VALUES
            (200, 10, 'AM', 8.0),
            (201, 10, 'PM', 6.0),
            (202, NULL, 'FLOAT', 4.0);
        INSERT INTO holidays VALUES (1, 'FoundersDay'), (2, 'WinterBreak');
        """
    )
    con1.close()

    p2 = ws / "payroll_feed.db"
    con2 = sqlite3.connect(p2)
    con2.executescript(
        """
        CREATE TABLE payouts (payout_id INTEGER PRIMARY KEY, doctor_id INTEGER, stipend_usd REAL);
        INSERT INTO payouts VALUES (1, 100, 1200.0), (2, 101, 900.0), (3, 999, 500.0);
        """
    )
    con2.close()
    return p1, p2, get_schema(p1)


@pytest.mark.parametrize(
    ("name", "entity", "question", "sql"),
    [
        (
            "inner",
            "clinics",
            "Show each clinic and its assigned doctor.",
            "SELECT c.clinic_name, d.doc_name FROM clinics c INNER JOIN doctors d ON d.clinic_id = c.id ORDER BY d.id",
        ),
        (
            "left",
            "clinics",
            "List all clinics including those with no doctors.",
            "SELECT c.clinic_name, COUNT(d.id) AS doc_cnt FROM clinics c LEFT JOIN doctors d ON d.clinic_id = c.id GROUP BY c.id, c.clinic_name ORDER BY c.id",
        ),
        (
            "right",
            "clinics",
            "List all doctors using a right join with clinics so doctors without a clinic still appear.",
            "SELECT c.clinic_name, d.doc_name FROM clinics c RIGHT JOIN doctors d ON d.clinic_id = c.id ORDER BY d.id",
        ),
        (
            "full_outer",
            "clinics",
            "Show a full outer join of clinics and shifts with shift hours.",
            "SELECT c.clinic_name, s.shift_code, COALESCE(s.hours, 0.0) AS hours FROM clinics c FULL OUTER JOIN shifts s ON s.clinic_id = c.id ORDER BY COALESCE(c.id, 999), COALESCE(s.id, 999)",
        ),
        (
            "full_grouped",
            "clinics",
            "Full outer join clinics and shifts and total shift hours per clinic.",
            "SELECT c.id, c.clinic_name, COALESCE(SUM(s.hours), 0.0) AS total_hours FROM clinics c FULL OUTER JOIN shifts s ON s.clinic_id = c.id GROUP BY c.id, c.clinic_name ORDER BY COALESCE(c.id, 999)",
        ),
        (
            "cross_explicit",
            "clinics",
            "Show every combination of clinic and holiday.",
            "SELECT c.clinic_name, h.holiday_label FROM clinics c CROSS JOIN holidays h ORDER BY c.id, h.id",
        ),
        (
            "self_join",
            "doctors",
            "Show each doctor and their mentor's name.",
            "SELECT d.doc_name, m.doc_name AS mentor_name FROM doctors d LEFT JOIN doctors m ON d.mentor_id = m.id ORDER BY d.id",
        ),
        (
            "multi_hop_3",
            "networks",
            "Total shift hours per network.",
            "SELECT n.net_name, COALESCE(SUM(s.hours), 0.0) AS total_hours FROM networks n LEFT JOIN clinics c ON c.network_id = n.id LEFT JOIN shifts s ON s.clinic_id = c.id GROUP BY n.id, n.net_name ORDER BY n.id",
        ),
    ],
)
def test_sqlite_end_to_end_joins_match_duckdb_oracle(tmp_path, monkeypatch, name, entity, question, sql) -> None:
    p1, _, schema = _create_join_workspace(tmp_path, monkeypatch)
    dcon = duckdb.connect(":memory:")
    dcon.execute(f"ATTACH '{p1}' AS src (TYPE SQLITE, READ_ONLY); USE src;")
    expected = [[cell if not isinstance(cell, str) else cell for cell in row] for row in dcon.execute(sql).fetchall()]
    dcon.close()

    model = _SeqLLM([
        IntentResult(intent="data_question"),
        *v2_interp(question),
        PlanResult(
            requested_entity=entity,
            steps=[Step(id=1, kind="sql", target_entity=entity, description=question)],
        ),
        SqlResult(statements=[sql]),
    ])
    g = build_graph(InMemorySaver(), model)
    out = g.invoke(new_turn_state(question, "clinic_core"), thread_config(f"m4-{name}"))
    assert out["execution_status"] == "done", (name, out.get("last_error"))
    # Verify actual executed SQLite statement eliminated raw RIGHT / FULL OUTER JOIN syntax
    executed = out["actual_engine_sql"][0]
    assert not has_sqlite_unsupported_join(__import__("sqlglot").parse_one(executed, read="sqlite")), (name, executed)
    # Normalize float strings cleanly against DuckDB tuples
    rows = out["results"]["rows"]
    assert len(rows) == len(expected)
    for got_r, exp_r in zip(rows, expected):
        for g_cell, e_cell in zip(got_r, exp_r):
            if e_cell is None:
                assert g_cell is None
            elif isinstance(e_cell, float):
                assert float(g_cell) == pytest.approx(e_cell)
            else:
                assert str(g_cell) == str(e_cell)


def test_unrequested_cross_join_rejected_and_missing_join_path_reported(tmp_path, monkeypatch) -> None:
    _, _, schema = _create_join_workspace(tmp_path, monkeypatch)

    # 1. Unrequested CROSS JOIN / comma-join must be rejected by static_check
    for bad_sql in [
        "SELECT c.clinic_name, h.holiday_label FROM clinics c CROSS JOIN holidays h",
        "SELECT c.clinic_name, h.holiday_label FROM clinics c, holidays h",
        "SELECT c.clinic_name, h.holiday_label FROM clinics c JOIN holidays h ON 1 = 1",
    ]:
        st = new_turn_state("Show clinics and holidays", "clinic_core")
        st["intent"] = "data_question"
        st["schema"] = schema
        st["live_schema"] = schema
        st["target_db"] = "clinic_core"
        st["current_sql"] = [bad_sql]
        st["plan"] = [{"id": 1, "kind": "sql", "target_entity": "clinics", "description": "Show clinics and holidays", "predicates": [], "aggregates": [], "group_by": []}]
        res = static_check(st)
        assert "Cartesian" in (res.get("last_error") or ""), (bad_sql, res)

    # 2. Disconnected schema tables must trigger FailureCode.MISSING_JOIN_PATH in planner without cross directive
    ok_conn, conn_err, _ = check_schema_join_connectivity(["clinics", "holidays"], schema, allow_cross=False)
    assert not ok_conn and "No join path" in (conn_err or "")

    class _DisconnectPlannerModel:
        def with_structured_output(self, schema_cls, **_kw):
            class _R:
                def invoke(self, _msgs):
                    if schema_cls is PlanResult:
                        return PlanResult(
                            requested_entity="clinics",
                            steps=[Step(id=1, kind="sql", target_entity="clinics", description="Join clinics and holidays")],
                        )
                    raise AssertionError(schema_cls)
            return _R()

    st_disc = new_turn_state("Show clinics with their holidays", "clinic_core")
    st_disc["intent"] = "data_question"
    st_disc["target_db"] = "clinic_core"
    st_disc["schema"] = schema
    st_disc["live_schema"] = schema
    st_disc["spec"] = {"restated_request": "Show clinics and holidays", "entity": "clinics", "tables_needed": ["clinics", "holidays"], "confidence": "low"}
    p_out = planner(st_disc, _DisconnectPlannerModel())
    assert p_out.get("stop_reason") == "missing_join_path"
    assert (p_out.get("failure_outcome") or {}).get("code") == FailureCode.MISSING_JOIN_PATH


def test_multi_branch_sibling_fanout_detected_and_repaired_via_ctes(tmp_path, monkeypatch) -> None:
    p1, _, schema = _create_join_workspace(tmp_path, monkeypatch)
    step = {
        "id": 1,
        "kind": "sql",
        "target_entity": "clinics",
        "expected_grain": "per_entity",
        "include_unmatched": True,
        "description": "For every clinic show number of doctors and total shift hours",
        "predicates": [],
        "aggregates": [
            {"table": "doctors", "column": "id", "function": "COUNT"},
            {"table": "shifts", "column": "hours", "function": "SUM"},
        ],
        "group_by": [{"table": "clinics", "column": "id"}],
    }
    bad_sql = (
        "SELECT c.clinic_name, COUNT(d.id) AS doc_cnt, COALESCE(SUM(s.hours), 0.0) AS shift_hours "
        "FROM clinics c LEFT JOIN doctors d ON d.clinic_id = c.id "
        "LEFT JOIN shifts s ON s.clinic_id = c.id GROUP BY c.id, c.clinic_name"
    )
    st = new_turn_state("For every clinic show number of doctors and total shift hours", "clinic_core")
    st["intent"] = "data_question"
    st["schema"] = schema
    st["live_schema"] = schema
    st["target_db"] = "clinic_core"
    st["sandbox_path"] = str(p1)
    st["read_only_direct"] = True
    st["current_sql"] = [bad_sql]
    st["plan"] = [step]
    res_bad = static_check(st)
    assert res_bad.get("last_error") and "independently to one row per" in res_bad["last_error"]
    assert not res_bad.get("stop_reason")  # Bounded repair allows retry instead of premature hard stop

    # Fixed CTE pre-aggregation per branch passes static_check and runs cleanly
    good_sql = (
        "WITH doc_agg AS (SELECT clinic_id, COUNT(id) AS doc_cnt FROM doctors GROUP BY clinic_id), "
        "shift_agg AS (SELECT clinic_id, SUM(hours) AS shift_hours FROM shifts GROUP BY clinic_id) "
        "SELECT c.clinic_name, COALESCE(da.doc_cnt, 0) AS doc_cnt, COALESCE(sa.shift_hours, 0.0) AS shift_hours "
        "FROM clinics c LEFT JOIN doc_agg da ON da.clinic_id = c.id "
        "LEFT JOIN shift_agg sa ON sa.clinic_id = c.id ORDER BY c.id"
    )
    st["attempts"] = res_bad["attempts"]
    st["current_sql"] = [good_sql]
    res_ok = static_check(st)
    assert res_ok.get("last_error") is None
    sb_out = sandbox_run({**st, **res_ok})
    assert [[r[0], r[1], float(r[2])] for r in sb_out["read_preview"]["rows"]] == [
        ["NorthCare", 2, 14.0],
        ["SouthCare", 0, 0.0],
        ["ValleyMed", 0, 0.0],
    ]


def test_federated_cross_db_full_outer_join_preserves_native_duckdb(tmp_path, monkeypatch) -> None:
    p1, p2, s1 = _create_join_workspace(tmp_path, monkeypatch)
    s2 = get_schema(p2)
    fed_schema = {
        **{f"clinic_core.{t}": m for t, m in s1.items()},
        **{f"payroll_feed.{t}": m for t, m in s2.items()},
    }
    fed_sql = (
        "SELECT d.doc_name, p.stipend_usd "
        "FROM clinic_core.doctors d FULL OUTER JOIN payroll_feed.payouts p ON p.doctor_id = d.id "
        "ORDER BY COALESCE(d.id, 999), COALESCE(p.payout_id, 999)"
    )
    st = new_turn_state("Full outer join doctors across clinic_core and payouts in payroll_feed", "clinic_core")
    st["intent"] = "data_question"
    st["federated_dbs"] = ["clinic_core", "payroll_feed"]
    st["federated_schema"] = fed_schema
    st["schema"] = fed_schema
    st["current_sql"] = [fed_sql]
    st["plan"] = [{"id": 1, "kind": "sql", "description": "Cross-DB full outer join", "predicates": [], "aggregates": [], "group_by": []}]
    sc = static_check(st)
    assert sc.get("last_error") is None
    sb = sandbox_run({**st, **sc})
    assert "FULL OUTER JOIN" in sb["actual_engine_sql"][0].upper()
    assert len(sb["read_preview"]["rows"]) == 4
