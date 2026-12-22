"""Exact reproduction & regression suite from docs/ANTIGRAVITY_ROUTER_CORRECTNESS_PROMPT.md."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver

import config
from agent.graph import build_graph, pending_interrupt, thread_config
from agent.state import new_turn_state
from agent.verification.inspection import verify_inspection_sql


def _seed_demo_db(workspace_dir: Path) -> Path:
    db_path = workspace_dir / "demo.db"
    with closing(sqlite3.connect(db_path)) as conn:
        conn.executescript(
            """
            DROP TABLE IF EXISTS tasks;
            DROP TABLE IF EXISTS teams;
            DROP TABLE IF EXISTS rooms;
            DROP TABLE IF EXISTS chairs;
            CREATE TABLE teams(id INTEGER PRIMARY KEY, code INTEGER);
            CREATE TABLE tasks(id INTEGER PRIMARY KEY, team_id INTEGER REFERENCES teams(id), flag TEXT);
            INSERT INTO teams VALUES(1,10),(2,20),(3,30);
            INSERT INTO tasks VALUES(11,1,'yes'),(12,1,'no'),(13,NULL,'yes');
            CREATE TABLE rooms(room_no INTEGER PRIMARY KEY);
            CREATE TABLE chairs(chair_no INTEGER PRIMARY KEY);
            """
        )
        conn.commit()
    return db_path


class _RejectModel:
    """Fails immediately if any unexpected LLM call happens on deterministic zero-call routes."""

    def __init__(self):
        self.calls = []

    def with_structured_output(self, schema, **_kwargs):
        self.calls.append(schema.__name__)
        raise AssertionError(f"Unexpected LLM call on deterministic route: {schema.__name__}")

    def invoke(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        raise AssertionError(f"Unexpected LLM call on deterministic route: {args[:1]}")


def _run_graph_turn(
    question: str,
    *,
    monkeypatch,
    new_flow: str,
    front_door: str = "on",
    caps: str = "metadata,join_profile,grain_example",
    selected_context: dict | None = None,
    selected_tables: list[str] | None = None,
    llm=None,
):
    monkeypatch.setattr(config, "NEW_FLOW", new_flow == "1")
    monkeypatch.setenv("QUARRY_NEW_FLOW", new_flow)
    monkeypatch.setenv("QUARRY_FRONT_DOOR", front_door)
    monkeypatch.setenv("QUARRY_INSPECTION_CAPS", caps)
    graph = build_graph(InMemorySaver(), llm=llm if llm is not None else _RejectModel())
    cfg = thread_config("t-correctness")
    state = new_turn_state(
        question,
        "demo",
        "sqlite",
        selected_tables=selected_tables,
        selected_context=selected_context,
        auto_discover=True,
    )
    out = graph.invoke(state, cfg)
    snap = graph.get_state(cfg)
    return out, pending_interrupt(snap)


@pytest.mark.parametrize("new_flow", ["1", "0"])
@pytest.mark.parametrize(
    ("join_expr", "expected_rows"),
    [
        ("LEFT JOIN tasks", 4),
        ("LEFT OUTER JOIN tasks", 4),
        ("RIGHT OUTER JOIN tasks", 3),
        ("CROSS JOIN tasks", 9),
    ],
)
def test_supported_unfiltered_declared_fk_join_counts_exact(monkeypatch, new_flow, join_expr, expected_rows):
    _seed_demo_db(config.WORKSPACE_DIR)
    llm = _RejectModel()
    out, pending = _run_graph_turn(
        f"How many rows will teams {join_expr} return?",
        monkeypatch=monkeypatch,
        new_flow=new_flow,
        llm=llm,
    )
    assert pending is None
    assert out.get("status") == "done", out.get("last_error")
    assert f"**{expected_rows} rows**" in (out.get("final_message") or ""), out.get("final_message")
    # Must pass through shared execution layer with guardian report & data_statements == 1!
    assert out.get("guardian_report") is not None
    assert out.get("telemetry", {}).get("counters", {}).get("data_statements") == 1
    assert not llm.calls


@pytest.mark.parametrize("new_flow", ["1", "0"])
@pytest.mark.parametrize(
    "question",
    [
        "How many rows will teams INNER JOIN tasks ON teams.id = tasks.id return?",
        "How many rows will teams INNER JOIN tasks WHERE tasks.flag = 'yes' return?",
        "Show me the teams.code and tasks.flag columns from teams INNER JOIN tasks.",
    ],
)
def test_unsupported_clauses_hand_off_intact_to_protected_flow(monkeypatch, new_flow, question):
    """Explicit ON, WHERE, or column projection must NOT be swallowed by zero-LLM join_profile."""
    _seed_demo_db(config.WORKSPACE_DIR)
    # _RejectModel will raise AssertionError when the request properly hands off to LLM intent/planning.
    # That proves the router did NOT silently swallow the request and emit a wrong zero-call answer!
    with pytest.raises(AssertionError, match="Unexpected LLM call"):
        _run_graph_turn(question, monkeypatch=monkeypatch, new_flow=new_flow, llm=_RejectModel())


@pytest.mark.parametrize("new_flow", ["1", "0"])
def test_table_scope_prevents_querying_excluded_table(monkeypatch, new_flow):
    _seed_demo_db(config.WORKSPACE_DIR)
    out, pending = _run_graph_turn(
        "How many rows will teams LEFT JOIN tasks return?",
        monkeypatch=monkeypatch,
        new_flow=new_flow,
        selected_context={"demo": ["teams"]},
        selected_tables=["teams"],
        llm=_RejectModel(),
    )
    # Must NOT execute against excluded `tasks` or return a completed count of 4!
    assert pending is not None or out.get("status") != "done" or "**4 rows**" not in (out.get("final_message") or "")
    assert out.get("telemetry", {}).get("counters", {}).get("data_statements", 0) == 0


@pytest.mark.parametrize("new_flow", ["1", "0"])
def test_no_join_key_requires_real_clarification_and_zero_statements(monkeypatch, new_flow):
    _seed_demo_db(config.WORKSPACE_DIR)
    out, pending = _run_graph_turn(
        "How many rows will rooms INNER JOIN chairs return?",
        monkeypatch=monkeypatch,
        new_flow=new_flow,
        llm=_RejectModel(),
    )
    assert pending is not None and pending.get("type") == "clarify"
    assert out.get("telemetry", {}).get("counters", {}).get("data_statements", 0) == 0


def test_inspection_verifier_rejects_mutated_sql_and_keys():
    schema = {
        "teams": {"kind": "table", "columns": [{"name": "id", "type": "INTEGER", "pk": 1}], "foreign_keys": []},
        "tasks": {"kind": "table", "columns": [{"name": "id", "type": "INTEGER", "pk": 1}, {"name": "team_id", "type": "INTEGER"}], "foreign_keys": []},
    }
    # Wrong join key (tasks.id instead of tasks.team_id) must be rejected when bound key_pairs are supplied!
    bad_key_sql = (
        'WITH "__q_lf" AS (SELECT "id" AS "__q_k0", COUNT(*) AS "__q_nl" FROM "teams" GROUP BY "id"), '
        '"__q_rf" AS (SELECT "id" AS "__q_k0", COUNT(*) AS "__q_nr" FROM "tasks" GROUP BY "id") '
        'SELECT 0 AS tag, COALESCE(SUM("__q_nl"), 0) AS a, COUNT(CASE WHEN NOT "__q_k0" IS NULL THEN 1 END) AS b, '
        'COALESCE(SUM(CASE WHEN NOT "__q_k0" IS NULL THEN 0 ELSE "__q_nl" END), 0) AS c FROM "__q_lf" '
        'UNION ALL SELECT 1, COALESCE(SUM("__q_nr"), 0), COUNT(CASE WHEN NOT "__q_k0" IS NULL THEN 1 END), '
        'COALESCE(SUM(CASE WHEN NOT "__q_k0" IS NULL THEN 0 ELSE "__q_nr" END), 0) FROM "__q_rf" '
        'UNION ALL SELECT 2, "__q_lf"."__q_nl", "__q_rf"."__q_nr", COUNT(*) '
        'FROM "__q_lf" INNER JOIN "__q_rf" ON "__q_lf"."__q_k0" = "__q_rf"."__q_k0" '
        'GROUP BY "__q_lf"."__q_nl", "__q_rf"."__q_nr" LIMIT 129'
    )
    ok, err = verify_inspection_sql(
        bad_key_sql,
        schema,
        expected_tables=("teams", "tasks"),
        job_kind="join_profile",
        key_pairs=[("id", "team_id")],
    )
    assert not ok and err


def test_front_door_off_and_shadow_leave_execution_unchanged(monkeypatch):
    """When off or shadow, the router never dispatches inspect_relation or plan_inspection."""
    _seed_demo_db(config.WORKSPACE_DIR)
    for mode in ("off", "shadow"):
        with pytest.raises(AssertionError, match="Unexpected LLM call"):
            _run_graph_turn(
                "How many rows will teams LEFT JOIN tasks return?",
                monkeypatch=monkeypatch,
                new_flow="1",
                front_door=mode,
                llm=_RejectModel(),
            )


@pytest.mark.parametrize(
    "sql_mutation, expected_tables, key_pairs, kind",
    [
        # Altered tag (0, 1, 9 instead of 0, 1, 2)
        (
            'WITH "__q_lf" AS (SELECT "id" AS "__q_k0", COUNT(*) AS "__q_nl" FROM "teams" GROUP BY "id"), '
            '"__q_rf" AS (SELECT "team_id" AS "__q_k0", COUNT(*) AS "__q_nr" FROM "tasks" GROUP BY "team_id") '
            'SELECT 0, COALESCE(SUM("__q_nl"), 0), COUNT(CASE WHEN NOT "__q_k0" IS NULL THEN 1 END), 0 FROM "__q_lf" '
            'UNION ALL SELECT 1, COALESCE(SUM("__q_nr"), 0), COUNT(CASE WHEN NOT "__q_k0" IS NULL THEN 1 END), 0 FROM "__q_rf" '
            'UNION ALL SELECT 9, "__q_lf"."__q_nl", "__q_rf"."__q_nr", COUNT(*) FROM "__q_lf" INNER JOIN "__q_rf" ON "__q_lf"."__q_k0" = "__q_rf"."__q_k0" GROUP BY "__q_lf"."__q_nl", "__q_rf"."__q_nr"',
            ("teams", "tasks"),
            [("id", "team_id")],
            "join_profile",
        ),
        # Extra WHERE filter inside CTE
        (
            'WITH "__q_lf" AS (SELECT "id" AS "__q_k0", COUNT(*) AS "__q_nl" FROM "teams" WHERE "code" > 10 GROUP BY "id"), '
            '"__q_rf" AS (SELECT "team_id" AS "__q_k0", COUNT(*) AS "__q_nr" FROM "tasks" GROUP BY "team_id") '
            'SELECT 0, COALESCE(SUM("__q_nl"), 0), COUNT(CASE WHEN NOT "__q_k0" IS NULL THEN 1 END), 0 FROM "__q_lf" '
            'UNION ALL SELECT 1, COALESCE(SUM("__q_nr"), 0), COUNT(CASE WHEN NOT "__q_k0" IS NULL THEN 1 END), 0 FROM "__q_rf" '
            'UNION ALL SELECT 2, "__q_lf"."__q_nl", "__q_rf"."__q_nr", COUNT(*) FROM "__q_lf" INNER JOIN "__q_rf" ON "__q_lf"."__q_k0" = "__q_rf"."__q_k0" GROUP BY "__q_lf"."__q_nl", "__q_rf"."__q_nr"',
            ("teams", "tasks"),
            [("id", "team_id")],
            "join_profile",
        ),
        # Cross count with wrong table orientation
        (
            'SELECT 0, COUNT(*), 0, 0 FROM "tasks" UNION ALL SELECT 1, COUNT(*), 0, 0 FROM "teams"',
            ("teams", "tasks"),
            None,
            "cross_count",
        ),
    ],
)
def test_inspection_verifier_rejects_tampered_tags_filters_and_orientation(sql_mutation, expected_tables, key_pairs, kind):
    schema = {
        "teams": {"kind": "table", "columns": [{"name": "id", "type": "INTEGER", "pk": 1}, {"name": "code", "type": "INTEGER"}], "foreign_keys": []},
        "tasks": {"kind": "table", "columns": [{"name": "id", "type": "INTEGER", "pk": 1}, {"name": "team_id", "type": "INTEGER"}, {"name": "flag", "type": "TEXT"}], "foreign_keys": []},
    }
    ok, err = verify_inspection_sql(sql_mutation, schema, expected_tables=expected_tables, job_kind=kind, key_pairs=key_pairs)
    assert not ok and err
