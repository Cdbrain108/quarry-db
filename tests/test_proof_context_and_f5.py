"""Tests for ProofContext, real obligation-checked prove_grouped_threshold, canonical Step compiler, and gated bridge."""

from __future__ import annotations

import sqlite3

import sqlglot

from agent.failures import detect_grouped_threshold_violation, format_violation_feedback
from agent.schemas import Step
from agent.spec_bridge import bridge_spec_to_plan, compile_grouped_threshold_select
from agent.verification.proofs import build_proof_context, prove_grouped_threshold


def test_proof_context_row_bounds_and_obligation_verification():
    global_agg = sqlglot.parse_one("SELECT COUNT(*) FROM t", read="sqlite")
    g_facts = build_proof_context(global_agg).outer_facts()
    assert g_facts is not None and g_facts.min_rows == 1 and g_facts.max_rows == 1

    having_agg = sqlglot.parse_one("SELECT COUNT(*) FROM t HAVING COUNT(*) > 5", read="sqlite")
    h_facts = build_proof_context(having_agg).outer_facts()
    assert h_facts is not None and h_facts.min_rows == 0 and h_facts.max_rows == 1

    corr = sqlglot.parse_one(
        "SELECT o.cid FROM orders o WHERE (SELECT COUNT(*) FROM orders o2 WHERE o2.cid = o.cid) >= 3",
        read="sqlite",
    )
    corr_ctx = build_proof_context(corr)
    assert corr_ctx.has_correlated_scalar_subquery() is True
    assert prove_grouped_threshold(corr_ctx).status == "disproved"

    # Shape alone WITHOUT obligations returns unknown (never certifies execution!)
    grouped = sqlglot.parse_one(
        "SELECT grp, COUNT(id) FROM events WHERE flag = 'yes' GROUP BY grp HAVING COUNT(id) >= 2",
        read="sqlite",
    )
    grp_ctx = build_proof_context(grouped)
    shape_proof = prove_grouped_threshold(grp_ctx)
    assert shape_proof.status == "unknown" and shape_proof.facts.get("shape_only") is True

    # Full obligation verification proves exact query and rejects EVERY semantic mutation!
    good_kw = {
        "required_group_count": 1,
        "expected_groups": [("events", "grp")],
        "expected_predicates": [{"table": "events", "column": "flag", "operator": "=", "value": "yes"}],
        "expected_aggregates": [{"table": "events", "column": "id", "function": "COUNT", "distinct": False}],
        "expected_having": [{"aggregate": "COUNT", "column": {"table": "events", "column": "id"}, "operator": ">=", "threshold": 2}],
    }
    assert prove_grouped_threshold(grp_ctx, **good_kw).is_proved is True

    # Wrong group key (same count!), wrong op, wrong threshold, wrong distinctness, missing WHERE filter,
    # extra unrequested WHERE filter, wrong source table, duplicate redundant predicate, OR connective, extra HAVING, dup projection
    bad_group = build_proof_context(sqlglot.parse_one("SELECT other_col, COUNT(id) FROM events WHERE flag = 'yes' GROUP BY other_col HAVING COUNT(id) >= 2", read="sqlite"))
    assert prove_grouped_threshold(bad_group, **good_kw).status == "disproved"
    bad_op = build_proof_context(sqlglot.parse_one("SELECT grp, COUNT(id) FROM events WHERE flag = 'yes' GROUP BY grp HAVING COUNT(id) > 2", read="sqlite"))
    assert prove_grouped_threshold(bad_op, **good_kw).status == "disproved"
    bad_thr = build_proof_context(sqlglot.parse_one("SELECT grp, COUNT(id) FROM events WHERE flag = 'yes' GROUP BY grp HAVING COUNT(id) >= 3", read="sqlite"))
    assert prove_grouped_threshold(bad_thr, **good_kw).status == "disproved"
    bad_dist = build_proof_context(sqlglot.parse_one("SELECT grp, COUNT(DISTINCT id) FROM events WHERE flag = 'yes' GROUP BY grp HAVING COUNT(DISTINCT id) >= 2", read="sqlite"))
    assert prove_grouped_threshold(bad_dist, **good_kw).status == "disproved"
    no_where = build_proof_context(sqlglot.parse_one("SELECT grp, COUNT(id) FROM events GROUP BY grp HAVING COUNT(id) >= 2", read="sqlite"))
    assert prove_grouped_threshold(no_where, **good_kw).status == "disproved"
    extra_where = build_proof_context(sqlglot.parse_one("SELECT grp, COUNT(id) FROM events WHERE flag = 'yes' AND id > 500 GROUP BY grp HAVING COUNT(id) >= 2", read="sqlite"))
    assert prove_grouped_threshold(extra_where, expected_source="events", **good_kw).status == "disproved"
    wrong_src = build_proof_context(sqlglot.parse_one("SELECT grp, COUNT(id) FROM other_events WHERE flag = 'yes' GROUP BY grp HAVING COUNT(id) >= 2", read="sqlite"))
    assert prove_grouped_threshold(wrong_src, expected_source="events", **good_kw).status == "disproved"
    dup_pred = build_proof_context(sqlglot.parse_one("SELECT grp, COUNT(id) FROM events WHERE flag = 'yes' AND flag = 'yes' GROUP BY grp HAVING COUNT(id) >= 2", read="sqlite"))
    assert prove_grouped_threshold(dup_pred, expected_source="events", **good_kw).status == "disproved"
    or_pred = build_proof_context(sqlglot.parse_one("SELECT grp, COUNT(id) FROM events WHERE flag = 'yes' OR id > 1 GROUP BY grp HAVING COUNT(id) >= 2", read="sqlite"))
    assert prove_grouped_threshold(or_pred, expected_source="events", **good_kw).status == "unknown"
    extra_hav = build_proof_context(sqlglot.parse_one("SELECT grp, COUNT(id) FROM events WHERE flag = 'yes' GROUP BY grp HAVING COUNT(id) >= 2 AND COUNT(id) < 10", read="sqlite"))
    assert prove_grouped_threshold(extra_hav, expected_source="events", **good_kw).status == "disproved"
    dup_proj = build_proof_context(sqlglot.parse_one("SELECT grp, grp, COUNT(id) FROM events WHERE flag = 'yes' GROUP BY grp HAVING COUNT(id) >= 2", read="sqlite"))
    assert prove_grouped_threshold(dup_proj, expected_source="events", **good_kw).status == "disproved"


def test_detect_f5_grouped_threshold_violation_and_feedback():
    state = {
        "backend": "sqlite",
        "step_index": 0,
        "read_contract": {
            "stage_id": "stage_1",
            "contract_hash": "h123",
            "group_by": [{"table": "events", "column": "user_id"}],
            "having": [{"aggregate": "COUNT", "operator": ">=", "threshold": 3}],
            "having_count": 1,
            "measures": [{"name": "n", "aggregate": "COUNT", "column": {"table": "events", "column": "event_id"}}],
            "order_by": ["n DESC"],
        },
        "plan": [{
            "kind": "sql",
            "group_by": [{"table": "events", "column": "user_id"}],
            "having": [{"aggregate": "COUNT", "operator": ">=", "threshold": 3}],
            "order_by": ["n DESC"],
        }],
        "current_sql": [
            "SELECT e.user_id FROM events e WHERE (SELECT COUNT(*) FROM events e2 WHERE e2.user_id = e.user_id) >= 3"
        ],
    }
    viol = detect_grouped_threshold_violation(state, "unproved correlated scalar")
    assert viol is not None
    assert viol["rule_id"] == "grain.group_threshold.v1"
    assert viol["repair_shape"] == "grouped_select"
    assert "HAVING" in format_violation_feedback(viol)


def test_compile_grouped_threshold_select_canonical_step_repro_and_rejections():
    schema = {
        "events": {
            "kind": "table",
            "columns": [
                {"name": "grp", "type": "INTEGER"},
                {"name": "id", "type": "INTEGER"},
                {"name": "flag", "type": "TEXT"},
            ],
        }
    }
    # Exact validated Step.model_dump() from agent.schemas.Step (P0-5 repro!)
    canonical = Step(
        id=1,
        kind="sql",
        description="Count flagged events per group with at least 2",
        target_entity="events",
        predicates=[{"table": "events", "column": "flag", "operator": "=", "value": "yes"}],
        aggregates=[{"table": "events", "column": "id", "function": "COUNT", "distinct": False}],
        group_by=[{"table": "events", "column": "grp"}],
        having=[{"aggregate": "COUNT", "column": {"table": "events", "column": "id"}, "operator": ">=", "threshold": 2}],
        order_by=[{"table": "events", "column": "id", "function": "COUNT", "distinct": False, "direction": "DESC"}],
    ).model_dump()

    sql_sqlite = compile_grouped_threshold_select(canonical, schema, dialect="sqlite")
    sql_duckdb = compile_grouped_threshold_select(canonical, schema, dialect="duckdb")
    sql_pg = compile_grouped_threshold_select(canonical, schema, dialect="postgres")
    assert sql_sqlite and sql_duckdb and sql_pg
    assert "WHERE" in sql_sqlite and "HAVING" in sql_sqlite and "GROUP BY" in sql_sqlite

    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE events(grp INTEGER, id INTEGER, flag TEXT)")
    conn.executemany("INSERT INTO events VALUES (?, ?, ?)", [(1, 1, "yes"), (1, 2, "no"), (2, 3, "yes"), (2, 4, "yes")])
    rows = conn.execute(sql_sqlite).fetchall()
    conn.close()
    assert rows == [(2, 2)]

    # Rejects legacy alternate keys, fake alias, string order_by, joins, and all_ties cleanly!
    assert compile_grouped_threshold_select({**canonical, "filters": [{"table": "events", "column": "flag", "operator": "=", "value": "yes"}]}, schema) is None
    assert compile_grouped_threshold_select({**canonical, "aggregates": [{"table": "events", "column": "id", "function": "COUNT", "alias": "n"}]}, schema) is None
    assert compile_grouped_threshold_select({**canonical, "order_by": ["grp ASC"]}, schema) is None
    assert compile_grouped_threshold_select({**canonical, "required_joins": [{"x": 1}]}, schema) is None
    assert compile_grouped_threshold_select({**canonical, "tie_policy": "all_ties"}, schema) is None
    assert compile_grouped_threshold_select({**canonical, "predicates": [{"table": "events", "column": "nope", "operator": "=", "value": 1}]}, schema) is None
    assert compile_grouped_threshold_select({**canonical, "time_range": {"column": {"table": "events", "column": "grp"}, "start": "2024-01-01", "end": "2025-01-01"}}, schema) is None


def test_bridge_spec_to_plan_gated_grouped_threshold_compilation(monkeypatch):
    schema = {
        "events": {
            "kind": "table",
            "columns": [
                {"name": "grp", "type": "INTEGER"},
                {"name": "id", "type": "INTEGER"},
                {"name": "flag", "type": "TEXT"},
            ],
        }
    }
    spec = {
        "entity": "events",
        "restated_request": "groups with at least 2 yes events",
        "tables_needed": ["events"],
        "group_by": [{"table": "events", "column": "grp"}],
        "measures": [{"name": "cnt", "aggregate": "COUNT", "column": {"table": "events", "column": "id"}}],
        "filters": [{"column": {"table": "events", "column": "flag"}, "operator": "=", "value": "yes"}],
        "having": [{"aggregate": "COUNT", "column": {"table": "events", "column": "id"}, "operator": ">=", "threshold": 2}],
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
    state = {"backend": "sqlite", "schema": schema, "live_schema": schema, "user_request": "groups with at least 2 yes events"}

    from unittest.mock import patch

    monkeypatch.setenv("QUARRY_COMPILE_GROUPED_THRESHOLD", "1")
    with patch("config.NEW_FLOW", False):
        assert bridge_spec_to_plan(spec, state) is None

    with patch("config.NEW_FLOW", True):
        monkeypatch.setenv("QUARRY_COMPILE_GROUPED_THRESHOLD", "0")
        off_out = bridge_spec_to_plan(spec, state)
        assert off_out is not None and not off_out["plan"][0].get("verified_read_sql")

        monkeypatch.setenv("QUARRY_COMPILE_GROUPED_THRESHOLD", "1")
        on_out = bridge_spec_to_plan(spec, state)
        assert on_out is not None and on_out["plan"][0].get("verified_read_sql")
        compiled_sql = on_out["plan"][0]["verified_read_sql"]

    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE events(grp INTEGER, id INTEGER, flag TEXT)")
    conn.executemany("INSERT INTO events VALUES (?, ?, ?)", [(1, 1, "yes"), (1, 2, "no"), (2, 3, "yes"), (2, 4, "yes")])
    assert conn.execute(compiled_sql).fetchall() == [(2, 2)]
    conn.close()


def test_real_graph_turn_invokes_gated_grouped_threshold_compiler_and_skips_sql_llm(tmp_path, monkeypatch):
    from unittest.mock import patch
    from langgraph.checkpoint.memory import InMemorySaver
    from agent.graph import build_graph, thread_config
    from agent.schemas import IntentResult
    from agent.spec_schemas import ColumnRef, Filter, Having, Interpretation, Measure, TaskSpec
    from agent.state import new_turn_state

    db_path = tmp_path / "grp_demo.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE events(grp INTEGER, id INTEGER, flag TEXT)")
    conn.executemany("INSERT INTO events VALUES (?, ?, ?)", [(1, 1, "yes"), (1, 2, "no"), (2, 3, "yes"), (2, 4, "yes")])
    conn.commit()
    conn.close()

    class ScriptedModel:
        def __init__(self, responses):
            self.responses = list(responses)
            self.calls = 0

        def invoke(self, *args, **kwargs):
            self.calls += 1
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
    model = ScriptedModel([
        IntentResult(intent="data_question"),
        Interpretation(reader="A", spec=spec),
        Interpretation(reader="B", spec=spec),
    ])
    monkeypatch.setenv("QUARRY_COMPILE_GROUPED_THRESHOLD", "1")
    with patch("config.WORKSPACE_DIR", tmp_path), patch("config.NEW_FLOW", True):
        out = build_graph(InMemorySaver(), model).invoke(
            new_turn_state("Which groups have at least 2 yes events?", "grp_demo"),
            thread_config("grp-compiler-e2e"),
        )
    assert out["status"] == "done", out.get("last_error") or out.get("questions")
    assert out["results"]["rows"] == [[2, 2]]
    assert model.calls == 3  # Intent + Reader A + Reader B only — SqlResult & Planner LLM skipped!
