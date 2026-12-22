"""Unseen/random-schema regression tests for Mission 5 polish fixes."""

from __future__ import annotations

from unittest.mock import patch

from sqlglot import parse_one

import config
from agent.evidence import verify_sql_evidence
from agent.nodes.planner import _unproved_product_rank, _unproved_product_rank_any
from agent.nodes.reconcile import diff_specs, reconcile_node
from agent.nodes.review_read import review_read
from agent.nodes.static_check import static_check
from agent.routing import after_read_review
from agent.schemas import ReadReview
from agent.spec_bridge import _compile_verified_ranking
from agent.state import new_turn_state


def _workshop_schema() -> dict:
    return {
        "workshops": {
            "kind": "table",
            "columns": [
                {"name": "workshop_id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "title", "type": "TEXT", "pk": 0, "not_null": True},
                {"name": "district", "type": "TEXT", "pk": 0, "not_null": True},
            ],
            "foreign_keys": [],
        },
        "tasks": {
            "kind": "table",
            "columns": [
                {"name": "task_id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "workshop_ref", "type": "INTEGER", "pk": 0, "not_null": True},
                {"name": "state", "type": "TEXT", "pk": 0, "not_null": True},
                {"name": "score", "type": "REAL", "pk": 0, "not_null": False},
                {"name": "done_on", "type": "TEXT", "pk": 0, "not_null": True},
            ],
            "foreign_keys": [{"table": "workshops", "from": "workshop_ref", "to": "workshop_id"}],
        },
    }


def _spec(**overrides) -> dict:
    base = {
        "entity": "workshops",
        "restated_request": "Summarize workshops.",
        "tables_needed": ["workshops", "tasks"],
        "filters": [],
        "time_range": None,
        "measures": [],
        "group_by": [],
        "having": [],
        "order_by": [],
        "limit": None,
        "offset": None,
        "result_distinct": None,
        "inclusion_policy": "matched_only",
        "tie_policy": "exact_limit",
        "assumptions": [],
        "unknowns": [],
        "missing_facts": [],
        "requires_planning": False,
        "confidence": "high",
    }
    base.update(overrides)
    return base


def test_derived_select_star_enforces_columns_contract_and_skips_dag_bridge() -> None:
    schema = _workshop_schema()
    st = new_turn_state(
        "Top 3 workshops with at least 2 tasks. Columns: title, avg score. Highest first.",
        "shop_db",
    )
    st["schema"] = schema
    st["live_schema"] = schema
    st["target_db"] = "shop_db"
    st["intent"] = "data_question"
    spec = _spec(
        group_by=[{"table": "workshops", "column": "workshop_id"}, {"table": "workshops", "column": "title"}],
        measures=[{"name": "avg_score", "aggregate": "AVG", "column": {"table": "tasks", "column": "score"}, "formula": ""}],
        having=[{"aggregate": "COUNT", "column": {"table": "tasks", "column": "*"}, "operator": ">=", "threshold": 2}],
        order_by=["avg_score DESC", "workshops.workshop_id ASC"],
        limit=3,
    )
    # _compile_verified_ranking must yield to planner when explicit Columns: list is requested
    assert _compile_verified_ranking(spec, {"target_entity": "workshops", "having": spec["having"]}, schema, st) is None

    # Wrapping extra workshop_id inside SELECT * FROM (...) must still be caught by explicit Columns: contract
    st["plan"] = [{"id": 1, "kind": "sql", "target_entity": "workshops", "description": "Top 3 workshops"}]
    st["current_sql"] = [
        "SELECT * FROM (SELECT w.workshop_id, w.title, AVG(t.score) AS avg_score "
        "FROM workshops w JOIN tasks t ON t.workshop_ref = w.workshop_id "
        "GROUP BY w.workshop_id, w.title HAVING COUNT(*) >= 2 ORDER BY avg_score DESC LIMIT 3)"
    ]
    with patch("agent.contracts.read.verify_sql_against_contract", return_value=[]):
        err = static_check(st).get("last_error")
    assert err and "2 requested columns" in err


def test_unbounded_multi_measure_product_report_not_rejected_as_rank() -> None:
    spec = _spec(
        entity="items",
        tables_needed=["items", "orders"],
        group_by=[{"table": "items", "column": "category"}],
        measures=[
            {"name": "april_revenue", "aggregate": "SUM", "formula": "SUM(CASE WHEN orders.d >= '2026-04-01' THEN orders.qty * items.price ELSE 0 END)"},
            {"name": "may_revenue", "aggregate": "SUM", "formula": "SUM(CASE WHEN orders.d >= '2026-05-01' THEN orders.qty * items.price ELSE 0 END)"},
        ],
        order_by=["april_revenue DESC"],
        limit=None,
    )
    step = {
        "kind": "sql",
        "target_entity": "items",
        "amount_product": [["orders", "qty"], ["items", "price"]],
        "rank_amount_product": False,
        "limit": None,
        "order_by": [],
    }
    assert not _unproved_product_rank(step, spec)
    assert not _unproved_product_rank_any(step, spec, "Columns: category, april_revenue, may_revenue. Order by april_revenue descending.")


def test_positive_semijoin_satisfies_minimum_count_one() -> None:
    schema = _workshop_schema()
    step = {
        "kind": "sql",
        "target_entity": "workshops",
        "having": [{"aggregate": "COUNT", "column": {"table": "tasks", "column": "*"}, "operator": ">=", "threshold": 1}],
        "aggregates": [],
        "group_by": [],
        "predicates": [],
        "order_by": [],
    }
    st = {
        "intent": "data_question",
        "user_request": "List workshops with at least one task in Feb and March 2026 but none in April.",
        "plan": [step],
        "step_index": 0,
    }
    sql = (
        "SELECT title FROM workshops WHERE workshop_id IN ("
        "SELECT workshop_ref FROM tasks WHERE state = 'ok' AND SUBSTR(done_on, 1, 7) = '2026-02' "
        "INTERSECT SELECT workshop_ref FROM tasks WHERE state = 'ok' AND SUBSTR(done_on, 1, 7) = '2026-03'"
        ") ORDER BY title"
    )
    ok, err = verify_sql_evidence([parse_one(sql, read="sqlite")], schema, st)
    assert ok, err


def test_explicit_for_every_show_blocks_internal_pk_projection() -> None:
    schema = _workshop_schema()
    step = {
        "kind": "sql",
        "target_entity": "workshops",
        "group_by": [{"table": "workshops", "column": "workshop_id"}, {"table": "workshops", "column": "title"}, {"table": "workshops", "column": "district"}],
        "aggregates": [{"table": "tasks", "column": "*", "function": "COUNT", "distinct": False}],
        "having": [],
        "predicates": [],
        "order_by": [],
    }
    st = {
        "intent": "data_question",
        "user_request": "For every workshop show title, district, and the number of tasks.",
        "plan": [step],
        "step_index": 0,
    }
    bad_sql = "SELECT w.workshop_id, w.title, w.district, COUNT(t.task_id) FROM workshops w LEFT JOIN tasks t ON t.workshop_ref = w.workshop_id GROUP BY w.workshop_id, w.title, w.district"
    ok_bad, err_bad = verify_sql_evidence([parse_one(bad_sql, read="sqlite")], schema, st)
    assert not ok_bad and "Keep workshops.workshop_id internal" in (err_bad or "")

    good_sql = "SELECT w.title, w.district, COUNT(t.task_id) FROM workshops w LEFT JOIN tasks t ON t.workshop_ref = w.workshop_id GROUP BY w.workshop_id, w.title, w.district"
    ok_good, err_good = verify_sql_evidence([parse_one(good_sql, read="sqlite")], schema, st)
    assert ok_good, err_good


def test_count_notnull_conditional_count_time_range_and_algorithm_unknowns_converge() -> None:
    schema = _workshop_schema()
    # 1. COUNT(not_null) + SUM(CASE WHEN filter THEN 1 ELSE 0 END) converge
    filt = {"column": {"table": "tasks", "column": "state"}, "operator": "=", "value": "ok", "origin": "user_words"}
    a = _spec(
        filters=[filt],
        group_by=[{"table": "workshops", "column": "workshop_id"}, {"table": "workshops", "column": "title"}],
        measures=[{"name": "ok_n", "aggregate": "COUNT", "column": {"table": "tasks", "column": "task_id"}, "formula": ""}],
        inclusion_policy="include_unmatched",
    )
    b_notnull = _spec(
        filters=[filt],
        group_by=[{"table": "workshops", "column": "workshop_id"}, {"table": "workshops", "column": "title"}],
        measures=[{"name": "ok_n", "aggregate": "COUNT", "column": {"table": "tasks", "column": "workshop_ref"}, "formula": ""}],
        inclusion_policy="include_unmatched",
    )
    b_cond = _spec(
        filters=[filt],
        group_by=[{"table": "workshops", "column": "workshop_id"}, {"table": "workshops", "column": "title"}],
        measures=[{"name": "ok_n", "aggregate": "SUM", "formula": "COALESCE(SUM(CASE WHEN tasks.state = 'ok' THEN 1 ELSE 0 END), 0)"}],
        inclusion_policy="include_unmatched",
    )
    assert diff_specs(a, b_notnull, schema) == []
    assert diff_specs(a, b_cond, schema) == []

    # 2. time_range end YYYY-12-31 normalizes equal to < (YYYY+1)-01-01 + implied non-null drop
    tr_a = _spec(time_range={"column": {"table": "tasks", "column": "done_on"}, "start": "2020-01-01", "end": "2023-12-31"})
    tr_b = _spec(filters=[
        {"column": {"table": "tasks", "column": "done_on"}, "operator": ">=", "value": "2020-01-01", "origin": "user_words"},
        {"column": {"table": "tasks", "column": "done_on"}, "operator": "<", "value": "2024-01-01", "origin": "user_words"},
        {"column": {"table": "tasks", "column": "done_on"}, "operator": "not_null", "value": "", "origin": "default"},
    ])
    assert diff_specs(tr_a, tr_b, schema) == []

    # 3. Synthetic calculation method / sweep line unknown suppressed
    st = new_turn_state("Peak concurrent workshops using ok tasks.", "shop_db")
    st["live_schema"] = schema
    st["target_db"] = "shop_db"
    st["interp_a"] = _spec(
        unknowns=[{"term": "Peak concurrency calculation method", "options": ["Sweep line algorithm over start/end", "Check all unique start times"]}]
    )
    st["interp_b"] = _spec()
    with patch.object(config, "NEW_FLOW", True):
        out = reconcile_node(st)
    assert not out.get("questions") and out.get("spec") is not None


def test_sole_group_key_tie_break_prior_include_unmatched_and_review_repair() -> None:
    # 1. Sole shared group key (school.age without id) resolves 1-row tie-break
    court_schema = {
        "entries": {
            "kind": "table",
            "columns": [
                {"name": "entry_id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "cohort", "type": "INTEGER", "pk": 0, "not_null": True},
                {"name": "label", "type": "TEXT", "pk": 0, "not_null": True},
            ],
            "foreign_keys": [],
        }
    }
    base = {
        "entity": "entries",
        "restated_request": "Which cohort has the most entries? Show cohort and count. One row.",
        "tables_needed": ["entries"],
        "filters": [],
        "time_range": None,
        "measures": [{"name": "entry_count", "aggregate": "COUNT", "column": {"table": "entries", "column": "*"}, "formula": ""}],
        "group_by": [{"table": "entries", "column": "cohort"}],
        "having": [],
        "limit": 1,
        "offset": None,
        "result_distinct": None,
        "inclusion_policy": "matched_only",
        "tie_policy": "exact_limit",
        "assumptions": [],
        "unknowns": [],
        "missing_facts": [],
        "requires_planning": False,
        "confidence": "high",
    }
    st = new_turn_state("Which cohort is largest? Show cohort and entry_count. One row.", "club_db")
    st["live_schema"] = court_schema
    st["target_db"] = "club_db"
    st["interp_a"] = {**base, "order_by": ["entry_count DESC", "entries.cohort ASC"]}
    st["interp_b"] = {**base, "order_by": ["entry_count DESC"]}
    with patch.object(config, "NEW_FLOW", True):
        out = reconcile_node(st)
    assert not out.get("questions") and out.get("spec") is not None

    # 2. Follow-up preserves prior_run inclusion_policy='include_unmatched'
    ws = _workshop_schema()
    st_f = new_turn_state("Now only district 'North'. Same columns and order.", "shop_db")
    st_f["intent"] = "data_question"
    st_f["live_schema"] = ws
    st_f["target_db"] = "shop_db"
    st_f["prior_run"] = {"spec": _spec(inclusion_policy="include_unmatched")}
    flt = {"column": {"table": "workshops", "column": "district"}, "operator": "=", "value": "North", "origin": "user_words"}
    m = {"name": "n", "aggregate": "COUNT", "column": {"table": "tasks", "column": "*"}, "formula": ""}
    gb = [{"table": "workshops", "column": "workshop_id"}, {"table": "workshops", "column": "title"}]
    st_f["interp_a"] = _spec(filters=[flt], measures=[m], group_by=gb, inclusion_policy="include_unmatched")
    st_f["interp_b"] = _spec(filters=[flt], measures=[m], group_by=gb, inclusion_policy="matched_only")
    with patch.object(config, "NEW_FLOW", True):
        out_f = reconcile_node(st_f)
    assert not out_f.get("questions") and out_f["spec"]["inclusion_policy"] == "include_unmatched"

    # 3. review_read with prior_run routes omitted-context complaint to repair instead of immediate abstain
    class _StubModel:
        def with_structured_output(self, *_a, **_kw):
            return self

        def invoke(self, _msgs):
            return ReadReview(
                findings=[{"index": 1, "outcome": "supported", "detail": "ok", "sql_fragment": "FROM workshops"}],
                missing_request_detail="Need exact tie-break from prior turn",
            )

    st_rev = new_turn_state("Drill into #1 workshop.", "shop_db")
    st_rev.update(
        schema=ws,
        prior_run={"question": "Rank workshops", "database": "shop_db", "validated_sql": ["SELECT workshop_id FROM workshops"]},
        current_sql=["SELECT title FROM workshops"],
        plan=[{"kind": "sql", "description": "Read", "read_requirements": [
            {"quote": "workshops", "rule": "Read workshops", "columns": [{"table": "workshops", "column": "title"}]}
        ]}],
    )
    rev_upd = review_read(st_rev, _StubModel())
    assert after_read_review({**st_rev, **rev_upd}) == "generate_sql"


def test_negative_antijoin_eligibility_count_distinct_and_ordinal_rank_fallback() -> None:
    schema = _workshop_schema()
    schema["workshops"]["columns"].append({"name": "zone", "type": "TEXT", "pk": 0, "not_null": True})
    schema["tasks"]["columns"].append({"name": "tool_id", "type": "INTEGER", "pk": 0, "not_null": True})
    schema["tasks"]["columns"].append({"name": "units", "type": "INTEGER", "pk": 0, "not_null": True})

    # 1. Anti-join NOT EXISTS satisfies planner COUNT(table.*) = 0 without forcing GROUP BY HAVING COUNT(*) = 0
    step_zero = {
        "kind": "sql",
        "target_entity": "workshops",
        "having": [{"aggregate": "COUNT", "column": {"table": "tasks", "column": "*"}, "operator": "=", "threshold": 0}],
        "aggregates": [],
        "group_by": [],
        "predicates": [{"table": "tasks", "column": "state", "operator": "=", "value": "ok"}],
        "order_by": [],
    }
    st_zero = {
        "intent": "data_question",
        "user_request": "Which workshop titles have no tasks with state = 'ok'?",
        "plan": [step_zero],
        "step_index": 0,
    }
    ok_ne, err_ne = verify_sql_evidence(
        [parse_one("SELECT title FROM workshops w WHERE NOT EXISTS (SELECT 1 FROM tasks t WHERE t.workshop_ref = w.workshop_id AND t.state = 'ok')", read="sqlite")],
        schema, st_zero,
    )
    assert ok_ne, err_ne
    ok_bad, _ = verify_sql_evidence([parse_one("SELECT title FROM workshops", read="sqlite")], schema, st_zero)
    assert not ok_bad

    # 2. Eligibility-only COUNT(DISTINCT ...) in having+aggregates without other scalar metric does not require projecting COUNT(DISTINCT)
    step_elig = {
        "kind": "sql",
        "target_entity": "workshops",
        "aggregates": [{"table": "tasks", "column": "tool_id", "function": "COUNT", "distinct": True}],
        "having": [{"aggregate": "COUNT_DISTINCT", "column": {"table": "tasks", "column": "tool_id"}, "operator": ">=", "threshold": 2}],
        "group_by": [{"table": "workshops", "column": "workshop_id"}, {"table": "workshops", "column": "title"}],
        "predicates": [],
        "order_by": [],
    }
    st_elig = {
        "intent": "data_question",
        "user_request": "Which workshop titles used more than one distinct tool_id? Return only title.",
        "plan": [step_elig],
        "step_index": 0,
    }
    ok_el, err_el = verify_sql_evidence(
        [parse_one("SELECT DISTINCT w.title FROM workshops w JOIN tasks t ON t.workshop_ref = w.workshop_id GROUP BY w.workshop_id, w.title HAVING COUNT(DISTINCT t.tool_id) >= 2", read="sqlite")],
        schema, st_elig,
    )
    assert ok_el, err_el

    # 3. Ordinal second-largest group_by split defers to planner instead of clarifying
    st_ord = new_turn_state("Within each zone, return task_id at the second-largest distinct units.", "shop_db")
    st_ord["live_schema"] = schema
    st_ord["intent"] = "data_question"
    st_ord["interp_a"] = _spec(group_by=[{"table": "workshops", "column": "zone"}])
    st_ord["interp_b"] = _spec(group_by=[{"table": "workshops", "column": "zone"}, {"table": "tasks", "column": "task_id"}])
    with patch.object(config, "NEW_FLOW", True):
        out_ord = reconcile_node(st_ord)
    assert out_ord == {"spec": None}


def test_pkless_grouped_key_tiebreak_and_product_rank_fallback() -> None:
    from agent.nodes.planner import _bind_demo_revenue

    # 1. FK-less / PK-less schema with grouped <entity>_id column resolves tie-break without clarifying
    pkless = {
        "films": {
            "kind": "table",
            "columns": [
                {"name": "film_id", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "title", "type": "TEXT", "pk": 0, "not_null": False},
            ],
            "foreign_keys": [],
        },
        "scores": {
            "kind": "table",
            "columns": [
                {"name": "film_id", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "val", "type": "INTEGER", "pk": 0, "not_null": False},
            ],
            "foreign_keys": [],
        },
    }
    st = new_turn_state("Find the top 5 films by count of val = 5. Return film_id, title, and count.", "cine")
    st["live_schema"] = pkless
    st["intent"] = "data_question"
    base = _spec(
        entity="films",
        tables_needed=["films", "scores"],
        group_by=[{"table": "films", "column": "film_id"}, {"table": "films", "column": "title"}],
        measures=[{"name": "cnt", "aggregate": "COUNT", "column": {"table": "scores", "column": "*"}, "formula": ""}],
        filters=[{"column": {"table": "scores", "column": "val"}, "operator": "=", "value": "5", "origin": "user_words"}],
        limit=5,
    )
    st["interp_a"] = {**base, "order_by": ["cnt DESC"]}
    st["interp_b"] = {**base, "order_by": ["cnt DESC", "films.film_id ASC"]}
    with patch.object(config, "NEW_FLOW", True):
        out = reconcile_node(st)
    assert not out.get("questions") and out.get("spec") is not None

    # 2. _bind_demo_revenue with is_ranked=None falls back to _HIGHEST_SPEND regex
    step = {"kind": "sql", "aggregates": [], "order_by": []}
    join_info = {"entity_table": "clients", "entity_column": "id", "fact_table": "orders", "fact_column": "client_id", "source": "declared_fk"}
    _bind_demo_revenue(step, "Which client spent the most money in total?", pkless, join_info, (("orders", "qty"), ("items", "price")), is_ranked=None)
    assert step["rank_amount_product"] is True


