"""Unseen/random-schema regression tests for Mission 1 (1a-1e)."""

from __future__ import annotations

from agent.contracts.gaps import assess_missing_gap, is_spurious_gap_complaint
from agent.evidence import verify_sql_evidence
from agent.failures import FailureCode, classify_failure
from agent.nodes.reconcile import diff_specs, reconcile_deterministic, reconcile_node
from agent.nodes.static_check import static_check
from agent.state import new_turn_state


def _widget_schema() -> dict:
    return {
        "plants": {
            "kind": "table",
            "columns": [
                {"name": "plant_id", "type": "INTEGER", "pk": True, "notnull": True},
                {"name": "plant_code", "type": "TEXT", "pk": False, "notnull": True},
                {"name": "sector", "type": "TEXT", "pk": False, "notnull": True},
            ],
            "foreign_keys": [],
        },
        "runs": {
            "kind": "table",
            "columns": [
                {"name": "run_id", "type": "INTEGER", "pk": True, "notnull": True},
                {"name": "plant_id", "type": "INTEGER", "pk": False, "notnull": True},
                {"name": "unit_count", "type": "INTEGER", "pk": False, "notnull": False},
                {"name": "unit_rate", "type": "REAL", "pk": False, "notnull": False},
                {"name": "status", "type": "TEXT", "pk": False, "notnull": True},
                {"name": "logged_at", "type": "TEXT", "pk": False, "notnull": True},
                {"name": "opened_tick", "type": "INTEGER", "pk": False, "notnull": True},
                {"name": "closed_tick", "type": "INTEGER", "pk": False, "notnull": True},
            ],
            "foreign_keys": [
                {"table": "plants", "from": "plant_id", "to": "plant_id"},
            ],
        },
    }


def _random_spec(**overrides) -> dict:
    base = {
        "entity": "plants",
        "restated_request": "Summarize qualifying plants.",
        "tables_needed": ["plants"],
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


def test_1a_failure_outcome_and_rejected_sql_preserved() -> None:
    schema = _widget_schema()
    st = new_turn_state("List all plants.", "plant_ops")
    st["schema"] = schema
    st["target_db"] = "plant_ops"
    st["intent"] = "data_question"
    st["plan"] = [{"id": 1, "kind": "sql", "description": "List plants."}]
    st["current_sql"] = ["SELECT plant_id FROM plants; SELECT plant_code FROM plants;"]

    res = static_check(st)
    assert res["last_error"]
    assert res["rejected_sql"] == ["SELECT plant_id FROM plants; SELECT plant_code FROM plants;"]
    fo = res["failure_outcome"]
    assert fo["code"] == FailureCode.SPEC_MULTI_STATEMENT
    assert fo["stage"] == "static_check"
    assert fo["last_sql"] == ["SELECT plant_id FROM plants; SELECT plant_code FROM plants;"]
    assert fo["repairable"] is True


def test_1b_bounded_retry_does_not_abort_after_first_evidence_repair() -> None:
    schema = _widget_schema()
    st = new_turn_state("List plant_code sorted ascending.", "plant_ops")
    st["schema"] = schema
    st["target_db"] = "plant_ops"
    st["intent"] = "data_question"
    step = {"id": 1, "kind": "sql", "target_entity": "plants", "description": "List plants"}
    st["plan"] = [step]
    st["evidence_ledger"] = [
        {"source": "branch_repair", "phase": "dispatched", "finding": "Prior finding", "binding": step}
    ]
    st["attempts"] = 1
    st["last_error"] = "Prior finding"
    st["current_sql"] = ["SELECT nonexistent_col FROM plants"]

    res = static_check(st)
    assert res.get("status") != "failed"
    assert res["attempts"] == 2
    assert res["rejected_sql"] == ["SELECT nonexistent_col FROM plants"]
    assert res["failure_outcome"]["repairable"] is True


def test_1b_cte_hidden_multiplicity_fanout_rejected() -> None:
    schema = _widget_schema()
    st = new_turn_state(
        "Which plants had more ok runs than other plants in the same sector?",
        "plant_ops",
    )
    st["schema"] = schema
    st["target_db"] = "plant_ops"
    st["intent"] = "data_question"
    st["plan"] = [{"id": 1, "kind": "sql", "target_entity": "plants", "description": "Compare plants within sector"}]
    bad_sql = (
        "WITH plant_runs AS ("
        "  SELECT p.plant_id, p.plant_code, p.sector, COUNT(r.run_id) AS ok_cnt "
        "  FROM plants p LEFT JOIN runs r ON r.plant_id = p.plant_id AND r.status = 'ok' "
        "  GROUP BY p.plant_id, p.plant_code, p.sector"
        "), sector_totals AS ("
        "  SELECT sector, COUNT(*) AS plant_n, SUM(ok_cnt) AS sec_total FROM plant_runs GROUP BY sector"
        "), sector_peers AS ("
        "  SELECT st.sector, (st.sec_total - pr.ok_cnt) * 1.0 / (st.plant_n - 1) AS peer_avg "
        "  FROM sector_totals st JOIN plant_runs pr ON pr.sector = st.sector"
        ") "
        "SELECT pr.plant_code, pr.ok_cnt FROM plant_runs pr "
        "JOIN sector_peers sp ON sp.sector = pr.sector WHERE pr.ok_cnt > sp.peer_avg"
    )
    st["current_sql"] = [bad_sql]
    res = static_check(st)
    assert "fanout" in res["last_error"].lower()
    assert res["failure_outcome"]["code"] == FailureCode.FANOUT_RISK
    assert res["rejected_sql"] == [bad_sql]


def test_1b_left_join_concurrent_peak_and_case_amount_product_accepted() -> None:
    schema = _widget_schema()
    step_peak = {
        "id": 1,
        "kind": "sql",
        "target_entity": "plants",
        "description": "Peak concurrent distinct plants per sector",
        "predicates": [{"table": "runs", "column": "status", "operator": "=", "value": "ok"}],
        "read_requirements": [{"quote": "between opened_tick and closed_tick", "columns": [], "rule": "status = 'ok'"}],
    }
    peak_sql = (
        "WITH ticks AS (SELECT DISTINCT opened_tick AS t FROM runs WHERE status = 'ok') "
        "SELECT p.sector, COALESCE(MAX(sub.n), 0) AS peak_plants "
        "FROM (SELECT DISTINCT sector FROM plants) p "
        "LEFT JOIN ("
        "  SELECT pl.sector, ti.t, COUNT(DISTINCT r.plant_id) AS n "
        "  FROM plants pl CROSS JOIN ticks ti "
        "  LEFT JOIN runs r ON r.plant_id = pl.plant_id AND r.status = 'ok' "
        "    AND r.opened_tick <= ti.t AND r.closed_tick > ti.t "
        "  GROUP BY pl.sector, ti.t"
        ") sub ON sub.sector = p.sector "
        "GROUP BY p.sector"
    )
    st_peak = new_turn_state(
        "For each sector, what is the maximum number of distinct plants active at the same instant between opened_tick and closed_tick with status = 'ok'?",
        "plant_ops",
    )
    st_peak["schema"] = schema
    st_peak["plan"] = [step_peak]
    st_peak["target_db"] = "plant_ops"
    st_peak["intent"] = "data_question"
    st_peak["current_sql"] = [peak_sql]
    res_peak = static_check(st_peak)
    assert not res_peak.get("last_error"), res_peak.get("last_error")

    step_rev = {
        "id": 1,
        "kind": "sql",
        "target_entity": "plants",
        "description": "Revenue per sector for June vs July",
        "amount_product": [("runs", "unit_count"), ("runs", "unit_rate")],
        "group_by": [{"table": "plants", "column": "sector"}],
    }
    rev_sql = (
        "SELECT p.sector, "
        "SUM(CASE WHEN r.logged_at >= '2026-06-01' AND r.logged_at < '2026-07-01' "
        "         THEN r.unit_count * r.unit_rate ELSE 0 END) AS june_rev "
        "FROM plants p LEFT JOIN runs r ON r.plant_id = p.plant_id GROUP BY p.sector"
    )
    st_rev = new_turn_state("For each sector return June revenue.", "plant_ops")
    st_rev["schema"] = schema
    st_rev["plan"] = [step_rev]
    st_rev["target_db"] = "plant_ops"
    st_rev["intent"] = "data_question"
    st_rev["current_sql"] = [rev_sql]
    res_rev = static_check(st_rev)
    assert not res_rev.get("last_error"), res_rev.get("last_error")


def test_1b_columns_contract_rejects_extra_internal_id() -> None:
    schema = _widget_schema()
    step = {"id": 1, "kind": "sql", "target_entity": "plants", "description": "Top plants"}
    st = new_turn_state("Columns: plant code, sector. Order alphabetically.", "plant_ops")
    st["schema"] = schema
    st["plan"] = [step]
    st["target_db"] = "plant_ops"
    st["intent"] = "data_question"
    st["current_sql"] = ["SELECT plant_id, plant_code, sector FROM plants ORDER BY plant_code"]
    err = static_check(st).get("last_error")
    assert err and "2 requested columns" in err
    st["current_sql"] = ["SELECT plant_code, sector FROM plants ORDER BY plant_code"]
    assert static_check(st).get("last_error") is None


def test_1c_equivalence_suppresses_paraphrases_and_tiebreaker_unknown() -> None:
    schema = _widget_schema()
    # C5-like having count echoed in measures on Reader B
    a = _random_spec(
        group_by=[{"table": "plants", "column": "sector"}],
        having=[{"aggregate": "COUNT_DISTINCT", "column": {"table": "runs", "column": "status"}, "operator": ">=", "threshold": 2}],
        result_distinct="distinct",
    )
    b = _random_spec(
        measures=[{"name": "status_n", "aggregate": "COUNT_DISTINCT", "column": {"table": "runs", "column": "status"}, "formula": ""}],
        group_by=[{"table": "plants", "column": "sector"}],
        having=[{"aggregate": "COUNT_DISTINCT", "column": {"table": "runs", "column": "status"}, "operator": ">=", "threshold": 2}],
        result_distinct="distinct",
    )
    assert diff_specs(a, b, schema) == []

    # ORG-P1-like hallucinated Tie-breaker unknown suppressed when not in user prompt
    st = new_turn_state("Which sector has the most plants? Show sector and count. One row.", "plant_ops")
    st["schema"] = schema
    st["target_db"] = "plant_ops"
    st["intent"] = "data_question"
    spec_ok = _random_spec(
        group_by=[{"table": "plants", "column": "sector"}],
        measures=[{"name": "n", "aggregate": "COUNT", "column": {"table": "plants", "column": "*"}, "formula": ""}],
        limit=1,
        unknowns=[{"term": "Tie-breaker", "options": ["lowest sector", "highest sector", "insertion order"]}],
    )
    st["interp_a"] = _random_spec(
        group_by=[{"table": "plants", "column": "sector"}],
        measures=[{"name": "n", "aggregate": "COUNT", "column": {"table": "plants", "column": "*"}, "formula": ""}],
        limit=1,
    )
    st["interp_b"] = spec_ok
    out = reconcile_node(st)
    assert not out.get("questions")
    assert out.get("spec") is not None


def test_1d_spurious_calendar_and_isnull_gaps_do_not_abstain() -> None:
    schema = _widget_schema()
    assert is_spurious_gap_complaint(["Calendar table needed for continuous list of years"], schema, "Count runs per year 2020 to 2026")
    assert is_spurious_gap_complaint(["Filter requires runs.plant_id IS NULL with HAVING COUNT(*) >= 10"], schema, "Top plants")
    gap = assess_missing_gap(["Need a calendar table to generate continuous years"], None, schema, request="Count runs by year")
    assert gap.classification == "possible_schema_match"
    genuine = assess_missing_gap(["humidity column is not present in schema"], None, schema, request="Average humidity by plant")
    assert genuine.classification == "schema_absence"
    assert "plants" in genuine.checked_targets and "runs" in genuine.checked_targets


def test_1a_classify_failure_codes() -> None:
    fo = classify_failure("Contract obligation lost: HAVING threshold was dropped.", stage="contracts")
    assert fo["code"] == FailureCode.SPEC_OBLIGATION_DROPPED
    assert fo["repairable"] is True
    fo2 = classify_failure("No join path between plants and external_table", stage="planner")
    assert fo2["code"] == FailureCode.MISSING_JOIN_PATH
    assert fo2["repairable"] is False
