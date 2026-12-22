"""Regression tests for the read boundaries in the December architecture briefing."""

from contextlib import closing
import json
import sqlite3

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from sqlglot import parse_one

from agent.evidence import split_subrequests, verify_sql_evidence
from agent.graph import build_graph, thread_config
from agent.nodes.generate_sql import generate_sql
from agent.nodes.intent import intent_check
from agent.nodes.planner import planner
from agent.nodes.reconcile import reconcile_deterministic, reconcile_node
from agent.nodes.static_check import static_check
from agent.schemas import IntentResult, PlanResult, SqlResult, Step
from agent.spec_schemas import TaskSpec
from agent.state import new_turn_state
from db.class_profile import prepare
from db.inspector import get_schema
from db.manager import create_database
from tests.conftest import v2_interp
from web.session import Workspace, build_run_record


@pytest.fixture
def lab():
    path = create_database("lab")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE scales(sid INTEGER PRIMARY KEY, band TEXT NOT NULL, factor REAL NOT NULL);
            CREATE TABLE runs(rid INTEGER PRIMARY KEY, ref INTEGER NOT NULL REFERENCES scales(sid),
                              units INTEGER NOT NULL, mark REAL, flag TEXT);
            CREATE TABLE notes(nid INTEGER PRIMARY KEY, ref INTEGER REFERENCES runs(rid));
            INSERT INTO scales VALUES (1, 'x', 2), (2, 'y', 5), (3, 'x', 4);
            INSERT INTO runs VALUES (10, 1, 4, 1, 'F'), (11, 1, 1, NULL, 'M'), (12, 2, 4, 2, 'F');
            INSERT INTO notes VALUES (1, 10), (2, 10);
        """)
    return path, get_schema(path)


def ref(table, column):
    return dict(table=table, column=column)


def read_state(lab, question, sql, **step):
    state = new_turn_state(question, "lab")
    state.update(intent="data_question", schema=lab[1], live_schema=lab[1], target_db="lab",
                 current_sql=[sql], plan=[dict(id=1, description=question, **step)])
    return state


DETAIL = """WITH detail AS (
    SELECT s.band, SUM(r.units * s.factor) AS amount FROM runs r JOIN scales s ON r.ref = s.sid
    GROUP BY s.band
), overall AS (SELECT SUM(amount) AS grand FROM detail)
SELECT d.band, d.amount, d.amount * 100.0 / o.grand FROM detail d CROSS JOIN overall o
ORDER BY d.amount DESC"""


def test_scalar_total_preserves_grain_and_executes(lab):
    state = read_state(lab, "Show the total and percentage share by band", DETAIL,
                       group_by=[ref("scales", "band")], amount_product=[["runs", "units"], ["scales", "factor"]])
    assert static_check(state)["last_error"] is None
    with closing(sqlite3.connect(lab[0])) as conn:
        rows = conn.execute(DETAIL).fetchall()
    assert [r[:2] for r in rows] == [("y", 20), ("x", 10)]
    assert sum(r[2] for r in rows) == pytest.approx(100)


@pytest.mark.parametrize("helper", [
    "SELECT SUM(amount) AS grand FROM detail GROUP BY band",
    "SELECT SUM(amount) OVER () AS grand FROM detail",
    "SELECT SUM(amount) AS grand FROM detail HAVING SUM(amount) < 0",
    "SELECT SUM(amount) AS grand FROM detail LIMIT 0",
    "SELECT SUM(amount) AS grand FROM detail WHERE amount > 10",
    "SELECT (SELECT SUM(amount) FROM detail) AS grand FROM detail",
    "SELECT DISTINCT amount AS grand FROM detail",
    "SELECT SUM(band) AS grand FROM detail",
    "SELECT MAX(amount) AS grand FROM detail",
])
def test_total_must_be_one_global_aggregate(lab, helper):
    sql = DETAIL.replace("SELECT SUM(amount) AS grand FROM detail", helper)
    state = read_state(lab, "Show totals by band", sql, group_by=[ref("scales", "band")])
    assert not verify_sql_evidence([parse_one(sql)], lab[1], state)[0]


@pytest.mark.parametrize("ratio", ["d.amount / o.grand", "d.amount * 100.0 / d.amount",
                                    "o.grand * 100.0 / d.amount", "0"])
def test_percentage_binds_both_sides_to_the_same_metric(lab, ratio):
    sql = DETAIL.replace("d.amount * 100.0 / o.grand", ratio)
    state = read_state(lab, "Show the total and percentage share by band", sql, group_by=[ref("scales", "band")])
    assert not verify_sql_evidence([parse_one(sql)], lab[1], state)[0]


MEAN = "SELECT COUNT(DISTINCT r.ref), SUM(s.factor * r.units) / COUNT(r.rid) FROM runs r JOIN scales s ON r.ref=s.sid"


@pytest.mark.parametrize("expr,ok", [
    ("SUM(s.factor * r.units) / COUNT(r.rid)", True),
    ("AVG(r.units * s.factor)", True),
    ("SUM(s.factor) / COUNT(r.rid)", False),
    ("SUM(s.factor * r.units) / COUNT(r.mark)", False),
    ("SUM(s.factor * r.units) / COUNT(DISTINCT r.ref)", False),
    ("SUM(s.factor * r.units + s.factor) / COUNT(r.rid)", False),
    ("SUM(s.factor * r.units)", False),
    ("SUM(s.factor * r.ref) / COUNT(r.rid)", False),
])
def test_fact_mean_needs_a_proven_lookup_and_fact_denominator(lab, expr, ok):
    sql = MEAN.replace("SUM(s.factor * r.units) / COUNT(r.rid)", expr)
    state = read_state(lab, "Show distinct refs and average adjusted units", sql)
    assert verify_sql_evidence([parse_one(sql)], lab[1], state)[0] == ok


@pytest.mark.parametrize("sql", [
    MEAN.replace("r.ref=s.sid", "r.units=s.sid"),
    MEAN.replace("r.ref=s.sid", "r.ref=s.sid OR r.units=1"),
    MEAN + " JOIN notes n ON n.ref=r.rid",
    MEAN.replace("scales s", "(SELECT * FROM scales UNION ALL SELECT * FROM scales) s"),
])
def test_unknown_multiplicity_still_rejected(lab, sql):
    state = read_state(lab, "Compute mean adjusted units", sql)
    assert not verify_sql_evidence([parse_one(sql)], lab[1], state)[0]


@pytest.mark.parametrize("q,metrics", [
    ("How many distinct scales were used in April, and what was the average adjusted value?", ["COUNT_DISTINCT", "AVG"]),
    ("What are the top 5 bands by average mark, and how many runs does each band have?", ["AVG", "COUNT"]),
    ("Which year had the highest number of runs, and what was the average mark in that year?", ["COUNT", "AVG"]),
])
def test_companions_reach_the_same_turn_and_cannot_be_omitted(lab, scripted_model, q, metrics):
    state = new_turn_state(q, "lab")
    model = scripted_model([IntentResult(intent="data_question")])
    update = intent_check(state, model)
    assert not update.get("subrequests") and update["required_outputs"] == metrics
    assert len(model.calls) == 1
    for sql in ["SELECT AVG(mark) FROM runs", "SELECT COUNT(*) FROM runs",
                "SELECT SUM(units)/COUNT(*) FROM runs", "SELECT AVG(mark) FROM runs ORDER BY COUNT(*)"]:
        read = read_state(lab, q, sql)
        read.update(required_outputs=metrics)
        assert "Missing" in static_check(read)["last_error"]


def test_independent_periods_and_writes_do_not_merge():
    for question in ["How many runs in June, and what was the average mark in May?",
                     "How many runs, and delete all scales", "Count runs, then average marks"]:
        assert len(split_subrequests(question)) == 2


def test_filter_repair_explains_the_wrong_literal_without_accepting_it(lab, scripted_model):
    prepare(lab[0], [("runs", "flag"), ("scales", "band")])
    sql = "SELECT r.rid FROM runs r WHERE LOWER(r.flag)=LOWER('full')"
    state = read_state(lab, "List runs with the requested flag", sql,
                       predicates=[dict(table="runs", column="flag", operator="=", value="F")])
    rejected = static_check(state)
    assert "full" in rejected["last_error"]
    state.update(rejected)
    model = scripted_model([SqlResult(statements=[sql.replace("'full'", "'F'")])])
    state.update(generate_sql(state, model))
    hint = model.calls[0][1]["filter_repair"]
    assert "full" in hint and '"F"' in hint and '"M"' in hint and '"x"' not in hint
    assert static_check(state)["last_error"] is None


@pytest.mark.parametrize("budget,expected", [(0, False), (1, True)])
def test_prefix_miss_uses_only_the_available_inspection_budget(lab, scripted_model, monkeypatch, budget, expected):
    import config
    from db.backends.sqlite_backend import SQLiteBackend

    monkeypatch.setattr(config, "MAX_VALUE_INSPECTIONS_PER_TURN", budget)
    monkeypatch.setattr(SQLiteBackend, "cached_samples", lambda *_: [dict(table="runs", column="flag", values=["M"])])
    sql = "SELECT rid FROM runs WHERE flag='full'"
    state = read_state(lab, "List runs with the required flag", sql,
                       predicates=[dict(table="runs", column="flag", operator="=", value="F")])
    state.update(static_check(state))
    model = scripted_model([SqlResult(statements=[sql.replace("'full'", "'F'")])])
    update = generate_sql(state, model)
    assert update["telemetry"]["counters"]["value_inspections"] == budget
    assert ('"F"' in model.calls[0][1].get("filter_repair", "")) == expected


def test_failed_spec_is_not_a_successful_prior_run():
    spec = TaskSpec(entity="runs", restated_request="Count runs").model_dump()
    record = build_run_record(Workspace(), dict(intent="data_question", status="failed", spec=spec))
    assert record["spec"] is None and record["failed_spec"] == spec and not record["validated_sql"]


def test_end_to_end_scalar_companions(lab, scripted_model):
    with closing(sqlite3.connect(lab[0])) as conn, conn:
        conn.execute("ALTER TABLE runs RENAME COLUMN ref TO scale_id")
    q = "How many distinct scales were used, and what was the average adjusted value?"
    sql = MEAN.replace("r.ref", "r.scale_id")
    model = scripted_model([
        IntentResult(intent="data_question"), *v2_interp(q),
        PlanResult(requested_entity="runs", steps=[Step(
            id=1, kind="sql", target_entity="runs", expected_grain="scalar",
            description="Count distinct scale_id and compute SUM(units * factor) / COUNT(rid).",
            aggregates=[dict(function="COUNT", table="runs", column="scale_id", distinct=True)],
        )]),
        SqlResult(statements=[sql]),
    ])
    result = build_graph(InMemorySaver(), model).invoke(new_turn_state(q, "lab"), thread_config("scalar-pair"))
    assert result.get("execution_status") == "done", result.get("last_error")
    assert result["results"]["rows"] == [[2, 10.0]]
    assert [payload["request"] for kind, payload in model.calls if kind is PlanResult] == [q]
    assert sum(kind is SqlResult for kind, _ in model.calls) == 1


@pytest.mark.parametrize("reverse", [True, False])
def test_every_entity_has_no_inferred_limit(lab, reverse):
    q = "Which scales had the most runs? Show every scale, even those with none."
    a = TaskSpec(entity="scales", restated_request=q, group_by=[ref("scales", "sid")],
                 tables_needed=["runs", "scales"], inclusion_policy="include_unmatched",
                 measures=[dict(name="n", aggregate="COUNT", column=ref("runs", "rid"))],
                 order_by=["n DESC"]).model_dump()
    b = dict(a, tie_policy="all_ties", result_distinct="distinct")
    state = dict(user_request=q, schema=lab[1], interp_a=b if reverse else a, interp_b=a if reverse else b)
    result = reconcile_node(state)
    assert result.get("spec") and result["spec"]["limit"] is None, result.get("questions")
    assert result["spec"]["result_distinct"] is None
    for spec in (a, b):
        spec.update(limit=2, tie_policy="exact_limit")
    assert reconcile_node(dict(state, user_request="Show the top 2 scales by number of runs."))["spec"]["limit"] == 2


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("threshold,other,expected", [
    (2, "mark", "continue"), (0, "mark", "ask_user"), (2, "units", "ask_user"),
])
def test_count_population_requires_null_insensitivity(lab, reverse, threshold, other, expected):
    field = ref("runs", "mark")
    a = TaskSpec(entity="scales", restated_request="Average by band", group_by=[ref("scales", "band")],
                 measures=[dict(name="avg", aggregate="AVG", column=ref("runs", other))],
                 having=[dict(aggregate="COUNT", column=field, operator=">=", threshold=threshold)],
                 tables_needed=["scales", "runs"]).model_dump()
    b = dict(a, filters=[dict(column=field, operator="not_null", origin="user_words")])
    result = reconcile_deterministic(b if reverse else a, a if reverse else b, lab[1])
    assert result.decision == expected
    if result.final_spec:
        assert result.final_spec.having[0].column.column == "mark"
    b = dict(a, having=[dict(aggregate="COUNT_DISTINCT", column=ref("runs", "rid"),
                             operator=">=", threshold=threshold)])
    assert reconcile_deterministic(a, b, lab[1]).decision == "ask_user"


@pytest.mark.parametrize("reverse", [True, False])
def test_named_pair_uses_both_identities(lab, reverse):
    q = "Which run-scale pair has the most notes?"
    labels = [ref("runs", "flag"), ref("scales", "band")]
    keys = [ref("runs", "rid"), ref("scales", "sid")]
    a = TaskSpec(entity="runs", restated_request=q, group_by=labels, tables_needed=["runs", "scales", "notes"],
                 measures=[dict(name="n", aggregate="COUNT_DISTINCT", column=ref("notes", "nid"))],
                 order_by=["n DESC"], limit=1).model_dump()
    b = dict(a, group_by=keys + labels, entity="scales")
    result = reconcile_deterministic(b if reverse else a, a if reverse else b, lab[1], state={"user_request": q})
    assert result.final_spec and result.final_spec.model_dump()["group_by"] == keys + labels
    assert result.final_spec.entity == "scales"
    assert reconcile_deterministic(a, b, lab[1], state={"user_request": "Group by flag and band"}).decision == "ask_user"
    assert reconcile_deterministic(a, dict(b, group_by=keys[:1] + labels), lab[1],
                                   state={"user_request": q}).decision == "ask_user"


def test_planner_sorts_all_products_without_a_winner_cutoff(lab, scripted_model, workspace):
    q = "Which scales accumulated the most load? Show every scale with its band and total load, including zero."
    formula = "SUM(runs.units * scales.factor)"
    (workspace / "trusted_metrics.json").write_text(json.dumps([dict(
        database="lab", term="load", formula=formula, amount_product=[["runs", "units"], ["scales", "factor"]]
    )]), encoding="utf-8")
    groups = [ref("scales", "sid"), ref("scales", "band")]
    a = TaskSpec(entity="scales", restated_request=q, group_by=groups, tables_needed=["runs", "scales"],
                 inclusion_policy="include_unmatched", order_by=["load DESC"],
                 measures=[dict(name="load", aggregate="SUM", formula=formula)]).model_dump()
    sql = ("SELECT s.band, COALESCE(SUM(r.units*s.factor),0) AS load "
           "FROM scales s LEFT JOIN runs r ON r.ref=s.sid GROUP BY s.sid,s.band ORDER BY load DESC")
    state = read_state(lab, q, sql)
    state.update(plan=[], interp_a=dict(a, tie_policy="all_ties"), interp_b=a)
    state.update(reconcile_node(state))
    reply = PlanResult(requested_entity="scales", steps=[Step(
        id=1, kind="sql", description=q, target_entity="scales", group_by=groups, include_unmatched=True,
        order_by=[dict(table="runs", column="units", function="SUM", direction="DESC")],
    )])
    state.update(planner(state, scripted_model([reply])))
    assert state["plan"] and state["plan"][0].get("product_display_order") == "DESC", state.get("cannot_do_reason")
    assert static_check(state)["last_error"] is None
    with closing(sqlite3.connect(lab[0])) as conn:
        assert conn.execute(sql).fetchall() == [("y", 20), ("x", 10), ("x", 0)]
    for bad in [sql + " LIMIT 1", sql.replace("load DESC", "SUM(r.units) DESC"),
                sql.replace("LEFT JOIN", "JOIN"), sql.replace(",0)", ",1)")]:
        assert static_check(dict(state, current_sql=[bad]))["last_error"]


def test_raw_date_column_rejected_for_calendar_year_question():
    from sqlglot import parse_one
    from sqlglot.optimizer.scope import traverse_scope
    from agent.sql_constraints import check_read_requirements

    schema = {
        "events": {
            "kind": "table",
            "columns": [
                {"name": "event_id", "type": "INTEGER", "pk": 1},
                {"name": "logged_on", "type": "VARCHAR"},
                {"name": "reading", "type": "REAL"},
            ],
            "foreign_keys": [],
        },
        "catalog": {
            "kind": "table",
            "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1},
                {"name": "release_year", "type": "INTEGER"},
            ],
            "foreign_keys": [],
        },
    }
    q = "Which calendar year had the highest number of events, and what was the average reading in that year?"
    st = {
        "intent": "data_question",
        "user_request": q,
        "plan": [{"id": 1, "kind": "sql", "target_entity": "events", "description": q}],
        "step_index": 0,
    }
    bad_sql = "SELECT logged_on AS year, COUNT(*) AS cnt, AVG(reading) AS avg_r FROM events GROUP BY logged_on ORDER BY cnt DESC LIMIT 1"
    err = check_read_requirements(traverse_scope(parse_one(bad_sql, read="sqlite")), schema, st, st["plan"][0], "events", {"event", "events"})
    assert err and "calendar year" in err.lower() and "logged_on" in err

    for good_sql in [
        "SELECT SUBSTR(logged_on, 1, 4) AS year, COUNT(*) AS cnt, AVG(reading) AS avg_r FROM events GROUP BY 1 ORDER BY cnt DESC LIMIT 1",
        "SELECT STRFTIME('%Y', logged_on) AS year, COUNT(*) AS cnt, AVG(reading) AS avg_r FROM events GROUP BY STRFTIME('%Y', logged_on) ORDER BY cnt DESC LIMIT 1",
    ]:
        ok_err = check_read_requirements(traverse_scope(parse_one(good_sql, read="sqlite")), schema, st, st["plan"][0], "events", {"event", "events"})
        assert ok_err is None, f"Unexpected reject for {good_sql}: {ok_err}"

    # Pure integer year column remains valid without substring extraction.
    q_int = "Which calendar year had the most catalog rows?"
    st_int = {"intent": "data_question", "user_request": q_int, "plan": [{"id": 1, "kind": "sql", "target_entity": "catalog", "description": q_int}], "step_index": 0}
    int_sql = "SELECT release_year, COUNT(*) AS cnt FROM catalog GROUP BY release_year ORDER BY cnt DESC LIMIT 1"
    assert check_read_requirements(traverse_scope(parse_one(int_sql, read="sqlite")), schema, st_int, st_int["plan"][0], "catalog", {"catalog"}) is None


def test_case_mismatch_qualifier_returns_filter_mismatch_with_stored_case():
    from sqlglot import parse_one
    from sqlglot.optimizer.scope import traverse_scope
    from agent.sql_constraints import FilterMismatch, check_read_requirements

    schema = {
        "members": {
            "kind": "table",
            "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1},
                {"name": "full_name", "type": "TEXT"},
                {"name": "tier", "type": "TEXT"},
            ],
            "foreign_keys": [],
        },
        "visits": {
            "kind": "table",
            "columns": [
                {"name": "member_id", "type": "INTEGER", "pk": 1},
                {"name": "site_id", "type": "INTEGER", "pk": 2},
            ],
            "foreign_keys": [{"from": "member_id", "table": "members", "to": "id"}],
        },
    }
    q = "Top 5 premium members with the most distinct sites visited"
    step = {
        "id": 1, "kind": "sql", "target_entity": "members", "description": q,
        "filters": [{"column": {"table": "members", "column": "tier"}, "operator": "=", "value": "P"}],
    }
    st = {"intent": "data_question", "user_request": q, "plan": [step], "step_index": 0}
    bad_sql = (
        "SELECT m.full_name, COUNT(DISTINCT v.site_id) AS cnt FROM members m "
        "JOIN visits v ON v.member_id = m.id WHERE m.tier = 'p' GROUP BY m.id, m.full_name ORDER BY cnt DESC LIMIT 5"
    )
    err = check_read_requirements(traverse_scope(parse_one(bad_sql, read="sqlite")), schema, st, step, "members", {"member", "members"})
    assert isinstance(err, FilterMismatch)
    assert err.binding["required"] == "P" and err.binding["tried"] == "p"
    assert "'P'" in str(err)

    good_sql = bad_sql.replace("= 'p'", "= 'P'")
    assert check_read_requirements(traverse_scope(parse_one(good_sql, read="sqlite")), schema, st, step, "members", {"member", "members"}) is None


def test_coordinated_metrics_stay_unsplit_and_pk_distinct_reconciles():
    from agent.evidence import split_subrequests
    from agent.nodes.reconcile import _material_measures

    for q in [
        "List each item with total units sold and total revenue (show 0 for items with no orders), sorted by revenue highest to lowest.",
        "Which region generated the highest total sales revenue, and what percentage of all revenue did it bring in?",
        "What share of all events are priority 5, and how many total events are there?",
    ]:
        assert split_subrequests(q) == [q], f"Unexpectedly split: {q} -> {split_subrequests(q)}"
    # Independent statements separated by semicolon still split.
    assert len(split_subrequests("List members; show top 3 sites")) == 2

    # COUNT_DISTINCT(entity.single_pk) matches COUNT(entity.single_pk) at ungrouped entity grain.
    sch = {
        "accounts": {
            "kind": "table",
            "columns": [{"name": "aid", "type": "INTEGER", "pk": 1}, {"name": "status", "type": "TEXT"}],
            "foreign_keys": [],
        },
        "events": {
            "kind": "table",
            "columns": [{"name": "eid", "type": "INTEGER", "pk": 1}, {"name": "aid", "type": "INTEGER"}],
            "foreign_keys": [{"from": "aid", "table": "accounts", "to": "aid"}],
        },
    }
    a = TaskSpec(entity="accounts", restated_request="Count distinct active accounts with >= 5 events",
                 measures=[dict(name="n", aggregate="COUNT_DISTINCT", column=ref("accounts", "aid"))]).model_dump()
    b = TaskSpec(entity="accounts", restated_request="Count active accounts with >= 5 events",
                 measures=[dict(name="n", aggregate="COUNT", column=ref("accounts", "aid"))]).model_dump()
    assert _material_measures(a, sch) == _material_measures(b, sch)
    # Distinct count on child FK stays distinct from COUNT(*).
    c_dist = TaskSpec(entity="accounts", restated_request="Count distinct event owners",
                      measures=[dict(name="n", aggregate="COUNT_DISTINCT", column=ref("events", "aid"))]).model_dump()
    c_all = TaskSpec(entity="accounts", restated_request="Count events",
                     measures=[dict(name="n", aggregate="COUNT", column=ref("events", "aid"))]).model_dump()
    assert _material_measures(c_dist, sch) != _material_measures(c_all, sch)


def test_bound_explicit_measure_phrase_discharges_hesitant_unknown():
    sch = {
        "accounts": {
            "kind": "table",
            "columns": [{"name": "aid", "type": "INTEGER", "pk": 1}, {"name": "region", "type": "TEXT"}],
            "foreign_keys": [],
        },
        "charges": {
            "kind": "table",
            "columns": [{"name": "cid", "type": "INTEGER", "pk": 1}, {"name": "aid", "type": "INTEGER"}, {"name": "amt", "type": "REAL"}],
            "foreign_keys": [{"from": "aid", "table": "accounts", "to": "aid"}],
        },
    }
    q = "Which accounts spent the most money overall? Show every account, their region, and total spend (use 0 if none)."
    base = TaskSpec(
        entity="accounts", restated_request=q, group_by=[ref("accounts", "aid"), ref("accounts", "region")],
        inclusion_policy="include_unmatched", order_by=["total_spend DESC"],
        measures=[dict(name="total spend", aggregate="SUM", column=ref("charges", "amt"))],
    ).model_dump()
    hesitant = {
        **base,
        "unknowns": [{"term": "most money", "options": ["Total spend per account = SUM(charges.amt)", "Total charge count (COUNT of charges)"]}],
    }
    res = reconcile_deterministic(base, hesitant, sch, state={"user_request": q})
    assert res.decision == "continue" and res.final_spec is not None


def test_show_zero_not_parsed_as_limit_zero_and_missing_outputs_tracks_sum_pct():
    from sqlglot import parse_one
    from sqlglot.optimizer.scope import traverse_scope
    from agent.sql_constraints import check_read_requirements, _derived_expressions
    from agent.verification.aggregate_grain import missing_outputs

    sch = {
        "items": {
            "kind": "table",
            "columns": [{"name": "id", "type": "INTEGER", "pk": 1}, {"name": "title", "type": "TEXT"}, {"name": "unit_cost", "type": "REAL"}],
            "foreign_keys": [],
        },
        "lines": {
            "kind": "table",
            "columns": [{"name": "lid", "type": "INTEGER", "pk": 1}, {"name": "item_id", "type": "INTEGER"}, {"name": "qty", "type": "INTEGER"}],
            "foreign_keys": [{"from": "item_id", "table": "items", "to": "id"}],
        },
    }
    q = "List each item with total units sold and total revenue (show 0 for items with no orders), sorted by revenue highest to lowest."
    st = {"intent": "data_question", "user_request": q, "plan": [{"id": 1, "kind": "sql", "target_entity": "items", "description": q}], "step_index": 0}
    sql = (
        "SELECT i.id, i.title, COALESCE(SUM(l.qty), 0) AS units, COALESCE(SUM(l.qty * i.unit_cost), 0) AS rev "
        "FROM items i LEFT JOIN lines l ON l.item_id = i.id GROUP BY i.id, i.title ORDER BY rev DESC"
    )
    err = check_read_requirements(traverse_scope(parse_one(sql, read="sqlite")), sch, st, st["plan"][0], "items", {"item", "items"})
    assert err is None, f"Unexpected reject for show-0 query: {err}"

    # missing_outputs recognizes SUM + PCT and PCT + COUNT
    pct_sql = (
        "SELECT i.title, SUM(l.qty * i.unit_cost) AS rev, "
        "SUM(l.qty * i.unit_cost) * 100.0 / (SELECT SUM(l2.qty * i2.unit_cost) FROM lines l2 JOIN items i2 ON i2.id = l2.item_id) AS share "
        "FROM items i JOIN lines l ON l.item_id = i.id GROUP BY i.title"
    )
    assert missing_outputs(traverse_scope(parse_one(pct_sql, read="sqlite"))[-1], ["SUM", "PCT"], _derived_expressions) == []
    cnt_pct_sql = "SELECT (COUNT(CASE WHEN qty = 5 THEN 1 END) * 100.0 / COUNT(*)) AS pct, COUNT(*) AS n FROM lines"
    assert missing_outputs(traverse_scope(parse_one(cnt_pct_sql, read="sqlite"))[-1], ["PCT", "COUNT"], _derived_expressions) == []


def test_concat_labels_calendar_year_group_and_case_folded_spec_filter():
    from sqlglot import parse_one
    from sqlglot.optimizer.scope import traverse_scope
    from agent.sql_constraints import check_read_requirements

    schema = {
        "members": {
            "kind": "table",
            "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1},
                {"name": "first_name", "type": "TEXT"},
                {"name": "last_name", "type": "TEXT"},
                {"name": "tier", "type": "TEXT"},
            ],
            "foreign_keys": [],
        },
        "visits": {
            "kind": "table",
            "columns": [
                {"name": "member_id", "type": "INTEGER", "pk": 1},
                {"name": "site_id", "type": "INTEGER", "pk": 2},
                {"name": "visited_on", "type": "VARCHAR"},
                {"name": "score", "type": "REAL"},
            ],
            "foreign_keys": [{"from": "member_id", "table": "members", "to": "id"}],
        },
    }
    # 1. Concatenated full name + LOWER(col)=LOWER('P') with filter stored in state['spec'] (not step)
    q1 = "Top 5 premium members with most distinct sites visited"
    step1 = {"id": 1, "kind": "sql", "target_entity": "members", "group_by": [{"table": "members", "column": "id"}], "description": q1}
    st1 = {
        "intent": "data_question", "user_request": q1, "plan": [step1], "step_index": 0,
        "spec": {"filters": [{"column": {"table": "members", "column": "tier"}, "operator": "=", "value": "P"}]},
    }
    sql1 = (
        "SELECT m.first_name || ' ' || m.last_name AS full_name, COUNT(DISTINCT v.site_id) AS cnt "
        "FROM members m JOIN visits v ON v.member_id = m.id "
        "WHERE LOWER(m.tier) = LOWER('P') GROUP BY m.id, m.first_name, m.last_name ORDER BY cnt DESC LIMIT 5"
    )
    assert check_read_requirements(traverse_scope(parse_one(sql1, read="sqlite")), schema, st1, step1, "members", {"member", "members"}) is None

    # 2. Extracted 4-digit year satisfies calendar-year spec whose group_by listed raw date column
    q2 = "Which calendar year had the lowest average score among years with at least 10 visits, and how many visits?"
    step2 = {"id": 1, "kind": "sql", "target_entity": "visits", "group_by": [{"table": "visits", "column": "visited_on"}], "description": q2}
    st2 = {"intent": "data_question", "user_request": q2, "plan": [step2], "step_index": 0}
    sql2 = (
        "SELECT SUBSTR(visited_on, 1, 4) AS year, AVG(score) AS avg_s, COUNT(*) AS cnt "
        "FROM visits GROUP BY SUBSTR(visited_on, 1, 4) HAVING COUNT(*) >= 10 ORDER BY avg_s ASC LIMIT 1"
    )
    assert check_read_requirements(traverse_scope(parse_one(sql2, read="sqlite")), schema, st2, step2, "visits", {"visit", "visits"}) is None
