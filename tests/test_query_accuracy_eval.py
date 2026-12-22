import pytest

import config
from agent.schemas import IntentResult, PlanResult, SqlResult, Step
from evals.query_accuracy import CASES, Case, grade, run_case
from evals.hard_query_accuracy import CASES as HARD_CASES, Field, Question, _matches_grid, grade_current_turn, run_case as run_hard_case
from evals.holdout_query_accuracy import CALIBRATION_CASES, CASES as HOLDOUT_CASES, CHALLENGES
from tests.conftest import v2_interp


@pytest.mark.parametrize(("ordered", "rows", "outcome"), [
    (True, [[70], [42]], "correct_answer"),
    (True, [[42], [70]], "wrong_done"),
    (False, [[42], [70]], "correct_answer"),
    (False, [[42], [42], [70]], "wrong_done"),
])
def test_evaluation_compares_order_and_duplicate_rows(ordered, rows, outcome):
    case = Case("weights", "Return the weights.", "SELECT weight_kg FROM shipments", ordered)
    state = {"status": "done", "execution_status": "done",
             "results": {"result_sets": [{"columns": ["weight"], "rows": rows}]}}
    assert grade(case, (1, [(70,), (42,)]), state, None) == outcome


@pytest.mark.parametrize(("columns", "rows", "status", "extra_grid", "outcome"), [
    (["total", "order_count"], [[35.25, 3]], "done", False, "correct_answer"),
    (["total", "order_count"], [[35.25, 3]], "ok", False, "correct_answer"),
    (["total", "order_count"], [[3, 35.25]], "done", False, "wrong_done"),
    (["total", "order_count"], [[35.26, 3]], "done", False, "wrong_done"),
    (["total", "order_count"], [[35.25, 3.0]], "done", False, "wrong_done"),
    (["total", "order_count"], [[35.25, 3], [7, 1]], "done", False, "wrong_done"),
    (["total", "order_count"], [[35.25, 3]], "done", True, "wrong_done"),
    (["total", "order_count"], [[35.25, 3]], "partial_success", False, "partial_success"),
])
def test_live_grade_checks_named_fields_cardinality_and_status(columns, rows, status, extra_grid, outcome):
    question = Question("Orders and their total.", fields=(Field("order_count"), Field("total", tolerance=0.004)))
    grid = {"columns": columns, "rows": rows, "row_count": len(rows), "execution_status": "ok"}
    run = {"run_id": "second", "turn_index": 2, "status": "done", "execution_status": status, "resolved_source": "shop",
           "validated_sql": ["SELECT 3, 35.25"], "result_sets": [grid, grid] if extra_grid else [grid]}
    session = {"messages": [{"role": "assistant", "run_id": "second"}], "run_history": [run]}
    assert grade_current_turn(session, 2, "shop", question, [(3, 35.25)])[0] == outcome


@pytest.mark.parametrize("engine", ["duckdb", "sqlite", None])
def test_hard_case_grades_the_reported_grid_engine(monkeypatch, engine):
    case = next(case for case in HARD_CASES if case.name == "M2")
    rows = [(1, "Example", 120)]
    grid = {"columns": ["movieId", "title", "rating_count"], "rows": rows, "row_count": 1,
            "execution_status": "ok", "engine": engine}
    run = {"run_id": "first", "turn_index": 1, "status": "done", "execution_status": "ok",
           "resolved_source": case.database, "validated_sql": ["SELECT ..."],
           "actual_engine_sql": ["SELECT ..."], "result_sets": [grid]}
    session = {"messages": [{"role": "assistant", "run_id": "first", "text": "- SELECT (DuckDB OLAP): 1 row"}],
               "run_history": [run]}
    monkeypatch.setattr("evals.hard_query_accuracy._api", lambda *args, **kwargs: {"id": "test"})
    monkeypatch.setattr("evals.hard_query_accuracy._turn", lambda *args, **kwargs: session)

    report = run_hard_case("http://unused", case, [rows])

    assert report["outcome"] == ("correct_answer" if engine == "duckdb" else "wrong_engine")
    assert report["turns"][0]["expected_engine"] == "duckdb"
    assert report["turns"][0]["grids"][0]["engine"] == engine


@pytest.mark.parametrize("case_name,label,expected,valid", [
    ("H1", "firings_ok", ("Atlas", 13), True),
    ("H1", "ok_firings_per_kiln", ("Atlas", 13), True),
    ("H1", "temperature", ("Atlas", 13), False),
    ("H5", "fire_count", ("2026-05", 39), True),
])
def test_holdout_counts_accept_equivalent_labels_and_still_compare_values(case_name, label, expected, valid):
    question = next(case.questions[0] for case in HOLDOUT_CASES if case.name == case_name)
    grid = {"columns": ["name" if case_name == "H1" else "month", label], "rows": [list(expected)],
            "row_count": 1, "execution_status": "ok"}
    assert _matches_grid(grid, [expected], question) == valid
    assert not _matches_grid(grid, [(expected[0], expected[1] + 1)], question)


@pytest.mark.parametrize("case_name,label,value", [
    ('M4', 'count(m.movieId)', 3153),
    ('R3', 'revenue_april_2026', 1385.0),
    ("T3", "total_orders_1995", 34546133183.59998),
    ("R3", "COALESCE(SUM(orders.quantity * products.price), 0)", 1385.0),
    ("C4", "COALESCE(ROUND(100.0 * COUNT(DISTINCT CASE WHEN EXISTS (SELECT 1 FROM charges c "
     "WHERE c.job_id = j.job_id AND c.status = 'cleared') THEN j.job_id END) / NULLIF(COUNT(DISTINCT j.job_id), 0), 1), 0)", 66.7),
])
def test_live_grader_accepts_replayed_scalar_labels(case_name, label, value):
    question = next(case.questions[0] for case in (*HARD_CASES, *CHALLENGES) if case.name == case_name)
    grid = {"columns": [label], "rows": [[value]], "row_count": 1, "execution_status": "ok"}
    assert _matches_grid(grid, [(value,)], question)
    assert not _matches_grid(grid, [(value + 0.01,)], question)


def test_calibration_grader_accepts_accept_count_label_and_still_compares_values():
    question = next(case.questions[0] for case in CALIBRATION_CASES if case.name == "N4")
    expected = [("AX", 3), ("BX", 4), ("DX", 2), ("EX", 2)]
    grid = {"columns": ["station_code", "accept_count"],
            "rows": [list(row) for row in expected], "row_count": len(expected), "execution_status": "ok"}
    assert _matches_grid(grid, expected, question)
    wrong = [list(row) for row in expected]
    wrong[0][1] += 1
    assert not _matches_grid({**grid, "rows": wrong}, expected, question)


def test_live_grade_uses_failed_followup_instead_of_last_success():
    question = Question("Show only those in Boston.", fields=(Field("order_count"),))
    previous = {"run_id": "first", "turn_index": 1, "status": "done"}
    current = {"run_id": "second", "turn_index": 2, "status": "failed", "execution_status": "execution_failed",
               "stop_reason": "budget_deadline"}
    session = {"messages": [{"role": "assistant", "run_id": "second"}], "last_run": previous,
               "run_history": [previous, current]}
    assert grade_current_turn(session, 2, "shop", question, [(3,)]) == ("deadline", current)
    assert grade_current_turn(session, 3, "shop", question, [(3,)]) == ("missing_run", None)


def test_live_grade_requires_the_clarification_to_cover_both_paths():
    question = Question("Totals by region.", clarify=(r"billing", r"shipping"))
    session = {"pending": {"type": "clarify", "questions": ["Do you want the billing region?"]}}
    assert grade_current_turn(session, 1, "shop", question, [])[0] == "unexpected_clarification"
    session["pending"]["questions"] = ["Should I group by billing or shipping region?"]
    assert grade_current_turn(session, 1, "shop", question, [])[0] == "correct_clarification"


def test_evaluation_requires_the_requested_clarification(workspace, scripted_model):
    case = next(case for case in CASES if case.name == "ambiguous_volume")
    model = scripted_model([IntentResult(intent="data_question")])
    result = run_case(case, workspace / "trial", model)
    assert result["outcome"] == "correct_clarification"
    assert config.WORKSPACE_DIR == workspace
    assert list(workspace.iterdir()) == [workspace / "trial"]
    generic = {"type": "clarify", "questions": ["Tell me more."]}
    assert grade(case, None, {}, generic) == "unexpected_interrupt"
    assert grade(case, None, {"status": "done"}, None) == "wrong_done"


@pytest.mark.parametrize("case", [case for case in CASES if case.reference_sql], ids=lambda case: case.name)
def test_reference_answers_reach_the_evaluator_through_the_graph(case, workspace, scripted_model):
    interp = [] if case.clarification_reply else v2_interp(case.question)
    model = scripted_model([
        IntentResult(intent="data_question"),
        *interp,
        PlanResult(steps=[Step(id=1, kind="sql", target_entity="shipments", description=case.question)]),
        SqlResult(statements=[case.reference_sql]),
    ])
    assert run_case(case, workspace / "trial", model)["outcome"] == "correct_answer"
