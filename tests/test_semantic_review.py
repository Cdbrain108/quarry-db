import pytest
from sqlglot.errors import OptimizeError

from agent.nodes.review_read import physical_columns, review_read
from agent.routing import after_read_review
from agent.schemas import ReadReview
from agent.state import new_turn_state
from evals.semantic_demo import EXPECTED, run_case


@pytest.mark.parametrize("meaning", EXPECTED)
def test_clarify_repair_execute_on_sqlite(meaning):
    state = run_case(meaning)
    assert not state["subrequests"]
    assert state["results"]["rows"] == [EXPECTED[meaning]]
    trace = [item for item in state["evidence_ledger"] if item["source"] == "semantic_review"]
    # Findings are ledgered collect-then-append: supported evidence survives
    # alongside the repair entry that contradicts the first draft.
    assert any(item["contradicts"] for item in trace) and any(item["supports"] for item in trace)


@pytest.fixture
def planned():
    state = new_turn_state("Report wheel speeds", "shop")
    state.update(schema={"wheels": {"kind": "table", "columns": [{"name": "rpm"}, {"name": "id"}]}},
                 current_sql=["SELECT x.rpm FROM wheels x"],
                 plan=[{"kind": "sql", "description": "Report speeds",
                        "read_requirements": [{"quote": "speeds", "rule": "Use wheel speed",
                                               "columns": [{"table": "wheels", "column": "rpm"}]}]}])
    return state


def test_physical_grounding_uses_base_column_not_output_alias(planned, scripted_model):
    planned["current_sql"] = ["WITH speeds AS (SELECT id AS rpm FROM wheels) SELECT rpm FROM speeds"]
    assert physical_columns(planned["current_sql"][0], planned["schema"]) == {("wheels", "id")}
    model = scripted_model([])
    updates = review_read(planned, model)
    assert "wheels.rpm" in updates["last_error"] and model.calls == []


def test_row_requirement_ignores_unused_sources_and_rejects_unknown_ones(planned):
    schema = {**planned['schema'], 'frames': {'kind': 'table', 'columns': [{'name': 'id'}]}}
    assert physical_columns('WITH unused AS (SELECT * FROM frames) SELECT w.* FROM wheels w', schema,
                            include_table_rows=True) == {('wheels', '*'), ('wheels', 'rpm'), ('wheels', 'id')}
    for sql in ('SELECT no_alias.* FROM wheels', 'SELECT unknown.* FROM unknown', 'SELECT wheels.no_field FROM wheels'):
        with pytest.raises(OptimizeError):
            physical_columns(sql, schema, include_table_rows=True)


@pytest.mark.parametrize(("findings", "missing", "route"), [
    ([(2, "supported", "x.rpm")], None, "generate_sql"),  # extra index repairs (bounded), not abstain
    ([(1, "supported", "imaginary")], None, "generate_sql"),
    ([(1, "supported", "")], None, "generate_sql"),
    ([(1, "supported", "x.rpm")], "Only working wheels were requested.", "respond"),
    ([(1, "clarify", "")], None, "clarify"),
    ([(1, "unavailable", "")], None, "respond"),
    ([(1, "repair", "")], None, "generate_sql"),
    ([(1, "supported", "x.rpm")], None, "sandbox_run"),
])
def test_review_decision(planned, scripted_model, findings, missing, route):
    report = ReadReview(findings=[{"index": i, "outcome": outcome, "detail": "Check the population.",
                                   "sql_fragment": fragment} for i, outcome, fragment in findings],
                        missing_request_detail=missing)
    updates = review_read(planned, scripted_model([report]))
    assert after_read_review({**planned, **updates}) == route


@pytest.mark.parametrize(("sql", "expected"), [
    ("SELECT * FROM a WHERE freq2 > freq1 AND value2 < value1", True),
    ("SELECT * FROM a WHERE freq2 > freq1 OR value2 < value1", False),
    ("SELECT * FROM a WHERE value > 1 AND value < 8", False),
])
def test_sql_shape_can_trigger_review_without_planner_requirements(sql, expected):
    from sqlglot import parse_one
    from agent.nodes.static_check import has_coupled_comparisons

    assert has_coupled_comparisons(parse_one(sql)) is expected
