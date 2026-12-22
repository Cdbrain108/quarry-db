from contextlib import closing
import sqlite3

from agent.graph import build_graph, thread_config
from agent.schemas import IntentResult, PlanResult
from agent.state import new_turn_state
from db.class_profile import prepare, value_hits
from db.manager import create_database
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
import pytest
from tests.conftest import v2_interp


def seed():
    p = create_database("campus")
    with closing(sqlite3.connect(p)) as c, c:
        c.executescript("CREATE TABLE labs(code TEXT, campus TEXT); INSERT INTO labs VALUES ('L1','South');")
    return p


def test_profile_scope_and_drift():
    p = seed()
    schema = prepare(p, [("labs", "campus")])
    assert value_hits(p, {}, "south") == []
    assert value_hits(p, schema, "southern") == []
    assert value_hits(p, schema, "the SOUTH campus")[0]["exhaustive"] is False
    with closing(sqlite3.connect(p)) as c, c:
        c.execute("UPDATE labs SET campus='East'")
    assert value_hits(p, schema, "South") == []


def test_profile_rejects_unknown_column():
    with pytest.raises(ValueError, match="Unknown physical"):
        prepare(seed(), [("labs", "typo")])


def test_profile_samples_only_prefix():
    p = seed()
    with closing(sqlite3.connect(p)) as c, c:
        c.executemany("INSERT INTO labs VALUES (?,?)", ((i, "North") for i in range(100)))
        c.execute("INSERT INTO labs VALUES ('last','West')")
    schema = prepare(p, [("labs", "campus")])
    assert value_hits(p, schema, "West") == []


def test_normal_planner_receives_observation(scripted_model):
    p = seed()
    prepare(p, [("labs", "campus")])
    model = scripted_model([
        IntentResult(intent="data_question"),
        *v2_interp("What staffing level is typical for the south campus?"),
        PlanResult(cannot_do_reason="Missing staffing data."),
    ])
    graph = build_graph(InMemorySaver(), model)
    result = graph.invoke(new_turn_state("What staffing level is typical for the south campus?", "campus"), thread_config("profile-test"))
    assert result["cannot_do_reason"] == "Missing staffing data."
    payload = next(data for schema, data in model.calls if schema is PlanResult)
    assert payload["profile_value_hits"] == [{"origin":"observed_value", "column":"campus", "table":"labs",
                                             "stored_value":"South", "exhaustive":False}]


def test_clarification_grounds_combining_mark_values_for_the_planner(scripted_model):
    p = seed()
    with closing(sqlite3.connect(p)) as conn, conn:
        conn.execute("INSERT INTO labs VALUES ('L2', 'पूर्वी')")
    schema = prepare(p, [("labs", "campus")])
    assert not value_hits(p, schema, "पूर्वीकरण")
    model = scripted_model([
        IntentResult(intent="data_question"), *v2_interp(),
        PlanResult(questions=["Which campus?"]), PlanResult(cannot_do_reason="Missing staffing data."),
    ])
    graph = build_graph(InMemorySaver(), model)
    options = thread_config("profile-clarification")
    graph.invoke(new_turn_state("What staffing level is typical at that campus?", "campus"), options)
    graph.invoke(Command(resume="पूर्वी campus, please"), options)
    payload = [data for model_type, data in model.calls if model_type is PlanResult][-1]
    assert [hit["stored_value"] for hit in payload["profile_value_hits"]] == ["पूर्वी"]
