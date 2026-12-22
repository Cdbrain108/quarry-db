import sqlite3
from contextlib import closing
from threading import Event
from unittest.mock import Mock

import pytest
from langgraph.checkpoint.memory import InMemorySaver

import config
from agent.graph import build_graph, pending_interrupt, thread_config
from agent.state import new_turn_state
from agent.telemetry import unregister_cancel_event
from db.manager import create_database


@pytest.fixture
def unavailable_model():
    model = Mock()
    model.with_structured_output.return_value.invoke.side_effect = RuntimeError("Provider unavailable")
    return model


@pytest.mark.parametrize("question", [
    "Show orders over 50 in the orders table.",
    "Which students in this database have a roll number over 100?",
    "Which tables have overdue invoices?",
    "Give me an overview of late payments in this dataset.",
    "Tell me about the database transactions yesterday.",
    "Show the timetable.",
    "Show me the data.",
    "Could you give me a sense of what's in here for roll numbers over 100?",
    "I was wondering how many students have a roll number over 100.",
])
def test_provider_failure_preserves_the_data_question(school, unavailable_model, question):
    graph = build_graph(InMemorySaver(), unavailable_model)
    result = graph.invoke(new_turn_state(question, "school"), thread_config("outage"))

    assert result["status"] == "failed"
    assert result["stop_reason"] == "model_error"
    assert result["execution_status"] == "execution_failed"
    assert result["last_error"] in result["final_message"]
    assert result["results"] is None and not result["step_sql"]
    assert result["db_action"] is None


def test_explicit_table_listing_respects_the_named_source(school, unavailable_model):
    create_database("other")
    graph = build_graph(InMemorySaver(), unavailable_model)
    result = graph.invoke(
        new_turn_state("Can you please tell me which tables exist in school?", "other"),
        thread_config("named-tables"),
    )

    assert result["status"] == "done" and result["db_action"] == "list_tables"
    assert result["target_db"] == "school" and "`students`" in result["final_message"]
    unavailable_model.with_structured_output.assert_not_called()


@pytest.mark.parametrize(("question", "action", "expected"), [
    ("Which databases are available in my workspace?", "list", "`school`"),
    ("What are the tables in this database?", "list_tables", "`students`"),
    ("Show me the database schema.", "explain_schema", "`students`"),
    ("Overview of this dataset please", "explain_schema", "`students`"),
    ("How are these tables related?", "explain_schema", "`students`"),
])
def test_explicit_metadata_questions_survive_an_outage(school, unavailable_model, question, action, expected):
    graph = build_graph(InMemorySaver(), unavailable_model)
    result = graph.invoke(new_turn_state(question, "school"), thread_config("metadata"))

    assert result["status"] == "done" and result["db_action"] == action
    assert expected in result["final_message"]


@pytest.mark.parametrize("question", ["Could you give me a sense of what's in here?", "What's in this dataset?"])
def test_conversational_overview_uses_selected_schema_without_a_model(school, unavailable_model, question):
    with closing(sqlite3.connect(school)) as db, db:
        db.execute("CREATE TABLE unrelated (hidden_field TEXT)")
    create_database("other")
    graph = build_graph(InMemorySaver(), unavailable_model)
    result = graph.invoke(new_turn_state(question, "other", selected_context={"school": ["students"]}), thread_config("here"))
    assert result["status"] == "done" and result["target_db"] == "school"
    assert "`students`" in result["final_message"] and "`roll_number`" in result["final_message"]
    assert "unrelated" not in result["final_message"] and not result["step_sql"]
    unavailable_model.with_structured_output.assert_not_called()


@pytest.mark.parametrize("question", ["I was wondering how many students we have.", "Could you tell me how many students are there?"])
def test_indirect_count_uses_the_verified_count_path(school, unavailable_model, question):
    result = build_graph(InMemorySaver(), unavailable_model).invoke(new_turn_state(question, "school"), thread_config("count"))
    assert result["results"]["rows"] == [[3]] and result["original_request"] == question
    unavailable_model.with_structured_output.assert_not_called()


def test_unspecified_winner_asks_for_the_measure_from_the_current_source(school, unavailable_model):
    graph = build_graph(InMemorySaver(), unavailable_model)
    options = thread_config("vague-rank")
    graph.invoke(new_turn_state("Which one did best?", "school"), options)
    pause = pending_interrupt(graph.get_state(options))
    assert pause and pause["type"] == "clarify"
    assert "measure" in pause["questions"][0] and "students" in pause["questions"][0]
    unavailable_model.with_structured_output.assert_not_called()


def test_data_question_reports_an_exhausted_model_budget(school, unavailable_model):
    graph = build_graph(InMemorySaver(), unavailable_model)
    state = new_turn_state("Show orders over 50 in the orders table", "school")
    state["model_calls"] = config.MAX_MODEL_CALLS
    result = graph.invoke(state, thread_config("budget"))

    assert result["stop_reason"] == "budget_model_calls"
    assert result["status"] == "failed" and result["execution_status"] == "execution_failed"
    unavailable_model.with_structured_output.assert_not_called()


def test_explicit_join_command_is_a_data_question_not_a_listing(school, unavailable_model):
    with closing(sqlite3.connect(school)) as db, db:
        db.execute("CREATE TABLE courses (id INTEGER PRIMARY KEY, title TEXT)")
    graph = build_graph(InMemorySaver(), unavailable_model)
    result = graph.invoke(new_turn_state("merge students id with courses id", "school"), thread_config("join-intent"))
    assert result["intent"] == "data_question" and result["db_action"] is None


@pytest.mark.parametrize(("text", "expected"), [
    ("merge links movieid with movie_genres movieId", True),
    ("join links to movie_genres on movieId", True),
    ("please combine orders and customers on customer_id", True),
    ("show tables", False),
    ("merge the two spreadsheets later", False),
    ("join students to students on id", False),
])
def test_explicit_join_command_recognition(text, expected):
    from agent.nodes.intent import _is_explicit_join_command

    assert _is_explicit_join_command(text) is expected


@pytest.mark.parametrize(("reason", "execution_status"), [
    ("cancelled", "cancelled"),
    ("budget_deadline", "execution_failed"),
])
def test_turn_stop_during_provider_call_takes_effect(monkeypatch, reason, execution_status):
    cancel = Event()
    state = new_turn_state("Show orders over 50 in the orders table", None, cancel_event=cancel)

    def provider_failure(*args, telemetry, **kwargs):
        if reason == "cancelled":
            cancel.set()
        else:
            telemetry["deadline_mono"] = 0
        return None, 1, "Provider unavailable", None

    monkeypatch.setattr("agent.nodes.intent.invoke_structured", provider_failure)
    try:
        result = build_graph(InMemorySaver()).invoke(state, thread_config("stop"))
    finally:
        unregister_cancel_event(state["cancel_token"])

    assert result["stop_reason"] == reason
    assert result["execution_status"] == execution_status
    assert result["model_calls"] == 1 and result["results"] is None
