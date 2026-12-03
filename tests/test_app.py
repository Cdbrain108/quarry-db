from pathlib import Path

import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver
from streamlit.testing.v1 import AppTest

from agent.graph import build_graph
from agent.schemas import IntentResult, PlanResult, SqlResult, Step
from db.inspector import row_count
from db.manager import create_database, list_databases

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_sample_workspace_and_report():
    page = AppTest.from_file(APP, default_timeout=15).run()
    assert not page.exception
    next(button for button in page.button if button.label == "Load sample database").click().run()
    assert page.selectbox[0].value == "retail_demo" and [tab.label for tab in page.tabs] == ["Tables", "Data", "Last SQL"]
    next(button for button in page.button if button.label == "Run sample sales report").click().run()
    assert not page.exception and page.dataframe[0].value.shape == (3, 3)
    assert page.dataframe[0].value["category"].tolist() == ["Lighting", "Accessories", "Stationery"]


def test_quick_chat_keeps_the_report_visible_without_a_model(scripted_model, monkeypatch):
    model = scripted_model([])
    graph = build_graph(InMemorySaver(), model)
    monkeypatch.setattr("agent.graph.build_graph", lambda *args: graph)
    st.cache_resource.clear()
    try:
        page = AppTest.from_file(APP, default_timeout=15).run()
        next(button for button in page.button if button.label == "Load sample database").click().run()
        next(button for button in page.button if button.label == "Run sample sales report").click().run()
        for prompt, reply in [("Hi", "SQLite databases"), ("List my databases", "Available databases"),
                              ("Show tables", "`customers`, `orders`, `products`")]:
            page.chat_input[0].set_value(prompt).run()
            assert not page.exception
            assert reply in page.session_state.messages[-1]["content"]
            assert page.dataframe[0].value.shape == (3, 3)
        assert not model.calls
    finally:
        st.cache_resource.clear()


def test_approval_survives_streamlit_reruns(school, scripted_model, monkeypatch):
    model = scripted_model([
        IntentResult(intent="db_task"), PlanResult(steps=[Step(id=1, kind="sql", description="Delete one row",
            write_actions=[{"operation": "DELETE", "object_name": "students"}])]),
        SqlResult(statements=["DELETE FROM students WHERE missing_column = 3"]),
        SqlResult(statements=["DELETE FROM students WHERE id = 3"]),
    ])
    graph = build_graph(InMemorySaver(), model)
    monkeypatch.setattr("agent.graph.build_graph", lambda *args: graph)
    st.cache_resource.clear()
    page = AppTest.from_file(APP, default_timeout=15).run()
    assert not page.session_state.studio_open
    page.chat_input[0].set_value("Delete student 3").run()
    assert page.session_state.studio_open
    assert not page.exception and page.session_state.pending_interrupt["effects"] == ["DELETE on students: 1 row"]
    assert any(caption.value == "Target database · school" for caption in page.caption)
    assert "Drafting SQLite SQL · step 1 of 1 · attempt 2 of 3" in page.session_state.trace
    assert page.selectbox[0].disabled and row_count(school, "students") == 3
    page.run()
    next(button for button in page.button if button.label == "Approve").click().run()
    assert not page.exception and row_count(school, "students") == 2
    assert page.session_state.pending_interrupt is None and not page.selectbox[0].disabled
    st.cache_resource.clear()


def test_bulk_drop_chat_asks_for_target_then_approval(school, scripted_model, monkeypatch):
    create_database("office")
    graph = build_graph(InMemorySaver(), scripted_model([]))
    monkeypatch.setattr("agent.graph.build_graph", lambda *args: graph)
    st.cache_resource.clear()
    page = AppTest.from_file(APP, default_timeout=15).run()

    page.chat_input[0].set_value("delete all databases").run()
    assert not page.exception and page.session_state.pending_interrupt["type"] == "clarify"
    assert page.selectbox[0].disabled
    page.chat_input[0].set_value("office").run()
    assert not page.exception and page.session_state.pending_interrupt["type"] == "confirm"
    assert list_databases() == ["office", "school"]

    next(button for button in page.button if button.label == "Approve").click().run()
    assert not page.exception and page.session_state.pending_interrupt is None
    assert list_databases() == ["school"]
    st.cache_resource.clear()
