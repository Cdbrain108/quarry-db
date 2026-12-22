import json
import re
import sqlite3
from collections import deque
from contextlib import closing
from pathlib import Path
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient
from langchain_core.exceptions import OutputParserException
from langgraph.checkpoint.memory import InMemorySaver

import config
from agent.graph import build_graph, thread_config
from agent.schemas import (
    ColumnInspection,
    IntentResult,
    PlanResult,
    ResponseResult,
    SqlResult,
    Step,
    WriteAction,
)
from agent.state import new_turn_state
from db.inspector import row_count
from db.manager import create_database
from web.api import create_app
from tests.conftest import v2_interp


class _ExactQueueModel:
    """Test model supporting explicit ResponseResult responses and raised exceptions."""

    def __init__(self, responses):
        self.responses = deque(responses)
        self.calls = []

    def with_structured_output(self, schema, **kwargs):
        model = self

        class _Call:
            def invoke(self, messages):
                model.calls.append((schema, json.loads(messages[-1][1])))
                item = model.responses.popleft()
                if isinstance(item, BaseException):
                    raise item
                assert isinstance(item, schema), f"Expected {schema.__name__}, got {type(item).__name__}"
                return item

        return _Call()


def _client_for(model):
    return TestClient(create_app(model), base_url="http://localhost")


def _open_workspace(client):
    resp = client.post("/api/session")
    assert resp.status_code == 201, resp.text
    return {"X-Workspace-Session": resp.json()["id"]}


def _turn(client, headers, **payload):
    started = client.post("/api/session/turns", headers=headers, json=payload)
    assert started.is_success, started.text
    body = started.json()
    if not body["busy"]:
        return body
    deadline = monotonic() + 12
    while monotonic() < deadline:
        act = client.get("/api/session/activity", headers=headers)
        assert act.is_success, act.text
        if not act.json()["busy"]:
            sess = client.get("/api/session", headers=headers)
            assert sess.is_success, sess.text
            return sess.json()
        sleep(0.01)
    pytest.fail("Workspace turn did not finish within 12s")


def _create_shop_db():
    path = create_database("shop")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT NOT NULL, price REAL)")
        conn.executemany(
            "INSERT INTO products VALUES (?, ?, ?)",
            [(1, "Desk Lamp", 45.0), (2, "Notebook", 8.5), (3, "Pen Set", 12.0)],
        )
    return path


def test_r5_1_compound_history_plus_count_executes_both(school, scripted_model):
    _create_shop_db()
    model = scripted_model([
        # Turn 1: non-count select so scripted model drives SQL cleanly
        IntentResult(intent="data_question", requested_db="school"),
        *v2_interp("Show student names from school"),
        PlanResult(steps=[Step(id=1, kind="sql", description="List student names", target_entity="students")]),
        SqlResult(statements=["SELECT name FROM students ORDER BY id"]),
        # Turn 2 subrequest 1 ("What SQL did we just run") -> deterministic tier0_run_history
        # Turn 2 subrequest 2 ("how many products are in shop?") -> data_question on shop
        IntentResult(intent="data_question", requested_db="shop"),
        *v2_interp("how many products are in shop?"),
        PlanResult(steps=[Step(id=1, kind="sql", description="Count products in shop", target_entity="products")]),
        SqlResult(statements=["SELECT COUNT(*) AS total FROM products"]),
    ])
    with _client_for(model) as client:
        headers = _open_workspace(client)
        r1 = _turn(client, headers, text="Show student names from school", auto_discover=False)
        assert r1["last_run"]["result"]["rows"] == [["Ana"], ["Ben"], ["Cleo"]]

        r2 = _turn(
            client,
            headers,
            text="What SQL did we just run, and how many products are in shop?",
            auto_discover=False,
        )
        reply_text = r2["messages"][-1]["text"]
        assert "SELECT name FROM students ORDER BY id" in reply_text
        assert "3" in reply_text
        assert r2["last_run"]["status"] == "done"
        assert r2["last_run"]["database"] == "shop"
        assert r2["last_run"]["result"]["rows"] == [[3]]
        assert len(r2["last_run"]["result_sets"]) >= 1
        assert r2["last_run"]["result_sets"][-1]["rows"] == [[3]]


def test_r5_2_long_sql_untruncated_and_failed_run_preserves_last_run(school):
    long_cond = " OR ".join(f"(students.id = {i} AND LENGTH(students.name) >= 1)" for i in range(1, 14))
    long_sql = f"SELECT students.id, students.name, students.roll_number FROM students WHERE {long_cond} ORDER BY students.id"
    assert len(long_sql) >= 484

    model = _ExactQueueModel([
        # Turn 1: long SQL (>= 484 chars)
        IntentResult(intent="data_question", requested_db="school"),
        *v2_interp("Show filtered students from school"),
        PlanResult(steps=[Step(id=1, kind="sql", description="Read students with long filter", target_entity="students")]),
        SqlResult(statements=[long_sql]),
        # Turn 2: failed run (bad column across 3 attempts)
        IntentResult(intent="data_question", requested_db="school"),
        *v2_interp("Show missing_col from school"),
        PlanResult(steps=[Step(id=1, kind="sql", description="Read nonexistent column", target_entity="students")]),
        SqlResult(statements=["SELECT missing_col_a FROM students"]),
        SqlResult(statements=["SELECT missing_col_b FROM students"]),
        SqlResult(statements=["SELECT missing_col_c FROM students"]),
        # Turn 3: check recent_messages passed to IntentResult
        IntentResult(intent="data_question", requested_db="school"),
        *v2_interp("Show roll numbers from school"),
        PlanResult(steps=[Step(id=1, kind="sql", description="List roll numbers", target_entity="students")]),
        SqlResult(statements=["SELECT roll_number FROM students ORDER BY id"]),
    ])
    with _client_for(model) as client:
        headers = _open_workspace(client)
        r1 = _turn(client, headers, text="Show filtered students from school", auto_discover=False)
        assert r1["last_run"]["status"] == "done"
        assert r1["last_run"]["validated_sql"] == [long_sql]
        assert len(r1["last_run"]["validated_sql"][0]) >= 484
        run1_id = r1["last_run"]["run_id"]

        r2 = _turn(client, headers, text="Show missing_col from school", auto_discover=False)
        assert r2["last_failed_run"] is not None
        assert r2["last_failed_run"]["status"] == "failed"
        # Failed run must NOT replace session.last_run
        assert r2["last_run"]["run_id"] == run1_id
        assert r2["last_run"]["validated_sql"] == [long_sql]

        r3 = _turn(client, headers, text="Show roll numbers from school", auto_discover=False)
        assert r3["last_run"]["result"]["rows"] == [[50], [125], [250]]

        intent_calls = [payload for schema, payload in model.calls if schema is IntentResult]
        history_text = "\n".join(m["content"] for m in intent_calls[-1]["recent_messages"])
        assert f"[sql={long_sql}]" in history_text


def test_r5_3_two_step_zero_row_propagation_and_empty_sql_data_question_fails(school):
    # Part A: Two-step read where 2nd query returns 0 rows
    model_two_step = _ExactQueueModel([
        IntentResult(intent="data_question", requested_db="school"),
        *v2_interp("List all students then check for Nobody"),
        PlanResult(steps=[
            Step(id=1, kind="sql", description="List all student names", target_entity="students", result_name="all_students"),
            Step(id=2, kind="sql", description="Find students named Nobody", target_entity="students", result_name="nobody_students"),
        ]),
        SqlResult(statements=["SELECT id, name FROM students ORDER BY id"]),
        SqlResult(statements=["SELECT id, name FROM students WHERE name = 'Nobody'"]),
    ])
    with _client_for(model_two_step) as client:
        headers = _open_workspace(client)
        reply = _turn(client, headers, text="List all students then check for Nobody", auto_discover=False)
        last_run = reply["last_run"]
        assert last_run["status"] == "done"
        assert len(last_run["result_sets"]) == 2
        assert last_run["result_sets"][0]["rows"] == [[1, "Ana"], [2, "Ben"], [3, "Cleo"]]
        assert last_run["result_sets"][0]["execution_status"] == "ok"
        assert last_run["result_sets"][1]["rows"] == []
        assert last_run["result_sets"][1]["execution_status"] == "zero_row_success"
        # Primary result updated to the 0-row 2nd query rather than keeping Step 1's rows
        assert last_run["result"]["columns"] == ["id", "name"]
        assert last_run["result"]["rows"] == []
        assert last_run["execution_status"] == "zero_row_success"

    # Part B1: "Tell me about the tables with student Ana" must NOT return status="done", sql=[] schema explanation
    model_empty_sql = _ExactQueueModel([
        IntentResult(intent="data_question", requested_db="school"),
        PlanResult(steps=[Step(id=1, kind="sql", description="Find Ana", target_entity="students")]),
        SqlResult(statements=[]),
    ])
    graph = build_graph(InMemorySaver(), model_empty_sql)
    out_b1 = graph.invoke(
        new_turn_state("Tell me about the tables with student Ana", "school"),
        thread_config("r5-3-b1"),
    )
    assert out_b1["status"] == "failed"
    assert out_b1.get("db_action") != "explain_schema"

    # Part B2: "Explain which students have roll_number 50" under model outage must NOT become schema explanation
    model_err = _ExactQueueModel([OutputParserException("Simulated model error")])
    graph_err = build_graph(InMemorySaver(), model_err)
    out_b2 = graph_err.invoke(
        new_turn_state("Explain which students have roll_number 50", "school"),
        thread_config("r5-3-b2"),
    )
    assert out_b2["status"] == "failed"
    assert out_b2.get("db_action") != "explain_schema"
    assert not (out_b2["status"] == "done" and not out_b2.get("step_sql"))


def test_r5_4_pending_write_casual_acks_do_not_approve_and_no_frontend_regex(school, scripted_model):
    model = scripted_model([
        IntentResult(intent="db_task", requested_db="school"),
        PlanResult(steps=[Step(
            id=1,
            kind="sql",
            description="Delete student 1",
            write_actions=[WriteAction(operation="DELETE", object_name="students")],
        )]),
        SqlResult(statements=["DELETE FROM students WHERE id = 1"]),
    ])
    with _client_for(model) as client:
        headers = _open_workspace(client)
        paused = _turn(client, headers, text="Delete student 1 from school", auto_discover=False)
        pending = paused["pending"]
        assert pending and pending["type"] == "confirm"
        assert pending["plan_hash"]
        assert pending["revision"] == 0

        for ack_text, decision in [("ok", None), ("sure", "discuss")]:
            resp = client.post(
                "/api/session/turns",
                headers=headers,
                json={"text": ack_text, "decision": decision, "interrupt_id": pending["id"]},
            )
            assert resp.status_code == 202, resp.text
            body = resp.json()
            assert body["busy"] is False
            assert body["pending"] is not None
            assert body["pending"]["id"] == pending["id"]
            assert body["pending"]["plan_hash"] == pending["plan_hash"]
            assert body["pending"]["revision"] == pending["revision"]
            assert row_count(school, "students") == 3

    conv_src = (config.ROOT / "frontend" / "src" / "Conversation.jsx").read_text(encoding="utf-8")
    assert not re.search(r"ok\|okay\|sure|yes\|yep", conv_src)
    assert "onTurn(text, 'discuss')" in conv_src


def test_r5_5_entity_gate_fast_count_single_replan_and_zero_row_narration(school):
    # 1. Planner wrong entity rejected at gate
    with closing(sqlite3.connect(school)) as conn, conn:
        conn.execute("CREATE TABLE courses (id INTEGER PRIMARY KEY, title TEXT)")
        conn.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, course_id INTEGER REFERENCES courses(id), note TEXT)")
        conn.execute("INSERT INTO courses VALUES (1, 'Physics')")
        conn.execute("INSERT INTO notes VALUES (1, 1, 'math review')")

    wrong_ent_model = _ExactQueueModel([
        IntentResult(intent="data_question"),
        *v2_interp("Which courses are Math courses?"),
        PlanResult(
            requested_entity="courses",
            requested_fact="math courses",
            steps=[Step(id=1, kind="sql", target_entity="notes", description="Read notes mentioning math")],
        ),
    ])
    g1 = build_graph(InMemorySaver(), wrong_ent_model)
    s1 = g1.invoke(new_turn_state("Which courses are Math courses?", "school"), thread_config("r5-5-entity"))
    assert s1["status"] == "failed"
    assert s1["decision_verdict"] == "abstain"
    assert s1["execution_status"] == "cannot_answer"

    # 2. Simple single-table count blocks inspection & keeps counters tight
    count_model = _ExactQueueModel([
        PlanResult(
            inspect_columns=[ColumnInspection(table="students", column="name")],
            steps=[Step(id=1, kind="sql", description="Count students")],
        ),
    ])
    g2 = build_graph(InMemorySaver(), count_model)
    s2 = g2.invoke(new_turn_state("How many students are there?", "school"), thread_config("r5-5-count"))
    assert s2["status"] == "done"
    assert s2["results"]["rows"] == [[3]]
    assert s2["decision_verdict"] == "fast_path_execute"
    assert len(count_model.calls) == 0
    counters2 = s2["telemetry"]["counters"]
    assert counters2["value_inspections"] == 0
    assert counters2["data_statements"] == 1
    assert counters2["actual_model_requests"] <= 1
    assert "JOIN" not in s2["step_sql"][0].upper()

    # 3. Post-inspection replan uses max_attempts=1 (1 actual attempt even on malformed output)
    v2_extra = 2 if config.NEW_FLOW else 0
    replan_model = _ExactQueueModel([
        IntentResult(intent="data_question"),
        *v2_interp("Find students named Ana"),
        PlanResult(inspect_columns=[ColumnInspection(table="students", column="name", match_values=["Ana"])]),
        OutputParserException("Malformed replan JSON"),
    ])
    g3 = build_graph(InMemorySaver(), replan_model)
    s3 = g3.invoke(new_turn_state("Find students named Ana", "school"), thread_config("r5-5-replan"))
    assert s3["status"] == "failed"
    assert s3["stop_reason"] == "model_error"
    assert len(replan_model.calls) == 3 + v2_extra
    assert s3["telemetry"]["counters"]["actual_model_requests"] == 3 + v2_extra
    assert s3["telemetry"]["counters"]["model_retries"] == 0

    # 4. Response layer rejects injected claim contradicting zero returned rows
    zero_row_model = _ExactQueueModel([
        IntentResult(intent="data_question"),
        *v2_interp("Explain which students are named Mars"),
        PlanResult(
            requested_entity="students",
            steps=[Step(id=1, kind="sql", description="Count students named Mars", target_entity="students", explain_result=True)],
        ),
        SqlResult(statements=["SELECT id, name FROM students WHERE name = 'Mars'"]),
        ResponseResult(message="There are 42 students named Mars in the table."),
    ])
    g4 = build_graph(InMemorySaver(), zero_row_model)
    s4 = g4.invoke(new_turn_state("Explain which students are named Mars", "school"), thread_config("r5-5-zero-narration"))
    assert s4["status"] == "done"
    assert s4["execution_status"] == "zero_row_success"
    assert s4["telemetry"]["narration_error"] is None
    assert len(zero_row_model.calls) == 3 + v2_extra
    assert "42" not in s4["final_message"]
    assert "0 rows" in s4["final_message"]
