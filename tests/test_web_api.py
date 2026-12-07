from io import BytesIO
from time import monotonic, sleep
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook

from agent.schemas import IntentResult, PlanResult, SqlResult, Step, WriteAction
from db import supabase
from db.backends.postgres_backend import PostgresBackend
from db.inspector import row_count
from web.api import create_app


def client_for(model):
    return TestClient(create_app(model), base_url="http://localhost")


def open_workspace(client):
    response = client.post("/api/session")
    assert response.status_code == 201, response.text
    return {"X-Workspace-Session": response.json()["id"]}


def post(client, headers, path, **kwargs):
    response = client.post(f"/api/{path}", headers=headers, **kwargs)
    assert response.is_success, response.text
    return response.json()


def get(client, headers, path, **kwargs):
    response = client.get(f"/api/{path}", headers=headers, **kwargs)
    assert response.is_success, response.text
    return response.json()


def turn(client, headers, **payload):
    started = post(client, headers, "session/turns", json=payload)
    assert started["busy"]
    deadline = monotonic() + 5
    while monotonic() < deadline:
        if not get(client, headers, "session/activity")["busy"]:
            return get(client, headers, "session")
        sleep(0.01)
    pytest.fail("The workspace did not finish the turn")


def test_sample_shows_schema_rows_and_sql_without_a_model(scripted_model):
    model = scripted_model([])
    with client_for(model) as client:
        headers = open_workspace(client)
        assert post(client, headers, "sample")["active_db"] == "retail_demo"
        report = post(client, headers, "sample/report")["last_run"]
        assert report["result"]["rows"] == [["Lighting", 6, 729.0], ["Accessories", 11, 510.0], ["Stationery", 16, 340.0]]
        assert "JOIN products" in report["sql"][0]
        catalog = get(client, headers, "explorer")
        assert [item["name"] for item in catalog["relations"]] == ["customers", "orders", "products"]
        assert get(client, headers, "explorer/rows", params={"database": "retail_demo", "table": "orders"})["rows"][0][3] == 2
        assert get(client, headers, "explorer/count", params={"database": "retail_demo", "table": "orders"}) == {"count": 12}
        reply = turn(client, headers, text="Show tables")
        assert "`orders`" in reply["messages"][-1]["text"]
        assert not model.calls


def test_approval_and_clarification_survive_api_round_trips(school, scripted_model):
    task = PlanResult(steps=[Step(id=1, kind="sql", description="Delete Ana's row", write_actions=[
        WriteAction(operation="DELETE", object_name="students"),
    ])])
    model = scripted_model([
        IntentResult(intent="db_task"), PlanResult(questions=["Which student?"]),
        task, SqlResult(statements=["DELETE FROM students WHERE id = 1"]),
    ])
    with client_for(model) as client:
        headers = open_workspace(client)
        assert client.put("/api/session/database", headers=headers, json={"database": "school"}).is_success
        clarification = turn(client, headers, text="Delete a student")["pending"]
        assert clarification["questions"] == ["Which student?"]
        review = turn(client, headers, text="Ana", interrupt_id=clarification["id"])["pending"]
        assert review["statements"] == ["DELETE FROM students WHERE id = 1"]
        assert row_count(school, "students") == 3
        assert not get(client, open_workspace(client), "session")["pending"]
        stale = client.post("/api/session/turns", headers=headers, json={"decision": "approve", "interrupt_id": clarification["id"]})
        assert stale.status_code == 409
        approval = {"decision": "approve", "interrupt_id": review["id"], "request_id": "approve-once"}
        approved = turn(client, headers, **approval)
        assert approved["pending"] is None and approved["last_run"]["status"] == "done"
        assert post(client, headers, "session/turns", json=approval) == approved
        assert row_count(school, "students") == 2


def test_imports_are_atomic_and_queryable(scripted_model, workspace):
    model = scripted_model([
        IntentResult(intent="data_question"), PlanResult(steps=[Step(id=1, kind="sql", description="Sum order amounts")]),
        SqlResult(statements=["SELECT SUM(amount) AS total FROM orders"]),
    ])
    book = Workbook()
    book.active.title = "Month totals"
    book.active.append(["Period", "Sales"])
    book.active.append(["January", 15.5])
    book.create_sheet("Notes").append(["Memo"])
    spreadsheet = BytesIO()
    book.save(spreadsheet)
    orders = ("files", ("orders.csv", b"Order ID,Amount\n0007,4\n0008,8.5\n", "text/csv"))
    with client_for(model) as client:
        headers = open_workspace(client)
        invalid = client.post("/api/imports", headers=headers, files=[orders, ("files", ("bad.json", b"{}"))])
        assert invalid.status_code == 422
        assert not list(workspace.glob("*.db")) and get(client, headers, "session")["active_db"] is None
        imported = post(client, headers, "imports", files=[
            orders, ("files", ("products.tsv", b"sku\tname\n9\tStand\n")),
            ("files", ("customers.json", b'[{"Name":"Ada","Active":true}]')),
            ("files", ("report.xlsx", spreadsheet.getvalue())),
        ])
        assert imported["session"]["active_db"] == "orders"
        assert [table["name"] for table in imported["tables"]] == ["orders", "products", "customers", "month_totals", "notes"]
        rows = get(client, headers, "explorer/rows", params={"database": "orders", "table": "orders"})
        assert rows["columns"] == ["order_id", "amount"] and rows["rows"] == [["0007", 4.0], ["0008", 8.5]]
        assert turn(client, headers, text="What is the total order amount?")["last_run"]["result"]["rows"] == [[12.5]]
        assert post(client, headers, "imports", files=[orders])["session"]["active_db"] == "orders_2"


def test_supabase_source_and_explorer_use_the_shared_adapter(monkeypatch, scripted_model):
    target = "supabase:agent_data"
    report = SimpleNamespace(write_access=True, mode="readwrite", missing_read_grants=[])
    monkeypatch.setattr(supabase, "get_url", lambda: "postgresql://unused")
    monkeypatch.setenv("DB_SCHEMA", "agent_data")
    monkeypatch.setattr(PostgresBackend, "inspect_source", lambda self, database: (report, {"items": {
        "kind": "table", "columns": [{"name": "id", "type": "bigint", "pk": 1}], "foreign_keys": [],
    }}))
    monkeypatch.setattr(PostgresBackend, "read_table", lambda self, database, table, limit: (["id"], [(2**60,)]))
    with client_for(scripted_model([])) as client:
        headers = open_workspace(client)
        selected = client.put("/api/session/source", headers=headers, json={"backend": "postgres"})
        assert selected.is_success and selected.json()["active_db"] == target
        catalog = get(client, headers, "explorer")
        assert catalog["access"] == "Read/write" and catalog["relations"][0]["name"] == "items"
        rows = get(client, headers, "explorer/rows", params={"database": target, "table": "items"})
        assert rows["rows"] == [[str(2**60)]]
        assert post(client, headers, "sample")["backend"] == "sqlite"


def test_explorer_catalog_lists_all_databases_and_row_counts(school, scripted_model):
    with client_for(scripted_model([])) as client:
        headers = open_workspace(client)
        assert post(client, headers, "sample")["active_db"] == "retail_demo"
        catalog = get(client, headers, "explorer/catalog")
        by_name = {db["name"]: db for db in catalog["databases"]}
        assert set(by_name) == {"retail_demo", "school"}
        retail_tables = {rel["name"]: rel["row_count"] for rel in by_name["retail_demo"]["relations"]}
        assert retail_tables == {"customers": 5, "orders": 12, "products": 6}
        school_tables = {rel["name"]: rel["row_count"] for rel in by_name["school"]["relations"]}
        assert school_tables == {"students": 3}


def test_turn_scopes_schema_to_selected_tables_and_routes_checked_db(school, scripted_model):
    model = scripted_model([
        IntentResult(intent="data_question"),
        PlanResult(steps=[Step(id=1, kind="sql", description="Count selected students")]),
        SqlResult(statements=["SELECT COUNT(*) AS total FROM students"]),
    ])
    with client_for(model) as client:
        headers = open_workspace(client)
        assert post(client, headers, "sample")["active_db"] == "retail_demo"
        reply = turn(
            client,
            headers,
            text="How many students exist?",
            selected_databases=["retail_demo", "school"],
            selected_context={"retail_demo": ["orders"], "school": ["students"]},
        )
        assert reply["last_run"]["database"] == "school"
        assert reply["last_run"]["result"]["rows"] == [[3]]
        plan_call = next(payload for schema, payload in model.calls if schema is PlanResult)
        sql_call = next(payload for schema, payload in model.calls if schema is SqlResult)
        assert list(plan_call["schema"].keys()) == ["students"]
        assert list(sql_call["schema"].keys()) == ["students"]


def test_conversation_memory_persists_sql_and_errors_across_followups(school, scripted_model):
    model = scripted_model([
        IntentResult(intent="data_question", requested_db="school"),
        PlanResult(steps=[Step(id=1, kind="sql", description="Count students")]),
        SqlResult(statements=["SELECT COUNT(*) AS total FROM students"]),
        RuntimeError("Simulated model outage"),
        IntentResult(intent="data_question"),
        PlanResult(steps=[Step(id=1, kind="sql", description="Show previous query rows")]),
        SqlResult(statements=["SELECT id, name FROM students ORDER BY id"]),
    ])
    with client_for(model) as client:
        headers = open_workspace(client)
        r1 = turn(client, headers, text="How many students exist in school?")
        assert r1["last_run"]["result"]["rows"] == [[3]]

        r2 = turn(client, headers, text="That failed turn")
        err_text = r2["messages"][-1]["text"].lower()
        assert "could not" in err_text or "couldn" in err_text or "outage" in err_text

        r3 = turn(client, headers, text="Show me those student names")
        assert len(r3["last_run"]["result"]["rows"]) == 3

        intent_calls = [payload for schema, payload in model.calls if schema is IntentResult]
        last_history = intent_calls[-1]["recent_messages"]
        joined = "\n".join(f"{m['role']}: {m['content']}" for m in last_history)
        assert "[db=school]" in joined
        assert "SELECT COUNT(*) AS total FROM students" in joined
        assert "That failed turn" in joined


def test_chat_revision_feedback_during_confirm_replans_and_executes(school, scripted_model):
    model = scripted_model([
        IntentResult(intent="db_task", requested_db="school"),
        PlanResult(steps=[Step(id=1, kind="sql", description="Delete all students",
                               write_actions=[WriteAction(operation="DELETE", object_name="students")])]),
        SqlResult(statements=["DELETE FROM students"]),
        PlanResult(steps=[Step(id=1, kind="sql", description="Delete only student 2",
                               write_actions=[WriteAction(operation="DELETE", object_name="students")])]),
        SqlResult(statements=["DELETE FROM students WHERE id = 2"]),
    ])
    with client_for(model) as client:
        headers = open_workspace(client)
        paused = turn(client, headers, text="delete students from school")
        assert paused["pending"] and paused["pending"]["type"] == "confirm"

        revised = turn(
            client,
            headers,
            text="delete only id = 2",
            decision="revise",
            interrupt_id=paused["pending"]["id"],
        )
        assert revised["pending"] and revised["pending"]["type"] == "confirm"
        assert revised["pending"]["statements"] == ["DELETE FROM students WHERE id = 2"]

        done = turn(
            client,
            headers,
            text="",
            decision="approve",
            interrupt_id=revised["pending"]["id"],
        )
        assert done["pending"] is None
        assert row_count(school, "students") == 2


def test_offline_fallback_handles_schema_and_tables_during_model_outage(school, scripted_model):
    model = scripted_model([
        RuntimeError("Simulated outage during intent"),
        RuntimeError("Simulated outage during overview"),
    ])
    with client_for(model) as client:
        headers = open_workspace(client)
        tables_reply = turn(client, headers, text="Can you please tell me which tables exist in school?")
        assert "students" in tables_reply["messages"][-1]["text"]

        overview_reply = turn(client, headers, text="Overview of this dataset please")
        assert "students" in overview_reply["messages"][-1]["text"]



