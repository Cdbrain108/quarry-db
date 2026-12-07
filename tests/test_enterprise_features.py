import io
import sqlite3
from contextlib import closing

from fastapi.testclient import TestClient
from openpyxl import Workbook

import config
from agent.schemas import IntentResult, PlanResult, SqlResult, Step
from db.manager import create_database, database_path
from tests.test_web_api import client_for, get, open_workspace, post, turn


def test_upload_sqlite_db_file_and_query_zero_copy(scripted_model, tmp_path):
    src_dir = tmp_path / "_external_src"
    src_dir.mkdir()
    external = src_dir / "external_hr.db"
    with closing(sqlite3.connect(external)) as conn, conn:
        conn.execute("CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT, email TEXT, dept TEXT)")
        conn.executemany(
            "INSERT INTO employees VALUES (?, ?, ?, ?)",
            [(1, "Maya Chen", "maya@acme.io", "Eng"), (2, "Noah Diaz", "noah@acme.io", "Sales")],
        )

    model = scripted_model([
        IntentResult(intent="data_question"),
        PlanResult(steps=[Step(id=1, kind="sql", description="Count employees")]),
        SqlResult(statements=["SELECT COUNT(*) AS cnt FROM employees"]),
    ])
    with client_for(model) as client:
        headers = open_workspace(client)
        uploaded = post(
            client,
            headers,
            "imports",
            files=[("files", ("company_hr.db", external.read_bytes(), "application/octet-stream"))],
        )
        assert uploaded["session"]["active_db"] == "company_hr"
        assert uploaded["tables"][0]["name"] == "employees"
        assert uploaded["tables"][0]["rows"] == 2
        reply = turn(client, headers, text="How many employees are there?")
        assert reply["last_run"]["result"]["rows"] == [[2]]


def test_federated_cross_db_join_and_autonomous_discovery(scripted_model):
    # Create two separate databases sharing email / customer attributes
    cust_db = create_database("customers_db")
    with closing(sqlite3.connect(cust_db)) as conn, conn:
        conn.execute("CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT, email TEXT, tier TEXT)")
        conn.executemany(
            "INSERT INTO customers VALUES (?, ?, ?, ?)",
            [(1, "Maya Chen", "maya@acme.io", "Enterprise"), (2, "Theo Brooks", "theo@acme.io", "Pro")],
        )

    emp_db = create_database("employees_db")
    with closing(sqlite3.connect(emp_db)) as conn, conn:
        conn.execute("CREATE TABLE employees (employee_id INTEGER PRIMARY KEY, full_name TEXT, email TEXT, role TEXT)")
        conn.executemany(
            "INSERT INTO employees VALUES (?, ?, ?, ?)",
            [(10, "Maya Chen", "maya@acme.io", "Staff Engineer"), (11, "Ari Patel", "ari@acme.io", "PM")],
        )

    model = scripted_model([
        IntentResult(intent="data_question"),
        PlanResult(steps=[Step(id=1, kind="sql", description="Join customers and employees on email")]),
        SqlResult(
            statements=[
                "SELECT c.name, c.tier, e.role FROM customers_db.customers AS c "
                "JOIN employees_db.employees AS e ON c.email = e.email"
            ]
        ),
    ])
    with client_for(model) as client:
        headers = open_workspace(client)
        # No tables/databases selected manually -> autonomous discovery picks both DBs!
        reply = turn(
            client,
            headers,
            text="Find customers who are also employees with their tier and role",
            auto_discover=True,
        )
        assert reply["last_run"]["status"] == "done"
        assert set(reply["last_run"]["federated_dbs"]) == {"customers_db", "employees_db"}
        assert reply["last_run"]["result"]["rows"] == [["Maya Chen", "Enterprise", "Staff Engineer"]]
        assert reply["last_run"]["guardian_report"]["isolation_guardian"]["status"] == "verified"


def test_volume_guardian_escalates_bulk_write_to_hitl(monkeypatch, scripted_model):
    monkeypatch.setattr(config, "BULK_WRITE_CONFIRM_THRESHOLD", 2)
    db_path = create_database("bulk_db")
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, status TEXT)")
        conn.executemany("INSERT INTO items VALUES (?, ?)", [(1, "old"), (2, "old"), (3, "old")])

    from agent.schemas import WriteAction

    model = scripted_model([
        IntentResult(intent="db_task"),
        PlanResult(steps=[
            Step(
                id=1,
                kind="sql",
                description="Update all active items",
                write_actions=[WriteAction(operation="UPDATE", object_name="items")],
            )
        ]),
        SqlResult(statements=["UPDATE items SET status = 'archived' WHERE id >= 1"]),
    ])
    with client_for(model) as client:
        headers = open_workspace(client)
        assert client.put("/api/session/database", headers=headers, json={"database": "bulk_db"}).is_success
        paused = turn(client, headers, text="Archive items with id >= 1")
        assert paused["pending"] is not None and paused["pending"]["type"] == "confirm"
        assert paused["pending"]["guardian_report"]["volume_guardian"]["status"] == "escalated"


def test_argus_analyst_and_multi_session_management():
    with client_for(None) as client:
        headers = open_workspace(client)
        assert post(client, headers, "sample")["active_db"] == "retail_demo"
        post(client, headers, "sample/report")
        analyzed = post(client, headers, "argus/analyze", json={})
        assert analyzed["argus_report"]["health"]["score"] > 0
        assert len(analyzed["argus_report"]["charts"]) >= 1

        asked = post(client, headers, "argus/ask", json={"question": "Check data health and outliers"})
        assert asked["messages"][-1]["argus"] is True
        assert "Health Score" in asked["messages"][-1]["text"]

        second = client.post("/api/sessions", json={"title": "Second investigation"})
        assert second.status_code == 201
        sessions_list = client.get("/api/sessions").json()["sessions"]
        assert len(sessions_list) >= 2


def test_explain_schema_and_relationships_without_sql_error(scripted_model):
    db_path = create_database("supply_chain")
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id))")

    with client_for(scripted_model([])) as client:
        headers = open_workspace(client)
        reply = turn(client, headers, text="what is that database is all about and how they are related?")
        last_msg = reply["messages"][-1]
        assert last_msg["status"] == "done"
        assert "orders.customer_id" in last_msg["text"]
        assert "customers.id" in last_msg["text"]

