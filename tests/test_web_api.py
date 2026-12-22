import sqlite3
from contextlib import closing
from io import BytesIO
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook

from agent.schemas import ColumnInspection, IntentResult, PlanResult, ReadExplanation, ResultCell, SqlResult, Step, WriteAction
from agent.spec_schemas import Interpretation
import config
from db import supabase
from db.backends.postgres_backend import PostgresBackend
from db.inspector import row_count
from tests.conftest import v2_interp
from web.api import create_app


def client_for(model):
    return TestClient(create_app(model), base_url="http://localhost")


def open_workspace(client):
    response = client.post("/api/session")
    assert response.status_code == 201, response.text
    return {"X-Workspace-Session": response.json()["id"]}


def test_browser_preflight_allows_workspace_headers_and_session_edits(monkeypatch, scripted_model):
    origin = "https://quarry.example"
    monkeypatch.setenv("ALLOWED_ORIGINS", origin)
    with client_for(scripted_model([])) as client:
        response = client.options("/api/sessions/example", headers={
            "Origin": origin,
            "Access-Control-Request-Method": "PATCH",
            "Access-Control-Request-Headers": "Authorization,Content-Type,X-Workspace-Owner,X-Workspace-Session,X-Workspace-View",
        })
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == origin


def post(client, headers, path, **kwargs):
    response = client.post(f"/api/{path}", headers=headers, **kwargs)
    assert response.is_success, response.text
    return response.json()


def get(client, headers, path, **kwargs):
    response = client.get(f"/api/{path}", headers=headers, **kwargs)
    assert response.is_success, response.text
    return response.json()


def review_fields(card):
    return {'interrupt_id': card['id'], 'plan_hash': card['plan_hash'], 'revision': card['revision'], 'database': card['database']}


def turn(client, headers, **payload):
    started = post(client, headers, "session/turns", json=payload)
    assert started["busy"]
    deadline = monotonic() + 12
    while monotonic() < deadline:
        if not get(client, headers, "session/activity")["busy"]:
            return get(client, headers, "session")
        sleep(0.01)
    pytest.fail("The workspace did not finish the turn")


def test_readonly_service_refuses_source_changes_before_review(school, scripted_model, monkeypatch):
    from tests.test_review_recovery import delete_plan

    monkeypatch.setenv('DB_MODE', 'read')
    model = scripted_model([IntentResult(intent='db_task', requested_db='school'), *delete_plan()])
    with client_for(model) as client:
        headers = open_workspace(client)
        for path, options in [('imports', {'files': [('files', ('notes.csv', b'label\nhello'))]}),
                              ('imports', {'files': [('files', ('copy.db', school.read_bytes()))]}), ('sample', {})]:
            response = client.post(f'/api/{path}', headers=headers, **options)
            assert response.status_code == 403 and 'read-only' in response.json()['detail']
        for text in ['Delete student 1 from school', 'Create database new_db']:
            out = turn(client, headers, text=text)
            assert out['pending'] is None and 'read-only' in out['last_failed_run']['error']
        assert not any(schema is SqlResult for schema, _ in model.calls)
    assert list(school.parent.glob('*.db')) == [school] and row_count(school, 'students') == 3
    assert not (school.parent / 'trusted_metrics.json').exists()


def test_existing_sample_is_readable_without_provisioning_metadata(scripted_model, monkeypatch):
    from db.demo import load_sample

    load_sample()
    glossary = config.WORKSPACE_DIR / 'trusted_metrics.json'
    glossary.unlink()
    monkeypatch.setenv('DB_MODE', 'read')
    with client_for(scripted_model([])) as client:
        headers = open_workspace(client)
        assert post(client, headers, 'sample')['active_db'] == 'retail_demo'
        report = post(client, headers, 'sample/report')['last_run']
    assert report['result_sets'][0]['rows'] == [['Lighting', 6, 729.0], ['Accessories', 11, 510.0], ['Stationery', 16, 340.0]]
    assert not glossary.exists()


def test_sample_shows_schema_rows_and_sql_without_a_model(scripted_model):
    model = scripted_model([])
    with client_for(model) as client:
        headers = open_workspace(client)
        assert post(client, headers, "sample")["active_db"] == "retail_demo"
        report = post(client, headers, "sample/report")["last_run"]
        assert report["result"]["rows"] == [["Lighting", 6, 729.0], ["Accessories", 11, 510.0], ["Stationery", 16, 340.0]]
        assert report['result_sets'][0]['engine'] == 'sqlite'
        assert report['actual_engine_sql'] == [report['result_sets'][0]['sql']]
        assert "JOIN products" in report["sql"][0]
        catalog = get(client, headers, "explorer")
        assert [item["name"] for item in catalog["relations"]] == ["customers", "orders", "products"]
        assert get(client, headers, "explorer/rows", params={"database": "retail_demo", "table": "orders"})["rows"][0][3] == 2
        assert get(client, headers, "explorer/count", params={"database": "retail_demo", "table": "orders"}) == {"count": 12}
        reply = turn(client, headers, text="Show tables")
        assert "`orders`" in reply["messages"][-1]["text"]
        assert not model.calls


def test_sample_run_approval_uses_recorded_fingerprint_after_source_change(scripted_model):
    from agent.memory_store import retrieve_examples

    model = scripted_model([])
    with client_for(model) as client:
        headers = open_workspace(client)
        post(client, headers, "sample")
        report = post(client, headers, "sample/report")["last_run"]
        run_id, fingerprint = report["run_id"], report["db_fingerprint"]
        assert fingerprint
        assert client.post(f"/api/session/runs/{'0' * 32}/approve", headers=headers).status_code == 404

        # Approval binds the run's recorded source/fingerprint, not the current selection.
        assert client.put("/api/session/database", headers=headers, json={"database": None}).is_success
        approved = post(client, headers, f"session/runs/{run_id}/approve")
        assert approved == {"approved": True, "run_id": run_id, "database": "retail_demo"}

        hits = retrieve_examples("retail_demo", "Sample sales by product category", db_fingerprint=fingerprint)
        assert len(hits) == 1 and "JOIN products" in hits[0]["validated_sql"]
        assert retrieve_examples("retail_demo", "Sample sales by product category", db_fingerprint="stale") == []


def test_browser_activity_delivers_finished_session_without_old_result_rows(scripted_model):
    model = scripted_model([])
    with client_for(model) as client:
        headers = open_workspace(client)
        compact = {**headers, "X-Workspace-View": "compact"}
        post(client, compact, "sample")
        for _ in range(3):
            assert turn(client, compact, text="How many orders are there?")["last_run"]["result"]["rows"] == [[12]]

        full = client.get("/api/session", headers=headers)
        lean = client.get("/api/session", headers=compact)
        assert len(full.json()["run_history"]) == 3
        assert "run_history" not in lean.json() and "last_failed_run" not in lean.json()
        assert full.json()["last_run"]["result_sets"] == lean.json()["last_run"]["result_sets"]
        previous = full.json()["run_history"][0]
        message = next(m for m in lean.json()["messages"] if m.get("run_id") == previous["run_id"])
        assert message["result_previews"][0]["rows"] == [[12]]
        assert get(client, compact, 'session/runs/' + previous['run_id'])['result_sets'] == previous['result_sets']
        other = open_workspace(client)
        assert client.get('/api/session/runs/' + previous['run_id'], headers=other).status_code == 404
        assert len(lean.content) < len(full.content)
        finished = get(client, compact, "session/activity", params={"include_session": True})
        assert finished["busy"] is False and finished["session"] == lean.json()
        assert "session" not in get(client, headers, "session/activity")
        assert not model.calls


def test_only_filter_uses_same_chat_and_same_database_revision(school, scripted_model):
    model = scripted_model([])
    with client_for(model) as client:
        headers = open_workspace(client)
        assert client.put('/api/session/database', headers=headers, json={'database': 'school'}).is_success
        first = turn(client, headers, text='How many students are there?')['last_run']
        assert first['result']['rows'] == [[3]] and first['db_fingerprint']
        fragment = 'Only students with roll_number above 100.'
        fresh = turn(client, open_workspace(client), text=fragment)['run_history'][-1]
        assert fresh['execution_status'] == 'cannot_answer' and not fresh['referenced_run_ids']
        with closing(sqlite3.connect(school)) as db, db:
            db.execute('UPDATE students SET roll_number = 120 WHERE id = 1')
        changed = turn(client, headers, text=fragment)['run_history'][-1]
        assert changed['execution_status'] == 'cannot_answer' and not changed['actual_engine_sql']
        post(client, headers, 'sample')
        switched = turn(client, headers, text=fragment)['run_history'][-1]
        assert switched['execution_status'] == 'cannot_answer' and not switched['referenced_run_ids']
        pivot = turn(client, headers, text='How many orders are there?')['last_run']
        assert pivot['result']['rows'] == [[12]] and not pivot['referenced_run_ids']
        assert not model.calls


def test_queued_turn_reports_active_time_up_to_final_message(school, scripted_model, monkeypatch):
    from web import session_store

    release = Event()
    serialize = session_store.serialize_workspace
    presentation = []

    def serialize_result(session):
        payload = serialize(session)
        if not session.busy and session.last_run:
            sleep(.16)  # Preparing the durable response also holds up publication.
            presentation.append(monotonic())
        return payload

    monkeypatch.setenv('QUARRY_PERSIST_SESSIONS', '1')
    monkeypatch.setattr(session_store, 'serialize_workspace', serialize_result)
    with client_for(scripted_model([])) as client:
        headers = open_workspace(client)
        assert client.put('/api/session/database', headers=headers, json={'database': 'school'}).is_success
        manager = client.app.state.workspaces
        blockers = [manager.executor.submit(release.wait, 5) for _ in range(manager.executor._max_workers)]
        try:
            started = post(client, headers, 'session/turns', json={'text': 'How many students are there?'})
            accepted = monotonic()
            assert started['busy'] and get(client, headers, 'session/activity')['active_stage'] == 'Request queued'
            sleep(.12)
        finally:
            release.set()
        for future in blockers:
            future.result(timeout=5)
        manager.find(headers['X-Workspace-Session']).worker.result(timeout=8)
        session = get(client, headers, 'session')
        run = session['last_run']
        assert run['result']['rows'] == [[3]]
        elapsed = run['timings']['total_active_ms']
        assert elapsed >= (presentation[0] - accepted) * 1000 - 2
        assert elapsed == session['timings']['total_active_ms'] == session['messages'][-1]['timings']['total_active_ms']
        stored, = manager.store.load_all(headers['X-Workspace-Session'])
        assert all(record['timings']['total_active_ms'] == elapsed for record in
                   (stored, stored['messages'][-1], stored['run_history'][-1], stored['last_run']))


def test_catalog_revision_changes_after_database_creation_and_stays_stable_for_reads(scripted_model):
    with client_for(scripted_model([])) as client:
        headers = open_workspace(client)
        card = turn(client, headers, text='Create database catalog_sync')['pending']
        created = turn(client, headers, decision='approve', **review_fields(card))
        assert created["active_db"] == "catalog_sync"
        assert created["catalog_revision"] == 1
        assert turn(client, headers, text="Show tables")["catalog_revision"] == 1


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
        approval = {'decision': 'approve', **review_fields(review), 'request_id': 'approve-once'}
        approved = turn(client, headers, **approval)
        assert approved["pending"] is None and approved["last_run"]["status"] == "done"
        assert post(client, headers, "session/turns", json=approval) == approved
        assert row_count(school, "students") == 2


def test_imports_are_atomic_and_queryable(scripted_model, workspace):
    model = scripted_model([
        IntentResult(intent="data_question"), *v2_interp("What is the total order amount?"),
        PlanResult(steps=[Step(id=1, kind="sql", description="Sum order amounts")]),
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
        *v2_interp("Show student names and roll numbers"),
        PlanResult(steps=[Step(id=1, kind="sql", description="List selected student names and roll numbers")]),
        SqlResult(statements=["SELECT name, roll_number FROM students ORDER BY id"]),
    ])
    with client_for(model) as client:
        headers = open_workspace(client)
        assert post(client, headers, "sample")["active_db"] == "retail_demo"
        reply = turn(
            client,
            headers,
            text="Show student names and roll numbers",
            selected_databases=["retail_demo", "school"],
            selected_context={"retail_demo": ["orders"], "school": ["students"]},
        )
        assert reply["last_run"]["database"] == "school"
        assert reply["last_run"]["result"]["rows"] == [["Ana", 50], ["Ben", 125], ["Cleo", 250]]
        plan_call = next(payload for schema, payload in model.calls if schema is PlanResult)
        sql_call = next(payload for schema, payload in model.calls if schema is SqlResult)
        assert list(plan_call["schema"].keys()) == ["students"]
        assert list(sql_call["schema"].keys()) == ["students"]


def test_conversation_memory_persists_sql_and_errors_across_followups(school, scripted_model):
    model = scripted_model([
        IntentResult(intent="data_question", requested_db="school"),
        *v2_interp("How many students exist in school?"),
        PlanResult(steps=[Step(id=1, kind="sql", description="Count students")]),
        SqlResult(statements=["SELECT COUNT(*) AS total FROM students"]),
        RuntimeError("Simulated model outage"),
        IntentResult(intent="data_question"),
        *v2_interp("Show me those student names"),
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
            **review_fields(revised['pending']),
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


def test_explain_schema_asks_database_choice_when_multiple_dbs_exist(school, scripted_model):
    with client_for(scripted_model([])) as client:
        headers = open_workspace(client)
        assert post(client, headers, "sample")["active_db"] == "retail_demo"
        assert client.put("/api/session/database", headers=headers, json={"database": None}).is_success
        paused = turn(client, headers, text="Tell me about database please")
        assert paused["pending"] and paused["pending"]["type"] == "clarify"
        assert "database" in paused["pending"]["questions"][0].lower()


def test_planner_checks_values_on_scoped_schema_and_answers_verified_lookup(school, scripted_model):
    with closing(sqlite3.connect(school)) as conn, conn:
        conn.execute("CREATE TABLE service_levels(id INTEGER PRIMARY KEY, label TEXT)")
        conn.execute("CREATE TABLE shipments(id INTEGER PRIMARY KEY, level_id INTEGER REFERENCES service_levels(id))")
        conn.execute("INSERT INTO service_levels VALUES (1, 'Next Day'), (2, 'Standard')")
        conn.execute("INSERT INTO shipments VALUES (1, 1)")
    off = 2 if config.NEW_FLOW else 0
    model = scripted_model([
        IntentResult(intent="data_question"),
        *v2_interp("Do we have any next-day shipments?"),
        PlanResult(inspect_columns=[
            ColumnInspection(table="service_levels", column="label", match_values=["next day", "express"]),
            ColumnInspection(table="students", column="name"),
        ]),
        PlanResult(steps=[Step(id=1, kind="sql", description="Check shipments with next-day service")]),
        SqlResult(statements=[
            "SELECT EXISTS(SELECT 1 FROM shipments s JOIN service_levels l ON l.id=s.level_id "
            "WHERE l.label='Next Day') AS found",
        ]),
    ])
    with client_for(model) as client:
        headers = open_workspace(client)
        result = turn(client, headers, text="Do we have any next-day shipments?",
                      selected_context={"school": ["service_levels", "shipments"]})

    assert result["last_run"]["result"]["rows"] == [[1]]
    v2_schemas = [Interpretation, Interpretation] if config.NEW_FLOW else []
    assert [schema for schema, _ in model.calls] == [IntentResult, *v2_schemas, PlanResult, PlanResult, SqlResult]
    observations = model.calls[2 + off][1]["column_observations"]
    assert observations[0]["values"] == ["Next Day"]
    assert observations[1]["status"] == "outside_visible_schema"
    assert model.calls[3 + off][1]["column_observations"] == observations


def test_missing_evidence_ends_before_sql_generation(school, scripted_model):
    reason = "The student table lacks a country-of-origin field."
    model = scripted_model([IntentResult(intent="data_question"), *v2_interp("Do we have students from India?"), PlanResult(cannot_do_reason=reason)])
    with client_for(model) as client:
        result = turn(client, open_workspace(client), text="Do we have students from India?")

    assert result["pending"] is None
    assert result["messages"][-1]["text"] == reason
    assert result["messages"][-1]["execution_status"] == "cannot_answer"
    assert not result["busy"] and result["active_stage"] is None
    assert result["last_run"] is None
    v2_schemas = [Interpretation, Interpretation] if config.NEW_FLOW else []
    assert [schema for schema, _ in model.calls] == [IntentResult, *v2_schemas, PlanResult]


def test_indirect_ranking_pauses_and_resumes_the_same_result(school, scripted_model):
    model = scripted_model([
        *v2_interp("Show student names with their roll numbers."),
        PlanResult(steps=[Step(id=1, kind="sql", description="List students and their roll numbers")]),
        SqlResult(statements=["SELECT name, roll_number FROM students ORDER BY name"]),
        PlanResult(steps=[Step(id=1, kind="sql", description="Select the highest roll number")]),
        SqlResult(statements=["SELECT name, roll_number FROM students ORDER BY roll_number DESC, name LIMIT 1"]),
    ])
    with client_for(model) as client:
        headers = open_workspace(client)
        first = turn(client, headers, text="Use school. Show student names with their roll numbers.")["last_run"]
        waiting = turn(client, headers, text="Which one did best?")
        question = waiting["pending"]
        assert question["type"] == "clarify" and "roll_number" in question["questions"][0]
        assert not waiting["busy"] and waiting["active_stage"] is None and waiting["stop_reason"] == "clarification_needed"
        assert len(model.calls) == (4 if config.NEW_FLOW else 2)
        result = turn(client, headers, interrupt_id=question["id"], text="Use the highest roll number.")
    run = result["last_run"]
    assert result["pending"] is None and run["result"]["rows"] == [["Cleo", 250]]
    assert run["referenced_run_ids"] == [first["run_id"]] and run["stop_reason"] == "completed"


def test_ranking_a_prior_computed_score_keeps_the_population_and_tie_breaker(school, scripted_model):
    model = scripted_model([
        *v2_interp("Show name and score (roll_number / 150) for students with roll_number < 200"),
        PlanResult(steps=[Step(id=1, kind="sql", description="Compare scores for eligible students")]),
        SqlResult(statements=["SELECT name, roll_number / 150 AS score FROM students WHERE roll_number < 200 ORDER BY name DESC"]),
    ])
    with client_for(model) as client:
        headers = open_workspace(client)
        before = turn(client, headers, text="Use school. Show name and score (roll_number / 150) for students with "
                                            "roll_number < 200, sorted by name descending.")["last_run"]
        assert before["result"]["rows"] == [["Ben", 0], ["Ana", 0]]
        pause = turn(client, headers, text="So which one came out ahead?")["pending"]
        assert "score" in pause["questions"][0]
        after = turn(client, headers, interrupt_id=pause["id"], text=(
            "The student with the highest score from that comparison. Break ties by name ascending. Just name and score, please."
        ))
    assert after["pending"] is None and after["last_run"]["result"]["rows"] == [["Ana", 0]]
    assert after["last_run"]["referenced_run_ids"] == [before["run_id"]]
    v2_schemas = [Interpretation, Interpretation] if config.NEW_FLOW else []
    assert [schema for schema, _ in model.calls] == [*v2_schemas, PlanResult, SqlResult]


@pytest.mark.parametrize("question,reply", [
    ("Which one did best?", "Highest revenue from that comparison. Break ties by category ascending. Just category and revenue, please."),
    ("Which category came out ahead?", "Highest revenue. Break ties by category ascending. Just category and revenue."),
    ("Looking at that comparison, who would you put first?", "Highest revenue; break a tie by category ascending. Give only category and revenue."),
    ("Which category performed the best?", "Use the highest revenue. If tied, take the category first alphabetically. Return only category and revenue."),
    ("Which one did best?", "Highest revenue. Just category and revenue."),
])
def test_ranking_sample_revenue_keeps_the_previous_joined_calculation(scripted_model, question, reply):
    model = scripted_model([])
    with client_for(model) as client:
        headers = open_workspace(client)
        post(client, headers, "sample")
        before = post(client, headers, "sample/report")["last_run"]
        pause = turn(client, headers, text=question)["pending"]
        assert pause and pause["type"] == "clarify"
        assert "revenue" in pause["questions"][0] and "higher or lower" in pause["questions"][0]
        result = turn(client, headers, interrupt_id=pause["id"], text=reply)
    assert result["pending"] is None
    assert result["last_run"]["result"]["columns"] == ["category", "revenue"]
    assert result["last_run"]["result"]["rows"] == [["Lighting", 729.0]]
    assert result["last_run"]["referenced_run_ids"] == [before["run_id"]]
    assert not model.calls


def test_prior_winner_accepts_measure_and_direction_without_extra_instructions(scripted_model):
    model = scripted_model([])
    with client_for(model) as client:
        headers = open_workspace(client)
        post(client, headers, 'sample')
        before = post(client, headers, 'sample/report')['last_run']
        card = turn(client, headers, text='Which one did best?')['pending']
        result = turn(client, headers, interrupt_id=card['id'], text='Highest revenue.')
    run = result['run_history'][-1]
    assert run['run_id'] == result['messages'][-1]['run_id'] != before['run_id']
    assert run['stop_reason'] == 'completed' and run['referenced_run_ids'] == [before['run_id']]
    assert run['result_sets'][0]['rows'] == [['Lighting', 6, 729.0]]
    assert run['result_sets'][0]['engine'] == 'sqlite' and not model.calls


def test_prior_winner_keeps_ties_and_excludes_nulls_without_a_tie_breaker(school, scripted_model):
    with closing(sqlite3.connect(school)) as db, db:
        db.execute('INSERT INTO students VALUES (4, ?, ?)', ('Drew', None))
    model = scripted_model([
        *v2_interp('Show name and score (roll_number / 150) for every student'),
        PlanResult(steps=[Step(id=1, kind='sql', description='Compare scores for all students')]),
        SqlResult(statements=['SELECT name, roll_number / 150 AS score FROM students ORDER BY name']),
    ])
    with client_for(model) as client:
        headers = open_workspace(client)
        before = turn(client, headers, text='Use school. Show name and score (roll_number / 150) for every student.')['last_run']
        pause = turn(client, headers, text='Which one did best?')['pending']
        result = turn(client, headers, interrupt_id=pause['id'], text='Lowest score.')
    run = result['run_history'][-1]
    assert run['referenced_run_ids'] == [before['run_id']] and run['stop_reason'] == 'completed'
    assert sorted(run['result_sets'][0]['rows']) == [['Ana', 0], ['Ben', 0]]


def test_empty_plan_for_a_named_median_proceeds_to_sql(school, scripted_model):
    model = scripted_model([
        *v2_interp("Show the median roll_number of students with roll_number > 50."),
        PlanResult(),
        SqlResult(statements=["WITH ranked AS (SELECT roll_number, ROW_NUMBER() OVER (ORDER BY roll_number) AS pos, "
                              "COUNT(*) OVER () AS n FROM students WHERE roll_number > 50 AND roll_number IS NOT NULL) "
                              "SELECT AVG(roll_number) AS median FROM ranked WHERE pos BETWEEN (n + 1)/2 AND (n + 2)/2"]),
    ])
    with client_for(model) as client:
        checked = turn(client, open_workspace(client),
                       text="Use school. Show the median roll_number of students with roll_number > 50. Ignore NULLs.")
    assert checked["pending"] is None
    assert checked["last_run"]["result"]["rows"] == [[187.5]]


def test_grouped_median_grounds_the_declared_join_and_eligibility_before_generation(school, scripted_model):
    with closing(sqlite3.connect(school)) as connection:
        connection.executescript("""
            CREATE TABLE meters(id INTEGER PRIMARY KEY, meter_code TEXT NOT NULL);
            CREATE TABLE samples(id INTEGER PRIMARY KEY, meter_id INTEGER REFERENCES meters(id),
                                 state TEXT, sampled_at TEXT, magnitude REAL);
            INSERT INTO meters VALUES (1, 'B'), (2, 'A'), (3, 'C');
            INSERT INTO samples VALUES
                (1, 1, 'Accepted', '2026-10-01', 8), (2, 1, 'Accepted', '2026-10-31', 20),
                (3, 1, 'Accepted', '2026-10-02', NULL), (4, 1, 'Rejected', '2026-10-02', 2),
                (5, 1, 'Accepted', '2026-11-01', 99), (6, 2, 'Accepted', '2026-10-02', -5),
                (7, 3, 'Accepted', '2026-10-02', NULL);
        """)
    sql = ("WITH ranked AS (SELECT meter_id, magnitude, "
           "ROW_NUMBER() OVER (PARTITION BY meter_id ORDER BY magnitude) AS pos, "
           "COUNT(*) OVER (PARTITION BY meter_id) AS n FROM samples "
           "WHERE state = 'Accepted' AND sampled_at >= '2026-10-01' AND sampled_at < '2026-11-01' "
           "AND magnitude IS NOT NULL) SELECT m.meter_code, AVG(r.magnitude) AS median FROM ranked r "
           "JOIN meters m ON m.id = r.meter_id WHERE pos BETWEEN (n + 1)/2 AND (n + 2)/2 "
           "GROUP BY m.id ORDER BY m.meter_code")
    # Even a well-formed median is wrong if computed over all meters, or if the month is ignored.
    model = scripted_model([
        SqlResult(statements=[sql.replace("PARTITION BY meter_id", "")]),
        SqlResult(statements=[sql.replace("AND sampled_at < '2026-11-01' ", "")]),
        SqlResult(statements=[sql]),
    ])
    with client_for(model) as client:
        result = turn(client, open_workspace(client), text=(
            "Use school. For each meter with accepted samples in October 2026, return meter_code and median magnitude. "
            "Ignore NULL values. Sort by meter_code ascending."
        ))
    assert result["pending"] is None
    assert result["last_run"]["result"]["rows"] == [["A", -5.0], ["B", 14.0]]
    assert [schema for schema, _ in model.calls] == [SqlResult, SqlResult, SqlResult]


def test_cancel_stalled_planning_settles_while_the_provider_is_still_blocked(school, scripted_model):
    started, release = Event(), Event()
    model = scripted_model([])

    def stall(messages):
        started.set()
        release.wait(8)
        return PlanResult()

    model.with_structured_output = lambda schema, **options: SimpleNamespace(invoke=stall)
    with client_for(model) as client:
        headers = open_workspace(client)
        try:
            post(client, headers, "session/turns", json={"text": "Use school. List student names with roll numbers over 200."})
            assert started.wait(4)
            expected_stage = "Interpreting the question" if config.NEW_FLOW else "Planning the steps"
            assert get(client, headers, "session/activity")["active_stage"] == expected_stage
            post(client, headers, "session/cancel")
            deadline = monotonic() + 2
            while monotonic() < deadline:
                status = get(client, headers, "session/activity", params={"include_session": True})
                if not status["busy"]:
                    break
                sleep(.02)
            assert not status["busy"] and status["active_stage"] is None
            stopped = status["session"]["messages"][-1]
            assert stopped["stop_reason"] == stopped["execution_status"] == stopped["status"] == "cancelled"
            assert status["session"]["pending"] is None and status["counters"]["actual_model_requests"] == (2 if config.NEW_FLOW else 1)
            assert turn(client, headers, text="Use school. How many students are there?")["last_run"]["result"]["rows"] == [[3]]
        finally:
            release.set()


def test_scoped_winner_does_not_rank_a_previous_databases_grid(school, scripted_model):
    with client_for(scripted_model([])) as client:
        headers = open_workspace(client)
        post(client, headers, "sample")
        assert turn(client, headers, text="How many orders are there?")["last_run"]["result"]["rows"] == [[12]]
        assert client.put("/api/session/database", headers=headers, json={"database": "school"}).is_success
        waiting = turn(client, headers, text="So which one came out ahead?")
        question = waiting["pending"]["questions"][0]
        assert "students" in question and "previous result" not in question and "total" not in question


def test_indirect_row_lookup_and_write_route_separately(school, scripted_model):
    model = scripted_model([
        IntentResult(intent="data_question"), *v2_interp("Could you give me a sense of who's in here with roll_number > 200?"),
        PlanResult(steps=[Step(id=1, kind="sql", description="List qualifying students")]),
        SqlResult(statements=["SELECT name FROM students WHERE roll_number > 200"]),
        IntentResult(intent="db_task", requested_db="school"), PlanResult(steps=[Step(id=1, kind="sql", description="Remove Cleo",
                   write_actions=[WriteAction(operation="DELETE", object_name="students")])]),
        SqlResult(statements=["DELETE FROM students WHERE name='Cleo'"]),
    ])
    with client_for(model) as client:
        headers = open_workspace(client)
        assert client.put("/api/session/database", headers=headers, json={"database": "school"}).is_success
        read = turn(client, headers, text="Could you give me a sense of who's in here with roll_number > 200?")
        assert read["pending"] is None and read["last_run"]["result"]["rows"] == [["Cleo"]]
        write = turn(client, headers, text="Use school and please remove Cleo from the students table.")
        assert write["pending"]["type"] == "confirm" and row_count(school, "students") == 3


def test_read_deadline_settles_while_readonly_adapter_is_blocked(school, scripted_model, monkeypatch):
    import config
    from db.backends.sqlite_backend import SQLiteBackend

    started, release = Event(), Event()
    def blocked(self, *args, **kwargs):
        started.set()
        release.wait(8)
        raise TimeoutError("Read timed out")

    monkeypatch.setattr(SQLiteBackend, "preview", blocked)
    monkeypatch.setattr(config, "TURN_DEADLINE_SEC", 1.5)
    with client_for(scripted_model([])) as client:
        headers = open_workspace(client)
        try:
            post(client, headers, "session/turns", json={"text": "Use school. How many students are there?"})
            assert started.wait(2)
            deadline = monotonic() + 2.5
            while monotonic() < deadline:
                status = get(client, headers, "session/activity", params={"include_session": True})
                if not status["busy"]:
                    break
                sleep(.015)
            assert not status["busy"] and status["active_stage"] is None
            assert status["session"]["messages"][-1]["stop_reason"] == "budget_deadline"
        finally:
            release.set()


def test_activity_shows_response_stage_while_model_is_working(school, scripted_model):
    started, release = Event(), Event()
    model = scripted_model([
        IntentResult(intent="data_question"),
        *v2_interp("Interpret the number of students"),
        PlanResult(steps=[Step(id=1, kind="sql", description="Interpret the count", explain_result=True)]),
        SqlResult(statements=["SELECT COUNT(*) AS total FROM students"]),
    ])
    original = model.with_structured_output

    def narrate(messages):
        started.set()
        assert release.wait(8)
        return ReadExplanation(cells=[ResultCell(row=0, column=0)])

    def with_structured_output(schema, **options):
        return SimpleNamespace(invoke=narrate) if schema is ReadExplanation else original(schema, **options)

    model.with_structured_output = with_structured_output
    with client_for(model) as client:
        headers = open_workspace(client)
        post(client, headers, "session/turns", json={"text": "Interpret the number of students"})
        try:
            assert started.wait(5)
            status = get(client, headers, "session/activity", params={"include_session": True})
            assert status["busy"] and status["active_stage"] == "Preparing the result"
            assert "session" not in status
            assert any(entry.startswith("Executing verified plan (") for entry in status["activity"])
        finally:
            release.set()


@pytest.fixture
def signed_headers(monkeypatch):
    import jwt
    from time import time
    from cryptography.hazmat.primitives.asymmetric import rsa
    from web.identity import KEYS

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    monkeypatch.setenv('QUARRY_FIREBASE_PROJECT_ID', 'quarry-test')
    monkeypatch.setattr(KEYS, 'get_signing_key', lambda kid: SimpleNamespace(key=key.public_key()))

    def headers(subject, **overrides):
        now = int(time())
        claims = {'iss': 'https://securetoken.google.com/quarry-test', 'aud': 'quarry-test',
                  'sub': subject, 'iat': now, 'exp': now + 600, 'auth_time': now, **overrides}
        token = jwt.encode(claims, key, algorithm='RS256', headers={'kid': 'fixture'})
        return {'Authorization': f'Bearer {token}'}

    return headers


def test_shared_workspace_ownership_and_demo_readonly_enforcement(school, scripted_model, monkeypatch, signed_headers):
    monkeypatch.setenv('DB_MODE', 'read')
    monkeypatch.setenv("QUARRY_AUTH_MODE", "shared")
    with client_for(scripted_model([])) as client:
        # Anonymous rejected in shared mode
        assert client.post("/api/session").status_code == 401
        assert client.get("/api/sessions").status_code == 401

        assert client.post('/api/session', headers={'X-Authenticated-User': 'alice', 'X-Workspace-Owner': 'alice'}).status_code == 401
        for bad in [signed_headers('alice', aud='different'), signed_headers('alice', exp=1),
                    signed_headers('alice', iss='different'), {'Authorization': 'Bearer invalid'}]:
            assert client.post('/api/session', headers=bad).status_code == 401
        alice_h = signed_headers('x' * 80 + 'alice')
        bob_h = signed_headers('x' * 80 + 'bob')
        alice_sess = client.post("/api/session", headers=alice_h).json()
        bob_sess = client.post("/api/session", headers=bob_h).json()

        # Alice only sees Alice's session
        listed = client.get("/api/sessions", headers=alice_h).json()["sessions"]
        assert [s["id"] for s in listed] == [alice_sess["id"]]

        # Bob cannot read, modify, select, or delete Alice's session
        assert client.get("/api/session", headers={**bob_h, "X-Workspace-Session": alice_sess["id"]}).status_code == 403
        assert client.patch(f"/api/sessions/{alice_sess['id']}", headers=bob_h, json={"title": "hijack"}).status_code == 403
        assert client.delete(f"/api/sessions/{alice_sess['id']}", headers=bob_h).status_code == 403
        assert client.get("/api/session", headers={**bob_h, "X-Workspace-Session": bob_sess["id"]}).status_code == 200

    # Demo mode: anonymous reads allowed, imports and approvals blocked
    monkeypatch.setenv("QUARRY_AUTH_MODE", "demo")
    with client_for(scripted_model([])) as client:
        anon_h = {"X-Workspace-Session": client.post("/api/session").json()["id"]}
        assert client.post("/api/imports", headers=anon_h).status_code == 403
        assert client.post('/api/imports', headers={**anon_h, 'X-Workspace-Owner': 'alice'}).status_code == 403
        assert client.put('/api/session/source', headers=anon_h, json={'backend':'postgres'}).status_code == 403
        own = client.post('/api/session', headers=alice_h).json()['id']
        assert client.get('/api/sessions').json()['sessions'] == []
        assert client.get('/api/session', headers={'X-Workspace-Session': own}).status_code == 403

def test_resume_credits_human_wait_to_the_turn_deadline():
    from langgraph.types import Command

    from web.session import Workspace, Workspaces

    class _Snapshot:
        values = {"telemetry": {"deadline_mono": 1000.0, "paused_total_sec": 2.0}}

    class _Graph:
        def get_state(self, _config):
            return _Snapshot()

    workspaces = Workspaces.__new__(Workspaces)
    workspaces.graph = _Graph()
    session = Workspace(pending={"type": "clarify"}, pending_since=monotonic() - 5.0)

    resumed = workspaces._resume_with_clock(session, Command(resume="yes"))

    assert resumed.update["telemetry"]["deadline_mono"] == pytest.approx(1005.0, abs=0.2)
    assert resumed.update["telemetry"]["paused_total_sec"] == pytest.approx(7.0, abs=0.2)


def test_read_question_waits_for_clarification_and_resumes(school, scripted_model):
    question = "What roll number should count as high?"
    reply = "100 or higher"
    off = 2 if config.NEW_FLOW else 0
    model = scripted_model([
        IntentResult(intent="data_question"),
        *v2_interp("Which students have high roll numbers?"),
        PlanResult(questions=[question], cannot_do_reason="The cutoff is unspecified."),
        PlanResult(steps=[Step(id=1, kind="sql", description="List students with roll number 100 or higher")]),
        SqlResult(statements=["SELECT name FROM students WHERE roll_number >= 100 ORDER BY id"]),
    ])
    with client_for(model) as client:
        headers = open_workspace(client)
        assert client.put("/api/session/database", headers=headers, json={"database": "school"}).is_success
        paused = turn(client, headers, text="Which students have high roll numbers?")
        pending = paused["pending"]
        assert pending["type"] == "clarify"
        assert pending["questions"] == [question]
        v2_schemas = [Interpretation, Interpretation] if config.NEW_FLOW else []
        assert [schema for schema, _ in model.calls] == [IntentResult, *v2_schemas, PlanResult]
        answered = turn(client, headers, text=reply, interrupt_id=pending["id"])
        assert answered["pending"] is None
        assert answered["last_run"]["result"]["rows"] == [["Ben"], ["Cleo"]]
        assert model.calls[2 + off][1]["clarifications"] == [reply]
