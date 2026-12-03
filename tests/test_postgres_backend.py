from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from streamlit.testing.v1 import AppTest

from agent.graph import build_graph, pending_interrupt, thread_config
from agent.schemas import IntentResult, PlanResult, SqlResult, Step
from agent.state import new_turn_state
from db.backends import postgres_backend as pg
from safety.sql_guard import check


SCHEMA = {"students": {"kind": "table", "columns": [], "foreign_keys": []}}
PLAN = [{"kind": "sql", "description": "Query students"}]
DELETE = "DELETE FROM students WHERE id = 2"
DELETE_STEP = Step(id=1, kind="sql", description="Delete student 2",
                   write_actions=[{"operation": "DELETE", "object_name": "students"}])
APP = Path(__file__).resolve().parents[1] / "app.py"


@pytest.mark.parametrize("statement", [
    "COPY students TO STDOUT", "CALL run()", "DO $$ BEGIN END $$", "SET search_path = public", "RESET ALL",
    "GRANT SELECT ON students TO public", "REVOKE SELECT ON students FROM public", "CREATE EXTENSION hstore",
    "CREATE FUNCTION new_function() RETURNS int LANGUAGE SQL AS 'SELECT 1'",
    "CREATE PROCEDURE new_procedure() LANGUAGE SQL AS 'SELECT 1'",
    "TRUNCATE students", "VACUUM students", "ANALYZE students", "REINDEX TABLE students", "CLUSTER students",
    "LISTEN notice", "NOTIFY notice", "SELECT lo_import('example')", "SELECT lo_export(10, 'example')",
    "SELECT dblink('sample', 'select 1')", "SELECT * FROM pg_catalog.pg_class",
    "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public' AND table_type = 'BASE TABLE'",
    "INSERT INTO public.students VALUES (1)", "SELECT 1; SELECT 2", "SELECT * INTO example FROM students",
    "ALTER TABLE students SET SCHEMA public", "DROP TABLE students CASCADE",
    "WITH changed AS (DELETE FROM students RETURNING id) SELECT id FROM changed",
    "CREATE TABLE notes (id int REFERENCES students(id) ON DELETE CASCADE)",
])
def test_postgres_blocks_sql_outside_rollback_scope(statement):
    assert not check([statement], SCHEMA, dialect="postgres").ok


@pytest.mark.parametrize(("statement", "risk"), [
    ("SELECT COUNT(*) FROM agent_data.students", "read"),
    ("SELECT id FROM agent_data.students WHERE id > 0 AND (id < 5 OR id IS NULL)", "read"),
    ("WITH picked AS (SELECT id FROM students) SELECT max(id) FROM picked", "read"),
    ("SELECT id FROM students FOR UPDATE", "write"),
    ("SELECT id FROM students FOR SHARE", "write"),
    ("CREATE TABLE courses (id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY)", "write"),
    ("CREATE INDEX idx_students ON students(id)", "write"),
    ("ALTER TABLE students RENAME TO alumni", "destructive"),
    ("ALTER TABLE students DROP COLUMN nickname", "destructive"),
    (DELETE, "destructive"),
])
def test_postgres_supported_statements_and_risks(statement, risk):
    checked = check([statement], SCHEMA, dialect="postgres")
    assert checked.ok and checked.risk == risk, checked.error


class Cursor:
    def __init__(self, connection):
        self.connection = connection
        self.description = None
        self.rowcount = -1
        self.rows = []

    def execute(self, statement, params=None, *, binary=False):
        command = statement if isinstance(statement, str) else statement.as_string()
        self.connection.commands.append((command, binary))
        if command.startswith("SELECT count(*)"):
            self.rows = [(len(self.connection.ids),)]
        elif command == "SELECT id FROM students":
            self.description = [SimpleNamespace(name="id")]
            self.rows = [(value,) for value in self.connection.ids]
        elif command == DELETE:
            assert not self.connection.readonly
            self.rowcount = int(2 in self.connection.ids)
            self.connection.ids = [value for value in self.connection.ids if value != 2]
        else:
            raise AssertionError(f"Unexpected test SQL {command}")

    def fetchone(self):
        return self.rows[0]

    def fetchmany(self, count):
        return self.rows[:count]


class Connection:
    def __init__(self, database, readonly):
        self.database = database
        self.ids = database.copy()
        self.readonly = readonly
        self.commands = []
        self.committed = False
        self.rolled_back = False

    @contextmanager
    def cursor(self, *, row_factory=None):
        yield Cursor(self)

    def rollback(self):
        self.rolled_back = True

    def commit(self):
        self.committed = True
        self.database[:] = self.ids


@pytest.fixture
def remote(monkeypatch):
    database, connections = [1, 2, 3], []
    monkeypatch.setattr(pg.supabase, "get_url", lambda: "postgresql://agent@host")
    monkeypatch.setenv("DB_SCHEMA", "agent_data")
    monkeypatch.setenv("DB_MODE", "readwrite")
    monkeypatch.setattr(pg, "require_schema_access", lambda _conn: None)
    monkeypatch.setattr(pg, "read_schema", lambda _conn: SCHEMA)
    monkeypatch.setattr(pg, "verify_replay_scope", lambda _conn: None)

    @contextmanager
    def connect(*, readonly, schema):
        assert schema == pg.SCHEMA
        conn = Connection(database, readonly)
        connections.append(conn)
        yield conn

    monkeypatch.setattr(pg.supabase, "connect", connect)
    return database, connections


def test_postgres_replays_prior_steps_and_checks_approval(remote):
    database, connections = remote
    backend = pg.PostgresBackend()
    context = backend.prepare(pg.TARGET, creating=False)
    preview, _ = backend.preview([DELETE], pg.TARGET, context=context, prior_batches=[], insert_budget=100)
    assert preview.ok and preview.effects == ["DELETE on students: 1 row"]
    assert connections[-1].rolled_back and (DELETE, True) in connections[-1].commands
    context = pg.PreviewContext(SCHEMA, source_fingerprint=context.source_fingerprint, risk="destructive")
    after_delete, _ = backend.preview(["SELECT id FROM students"], pg.TARGET, context=context,
                                      prior_batches=[[DELETE]], insert_budget=100)
    assert after_delete.rows == [[1], [3]] and not connections[-1].readonly
    assert database == [1, 2, 3]

    kwargs = {"source_fingerprint": context.source_fingerprint, "expected_effects": preview.effects}
    assert not backend.execute(pg.TARGET, PLAN, [[DELETE]], "destructive", approved=False, **kwargs).ok
    database.remove(2)
    denied = backend.execute(pg.TARGET, PLAN, [[DELETE]], "destructive", approved=True, **kwargs)
    assert not denied.ok and "impact differed" in denied.error and connections[-1].rolled_back
    database.insert(1, 2)
    applied = backend.execute(pg.TARGET, PLAN, [[DELETE]], "destructive", approved=True, **kwargs)
    assert applied.ok and not applied.backup_path and connections[-1].committed
    assert database == [1, 3]


def test_readonly_supabase_refuses_writes(remote, monkeypatch):
    _, connections = remote
    monkeypatch.setenv("DB_MODE", "read")
    backend = pg.PostgresBackend()
    context = backend.prepare(pg.TARGET, creating=False)
    read, _ = backend.preview(["SELECT id FROM students"], pg.TARGET, context=context, prior_batches=[], insert_budget=100)
    assert read.ok and read.rows == [[1], [2], [3]] and connections[-1].readonly
    write, _ = backend.preview([DELETE], pg.TARGET, context=context, prior_batches=[], insert_budget=100)
    assert not write.ok and "read-only" in write.error
    assert all(conn.readonly and not conn.committed for conn in connections)


def test_graph_supabase_read_reuses_the_live_preview(remote, scripted_model):
    _, connections = remote
    query = "SELECT id FROM students"
    model = scripted_model([
        IntentResult(intent="data_question"), PlanResult(steps=[Step(id=1, **PLAN[0])]),
        SqlResult(statements=[query]),
    ])
    graph = build_graph(InMemorySaver(), model)

    state = graph.invoke(new_turn_state("Show student IDs", None, "postgres"), thread_config("read-once-test"))

    assert state["status"] == "done" and state["results"]["rows"] == [[1], [2], [3]]
    assert state["read_preview"] is None
    assert len(connections) == 2
    assert all(conn.readonly and not conn.committed for conn in connections)
    assert sum((query, True) in conn.commands for conn in connections) == 1
    assert state["model_calls"] == 3 and len(model.calls) == 3


def test_graph_supabase_data_question_rejects_a_write_before_preview(remote, scripted_model):
    database, connections = remote
    query = "SELECT id FROM students"
    model = scripted_model([
        IntentResult(intent="data_question"), PlanResult(steps=[Step(id=1, **PLAN[0])]),
        SqlResult(statements=[query, DELETE]), SqlResult(statements=[query]),
    ])
    graph = build_graph(InMemorySaver(), model)

    state = graph.invoke(new_turn_state("Show student IDs", None, "postgres"), thread_config("read-scope-test"))

    assert state["status"] == "done" and state["step_sql"] == [query] and database == [1, 2, 3]
    assert "read-only SQL" in model.calls[-1][1]["error"]
    assert all(conn.readonly and (DELETE, True) not in conn.commands for conn in connections)


def test_supabase_explorer_caches_schema_and_refreshes_after_invalidation(remote, monkeypatch):
    _, connections = remote
    from ui.cache import invalidate, supabase_explorer

    connection_checks = []
    report = pg.supabase.ConnectionReport(url="postgres:***@host", mode="readwrite", schema="agent_data",
                                          read_access=True, write_access=True, table_count=1)

    def check_connection(*, schema, connection):
        connection_checks.append(connection)
        return report

    monkeypatch.setattr(pg.supabase, "check_connection", check_connection)
    invalidate()
    try:
        assert supabase_explorer(pg.TARGET) == (report, SCHEMA)
        assert supabase_explorer(pg.TARGET) == (report, SCHEMA)
        assert connection_checks == connections and len(connections) == 1

        invalidate()
        assert supabase_explorer(pg.TARGET) == (report, SCHEMA)
        assert connection_checks == connections and len(connections) == 2
    finally:
        invalidate()


@pytest.mark.parametrize("approval", ["approve", "cancel"])
def test_graph_supabase_approval_and_result(remote, scripted_model, approval):
    database, _ = remote
    model = scripted_model([
        IntentResult(intent="db_task"), PlanResult(steps=[DELETE_STEP]),
        SqlResult(statements=[DELETE]),
    ])
    graph = build_graph(InMemorySaver(), model)
    options = thread_config("postgres-test")
    graph.invoke(new_turn_state("Delete student 2", None, "postgres"), options)
    pending = pending_interrupt(graph.get_state(options))
    assert pending["backend"] == "postgres" and pending["database"] == pg.TARGET
    assert pending["statements"] == [DELETE] and pending["effects"] == ["DELETE on students: 1 row"]
    assert "roll back" in pending["warning"] and "backup plan" in pending["warning"]
    assert database == [1, 2, 3]
    state = graph.invoke(Command(resume=approval), options)
    assert state["status"] == ("done" if approval == "approve" else "cancelled")
    assert database == ([1, 3] if approval == "approve" else [1, 2, 3])


@pytest.mark.parametrize("action", ["create", "drop", "drop_multiple"])
def test_graph_rejects_supabase_database_file_operations(remote, scripted_model, action):
    _, connections = remote
    graph = build_graph(InMemorySaver(), scripted_model([IntentResult(intent="db_task", db_action=action)]))
    state = graph.invoke(new_turn_state("Manage a database", None, "postgres"), thread_config("file-ops-test"))
    assert state["status"] == "failed" and "fixed database" in state["final_message"]
    assert not connections


def test_supabase_table_question_uses_trusted_schema_without_generated_sql(remote, scripted_model):
    _, connections = remote
    model = scripted_model([])
    graph = build_graph(InMemorySaver(), model)

    state = graph.invoke(new_turn_state("what abu tables", None, "postgres"), thread_config("table-typo-test"))

    assert state["status"] == "done" and "`students`" in state["final_message"]
    assert state["db_action"] == "list_tables" and not state["step_sql"] and not model.calls
    assert len(connections) == 1 and connections[0].readonly


@pytest.mark.parametrize("request_text", [
    "create a database named School", 'Can you create a database named "School"', "create a db only",
])
def test_supabase_create_database_explains_source_choices(remote, scripted_model, request_text):
    _, connections = remote
    model = scripted_model([])
    graph = build_graph(InMemorySaver(), model)

    state = graph.invoke(new_turn_state(request_text, None, "postgres"), thread_config("named-file-operation-test"))

    assert state["status"] == "failed"
    assert "SQLite (local)" in state["final_message"]
    assert not state["plan"] and not state["current_sql"] and not state["step_sql"]
    assert not connections and not model.calls


def test_ui_can_run_without_supabase_configuration(monkeypatch):
    monkeypatch.setattr(pg.supabase, "get_url", lambda: "")
    page = AppTest.from_file(APP, default_timeout=25).run()
    assert not page.exception and page.radio[0].disabled and page.radio[0].value == "sqlite"
    assert page.radio[0].options == ["SQLite (local)", "Supabase (cloud)"]
    assert any("Configure DATABASE_URL" in caption.value for caption in page.caption)
    assert page.chat_input and not page.selectbox
    next(button for button in page.button if button.label == "Open workspace").click().run()
    assert page.selectbox[0].label == "Active database"
    assert any(button.label == "Load sample database" for button in page.button)


def test_ui_explores_supabase_and_keeps_source_locked_at_approval(remote, scripted_model, monkeypatch):
    database, _ = remote
    report = pg.supabase.ConnectionReport(url="postgres:***@host", mode="readwrite", schema="agent_data",
                                          read_access=True, write_access=True, table_count=1)
    monkeypatch.setattr(pg.supabase, "check_connection", lambda **_options: report)
    model = scripted_model([
        IntentResult(intent="data_question"), PlanResult(steps=[Step(id=1, **PLAN[0])]),
        SqlResult(statements=["SELECT id FROM students"]),
        IntentResult(intent="db_task"), PlanResult(steps=[DELETE_STEP]), SqlResult(statements=[DELETE]),
    ])
    graph = build_graph(InMemorySaver(), model)
    monkeypatch.setattr("agent.graph.build_graph", lambda *_args: graph)
    st.cache_resource.clear()
    st.cache_data.clear()
    try:
        page = AppTest.from_file(APP, default_timeout=25).run()
        assert page.radio[0].value == "sqlite"
        page.radio[0].set_value("postgres").run()
        assert not page.exception and page.selectbox[0].value == pg.TARGET
        assert [tab.label for tab in page.tabs] == ["Tables", "Data", "Last SQL"]
        assert any("Read-write" in caption.value for caption in page.caption)

        next(button for button in page.button if button.label == "Show tables").click().run()
        assert "`students`" in page.session_state.messages[-1]["content"] and not model.calls

        page.chat_input[0].set_value("Show student IDs").run()
        assert not page.exception and page.dataframe[0].value["id"].tolist() == [1, 2, 3]
        assert page.session_state.last_run["sql"] == ["SELECT id FROM students"]

        page.chat_input[0].set_value('Can you create a database named "School"').run()
        assert not page.exception and page.session_state.pending_interrupt is None
        blocked = page.session_state.messages[-1]
        assert "SQLite (local)" in blocked["content"] and not blocked["sql"]
        assert page.session_state.last_run is None and len(model.calls) == 3
        assert page.session_state.messages[-3]["sql"] == ["SELECT id FROM students"]

        page.chat_input[0].set_value("Delete student 2").run()
        assert page.session_state.pending_interrupt["database"] == pg.TARGET and page.radio[0].disabled
        assert any("does not save a separate backup" in caption.value for caption in page.caption)
        next(button for button in page.button if button.label == "Reject").click().run()
        page.chat_input[0].set_value("cancel").run()
        assert not page.exception and database == [1, 2, 3] and not page.radio[0].disabled

        page.radio[0].set_value("sqlite").run()
        assert not page.exception and page.radio[0].value == "sqlite"
        next(button for button in page.button if button.label == "Load sample database").click().run()
        next(button for button in page.button if button.label == "Run sample sales report").click().run()
        assert not page.exception and page.selectbox[0].value == "retail_demo"
        assert page.dataframe[0].value.shape == (3, 3)
    finally:
        st.cache_resource.clear()
        st.cache_data.clear()
