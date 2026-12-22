from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import config
from agent.graph import build_graph, pending_interrupt, thread_config
from agent.schemas import IntentResult, PlanResult, SqlResult, Step
from agent.state import new_turn_state
from db.backends import postgres_backend as pg
from safety.sql_guard import check
from tests.conftest import v2_interp


SCHEMA = {"students": {"kind": "table", "columns": [], "foreign_keys": []}}
PLAN = [{"kind": "sql", "description": "Query students"}]
DELETE = "DELETE FROM students WHERE id = 2"
DELETE_STEP = Step(id=1, kind="sql", description="Delete student 2",
                   write_actions=[{"operation": "DELETE", "object_name": "students"}])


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
    monkeypatch.setenv("QUARRY_DEPLOYMENT", "local")
    monkeypatch.setattr(pg, "require_schema_access", lambda _conn: None)
    monkeypatch.setattr(pg, "read_schema", lambda _conn: SCHEMA)
    monkeypatch.setattr(pg, "verify_replay_scope", lambda _conn: None)
    monkeypatch.setattr(pg, 'backup_schema', lambda conn, deadline: 'fixture.pgdump')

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
    assert applied.ok and applied.backup_path and connections[-1].committed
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


def test_production_rejects_preview_execution_and_misconfiguration(remote, monkeypatch):
    database, connections = remote
    backend = pg.PostgresBackend()
    context = backend.prepare(pg.TARGET, creating=False)
    monkeypatch.setenv('QUARRY_DEPLOYMENT', 'production')
    for mode in ['read', 'readwrite']:
        monkeypatch.setenv('DB_MODE', mode)
        preview, _ = backend.preview([DELETE], pg.TARGET, context=context, prior_batches=[], insert_budget=100)
        execute = backend.execute(pg.TARGET, PLAN, [[DELETE]], 'destructive', source_fingerprint=context.source_fingerprint,
                                  expected_effects=['DELETE on students: 1 row'], approved=True)
        assert not preview.ok and not execute.ok and all(conn.readonly for conn in connections)
    assert database == [1,2,3]


def test_missing_prewrite_backup_aborts_local_delete(remote, monkeypatch):
    database, connections = remote
    backend = pg.PostgresBackend()
    context = backend.prepare(pg.TARGET, creating=False)
    def unavailable(*args, **kwargs):
        raise pg.BackendError('Backup unavailable.')
    monkeypatch.setattr(pg, 'backup_schema', unavailable)
    result = backend.execute(pg.TARGET, PLAN, [[DELETE]], 'destructive', source_fingerprint=context.source_fingerprint,
                             expected_effects=['DELETE on students: 1 row'], approved=True)
    assert not result.ok and 'Backup' in result.error and connections[-1].rolled_back and database == [1,2,3]


def test_graph_supabase_read_reuses_the_live_preview(remote, scripted_model):
    _, connections = remote
    query = "SELECT id FROM students"
    model = scripted_model([
        IntentResult(intent="data_question"),
        *v2_interp("Show student IDs"),
        PlanResult(steps=[Step(id=1, **PLAN[0])]),
        SqlResult(statements=[query]),
    ])
    graph = build_graph(InMemorySaver(), model)

    state = graph.invoke(new_turn_state("Show student IDs", None, "postgres"), thread_config("read-once-test"))

    assert state["status"] == "done" and state["results"]["rows"] == [[1], [2], [3]]
    assert state["read_preview"] is None
    assert len(connections) == 2
    assert all(conn.readonly and not conn.committed for conn in connections)
    assert sum((query, True) in conn.commands for conn in connections) == 1
    expected_calls = 5 if config.NEW_FLOW else 3
    assert state["model_calls"] == expected_calls and len(model.calls) == expected_calls


def test_graph_supabase_data_question_rejects_a_write_before_preview(remote, scripted_model):
    database, connections = remote
    query = "SELECT id FROM students"
    model = scripted_model([
        IntentResult(intent="data_question"),
        *v2_interp("Show student IDs"),
        PlanResult(steps=[Step(id=1, **PLAN[0])]),
        SqlResult(statements=[query, DELETE]), SqlResult(statements=[query]),
    ])
    graph = build_graph(InMemorySaver(), model)

    state = graph.invoke(new_turn_state("Show student IDs", None, "postgres"), thread_config("read-scope-test"))

    assert state["status"] == "done" and state["step_sql"] == [query] and database == [1, 2, 3]
    assert "read-only SQL" in model.calls[-1][1]["error"]
    assert all(conn.readonly and (DELETE, True) not in conn.commands for conn in connections)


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
    from agent.hitl import approval_from_card
    state = graph.invoke(Command(resume=approval_from_card(pending) if approval == 'approve' else approval), options)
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


def test_postgres_auto_prepare_value_hits_and_probe_parity(monkeypatch, tmp_path):
    from contextlib import contextmanager
    import config
    from agent.nodes.dual_interpret import _auto_value_hits
    from agent.nodes.review_result import review_result
    from db.backends import get_backend

    rich_schema = {
        "labs": {
            "kind": "table",
            "columns": [
                {"name": "lab_id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "campus", "type": "TEXT", "pk": 0, "not_null": True},
                {"name": "name", "type": "TEXT", "pk": 0, "not_null": True},
            ],
            "foreign_keys": [],
        }
    }
    executed = []

    class _MockCursor:
        def __init__(self):
            self._rows = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, stmt, params=None):
            text = stmt if isinstance(stmt, str) else stmt.as_string()
            executed.append((text, params))
            if 'SELECT DISTINCT "campus"' in text:
                self._rows = [("South",)]
            elif 'SELECT "campus"' in text:
                self._rows = [("South",), ("North",)]
            elif 'SELECT "name"' in text:
                self._rows = [("Orchid",), ("Maple",)]
            else:
                self._rows = []

        def fetchall(self):
            return list(self._rows)

    class _MockConn:
        def cursor(self, **kwargs):
            return _MockCursor()

        def rollback(self):
            pass

    @contextmanager
    def _fake_session(*, readonly=True, statement_timeout_ms=None, cancel_event=None):
        yield _MockConn()

    monkeypatch.setattr(config, "WORKSPACE_DIR", tmp_path)
    monkeypatch.setattr(pg.supabase, "get_url", lambda: "postgresql://agent@host")
    monkeypatch.setenv("DB_SCHEMA", "agent_data")
    monkeypatch.setattr(pg, "session", _fake_session)
    monkeypatch.setattr(pg, "require_schema_access", lambda _conn: None)
    monkeypatch.setattr(pg, "read_schema", lambda _conn: rich_schema)

    backend = get_backend("postgres")
    # 1. auto_prepare infers column roles & samples via shared engine-agnostic helper and writes cache
    prep = backend.auto_prepare("supabase:agent_data", schema=rich_schema)
    assert prep["roles"]["labs.lab_id"] == "identifier"
    assert prep["roles"]["labs.campus"] == "dimension"
    assert any(s["column"] == "campus" and "South" in s["values"] for s in prep["samples"])
    assert list((tmp_path / ".profiles").glob("pg_*.json"))

    # 2. Second value_hits reads cached profile with ZERO DB round-trips
    calls_before = len(executed)
    hits = _auto_value_hits({
        "backend": "postgres",
        "target_db": "supabase:agent_data",
        "live_schema": rich_schema,
        "user_request": "Show south campus labs",
    })
    assert len(executed) == calls_before
    assert any(h["column"] == "campus" and h["stored_value"] == "South" for h in hits)

    # 3. probe_distinct_like + review_result catches spelling mismatch on PostgreSQL 0-row result
    matches = backend.probe_distinct_like("supabase:agent_data", "labs", "campus", "south", schema=rich_schema)
    assert matches == ["South"]
    out = review_result({
        "intent": "data_question",
        "backend": "postgres",
        "target_db": "supabase:agent_data",
        "live_schema": rich_schema,
        "requested_entity": "labs",
        "step_index": 1,
        "sql_batches": [["SELECT name FROM labs WHERE campus = 'south'"]],
        "step_sql": ["SELECT name FROM labs WHERE campus = 'south'"],
        "actual_engine_sql": ["SELECT name FROM labs WHERE campus = 'south'"],
        "plan": [{"target_entity": "labs", "expected_grain": "per_entity"}],
        "read_preview": {
            "result_sets": [{
                "sql": "SELECT name FROM labs WHERE campus = 'south'",
                "columns": ["name"],
                "rows": [],
            }],
        },
    })
    assert out["result_review"]["verdict"] == "retry"
    assert "South" in out["result_review"]["retry_reason"]
    assert out["step_index"] == 0
