import pytest

from safety.sql_guard import check, split_statements

SCHEMA = {"students": {"kind": "table"}, "ix_students": {"kind": "index"}}


@pytest.mark.parametrize(("sql", "risk"), [
    ("SELECT * FROM students", "read"),
    ("SELECT 1 UNION ALL SELECT 2", "read"),
    ("SELECT s.name, row_number() OVER (ORDER BY s.id) AS n FROM students AS s ORDER BY n", "read"),
    ("WITH c AS (SELECT * FROM students) SELECT d.id FROM (SELECT * FROM c) AS d", "read"),
    ("SELECT * FROM json_each('[1,2]')", "read"),
    ("INSERT INTO students VALUES (1,'Ana',50)", "write"),
    ("CREATE TABLE notes (id INTEGER PRIMARY KEY, student_id REFERENCES students(id))", "write"),
    ("CREATE INDEX idx ON students (name)", "write"),
    ("CREATE VIEW roster AS SELECT name FROM students", "write"),
    ("UPDATE students SET name = 'Sam' WHERE id = 4", "write"),
    ("UPDATE students SET name = 'Sam'", "destructive"),
    ("UPDATE OR REPLACE students SET id = 1 WHERE id = 2", "destructive"),
    ("DELETE FROM students WHERE id = 3", "destructive"),
    ("WITH c AS (SELECT 1 AS id) DELETE FROM students WHERE id IN (SELECT id FROM c)", "destructive"),
    ("WITH c AS (SELECT 1 AS id) UPDATE students SET name = 'Eli' WHERE id IN (SELECT id FROM c)", "destructive"),
    ("ALTER TABLE students ADD COLUMN age INTEGER", "destructive"),
    ("ALTER TABLE students RENAME TO graduates", "destructive"),
    ("DROP TABLE students", "destructive"),
    ("DROP INDEX ix_students", "destructive"),
    ("DROP VIEW IF EXISTS roster", "destructive"),
    ("INSERT OR REPLACE INTO students VALUES (1, 'Joe', 40)", "destructive"),
    ("/* SQLite shorthand */ REPLACE INTO students VALUES (1, 'Joe', 40)", "destructive"),
])
def test_risk(sql, risk):
    result = check([sql], SCHEMA)
    assert result.ok, result.error
    assert result.risk == risk


@pytest.mark.parametrize("sql", ["", "-- comment", "ATTACH DATABASE 'other.db' AS extra", "DETACH DATABASE extra",
                                "PRAGMA writable_schema = 1", "VACUUM INTO 'other.db'", "SELECT load_extension('ext')",
                                "INSERT INTO sqlite_master VALUES (1)", "UPDATE sqlite_sequence SET seq=0",
                                "SELECT 1; DROP TABLE students", "SELECT * FROM temp.students",
                                "CREATE TEMP TABLE demo (id INTEGER)", "CREATE VIRTUAL TABLE demo USING fts5(x)",
                                "CREATE TRIGGER trg AFTER INSERT ON students BEGIN SELECT 1; END", "SELECT * FROM pragma_table_info('students')"])
def test_blocked_statements(sql):
    assert not check([sql], SCHEMA).ok


def test_reserved_word_alias_guard():
    # Candidate-21 03: legit AS aliases (incl. reserved-looking words used
    # with AS/quotes) pass and execute; implicit/AS reserved forms reject.
    import sqlite3
    from contextlib import closing

    from sqlglot import parse_one

    from safety.sql_guard import check, reserved_alias_error

    schema = {
        "editions": {"kind": "table", "columns": [
            {"name": "edition_code", "type": "TEXT", "pk": 1}, {"name": "imprint", "type": "TEXT"}]},
        "press_runs": {"kind": "table", "columns": [
            {"name": "batch_no", "type": "INTEGER", "pk": 1}, {"name": "copies", "type": "INTEGER"}]},
    }
    allow = [
        "SELECT imprint AS asc FROM editions",
        "SELECT imprint AS by FROM editions",
        "SELECT imprint AS end FROM editions",
        "SELECT imprint AS left FROM editions",
        "SELECT imprint AS user FROM editions",
        'SELECT imprint AS "is" FROM editions',
        "SELECT CAST(batch_no AS TEXT) AS label FROM press_runs",
        "SELECT batch_no IS NULL FROM press_runs",
        "SELECT CASE WHEN batch_no THEN 1 END AS z FROM press_runs",
        "SELECT imprint FROM editions cast",
        "SELECT imprint FROM editions AS cast",
    ]
    reject = [
        "SELECT imprint AS is FROM editions",
        "SELECT imprint is FROM editions",
        "SELECT a is FROM editions",
        "SELECT imprint AS from FROM editions",
        "WITH is AS (SELECT imprint FROM editions) SELECT imprint FROM is",
        "SELECT imprint FROM editions AS is",
        "SELECT e.imprint FROM editions e JOIN press_runs is ON is.batch_no = e.edition_code",
        "SELECT copies AS select FROM press_runs",
    ]
    assert all(check([sql], schema).ok for sql in allow)
    assert all(not check([sql], schema).ok for sql in reject)
    with closing(sqlite3.connect(':memory:')) as conn, conn:
        conn.executescript("""
            CREATE TABLE editions (edition_code TEXT PRIMARY KEY, imprint TEXT);
            CREATE TABLE press_runs (batch_no INTEGER PRIMARY KEY, copies INTEGER);
            INSERT INTO editions VALUES ('ED-1', 'Ash');
            INSERT INTO press_runs VALUES (101, 80);
        """)
        for sql in allow:
            conn.execute(sql).fetchall()
    assert reserved_alias_error(parse_one("SELECT imprint AS asc FROM editions", read="postgres"), "postgres") is None
    assert reserved_alias_error(parse_one("SELECT imprint AS end FROM editions", read="postgres"), "postgres") is None
    assert reserved_alias_error(parse_one("SELECT imprint is FROM editions", read="postgres"), "postgres") is not None
    assert reserved_alias_error(parse_one("SELECT imprint FROM editions AS is", read="postgres"), "postgres") is not None


def test_missing_table_and_sequential_ddl():
    result = check(["SELECT * FROM studnts"], SCHEMA)
    assert not result.ok and result.error == 'Table "studnts" not found. Available tables: students.'
    assert check(["CREATE TABLE notes (id INTEGER)", "ALTER TABLE notes RENAME TO journal",
                  "INSERT INTO journal VALUES (2)"], SCHEMA).ok
    assert not check(["WITH phantom AS (SELECT 1) DELETE FROM phantom"], {}).ok
    assert split_statements("SELECT ';'; -- comment\nSELECT 2;") == ["SELECT ';'", "-- comment\nSELECT 2"]


def test_sandbox_run_charges_every_submitted_statement(tmp_path):
    # B5 statement accounting: compile failures are charged like any other
    # submitted statement; success, batch, and cap behaviour are unchanged.
    import sqlite3

    import config
    from agent.nodes.sandbox_run import sandbox_run
    from agent.telemetry import init_telemetry

    db = tmp_path / "tiny.sqlite"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE sample(value INTEGER)")
        connection.execute("INSERT INTO sample VALUES (7)")

    def run(sql, used=0, attempts=0):
        telemetry = init_telemetry()
        telemetry["counters"]["data_statements"] = used
        return sandbox_run(dict(plan=[dict(kind="sql", description="tiny preview")],
                                step_index=0, attempts=attempts, telemetry=telemetry, current_sql=sql,
                                schema={}, sandbox_path=str(db), source_fingerprint="", risk="read",
                                sql_batches=[], inserted=0, target_db="tiny", step_sql=[],
                                sandbox_effects=[], warnings=[]))

    for sql, message in [("SELECT missing FROM sample", "no such column"),
                         ("SELECT * FROM absent", 'Table "absent" not found'),
                         ("SELECT 1 + FROM sample", "")]:
        result = run([sql])
        assert message.lower() in result["last_error"].lower(), result
        assert result["attempts"] == 1
        assert result["telemetry"]["counters"]["data_statements"] == 1
    result = run(["SELECT abs(-9223372036854775808)"], used=0)
    assert result["telemetry"]["counters"]["data_statements"] == 1
    result = run(["SELECT value FROM sample"])
    assert result["step_index"] == 1 and result["attempts"] == 0
    assert result["telemetry"]["counters"]["data_statements"] == 1
    cap = config.MAX_DATA_STATEMENTS_PER_TURN
    result = run(["SELECT value FROM sample", "SELECT missing FROM sample"], used=cap - 2)
    assert result["telemetry"]["counters"]["data_statements"] == cap
    result = run(["SELECT value FROM sample"], used=cap)
    assert result["stop_reason"] == "budget_statements"
    assert result["telemetry"]["counters"]["data_statements"] == cap
    result = run(["SELECT missing FROM sample"], attempts=config.MAX_SQL_ATTEMPTS - 1)
    assert result["stop_reason"] == "execution_error"
    assert result["attempts"] == config.MAX_SQL_ATTEMPTS
    assert result["telemetry"]["counters"]["data_statements"] == 1
