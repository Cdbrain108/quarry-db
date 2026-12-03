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


def test_missing_table_and_sequential_ddl():
    result = check(["SELECT * FROM studnts"], SCHEMA)
    assert not result.ok and result.error == 'Table "studnts" not found. Available tables: students.'
    assert check(["CREATE TABLE notes (id INTEGER)", "ALTER TABLE notes RENAME TO journal",
                  "INSERT INTO journal VALUES (2)"], SCHEMA).ok
    assert not check(["WITH phantom AS (SELECT 1) DELETE FROM phantom"], {}).ok
    assert split_statements("SELECT ';'; -- comment\nSELECT 2;") == ["SELECT ';'", "-- comment\nSELECT 2"]
