import sqlite3
from contextlib import closing

import pytest

from db.inspector import get_schema, read_table, readonly, row_count, table_exists


def test_readonly_schema_and_rows(school):
    with closing(sqlite3.connect(school)) as conn, conn:
        conn.execute("CREATE TABLE notes(id INTEGER PRIMARY KEY, student_id INTEGER REFERENCES students(id))")
    schema = get_schema(school)
    assert schema["students"]["columns"][0] == {"name": "id", "type": "INTEGER", "pk": 1, "not_null": False}
    assert schema["notes"]["foreign_keys"][0]["table"] == "students"
    assert table_exists(school, "Students") and not table_exists(school, "missing")
    assert row_count(school, "students") == 3
    columns, values = read_table(school, "students", 2)
    assert columns == ["id", "name", "roll_number"] and values == [(1, "Ana", 50), (2, "Ben", 125)]
    with closing(readonly(school)) as conn, pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("DELETE FROM students")
