import sqlite3
from contextlib import closing
from pathlib import Path

from db.executor import backup, restore_backup, run_plan
from db.inspector import get_schema, row_count
from db.manager import database_exists
from db.sandbox import fingerprint, make_sandbox

SQL = {"kind": "sql"}


def test_multi_step_commit_and_restore(school):
    plan = [SQL, SQL, SQL]
    batches = [["CREATE TABLE notes (id INTEGER PRIMARY KEY, content TEXT)"],
               ["INSERT INTO notes VALUES (1, 'Hello')"], ["SELECT * FROM notes"]]
    result = run_plan("school", plan, batches, "write")
    assert result.ok and result.rows == [[1, "Hello"]] and result.changed_tables == {"notes": "new"}
    saved = Path(result.backup_path)
    assert saved.is_file() and "notes" not in get_schema(saved)
    restore_backup(saved, school)
    assert "notes" not in get_schema(school) and row_count(school, "students") == 3


def test_failure_rolls_back_existing_and_does_not_publish_new(school):
    batches = [["CREATE TABLE test (id INTEGER PRIMARY KEY)"], ["INSERT INTO test VALUES (1)"],
               ["INSERT INTO test VALUES (1)"]]
    result = run_plan("school", [SQL] * 3, batches, "write")
    assert not result.ok and "UNIQUE" in result.error and "test" not in get_schema(school)
    result = run_plan("new_db", [{"kind": "create_database", "target_db": "new_db"}, *([SQL] * 3)], batches, "write")
    assert not result.ok and not database_exists("new_db")


def test_destructive_requires_approval_and_stale_plan_is_blocked(school):
    sql = [["DELETE FROM students WHERE id = 2"]]
    assert not run_plan("school", [SQL], sql, "destructive").ok
    source = fingerprint(make_sandbox(school))
    with closing(sqlite3.connect(school)) as conn, conn:
        conn.execute("INSERT INTO students VALUES (4, 'Ada', 300)")
    stale = run_plan("school", [SQL], sql, "destructive", source_fingerprint=source, approved=True)
    assert not stale.ok and "changed after verification" in stale.error and row_count(school, "students") == 4
    result = run_plan("school", [SQL], sql, "destructive", approved=True)
    assert result.ok and row_count(Path(result.backup_path), "students") == 4 and row_count(school, "students") == 3


def test_different_impact_rolls_back(school):
    result = run_plan("school", [SQL], [["DELETE FROM students WHERE id = 2"]], "destructive",
                      expected_effects=["DELETE on students: 2 rows"], approved=True)
    assert not result.ok and "impact differed" in result.error and row_count(school, "students") == 3


def test_backup_retention(school, monkeypatch):
    monkeypatch.setattr("config.MAX_BACKUPS", 2)
    paths = [backup(school) for _ in range(4)]
    assert [path.exists() for path in paths] == [False, False, True, True]


def test_snapshot_check_reads_committed_wal_pages(school):
    with closing(sqlite3.connect(school)) as writer:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        writer.execute("INSERT INTO students VALUES (4, 'Adi', 100)")
        writer.commit()
        snapshot = fingerprint(make_sandbox(school))
        result = run_plan("school", [SQL], [["UPDATE students SET roll_number = 220 WHERE id = 4"]], "write",
                          source_fingerprint=snapshot)
        assert result.ok, result.error
        assert row_count(Path(result.backup_path), "students") == 4
