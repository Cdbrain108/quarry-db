import os
from time import time

from db.inspector import get_schema, row_count
from db.sandbox import cleanup_stale_sandboxes, make_sandbox, run_in_sandbox


def test_sandbox_copy_and_foreign_key_rollback(school):
    path = make_sandbox(school)
    assert row_count(path, "students") == 3
    result = run_in_sandbox(path, ["CREATE TABLE notes (id INTEGER REFERENCES students(id))",
                                   "INSERT INTO notes VALUES (99)"])
    assert not result.ok and "FOREIGN KEY" in result.error
    assert "notes" not in get_schema(path)
    assert run_in_sandbox(path, ["DELETE FROM students WHERE id = 2"]).ok
    assert row_count(path, "students") == 2 and row_count(school, "students") == 3


def test_errors_and_progress_deadline(school):
    path = make_sandbox(school)
    typo = run_in_sandbox(path, ["SELECT roll_nuber FROM students"])
    assert not typo.ok and "students(id, name, roll_number)" in typo.error
    runaway = run_in_sandbox(path, ["WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT sum(x) FROM c"],
                             timeout_sec=0.05)
    assert not runaway.ok and "time limit" in runaway.error


def test_stale_cleanup():
    old, fresh = make_sandbox(None), make_sandbox(None)
    stamp = time() - 7200
    os.utime(old, (stamp, stamp))
    cleanup_stale_sandboxes()
    assert not old.exists() and fresh.exists()


def test_result_limit_all_rows_warning_and_rename(school, monkeypatch):
    monkeypatch.setattr("config.MAX_RESULT_ROWS", 2)
    path = make_sandbox(school)
    result = run_in_sandbox(path, ["ALTER TABLE students RENAME TO graduates", "UPDATE graduates SET roll_number = 1",
                                   "SELECT * FROM graduates ORDER BY id"])
    assert result.ok and result.truncated and len(result.rows) == 2
    assert result.risk == "destructive" and "affected every row" in result.warnings[0]


def test_large_db_uses_fast_copy_without_timeout(school, monkeypatch, tmp_path):
    from db import sandbox as sandbox_mod

    monkeypatch.setattr("config.OLAP_CACHE_MIN_BYTES", 1)
    monkeypatch.setattr("config.SANDBOX_TIMEOUT_SEC", 0.0001)
    target = tmp_path / "copy.db"
    sandbox_mod.copy_database(school, target, timeout_sec=0.0001)
    assert target.exists() and row_count(target, "students") == 3
    ok_res = run_in_sandbox(target, ["DELETE FROM students WHERE id = 1"])
    assert ok_res.ok and row_count(target, "students") == 2

