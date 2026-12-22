import sqlite3
import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from time import time

import pytest

import config

from db.executor import backup, restore_backup, run_plan
from db.inspector import get_schema, row_count
from db.manager import database_exists
from db.sandbox import fingerprint, make_sandbox

SQL = {"kind": "sql"}


@pytest.mark.parametrize('mode', ['read', None, 'invalid'])
def test_sqlite_modifications_require_explicit_readwrite(school, monkeypatch, mode):
    if mode is None:
        monkeypatch.delenv('DB_MODE', raising=False)
    else:
        monkeypatch.setenv('DB_MODE', mode)
    original = school.read_bytes()
    select = {'kind': 'select_database', 'target_db': 'school'}
    assert run_plan('school', [select, SQL], [['SELECT COUNT(*) FROM students']], 'read').rows == [[3]]
    refused = run_plan('school', [select, SQL], [['UPDATE students SET roll_number=51 WHERE id=1']], 'write', approved=True)
    assert not refused.ok and 'read-only' in refused.error
    for kind, target in [('create_database', 'new_db'), ('drop_database', 'school')]:
        refused = run_plan(target, [{'kind': kind, 'target_db': target}], [], 'read', approved=True)
        assert not refused.ok and 'read-only' in refused.error
    assert school.read_bytes() == original and not database_exists('new_db') and not config.BACKUP_DIR.exists()


def test_readonly_mode_preserves_committed_receipt_and_refuses_new_operation(school, monkeypatch):
    monkeypatch.setenv('DB_MODE', 'readwrite')
    args = ('school', [SQL], [['UPDATE students SET roll_number=51 WHERE id=1']], 'write')
    first = run_plan(*args, operation_id='a' * 64, approved=True)
    assert first.ok
    original = school.read_bytes()
    monkeypatch.setenv('DB_MODE', 'read')
    assert run_plan(*args, operation_id='a' * 64, approved=True) == first
    assert not run_plan(*args, operation_id='b' * 64, approved=True).ok
    with pytest.raises(ValueError, match='read-only'):
        restore_backup(Path(first.backup_path), school)
    assert school.read_bytes() == original and len(list(config.BACKUP_DIR.glob('*.db'))) == 1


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


def test_operation_receipt_replays_result_before_checking_stale_preview(school):
    import config

    token = fingerprint(make_sandbox(school))
    sql = [['UPDATE students SET roll_number = roll_number + 1 WHERE id = 1'],
           ['SELECT roll_number FROM students WHERE id = 1']]
    options = dict(approved=True, source_fingerprint=token, operation_id='a' * 64)
    first = run_plan('school', [SQL, SQL], sql, 'write', **options)
    second = run_plan('school', [SQL, SQL], sql, 'write', **options)
    assert first.ok and first.rows == [[51]] and second == first
    assert first.result_sets[0]['engine'] == 'sqlite'
    assert len(list(config.BACKUP_DIR.glob('*.db'))) == 1
    assert config.RECEIPT_TABLE not in get_schema(school)
    conflict = run_plan('school', [SQL], [['DELETE FROM students']], 'destructive', **options)
    assert not conflict.ok and row_count(school, 'students') == 3
    with closing(sqlite3.connect(school)) as db:
        assert db.execute('SELECT roll_number FROM students WHERE id=1').fetchone() == (51,)
        assert db.execute(f'SELECT count(*) FROM {config.RECEIPT_TABLE}').fetchone() == (1,)


def test_file_action_receipts_do_not_touch_recreated_target(workspace):
    import config
    from db.manager import create_database

    create = [{'kind': 'create_database', 'target_db': 'new_db'}]
    args = dict(approved=True, operation_id='b' * 64)
    created = run_plan('new_db', create, [], 'write', **args)
    assert created.ok and run_plan('new_db', create, [], 'write', **args) == created
    drop = [{'kind': 'drop_database', 'target_db': 'new_db'}]
    args.update(operation_id='c' * 64, source_fingerprint=fingerprint(make_sandbox(workspace / 'new_db.db')))
    removed = run_plan('new_db', drop, [], 'destructive', **args)
    assert removed.ok and not database_exists('new_db')
    create_database('new_db')
    assert run_plan('new_db', drop, [], 'destructive', **args) == removed
    assert database_exists('new_db') and len(list(config.TRASH_DIR.glob('*.db'))) == 1


@pytest.mark.parametrize('action', ['create_database', 'drop_database'])
@pytest.mark.parametrize('published', [False, True])
def test_interrupted_file_publication_requires_evidence(workspace, action, published):
    from db.manager import create_database

    path = workspace / 'files.db'
    if action == 'drop_database':
        create_database('files')
    result = subprocess.run([sys.executable, '-m', 'tests.test_executor', action, str(int(published))],
                            env={**os.environ, 'WORKSPACE_DIR': str(workspace), 'PYTHON_DOTENV_DISABLED': '1'},
                            cwd=config.ROOT, capture_output=True, timeout=20)
    assert result.returncode == 78, result.stderr
    if action == 'drop_database' and published or action == 'create_database' and not published:
        create_database('files')  # New database occupying the same name.
    with closing(sqlite3.connect(path)) as db:
        db.execute('CREATE TABLE occupant(id INTEGER PRIMARY KEY)')
    outcome = file_operation(action)
    assert outcome.ok == published, outcome.error
    assert 'occupant' in get_schema(path)
    if not published:
        assert 'review' in outcome.error.lower()


def file_operation(action):
    return run_plan('files', [{'kind': action, 'target_db': 'files'}], [],
                    'write' if action == 'create_database' else 'destructive', approved=True, operation_id='d' * 64)


def test_commit_rechecks_review_expiry_but_can_read_a_committed_receipt(school):
    from db.sandbox import ReviewLease, sandbox_stamp

    snapshot = make_sandbox(school)
    params = dict(approved=True, operation_id='e' * 64, source_fingerprint=fingerprint(snapshot))
    args = ('school', [SQL], [['UPDATE students SET roll_number=51 WHERE id=1']], 'write')
    lease = ReviewLease(time() + 60, str(snapshot), sandbox_stamp(snapshot))
    expired = ReviewLease(time() - 1, str(snapshot), sandbox_stamp(snapshot))
    assert not run_plan(*args, review_lease=expired, **params).ok
    committed = run_plan(*args, review_lease=lease, **params)
    assert committed.ok
    snapshot.unlink()
    assert run_plan(*args, review_lease=expired, **params) == committed
    assert not run_plan(*args, review_lease=lease, **{**params, 'operation_id': 'f' * 64}).ok


if __name__ == '__main__':
    from db import executor

    action, published = sys.argv[1:]
    journal = executor._journal_file_action

    def crash_at_publication(path, phase, *args):
        if phase == 'published' and published == '1':
            os._exit(78)
        journal(path, phase, *args)
        if phase == 'prepared' and published == '0':
            os._exit(78)

    executor._journal_file_action = crash_at_publication
    raise AssertionError(file_operation(action))
