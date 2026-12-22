"""Direct SQLite uploads are staged, validated, and never partially published."""
from contextlib import closing
from io import BytesIO
import sqlite3

import pytest

from db import import_files
from db.manager import list_databases


def _upload_bytes(tmp_path, script):
    source = tmp_path / 'incoming'
    source.mkdir(exist_ok=True)
    path = source / 'candidate.db'
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(script)
        conn.commit()
    return path.read_bytes()


def _workspace_databases(workspace):
    return sorted(list_databases())


def test_sqlite_upload_rejects_view_and_virtual_table_without_publishing(workspace, tmp_path):
    view_db = _upload_bytes(tmp_path, "CREATE TABLE t(id INTEGER); INSERT INTO t VALUES(1); CREATE VIEW v AS SELECT * FROM t;")
    with pytest.raises(ValueError, match='ordinary stored tables'):
        import_files.import_dataset([('candidate.db', BytesIO(view_db))])
    assert _workspace_databases(workspace) == []

    virtual_db = _upload_bytes(tmp_path, "CREATE VIRTUAL TABLE docs USING fts5(body); INSERT INTO docs VALUES('x');")
    with pytest.raises(ValueError, match='ordinary stored tables'):
        import_files.import_dataset([('candidate.db', BytesIO(virtual_db))])
    assert _workspace_databases(workspace) == []


def test_sqlite_upload_enforces_cumulative_row_limit_before_publication(workspace, tmp_path, monkeypatch):
    monkeypatch.setattr(import_files, 'MAX_ROWS', 3)
    payload = _upload_bytes(
        tmp_path,
        "CREATE TABLE a(id INTEGER); INSERT INTO a VALUES(1),(2);"
        "CREATE TABLE b(id INTEGER); INSERT INTO b VALUES(3),(4);",
    )
    with pytest.raises(ValueError, match='2,000,000|rows at a time'):
        import_files.import_dataset([('candidate.db', BytesIO(payload))])
    assert _workspace_databases(workspace) == []


def test_sqlite_upload_imports_valid_small_database(workspace, tmp_path):
    payload = _upload_bytes(tmp_path, "CREATE TABLE t(id INTEGER PRIMARY KEY, label TEXT); INSERT INTO t VALUES(1,'one');")
    name, tables = import_files.import_dataset([('candidate.db', BytesIO(payload))])
    assert name == 'candidate'
    assert tables == [{'name': 't', 'rows': 1, 'columns': 2}]
    assert _workspace_databases(workspace) == ['candidate']
