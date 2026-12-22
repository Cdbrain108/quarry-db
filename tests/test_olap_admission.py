import sqlite3
from contextlib import closing

import pytest

from db import olap_cache, sandbox


def test_adjacent_large_integers_survive_numeric_affinity_and_aliases(workspace, monkeypatch):
    path = workspace / 'precision.db'
    monkeypatch.setattr('config.OLAP_CACHE_MIN_BYTES', 1)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('CREATE TABLE amounts(x NUMERIC)')
        db.executemany('INSERT INTO amounts VALUES (?)', [(2**53,), (2**53 + 1,)])
        sql = 'SELECT COUNT(DISTINCT a.x) FROM amounts AS a'
        expected = db.execute(sql).fetchone()[0]
    assert olap_cache.ensure_duckdb_cache(path) is not None
    result = sandbox.run_readonly_query(path, [sql])
    assert result.ok and result.rows == [[expected]] == [[2]]
    assert 'DuckDB OLAP' in result.effects[0]


@pytest.mark.parametrize(('declared_type', 'scanner_available'), [('REAL', True), ('', True), ('REAL', False)])
def test_native_reads_preserve_real_storage_and_restrict_external_access(workspace, monkeypatch, declared_type, scanner_available):
    path = workspace / 'real_precision.db'
    monkeypatch.setattr('config.OLAP_CACHE_MIN_BYTES', 1)
    monkeypatch.setenv('QUARRY_OLAP_PREFLIGHT', '1')
    if not scanner_available:
        monkeypatch.setattr(olap_cache, '_attach_scanner', lambda conn, path: False)
    sql = 'SELECT a.x FROM amounts AS a ORDER BY a.id'
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(f'CREATE TABLE amounts(id INTEGER PRIMARY KEY, x {declared_type})')
        db.executemany('INSERT INTO amounts(x) VALUES (?)', [(x,) for x in (
            0.12345678901234566, 0.12345678901234568, 0.9999999999999999, 1.7976931348623157e308, 5e-324, None,
        )])
        expected = [list(row) for row in db.execute(sql)]
    assert olap_cache.ensure_duckdb_cache(path) is not None
    preflight = olap_cache._preflight_bind_duckdb

    def check_settings(conn, query):
        assert conn.execute("SELECT current_setting('enable_external_access'), "
                            "current_setting('allow_unsigned_extensions')").fetchone() == (False, False)
        return preflight(conn, query)

    monkeypatch.setattr(olap_cache, '_preflight_bind_duckdb', check_settings)
    result = sandbox.run_readonly_query(path, [sql])
    assert result.ok and result.rows == expected
    assert 'DuckDB OLAP' in result.effects[0]


@pytest.mark.parametrize('reason', ['cold', 'ineligible', 'bind', 'execute'])
def test_expensive_source_scan_requires_admission(school, monkeypatch, reason):
    monkeypatch.setattr('config.OLAP_CACHE_MIN_BYTES', 1)
    monkeypatch.setattr(olap_cache, 'SQLITE_FALLBACK_MAX_MB', 0, raising=False)
    monkeypatch.setenv('QUARRY_BUDGETED_FALLBACK', '0')
    sql = 'SELECT COUNT(*) FROM students'
    if reason == 'cold':
        monkeypatch.setattr(olap_cache, 'schedule_olap_refresh', lambda path: False)
    else:
        assert olap_cache.ensure_duckdb_cache(school) is not None
        if reason == 'ineligible':
            sql = "SELECT COUNT(*) FROM students WHERE name GLOB 'A*'"
        elif reason == 'bind':
            sql = 'SELECT name, COUNT(*) FROM students GROUP BY roll_number'
        else:
            def unavailable(*args, **kwargs):
                raise RuntimeError('mirror unavailable')
            monkeypatch.setattr(olap_cache.duckdb, 'connect', unavailable)
    monkeypatch.setattr(sandbox, 'apply_statement', lambda *a: pytest.fail('unadmitted source query'))
    assert not sandbox.run_readonly_query(school, [sql]).ok
