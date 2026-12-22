"""V2.6.1 tests for zero-cliff DuckDB OLAP preflight, binder logging, and budget-gated SQLite fallback."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from time import monotonic

import duckdb
import pytest

import config
from db import olap_cache


def _make_sample_db(path: Path) -> Path:
    conn = sqlite3.connect(str(path))
    conn.execute("CREATE TABLE ratings (userId INTEGER, movieId INTEGER, rating REAL)")
    conn.executemany(
        "INSERT INTO ratings VALUES (?, ?, ?)",
        [(1, 10, 4.5), (2, 10, 5.0), (3, 20, 3.0)],
    )
    conn.commit()
    conn.close()
    return path


def test_normalize_aggregate_ordering_rewrites_to_alias():
    sql = "SELECT movieId, COUNT(rating) AS rating_count FROM ratings GROUP BY movieId ORDER BY COUNT(rating) DESC"
    rewritten = olap_cache._normalize_duckdb_aggregate_ordering(sql)
    assert rewritten is not None
    assert "ORDER BY rating_count DESC" in rewritten


def test_preflight_bind_succeeds_on_valid_duckdb_query(tmp_path):
    duck_path = tmp_path / "test.duckdb"
    conn = duckdb.connect(str(duck_path))
    conn.execute("CREATE TABLE ratings (userId INTEGER, movieId INTEGER, rating DOUBLE)")
    duck_sql, err = olap_cache._preflight_bind_duckdb(
        conn,
        "SELECT movieId, COUNT(rating) AS rating_count FROM ratings GROUP BY movieId ORDER BY COUNT(rating) DESC",
    )
    conn.close()
    assert err is None
    assert duck_sql is not None


def test_forced_binder_exception_logs_message_and_blocks_large_sqlite_fallback(tmp_path, monkeypatch, caplog):
    db_path = _make_sample_db(tmp_path / "huge.db")
    monkeypatch.setattr(config, "OLAP_CACHE_MIN_BYTES", 0)
    monkeypatch.setattr(olap_cache, "SQLITE_FALLBACK_MAX_MB", 0.0001)  # simulate >250MB DB

    cache_path = olap_cache.ensure_duckdb_cache(db_path)
    assert cache_path is not None

    with caplog.at_level(logging.WARNING, logger="db.olap_cache"):
        res = olap_cache.run_olap_readonly(
            db_path,
            ["SELECT nonexistent_col FROM ratings"],
            deadline_mono=monotonic() + 5.0,
        )

    # Must NOT return None (which would silently trigger SQLite scan)
    assert res is not None
    assert res.ok is False
    assert "SQLite fallback was blocked" in res.error
    assert any("olap_bind_failed" in rec.message and "nonexistent_col" in rec.message for rec in caplog.records)


def test_budget_guard_allows_fallback_for_small_db_with_ample_budget(tmp_path):
    db_path = _make_sample_db(tmp_path / "small.db")
    allow, reason = olap_cache.can_fallback_to_sqlite(db_path, deadline_mono=monotonic() + 20.0)
    assert allow is True
    assert reason == "fallback_within_budget"


def test_budget_guard_blocks_when_below_sqlite_floor(tmp_path):
    db_path = _make_sample_db(tmp_path / "small.db")
    allow, reason = olap_cache.can_fallback_to_sqlite(db_path, deadline_mono=monotonic() + 1.0)
    assert allow is False
    assert "below_sqlite_floor" in reason


def test_olap_health_records_build_failure(tmp_path, monkeypatch):
    db_path = _make_sample_db(tmp_path / "broken.db")
    monkeypatch.setattr(config, "OLAP_CACHE_MIN_BYTES", 0)

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated sqlite extension load failure")

    monkeypatch.setattr(olap_cache, "_infer_sqlite_types", lambda *a, **k: ({}, set()))
    monkeypatch.setattr(duckdb, "connect", lambda *a, **k: _boom())

    assert olap_cache.ensure_duckdb_cache(db_path) is None
    assert 'simulated sqlite extension' in olap_cache.get_olap_health()['last_build_errors']['broken']
