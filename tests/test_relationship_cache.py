"""Regression tests for P0-2: cross-turn verified-relationship caching and timeout retry-once."""

from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from db import relationships


def _build_undeclared_fk_db(path: Path) -> dict:
    with closing(sqlite3.connect(str(path))) as conn:
        conn.executescript(
            """
            CREATE TABLE movies (movieId INTEGER PRIMARY KEY, title TEXT);
            CREATE TABLE ratings (userId INTEGER, movieId INTEGER, rating REAL);
            INSERT INTO movies VALUES (1, 'Alpha (1994)'), (2, 'Beta (1995)'), (3, 'Gamma (1996)');
            INSERT INTO ratings VALUES (10, 1, 5.0), (11, 2, 4.5), (12, 3, 4.0);
            """
        )
        conn.commit()
    return {
        "movies": {
            "kind": "table",
            "columns": [
                {"name": "movieId", "type": "INTEGER", "pk": 1},
                {"name": "title", "type": "TEXT", "pk": 0},
            ],
            "foreign_keys": [],
        },
        "ratings": {
            "kind": "table",
            "columns": [
                {"name": "userId", "type": "INTEGER", "pk": 0},
                {"name": "movieId", "type": "INTEGER", "pk": 0},
                {"name": "rating", "type": "REAL", "pk": 0},
            ],
            "foreign_keys": [],
        },
    }


class TestRelationshipCacheAndRetry(unittest.TestCase):
    def setUp(self):
        relationships.clear_relationship_cache()

    def tearDown(self):
        relationships.clear_relationship_cache()

    def test_wal_changes_invalidate_both_positive_and_negative_proofs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'source.db'
            schema = _build_undeclared_fk_db(path)
            with closing(sqlite3.connect(path, isolation_level=None)) as writer:
                self.assertEqual(writer.execute('PRAGMA journal_mode=WAL').fetchone(), ('wal',))
                writer.execute('PRAGMA wal_autocheckpoint=0')
                writer.execute('PRAGMA wal_checkpoint(TRUNCATE)')
                main = path.read_bytes()
                prove = lambda: relationships.resolve_metric_relationship(schema, 'movies', 'ratings', db_path=path)
                with patch.object(relationships, '_check_keys', wraps=relationships._check_keys) as probes:
                    self.assertIsNotNone(prove())
                    writer.execute('INSERT INTO ratings VALUES (18,99,3)')
                    self.assertIsNone(prove())
                    self.assertIsNone(prove())
                    writer.execute("INSERT INTO movies VALUES (99,'Delta')")
                    self.assertIsNotNone(prove())
                    self.assertEqual(probes.call_count, 3)
                self.assertEqual(path.read_bytes(), main)

    def test_cross_turn_cache_avoids_repeat_probes(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "catalog.db"
            schema = _build_undeclared_fk_db(db_path)

            real_check = relationships._check_keys
            calls = []

            def counting_check(*args, **kwargs):
                calls.append(args[1:])
                return real_check(*args, **kwargs)

            with patch.object(relationships, "_check_keys", side_effect=counting_check):
                first = relationships.resolve_metric_relationship(schema, "movies", "ratings", db_path=db_path)
                second = relationships.resolve_metric_relationship(schema, "movies", "ratings", db_path=db_path)

            self.assertIsNotNone(first)
            self.assertEqual(first["source"], "verified_key")
            self.assertEqual(first, second)
            self.assertEqual(len(calls), 1, "Second turn should hit cross-turn relationship cache")

    def test_cache_invalidates_when_db_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "catalog.db"
            schema = _build_undeclared_fk_db(db_path)

            real_check = relationships._check_keys
            calls = []

            def counting_check(*args, **kwargs):
                calls.append(1)
                return real_check(*args, **kwargs)

            with patch.object(relationships, "_check_keys", side_effect=counting_check):
                relationships.resolve_metric_relationship(schema, "movies", "ratings", db_path=db_path)
                with closing(sqlite3.connect(str(db_path))) as conn:
                    conn.execute("INSERT INTO movies VALUES (4, 'Delta (1997)')")
                    conn.commit()
                # Ensure mtime_ns ticks even on coarse filesystems.
                st = db_path.stat()
                os.utime(db_path, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
                relationships.resolve_metric_relationship(schema, "movies", "ratings", db_path=db_path)

            self.assertEqual(len(calls), 2, "DB modification must invalidate cached relationship")

    def test_transient_probe_timeout_retries_once_and_succeeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "catalog.db"
            schema = _build_undeclared_fk_db(db_path)

            real_check = relationships._check_keys
            attempts = []

            def flaky_check(*args, **kwargs):
                attempts.append(1)
                if len(attempts) == 1:
                    raise TimeoutError("Simulated cold-start SQLite busy timeout")
                return real_check(*args, **kwargs)

            with patch.object(relationships, "_check_keys", side_effect=flaky_check):
                res = relationships.resolve_metric_relationship(schema, "movies", "ratings", db_path=db_path)

            self.assertEqual(len(attempts), 2)
            self.assertIsNotNone(res)
            self.assertEqual(res["entity_column"], "movieId")
            self.assertEqual(res["fact_column"], "movieId")

    def test_parallel_cold_start_probes_complete_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "catalog.db"
            schema = _build_undeclared_fk_db(db_path)

            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = [
                    pool.submit(relationships.resolve_metric_relationship, schema, "movies", "ratings", db_path=db_path)
                    for _ in range(4)
                ]
                results = [f.result() for f in futs]

            self.assertEqual(len(results), 4)
            for res in results:
                self.assertIsNotNone(res)
                self.assertEqual(res["source"], "verified_key")


if __name__ == "__main__":
    unittest.main()
