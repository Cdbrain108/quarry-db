import sqlite3
from contextlib import closing
from threading import Event
from time import monotonic

import pytest

from db.inspector import get_schema
from db.relationships import resolve_metric_relationship


def resolve(path, **budgets):
    return resolve_metric_relationship(get_schema(path), "movies", "ratings", db_path=path, **budgets)


def test_declared_relationship_needs_no_data_probe_and_uses_implicit_pk(tmp_path):
    path = tmp_path / "declared.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript("""
            CREATE TABLE movies(id INTEGER PRIMARY KEY, title TEXT);
            CREATE TABLE ratings(subject INTEGER REFERENCES movies, rating REAL);
        """)
    link = resolve_metric_relationship(get_schema(path), "movies", "ratings")
    assert (link["entity_column"], link["fact_column"], link["source"]) == ("id", "subject", "declared_fk")


@pytest.mark.parametrize("foreign_keys", [
    "FOREIGN KEY (movieId, part) REFERENCES movies(movieId, part)",
    "FOREIGN KEY (movieId) REFERENCES movies(movieId), FOREIGN KEY (part) REFERENCES movies(part)",
])
def test_multiple_declared_endpoints_do_not_become_single_column_joins(tmp_path, foreign_keys):
    path = tmp_path / "ambiguous.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE movies(movieId INTEGER, part INTEGER, PRIMARY KEY(movieId, part))")
        conn.execute(f"CREATE TABLE ratings(movieId INTEGER, part INTEGER, {foreign_keys})")
    assert resolve(path) is None


def test_small_indexless_csv_import_proves_both_ends_and_rejects_orphans_and_duplicate_entities(tmp_path):
    path = tmp_path / "movies.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE movies(movieId BIGINT, title TEXT)")
        conn.execute("CREATE TABLE ratings(movie_id INTEGER, rating REAL)")
        conn.executemany("INSERT INTO movies VALUES (?, ?)", [(3, "First"), (8, "Second")])
        conn.executemany("INSERT INTO ratings VALUES (?, ?)", [(3, 5), (8, 2), (3, 1)])
    link = resolve(path)
    assert (link["entity_column"], link["fact_column"], link["coverage"]) == ("movieId", "movie_id", "complete")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("INSERT INTO ratings VALUES (99, 1)")
    assert resolve(path) is None
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("DELETE FROM ratings WHERE movie_id=99")
        conn.execute("INSERT INTO movies VALUES (3, 'Another')")
    assert resolve(path) is None


@pytest.mark.parametrize(("parent_column", "child_column"), [
    ("id INTEGER", "id INTEGER"),
    ("movieId TEXT", "movieId INTEGER"),
    ("movieId INTEGER", "movieId INTEGER REFERENCES other(id)"),
    ("movieId INTEGER", "movieId INTEGER, movie_id INTEGER"),
])
def test_shared_values_alone_do_not_establish_a_relationship(tmp_path, parent_column, child_column):
    path = tmp_path / "coincidence.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE other(id INTEGER PRIMARY KEY)")
        conn.execute(f"CREATE TABLE movies({parent_column})")
        conn.execute(f"CREATE TABLE ratings({child_column})")
        conn.execute("INSERT INTO movies VALUES (1)")
        column = child_column.split(" ", 1)[0]
        conn.execute(f"INSERT INTO ratings({column}) VALUES (1)")
    assert resolve(path) is None


def test_large_fact_checks_unique_parent_and_samples_the_indexed_key_range(tmp_path):
    path = tmp_path / "import.db"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE movies(movieId BIGINT, title TEXT);
            CREATE UNIQUE INDEX pk_movies ON movies(movieId);
            CREATE TABLE ratings(movieId BIGINT, userId BIGINT, rating DOUBLE);
            CREATE UNIQUE INDEX pk_ratings ON ratings(userId, movieId);
            CREATE INDEX idx_ratings_movie ON ratings(movieId);
            INSERT INTO movies VALUES (10, 'First'), (9000, 'Last');
        """)
        conn.executemany("INSERT INTO ratings VALUES (?, ?, 5)", [(10, i) for i in range(1200)] + [(9000, 1)])
    link = resolve(path)
    assert link["source"] == "verified_key" and link["coverage"] == "sampled"
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("INSERT INTO ratings VALUES (10000, 7, 2)")
    assert resolve(path) is None
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("DELETE FROM ratings WHERE movieId=10000")
        conn.execute("DROP INDEX idx_ratings_movie")
    assert resolve(path) is None


def test_cancelled_or_expired_read_does_no_file_io():
    schema = {
        "movies": {"kind": "table", "columns": [{"name": "movieId", "type": "integer"}]},
        "ratings": {"kind": "table", "columns": [{"name": "movieId", "type": "integer"}]},
    }
    cancel = Event()
    cancel.set()
    for budgets in ({"cancel_event": cancel}, {"deadline_mono": monotonic() - 1}):
        assert resolve_metric_relationship(schema, "movies", "ratings", db_path=object(), **budgets) is None
