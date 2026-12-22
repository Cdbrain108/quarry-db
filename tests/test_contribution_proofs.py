"""Phase 2 metric contribution proofs: M:N bridges, group minimum fanout, and dedup negative controls."""

from __future__ import annotations

import sqlite3
from contextlib import closing

from sqlglot import parse_one

from agent.evidence import verify_sql_evidence


def _bridge_schema():
    return {
        "directors": {
            "kind": "table",
            "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1},
                {"name": "first_name", "type": "TEXT", "pk": 0},
                {"name": "last_name", "type": "TEXT", "pk": 0},
            ],
            "foreign_keys": [],
        },
        "movies": {
            "kind": "table",
            "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1},
                {"name": "name", "type": "TEXT", "pk": 0},
                {"name": "rankscore", "type": "REAL", "pk": 0},
            ],
            "foreign_keys": [],
        },
        "movies_directors": {
            "kind": "table",
            "columns": [
                {"name": "director_id", "type": "INTEGER", "pk": 1},
                {"name": "movie_id", "type": "INTEGER", "pk": 1},
            ],
            "foreign_keys": [
                {"from": "director_id", "table": "directors", "to": "id"},
                {"from": "movie_id", "table": "movies", "to": "id"},
            ],
        },
        "movies_genres": {
            "kind": "table",
            "columns": [
                {"name": "movie_id", "type": "INTEGER", "pk": 1},
                {"name": "genre", "type": "TEXT", "pk": 1},
            ],
            "foreign_keys": [{"from": "movie_id", "table": "movies", "to": "id"}],
        },
        "actors": {
            "kind": "table",
            "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1},
                {"name": "first_name", "type": "TEXT", "pk": 0},
            ],
            "foreign_keys": [],
        },
        "roles": {
            "kind": "table",
            "columns": [
                {"name": "actor_id", "type": "INTEGER", "pk": 1},
                {"name": "movie_id", "type": "INTEGER", "pk": 1},
                {"name": "role", "type": "TEXT", "pk": 1},
            ],
            "foreign_keys": [
                {"from": "actor_id", "table": "actors", "to": "id"},
                {"from": "movie_id", "table": "movies", "to": "id"},
            ],
        },
    }


def test_h6_director_min10_movies_avg_rankscore_accepts_safe_shapes_and_oracle():
    schema = _bridge_schema()
    step = {
        "kind": "sql",
        "target_entity": "directors",
        "aggregates": [{"table": "movies", "column": "rankscore", "function": "AVG"}],
        "group_by": [{"table": "directors", "column": "id"}],
        "limit": 5,
    }
    state = {
        "intent": "data_question",
        "user_request": "Among directors who directed at least 10 movies with a non-null rankscore, who are the top 5 by average movie rankscore?",
        "plan": [step],
        "step_index": 0,
    }
    for having in ("COUNT(*) >= 10", "COUNT(DISTINCT m.id) >= 10", "COUNT(m.id) >= 10"):
        sql = (
            "SELECT d.id, d.first_name, d.last_name, AVG(m.rankscore) AS avg_score "
            "FROM directors d JOIN movies_directors md ON md.director_id = d.id "
            "JOIN movies m ON m.id = md.movie_id WHERE m.rankscore IS NOT NULL "
            f"GROUP BY d.id, d.first_name, d.last_name HAVING {having} ORDER BY avg_score DESC LIMIT 5"
        )
        ok, err = verify_sql_evidence([parse_one(sql, read="sqlite")], schema, state)
        assert ok, (having, err)

    # 9 rated + 1 NULL must fail >= 10 threshold under WHERE m.rankscore IS NOT NULL oracle
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript(
            "CREATE TABLE directors(id INT PRIMARY KEY, first_name TEXT, last_name TEXT);"
            "CREATE TABLE movies(id INT PRIMARY KEY, name TEXT, rankscore REAL);"
            "CREATE TABLE movies_directors(director_id INT, movie_id INT, PRIMARY KEY(director_id, movie_id));"
            "INSERT INTO directors VALUES (1, 'Nine', 'PlusNull');"
        )
        for i in range(1, 10):
            conn.execute("INSERT INTO movies VALUES (?, ?, ?)", (i, f"M{i}", 9.0))
            conn.execute("INSERT INTO movies_directors VALUES (1, ?)", (i,))
        conn.execute("INSERT INTO movies VALUES (10, 'M10', NULL)")
        conn.execute("INSERT INTO movies_directors VALUES (1, 10)")
        rows = conn.execute(
            "SELECT d.id, AVG(m.rankscore) FROM directors d "
            "JOIN movies_directors md ON md.director_id = d.id "
            "JOIN movies m ON m.id = md.movie_id WHERE m.rankscore IS NOT NULL "
            "GROUP BY d.id HAVING COUNT(DISTINCT m.id) >= 10"
        ).fetchall()
        assert rows == []


def test_mn_bridge_needing_dedup_rejects_flat_and_accepts_distinct_pairs():
    schema = _bridge_schema()
    step = {
        "kind": "sql",
        "target_entity": "actors",
        "aggregates": [{"table": "movies", "column": "rankscore", "function": "AVG"}],
        "group_by": [{"table": "actors", "column": "id"}],
    }
    state = {"intent": "data_question", "user_request": "Show average movie rankscore per actor.", "plan": [step], "step_index": 0}

    flat_sql = (
        "SELECT a.id, AVG(m.rankscore) FROM actors a "
        "JOIN roles r ON r.actor_id = a.id JOIN movies m ON m.id = r.movie_id GROUP BY a.id"
    )
    ok_flat, err_flat = verify_sql_evidence([parse_one(flat_sql, read="sqlite")], schema, state)
    assert not ok_flat and "fanout" in (err_flat or "").lower()

    dedup_sql = (
        "WITH pair_roles AS (SELECT DISTINCT actor_id, movie_id FROM roles) "
        "SELECT a.id, AVG(m.rankscore) FROM actors a "
        "JOIN pair_roles r ON r.actor_id = a.id JOIN movies m ON m.id = r.movie_id GROUP BY a.id"
    )
    ok_dedup, err_dedup = verify_sql_evidence([parse_one(dedup_sql, read="sqlite")], schema, state)
    assert ok_dedup, err_dedup
