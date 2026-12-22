"""Phase 2 composite grain, rank-before-expansion DAG, and multi-key preview critic tests."""

from __future__ import annotations

import sqlite3
from contextlib import closing

from sqlglot import parse_one

from agent.analytical_dag import (
    AggregateToGrain,
    DagMeasure,
    DagSchema,
    ForeignKeyProof,
    RankCutoff,
    RankedExpansion,
    Scan,
    TableMeta,
    compile_dag_sql,
)
from agent.evidence import verify_sql_evidence
from agent.nodes.review_result import evaluate_result_deterministically


def _imdb_like_schema():
    return {
        "actors": {
            "kind": "table",
            "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1},
                {"name": "first_name", "type": "TEXT", "pk": 0},
                {"name": "last_name", "type": "TEXT", "pk": 0},
            ],
            "foreign_keys": [],
        },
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


def test_h7_composite_pair_grain_allows_pair_grouping_and_rejects_coarse_actor_only():
    schema = _imdb_like_schema()
    step = {
        "kind": "sql",
        "target_entity": "roles",
        "aggregates": [{"table": "roles", "column": "role", "function": "COUNT", "distinct": True}],
        "group_by": [{"table": "roles", "column": "actor_id"}, {"table": "roles", "column": "movie_id"}],
        "having": [{"aggregate": "COUNT_DISTINCT", "column": {"table": "roles", "column": "role"}, "operator": ">", "threshold": 3}],
        "order_by": [{"table": "roles", "column": "role", "function": "COUNT", "distinct": True, "direction": "DESC"}],
        "limit": 5,
    }
    state = {
        "intent": "data_question",
        "user_request": "Which actors played more than 3 distinct roles in a single movie? Return top 5 actor-movie pairs by role count.",
        "plan": [step],
        "step_index": 0,
    }
    sql_ok = (
        "SELECT a.first_name, a.last_name, m.name, COUNT(DISTINCT r.role) AS role_cnt "
        "FROM roles r JOIN actors a ON a.id = r.actor_id JOIN movies m ON m.id = r.movie_id "
        "GROUP BY r.actor_id, r.movie_id, a.first_name, a.last_name, m.name "
        "HAVING COUNT(DISTINCT r.role) > 3 ORDER BY role_cnt DESC LIMIT 5"
    )
    ok, err = verify_sql_evidence([parse_one(sql_ok, read="sqlite")], schema, state)
    assert ok, err

    # Grouping by actor_id alone merges 2 roles in movie 1 + 2 roles in movie 2 into 4 -> must fail
    sql_coarse = (
        "SELECT a.first_name, a.last_name, COUNT(DISTINCT r.role) AS role_cnt "
        "FROM roles r JOIN actors a ON a.id = r.actor_id "
        "GROUP BY r.actor_id, a.first_name, a.last_name "
        "HAVING COUNT(DISTINCT r.role) > 3 ORDER BY role_cnt DESC LIMIT 5"
    )
    ok_bad, _ = verify_sql_evidence([parse_one(sql_coarse, read="sqlite")], schema, state)
    assert not ok_bad


def test_m9_ranked_expansion_dag_and_verifier():
    schema = _imdb_like_schema()
    step = {
        "kind": "sql",
        "target_entity": "movies",
        "aggregates": [{"table": "roles", "column": "actor_id", "function": "COUNT", "distinct": True}],
        "order_by": [{"table": "roles", "column": "actor_id", "function": "COUNT", "distinct": True, "direction": "DESC"}],
        "limit": 2,
    }
    state = {
        "intent": "data_question",
        "user_request": "Which 2 movies have the largest number of distinct actors in roles? Show movie name, actor count, and director name.",
        "plan": [step],
        "step_index": 0,
    }
    dag_schema = DagSchema(
        tables={
            "movies": TableMeta("movies", {"id": "identifier", "name": "dimension"}, pk=("id",)),
            "roles": TableMeta("roles", {"actor_id": "key", "movie_id": "key", "role": "dimension"}, pk=("actor_id", "movie_id", "role")),
        },
        fks=[ForeignKeyProof("roles", "movie_id", "movies", "id")],
    )
    top_movies = RankCutoff(
        AggregateToGrain(
            Scan(dag_schema, "roles"),
            (("roles", "movie_id"),),
            (DagMeasure("actor_cnt", "count_distinct", "roles", "actor_id"),),
        ),
        by_measure="actor_cnt",
        direction="desc",
        k=2,
    )
    expanded = RankedExpansion(
        top_k=top_movies,
        top_alias="top_m",
        expansion_joins=(
            ("m", "movies", "top_m", "movie_id", "id"),
            ("md", "movies_directors", "m", "id", "movie_id"),
            ("d", "directors", "md", "director_id", "id"),
        ),
        select_cols=(
            ("m", "name", "movie_name"),
            ("top_m", "actor_cnt", "actor_cnt"),
            ("d", "first_name", "first_name"),
            ("d", "last_name", "last_name"),
        ),
    )
    sql_m9 = compile_dag_sql(expanded, dialect="sqlite")
    ok, err = verify_sql_evidence([parse_one(sql_m9, read="sqlite")], schema, state)
    assert ok, err

    # Two top movies with multiple directors produce 3 rows without violating 2-movie cutoff
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript(
            "CREATE TABLE movies(id INT, name TEXT);"
            "CREATE TABLE directors(id INT, first_name TEXT, last_name TEXT);"
            "CREATE TABLE movies_directors(director_id INT, movie_id INT);"
            "CREATE TABLE roles(actor_id INT, movie_id INT, role TEXT);"
            "INSERT INTO movies VALUES (1,'Hit'),(2,'Second');"
            "INSERT INTO directors VALUES (10,'A','One'),(11,'B','Two'),(12,'C','Three');"
            "INSERT INTO movies_directors VALUES (10,1),(11,1),(12,2);"
            "INSERT INTO roles VALUES (1,1,'r1'),(2,1,'r2'),(3,1,'r3'),(1,2,'r1'),(2,2,'r2');"
        )
        rows = conn.execute(sql_m9).fetchall()
        assert rows == [("Hit", 3, "A", "One"), ("Hit", 3, "B", "Two"), ("Second", 2, "C", "Three")]


def test_review_result_uses_complete_composite_key_arity():
    # Two distinct (actor_id, movie_id) pairs sharing actor_id=1 must pass when both key columns are present
    res_ok = evaluate_result_deterministically(
        rows=[(1, 10, "RoleA", 5), (1, 20, "RoleB", 4)],
        columns=["actor_id", "movie_id", "movie", "role_cnt"],
        expected_entity="actors",
        expected_grain="per_entity",
        entity_row_count=1,
        key_columns=["actor_id", "movie_id"],
    )
    assert res_ok.verdict == "accept", res_ok

    # Actual duplicate pair (1, 10) twice still triggers fanout retry
    res_dup = evaluate_result_deterministically(
        rows=[(1, 10, "RoleA", 5), (1, 10, "RoleA", 5)],
        columns=["actor_id", "movie_id", "movie", "role_cnt"],
        expected_entity="actors",
        expected_grain="per_entity",
        entity_row_count=1,
        key_columns=["actor_id", "movie_id"],
    )
    assert res_dup.verdict == "retry"
