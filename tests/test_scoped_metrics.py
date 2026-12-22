"""Phase 5 tests: scoped conditional metrics (H4, M7) and numerator/denominator safety."""

from __future__ import annotations

from sqlglot import parse_one

from agent.evidence import verify_sql_evidence


def _imdb_schema():
    return {
        "directors": {
            "kind": "table",
            "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "first_name", "type": "TEXT", "pk": 0, "not_null": False},
                {"name": "last_name", "type": "TEXT", "pk": 0, "not_null": False},
            ],
            "foreign_keys": [],
        },
        "movies": {
            "kind": "table",
            "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "name", "type": "TEXT", "pk": 0, "not_null": False},
                {"name": "rankscore", "type": "REAL", "pk": 0, "not_null": False},
            ],
            "foreign_keys": [],
        },
        "movies_directors": {
            "kind": "table",
            "columns": [
                {"name": "director_id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "movie_id", "type": "INTEGER", "pk": 1, "not_null": True},
            ],
            "foreign_keys": [
                {"from": "director_id", "table": "directors", "to": "id"},
                {"from": "movie_id", "table": "movies", "to": "id"},
            ],
        },
        "movies_genres": {
            "kind": "table",
            "columns": [
                {"name": "movie_id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "genre", "type": "TEXT", "pk": 1, "not_null": True},
            ],
            "foreign_keys": [{"from": "movie_id", "table": "movies", "to": "id"}],
        },
    }


def test_m7_conditional_counts_and_avg_preserve_filter_population():
    schema = _imdb_schema()
    req = "Compare Action and Drama movies: for each genre, show total movies, movies with rankscore >= 8.0, and average rankscore."
    step = {
        "kind": "sql",
        "target_entity": "movies",
        "aggregates": [
            {"table": "movies", "column": "id", "function": "COUNT", "distinct": True},
            {"table": "movies", "column": "rankscore", "function": "AVG"},
        ],
        "group_by": [{"table": "movies_genres", "column": "genre"}],
    }
    state = {"intent": "data_question", "user_request": req, "plan": [step], "step_index": 0}

    valid_sql = (
        "SELECT mg.genre, COUNT(DISTINCT m.id) AS total_movies, "
        "SUM(CASE WHEN m.rankscore >= 8.0 THEN 1 ELSE 0 END) AS high_rated_movies, "
        "AVG(m.rankscore) AS avg_rankscore "
        "FROM movies_genres mg JOIN movies m ON m.id = mg.movie_id "
        "WHERE mg.genre IN ('Action', 'Drama') GROUP BY mg.genre ORDER BY mg.genre"
    )
    ok, err = verify_sql_evidence([parse_one(valid_sql, read="sqlite")], schema, state)
    assert ok, err

    # COUNT(CASE WHEN ... ELSE 0 END) counts FALSE rows too -> MUST reject
    bad_count_else_zero = (
        "SELECT mg.genre, COUNT(DISTINCT m.id) AS total_movies, "
        "COUNT(CASE WHEN m.rankscore >= 8.0 THEN 1 ELSE 0 END) AS high_rated_movies, "
        "AVG(m.rankscore) AS avg_rankscore "
        "FROM movies_genres mg JOIN movies m ON m.id = mg.movie_id "
        "WHERE mg.genre IN ('Action', 'Drama') GROUP BY mg.genre ORDER BY mg.genre"
    )
    ok_bad_cnt, err_bad_cnt = verify_sql_evidence([parse_one(bad_count_else_zero, read="sqlite")], schema, state)
    assert not ok_bad_cnt
    assert "COUNT(CASE" in (err_bad_cnt or "")

    # AVG(CASE WHEN ... THEN col ELSE 0 END) distorts mean with zero -> MUST reject
    bad_avg_else_zero = (
        "SELECT mg.genre, COUNT(DISTINCT m.id) AS total_movies, "
        "SUM(CASE WHEN m.rankscore >= 8.0 THEN 1 ELSE 0 END) AS high_rated_movies, "
        "AVG(CASE WHEN mg.genre IN ('Action', 'Drama') THEN m.rankscore ELSE 0 END) AS avg_rankscore "
        "FROM movies_genres mg JOIN movies m ON m.id = mg.movie_id "
        "WHERE mg.genre IN ('Action', 'Drama') GROUP BY mg.genre ORDER BY mg.genre"
    )
    ok_bad_avg, err_bad_avg = verify_sql_evidence([parse_one(bad_avg_else_zero, read="sqlite")], schema, state)
    assert not ok_bad_avg
    assert "AVG(CASE" in (err_bad_avg or "")


def test_t2_percentage_indicator_avg_and_sum_remain_accepted():
    schema = _imdb_schema()
    req = "Top 3 genres and percentage of movies in each genre with rankscore >= 7.5."
    step = {
        "kind": "sql",
        "target_entity": "movies",
        "aggregates": [{"table": "movies", "column": "id", "function": "COUNT", "distinct": True}],
        "group_by": [{"table": "movies_genres", "column": "genre"}],
        "limit": 3,
    }
    state = {"intent": "data_question", "user_request": req, "plan": [step], "step_index": 0}

    sql_avg_ind = (
        "SELECT mg.genre, COUNT(DISTINCT m.id) AS movie_count, "
        "ROUND(AVG(CASE WHEN m.rankscore >= 7.5 THEN 100.0 ELSE 0 END), 2) AS pct_ge_7_5 "
        "FROM movies_genres mg JOIN movies m ON m.id = mg.movie_id "
        "GROUP BY mg.genre ORDER BY movie_count DESC LIMIT 3"
    )
    ok, err = verify_sql_evidence([parse_one(sql_avg_ind, read="sqlite")], schema, state)
    assert ok, err
