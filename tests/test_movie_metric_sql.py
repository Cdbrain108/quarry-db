import sqlite3
from contextlib import closing

import pytest
from sqlglot import parse_one
from sqlglot.optimizer.scope import traverse_scope

from agent.sql_constraints import check_read_requirements


SCHEMA = {
    "movies": {"columns": [{"name": "movieId", "pk": 1}, {"name": "title"}]},
    "ratings": {"columns": [{"name": "movieId"}, {"name": "userId"}, {"name": "rating"}]},
}
STEP = {
    "metric_relationships": [{"entity_table": "movies", "entity_column": "movieId",
                              "fact_table": "ratings", "fact_column": "movieId", "source": "declared_fk"}],
    "aggregates": [{"function": "MAX", "table": "ratings", "column": "rating"}],
    "alternative_definition_aggregates": [{"function": "AVG", "table": "ratings", "column": "rating"}],
}
QUESTION = "which movie having highest rating score?"
JOIN = " FROM movies m JOIN ratings r ON m.movieId = r.movieId "
ALL_WINNERS = ("SELECT DISTINCT m.movieId, m.title, r.rating" + JOIN
               + "WHERE r.rating = (SELECT MAX(rating) FROM ratings) ORDER BY m.movieId")
PER_MOVIE = "SELECT m.movieId, m.title, MAX(r.rating) AS score" + JOIN + "GROUP BY m.movieId, m.title "


def check_winner(sql, question=QUESTION, **fields):
    scopes = traverse_scope(parse_one(sql, read="sqlite"))
    step = {**STEP, **fields}
    return check_read_requirements(scopes, SCHEMA, {"plan": [step], "user_request": question},
                                   step, "movies", {"movies", "movie"})


def test_all_movies_tied_on_the_highest_single_rating():
    assert check_winner(ALL_WINNERS, limit=1, order_by=[{
        "table": "ratings", "column": "rating", "function": "MAX", "direction": "DESC",
    }]) is None
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript("""
            CREATE TABLE movies(movieId INTEGER PRIMARY KEY, title TEXT);
            CREATE TABLE ratings(movieId INTEGER, userId INTEGER, rating REAL);
            INSERT INTO movies VALUES (1,'Alpha'), (2,'Beta'), (3,'Gamma');
            INSERT INTO ratings VALUES (1,1,1), (1,2,5), (2,1,5), (2,2,5), (3,1,4);
        """)
        assert conn.execute(ALL_WINNERS).fetchall() == [(1, "Alpha", 5.0), (2, "Beta", 5.0)]


@pytest.mark.parametrize("sql,valid", [
    (PER_MOVIE + "ORDER BY score DESC, m.movieId LIMIT 1", True),
    (PER_MOVIE + "ORDER BY score ASC LIMIT 1", False),
    (PER_MOVIE + "ORDER BY score DESC LIMIT 1 OFFSET 1", False),
    (PER_MOVIE, False),
    (PER_MOVIE + "ORDER BY AVG(r.rating) DESC LIMIT 1", False),
    (PER_MOVIE.replace("m.title, MAX", "m.title, AVG(r.rating), MAX") + "ORDER BY score DESC LIMIT 1", False),
    (ALL_WINNERS.replace("MAX(rating)", "AVG(rating)"), False),
    (ALL_WINNERS.replace("MAX(rating) FROM ratings", "MAX(r.rating) FROM ratings AS unrelated"), False),
    (ALL_WINNERS.replace("MAX(rating) FROM ratings", "MAX(rating) FROM ratings WHERE movieId = m.movieId"), False),
    ("WITH scores AS (" + PER_MOVIE + "), ranked AS "
     "(SELECT scores.*, DENSE_RANK() OVER (ORDER BY score DESC) AS place FROM scores) "
     "SELECT movieId, title, score FROM ranked WHERE place = 1", True),
])
def test_related_metric_actually_selects_the_winner(sql, valid):
    assert (check_winner(sql) is None) == valid


def test_explicit_ties_and_ordinary_summary_have_different_bounds():
    assert check_winner(PER_MOVIE + "ORDER BY score DESC LIMIT 1", QUESTION + " Include all ties.")
    assert check_winner(ALL_WINNERS, QUESTION + " Include all ties.") is None
    assert check_winner(PER_MOVIE, "Show the highest rating for each movie.") is None


COUNT_STEP = {
    "metric_relationships": [{"entity_table": "movies", "entity_column": "movieId",
                              "fact_table": "ratings", "fact_column": "movieId", "source": "verified_key"}],
    "aggregates": [{"function": "COUNT", "table": "ratings", "column": "movieId"}],
    "group_by": [{"table": "movies", "column": "movieId"}, {"table": "movies", "column": "title"}],
    "order_by": [{"function": "COUNT", "table": "ratings", "column": "movieId", "direction": "DESC"}],
}
COUNT_SQL = ("SELECT m.movieId, m.title, COUNT(r.movieId) AS rating_count FROM movies m "
             "JOIN ratings r ON m.movieId = r.movieId GROUP BY m.movieId, m.title ORDER BY rating_count DESC")


def check_count(step):
    scopes = traverse_scope(parse_one(COUNT_SQL, read="sqlite"))
    return check_read_requirements(scopes, SCHEMA, {"plan": [step], "user_request": "Which movies have the most ratings?"},
                                   step, "movies", {"movies", "movie"})


def test_join_encoded_as_predicate_is_not_demanded_as_a_literal_filter():
    # A planner may write the join itself as movies.movieId = "ratings.movieId".
    # That is a column reference, not a literal filter the SQL must apply.
    step = {**COUNT_STEP, "predicates": [{"table": "movies", "column": "movieId",
                                          "operator": "=", "value": "ratings.movieId"}]}
    assert check_count(step) is None


def test_qualified_count_star_binds_to_its_table():
    step = {**COUNT_STEP,
            "aggregates": [{"function": "COUNT", "table": "ratings", "column": "*"}],
            "order_by": [{"function": "COUNT", "table": "ratings", "column": "*", "direction": "DESC"}]}
    sql = ("SELECT m.movieId, m.title, COUNT(r.*) AS rating_count FROM movies m "
           "LEFT JOIN ratings r ON m.movieId = r.movieId GROUP BY m.movieId, m.title ORDER BY COUNT(r.*) DESC")
    scopes = traverse_scope(parse_one(sql, read="sqlite"))
    assert check_read_requirements(scopes, SCHEMA, {"plan": [step], "user_request": "Which movies have the most ratings?"},
                                   step, "movies", {"movies", "movie"}) is None


def test_literal_filter_is_still_demanded_without_a_matching_relationship():
    step = {"predicates": [{"table": "movies", "column": "movieId", "operator": "=", "value": "ratings.movieId"}],
            "aggregates": COUNT_STEP["aggregates"], "group_by": COUNT_STEP["group_by"],
            "order_by": COUNT_STEP["order_by"]}
    error = check_count(step)
    assert error and "required filter" in error


@pytest.mark.parametrize("sql,valid", [
    ("SELECT m.title, AVG(r.rating) AS score" + JOIN
     + "GROUP BY m.movieId, m.title HAVING COUNT(*) >= 2 ORDER BY score DESC LIMIT 1", True),
    ("SELECT m.title, AVG(r.rating) AS score" + JOIN
     + "GROUP BY m.movieId, m.title HAVING COUNT(r.rating) >= 2 ORDER BY score DESC LIMIT 1", False),
    ("SELECT m.title, AVG(r.rating) AS score" + JOIN
     + "GROUP BY m.movieId, m.title ORDER BY score DESC LIMIT 1", False),
    ("SELECT m.title, AVG(r.rating) AS score" + JOIN
     + "GROUP BY m.movieId, m.title HAVING COUNT(*) >= 2 ORDER BY score ASC LIMIT 1", False),
    ("SELECT m.title, AVG(r.rating) AS score" + JOIN
     + "GROUP BY m.movieId, m.title HAVING COUNT(*) >= 2 ORDER BY score DESC", False),
    ("WITH scores AS (SELECT movieId, AVG(rating) AS score, COUNT(*) AS n FROM ratings GROUP BY movieId) "
     "SELECT m.title, s.score FROM scores s JOIN movies m ON m.movieId = s.movieId "
     "WHERE s.n > 1 ORDER BY s.score DESC LIMIT 1", True),
])
def test_minimum_number_of_related_rows_uses_a_group_filter(sql, valid):
    scopes = traverse_scope(parse_one(sql, read="sqlite"))
    step = {"aggregates": [{"function": "AVG", "table": "ratings", "column": "rating"}]}
    request = "Among movies with at least 2 ratings, which has the highest average rating?"
    reason = check_read_requirements(scopes, SCHEMA, {"plan": [step], "user_request": request},
                                     step, "movies", {"movies", "movie"})
    assert (reason is None) == valid, reason


@pytest.mark.parametrize("group,projection,valid", [
    ("m.movieId, m.title", "m.title, AVG(r.rating) AS score", True),
    ("m.title", "m.title, AVG(r.rating) AS score", False),
    ("m.movieId", "m.title", False),
])
def test_average_ranking_returns_its_measure_and_preserves_verified_id_grain(group, projection, valid):
    step = {"group_by": [{"table": "movies", "column": "movieId"}],
            "metric_relationships": COUNT_STEP["metric_relationships"]}
    sql = f"SELECT {projection}" + JOIN + f"GROUP BY {group} HAVING COUNT(*) >= 2 ORDER BY AVG(r.rating) DESC LIMIT 1"
    request = "Which single movie has the highest average rating among movies with at least 2 ratings?"
    reason = check_read_requirements(traverse_scope(parse_one(sql)), SCHEMA, {"plan": [step], "user_request": request},
                                     step, "movies", {"movie", "movies"})
    assert (reason is None) == valid, reason
