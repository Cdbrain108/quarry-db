import sqlite3
from contextlib import closing

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from sqlglot import parse_one
from sqlglot.optimizer.scope import traverse_scope

from agent.graph import build_graph, thread_config
from agent.schemas import IntentResult, PlanResult, ReadAggregate, ReadColumn, SqlResult, Step
from agent.sql_constraints import check_read_requirements
from agent.state import new_turn_state
from db.manager import create_database
from tests.conftest import v2_interp


SCHEMA = {
    "movies": {"kind": "table", "columns": [
        {"name": "movieId", "pk": True, "not_null": True}, {"name": "title"},
    ]},
    "ratings": {"kind": "table", "columns": [
        {"name": "movieId", "not_null": True}, {"name": "userId"}, {"name": "rating"},
    ]},
}

LINK = {"entity_table": "movies", "entity_column": "movieId",
        "fact_table": "ratings", "fact_column": "movieId", "source": "declared_fk"}

STEP = {
    "kind": "sql",
    "target_entity": "movies",
    "expected_grain": "one row per movie",
    "include_unmatched": True,
    "metric_relationships": [LINK],
    "aggregates": [{"function": "COUNT", "table": "ratings", "column": "movieId"}],
    "group_by": [{"table": "movies", "column": "movieId"}, {"table": "movies", "column": "title"}],
}

QUESTION = "Show every movie, including those nobody rated."
GENERIC = "Show each movie with its number of ratings."

DIRECT = ("SELECT m.movieId, m.title, COUNT(r.movieId) AS n "
          "FROM movies m {join} ratings r ON m.movieId = r.movieId "
          "GROUP BY m.movieId, m.title ORDER BY m.movieId")
GROUPED = ("SELECT m.movieId, m.title, COALESCE(scores.n, 0) AS n "
           "FROM movies m {join} (SELECT movieId, COUNT(movieId) AS n "
           "FROM ratings GROUP BY movieId) scores ON scores.movieId = m.movieId "
           "ORDER BY m.movieId")


def check(sql, question=QUESTION, **step_overrides):
    scopes = traverse_scope(parse_one(sql, read="sqlite"))
    step = {**STEP, **step_overrides}
    return check_read_requirements(
        scopes, SCHEMA, {"plan": [step], "user_request": question}, step, "movies", {"movies", "movie"}
    )


@pytest.mark.parametrize("sql,valid", [
    (DIRECT.format(join="LEFT JOIN"), True),
    (DIRECT.format(join="JOIN"), False),
    (GROUPED.format(join="LEFT JOIN"), True),
    (GROUPED.format(join="JOIN"), False),
    # A preserved entity on the right side of a RIGHT JOIN is equivalent.
    ("SELECT m.movieId, m.title, COUNT(r.movieId) AS n FROM ratings r "
     "RIGHT JOIN movies m ON m.movieId = r.movieId "
     "GROUP BY m.movieId, m.title ORDER BY m.movieId", True),
    # Null-rejecting clauses quietly undo a LEFT JOIN.
    (DIRECT.format(join="LEFT JOIN").replace(
        "GROUP BY m.movieId, m.title ORDER BY",
        "WHERE r.movieId IS NOT NULL GROUP BY m.movieId, m.title ORDER BY"), False),
    (DIRECT.format(join="LEFT JOIN").replace("ORDER BY", "HAVING COUNT(r.movieId) > 0 ORDER BY"), False),
    # A preserved shape in an unused CTE must not excuse an inner-joined result.
    ("WITH decoy AS (" + GROUPED.format(join="LEFT JOIN") + ") "
     + DIRECT.format(join="JOIN"), False),
])
def test_unmatched_entities_must_survive_the_join(sql, valid):
    assert (check(sql) is None) == valid


def test_wording_alone_requires_preservation_without_a_plan_flag():
    step = {**STEP, "include_unmatched": False}
    assert check(DIRECT.format(join="JOIN"), **step) is not None
    assert check(DIRECT.format(join="LEFT JOIN"), **step) is None


def test_plan_flag_alone_requires_preservation():
    assert check(DIRECT.format(join="JOIN"), GENERIC) is not None


def test_ordinary_requested_count_still_allows_an_inner_join():
    step = {**STEP, "include_unmatched": False}
    assert check(DIRECT.format(join="JOIN"), GENERIC, **step) is None


def test_preserved_entities_count_only_qualifying_fact_rows():
    question = "Show every movie's title and rating count, including those with zero ratings with rating = 5."
    aggregates = [{"function": "COUNT", "table": "ratings", "column": "*"}]
    correct = DIRECT.format(join="LEFT JOIN").replace("= r.movieId ", "= r.movieId AND r.rating = 5 ")
    assert check(correct, question, aggregates=aggregates) is None
    assert check(correct.replace("COUNT(r.movieId)", "COUNT(*)"), question, aggregates=aggregates)
    assert check(correct.replace(" AND r.rating = 5", ""), question, aggregates=aggregates)


def test_count_of_a_non_null_child_column_satisfies_the_verified_match_key():
    schema = {**SCHEMA, 'ratings': {'kind': 'table', 'columns': [
        {'name': 'movieId'}, {'name': 'entry_id', 'type': 'INTEGER', 'pk': 1},
        {'name': 'rating'}, {'name': 'note'},
    ]}}
    step = {**STEP, 'predicates': [{'table': 'ratings', 'column': 'rating', 'operator': '=', 'value': 5}]}
    state = {'plan': [step], 'user_request': QUESTION}
    for argument, valid in [('r.entry_id', True), ('r.note', False), ('1', False)]:
        sql = DIRECT.format(join='LEFT JOIN').replace('COUNT(r.movieId)', f'COUNT(CASE WHEN r.rating = 5 THEN {argument} END)')
        if argument == '1':  # An unguarded constant also counts the NULL-extended row.
            sql = sql.replace('COUNT(CASE WHEN r.rating = 5 THEN 1 END)', 'COUNT(1)')
        error = check_read_requirements(traverse_scope(parse_one(sql)), schema, state, step, 'movies', {'movie', 'movies'})
        assert (error is None) == valid, error


def test_planner_preserves_rows_instead_of_counting_distinct_parent_keys():
    from agent.nodes.planner import _ground_preserved_row_count

    measure = {**STEP['aggregates'][0], 'distinct': True}
    question = 'For every movie, including those with zero ratings, return the title and the number of ratings.'
    step = {**STEP, 'aggregates': [measure], 'group_by': STEP['group_by'][1:], 'order_by': []}
    explicit = dict(step)
    _ground_preserved_row_count(step, SCHEMA, question)
    assert step['aggregates'] == [{**measure, 'distinct': False}]
    assert step['group_by'] == STEP['group_by']
    _ground_preserved_row_count(explicit, SCHEMA, question.replace('number of ratings', 'number of distinct ratings'))
    assert explicit['aggregates'] == [measure]


@pytest.mark.parametrize("question", [
    "Show every movie, including those nobody rated.",
    "Show every movie, including unrated ones.",
    "List all customers, even if they have no orders.",
    "Include movies with zero ratings.",
    "Show each movie with no ratings as zero.",
])
def test_include_unmatched_wording_is_recognized(question):
    from agent.sql_constraints import requests_include_unmatched

    assert requests_include_unmatched(question)


def test_only_entities_with_no_children_is_an_absence_filter():
    from agent.sql_constraints import requests_include_unmatched

    assert not requests_include_unmatched('List the customers with no orders.')


@pytest.fixture
def unrated_movies():
    path = create_database("unrated_movies")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE movies(movieId INTEGER PRIMARY KEY, title TEXT);
            CREATE TABLE ratings(userId INTEGER, movieId INTEGER, rating REAL);
            INSERT INTO movies VALUES (1, 'Rated'), (2, 'Unrated');
            INSERT INTO ratings VALUES (1, 1, 5), (2, 1, 4);
        """)
    return path


def test_graph_normalizes_the_wording_and_repairs_an_inner_join(unrated_movies, scripted_model):
    question = 'For every movie, including those with zero ratings, return movie title and the number of ratings.'
    inner = ("SELECT m.movieId, m.title, COUNT(r.movieId) AS n FROM movies m "
             "JOIN ratings r ON m.movieId = r.movieId GROUP BY m.movieId, m.title ORDER BY m.movieId")
    left = inner.replace("JOIN ratings", "LEFT JOIN ratings")
    model = scripted_model([
        IntentResult(intent="data_question"),
        *v2_interp(question),
        # The planner counts a distinct foreign key and groups on a label; the executed query must count rows per key.
        PlanResult(requested_entity="movies", steps=[Step(
            id=1, kind="sql", target_entity="movies",
            description="Count ratings for every movie, including movies with no ratings.",
            aggregates=[ReadAggregate(table="ratings", column="movieId", function="COUNT", distinct=True)],
            group_by=[ReadColumn(table="movies", column="title")],
        )]),
        SqlResult(statements=[inner]),
        SqlResult(statements=[left]),
    ])
    graph = build_graph(InMemorySaver(), model)
    result = graph.invoke(
        new_turn_state(question, "unrated_movies"), thread_config("include-unmatched")
    )
    assert result["execution_status"] == "done", result.get("last_error")
    assert result["plan"][0]["include_unmatched"] is True
    assert result['plan'][0]['aggregates'][0]['distinct'] is False
    assert result["step_sql"] == [left]
    assert result["results"]["rows"] == [[1, "Rated", 2], [2, "Unrated", 0]]
