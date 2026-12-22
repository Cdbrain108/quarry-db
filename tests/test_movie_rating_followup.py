import sqlite3
from contextlib import closing

import pytest

from agent.schemas import DefinitionOption, DefinitionQuestion, IntentResult, PlanResult, ReadAggregate, SqlResult, Step
from db.manager import create_database
from tests.conftest import v2_interp
from tests.test_conversation_approvals import _turn
from tests.test_web_api import client_for, open_workspace


QUESTION = "which movie having highest rating score?"
AVERAGE_LABEL = "Highest average rating per movie"
MAXIMUM_LABEL = "Highest individual rating received by a movie"

WRONG_AVERAGE = """
SELECT m.title, AVG(r.rating) AS highest_rating
FROM movies AS m JOIN ratings AS r ON r.movieId = m.movieId
GROUP BY m.movieId, m.title
ORDER BY AVG(r.rating) DESC LIMIT 1
""".strip()

MISSING_MOVIE = """
SELECT movieId, MAX(rating) AS highest_rating FROM ratings
GROUP BY movieId HAVING MAX(rating) = (SELECT MAX(rating) FROM ratings)
""".strip()

WINNING_TITLES = """
SELECT m.title, MAX(r.rating) AS highest_rating
FROM movies AS m JOIN ratings AS r ON r.movieId = m.movieId
GROUP BY m.movieId, m.title
HAVING MAX(r.rating) = (SELECT MAX(rating) FROM ratings)
ORDER BY m.title
""".strip()


@pytest.fixture
def movielens():
    # Match a SQLite source built from the MovieLens CSVs without declared keys.
    path = create_database("movielens")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE movies (movieId INTEGER, title TEXT, genres TEXT);
            CREATE TABLE ratings (userId INTEGER, movieId INTEGER, rating REAL, timestamp INTEGER);
            CREATE TABLE venue_scores (venueId INTEGER, rating REAL);
            INSERT INTO movies VALUES
                (11, 'After the Rain', 'Drama'), (22, 'Paper Birds', 'Comedy'),
                (33, 'Steady Light', 'Drama'), (44, 'Coming Soon', 'Sci-Fi');
            INSERT INTO ratings VALUES
                (1, 11, 5.0, 101), (2, 11, 1.0, 102),
                (1, 22, 5.0, 103), (2, 22, 2.0, 104),
                (1, 33, 4.5, 105), (2, 33, 4.5, 106);
            INSERT INTO venue_scores VALUES (11, 3.0), (22, 5.0);
        """)
    return path.stem


def _movie_plans(score_table):
    definitions = DefinitionQuestion(term="highest rating score", options=[
        DefinitionOption(label=label, aggregates=[ReadAggregate(table=score_table, column="rating", function=function)])
        for label, function in [(AVERAGE_LABEL, "AVG"), (MAXIMUM_LABEL, "MAX")]
    ])
    return [
        IntentResult(intent="data_question", requested_db="movielens"),
        *v2_interp(QUESTION),
        PlanResult(requested_entity="movies", definition_question=definitions),
        PlanResult(
            requested_entity="movies",
            requested_fact="highest individual movie rating",
            entity_rationale="Identify movie titles by joining the rating source to movies on movieId.",
            steps=[Step(id=1, kind="sql", target_entity=score_table,
                        description="Return the movie titles tied for the highest individual score.",
                        expected_grain="one row per winning movie", aggregates=definitions.options[1].aggregates)],
        ),
    ]


def _select_maximum(client, database, score_table):
    headers = open_workspace(client)
    selected = client.put("/api/session/database", headers=headers, json={"database": database})
    assert selected.is_success, selected.text
    paused = _turn(client, headers, text=QUESTION, auto_discover=False)
    question = paused["pending"]
    assert question["type"] == "clarify" and paused["last_run"] is None
    assert [choice["label"] for choice in question["choices"]] == [AVERAGE_LABEL, MAXIMUM_LABEL]
    assert f"MAX({score_table}.rating)" in question["questions"][0]
    return _turn(client, headers, text="2", interrupt_id=question["id"])


def test_confirmed_movie_maximum_repairs_the_metric_and_movie_join(movielens, scripted_model):
    model = scripted_model(_movie_plans("ratings") + [
        SqlResult(statements=[WRONG_AVERAGE]), SqlResult(statements=[MISSING_MOVIE]),
        SqlResult(statements=[WINNING_TITLES]),
    ])
    with client_for(model) as client:
        answered = _select_maximum(client, movielens, "ratings")

    assert answered["pending"] is None
    run = answered["last_run"]
    assert run["execution_status"] == "done", answered["messages"][-1]["text"]
    assert run["result"]["columns"] == ["title", "highest_rating"]
    assert run["result"]["rows"] == [["After the Rain", 5.0], ["Paper Birds", 5.0]]
    assert run["validated_sql"] == [WINNING_TITLES]
    assert run["business_definitions"][0]["label"] == MAXIMUM_LABEL
    assert MAXIMUM_LABEL in answered["messages"][-1]["text"]
    sql_calls = [payload for schema, payload in model.calls if schema is SqlResult]
    assert [call["attempt"] for call in sql_calls] == [1, 2, 3]
    assert all(call["error"] for call in sql_calls[1:])


def test_unrelated_rating_source_cannot_identify_a_winning_movie(movielens, scripted_model):
    model = scripted_model(_movie_plans("venue_scores"))
    with client_for(model) as client:
        answered = _select_maximum(client, movielens, "venue_scores")

    assert answered["pending"] is None and answered["last_run"] is None
    run = answered["last_failed_run"]
    assert run["execution_status"] == "cannot_answer" and run["stop_reason"] == "insufficient_evidence"
    assert not run["validated_sql"] and not run["business_definitions"]
    assert all(schema is not SqlResult for schema, _ in model.calls)


def test_confirmed_extremum_does_not_require_a_guessed_scale_endpoint(movielens, scripted_model):
    plans = _movie_plans('ratings')
    step = plans[-1].steps[0]
    plans[-1] = plans[-1].model_copy(update={'steps': [Step(**{
        **step.model_dump(), 'predicates': [{'table': 'ratings', 'column': 'rating', 'operator': '=', 'value': 5}],
    })]})
    guessed = WINNING_TITLES.replace('GROUP BY', 'WHERE r.rating = 5 GROUP BY')
    model = scripted_model([*plans, SqlResult(statements=[guessed]), SqlResult(statements=[WINNING_TITLES])])
    with client_for(model) as client:
        result = _select_maximum(client, movielens, 'ratings')
    run = result['run_history'][-1]
    assert run['execution_status'] == 'done' and run['validated_sql'] == [WINNING_TITLES]
