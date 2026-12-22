import sqlite3
from contextlib import closing

import pytest

from agent.schemas import DefinitionOption, DefinitionQuestion, IntentResult, PlanResult, ReadAggregate, ReadOrderKey, SqlResult, Step
from db.manager import create_database
from tests.conftest import v2_interp
from tests.test_conversation_approvals import _turn
from tests.test_web_api import client_for, open_workspace


@pytest.fixture
def movies_and_ratings():
    path = create_database("movielens_32m")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE movies(movieId INTEGER, title TEXT);
            CREATE TABLE ratings(userId INTEGER, movieId INTEGER, rating REAL);
            INSERT INTO movies VALUES (10, 'Festival'), (20, 'Encore'), (30, 'Festival');
            INSERT INTO ratings VALUES (1, 20, 5), (1, 10, 2), (2, 10, 3), (3, 10, 1),
                                       (1, 30, 4), (2, 30, 4);
        """)
    return path


@pytest.fixture
def movie_labels(movies_and_ratings):
    with closing(sqlite3.connect(movies_and_ratings)) as conn, conn:
        conn.executescript("""
            CREATE TABLE tags(movieId INTEGER REFERENCES movies(movieId), tag TEXT);
            CREATE TABLE movie_genres(movieId INTEGER REFERENCES movies(movieId), genre TEXT);
            INSERT INTO movie_genres VALUES (10,'Drama'),(20,'Comedy');
            INSERT INTO tags VALUES (10,'Indian'),(10,'INDIAN'),(30,' indian '),(20,'Indian cinema'),(99,'Indian');
        """)
    return movies_and_ratings


@pytest.mark.parametrize("question,reply,count", [
    ("Is there any indian movies", "1", 2),
    ("Could you tell me is there any indian movies there?", "1", 2),
    ("Are there any Japanese films?", "yes", 0),
    ("Could you please tell me whether there are any films from Japan here?", "yes", 0),
    ("Do we have any movies from India?", "production country", None),
])
def test_movielens_separates_origin_from_user_tags(movie_labels, scripted_model, question, reply, count):
    model = scripted_model([IntentResult(intent="data_question"), PlanResult(requested_entity="movies",
                            candidate_interpretations=["Movies with genre 'Indian'", "Movies tagged 'Indian'"])])
    with client_for(model) as client:
        headers = open_workspace(client)
        client.put("/api/session/database", headers=headers, json={"database": "movielens_32m"}).raise_for_status()
        paused = _turn(client, headers, text=question)
        pending = paused["pending"]
        assert pending and not paused["busy"] and not paused["last_run"]
        assert "country" in pending["questions"][0].lower() and "tag" in pending["questions"][0].lower()
        assert all("genre" not in option["label"].lower() for option in pending["choices"])
        answered = _turn(client, headers, text=reply, interrupt_id=pending["id"])
    assert not answered["pending"] and not answered["busy"]
    message = answered["messages"][-1]["text"].lower()
    assert "country" in message
    if count is None:
        assert answered["messages"][-1]["execution_status"] == "cannot_answer"
        assert not answered["last_run"]
    else:
        run = answered["last_run"]
        assert run and run["database"] == "movielens_32m" and run["execution_status"] == "done", message
        assert run["result"]["columns"] == ["tagged_movie_count"] and run["result"]["rows"] == [[count]]
        assert "user tag" in message and str(count) in message and "count_star" not in message


def test_literal_choice_reports_cold_cache_as_temporary_then_returns_rows(movie_labels, scripted_model, monkeypatch):
    from db import olap_cache

    monkeypatch.setattr('config.OLAP_CACHE_MIN_BYTES', 1)
    monkeypatch.setattr(olap_cache, 'SQLITE_FALLBACK_MAX_MB', 0)
    monkeypatch.setattr(olap_cache, 'schedule_olap_refresh', lambda path: False)
    question = 'Is there any Indian movies?'
    model = scripted_model([])
    with client_for(model) as client:
        headers = open_workspace(client)
        client.put('/api/session/database', headers=headers, json={'database': movie_labels.stem}).raise_for_status()
        paused = _turn(client, headers, text=question)
        cold = _turn(client, headers, text='1', interrupt_id=paused['pending']['id'])
        message = cold['messages'][-1]
        assert message['stop_reason'] == 'snapshot_warming'
        assert message['execution_status'] == 'execution_failed'
        assert 'preparing' in message['text'].lower() and 'question again' in message['text'].lower()

        assert olap_cache.ensure_duckdb_cache(movie_labels) is not None
        paused = _turn(client, headers, text=question)
        warm = _turn(client, headers, text='1', interrupt_id=paused['pending']['id'])
        assert warm['last_run']['result']['rows'] == [[2]]
        assert warm['last_run']['result_sets'][0]['engine'] == 'duckdb'
    assert not model.calls


@pytest.mark.parametrize("question", ["Is there any indian movies", "Can you tell me if there are any Indian films?"])
def test_movielens_uses_available_country_attribute_in_an_enriched_catalog(movie_labels, scripted_model, question):
    with closing(sqlite3.connect(movie_labels)) as conn, conn:
        conn.execute("ALTER TABLE movies ADD COLUMN production_country TEXT")
        conn.execute("UPDATE movies SET production_country='India' WHERE movieId=20")
    model = scripted_model([])
    with client_for(model) as client:
        headers = open_workspace(client)
        client.put("/api/session/database", headers=headers, json={"database": "movielens_32m"}).raise_for_status()
        session = _turn(client, headers, text=question)
    assert not session["pending"] and session["last_run"]["result"]["rows"] == [[1]]
    assert not model.calls


def test_polite_catalog_question_after_a_ranking_keeps_history_but_starts_its_own_search(movie_labels, scripted_model):
    model = scripted_model([])
    with client_for(model) as client:
        headers = open_workspace(client)
        client.put("/api/session/database", headers=headers, json={"database": "movielens_32m"}).raise_for_status()
        ranking = _turn(client, headers, text="Which movies are having highest ratings..")
        ranked = _turn(client, headers, text="3", interrupt_id=ranking["pending"]["id"])["last_run"]
        paused = _turn(client, headers, text="Could you tell me is there any indian movies there?")
        assert paused["pending"] and "production country" in paused["pending"]["questions"][0]
        answered = _turn(client, headers, text="1", interrupt_id=paused["pending"]["id"])
        assert answered["run_history"][0] == ranked
        assert answered["last_run"]["referenced_run_ids"] == []
        assert answered["last_run"]["result"]["rows"] == [[2]]
    assert not model.calls


@pytest.mark.parametrize('question,choice,expected_ids', [
    ('which movie have the highest rating ?', '2', [10, 20]),
    ('Could you tell me which movies received the highest rating?', 'highest average rating', [20]),
    ('Which movies are having highest ratings..', '2', [10, 20]),
])
def test_total_then_highest_rating_returns_only_winners_and_all_ties(movies_and_ratings, scripted_model,
                                                                     question, choice, expected_ids):
    with closing(sqlite3.connect(movies_and_ratings)) as db, db:
        db.executescript('''DELETE FROM ratings;
            INSERT INTO ratings VALUES (1,10,8.5), (2,10,1), (3,10,8.5), (1,20,8.5), (1,30,NULL);''')
    model = scripted_model([])
    with client_for(model) as client:
        headers = open_workspace(client)
        client.put('/api/session/database', headers=headers, json={'database': 'movielens_32m'}).raise_for_status()
        total = _turn(client, headers, text='How many movies are there in total?')
        assert total['last_run'] and total['last_run']['result']['rows'] == [[3]]
        assert '3 movies' in total['messages'][-1]['text']
        paused = _turn(client, headers, text=question)
        assert paused['pending'] and 'MAX(ratings.rating)' in paused['pending']['questions'][0]
        done = _turn(client, headers, text=choice, interrupt_id=paused['pending']['id'])
        run = done['run_history'][-1]
        assert run['execution_status'] == 'done', done['messages'][-1]['text']
        assert not run['referenced_run_ids'] and not done['pending']
        assert [row[0] for row in run['result']['rows']] == expected_ids
        assert all(row[-1] == 8.5 for row in run['result']['rows'])
    assert not model.calls


@pytest.mark.parametrize("question", [
    "Could you tell me if there are any Indian movies there with more than 100 ratings?",
    "Are there any movies from India among those results?",
    "Could you tell me is there any Indian movies there, and who directed them?",
])
def test_film_origin_count_does_not_discard_request_qualifiers(movie_labels, question):
    from agent.text_evidence import movie_origin_evidence
    from db.inspector import get_schema

    assert movie_origin_evidence(question, get_schema(movie_labels), None) is None


@pytest.mark.parametrize("column,literal,valid", [
    ("production_country", "India", True), ("production_country", "Japan", False), ("genre", "India", False),
])
def test_observed_country_demonym_is_bound_only_to_the_country_column(column, literal, valid):
    from sqlglot import parse_one

    from agent.evidence import verify_sql_evidence

    schema = {"movies": {"kind": "table", "columns": [{"name": c, "type": "TEXT"} for c in ("production_country", "genre")]}}
    state = {"intent": "data_question", "user_request": "Is there any Indian movies?", "requested_entity": "movies",
             "column_observations": [{"status": "observed", "table": "movies", "column": column, "values": [literal]}]}
    sql = f"SELECT COUNT(*) FROM movies WHERE {column} = '{literal}'"
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("planner_recognizes_proxy", [True, False])
@pytest.mark.parametrize("question", ["Are any vendors certified?", "Could you tell me if there are any certified vendors here?"])
def test_notes_can_answer_a_literal_search_but_not_certification(scripted_model, planner_recognizes_proxy, question):
    path = create_database("suppliers")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE vendors(id INTEGER PRIMARY KEY, name TEXT, city TEXT);
            CREATE TABLE reviews(vendor_id INTEGER REFERENCES vendors(id), notes TEXT);
            INSERT INTO vendors VALUES (1,'Supply Co','Austin'),(2,'Supply Co','Austin'),(3,'West','Denver');
            INSERT INTO reviews VALUES (1,'Certified last year'),(1,'certified'),(2,'not certified');
        """)
    if planner_recognizes_proxy:
        proposal = PlanResult(is_proxy_only=True, inspect_columns=[{"table": "reviews", "column": "notes", "match_values": ["certified"]}])
    else:
        proposal = PlanResult(steps=[Step(id=1, kind="sql", target_entity="vendors", description="Count certified vendors",
                                           predicates=[{"table": "reviews", "column": "notes", "operator": "=", "value": "certified"}])])
    model = scripted_model([IntentResult(intent="data_question"), *v2_interp(question), proposal.model_copy(update={
        "requested_entity": "vendors", "requested_fact": "certification status",
    })])
    with client_for(model) as client:
        headers = open_workspace(client)
        client.put("/api/session/database", headers=headers, json={"database": "suppliers"}).raise_for_status()
        paused = _turn(client, headers, text=question)
        assert paused["pending"] and not paused["last_run"], paused["messages"][-1]["text"]
        assert "notes" in paused["pending"]["questions"][0] and "certification" in paused["pending"]["questions"][0]
        answered = _turn(client, headers, text="yes", interrupt_id=paused["pending"]["id"])
    run = answered["last_run"]
    assert run and run["result"]["rows"] == [[2]], answered["messages"][-1]["text"]
    message = answered["messages"][-1]["text"].lower()
    assert all(word in message for word in ("notes", "certified", "certification status", "2"))
    assert not run["business_definitions"]


@pytest.mark.parametrize("question", ["Are any vendors certified?", "Can you tell me whether there are any certified vendors there?"])
def test_certification_flag_takes_precedence_over_review_notes(scripted_model, question):
    path = create_database("suppliers")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE vendors(id INTEGER PRIMARY KEY, is_certified BOOLEAN, notes TEXT);
            INSERT INTO vendors VALUES (1,1,''),(2,0,'certified last year'),(3,NULL,'certified');
        """)
    model = scripted_model([IntentResult(intent="data_question"), PlanResult(
        requested_entity="vendors", requested_fact="certification status", is_proxy_only=True,
        inspect_columns=[{"table": "vendors", "column": "notes", "match_values": ["certified"]}],
    )])
    with client_for(model) as client:
        headers = open_workspace(client)
        client.put("/api/session/database", headers=headers, json={"database": "suppliers"}).raise_for_status()
        answered = _turn(client, headers, text=question)
    assert not answered["pending"] and answered["last_run"]["result"]["rows"] == [[1]]


def test_explicit_tag_count_needs_no_country_clarification(movie_labels, scripted_model):
    sql = ("SELECT COUNT(DISTINCT m.movieId) AS tagged_movie_count FROM movies m JOIN tags t ON t.movieId=m.movieId "
           "WHERE LOWER(TRIM(t.tag)) = 'indian'")
    model = scripted_model([IntentResult(intent="data_question"), PlanResult(requested_entity="movies", steps=[
        Step(id=1, kind="sql", target_entity="movies", description="Count movies with the exact user tag Indian")]),
        SqlResult(statements=[sql])])
    with client_for(model) as client:
        headers = open_workspace(client)
        client.put("/api/session/database", headers=headers, json={"database": "movielens_32m"}).raise_for_status()
        answered = _turn(client, headers, text="Count movies with the exact user tag 'Indian'.")
    assert not answered["pending"] and answered["last_run"]["result"]["rows"] == [[2]]


def test_declined_country_then_explicit_tag_and_quoted_country_in_one_chat(movie_labels, scripted_model):
    model = scripted_model([])
    with client_for(model) as client:
        headers = open_workspace(client)
        client.put("/api/session/database", headers=headers, json={"database": "movielens_32m"}).raise_for_status()
        country = _turn(client, headers, text="Is there any indian movie?")
        declined = _turn(client, headers, text="2", interrupt_id=country["pending"]["id"])
        assert declined["run_history"][-1]["execution_status"] == "cannot_answer"

        tagged = _turn(client, headers, text="Is there indian tag in movies?")
        run = tagged["run_history"][-1]
        assert not tagged["pending"] and run["execution_status"] == "done", tagged["messages"][-1]["text"]
        assert run["result"]["rows"] == [[2]] and not run["referenced_run_ids"]
        assert "tag" in tagged["messages"][-1]["text"].lower()

        repeated = _turn(client, headers, text="“Are there any Indian movies?”")
        assert repeated["pending"] and "production country" in repeated["pending"]["questions"][0]
        accepted = _turn(client, headers, text="1", interrupt_id=repeated["pending"]["id"])
        assert accepted["run_history"][:-1] == tagged["run_history"]
        assert accepted["last_run"]["result"]["rows"] == [[2]]
    assert not model.calls


@pytest.mark.parametrize("question,expected", [
    ("Are there any movies tagged Japanese?", 0),
    ("Count movies with the exact user tag ‘Indian cinema’.", 1),
    ('“How many movies have the tag "director’s cut"?”', 1),
])
def test_explicit_tag_uses_its_literal_even_with_a_country_column(movie_labels, scripted_model, question, expected):
    with closing(sqlite3.connect(movie_labels)) as conn, conn:
        conn.execute("ALTER TABLE movies ADD COLUMN production_country TEXT DEFAULT 'Japan'")
        conn.execute("INSERT INTO tags VALUES (20, 'director’s cut')")
    model = scripted_model([])
    with client_for(model) as client:
        headers = open_workspace(client)
        client.put("/api/session/database", headers=headers, json={"database": "movielens_32m"}).raise_for_status()
        done = _turn(client, headers, text=question)
    run = done["run_history"][-1]
    assert not done["pending"] and run["execution_status"] == "done", done["messages"][-1]["text"]
    assert run["result"]["rows"] == [[expected]] and "tag" in done["messages"][-1]["text"].lower()
    assert "do not record" not in done["messages"][-1]["text"].lower()
    assert not model.calls


@pytest.mark.parametrize("question,choice,expected", [
    ("use movielens_32m and find out top movies from it", "2",
     [(10, "Festival", 3), (30, "Festival", 2), (20, "Encore", 1)]),
    ("Could you show me the top 2 movies?", "Highest average rating",
     [(20, "Encore", 5.0), (30, "Festival", 4.0)]),
])
def test_rank_uses_the_confirmed_measure_without_a_provider(movies_and_ratings, scripted_model, question, choice, expected):
    model = scripted_model([])
    with client_for(model) as client:
        headers = open_workspace(client)
        paused = _turn(client, headers, text=question, auto_discover=True)
        assert paused["pending"], paused["messages"][-1]["text"]
        pending = paused["pending"]
        assert [entry["label"] for entry in pending["choices"]] == ["Highest average rating", "Most frequently rated"]
        assert "COUNT(ratings.movieId)" in pending["questions"][0]
        answered = _turn(client, headers, text=choice, interrupt_id=pending["id"])
    run = answered["last_run"]
    assert run and run["execution_status"] == "done", answered["messages"][-1]["text"]
    assert run["database"] == "movielens_32m" and run["business_definitions"]
    assert run["result"]["rows"] == [list(row) for row in expected]
    assert not model.calls


@pytest.mark.parametrize("proposed_entity", ["books", "loans"])
def test_direct_question_grounds_result_entity_against_a_related_metric(scripted_model, proposed_entity):
    path = create_database("library")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE books(book_id INTEGER, title TEXT);
            CREATE TABLE loans(book_id INTEGER, days INTEGER);
            INSERT INTO books VALUES (1,'Debut'), (2,'Sequel');
            INSERT INTO loans VALUES (1,8), (2,7), (2,7);
        """)
    model = scripted_model([
        IntentResult(intent="data_question"),
        *v2_interp("Which book has spent the most days on loan?"),
        PlanResult(requested_entity=proposed_entity, requested_fact="total days borrowed",
                   steps=[Step(id=1, kind="sql", target_entity="loans", description="Identify the book borrowed for the most days.",
                               aggregates=[ReadAggregate(table="loans", column="days", function="SUM")])]),
        SqlResult(statements=["SELECT b.title, SUM(l.days) AS days_borrowed FROM books b "
                              "JOIN loans l ON b.book_id = l.book_id GROUP BY b.book_id, b.title "
                              "ORDER BY days_borrowed DESC LIMIT 1"]),
    ])
    with client_for(model) as client:
        headers = open_workspace(client)
        answered = _turn(client, headers, text="Which book has spent the most days on loan?", auto_discover=True)
    run = answered["last_run"]
    assert run and run["execution_status"] == "done", answered["messages"][-1]["text"]
    assert run["result"]["rows"] == [["Sequel", 14]]
    assert any(entry["source"] == "verified_key" for entry in run["evidence_refs"])


def test_filtered_ranking_keeps_user_choice_when_the_model_resumes_with_a_competing_sort(movies_and_ratings, scripted_model):
    average = ReadAggregate(table="ratings", column="rating", function="AVG")
    count = ReadAggregate(table="RATINGS", column="movieid", function="COUNT")
    definition = DefinitionQuestion(term="top movies", options=[
        DefinitionOption(label="Highest average rating", aggregates=[average]),
        DefinitionOption(label="Most frequently rated", aggregates=[count]),
    ])
    query = ("SELECT m.movieId, m.title, COUNT(r.movieId) AS n FROM movies m JOIN ratings r ON m.movieId=r.movieId "
             "WHERE m.title LIKE 'F%' GROUP BY m.movieId, m.title ORDER BY n DESC LIMIT 2")
    model = scripted_model([
        *v2_interp("find the top 2 movies whose titles start with F"),
        PlanResult(requested_entity="movies", definition_question=definition),
        PlanResult(requested_entity="movies", steps=[
            Step(id=1, kind="sql", description="Rank the matching movies", target_entity="ratings",
                 aggregates=[average], order_by=[ReadOrderKey(**average.model_dump(), direction="DESC")]),
        ]),
        SqlResult(statements=[query.replace("ORDER BY n", "ORDER BY AVG(r.rating)")]), SqlResult(statements=[query]),
    ])
    with client_for(model) as client:
        headers = open_workspace(client)
        paused = _turn(client, headers, text="Use movielens_32m and find the top 2 movies whose titles start with F")
        pending = paused["pending"]
        assert "COUNT(ratings.movieId)" in pending["questions"][0]
        answered = _turn(client, headers, text="Let's go with the second one, please.", interrupt_id=pending["id"])
    run = answered["last_run"]
    assert run and run["validated_sql"] == [query], answered["messages"][-1]["text"]
    assert run["result"]["rows"] == [[10, "Festival", 3], [30, "Festival", 2]]
    assert len([1 for schema, _ in model.calls if schema is SqlResult]) == 2


def test_missing_database_explicitly_named_as_source_stays_missing(movies_and_ratings, scripted_model):
    with client_for(scripted_model([])) as client:
        headers = open_workspace(client)
        stopped = _turn(client, headers, text="Use ratings and find out top movies from it")
    assert stopped["last_run"] is None
    assert "doesn't exist" in stopped["messages"][-1]["text"]


def test_model_table_mistaken_for_database_is_checked_against_the_workspace(movies_and_ratings, scripted_model):
    create_database("empty_catalog")
    model = scripted_model([
        IntentResult(intent="data_question", requested_db="movies"),
        *v2_interp("What different titles are in the movies table?"),
        PlanResult(requested_entity="movies", steps=[Step(id=1, kind="sql", description="Find distinct movie titles")]),
        SqlResult(statements=["SELECT DISTINCT title FROM movies ORDER BY title"]),
    ])
    with client_for(model) as client:
        headers = open_workspace(client)
        client.put("/api/session/database", headers=headers, json={"database": "empty_catalog"}).raise_for_status()
        reply = _turn(client, headers, text="What different titles are in the movies table?", auto_discover=True)
    run = reply["last_run"]
    assert run and run["database"] == "movielens_32m", reply["messages"][-1]["text"]
    assert run["result"]["rows"] == [["Encore"], ["Festival"]]


@pytest.mark.parametrize("question,expected", [
    ("use movielens_32m. Which movies have the most ratings?",
     [(10, "Festival", 3), (30, "Festival", 2), (20, "Encore", 1)]),
    ("use movielens_32m. Which movie has the most ratings?", [(10, "Festival", 3)]),
])
def test_most_ratings_paraphrase_ranks_by_count_without_a_model(movies_and_ratings, scripted_model, question, expected):
    model = scripted_model([])
    with client_for(model) as client:
        headers = open_workspace(client)
        answered = _turn(client, headers, text=question, auto_discover=True)
    assert not answered["pending"], answered["messages"][-1]["text"]
    run = answered["last_run"]
    assert run and run["execution_status"] == "done", answered["messages"][-1]["text"]
    assert run["database"] == "movielens_32m"
    assert run["result"]["rows"] == [list(row) for row in expected]
    assert run["validated_sql"][0].rstrip().rstrip(";").endswith(f"LIMIT {1 if len(expected) == 1 else 10}")
    assert not model.calls


def test_probe_timeout_is_not_reported_as_unsupported_relationship(movies_and_ratings, scripted_model, monkeypatch):
    def delayed_probe(*args):
        raise TimeoutError("The ratings key probe timed out.")

    monkeypatch.setattr("db.relationships._check_keys", delayed_probe)
    model = scripted_model([])
    with client_for(model) as client:
        reply = _turn(client, open_workspace(client), text="Use movielens_32m. Which movies have the most ratings?")
    assert not reply["busy"] and reply["pending"] is None
    assert reply["stop_reason"] == "relationship_timeout"
    assert reply["messages"][-1]["execution_status"] == "execution_failed"
    assert "timed out" in reply["messages"][-1]["text"]
    assert not model.calls


def test_followup_filters_only_the_previously_returned_movies(movies_and_ratings, scripted_model):
    model = scripted_model([])
    with client_for(model) as client:
        headers = open_workspace(client)
        session = _turn(client, headers, text="Use movielens_32m. Find the top 2 movies")
        ranked = _turn(client, headers, text="2", interrupt_id=session["pending"]["id"])
        assert ranked["last_run"]["result"]["rows"] == [[10, "Festival", 3], [30, "Festival", 2]]

        session = _turn(client, headers, text="Now show only those with an average rating of at least 4.0")

    run = session["run_history"][-1]
    assert run["status"] == "done", run["error"]
    assert run["referenced_run_ids"] == [ranked["last_run"]["run_id"]]
    assert run["result"]["rows"] == [[30, "Festival", 2, 4.0]]
    assert not model.calls


def test_empty_sql_response_retries_within_the_attempt_budget(movies_and_ratings, scripted_model):
    model = scripted_model([
        IntentResult(intent="data_question"),
        *v2_interp("What different titles are in the movies table?"),
        PlanResult(requested_entity="movies", steps=[Step(id=1, kind="sql", description="Find distinct movie titles")]),
        SqlResult(statements=[]),
        SqlResult(statements=["SELECT DISTINCT title FROM movies ORDER BY title"]),
    ])
    with client_for(model) as client:
        headers = open_workspace(client)
        client.put("/api/session/database", headers=headers, json={"database": "movielens_32m"}).raise_for_status()
        reply = _turn(client, headers, text="What different titles are in the movies table?")
    run = reply["last_run"]
    assert run and run["execution_status"] == "done", reply["messages"][-1]["text"]
    assert run["result"]["rows"] == [["Encore"], ["Festival"]]
    assert len([1 for schema, _ in model.calls if schema is SqlResult]) == 2


def test_next_page_resumes_the_confirmed_rating_measure_and_advances_again(movies_and_ratings, scripted_model):
    model = scripted_model([])
    with client_for(model) as client:
        headers = open_workspace(client)
        paused = _turn(client, headers, text="Use movielens_32m. Find the top 1 movies")
        first = _turn(client, headers, text="2", interrupt_id=paused["pending"]["id"])["last_run"]
        previous = first
        for expected in ([[30, "Festival", 2]], [[20, "Encore", 1]], []):
            session = _turn(client, headers, text="next 1 movies")
            page = session["run_history"][-1]
            assert page["referenced_run_ids"] == [previous["run_id"]], session["messages"][-1]["text"]
            assert page["result"]["columns"] == first["result"]["columns"]
            assert page["result"]["rows"] == expected
            assert page["business_definitions"] == first["business_definitions"]
            previous = page
    assert not model.calls


def test_next_page_of_filtered_non_movie_rows_preserves_offsets_and_source(scripted_model):
    path = create_database("observatory")
    create_database("elsewhere")
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("CREATE TABLE sites(id INTEGER PRIMARY KEY, score INTEGER, active INTEGER);"
                         "INSERT INTO sites VALUES (1,30,1),(2,20,1),(3,80,0),(4,20,1),(5,10,1)")
    sql = "SELECT id, score FROM sites WHERE active=1 ORDER BY score DESC, id LIMIT 1 OFFSET 1"
    model = scripted_model([*v2_interp("List one active site"), PlanResult(steps=[Step(id=1, kind='sql', description='Read the second eligible site')]),
                            SqlResult(statements=[sql])])
    with client_for(model) as client:
        h = open_workspace(client)
        first = _turn(client, h, text="Use observatory. List one active site by descending score then id, skipping the first.")
        assert first['last_run']['result']['rows'] == [[2, 20]]
        page = _turn(client, h, text="Show me the next 10 sites")['run_history'][-1]
        assert page['result']['rows'] == [[4, 20], [5, 10]]
        assert page['database'] == 'observatory'
        client.put('/api/session/database', headers=h, json={'database': 'elsewhere'}).raise_for_status()
        stopped = _turn(client, h, text="next 10 sites")
        assert not stopped['run_history'][-1]['actual_engine_sql'] and stopped['active_db'] == 'elsewhere'


def test_truncated_unbounded_ranking_continues_after_visible_rows_even_across_ties(scripted_model, monkeypatch):
    import config

    monkeypatch.setattr(config, 'MAX_RESULT_ROWS', 12)
    path = create_database('lab')
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('CREATE TABLE samples(code INTEGER, score INTEGER)')
        db.executemany('INSERT INTO samples VALUES (?, 5)', [(i,) for i in range(27, 0, -1)])
    sql = 'WITH s AS (SELECT * FROM samples LIMIT 27) SELECT * FROM s ORDER BY score DESC;'
    model = scripted_model([*v2_interp('List samples by descending score.'), PlanResult(steps=[Step(id=1, kind='sql', description='Rank all samples by score')]),
                            SqlResult(statements=[sql])])
    with client_for(model) as client:
        h = {**open_workspace(client), 'X-Workspace-View': 'compact'}
        first = _turn(client, h, text='Use lab. List samples by descending score.')
        assert first['last_run']['truncated']
        assert first['messages'][-1]['result_previews'][0]['rows'] == [[n, 5] for n in range(1, 7)]
        for start, stop in ((7, 17), (17, 27), (27, 28), (28, 28)):
            page = _turn(client, h, text='next 10 samples')
            assert page['last_run']['result']['rows'] == [[n, 5] for n in range(start, stop)]
            assert page['last_run']['result']['columns'] == ['code', 'score']
        assert len(model.calls) == (4 if config.NEW_FLOW else 2)


def test_highest_ratings_accepts_the_third_choice_and_pages_for_the_selected_source(movies_and_ratings, scripted_model):
    model = scripted_model([])
    with client_for(model) as client:
        h = open_workspace(client)
        paused = _turn(client, h, text='Which movies are having highest ratings..')
        assert paused['pending']['choices'][2]['label'] == 'Most ratings (popularity)'
        first = _turn(client, h, text='3', interrupt_id=paused['pending']['id'])
        assert first['last_run']['result']['rows'] == [[10, 'Festival', 3], [30, 'Festival', 2], [20, 'Encore', 1]]
        page = _turn(client, h, text='next 10 movies')
        assert page['last_run']['result'] == {'columns': ['movieId', 'title', 'rating_count'], 'rows': [], 'truncated': False}
        assert 'No more rows' in page['messages'][-1]['text']
        assert not model.calls


@pytest.fixture
def library_catalog():
    path = create_database("library")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE books(id INTEGER PRIMARY KEY, title TEXT);
            CREATE TABLE tags(book_id INTEGER REFERENCES books(id), tag TEXT);
            INSERT INTO books VALUES (1,'Ganga Tales'),(2,'Monsoon Notes'),(3,'Silent Hills');
            INSERT INTO tags VALUES (1,'Indian'),(1,'indian'),(2,'Indian cinema'),(99,'Indian');
        """)
    return path


def test_origin_and_explicit_tag_questions_generalize_beyond_movielens(library_catalog, scripted_model):
    # Intent may classify once (schema is not loaded yet at intent time for a new
    # catalog noun); the origin/tag answer itself must never reach interpretation,
    # planning, or SQL generation models.
    model = scripted_model([IntentResult(intent="data_question"), IntentResult(intent="data_question")])
    with client_for(model) as client:
        headers = open_workspace(client)
        client.put("/api/session/database", headers=headers, json={"database": "library"}).raise_for_status()

        # Origin is not recorded anywhere: offer the literal tag search, honestly labelled.
        paused = _turn(client, headers, text="Are there any Indian books?")
        assert paused["pending"] and "country of origin" in paused["pending"]["questions"][0]
        answered = _turn(client, headers, text="1", interrupt_id=paused["pending"]["id"])
        assert answered["last_run"]["result"]["rows"] == [[1]]
        assert "tag" in answered["messages"][-1]["text"].lower()

        # Asking about the tag itself needs no country clarification in any catalog.
        tagged = _turn(client, headers, text="Is there indian tag in books?")
        assert not tagged["pending"] and tagged["last_run"]["execution_status"] == "done"
        assert tagged["last_run"]["result"]["rows"] == [[1]]
        assert "tag" in tagged["messages"][-1]["text"].lower()
    assert all(schema is IntentResult for schema, _ in model.calls)
