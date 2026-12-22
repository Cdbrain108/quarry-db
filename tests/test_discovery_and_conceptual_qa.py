"""Regression tests for DB-level discovery coverage, camelCase tokenization, and conceptual schema questions."""

from __future__ import annotations

from agent.nodes.intent import looks_like_conceptual_schema_question
from db.discovery import _tokenize, discover_context


def test_tokenize_splits_camelcase_identifiers():
    toks = _tokenize("Why different timestamp for movieId and orderDate?")
    assert "movie" in toks
    assert "id" in toks
    assert "movieid" in toks
    assert "order" in toks
    assert "date" in toks
    assert "timestamp" in toks


def test_discover_context_prefers_fuller_db_coverage_over_table_count():
    # Unseen generated schemas mimicking the MovieLens vs IMDb collision
    catalog = {
        "alpha_catalog": {
            "schema": {
                "items": {"kind": "table", "columns": [{"name": "id"}, {"name": "title"}, {"name": "creator_ref"}], "foreign_keys": []},
                "items_links": {"kind": "table", "columns": [{"name": "item_id"}, {"name": "creator_id"}], "foreign_keys": []},
                "items_tags": {"kind": "table", "columns": [{"name": "item_id"}, {"name": "label"}], "foreign_keys": []},
                "creators": {"kind": "table", "columns": [{"name": "id"}, {"name": "name"}], "foreign_keys": []},
            }
        },
        "beta_events": {
            "schema": {
                "items": {"kind": "table", "columns": [{"name": "itemId"}, {"name": "title"}], "foreign_keys": []},
                "events": {"kind": "table", "columns": [{"name": "userId"}, {"name": "itemId"}, {"name": "recordedAt"}], "foreign_keys": []},
            }
        },
    }

    # Column unique to beta_events ("recordedAt") + camelCase "itemId" must beat alpha_catalog's 3 "items*" tables
    res_events = discover_context(
        "Why here we having different recordedAt for each item id?",
        catalog,
        None,
        active_db="alpha_catalog",
    )
    assert res_events["mode"] == "single"
    assert res_events["databases"] == ["beta_events"]

    # Column unique to alpha_catalog ("creator") must switch from beta_events -> alpha_catalog
    res_creator = discover_context(
        "Which creator made the most items?",
        catalog,
        None,
        active_db="beta_events",
    )
    assert res_creator["mode"] == "single"
    assert res_creator["databases"] == ["alpha_catalog"]


def test_discover_context_keeps_active_db_on_tie():
    catalog = {
        "db_one": {"schema": {"records": {"kind": "table", "columns": [{"name": "id"}, {"name": "note"}], "foreign_keys": []}}},
        "db_two": {"schema": {"records": {"kind": "table", "columns": [{"name": "id"}, {"name": "note"}], "foreign_keys": []}}},
    }
    res = discover_context("Why are there multiple note entries per id?", catalog, None, active_db="db_two")
    assert res["mode"] == "single"
    assert res["databases"] == ["db_two"]


def test_conceptual_schema_question_detection():
    assert looks_like_conceptual_schema_question("Why here we having different timestamp for each movie id?")
    assert looks_like_conceptual_schema_question("Why are there multiple rows per order_id?")
    assert looks_like_conceptual_schema_question("What does rankscore mean?")
    assert looks_like_conceptual_schema_question("Explain why one customer has several payment dates")

    # Compute/ranking/write questions must stay on the SQL path
    assert not looks_like_conceptual_schema_question("How many distinct timestamps does each movie have?")
    assert not looks_like_conceptual_schema_question("Top 5 movies by rating")
    assert not looks_like_conceptual_schema_question("Which director directed the highest number of movies?")
    assert not looks_like_conceptual_schema_question("Delete duplicate timestamps from ratings")
