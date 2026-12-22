"""Phase 4 tests: concept-gap priority, M10 external concepts, and non-repeating HITL guard."""

from __future__ import annotations

from agent.contracts.gaps import assess_missing_gap
from agent.nodes.reconcile import reconcile_deterministic, reconcile_node
from agent.state import new_turn_state


def _imdb_schema():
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
                {"name": "year", "type": "INTEGER", "pk": 0},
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
    }


def test_bare_external_concept_gap_classifies_as_schema_absence():
    schema = _imdb_schema()
    gap = assess_missing_gap(["Oscars awards data"], None, schema)
    assert gap.classification == "schema_absence"
    assert "oscars" in gap.absent_tokens
    assert "awards" in gap.absent_tokens

    # Derivation note mentioning actual schema column is NOT schema_absence
    deriv = assess_missing_gap(["year requires derivation from column year"], None, schema)
    assert deriv.classification != "schema_absence"

    # Generic subjective definition remains subjective_definition
    subj = assess_missing_gap(["definition of best"], None, schema)
    assert subj.classification == "subjective_definition"


def test_m10_both_readers_schema_absence_abstains_despite_different_fallback_measures():
    schema = _imdb_schema()
    a = {
        "restated_request": "Directors ranked by average rankscore",
        "entity": "directors",
        "tables_needed": ["directors", "movies_directors", "movies"],
        "measures": [{"name": "avg_rank", "aggregate": "AVG", "column": {"table": "movies", "column": "rankscore"}}],
        "missing_facts": ["Oscars awards data"],
        "unknowns": [],
    }
    b = {
        "restated_request": "Directors by movie count",
        "entity": "directors",
        "tables_needed": ["directors", "movies_directors"],
        "measures": [{"name": "movie_cnt", "aggregate": "COUNT", "column": {"table": "movies_directors", "column": "*"}}],
        "missing_facts": ["No Oscar wins table exists"],
        "unknowns": [],
    }
    rec = reconcile_deterministic(a, b, schema, state={"user_request": "Which director won the most Oscars?"})
    assert rec.decision == "cannot_answer"
    assert rec.missing_facts

    out = reconcile_node({
        **new_turn_state("Which director won the most Oscars?", "imdb"),
        "live_schema": schema,
        "interp_a": a,
        "interp_b": b,
    })
    assert out["execution_status"] == "cannot_answer"
    assert out.get("questions") is None


def test_single_reader_bare_external_gap_with_proxy_abstains():
    schema = _imdb_schema()
    a = {
        "restated_request": "Directors winning an award",
        "entity": "directors",
        "tables_needed": ["directors"],
        "measures": [{"name": "cnt", "aggregate": "COUNT", "column": {"table": "directors", "column": "*"}}],
        "missing_facts": [],
        "unknowns": [],
    }
    b = {
        "restated_request": "Directors winning an award",
        "entity": "directors",
        "tables_needed": ["directors"],
        "measures": [{"name": "cnt", "aggregate": "COUNT", "column": {"table": "directors", "column": "*"}}],
        "missing_facts": ["Oscars awards records"],
        "unknowns": [],
    }
    rec = reconcile_deterministic(a, b, schema)
    assert rec.decision == "cannot_answer"
