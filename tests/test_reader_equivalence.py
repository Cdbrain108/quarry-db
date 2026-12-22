"""Phase 4 tests: reader semantic equivalence, order tie-breakers, and anti-repeat HITL guard."""

from __future__ import annotations

from agent.intent_ir import ColRef, IntentIR, MetricExpr, canonical_ir_signature, equivalent_ir
from agent.nodes.reconcile import reconcile_node
from agent.state import new_turn_state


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
        "movies_directors": {
            "kind": "table",
            "columns": [
                {"name": "director_id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "movie_id", "type": "INTEGER", "pk": 1, "not_null": True},
            ],
            "foreign_keys": [
                {"from": "director_id", "table": "directors", "to": "id"},
            ],
        },
    }


def test_intent_ir_count_star_vs_not_null_column_equivalent():
    schema = _imdb_schema()
    ir_star = IntentIR(
        entity_table="directors",
        measures=[MetricExpr(alias="cnt", agg="COUNT", column=ColRef(table="movies_directors", column="*"))],
    )
    ir_nn = IntentIR(
        entity_table="directors",
        measures=[MetricExpr(alias="cnt", agg="COUNT", column=ColRef(table="movies_directors", column="movie_id"))],
    )
    eq, diffs = equivalent_ir(ir_star, ir_nn, schema=schema)
    assert eq and diffs == []

    # Nullable column must remain distinct from COUNT(*)
    ir_null = IntentIR(
        entity_table="directors",
        measures=[MetricExpr(alias="cnt", agg="COUNT", column=ColRef(table="directors", column="first_name"))],
    )
    eq_null, diffs_null = equivalent_ir(ir_star, ir_null, schema=schema)
    assert not eq_null and "measures" in diffs_null


def test_secondary_entity_order_tie_breaker_and_tie_policy_converge_without_hitl():
    schema = _imdb_schema()
    base = {
        "restated_request": "Top 5 directors by movie count",
        "entity": "directors",
        "tables_needed": ["directors", "movies_directors"],
        "group_by": [{"table": "directors", "column": "id"}],
        "measures": [{"name": "movie_count", "aggregate": "COUNT", "column": {"table": "movies_directors", "column": "movie_id"}}],
        "limit": 5,
    }
    a = {
        **base,
        "group_by": [{"table": "directors", "column": "id"}, {"table": "directors", "column": "first_name"}],
        "order_by": ["movie_count DESC", "directors.id ASC"],
        "tie_policy": "exact_limit",
    }
    b = {
        **base,
        "group_by": [{"table": "directors", "column": "id"}, {"table": "directors", "column": "first_name"}],
        "order_by": ["movie_count DESC", "directors.first_name ASC"],
        "tie_policy": "all_ties",
    }
    out = reconcile_node({
        **new_turn_state("Top 5 directors who directed the most movies?", "imdb"),
        "live_schema": schema,
        "interp_a": a,
        "interp_b": b,
    })
    assert out.get("questions") is None
    assert out["spec"]["limit"] == 5 and out["spec"]["tie_policy"] == "exact_limit"

    # Ungrouped non-key column still asks for clarification
    c_ungrouped = {**a, "order_by": ["movie_count DESC", "directors.last_name ASC"], "tie_policy": "all_ties"}
    out_diff = reconcile_node({
        **new_turn_state("Top 5 directors who directed the most movies?", "imdb"),
        "live_schema": schema,
        "interp_a": a,
        "interp_b": c_ungrouped,
    })
    assert out_diff.get("questions")


def test_non_repeating_clarification_guard_commits_or_stops_instead_of_looping():
    schema = _imdb_schema()
    a = {
        "restated_request": "Directors ranked by movie_id descending",
        "entity": "directors",
        "tables_needed": ["directors", "movies_directors"],
        "group_by": [{"table": "directors", "column": "id"}],
        "measures": [{"name": "movie_count", "aggregate": "COUNT", "column": {"table": "movies_directors", "column": "movie_id"}}],
        "order_by": ["movie_count DESC"],
        "limit": 1,
    }
    b = {**a, "limit": 5, "restated_request": "Top 5 directors by movie count"}
    state0 = {
        **new_turn_state("Show directors by movie count", "imdb"),
        "live_schema": schema,
        "interp_a": a,
        "interp_b": b,
    }
    first = reconcile_node(state0)
    assert first.get("questions")
    q_text = first["questions"][0]

    # Simulating second round where clarifications recorded Q -> A: 1 and same prompt recurs
    state_repeat = {
        **state0,
        "clarify_rounds": 1,
        "clarification_qa": [f"Q: {q_text} -> A: 1"],
    }
    second = reconcile_node(state_repeat)
    assert second.get("questions") is None
    assert second["spec"]["limit"] == 1
