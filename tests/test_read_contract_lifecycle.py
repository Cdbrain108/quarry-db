"""Phase 1 ReadContract lifecycle, entity/limit locking, and SQL contract enforcement tests."""

from __future__ import annotations

import pytest
from sqlglot import parse_one

from agent.contracts.read import (
    build_read_contract,
    verify_plan_against_contract,
    verify_sql_against_contract,
)
from agent.nodes.clarify import clarify
from agent.nodes.static_check import static_check
from agent.state import new_turn_state


def _movie_schema():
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


def _director_spec(**overrides):
    base = {
        "restated_request": "Top 5 directors by distinct movies directed",
        "entity": "directors",
        "tables_needed": ["directors", "movies_directors"],
        "measures": [{"name": "movie_count", "aggregate": "COUNT_DISTINCT", "column": {"table": "movies_directors", "column": "movie_id"}}],
        "group_by": [{"table": "directors", "column": "id"}, {"table": "directors", "column": "first_name"}],
        "order_by": ["COUNT_DISTINCT(movies_directors.movie_id) DESC"],
        "limit": 5,
        "offset": 0,
        "tie_policy": "exact_limit",
    }
    base.update(overrides)
    return base


def test_plan_contract_rejects_entity_limit_offset_distinct_having_and_count_distinct_mutations():
    schema = _movie_schema()
    spec = _director_spec(
        having=[{"aggregate": "COUNT", "column": {"table": "movies_directors", "column": "*"}, "operator": ">=", "threshold": 10}],
        offset=2,
        result_distinct="distinct",
    )
    contract = build_read_contract(spec, schema=schema, source_fingerprint="fp-1", target_db="imdb", revision=0)
    assert contract and contract["contract_hash"]

    good_step = {
        "kind": "sql",
        "target_entity": "directors",
        "aggregates": [{"table": "movies_directors", "column": "movie_id", "function": "COUNT", "distinct": True}],
        "having": [{"aggregate": "COUNT", "column": {"table": "movies_directors", "column": "*"}, "operator": ">=", "threshold": 10}],
        "order_by": [{"table": "movies_directors", "column": "movie_id", "function": "COUNT", "distinct": True, "direction": "DESC"}],
        "limit": 5,
        "offset": 2,
        "result_distinct": "distinct",
    }
    assert verify_plan_against_contract(contract, [good_step], require_entity=True, schema=schema) == []

    # Connected role swap: directors -> actors
    assert verify_plan_against_contract(contract, [{**good_step, "target_entity": "actors"}], require_entity=True, schema=schema)
    # Dropped entity when require_entity=True
    assert verify_plan_against_contract(contract, [{**good_step, "target_entity": None}], require_entity=True, schema=schema)
    # Changed positive limit or dropped positive limit
    assert verify_plan_against_contract(contract, [{**good_step, "limit": 10}], require_entity=True, schema=schema)
    assert verify_plan_against_contract(contract, [{**good_step, "limit": None}], require_entity=True, schema=schema)
    # Changed offset or dropped result_distinct or dropped HAVING
    assert verify_plan_against_contract(contract, [{**good_step, "offset": 0}], require_entity=True, schema=schema)
    assert verify_plan_against_contract(contract, [{**good_step, "result_distinct": "all"}], require_entity=True, schema=schema)
    assert verify_plan_against_contract(contract, [{**good_step, "having": []}], require_entity=True, schema=schema)
    # COUNT_DISTINCT downgraded to plain COUNT
    downgraded = {**good_step, "aggregates": [{"table": "movies_directors", "column": "movie_id", "function": "COUNT", "distinct": False}]}
    assert verify_plan_against_contract(contract, [downgraded], require_entity=True, schema=schema)
    # Source switch mid-turn
    assert verify_plan_against_contract(contract, [good_step], require_entity=True, schema=schema, state={"source_fingerprint": "fp-2"})


def test_sql_contract_blocks_dead_cte_entity_spoof_wrong_limit_and_downgraded_distinct():
    schema = _movie_schema()
    spec = _director_spec(result_distinct="distinct")
    contract = build_read_contract(spec, schema=schema, source_fingerprint="fp-1")
    step = {"kind": "sql", "target_entity": "directors", "contract_hash": contract["contract_hash"]}
    st = new_turn_state("Top 5 directors", "imdb")
    st.update(
        intent="data_question",
        schema=schema,
        live_schema=schema,
        read_contract=contract,
        source_fingerprint="fp-1",
        plan=[step],
        step_index=0,
    )

    # Dead CTE spoofing `directors` while querying `actors`
    dead_cte_sql = (
        "WITH dead AS (SELECT id FROM directors) "
        "SELECT DISTINCT a.id, COUNT(DISTINCT r.movie_id) AS movie_count "
        "FROM actors a JOIN roles r ON r.actor_id = a.id GROUP BY a.id ORDER BY movie_count DESC LIMIT 5"
    )
    errs = verify_sql_against_contract(contract, [parse_one(dead_cte_sql, read="sqlite")], schema, step, st)
    assert any("dead CTE" in e or "unreachable" in e for e in errs), errs

    # Static check stops mutated LIMIT with zero engine calls
    bad_limit_sql = (
        "SELECT DISTINCT d.id, COUNT(DISTINCT md.movie_id) AS movie_count "
        "FROM directors d JOIN movies_directors md ON md.director_id = d.id "
        "GROUP BY d.id ORDER BY movie_count DESC LIMIT 10"
    )
    checked = static_check({**st, "current_sql": [bad_limit_sql]})
    assert "limit" in (checked.get("last_error") or "").lower()

    # Non-distinct COUNT when contract demands COUNT_DISTINCT
    non_distinct_sql = (
        "SELECT DISTINCT d.id, COUNT(md.movie_id) AS movie_count "
        "FROM directors d JOIN movies_directors md ON md.director_id = d.id "
        "GROUP BY d.id ORDER BY movie_count DESC LIMIT 5"
    )
    errs_distinct = verify_sql_against_contract(contract, [parse_one(non_distinct_sql, read="sqlite")], schema, step, st)
    assert any("COUNT(DISTINCT" in e for e in errs_distinct), errs_distinct


def test_legitimate_antijoin_retry_and_stage_to_stage_subject_change_allowed():
    schema = _movie_schema()
    spec = {
        "restated_request": "Count directors with no movies",
        "entity": "directors",
        "tables_needed": ["directors"],
        "measures": [{"name": "cnt", "aggregate": "COUNT", "column": {"table": "directors", "column": "*"}}],
        "limit": None,
    }
    contract = build_read_contract(spec, schema=schema)
    step1 = {"kind": "sql", "target_entity": "directors", "contract_hash": contract["contract_hash"]}
    step2 = {"kind": "sql", "target_entity": "movies", "result_ref": {"source_step_id": 1, "role": "entity"}}
    st = {"read_contract": contract, "plan": [step1, step2], "step_index": 0}

    anti_sql = "SELECT COUNT(*) FROM directors d WHERE NOT EXISTS (SELECT 1 FROM movies_directors md WHERE md.director_id = d.id)"
    assert verify_sql_against_contract(contract, [parse_one(anti_sql, read="sqlite")], schema, step1, st) == []

    # Step 2 consumes Step 1 via result_ref and legitimately queries `movies`
    step2_sql = "SELECT m.name FROM movies m JOIN movies_directors md ON md.movie_id = m.id WHERE md.director_id = 1"
    assert verify_sql_against_contract(contract, [parse_one(step2_sql, read="sqlite")], schema, step2, {**st, "step_index": 1}) == []
    assert verify_plan_against_contract(contract, [step1, step2], require_entity=True, schema=schema) == []


def test_clarify_option_locks_contract_and_freetext_retarget_bumps_revision(monkeypatch):
    schema = _movie_schema()
    cand_a = _director_spec()
    cand_b = _director_spec(limit=10)
    st = new_turn_state("Top directors", "imdb")
    st.update(
        env_status="ok",
        schema=schema,
        live_schema=schema,
        target_db="imdb",
        source_fingerprint="fp-1",
        questions=["Which?\n1. Top 5 directors\n2. Top 10 directors"],
        reconcile_candidates=[cand_a, cand_b],
        plan=[{"kind": "sql", "target_entity": "directors"}],
        read_contract=build_read_contract(cand_b, schema=schema),
    )

    monkeypatch.setattr("agent.nodes.clarify.interrupt", lambda payload: "1")
    out_pick = clarify(st)
    assert out_pick["read_contract"]["entity"] == "directors"
    assert out_pick["read_contract"]["limit"] == 5
    assert out_pick["contract_revision"] == 1

    monkeypatch.setattr("agent.nodes.clarify.interrupt", lambda payload: "Actually show top 5 actors instead")
    out_retarget = clarify({**st, "contract_revision": 1})
    assert out_retarget["read_contract"] is None
    assert out_retarget["plan"] == []
    assert out_retarget["contract_revision"] == 2
