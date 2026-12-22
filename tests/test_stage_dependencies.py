"""Phase 3 tests: typed StageEdge validation, same-turn anaphor precedence, and multi-stage read plans."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from unittest.mock import patch

from langgraph.checkpoint.memory import InMemorySaver

from agent.evidence import extract_result_bindings, resolve_references, split_subrequests
from agent.graph import build_graph, thread_config
from agent.nodes.generate_sql import generate_sql
from agent.nodes.planner import planner
from agent.nodes.sandbox_run import sandbox_run
from agent.planning.dependencies import (
    StageEdge,
    validate_runtime_stage_binding,
    validate_stage_dependencies,
)
from agent.schemas import IntentResult, PlanResult, ReadColumn, ReadRequirement, ResultRef, SqlResult, Step
from agent.state import new_turn_state
from db.manager import create_database


def _imdb_like_db(db_name: str = "stage_imdb"):
    path = create_database(db_name)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE actors (id INTEGER PRIMARY KEY, first_name TEXT, last_name TEXT);
            CREATE TABLE movies (id INTEGER PRIMARY KEY, name TEXT, year INTEGER, rankscore REAL);
            CREATE TABLE roles (actor_id INTEGER REFERENCES actors(id), movie_id INTEGER REFERENCES movies(id), role TEXT);
            CREATE TABLE movies_genres (movie_id INTEGER REFERENCES movies(id), genre TEXT);
            INSERT INTO actors VALUES (1, 'Ada', 'Lovelace'), (2, 'Alan', 'Turing');
            INSERT INTO movies VALUES (10, 'Alpha', 2001, 9.1), (11, 'Beta', 2002, 8.5), (12, 'Gamma', 2003, 7.0);
            INSERT INTO roles VALUES (1, 10, 'Lead'), (1, 11, 'Support'), (2, 12, 'Lead');
            INSERT INTO movies_genres VALUES (10, 'Drama'), (11, 'Comedy'), (12, 'Drama');
            """
        )
    return path


def test_validate_stage_dependencies_positive_and_negative_controls():
    plan_ok = [
        {"id": 1, "kind": "sql", "description": "Find top actor", "target_entity": "actors", "result_name": "top_actor"},
        {
            "id": 2,
            "kind": "sql",
            "description": "Show Drama movies for that actor",
            "target_entity": "movies",
            "result_ref": {"source_step_id": 1, "source_name": "top_actor", "column": "id", "role": "actor", "value_type": "entity_id"},
        },
    ]
    edges, err = validate_stage_dependencies(plan_ok, {})
    assert err is None
    assert len(edges) == 1
    assert isinstance(edges[0], StageEdge)
    assert edges[0].from_step_id == 1 and edges[0].to_step_id == 2 and edges[0].value_type == "entity_id"

    # Forged source_run_id must fail
    plan_forged = [
        {
            "id": 1,
            "kind": "sql",
            "description": "Use forged run",
            "result_ref": {"source_run_id": "forged-run-999", "role": "actor", "value_type": "entity_id"},
        }
    ]
    _, err_forged = validate_stage_dependencies(plan_forged, {"target_db": "imdb", "run_history": []})
    assert err_forged is not None and "source_run_id" in err_forged

    # Cross-database / mismatched fingerprint source_run_id must fail
    valid_run = {
        "run_id": "run-1",
        "status": "done",
        "database": "imdb",
        "db_fingerprint": "fp-old",
        "validated_sql": ["SELECT id FROM actors LIMIT 1"],
        "result_sets": [{"columns": ["id"], "rows": [[1]], "truncated": False}],
    }
    plan_fp = [{"id": 1, "kind": "sql", "description": "Use run", "result_ref": {"source_run_id": "run-1"}}]
    _, err_fp = validate_stage_dependencies(
        plan_fp,
        {"target_db": "imdb", "db_fingerprint": "fp-new", "run_history": [valid_run]},
    )
    assert err_fp is not None and "snapshot" in err_fp

    # Forward / self / conflicting step references and scalar arity violations must fail
    _, err_future = validate_stage_dependencies(
        [
            {"id": 1, "kind": "sql", "description": "First", "result_ref": {"source_step_id": 2}},
            {"id": 2, "kind": "sql", "description": "Second"},
        ],
        {},
    )
    assert err_future is not None

    _, err_conflict = validate_stage_dependencies(
        [
            {"id": 1, "kind": "sql", "description": "A", "result_name": "r1"},
            {"id": 2, "kind": "sql", "description": "B", "result_name": "r2"},
            {"id": 3, "kind": "sql", "description": "C", "result_ref": {"source_step_id": 1, "source_name": "r2"}},
        ],
        {},
    )
    assert err_conflict is not None and "conflicting" in err_conflict

    _, err_scalar = validate_stage_dependencies(
        plan_ok,
        {
            "stage_bindings": [
                {
                    "step_id": 1,
                    "step_index": 0,
                    "result_name": "top_actor",
                    "columns": ["id", "cnt"],
                    "row_count": 1,
                    "bindings": {"columns": ["id", "cnt"], "row_count": 1, "roles": {"actor": {"table": "actors", "columns": ["id"], "values": {"id": [1]}}}},
                }
            ]
        },
    )
    assert err_scalar is None  # entity_id accepts multi-column role table

    plan_bad_scalar = [
        {"id": 1, "kind": "sql", "description": "Producer"},
        {"id": 2, "kind": "sql", "description": "Consumer", "result_ref": {"source_step_id": 1, "value_type": "scalar"}},
    ]
    _, err_scalar_type = validate_stage_dependencies(
        plan_bad_scalar,
        {
            "stage_bindings": [
                {"step_id": 1, "step_index": 0, "columns": ["id", "cnt"], "row_count": 2, "bindings": {"columns": ["id", "cnt"], "row_count": 2, "roles": {}}}
            ]
        },
    )
    assert err_scalar_type is not None and "Scalar" in err_scalar_type

    # Single-row producer with explicit column+role satisfies scalar attribute reference (M1 shape)
    plan_one_row_scalar = [
        {"id": 1, "kind": "sql", "description": "Producer", "result_name": "top_actor"},
        {"id": 2, "kind": "sql", "description": "Consumer", "result_ref": {"source_step_id": 1, "source_name": "top_actor", "column": "id", "role": "actor", "value_type": "scalar"}},
    ]
    _, err_one_row = validate_stage_dependencies(
        plan_one_row_scalar,
        {
            "stage_bindings": [
                {"step_id": 1, "step_index": 0, "result_name": "top_actor", "columns": ["id", "first_name", "cnt"], "row_count": 1, "bindings": {"columns": ["id", "first_name", "cnt"], "row_count": 1, "roles": {"actor": {"table": "actors", "columns": ["id"], "values": {"id": [1]}}}}}
            ]
        },
    )
    assert err_one_row is None


def test_split_subrequests_and_cte_column_lineage():
    # M2 semicolon + then starter splits compound stage cleanly, while retained single-query stays intact
    parts_m2 = split_subrequests("Find the top 3 actors by total movie count; then show their highest-rated movie.")
    assert parts_m2 == ["Find the top 3 actors by total movie count", "then show their highest-rated movie."]

    single_retained = "Keep each sensor's latest reading; then sum up the retained readings by site."
    assert split_subrequests(single_retained) == [single_retained]

    # CTE-wrapped query still extracts underlying entity role via recursive scope lineage
    cte_sql = (
        "WITH top_actors AS (SELECT a.id, a.first_name, COUNT(r.movie_id) AS mc "
        "FROM actors a JOIN roles r ON r.actor_id = a.id GROUP BY a.id, a.first_name) "
        "SELECT id, first_name, mc FROM top_actors ORDER BY mc DESC LIMIT 3"
    )
    binding = extract_result_bindings(
        {
            "validated_sql": [cte_sql],
            "result_sets": [{"columns": ["id", "first_name", "mc"], "rows": [[1, "Ada", 2], [2, "Alan", 1]], "truncated": False}],
            "spec": None,
        }
    )
    assert binding is not None
    assert "actor" in binding["roles"]
    assert binding["roles"]["actor"]["table"] == "actors"
    assert binding["roles"]["actor"]["values"]["id"] == [1, 2]
    assert binding["value_type"] == "entity_id"


def test_same_turn_anaphor_fails_closed_when_earlier_subrequest_failed():
    stale_director_run = {
        "run_id": "old-dir-run",
        "status": "done",
        "database": "imdb",
        "request": "Top director",
        "validated_sql": ["SELECT id FROM directors ORDER BY id LIMIT 1"],
        "result_sets": [{"columns": ["id"], "rows": [[99]], "truncated": False}],
    }
    failed_part0 = {
        "run_id": "sub-0",
        "status": "failed",
        "database": "imdb",
        "request": "Which actor appeared in the most movies?",
        "validated_sql": [],
        "result_sets": [],
    }
    state = {
        **new_turn_state("Show top 5 Drama movies that actor acted in.", "imdb"),
        "run_history": [stale_director_run],
        "last_successful_run": stale_director_run,
        "subrequest_results": [failed_part0],
        "subrequest_index": 1,
    }
    ref = resolve_references("Show top 5 Drama movies that actor acted in.", state)
    assert ref["unbound_same_turn_anaphor"] is True
    assert ref["prior_context"] is None
    assert ref["referenced_run_ids"] == []


def test_planner_accepts_multistep_read_requirements_with_bound_edge(scripted_model):
    _imdb_like_db("mstep_db")
    st = {
        **new_turn_state("Which actor has the most roles and what Drama movies are theirs?", "mstep_db"),
        "intent": "data_question",
        "backend": "sqlite",
        "read_only_direct": True,
        "live_schema": {
            "actors": {"kind": "table", "columns": [{"name": "id", "pk": 1}, {"name": "first_name", "pk": 0}], "foreign_keys": []},
            "movies": {"kind": "table", "columns": [{"name": "id", "pk": 1}, {"name": "name", "pk": 0}, {"name": "rankscore", "pk": 0}], "foreign_keys": []},
            "movies_genres": {"kind": "table", "columns": [{"name": "movie_id", "pk": 1}, {"name": "genre", "pk": 1}], "foreign_keys": [{"from": "movie_id", "table": "movies", "to": "id"}]},
            "roles": {"kind": "table", "columns": [{"name": "actor_id", "pk": 1}, {"name": "movie_id", "pk": 1}, {"name": "role", "pk": 1}], "foreign_keys": [{"from": "actor_id", "table": "actors", "to": "id"}, {"from": "movie_id", "table": "movies", "to": "id"}]},
        },
        "schema": {
            "actors": {"kind": "table", "columns": [{"name": "id", "pk": 1}, {"name": "first_name", "pk": 0}], "foreign_keys": []},
            "movies": {"kind": "table", "columns": [{"name": "id", "pk": 1}, {"name": "name", "pk": 0}, {"name": "rankscore", "pk": 0}], "foreign_keys": []},
            "movies_genres": {"kind": "table", "columns": [{"name": "movie_id", "pk": 1}, {"name": "genre", "pk": 1}], "foreign_keys": [{"from": "movie_id", "table": "movies", "to": "id"}]},
            "roles": {"kind": "table", "columns": [{"name": "actor_id", "pk": 1}, {"name": "movie_id", "pk": 1}, {"name": "role", "pk": 1}], "foreign_keys": [{"from": "actor_id", "table": "actors", "to": "id"}, {"from": "movie_id", "table": "movies", "to": "id"}]},
        },
    }
    plan_res = PlanResult(
        requested_entity="movies",
        read_requirements=[
            ReadRequirement(
                quote="Drama movies",
                rule="Filter Drama genre on movies_genres",
                columns=[ReadColumn(table="movies_genres", column="genre")],
            )
        ],
        steps=[
            Step(id=1, kind="sql", description="Top actor", target_entity="actors", result_name="top_actor"),
            Step(
                id=2,
                kind="sql",
                description="Drama movies for top_actor",
                target_entity="movies",
                result_ref=ResultRef(source_step_id=1, source_name="top_actor", role="actor", value_type="entity_id"),
            ),
        ],
    )
    model = scripted_model([plan_res])
    out = planner(st, model)
    assert out.get("stop_reason") is None, out
    assert len(out["plan"]) == 2
    assert out["plan"][1]["read_requirements"][0]["columns"][0]["table"] == "movies_genres"

    # Unbound consumer fails runtime check in generate_sql and sandbox_run
    consumer_state = {**st, "plan": out["plan"], "step_index": 1, "stage_bindings": []}
    ok_rt, err_rt = validate_runtime_stage_binding(out["plan"][1], consumer_state)
    assert not ok_rt and "Missing executed stage binding" in (err_rt or "")
    gen_out = generate_sql(consumer_state, model)
    assert gen_out["stop_reason"] == "insufficient_evidence"
    sb_out = sandbox_run(consumer_state)
    assert sb_out["stop_reason"] == "insufficient_evidence"


def test_planner_replans_once_on_missing_producer_result_name_and_fails_closed_for_forged_run(scripted_model):
    _imdb_like_db("mstep_replan_db")
    schema = {
        "actors": {"kind": "table", "columns": [{"name": "id", "pk": 1}, {"name": "first_name", "pk": 0}], "foreign_keys": []},
        "movies": {"kind": "table", "columns": [{"name": "id", "pk": 1}, {"name": "name", "pk": 0}, {"name": "rankscore", "pk": 0}], "foreign_keys": []},
        "roles": {"kind": "table", "columns": [{"name": "actor_id", "pk": 1}, {"name": "movie_id", "pk": 1}, {"name": "role", "pk": 1}], "foreign_keys": [{"from": "actor_id", "table": "actors", "to": "id"}, {"from": "movie_id", "table": "movies", "to": "id"}]},
    }
    st = {
        **new_turn_state("Which actor has the most roles and name their top 5 movies by score?", "mstep_replan_db"),
        "intent": "data_question",
        "backend": "sqlite",
        "read_only_direct": True,
        "live_schema": schema,
        "schema": schema,
    }
    bad_plan = PlanResult(
        requested_entity="movies",
        steps=[
            Step(id=1, kind="sql", description="Top actor", target_entity="actors"),
            Step(
                id=2,
                kind="sql",
                description="Top 5 movies for that actor",
                target_entity="movies",
                result_ref=ResultRef(source_step_id=1, source_name="actor_id"),
            ),
        ],
    )
    fixed_plan = PlanResult(
        requested_entity="movies",
        steps=[
            Step(id=1, kind="sql", description="Top actor", target_entity="actors", result_name="top_actor"),
            Step(
                id=2,
                kind="sql",
                description="Top 5 movies for that actor",
                target_entity="movies",
                result_ref=ResultRef(source_step_id=1, source_name="top_actor", column="id", value_type="entity_id"),
            ),
        ],
    )
    model = scripted_model([bad_plan, fixed_plan])
    out = planner(st, model)
    assert out.get("stop_reason") is None, out
    assert out["model_calls"] == 2
    assert len(out["plan"]) == 2
    assert out["plan"][0]["result_name"] == "top_actor"
    assert out["plan"][1]["result_ref"]["source_name"] == "top_actor"
    assert out["plan"][1]["result_ref"]["column"] == "id"

    # Forged source_run_id must NOT trigger replan and must fail closed on call 1
    forged_plan = PlanResult(
        requested_entity="movies",
        steps=[
            Step(
                id=1,
                kind="sql",
                description="Use forged run",
                target_entity="movies",
                result_ref=ResultRef(source_run_id="forged-run-999"),
            ),
        ],
    )
    model_forged = scripted_model([forged_plan, fixed_plan])
    out_forged = planner(st, model_forged)
    assert out_forged["model_calls"] == 1
    assert out_forged["stop_reason"] == "insufficient_evidence"
    assert "source_run_id" in (out_forged.get("cannot_do_reason") or "")
