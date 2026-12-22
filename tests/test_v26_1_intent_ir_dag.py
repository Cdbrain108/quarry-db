"""V3 foundation tests for language-agnostic IntentIR and Analytical Dependency DAG compiler."""

from __future__ import annotations

import sqlite3

import duckdb
import pytest

from agent.analytical_dag import (
    AggregateToGrain,
    DagMeasure,
    DagSchema,
    Filter,
    ForeignKeyProof,
    KeyPreservingJoin,
    PlanError,
    RankCutoff,
    Scan,
    compile_dag_sql,
)
from agent.intent_ir import (
    ColRef,
    HavingPredicate,
    IntentIR,
    IntentPatch,
    LiteralValue,
    MetricExpr,
    RankSpec,
    SpanEvidence,
    ValuePredicate,
    apply_intent_patch,
    equivalent_ir,
    validate_ir_invariants,
)


def _sample_profile() -> dict:
    return {
        "tables": [
            {
                "name": "movies",
                "columns": [
                    {"name": "movieId", "type": "INTEGER", "role": "identifier"},
                    {"name": "title", "type": "TEXT", "role": "dimension", "top_values": ["Inception", "Matrix"]},
                ],
            },
            {
                "name": "ratings",
                "columns": [
                    {"name": "userId", "type": "INTEGER", "role": "identifier"},
                    {"name": "movieId", "type": "INTEGER", "role": "identifier"},
                    {"name": "rating", "type": "REAL", "role": "metric"},
                ],
            },
            {
                "name": "orders",
                "columns": [
                    {"name": "id", "type": "INTEGER", "role": "identifier"},
                    {"name": "status", "type": "TEXT", "role": "dimension", "top_values": ["completed", "cancelled"]},
                    {"name": "amount", "type": "REAL", "role": "metric"},
                ],
            },
        ]
    }


def test_intent_ir_hindi_span_grounding_and_m5_equivalence():
    req = "फिल्में जिनकी रेटिंग 5 है"
    pos = req.index("5")
    ir_a = IntentIR(
        entity_table="movies",
        grain_columns=(ColRef(table="movies", column="movieId"),),
        measures=(
            MetricExpr(alias="avg_rating", agg="AVG", column=ColRef(table="ratings", column="rating")),
            MetricExpr(alias="rating_cnt", agg="COUNT", projected=True),
        ),
        filters=(
            ValuePredicate(
                column=ColRef(table="ratings", column="rating"),
                op="=",
                values=(LiteralValue(value=5, source="user_span", span=SpanEvidence(start=pos, end=pos + 1)),),
            ),
        ),
        having=(HavingPredicate(metric=MetricExpr(alias="rating_cnt", agg="COUNT"), op=">=", threshold=500),),
    )
    ir_b = ir_a.model_copy(
        update={
            "measures": (MetricExpr(alias="avg_rating", agg="AVG", column=ColRef(table="ratings", column="rating")),),
            "show_measure_columns": False,
        }
    )

    assert validate_ir_invariants(ir_a, _sample_profile(), request=req) == []
    eq, diffs = equivalent_ir(ir_a, ir_b)
    assert eq is True and diffs == []


def test_intent_ir_rejects_m1_bogus_literal_and_r3_sum_identifier():
    ir_m1 = IntentIR(
        entity_table="ratings",
        filters=(
            ValuePredicate(
                column=ColRef(table="ratings", column="rating"),
                op="=",
                values=(LiteralValue(value="rating", source="observed_value"),),
            ),
        ),
    )
    errs_m1 = validate_ir_invariants(ir_m1, _sample_profile())
    assert any("non_numeric_literal" in e for e in errs_m1)
    assert any("literal_is_column_name" in e for e in errs_m1)

    ir_r3 = IntentIR(
        entity_table="orders",
        measures=(MetricExpr(alias="bad_sum", agg="SUM", column=ColRef(table="orders", column="id")),),
    )
    errs_r3 = validate_ir_invariants(ir_r3, _sample_profile())
    assert any("invalid_agg_on_identifier" in e for e in errs_r3)


def test_apply_intent_patch_for_multilingual_followup():
    base = IntentIR(
        entity_table="orders",
        grain_columns=(ColRef(table="orders", column="status"),),
        measures=(MetricExpr(alias="rev", agg="SUM", column=ColRef(table="orders", column="amount")),),
        rank=RankSpec(by_alias="rev", direction="DESC", limit=10),
    )
    patch = IntentPatch(
        base_run_id="run-1",
        add_filters=(
            ValuePredicate(
                column=ColRef(table="orders", column="status"),
                op="!=",
                values=(LiteralValue(value="cancelled", source="observed_value"),),
            ),
        ),
        replace_rank=RankSpec(by_alias="rev", direction="DESC", limit=3),
    )
    updated = apply_intent_patch(base, patch)
    assert updated.rank.limit == 3
    assert len(updated.filters) == 1
    assert updated.follow_up.base_run_id == "run-1"


def test_analytical_dag_blocks_invalid_plans_and_matches_sqlite_duckdb():
    schema = DagSchema(
        tables={
            "movies": __import__("agent.analytical_dag", fromlist=["TableMeta"]).TableMeta(
                name="movies",
                columns={"movieId": "identifier", "title": "dimension"},
                pk=("movieId",),
            ),
            "ratings": __import__("agent.analytical_dag", fromlist=["TableMeta"]).TableMeta(
                name="ratings",
                columns={"userId": "identifier", "movieId": "identifier", "rating": "metric"},
                pk=("userId", "movieId"),
            ),
        },
        fks=[ForeignKeyProof(child="ratings", child_col="movieId", parent="movies", parent_col="movieId")],
        observed={("movies", "title"): {"A", "B", "C"}},
    )

    # M1 bogus literal rejected at construction
    with pytest.raises(PlanError):
        Filter(Scan(schema, "ratings"), "ratings", "rating", "=", "rating")

    # R3 SUM(identifier) rejected at construction
    with pytest.raises(PlanError):
        AggregateToGrain(
            Scan(schema, "ratings"),
            by=(("ratings", "movieId"),),
            measures=(DagMeasure("bad", "sum", "ratings", "userId"),),
        )

    # Fan-out parent -> child join without verified many-to-one FK rejected at construction
    with pytest.raises(PlanError):
        KeyPreservingJoin(Scan(schema, "movies"), child="movies", parent="ratings")

    # Valid DAG compiles identically for SQLite and DuckDB and keeps 2-way tie at rank 1
    dag = RankCutoff(
        src=AggregateToGrain(
            src=KeyPreservingJoin(Scan(schema, "ratings"), child="ratings", parent="movies"),
            by=(("movies", "movieId"), ("movies", "title")),
            measures=(
                DagMeasure("n", "count"),
                DagMeasure("avg_r", "avg", "ratings", "rating"),
            ),
        ),
        by_measure="n",
        direction="desc",
        k=1,
        ties="all_ties",
    )

    sql_sqlite = compile_dag_sql(dag, dialect="sqlite")
    sql_duckdb = compile_dag_sql(dag, dialect="duckdb")

    sconn = sqlite3.connect(":memory:")
    dconn = duckdb.connect(":memory:")
    for c in (sconn, dconn):
        c.execute("CREATE TABLE movies (movieId INT, title TEXT)")
        c.execute("CREATE TABLE ratings (userId INT, movieId INT, rating DOUBLE)")
        c.executemany("INSERT INTO movies VALUES (?, ?)", [(1, "A"), (2, "B"), (3, "C")])
        c.executemany("INSERT INTO ratings VALUES (?, ?, ?)", [(1, 1, 5.0), (2, 1, 5.0), (1, 2, 4.0), (1, 3, 3.0), (2, 3, 4.0)])

    rows_sqlite = sconn.execute(sql_sqlite).fetchall()
    rows_duckdb = dconn.execute(sql_duckdb).fetchall()
    assert rows_sqlite == rows_duckdb
    assert len(rows_sqlite) == 2  # both movie 1 and movie 3 tied at n=2
