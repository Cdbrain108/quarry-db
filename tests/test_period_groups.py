"""Phase 5 tests: period/decade bucketing interval proofs and IntentIR bucket signatures."""

from __future__ import annotations

from sqlglot import parse_one

from agent.evidence import verify_sql_evidence
from agent.intent_ir import IntentIR, canonical_ir_signature, equivalent_ir


def _movies_schema():
    return {
        "movies": {
            "kind": "table",
            "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "name", "type": "TEXT", "pk": 0, "not_null": False},
                {"name": "year", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "rankscore", "type": "REAL", "pk": 0, "not_null": False},
            ],
            "foreign_keys": [],
        }
    }


def test_h8_decade_grouping_accepts_non_overlapping_buckets_and_rejects_raw_year_or_overlap():
    schema = _movies_schema()
    req = "Compare movies by decade: count movies and show average rankscore per decade."
    step = {
        "kind": "sql",
        "target_entity": "movies",
        "aggregates": [
            {"table": "movies", "column": "*", "function": "COUNT"},
            {"table": "movies", "column": "rankscore", "function": "AVG"},
        ],
        "bucket_groups": [{"table": "movies", "column": "year"}],
    }
    state = {"intent": "data_question", "user_request": req, "plan": [step], "step_index": 0}

    # Valid decade bucket expressions across dialects
    for valid_sql in (
        "SELECT (m.year / 10) * 10 AS decade, COUNT(*) AS cnt, AVG(m.rankscore) AS avg_score FROM movies m GROUP BY decade ORDER BY decade",
        "SELECT CAST(FLOOR(m.year / 10.0) * 10 AS INT) AS decade, COUNT(*) AS cnt, AVG(m.rankscore) AS avg_score FROM movies m GROUP BY 1 ORDER BY decade",
        "SELECT (m.year - (m.year % 10)) AS decade, COUNT(*) AS cnt, AVG(m.rankscore) AS avg_score FROM movies m GROUP BY (m.year - (m.year % 10))",
        "SELECT SUBSTR(CAST(m.year AS TEXT), 1, 3) || '0s' AS decade, COUNT(*) AS cnt, AVG(m.rankscore) AS avg_score FROM movies m GROUP BY decade",
        "SELECT CASE WHEN m.year >= 1980 AND m.year < 1990 THEN '1980s' WHEN m.year >= 1990 AND m.year < 2000 THEN '1990s' ELSE 'other' END AS decade, COUNT(*) AS cnt, AVG(m.rankscore) AS avg_score FROM movies m GROUP BY decade",
        "WITH bucketed AS (SELECT (m.year / 10) * 10 AS decade, m.rankscore FROM movies m) SELECT decade, COUNT(*) AS cnt, AVG(rankscore) AS avg_score FROM bucketed GROUP BY decade ORDER BY decade",
    ):
        ok, err = verify_sql_evidence([parse_one(valid_sql, read="sqlite")], schema, state)
        assert ok, (valid_sql, err)

    # Raw year grouping MUST be rejected when decade bucketing is requested
    raw_sql = "SELECT m.year, COUNT(*) AS cnt, AVG(m.rankscore) AS avg_score FROM movies m GROUP BY m.year ORDER BY m.year"
    ok_raw, err_raw = verify_sql_evidence([parse_one(raw_sql, read="sqlite")], schema, state)
    assert not ok_raw
    assert "decade" in (err_raw or "").lower()

    # Non-floor float division without CAST/FLOOR fails boundary constancy
    float_sql = "SELECT (m.year / 10.0) * 10 AS decade, COUNT(*) AS cnt, AVG(m.rankscore) AS avg_score FROM movies m GROUP BY decade"
    ok_float, err_float = verify_sql_evidence([parse_one(float_sql, read="sqlite")], schema, state)
    assert not ok_float

    # Overlapping decade boundaries (<= 1990 for 1980s, >= 1990 for 1990s) collide at 1989/1990 or 1990/1999
    overlap_sql = (
        "SELECT CASE WHEN m.year >= 1980 AND m.year <= 1990 THEN '1980s' "
        "WHEN m.year >= 1990 AND m.year <= 2000 THEN '1990s' ELSE 'other' END AS decade, "
        "COUNT(*) AS cnt, AVG(m.rankscore) AS avg_score FROM movies m GROUP BY decade"
    )
    ok_ov, _ = verify_sql_evidence([parse_one(overlap_sql, read="sqlite")], schema, state)
    assert not ok_ov


def test_filter_only_decade_request_without_group_by_unaffected():
    schema = _movies_schema()
    req = "How many movies were released in the 1990s?"
    sql = "SELECT COUNT(*) FROM movies WHERE year >= 1990 AND year < 2000"
    ok, err = verify_sql_evidence(
        [parse_one(sql, read="sqlite")],
        schema,
        {"intent": "data_question", "user_request": req, "plan": [{"kind": "sql", "target_entity": "movies"}]},
    )
    assert ok, err


def test_intent_ir_signature_tracks_bucket_groups():
    a = IntentIR(entity_table="movies", bucket_groups=("movies.year_decade",))
    b = IntentIR(entity_table="movies", bucket_groups=())
    eq, diffs = equivalent_ir(a, b)
    assert not eq and "bucket_groups" in diffs
    assert canonical_ir_signature(a)["bucket_groups"] == ["movies.year_decade"]
