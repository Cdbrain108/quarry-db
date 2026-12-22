"""Unseen-schema regression tests for db/join_probes.py and agent/inspection_answer.py."""

from __future__ import annotations

from contextlib import closing
from random import Random
import sqlite3

import duckdb
import pytest

from agent.inspection_answer import render_grain_example, render_join_candidates, render_join_profile
from agent.verification.inspection import verify_inspection_sql
from db.join_probes import (
    ProbeError,
    compile_cross_count_sql,
    compile_grain_example_sql,
    compile_join_histogram_sql,
    inspect_join_candidates,
    reduce_join_histogram,
)


def _oracle_diagnostics(left_rows, right_rows):
    lv = [k for k in left_rows if None not in k]
    rv = [k for k in right_rows if None not in k]
    return {
        "ul": sum(k not in rv for k in left_rows),
        "ur": sum(k not in lv for k in right_rows),
        "l_unm_keys": len(set(lv) - set(rv)),
        "r_unm_keys": len(set(rv) - set(lv)),
        "l_null": len(left_rows) - len(lv),
        "r_null": len(right_rows) - len(rv),
        "m2m": sum(lv.count(k) > 1 and rv.count(k) > 1 for k in set(lv) & set(rv)),
    }


def _fixtures():
    rng = Random(918273)
    yield [(1,), (1,), (2,), (None,)], [(1,), (1,), (1,), (3,), (None,)]
    yield [], []
    yield [], [(1,), (None,)]
    yield [(1,), (None,)], []
    yield [(1, 1), (1, None), (1, 2)], [(1, None), (1, 3), (1, 2)]
    yield [(None,)] * 4, [(None,)] * 3
    yield [(1,)] * 12, [(1,)] * 9
    yield [(1,), (2,)], [(3,), (4,)]
    for i in range(18):
        width = 1 + i % 3
        left = [tuple(rng.choice([None, 0, 1, 1, 2, 3]) for _ in range(width)) for _ in range(rng.randrange(0, 40))]
        right = [tuple(rng.choice([None, 0, 1, 1, 2, 3]) for _ in range(width)) for _ in range(rng.randrange(0, 40))]
        yield left, right


def test_join_histogram_exact_parity_sqlite_duckdb_and_diff_key_names():
    rng = Random(441122)
    with closing(sqlite3.connect(":memory:")) as lite, closing(duckdb.connect(":memory:")) as duck:
        for idx, (left, right) in enumerate(_fixtures()):
            width = len((left or right or [(1,)])[0])
            tag = f"z{rng.getrandbits(32):08x}"
            lt, rt = f"{tag}_src", f"{tag}_dst"
            lcols = [f"lk_{rng.getrandbits(20):05x}" for _ in range(width)]
            rcols = [f"rk_{rng.getrandbits(20):05x}" for _ in range(width)]
            pairs = list(zip(lcols, rcols))
            schema = {
                lt: {"kind": "table", "columns": [{"name": c, "type": "INTEGER"} for c in lcols], "foreign_keys": []},
                rt: {"kind": "table", "columns": [{"name": c, "type": "INTEGER"} for c in rcols], "foreign_keys": []},
            }
            hist_sql_lite = compile_join_histogram_sql(lt, rt, pairs, schema, dialect="sqlite")
            hist_sql_duck = compile_join_histogram_sql(lt, rt, pairs, schema, dialect="duckdb")
            hist_sql_pg = compile_join_histogram_sql(lt, rt, pairs, schema, dialect="postgres")
            cross_sql_lite = compile_cross_count_sql(lt, rt, schema, dialect="sqlite")

            ok_l, err_l = verify_inspection_sql(hist_sql_lite, schema, expected_tables=(lt, rt), job_kind="join_profile", dialect="sqlite")
            assert ok_l, err_l
            ok_p, err_p = verify_inspection_sql(
                hist_sql_pg, schema, expected_tables=(lt, rt), job_kind="join_profile", dialect="postgres", target_schema="agent_data",
            )
            assert ok_p, err_p
            ok_c, err_c = verify_inspection_sql(cross_sql_lite, schema, expected_tables=(lt, rt), job_kind="cross_count", dialect="sqlite")
            assert ok_c, err_c

            on_clause = " AND ".join(f'x."{a}" = y."{b}"' for a, b in pairs)
            oracle = _oracle_diagnostics(left, right)

            for engine, db, hsql in (("sqlite", lite, hist_sql_lite), ("duckdb", duck, hist_sql_duck)):
                for tbl, cols, data in ((lt, lcols, left), (rt, rcols, right)):
                    ddl = ", ".join(f'"{c}" INTEGER' for c in cols)
                    db.execute(f'CREATE TABLE "{tbl}" ({ddl})')
                    if data:
                        marks = ", ".join(["?"] * width)
                        db.executemany(f'INSERT INTO "{tbl}" VALUES ({marks})', data)

                rows = db.execute(hsql).fetchall()
                profile = reduce_join_histogram(rows, join_type="left")
                assert profile["status"] == "ok", (engine, idx)
                assert profile["unmatched_rows"]["left"] == oracle["ul"]
                assert profile["unmatched_rows"]["right"] == oracle["ur"]
                assert profile["unmatched_nonnull_keys"]["left"] == oracle["l_unm_keys"]
                assert profile["unmatched_nonnull_keys"]["right"] == oracle["r_unm_keys"]
                assert profile["null_key_rows"]["left"] == oracle["l_null"]
                assert profile["null_key_rows"]["right"] == oracle["r_null"]
                assert profile["many_many_keys"] == oracle["m2m"]

                for jt in ("inner", "left", "right", "full", "cross"):
                    pred = "" if jt == "cross" else f" ON {on_clause}"
                    expected = db.execute(f'SELECT COUNT(*) FROM "{lt}" x {jt.upper()} JOIN "{rt}" y{pred}').fetchone()[0]
                    assert profile["all_join_counts"][jt] == expected, (engine, idx, jt, profile["all_join_counts"][jt], expected)

                # Grounded renderer number check on fixture 0
                if idx == 0:
                    rendered = render_join_profile(profile, left=lt, right=rt, key_pairs=pairs, source_id="mem", engine=engine, compare_all=True)
                    assert "**8 rows**" in rendered.summary_text
                    assert "**2** left rows stay unmatched" in rendered.summary_text
                    assert "1 has a missing/NULL key" in rendered.summary_text
                    assert [r[1] for r in rendered.snapshot_rows] == [6, 8, 8, 10, 20]

            # Cross count arm check
            c_rows = lite.execute(cross_sql_lite).fetchall()
            c_prof = reduce_join_histogram(c_rows, join_type="cross")
            assert c_prof["result_rows"] == len(left) * len(right)


def test_histogram_truncation_returns_unavailable():
    rows = [(0, 100, 100, 0), (1, 100, 100, 0)] + [(2, 1, 1, 1)] * 130
    out = reduce_join_histogram(rows, join_type="inner", max_histogram_rows=128)
    assert out["status"] == "truncated"
    assert out["precision"] == "unavailable"


def test_inspect_join_candidates_declared_vs_hypothesis_vs_mismatch_and_multihop():
    schema = {
        "parent_x": {
            "kind": "table",
            "columns": [{"name": "pid", "type": "INTEGER", "pk": 1}, {"name": "code", "type": "INTEGER"}],
            "foreign_keys": [],
        },
        "child_y": {
            "kind": "table",
            "columns": [{"name": "cid", "type": "INTEGER", "pk": 1}, {"name": "parent_ref", "type": "INTEGER", "not_null": True}, {"name": "code", "type": "TEXT"}],
            "foreign_keys": [{"id": 0, "seq": 0, "from": "parent_ref", "table": "parent_x", "to": "pid"}],
        },
        "grandchild_z": {
            "kind": "table",
            "columns": [{"name": "gid", "type": "INTEGER", "pk": 1}, {"name": "child_ref", "type": "INTEGER"}],
            "foreign_keys": [{"id": 0, "seq": 0, "from": "child_ref", "table": "child_y", "to": "cid"}],
        },
    }
    direct = inspect_join_candidates("child_y", "parent_x", schema)
    declared = [e for e in direct["edges"] if e["basis"] == "declared_fk"]
    assert len(declared) == 1 and declared[0]["pairs"] == [["parent_ref", "pid"]]
    assert any("incompatible types" in c for c in direct["conflicts"])
    rendered = render_join_candidates(direct, source_id="s")
    assert "declared foreign-key relationship" in rendered.summary_text

    hop = inspect_join_candidates("grandchild_z", "parent_x", schema)
    assert hop["multi_hop_paths"]
    assert hop["multi_hop_paths"][0] == ["grandchild_z", "child_y", "parent_x"]


def test_grain_example_and_most_distinct():
    schema = {
        "ev_log": {
            "kind": "table",
            "columns": [{"name": "acct_id", "type": "INTEGER"}, {"name": "ev_ts", "type": "INTEGER"}],
            "foreign_keys": [],
        }
    }
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute('CREATE TABLE "ev_log" ("acct_id" INTEGER, "ev_ts" INTEGER)')
        conn.executemany(
            'INSERT INTO "ev_log" VALUES (?, ?)',
            [(10, 100), (10, 200), (10, 200), (20, 50), (20, 60), (20, 70), (20, 80)],
        )
        ex_sql = compile_grain_example_sql("ev_log", ["acct_id"], "ev_ts", schema, mode="example", dialect="sqlite")
        ok, err = verify_inspection_sql(ex_sql, schema, expected_tables=("ev_log",), job_kind="grain_example")
        assert ok, err
        ex_rows = [list(r) for r in conn.execute(ex_sql).fetchall()]
        r_ex = render_grain_example(table="ev_log", key_cols=["acct_id"], value_col="ev_ts", rows=ex_rows, mode="example", source_id="mem", engine="sqlite")
        assert "100" in r_ex.summary_text and "200" in r_ex.summary_text

        max_sql = compile_grain_example_sql("ev_log", ["acct_id"], "ev_ts", schema, mode="most_distinct", dialect="sqlite")
        ok2, err2 = verify_inspection_sql(max_sql, schema, expected_tables=("ev_log",), job_kind="grain_example")
        assert ok2, err2
        max_rows = [list(r) for r in conn.execute(max_sql).fetchall()]
        r_max = render_grain_example(table="ev_log", key_cols=["acct_id"], value_col="ev_ts", rows=max_rows, mode="most_distinct", source_id="mem", engine="sqlite")
        assert "acct_id=20" in r_max.summary_text
        assert "**4**" in r_max.summary_text
