"""Negative safety mutation tests for agent/verification/inspection.py."""

from __future__ import annotations

import pytest

from agent.verification.inspection import verify_inspection_sql
from db.join_probes import ProbeError, compile_join_histogram_sql

SCHEMA = {
    "tbl_a": {"kind": "table", "columns": [{"name": "k", "type": "INTEGER"}], "foreign_keys": []},
    "tbl_b": {"kind": "table", "columns": [{"name": "k", "type": "INTEGER"}], "foreign_keys": []},
    "secret_tbl": {"kind": "table", "columns": [{"name": "k", "type": "INTEGER"}], "foreign_keys": []},
}


def test_rejects_unauthorized_table_and_mutations():
    bad_tbl = (
        "WITH lf AS (SELECT k, COUNT(*) AS nl FROM tbl_a GROUP BY k), "
        "rf AS (SELECT k, COUNT(*) AS nr FROM secret_tbl GROUP BY k) "
        "SELECT 0, SUM(nl), COUNT(*), 0 FROM lf "
        "UNION ALL SELECT 1, SUM(nr), COUNT(*), 0 FROM rf "
        "UNION ALL SELECT 2, lf.nl, rf.nr, COUNT(*) FROM lf INNER JOIN rf ON lf.k = rf.k GROUP BY lf.nl, rf.nr"
    )
    ok, err = verify_inspection_sql(bad_tbl, SCHEMA, expected_tables=("tbl_a", "tbl_b"), job_kind="join_profile")
    assert not ok and "unauthorized" in err.lower()

    ok_del, _ = verify_inspection_sql("DELETE FROM tbl_a", SCHEMA, expected_tables=("tbl_a",), job_kind="grain_example")
    assert not ok_del

    ok_union, err_u = verify_inspection_sql(
        "SELECT 0, 1, 1, 0 FROM tbl_a UNION SELECT 1, 1, 1, 0 FROM tbl_b UNION SELECT 2, 1, 1, 1 FROM tbl_a JOIN tbl_b ON tbl_a.k = tbl_b.k",
        SCHEMA,
        expected_tables=("tbl_a", "tbl_b"),
        job_kind="join_profile",
    )
    assert not ok_union and "UNION ALL" in err_u

    ok_nolim, err_l = verify_inspection_sql(
        "SELECT k FROM tbl_a",
        SCHEMA,
        expected_tables=("tbl_a",),
        job_kind="grain_example",
    )
    assert not ok_nolim and "LIMIT" in err_l


def test_rejects_incompatible_join_key_types_before_sql():
    bad_schema = {
        "tbl_a": {"kind": "table", "columns": [{"name": "k", "type": "INTEGER"}], "foreign_keys": []},
        "tbl_b": {"kind": "table", "columns": [{"name": "k", "type": "TEXT"}], "foreign_keys": []},
    }
    with pytest.raises(ProbeError, match="Incompatible"):
        compile_join_histogram_sql("tbl_a", "tbl_b", [("k", "k")], bad_schema)
