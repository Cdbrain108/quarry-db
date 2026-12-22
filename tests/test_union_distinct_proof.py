"""Algebraic regression tests for UNION/INTERSECT/EXCEPT distinctness proofs."""

from __future__ import annotations

import pytest
import sqlglot
from sqlglot.optimizer.scope import build_scope

from agent.sql_constraints import _set_op_guarantees_distinct, check_read_requirements


def _root_scope(sql: str):
    tree = sqlglot.parse_one(sql, read="sqlite")
    return build_scope(tree)


@pytest.mark.parametrize(
    "sql, expected",
    [
        # Positive: provably distinct via deduplicating set operations
        ("SELECT item_code FROM (SELECT item_code FROM tbl_a UNION SELECT item_code FROM tbl_b UNION SELECT item_code FROM tbl_c) AS u ORDER BY item_code ASC", True),
        ("SELECT item_code FROM tbl_a UNION SELECT item_code FROM tbl_b", True),
        ("SELECT item_code FROM tbl_a INTERSECT SELECT item_code FROM tbl_b", True),
        ("SELECT item_code FROM tbl_a EXCEPT SELECT item_code FROM tbl_b", True),
        ("WITH u AS (SELECT item_code FROM tbl_a UNION SELECT item_code FROM tbl_b) SELECT item_code FROM u ORDER BY item_code", True),
        ("SELECT * FROM (SELECT k1, k2 FROM tbl_a UNION SELECT k1, k2 FROM tbl_b) AS u", True),
        ("SELECT k1, k2 FROM (SELECT k1, k2 FROM tbl_a UNION SELECT k1, k2 FROM tbl_b) AS u", True),
        # Negative: NOT provably distinct
        ("SELECT item_code FROM (SELECT item_code FROM tbl_a UNION ALL SELECT item_code FROM tbl_b) AS u", False),
        ("(SELECT item_code FROM tbl_a UNION SELECT item_code FROM tbl_b) UNION ALL SELECT item_code FROM tbl_c", False),
        ("SELECT k1 FROM (SELECT k1, k2 FROM tbl_a UNION SELECT k1, k2 FROM tbl_b) AS u", False),
        ("SELECT UPPER(item_code) FROM (SELECT item_code FROM tbl_a UNION SELECT item_code FROM tbl_b) AS u", False),
        ("SELECT u.item_code FROM (SELECT item_code FROM tbl_a UNION SELECT item_code FROM tbl_b) AS u JOIN tbl_c c ON c.item_code = u.item_code", False),
    ],
)
def test_set_op_guarantees_distinct_algebra(sql: str, expected: bool):
    root = _root_scope(sql)
    assert root is not None
    assert _set_op_guarantees_distinct(root) is expected


def test_check_read_requirements_accepts_subquery_union_and_rejects_union_all():
    schema = {
        "tbl_alpha": {"kind": "table", "columns": [{"name": "entity_key", "type": "INTEGER", "pk": 1}], "foreign_keys": []},
        "tbl_beta": {"kind": "table", "columns": [{"name": "entity_key", "type": "INTEGER", "pk": 0}], "foreign_keys": []},
        "tbl_gamma": {"kind": "table", "columns": [{"name": "entity_key", "type": "INTEGER", "pk": 0}], "foreign_keys": []},
    }
    state = {"user_request": "Combine unique entity_key values from all tables", "backend": "sqlite"}
    step = {"description": "Combine unique entity_key values", "result_distinct": "distinct"}

    distinct_sql = (
        "SELECT entity_key FROM ("
        "SELECT entity_key FROM tbl_alpha "
        "UNION SELECT entity_key FROM tbl_beta "
        "UNION SELECT entity_key FROM tbl_gamma"
        ") AS all_keys ORDER BY entity_key ASC"
    )
    tree_ok = sqlglot.parse_one(distinct_sql, read="sqlite")
    scopes_ok = [build_scope(tree_ok)]
    err_ok = check_read_requirements(scopes_ok, schema, state, step, None, set())
    assert err_ok is None or "SELECT DISTINCT in the final result" not in err_ok

    union_all_sql = (
        "SELECT entity_key FROM ("
        "SELECT entity_key FROM tbl_alpha "
        "UNION ALL SELECT entity_key FROM tbl_beta"
        ") AS all_keys ORDER BY entity_key ASC"
    )
    tree_bad = sqlglot.parse_one(union_all_sql, read="sqlite")
    scopes_bad = [build_scope(tree_bad)]
    err_bad = check_read_requirements(scopes_bad, schema, state, step, None, set())
    assert err_bad == "Return each requested value once with SELECT DISTINCT in the final result."
