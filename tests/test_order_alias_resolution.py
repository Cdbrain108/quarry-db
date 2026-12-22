"""Regression tests for SQL table-alias resolution in verify_sql_order_sequence."""
from agent.contracts.bindings import verify_sql_order_sequence


def test_order_by_alias_resolves_to_physical_table_in_count_expr():
    measures = [
        {"name": "work_count", "aggregate": "COUNT", "table": "author_works", "column": "work_id"}
    ]
    sql_alias = """
    SELECT a.id, a.name, COUNT(aw.work_id) AS work_count
    FROM authors a
    JOIN author_works aw ON a.id = aw.author_id
    GROUP BY a.id, a.name
    ORDER BY work_count DESC
    LIMIT 1
    """
    sql_expr = """
    SELECT a.id, a.name, COUNT(aw.work_id) AS work_count
    FROM authors a
    JOIN author_works aw ON a.id = aw.author_id
    GROUP BY a.id, a.name
    ORDER BY COUNT(aw.work_id) DESC
    LIMIT 1
    """
    assert verify_sql_order_sequence(["work_count DESC"], sql_alias, measures=measures) == []
    assert verify_sql_order_sequence(["work_count DESC"], sql_expr, measures=measures) == []


def test_order_by_rejects_wrong_physical_table_even_with_alias():
    measures = [
        {"name": "work_count", "aggregate": "COUNT", "table": "author_works", "column": "work_id"}
    ]
    sql_wrong = """
    SELECT a.id, COUNT(rw.work_id) AS work_count
    FROM authors a
    JOIN reviewer_works rw ON a.id = rw.author_id
    GROUP BY a.id
    ORDER BY work_count DESC
    LIMIT 1
    """
    errs = verify_sql_order_sequence(["work_count DESC"], sql_wrong, measures=measures)
    assert errs and "drifted" in errs[0]


def test_order_by_rejects_count_vs_count_distinct_with_alias():
    measures = [
        {"name": "work_count", "aggregate": "COUNT_DISTINCT", "table": "author_works", "column": "work_id"}
    ]
    sql_nondist = """
    SELECT a.id, COUNT(aw.work_id) AS work_count
    FROM authors a
    JOIN author_works aw ON a.id = aw.author_id
    GROUP BY a.id
    ORDER BY work_count DESC
    LIMIT 1
    """
    errs = verify_sql_order_sequence(["work_count DESC"], sql_nondist, measures=measures)
    assert errs and "drifted" in errs[0]


def test_order_by_preserves_distinct_self_join_alias_roles():
    sql_self = """
    SELECT e1.id, e2.score
    FROM events e1
    JOIN events e2 ON e1.next_id = e2.id
    ORDER BY e2.score DESC
    """
    assert verify_sql_order_sequence(["e2.score DESC"], sql_self) == []
    errs = verify_sql_order_sequence(["e1.score DESC"], sql_self)
    assert errs and "drifted" in errs[0]


def test_order_by_physical_table_still_rejects_direction_flip():
    measures = [
        {"name": "work_count", "aggregate": "COUNT", "table": "author_works", "column": "work_id"}
    ]
    sql_asc = """
    SELECT a.id, COUNT(aw.work_id) AS work_count
    FROM authors a
    JOIN author_works aw ON a.id = aw.author_id
    GROUP BY a.id
    ORDER BY work_count ASC
    LIMIT 1
    """
    errs = verify_sql_order_sequence(["work_count DESC"], sql_asc, measures=measures)
    assert errs and "direction" in errs[0]
