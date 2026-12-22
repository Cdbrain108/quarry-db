"""Offline design experiment. No user input, project databases, providers or server.

Run from the repository root with python -m docs.examples.check_join_multiplicity.
This exercises relational arithmetic and guard parsing only. It is not an app executor.
"""

from collections import Counter
from contextlib import closing
from random import Random
import sqlite3

import duckdb

from safety.sql_guard import check


def histogram_sql(left, right, cols):
    # Only generated lowercase test identifiers enter this experiment.
    keys = ", ".join(cols)
    valid = " AND ".join(f"{c} IS NOT NULL" for c in cols)
    match = " AND ".join(f"lf.{c} = rf.{c}" for c in cols)
    return f"""
        WITH lf AS (SELECT {keys}, COUNT(*) AS nl FROM {left} GROUP BY {keys}),
             rf AS (SELECT {keys}, COUNT(*) AS nr FROM {right} GROUP BY {keys})
        SELECT 0 AS tag, COALESCE(SUM(nl), 0) AS a,
               COUNT(CASE WHEN {valid} THEN 1 END) AS b,
               COALESCE(SUM(CASE WHEN {valid} THEN 0 ELSE nl END), 0) AS c
        FROM lf
        UNION ALL
        SELECT 1, COALESCE(SUM(nr), 0),
               COUNT(CASE WHEN {valid} THEN 1 END),
               COALESCE(SUM(CASE WHEN {valid} THEN 0 ELSE nr END), 0)
        FROM rf
        UNION ALL
        SELECT 2, lf.nl, rf.nr, COUNT(*)
        FROM lf INNER JOIN rf ON {match}
        GROUP BY lf.nl, rf.nr
    """


def reduce_counts(rows):
    totals = {}
    inner = matched_l = matched_r = shared = many_many = 0
    for tag, a, b, c in rows:
        assert all(isinstance(v, int) and v >= 0 for v in (tag, a, b, c))
        if tag in (0, 1):
            assert tag not in totals
            totals[tag] = (a, b, c)
        else:
            assert tag == 2 and min(a, b, c) > 0
            inner += a * b * c
            matched_l += a * c
            matched_r += b * c
            shared += c
            if a > 1 and b > 1:
                many_many += c
    lrows, lkeys, lnull = totals[0]
    rrows, rkeys, rnull = totals[1]
    ul, ur = lrows - matched_l, rrows - matched_r
    counts = (inner, inner + ul, inner + ur, inner + ul + ur, lrows * rrows)
    diagnostics = (ul, ur, lkeys - shared, rkeys - shared, lnull, rnull, many_many)
    return counts, diagnostics


def independent_diagnostics(left, right):
    # Direct row membership, independent of the SQL frequency calculation.
    lv = [key for key in left if None not in key]
    rv = [key for key in right if None not in key]
    return (
        sum(key not in rv for key in left), sum(key not in lv for key in right),
        len(set(lv) - set(rv)), len(set(rv) - set(lv)),
        len(left) - len(lv), len(right) - len(rv),
        sum(lv.count(key) > 1 and rv.count(key) > 1 for key in set(lv) & set(rv)),
    )


def fixtures():
    rng = Random(80407)
    yield [(1,), (1,), (2,), (None,)], [(1,), (1,), (1,), (3,), (None,)]
    yield [], []
    yield [], [(1,), (None,)]
    yield [(1,), (None,)], []
    yield [(1, 1), (1, None), (1, 2)], [(1, None), (1, 3), (1, 2)]
    yield [(None,)] * 4, [(None,)] * 3
    yield [(1,)] * 90, [(1,)] * 77
    yield [(1,), (2,)], [(3,), (4,)]
    for i in range(24):
        width = 1 + i % 3

        def sample():
            return [tuple(rng.choice([None, 0, 1, 1, 2, 3]) for _ in range(width))
                    for _ in range(rng.randrange(5, 55))]
        yield sample(), sample()


def main():
    rng = Random(2831)
    tests = Counter()
    joins = ("INNER", "LEFT", "RIGHT", "FULL", "CROSS")
    with closing(sqlite3.connect(":memory:")) as lite, closing(duckdb.connect(":memory:")) as duck:
        for i, (left, right) in enumerate(fixtures()):
            width = len((left or right or [(1,)])[0])
            prefix = f"q{rng.getrandbits(40):010x}"
            lt, rt = prefix + "a", prefix + "b"
            cols = [f"k{rng.getrandbits(32):08x}" for _ in range(width)]
            ddl = ", ".join(f"{c} INTEGER" for c in cols)
            match = " AND ".join(f"x.{c} = y.{c}" for c in cols)
            schema = {t: {"kind": "table", "columns": [{"name": c, "type": "INTEGER"}
                      for c in cols]} for t in (lt, rt)}
            sql = histogram_sql(lt, rt, cols)
            for dialect in ("sqlite", "postgres"):
                decision = check([sql], schema, dialect=dialect)
                assert decision.ok and decision.risk == "read", (dialect, decision.error)
                tests[dialect + "_guard"] += 1
            for engine, db in (("sqlite", lite), ("duckdb", duck)):
                for table, rows in ((lt, left), (rt, right)):
                    db.execute(f"CREATE TABLE {table} ({ddl})")
                    if rows:
                        marks = ", ".join(["?"] * width)
                        db.executemany(f"INSERT INTO {table} VALUES ({marks})", rows)
                counts, diagnostics = reduce_counts(db.execute(sql).fetchall())
                assert diagnostics == independent_diagnostics(left, right), (engine, i, diagnostics)
                tests[engine + "_diagnostic_vectors"] += 1
                if i == 0:
                    print(engine, "example", counts, diagnostics)
                for join, count in zip(joins, counts):
                    predicate = "" if join == "CROSS" else " ON " + match
                    direct = f"SELECT COUNT(*) FROM {lt} x {join} JOIN {rt} y{predicate}"
                    expected = db.execute(direct).fetchone()[0]
                    assert expected == count, (engine, i, join, count, expected)
                    tests[engine + "_join_counts"] += 1
    print("SQLite", sqlite3.sqlite_version, "DuckDB", duckdb.__version__, dict(tests))


if __name__ == "__main__":
    main()
