"""Hard multi-turn organizational test suite for Quarry DB (live API).

Each case is a realistic management conversation spread over several turns:
quarterly business reviews, supplier risk scorecards, content acquisition,
audience retention, trading reviews, studio slate reviews, industrial ops,
grants finance, field-service operations and a school register (PostgreSQL).
Every turn is graded against an independent reference query computed directly
from the source data (SQLite for most databases, the DuckDB OLAP mirror for
MovieLens aggregates, PostgreSQL itself for the Supabase case).

SQLite cases reuse evals.hard_query_accuracy.run_case grading verbatim.
The PostgreSQL case uses a flexible grader because its result grid may be
exposed under either ``result_sets`` or ``result``.
"""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

import config
from evals.hard_query_accuracy import (
    EXTENDED_PRICE,
    MONEY,
    MOVIE_ID,
    NATION,
    ORDER_VALUE,
    RATINGS,
    STARS,
    TITLE,
    Case,
    Field,
    Question,
    _api,
    _matches_grid,
    _report_turn,
    _turn,
    grade_current_turn,
    run_case,
)

MOVIES = "movielens_32m"
TRADE = "tpch_sf1"
RETAIL = "retail_demo"
STUDIO = "mstep_db"
KILN = "kiln_ops"
GRANTS = "grant_ledger"
FIELD_SERVICE = "field_service"
TARGET = "supabase:agent_data"

YEAR_FIELD = Field(r"(?:rated_|rating_|calendar_|ship_)?year|yyyy")
USER_COUNT = Field(r"(?:distinct|unique)_users?(?:_count)?|users?_count|total_users|count_(?:\w+_)?user_?id|count")
NAME_CUSTOMER = Field(r"c_name|customer_name|name")
NAME_SUPPLIER = Field(r"s_name|supplier_name|name")

# ---------------------------------------------------------------- TPC-H ---
TPCH_Q1 = (
    "SELECT n.n_name, SUM(o.o_totalprice) FROM orders o "
    "JOIN customer c ON c.c_custkey = o.o_custkey JOIN nation n ON n.n_nationkey = c.c_nationkey "
    "WHERE o.o_orderdate >= '1995-01-01' AND o.o_orderdate < '1996-01-01' "
    "GROUP BY n.n_name ORDER BY 2 DESC, n.n_name"
)
TPCH_TOP_NATION_1995 = (
    "SELECT n.n_nationkey FROM orders o JOIN customer c ON c.c_custkey = o.o_custkey "
    "JOIN nation n ON n.n_nationkey = c.c_nationkey "
    "WHERE o.o_orderdate >= '1995-01-01' AND o.o_orderdate < '1996-01-01' "
    "GROUP BY n.n_nationkey ORDER BY SUM(o.o_totalprice) DESC, n.n_name LIMIT 1"
)
SUPPLIER_NATION_TOTALS = (
    "WITH totals AS MATERIALIZED (SELECT l_suppkey, SUM(l_extendedprice) AS amount "
    "FROM lineitem NOT INDEXED GROUP BY l_suppkey), "
    "nation_totals AS (SELECT n.n_nationkey, n.n_name, SUM(totals.amount) AS total "
    "FROM totals JOIN supplier s ON s.s_suppkey = totals.l_suppkey "
    "JOIN nation n ON n.n_nationkey = s.s_nationkey GROUP BY n.n_nationkey, n.n_name) "
)
SUPPLIER_TOP_NATION_ABOVE_AVG = (
    SUPPLIER_NATION_TOTALS
    + "SELECT n_nationkey FROM nation_totals "
    "WHERE total > (SELECT AVG(total) FROM nation_totals) ORDER BY total DESC, n_name LIMIT 1"
)

TPCH_CASES = (
    Case("ORG-T1", TRADE, (
        Question(
            "Quarterly business review prep. Show total order value (sum of o_totalprice) by "
            "customer nation for orders placed in 1995. Columns: nation name and total. "
            "Order by total descending.",
            TPCH_Q1, (NATION, ORDER_VALUE),
        ),
        Question(
            "Now keep only the top 5 nations from that result. Same two columns, same descending order.",
            "SELECT n.n_name, SUM(o.o_totalprice) AS tot FROM orders o "
            "JOIN customer c ON c.c_custkey = o.o_custkey JOIN nation n ON n.n_nationkey = c.c_nationkey "
            "WHERE o.o_orderdate >= '1995-01-01' AND o.o_orderdate < '1996-01-01' "
            "GROUP BY n.n_nationkey, n.n_name ORDER BY tot DESC, n.n_name LIMIT 5",
            (NATION, ORDER_VALUE),
        ),
        Question(
            "Drill into the number one nation from that list: its top 3 customers by 1995 order "
            "value. Show customer name and total, highest first.",
            "WITH totals AS MATERIALIZED (SELECT o.o_custkey, SUM(o.o_totalprice) AS amount "
            "FROM orders o JOIN customer c ON c.c_custkey = o.o_custkey "
            f"WHERE c.c_nationkey IN ({TPCH_TOP_NATION_1995}) "
            "AND o.o_orderdate >= '1995-01-01' AND o.o_orderdate < '1996-01-01' GROUP BY o.o_custkey) "
            "SELECT c.c_name, totals.amount FROM totals JOIN customer c ON c.c_custkey = totals.o_custkey "
            "ORDER BY totals.amount DESC, c.c_custkey LIMIT 3",
            (NAME_CUSTOMER, ORDER_VALUE),
        ),
        Question(
            "For that same number one nation, compare 1995 vs 1994 order value: show nation name, "
            "the 1995 total, and the 1994 total. Just that one nation.",
            "SELECT n.n_name, "
            "SUM(CASE WHEN o.o_orderdate >= '1995-01-01' AND o.o_orderdate < '1996-01-01' THEN o.o_totalprice ELSE 0 END), "
            "SUM(CASE WHEN o.o_orderdate >= '1994-01-01' AND o.o_orderdate < '1995-01-01' THEN o.o_totalprice ELSE 0 END) "
            "FROM orders o JOIN customer c ON c.c_custkey = o.o_custkey "
            "JOIN nation n ON n.n_nationkey = c.c_nationkey "
            f"WHERE n.n_nationkey IN ({TPCH_TOP_NATION_1995}) GROUP BY n.n_name",
            (NATION,
             Field(r"[a-z0-9_]*1995[a-z0-9_]*", tolerance=MONEY),
             Field(r"[a-z0-9_]*1994[a-z0-9_]*", tolerance=MONEY)),
        ),
    )),
    Case("ORG-T2", TRADE, (
        Question(
            "Supplier scorecard: total shipped extended price (sum of l_extendedprice) grouped by "
            "supplier nation name, descending by total. Columns: nation name, total.",
            SUPPLIER_NATION_TOTALS
            + "SELECT n_name, total FROM nation_totals ORDER BY total DESC, n_name",
            (NATION, EXTENDED_PRICE),
        ),
        Question(
            "Keep only nations whose total is strictly above the average nation's total "
            "(the average computed across those nation totals). Same columns and order.",
            SUPPLIER_NATION_TOTALS
            + "SELECT n_name, total FROM nation_totals "
            "WHERE total > (SELECT AVG(total) FROM nation_totals) ORDER BY total DESC, n_name",
            (NATION, EXTENDED_PRICE),
        ),
        Question(
            "For the top nation in that filtered list, show its top 2 suppliers by shipped "
            "extended price: supplier name and total, descending.",
            "WITH totals AS MATERIALIZED (SELECT l_suppkey, SUM(l_extendedprice) AS amount "
            "FROM lineitem NOT INDEXED GROUP BY l_suppkey), "
            f"top_nation AS ({SUPPLIER_TOP_NATION_ABOVE_AVG}) "
            "SELECT s.s_name, totals.amount FROM totals JOIN supplier s ON s.s_suppkey = totals.l_suppkey "
            "WHERE s.s_nationkey IN (SELECT * FROM top_nation) "
            "ORDER BY totals.amount DESC, s.s_suppkey LIMIT 2",
            (NAME_SUPPLIER, EXTENDED_PRICE),
        ),
        Question(
            "For that same top nation, show total shipped extended price by ship year "
            "(from l_shipdate). Columns: year, total. Ascending year.",
            "WITH totals AS MATERIALIZED (SELECT l_suppkey, SUM(l_extendedprice) AS amount "
            "FROM lineitem NOT INDEXED GROUP BY l_suppkey), "
            f"top_nation AS ({SUPPLIER_TOP_NATION_ABOVE_AVG}) "
            "SELECT CAST(SUBSTR(l.l_shipdate, 1, 4) AS INTEGER), SUM(l.l_extendedprice) "
            "FROM lineitem l JOIN supplier s ON s.s_suppkey = l.l_suppkey "
            "WHERE s.s_nationkey IN (SELECT * FROM top_nation) "
            "GROUP BY 1 ORDER BY 1",
            (YEAR_FIELD, EXTENDED_PRICE),
        ),
    )),
)

# ------------------------------------------------------------- MovieLens ---
MOVIES_TOP5 = (
    "WITH s AS MATERIALIZED (SELECT movieId, COUNT(*) AS n, AVG(rating) AS a FROM ratings "
    "GROUP BY movieId HAVING COUNT(*) >= 1000), "
    "top5 AS (SELECT m.movieId, m.title, s.a, s.n FROM s JOIN movies m USING (movieId)) "
)
USER_YEARS = (
    "WITH uy AS MATERIALIZED (SELECT DISTINCT userId, "
    "CAST(SUBSTR(CAST(rated_on AS VARCHAR), 1, 4) AS INTEGER) AS y FROM ratings) "
)

MOVIE_CASES = (
    Case("ORG-M1", MOVIES, (
        Question(
            "Content acquisition review: among movies with at least 1000 ratings, show the top 5 "
            "by average rating. Columns: movie title, average rating. Highest average first.",
            MOVIES_TOP5 + "SELECT title, a FROM top5 ORDER BY a DESC, movieId LIMIT 5",
            (TITLE, STARS),
        ),
        Question(
            "For just those five movies, add each one's total rating count. Columns: movie title, "
            "average rating, rating count. Same order.",
            MOVIES_TOP5 + "SELECT title, a, n FROM top5 ORDER BY a DESC, movieId LIMIT 5",
            (TITLE, STARS, RATINGS),
        ),
        Question(
            "Which genres do those five movies belong to? One row per genre showing how many "
            "ratings those five movies received in total for that genre (a movie belonging to "
            "several genres counts its ratings toward each of them). Columns: genre, rating "
            "count. Alphabetical by genre.",
            MOVIES_TOP5
            + "SELECT mg.genre, COUNT(*) FROM top5 t JOIN movie_genres mg ON mg.movieId = t.movieId "
            "JOIN ratings r ON r.movieId = t.movieId GROUP BY mg.genre ORDER BY mg.genre",
            (Field(r"genre"),
             Field(r"(?:\w+_)?(?:rating_count|count|n_ratings|num_ratings|number_of_ratings|ratings)")),
        ),
        Question(
            "Audience size: how many distinct users rated at least one of those five movies? "
            "One number, one row.",
            MOVIES_TOP5 + "SELECT COUNT(DISTINCT userId) FROM ratings "
            "WHERE movieId IN (SELECT movieId FROM top5)",
            (USER_COUNT,),
        ),
    )),
    Case("ORG-M2", MOVIES, (
        Question(
            "Engagement health: for every year from 1995 to 2023, show the number of distinct "
            "users who rated anything that year (use rated_on). Columns: year, distinct users. "
            "Ascending year.",
            USER_YEARS + "SELECT y, COUNT(userId) FROM uy GROUP BY y ORDER BY y",
            (YEAR_FIELD, USER_COUNT),
        ),
        Question(
            "Which year had the most distinct active users? Show year and that count. One row.",
            USER_YEARS + "SELECT y, COUNT(userId) AS u FROM uy GROUP BY y ORDER BY u DESC, y LIMIT 1",
            (YEAR_FIELD, USER_COUNT),
        ),
        Question(
            "Retention: for each year, how many of that year's distinct users also rated "
            "something in the following year? Columns: year, retained users. Ascending year; "
            "exclude the final year (2023) since it has no following year in the data.",
            USER_YEARS
            + "SELECT a.y, COUNT(DISTINCT a.userId) FROM uy a JOIN uy b "
            "ON b.userId = a.userId AND b.y = a.y + 1 GROUP BY a.y ORDER BY a.y",
            (YEAR_FIELD,
             Field(r"(?:\w+_)?(?:retained|returning|kept)(?:_\w+)?|(?:distinct|unique)_users?(?:_count)?|users?_count|count(?:_\w+)?")),
        ),
    )),
)

# ---------------------------------------------------------------- Retail ---
RETAIL_APRIL = "o.ordered_on >= '2026-04-01' AND o.ordered_on < '2026-05-01'"
RETAIL_MAY = "o.ordered_on >= '2026-05-01' AND o.ordered_on < '2026-06-01'"
APRIL_REVENUE = f"SUM(o.quantity * p.price) FROM orders o JOIN products p ON p.id = o.product_id WHERE {RETAIL_APRIL}"

RETAIL_CASES = (
    Case("ORG-R1", RETAIL, (
        Question(
            "April trading review. For each product category show April 2026 revenue, May 2026 "
            "revenue, and April units sold (total quantity). Revenue means quantity times price. "
            "Columns: category, april_revenue, may_revenue, april_units. Order by april_revenue "
            "descending.",
            "SELECT p.category, "
            f"SUM(CASE WHEN {RETAIL_APRIL} THEN o.quantity * p.price ELSE 0.0 END), "
            f"SUM(CASE WHEN {RETAIL_MAY} THEN o.quantity * p.price ELSE 0.0 END), "
            f"SUM(CASE WHEN {RETAIL_APRIL} THEN o.quantity ELSE 0 END) "
            "FROM orders o JOIN products p ON p.id = o.product_id GROUP BY p.category "
            "ORDER BY 2 DESC, p.category",
            (Field(r"category"),
             Field(r".*april.*(?:revenue|sales).*|(?:revenue|sales).*april.*", tolerance=MONEY),
             Field(r".*may.*(?:revenue|sales).*|(?:revenue|sales).*may.*", tolerance=MONEY),
             Field(r".*(?:april.*units.*|units.*april.*)")),
        ),
        Question(
            "Which category's revenue grew the most from April to May in absolute dollars "
            "(May revenue minus April revenue)? Show category and growth. One row.",
            "SELECT category, growth FROM ("
            "SELECT p.category AS category, "
            f"SUM(CASE WHEN {RETAIL_MAY} THEN o.quantity * p.price ELSE 0.0 END) "
            f"- SUM(CASE WHEN {RETAIL_APRIL} THEN o.quantity * p.price ELSE 0.0 END) AS growth "
            "FROM orders o JOIN products p ON p.id = o.product_id GROUP BY p.category) "
            "ORDER BY growth DESC, category LIMIT 1",
            (Field(r"category"),
             Field(r".*(?:growth|change|delta|diff|increase).*", tolerance=MONEY)),
        ),
        Question(
            "Customer concentration: which customer generated the most revenue in April 2026? "
            "Show customer name and their April revenue only.",
            "SELECT c.name, SUM(o.quantity * p.price) FROM orders o "
            "JOIN products p ON p.id = o.product_id JOIN customers c ON c.id = o.customer_id "
            f"WHERE {RETAIL_APRIL} GROUP BY c.id, c.name ORDER BY 2 DESC, c.id LIMIT 1",
            (Field(r"name|customer_name"), Field(r"(?:total_)?revenue(?:_\w+)?|(?:total_)?spent|amount", tolerance=MONEY)),
        ),
        Question(
            "What percentage of total April revenue did that customer represent? Round to one "
            "decimal place. One number, one row.",
            "SELECT ROUND(100.0 * (SELECT SUM(o.quantity * p.price) FROM orders o "
            "JOIN products p ON p.id = o.product_id JOIN customers c ON c.id = o.customer_id "
            f"WHERE {RETAIL_APRIL} GROUP BY c.id ORDER BY 1 DESC LIMIT 1) / "
            f"(SELECT SUM(o.quantity * p.price) FROM orders o JOIN products p ON p.id = o.product_id WHERE {RETAIL_APRIL}), 1)",
            (Field(r"(?:pct|percent|percentage)(?:_\w+)?|\w+_(?:pct|percent|percentage)", tolerance=1e-6),),
        ),
    )),
)

# ---------------------------------------------------------------- Studio ---
STUDIO_CASES = (
    Case("ORG-S1", STUDIO, (
        Question(
            "Studio slate review: for every actor show first_name, last_name, and the number of "
            "roles they have played (include actors with zero roles). Order by last_name, "
            "then first_name.",
            "SELECT a.first_name, a.last_name, COUNT(r.role) FROM actors a "
            "LEFT JOIN roles r ON r.actor_id = a.id GROUP BY a.id, a.first_name, a.last_name "
            "ORDER BY a.last_name, a.first_name",
            (Field(r"first_?name"), Field(r"last_?name"),
             Field(r"(?:roles?_count|number_of_roles|num_roles|role_count|count(?:_\w+)?|total_roles)")),
        ),
        Question(
            "Which actors have played a Lead role in a Drama movie? Show first_name and "
            "last_name only, ordered by last_name then first_name.",
            "SELECT DISTINCT a.first_name, a.last_name FROM actors a "
            "JOIN roles r ON r.actor_id = a.id JOIN movies_genres g ON g.movie_id = r.movie_id "
            "WHERE r.role = 'Lead' AND g.genre = 'Drama' ORDER BY a.last_name, a.first_name",
            (Field(r"first_?name"), Field(r"last_?name")),
        ),
        Question(
            "For each genre, show the average rankscore of its movies. Columns: genre, average "
            "rankscore. Alphabetical by genre.",
            "SELECT g.genre, AVG(m.rankscore) FROM movies_genres g "
            "JOIN movies m ON m.id = g.movie_id GROUP BY g.genre ORDER BY g.genre",
            (Field(r"genre"),
             Field(r"(?:avg|average)(?:_\w+)?(?:rank_?score)?", tolerance=1e-8)),
        ),
    )),
)

# ------------------------------------------------------- Generated orgs ----
OK_COUNT = ("(SELECT COUNT(*) FROM firings f WHERE f.kiln_id = k.id AND f.state = 'ok')")
KILN_CASES = (
    Case("ORG-K1", KILN, (
        Question(
            "Kiln operations review: for every kiln, including those with zero ok firings, show "
            "kiln name and the number of firings with state = 'ok'. Sort by kiln name ascending.",
            f"SELECT k.name, {OK_COUNT} FROM kilns k ORDER BY k.name",
            (Field(r"(?:kiln_)?name"),
             Field(r"(?:ok|successful)_firings?(?:_count)?|firings?(?:_ok|_count|_successful)?|count(?:_\w+)?")),
        ),
        Question(
            "Now keep only kilns whose ok-firing count is strictly greater than the average "
            "ok-firing count across all kilns (kilns with zero ok firings included in that "
            "average). Same columns and order.",
            f"WITH per AS (SELECT k.name AS name, {OK_COUNT} AS n FROM kilns k) "
            "SELECT name, n FROM per WHERE n > (SELECT AVG(n) FROM per) ORDER BY name",
            (Field(r"(?:kiln_)?name"),
             Field(r"(?:ok|successful)_firings?(?:_count)?|firings?(?:_ok|_count|_successful)?|count(?:_\w+)?")),
        ),
        Question(
            "For the kiln with the most ok firings (if tied, the alphabetically first name), "
            "show its name and its total fuel_wh across ok firings only.",
            f"WITH per AS (SELECT k.id AS id, k.name AS name, {OK_COUNT} AS n FROM kilns k), "
            "topk AS (SELECT id FROM per ORDER BY n DESC, name LIMIT 1) "
            "SELECT k.name, COALESCE((SELECT SUM(f.fuel_wh) FROM firings f "
            "WHERE f.kiln_id = k.id AND f.state = 'ok'), 0) FROM kilns k "
            "WHERE k.id IN (SELECT * FROM topk)",
            (Field(r"(?:kiln_)?name"),
             Field(r"(?:total|sum)(?:_\w+)?fuel(?:_wh)?|fuel_wh")),
        ),
    )),
)

GRANT_CASES = (
    Case("ORG-G1", GRANTS, (
        Question(
            "Grants finance review: for every program show program name, allocated_cents, and "
            "total posted expense cents (expenses with state = 'posted'; zero if a program has "
            "none). Sort by program name.",
            "SELECT p.name, p.allocated_cents, "
            "COALESCE((SELECT SUM(e.amount_cents) FROM expenses e "
            "WHERE e.program_id = p.id AND e.state = 'posted'), 0.0) "
            "FROM programs p ORDER BY p.name",
            (Field(r"(?:program_)?name"),
             Field(r"allocated(?:_cents)?"),
             Field(r"(?:total|sum)(?:_\w+)?(?:posted)?(?:expense)?(?:_cents)?|posted(?:_\w+)?(?:total|cents)?")),
        ),
        Question(
            "Which programs overspent their allocation (total posted greater than allocated)? "
            "Show program name and overspent_cents (posted minus allocated), largest overspend "
            "first.",
            "SELECT name, overspent FROM (SELECT p.name AS name, "
            "(SELECT COALESCE(SUM(e.amount_cents), 0) FROM expenses e "
            "WHERE e.program_id = p.id AND e.state = 'posted') - p.allocated_cents AS overspent "
            "FROM programs p) WHERE overspent > 0 ORDER BY overspent DESC, name",
            (Field(r"(?:program_)?name"),
             Field(r"(?:amount_)?overspent(?:_cents)?|(?:overage|over_budget)_cents")),
        ),
        Question(
            "For the program with the largest overspend, show its name, its number of posted "
            "expenses, and the average of their amount_cents.",
            "WITH overs AS (SELECT p.id AS id, p.name AS name, "
            "(SELECT COALESCE(SUM(e.amount_cents), 0) FROM expenses e "
            "WHERE e.program_id = p.id AND e.state = 'posted') - p.allocated_cents AS overspent "
            "FROM programs p), top1 AS (SELECT id FROM overs WHERE overspent > 0 "
            "ORDER BY overspent DESC, name LIMIT 1) "
            "SELECT p.name, COUNT(e.id), AVG(e.amount_cents) FROM programs p "
            "LEFT JOIN expenses e ON e.program_id = p.id AND e.state = 'posted' "
            "WHERE p.id IN (SELECT * FROM top1) GROUP BY p.id, p.name",
            (Field(r"(?:program_)?name"),
             Field(r"(?:posted_)?(?:expenses?|count)(?:_\w+)?|count(?:_\w+)?|num(?:ber)?_of_(?:posted_)?expenses"),
             Field(r"(?:avg|average)(?:_\w+)?(?:amount_)?cents|avg_cents", tolerance=1e-8)),
        ),
    )),
)

JOB_COUNT = ("(SELECT COUNT(*) FROM visits v WHERE v.job_id = j.job_id)")
CLEARED_TOTAL = ("COALESCE((SELECT SUM(c.amount_cents) FROM charges c "
                 "WHERE c.job_id = j.job_id AND c.status = 'cleared'), 0)")
FIELD_CASES = (
    Case("ORG-F1", FIELD_SERVICE, (
        Question(
            "Field service review: for every job show only job_id, the number of visits, and "
            "the total amount_cents of its charges with status = 'cleared' (zero if none). "
            "Sort by job_id ascending.",
            f"SELECT j.job_id, {JOB_COUNT}, {CLEARED_TOTAL} FROM jobs j ORDER BY j.job_id",
            (Field(r"job_?id"),
             Field(r"(?:job_)?(?:visits?|visits?_count|count|num_visits|number_of_visits|total_visits)"),
             Field(r"(?:total|sum)(?:_(?:cleared_|charge_)*\w+)?|(?:cleared_)?charge_(?:total(?:_cents)?|cents)")),
        ),
        Question(
            "Now only completed jobs (state = 'completed'). Same columns and order.",
            f"SELECT j.job_id, {JOB_COUNT}, {CLEARED_TOTAL} FROM jobs j "
            "WHERE j.state = 'completed' ORDER BY j.job_id",
            (Field(r"job_?id"),
             Field(r"(?:job_)?(?:visits?|visits?_count|count|num_visits|number_of_visits|total_visits)"),
             Field(r"(?:total|sum)(?:_(?:cleared_|charge_)*\w+)?|(?:cleared_)?charge_(?:total(?:_cents)?|cents)")),
        ),
        Question(
            "For the completed job with the highest total cleared charges (ties go to the "
            "lowest job_id), show job_id and that total. One row.",
            "WITH amounts AS (SELECT job_id, SUM(amount_cents) AS total FROM charges "
            "WHERE status = 'cleared' GROUP BY job_id) "
            "SELECT j.job_id, a.total FROM jobs j JOIN amounts a USING (job_id) "
            "WHERE j.state = 'completed' ORDER BY a.total DESC, j.job_id LIMIT 1",
            (Field(r"job_?id"),
             Field(r"(?:total|sum)(?:_(?:cleared_|charge_)*\w+)?|(?:cleared_)?charge_(?:total(?:_cents)?|cents)")),
        ),
    )),
)

MAIN_SQLITE_CASES = TPCH_CASES + RETAIL_CASES + STUDIO_CASES
MAIN_DUCKDB_CASES = MOVIE_CASES
GEN_CASES = KILN_CASES + GRANT_CASES + FIELD_CASES

# ------------------------------------------------------------ PostgreSQL ---
POSTGRES_CASES = (
    Case("ORG-P1", TARGET, (
        Question(
            "School register: show student counts by age for every age present. Columns: age, "
            "student_count. Ascending age.",
            "SELECT age, COUNT(*) FROM agent_data.school GROUP BY age ORDER BY age",
            (Field(r"age"),
             Field(r"(?:number_of|num|total)_(?:students?|pupils?)|(?:students?|pupils?)_count|count(?:_\w+)?|student_count")),
        ),
        Question(
            "Which age group is the largest? Show age and student_count. One row.",
            "SELECT age, COUNT(*) AS c FROM agent_data.school GROUP BY age ORDER BY c DESC, age LIMIT 1",
            (Field(r"age"),
             Field(r"(?:number_of|num|total)_(?:students?|pupils?)|(?:students?|pupils?)_count|count(?:_\w+)?|student_count")),
        ),
        Question(
            "List the names of the students in that largest age group, alphabetical by name.",
            "SELECT name FROM agent_data.school WHERE age IN "
            "(SELECT age FROM agent_data.school GROUP BY age ORDER BY COUNT(*) DESC, age LIMIT 1) "
            "ORDER BY name",
            (Field(r"name"),),
        ),
    )),
)


def sqlite_references(directory, case):
    path = (directory / f"{case.database}.db").resolve()
    expected = []
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
        for question in case.questions:
            deadline = monotonic() + 600
            conn.set_progress_handler(lambda: int(monotonic() >= deadline), 100_000)
            expected.append(conn.execute(question.reference_sql).fetchall())
    return expected


def duckdb_references(cache_path, case):
    import duckdb
    expected = []
    with closing(duckdb.connect(str(cache_path), read_only=True)) as conn:
        for question in case.questions:
            expected.append(conn.execute(question.reference_sql).fetchall())
    return expected


def postgres_references(case):
    import psycopg
    from db.supabase import get_url
    expected = []
    with psycopg.connect(get_url()) as conn:
        with conn.transaction():
            for question in case.questions:
                expected.append(conn.execute(question.reference_sql).fetchall())
    return expected


def grade_postgres_turn(session, turn_index, question, expected, *, resumed=False):
    pending = session.get("pending")
    if pending:
        return ("unexpected_interrupt" if pending.get("type") != "clarify" else "unexpected_clarification"), None
    messages = session.get("messages") or [{}]
    message = messages[-1]
    run = next((r for r in reversed(session.get("run_history") or [])
                if r.get("turn_index") == turn_index and r.get("run_id") == message.get("run_id")), None)
    if not run or message.get("role") != "assistant":
        return "missing_run", None
    if run.get("stop_reason") == "budget_deadline":
        return "deadline", run
    if run.get("execution_status") == "cannot_answer":
        return "abstained", run
    if run.get("status") != "done":
        return "execution_failed", run
    grids = run.get("result_sets") or []
    if not grids and run.get("result"):
        result = run["result"]
        grids = [{**result, "row_count": len(result.get("rows") or []),
                  "execution_status": run.get("execution_status") or "ok", "truncated": bool(result.get("truncated"))}]
    valid = (
        run.get("resolved_source") == TARGET and not run.get("federated_dbs")
        and not run.get("changed_tables") and not run.get("subrequests")
        and run.get("execution_status") in {"ok", "done", "zero_row_success"}
        and not run.get("truncated") and len(run.get("validated_sql") or []) == len(grids) == 1
        and _matches_grid(grids[0], expected, question)
    )
    return ("correct_answer" if valid else "wrong_done"), run


def run_postgres_case(base, case, expected):
    session_id = _api(base, "POST", "/api/session", body={})["id"]
    _api(base, "PUT", "/api/session/source", session_id, {"backend": "postgres"})
    turns = []
    outcome = None
    for turn_index, (question, rows) in enumerate(zip(case.questions, expected), 1):
        started = monotonic()
        session = _turn(base, session_id, question.text)
        wall_ms = (monotonic() - started) * 1000
        outcome, run = grade_postgres_turn(session, turn_index, question, rows)
        turns.append({"turn_index": turn_index, "resumed": False,
                      **_report_turn(session, outcome, run, "postgres", wall_ms)})
        if outcome != "correct_answer":
            break
    return {"case": case.name, "database": case.database, "outcome": outcome, "turns": turns}


def emit(record, out):
    line = json.dumps(record, default=str)
    print(line, flush=True)
    if out:
        out.write(line + "\n")
        out.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-main", default="http://127.0.0.1:8033")
    parser.add_argument("--base-gen", default="http://127.0.0.1:8034")
    parser.add_argument("--workspace-main", type=Path, default=config.WORKSPACE_DIR)
    parser.add_argument("--workspace-gen", type=Path, required=True)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    out = args.out.open("a", encoding="utf-8") if args.out else None
    wanted = set(args.case)

    def selected(cases):
        return [c for c in cases if not wanted or c.name in wanted]

    total = correct = 0
    # SQLite cases on the main workspace (TPC-H, retail, studio).
    for case in selected(MAIN_SQLITE_CASES):
        try:
            expected = sqlite_references(args.workspace_main, case)
            report = {**run_case(args.base_main.rstrip("/"), case, expected), "database": case.database}
        except Exception as exc:  # keep the suite moving; record loudly
            report = {"case": case.name, "database": case.database, "outcome": "runner_error",
                      "error": f"{type(exc).__name__}: {exc}"}
        emit(report, out)
        total += 1
        correct += report["outcome"] == "correct_answer"

    # MovieLens cases: references from the DuckDB mirror (fast, same data).
    cache = args.workspace_main / ".olap_cache" / f"{MOVIES}.duckdb"
    if not cache.is_file():
        matches = sorted((args.workspace_main / ".olap_cache").glob(f"{MOVIES}.*.duckdb"))
        cache = matches[0] if matches else cache
    for case in selected(MAIN_DUCKDB_CASES):
        try:
            expected = duckdb_references(cache, case)
            report = {**run_case(args.base_main.rstrip("/"), case, expected), "database": case.database}
        except Exception as exc:
            report = {"case": case.name, "database": case.database, "outcome": "runner_error",
                      "error": f"{type(exc).__name__}: {exc}"}
        emit(report, out)
        total += 1
        correct += report["outcome"] == "correct_answer"

    # Generated organizational databases on the second server.
    for case in selected(GEN_CASES):
        try:
            expected = sqlite_references(args.workspace_gen, case)
            report = {**run_case(args.base_gen.rstrip("/"), case, expected), "database": case.database}
        except Exception as exc:
            report = {"case": case.name, "database": case.database, "outcome": "runner_error",
                      "error": f"{type(exc).__name__}: {exc}"}
        emit(report, out)
        total += 1
        correct += report["outcome"] == "correct_answer"

    # Supabase PostgreSQL case (school register).
    for case in selected(POSTGRES_CASES):
        try:
            expected = postgres_references(case)
            report = run_postgres_case(args.base_main.rstrip("/"), case, expected)
        except Exception as exc:
            report = {"case": case.name, "database": case.database, "outcome": "runner_error",
                      "error": f"{type(exc).__name__}: {exc}"}
        emit(report, out)
        total += 1
        correct += report["outcome"] == "correct_answer"

    summary = {"total": total, "correct": correct, "outcomes": "see lines above"}
    print(json.dumps(summary), flush=True)
    if out:
        out.write(json.dumps(summary) + "\n")
        out.close()
    return int(correct != total)


if __name__ == "__main__":
    raise SystemExit(main())
