"""Grade Quarry's live SQLite API against independent, read-only reference queries."""

import argparse
import json
import re
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from time import monotonic, sleep
from urllib.request import Request, urlopen
from uuid import uuid4

import config


@dataclass(frozen=True)
class Field:
    aliases: str
    optional: bool = False
    tolerance: float = 0.0


@dataclass(frozen=True)
class Question:
    text: str
    reference_sql: str | None = None
    fields: tuple[Field, ...] = ()
    ordered: bool = True
    clarify: tuple[str, ...] = ()
    reply: str | None = None
    allow_direct: bool = False


@dataclass(frozen=True)
class Case:
    name: str
    database: str
    questions: tuple[Question, ...]


MOVIES = "movielens_32m"
TRADE = "tpch_sf1"
RETAIL = "retail_demo"
HARD_ENGINES = {MOVIES: "duckdb", TRADE: "duckdb", RETAIL: "sqlite"}
MOVIE_ID = Field(r"movie_?id", optional=True)
TITLE = Field(r"(?:movie_)?title")
STARS = Field(r"(?:avg|average)(?:_(?:\w+_)?(?:rating|score)s?)?", tolerance=1e-8)
RATING_COUNT = r"(?:(?:five|5)_star_)?(?:ratings?_count|count|num_ratings|number_of_ratings|count_(?:\w+_)?(?:rating|movieid)|total_ratings)"
RATINGS = Field(RATING_COUNT)
OPTIONAL_COUNT = Field(RATING_COUNT, optional=True)
NATION = Field(r"n_name|(?:supplier_|customer_)?nation(?:_name)?")
MONEY = 0.0049  # Accumulation order may vary, but even a one-cent error must fail.
EXTENDED_PRICE = Field(r"(?:sum|total)_(?:\w+_)?extended_?price|total", tolerance=MONEY)
SHIPMODE_TOTAL = Field(EXTENDED_PRICE.aliases + r"|total_extendedprice_by_shipmode", tolerance=MONEY)
ORDER_VALUE = Field(r"(?:sum|total)(?:_(?:\w+_)?(?:total_?price|order_?(?:price|value|amount)|price|value|amount))?(?:_\d{4})?",
                    tolerance=MONEY)
REVENUE = Field(r"(?:total_)?revenue(?:_\w+)?|(?:total_)?sales(?:_amount)?|total|sum_.*quantity.*price", tolerance=MONEY)
SPENT = Field(r"(?:total_)?(?:spent|spend|spending|amount_spent|money_spent)|total|(?:total_)?revenue", tolerance=MONEY)

MOVIE_STATS = ("SELECT movieId, COUNT(*) AS n, AVG(rating) AS score FROM ratings NOT INDEXED "
               "GROUP BY movieId")
RANK_BY_COUNT = ("WITH counts AS MATERIALIZED (SELECT movieId, COUNT(*) AS n FROM ratings GROUP BY movieId) "
                 "SELECT m.movieId, m.title, counts.n FROM counts JOIN movies m USING (movieId) "
                 "ORDER BY counts.n DESC, m.movieId LIMIT 3")
SHIPMODE = "SELECT l.l_shipmode, SUM(l.l_extendedprice) FROM lineitem l"
CUSTOMER_NATION_TOTALS = (
    "WITH totals AS MATERIALIZED (SELECT l_orderkey, SUM(l_extendedprice) AS amount FROM lineitem GROUP BY l_orderkey) "
    "SELECT n.n_name, SUM(totals.amount) FROM totals JOIN orders o ON o.o_orderkey = totals.l_orderkey "
    "JOIN customer c ON c.c_custkey = o.o_custkey JOIN nation n ON n.n_nationkey = c.c_nationkey GROUP BY n.n_name"
)
RETAIL_ORDERS = "FROM orders o JOIN products p ON p.id = o.product_id"

CASES = (
    Case("M1", MOVIES, (Question(
        "Which single movie has the highest average rating among movies with at least 200 ratings?",
        f"WITH stats AS MATERIALIZED ({MOVIE_STATS}) SELECT m.movieId, m.title, stats.score, stats.n "
        "FROM stats JOIN movies m USING (movieId) WHERE stats.n >= 200 ORDER BY stats.score DESC, m.movieId LIMIT 1",
        (MOVIE_ID, TITLE, STARS, OPTIONAL_COUNT),
    ),)),
    Case("M2", MOVIES, (Question(
        "Show the top 5 movies by number of five-star ratings (rating = 5).",
        "WITH counts AS MATERIALIZED (SELECT movieId, COUNT(*) AS n FROM ratings NOT INDEXED WHERE rating = 5 GROUP BY movieId) "
        "SELECT m.movieId, m.title, counts.n FROM counts JOIN movies m USING (movieId) ORDER BY counts.n DESC, m.movieId LIMIT 5",
        (MOVIE_ID, TITLE, Field(RATING_COUNT + r"|five_star_ratings")),
    ),)),
    Case("M3", MOVIES, (Question(
        "How many distinct users rated a movie released in 1994?",
        "SELECT COUNT(DISTINCT userId) FROM ratings NOT INDEXED "
        "WHERE movieId IN (SELECT movieId FROM movies WHERE title LIKE '%(1994)')",
        (Field(r"(?:distinct|unique)_users?(?:_count)?|users?_count|total_users|count_distinct_(?:\w+_)?user_?id|count|total"),),
    ),)),
    Case("M4", MOVIES, (Question(
        "How many movies in the catalog have never received a rating?",
        "SELECT COUNT(*) FROM movies m WHERE NOT EXISTS (SELECT 1 FROM ratings r WHERE r.movieId = m.movieId)",
          (Field(r"count(?:_\d+|_star|_(?:\w+_)?movie_?id)?|total|movies?_count|movies_without_ratings|(?:unrated|never_rated)(?:_movies?)?(?:_count)?"),),
    ),)),
    Case("M5", MOVIES, (Question(
        "Among Drama movies with at least 500 ratings, which has the highest average rating?",
        f"WITH stats AS MATERIALIZED ({MOVIE_STATS}) SELECT m.movieId, m.title, stats.score, stats.n "
        "FROM stats JOIN movies m USING (movieId) WHERE stats.n >= 500 AND INSTR('|' || m.genres || '|', '|Drama|') > 0 "
        "ORDER BY stats.score DESC, m.movieId LIMIT 1",
        (MOVIE_ID, TITLE, STARS, OPTIONAL_COUNT),
    ),)),
    Case("M6", MOVIES, (
        Question("Find the top 3 movies", RANK_BY_COUNT, (MOVIE_ID, TITLE, RATINGS),
                 clarify=(r"highest average rating", r"most frequently rated"),
                 reply="Please rank them by the number of ratings."),
        Question("Now show only those with an average rating of at least 4.2",
                 f"WITH leaders AS ({RANK_BY_COUNT}) "
                 "SELECT * FROM (SELECT leaders.movieId, leaders.title, leaders.n, "
                 "(SELECT AVG(r.rating) FROM ratings r WHERE r.movieId = leaders.movieId) AS score FROM leaders) "
                 "WHERE score >= 4.2 ORDER BY n DESC, movieId",
                 (MOVIE_ID, TITLE, OPTIONAL_COUNT, STARS)),
    )),
    Case("T1", TRADE, (Question(
        "Show total l_extendedprice grouped by the supplier's nation name.",
        "WITH totals AS MATERIALIZED (SELECT l_suppkey, SUM(l_extendedprice) AS amount "
        "FROM lineitem NOT INDEXED GROUP BY l_suppkey) "
        "SELECT n.n_name, SUM(totals.amount) FROM totals JOIN supplier s ON s.s_suppkey = totals.l_suppkey "
        "JOIN nation n ON n.n_nationkey = s.s_nationkey GROUP BY n.n_name", (NATION, EXTENDED_PRICE), ordered=False,
    ),)),
    Case("T2", TRADE, (Question(
        "Show total l_extendedprice grouped by the customer's nation name.",
        CUSTOMER_NATION_TOTALS, (NATION, EXTENDED_PRICE), ordered=False,
    ),)),
    Case("T3", TRADE, (Question(
        "What was the total o_totalprice of orders placed in 1995?",
        "SELECT SUM(o_totalprice) FROM orders NOT INDEXED WHERE o_orderdate >= '1995-01-01' AND o_orderdate < '1996-01-01'",
        (Field(ORDER_VALUE.aliases + r"|total_orders_1995", tolerance=MONEY),),
    ),)),
    Case("T4", TRADE, (Question(
        "Who are the top 3 customers by total order value? Show customer name and total.",
        "WITH totals AS MATERIALIZED (SELECT o_custkey, SUM(o_totalprice) AS amount "
        "FROM orders NOT INDEXED GROUP BY o_custkey) "
        "SELECT c.c_custkey, c.c_name, totals.amount FROM totals JOIN customer c ON c.c_custkey = totals.o_custkey "
        "ORDER BY totals.amount DESC, c.c_custkey LIMIT 3",
        (Field(r"c_custkey|customer_(?:id|key)", optional=True), Field(r"c_name|customer_name|name"), ORDER_VALUE),
    ),)),
    Case("T5", TRADE, (
        Question("Show total l_extendedprice by ship mode.", SHIPMODE + " GROUP BY l.l_shipmode",
                 (Field(r"(?:l_)?ship_?mode"), SHIPMODE_TOTAL), ordered=False),
        Question("Only orders with priority 1-URGENT.", SHIPMODE + " WHERE l.l_orderkey IN "
                 "(SELECT o_orderkey FROM orders WHERE o_orderpriority = '1-URGENT') GROUP BY l.l_shipmode",
                 (Field(r"(?:l_)?ship_?mode"), SHIPMODE_TOTAL), ordered=False),
    )),
    Case("R1", RETAIL, (Question(
        "Which customer spent the most money in total? Include their name and total spent.",
        "SELECT c.name, SUM(o.quantity * p.price) " + RETAIL_ORDERS
        + " JOIN customers c ON c.id = o.customer_id GROUP BY c.id, c.name ORDER BY 2 DESC, c.id LIMIT 1",
        (Field(r"name|customer_name"), SPENT),
    ),)),
    Case("R2", RETAIL, (Question(
        "For each city, show the number of orders and total revenue.",
        "SELECT c.city, COUNT(*), SUM(o.quantity * p.price) " + RETAIL_ORDERS
        + " JOIN customers c ON c.id = o.customer_id GROUP BY c.city",
        (Field(r"city|customer_city"), Field(r"(?:number_of|num|total)_orders|orders?_count|count(?:_\w+)?"), REVENUE),
        ordered=False,
    ),)),
    Case("R3", RETAIL, (Question(
        "How much revenue did we make in April 2026?",
        "SELECT SUM(o.quantity * p.price) " + RETAIL_ORDERS
        + " WHERE o.ordered_on >= '2026-04-01' AND o.ordered_on < '2026-05-01'",
        (Field(REVENUE.aliases + r"|april_2026_revenue|total_revenue_april_2026"
               r"|coalesce_sum_orders_quantity_products_price_0", tolerance=MONEY),),
    ),)),
    Case("T6", TRADE, (Question(
        "Show total l_extendedprice grouped by nation name.", CUSTOMER_NATION_TOTALS, (NATION, EXTENDED_PRICE),
        ordered=False, clarify=(r"supplier", r"customer"), reply="Please group it by the customer's nation name.",
    ),)),
)


def _matches_cell(expected, actual, field):
    if isinstance(expected, int):
        # Large integers are serialized as strings to avoid losing precision in the UI.
        return (type(actual) is int and actual == expected) or (
            abs(expected) >= 2**53 and type(actual) is str and actual == str(expected)
        )
    if isinstance(expected, float):
        return type(actual) in (int, float) and abs(actual - expected) <= field.tolerance
    return type(actual) is type(expected) and actual == expected


def _matches_grid(grid, expected, question):
    rows = grid.get("rows") or []
    if (grid.get("truncated") or grid.get("execution_status") != ("ok" if expected else "zero_row_success")
            or grid.get("row_count") != len(expected) or len(rows) != len(expected)):
        return False
    selected = []
    for column in grid.get("columns") or []:
        name = re.sub(r"[^\w]+", "_", column.casefold()).strip("_")
        candidates = [i for i, field in enumerate(question.fields) if re.fullmatch(field.aliases, name)]
        if len(candidates) != 1 or candidates[0] in selected:
            return False
        selected.append(candidates[0])
    if not selected or any(not field.optional and i not in selected for i, field in enumerate(question.fields)):
        return False

    def matches(reference, row):
        return len(row) == len(selected) and all(
            _matches_cell(reference[i], value, question.fields[i]) for i, value in zip(selected, row)
        )

    if question.ordered:
        return all(matches(reference, row) for reference, row in zip(expected, rows))
    remaining = list(rows)
    for reference in expected:
        index = next((i for i, row in enumerate(remaining) if matches(reference, row)), None)
        if index is None:
            return False
        remaining.pop(index)
    return True


def grade_current_turn(session, turn_index, database, question, expected, *, resumed=False, expected_engine=None):
    """Check only the requested turn and the result sets shown for that turn."""
    pending = session.get("pending")
    if pending:
        text = " ".join(pending.get("questions") or [])
        if (not resumed and question.clarify and pending.get("type") == "clarify"
                and all(re.search(pattern, text, re.I) for pattern in question.clarify)):
            return "correct_clarification", None
        return "unexpected_clarification" if pending.get("type") == "clarify" else "unexpected_interrupt", None

    messages = session.get("messages") or [{}]
    message = messages[-1]
    run = next((record for record in reversed(session.get("run_history") or [])
                if record.get("turn_index") == turn_index and record.get("run_id") == message.get("run_id")), None)
    if not run or message.get("role") != "assistant":
        return "missing_run", None
    status = run.get("execution_status")
    if status == "partial_success":
        return status, run
    if run.get("stop_reason") == "budget_deadline":
        return "deadline", run
    if status == "cannot_answer":
        return "abstained", run
    if run.get("status") != "done":
        return "execution_failed", run
    if question.clarify and not (resumed or question.allow_direct):
        return "missed_clarification", run
    grids = run.get("result_sets") or []
    valid = (
        run.get("resolved_source") == database and not run.get("federated_dbs") and not run.get("changed_tables")
        and not run.get("subrequests")
        and status in {"ok", "done", "zero_row_success"} and not run.get("truncated")
        and len(run.get("validated_sql") or []) == len(grids) == 1
        and _matches_grid(grids[0], expected, question)
    )
    if not valid:
        return "wrong_done", run
    if expected_engine and any(grid.get("engine") != expected_engine for grid in grids):
        return "wrong_engine", run
    return "correct_answer", run


def references(directory, case):
    """Use the source SQLite file directly; no planner, agent SQL, cache or provider."""
    path = (directory / f"{case.database}.db").resolve()
    expected = []
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
        for question in case.questions:
            deadline = monotonic() + 300
            connection.set_progress_handler(lambda: int(monotonic() >= deadline), 100_000)
            expected.append(connection.execute(question.reference_sql).fetchall() if question.reference_sql else [])
    return expected


def _api(base, method, path, session_id=None, body=None):
    headers = {"X-Workspace-Session": session_id} if session_id else {}
    if body is not None:
        headers["Content-Type"] = "application/json"
    request = Request(base + path, method=method, headers=headers,
                      data=json.dumps(body).encode() if body is not None else None)
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def _turn(base, session_id, text, interrupt_id=None):
    payload = {"text": text, "request_id": uuid4().hex, "auto_discover": True}
    if interrupt_id:
        payload["interrupt_id"] = interrupt_id
    _api(base, "POST", "/api/session/turns", session_id, payload)
    deadline = monotonic() + 65
    while monotonic() < deadline:
        activity = _api(base, "GET", "/api/session/activity", session_id)
        if not activity["busy"]:
            return _api(base, "GET", "/api/session", session_id)
        sleep(0.2)
    raise TimeoutError("Workspace turn did not settle within 65 seconds")


def _report_turn(session, outcome, run, expected_engine, wall_ms):
    report = {"outcome": outcome, "expected_engine": expected_engine, "wall_ms": round(wall_ms, 2)}
    if not run:
        pending = session.get("pending") or {}
        return {**report, "questions": pending.get("questions", []), "remaining_active_sec": pending.get("budget_left_sec"),
                "active_ms": (session.get("timings") or {}).get("total_active_ms")}
    grids = run.get('result_sets') or []
    engines = {grid.get('engine') for grid in grids}
    engine = next(iter(engines)) if len(engines) == 1 else None
    timings = run.get("timings") or {}
    return {
        **report, "status": run["execution_status"], "source": run.get("resolved_source"),
        "stop": run.get("stop_reason"), "error": run.get("error"), "engine": engine,
        "sql": run.get("validated_sql"), "active_ms": timings.get("total_active_ms"), "timings_ms": timings,
        "model_attempts": run.get("model_attempts"), "referenced_run_ids": run.get("referenced_run_ids"),
        "actual_engine_sql": run.get("actual_engine_sql"), "changed_tables": run.get("changed_tables"), "counters": run.get("counters"),
        "grids": [{"columns": grid["columns"], "rows": grid["rows"], "row_count": grid["row_count"], "engine": grid.get("engine")}
                   for grid in grids],
    }


def run_case(base, case, expected):
    session_id = _api(base, "POST", "/api/session", body={})["id"]
    turns = []
    expected_engine = HARD_ENGINES.get(case.database, "sqlite")

    def submit(text, interrupt_id=None):
        started = monotonic()
        session = _turn(base, session_id, text, interrupt_id) if interrupt_id else _turn(base, session_id, text)
        wall_ms = (monotonic() - started) * 1000
        outcome, run = grade_current_turn(session, turn_index, case.database, question, rows,
                                          resumed=bool(interrupt_id), expected_engine=expected_engine)
        turns.append({"turn_index": turn_index, "resumed": bool(interrupt_id),
                      **_report_turn(session, outcome, run, expected_engine, wall_ms)})
        return outcome, session

    for turn_index, (question, rows) in enumerate(zip(case.questions, expected), 1):
        text = f"use {case.database}. {question.text}" if turn_index == 1 else question.text
        outcome, session = submit(text)
        if outcome == "correct_clarification" and question.reply:
            outcome, session = submit(question.reply, session["pending"]["id"])
        if outcome not in {"correct_answer", "correct_clarification"}:
            break
    return {"case": case.name, "outcome": outcome, "turns": turns}


def run_suite(base_url, directory, cases, runs):
    expected, reference_errors = {}, {}
    counts = Counter()
    for trial in range(1, runs + 1):
        for case in cases:
            if case.name not in expected and case.name not in reference_errors:
                try:
                    expected[case.name] = references(directory, case)
                except (sqlite3.Error, OSError) as error:
                    reference_errors[case.name] = str(error)
            if case.name in reference_errors:
                report = {"case": case.name, "outcome": "reference_error", "error": reference_errors[case.name]}
            else:
                try:
                    report = run_case(base_url.rstrip("/"), case, expected[case.name])
                except (OSError, ValueError) as error:
                    report = {"case": case.name, "outcome": "runner_error", "error": str(error)}
            print(json.dumps({"trial": trial, **report}), flush=True)
            counts[report["outcome"]] += 1
    total = sum(counts.values())
    correct = counts["correct_answer"] + counts["correct_clarification"]
    print(json.dumps({"total": total, "correct": correct, "outcomes": counts}), flush=True)
    return int(correct != total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8033")
    parser.add_argument("--workspace", type=Path, default=config.WORKSPACE_DIR)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--case", choices=[case.name for case in CASES], action="append")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    cases = [case for case in CASES if not args.case or case.name in args.case]
    return run_suite(args.base_url, args.workspace, cases, args.runs)


if __name__ == "__main__":
    raise SystemExit(main())
