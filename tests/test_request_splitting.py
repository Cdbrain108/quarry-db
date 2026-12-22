import sqlite3
from contextlib import closing

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from agent.evidence import split_subrequests
from agent.graph import build_graph, thread_config
from agent.schemas import IntentResult, PlanResult, ReadAggregate, ReadPredicate, SqlResult, Step
from agent.state import new_turn_state
from db.manager import create_database
from tests.conftest import v2_interp


@pytest.mark.parametrize("request_text", [
    "Show the total and average order amount by region",
    "Sum and average the amounts for paid orders",
    "What are the min, max, and average order amounts per customer?",
    "Show total revenue and average order value by region",
    "Count orders and average order amount per region",
    "Please calculate the sum of amounts, and also count of orders per store",
    "Who are the top 3 customers by total order value? Show customer name and total.",
    "How many rides per station? Give me names and counts in alphabetical order, including stations with none.",
    "How many parcels per depot? List their names and counts alphabetically.",
    "What are the top 2 sites by total fuel_wh? Show site and total.",
    "Which customer spent the most money in total? Include their name and total spent.",
    "What percentage of orders were paid? Use all orders in the denominator. Return one percentage.",
    "What percentage of orders were paid? Return one percentage rounded to one decimal place.",
    "Of the kilns fired in June, what percentage had a scrapped firing? Count kilns, not firings; if none fired up, use zero.",
    "Show each kiln's median batch_kg. Skip missing weights, and use the average of the two middle weights if there are two.",
    "Which engineers visited every region? Use the region of the job's site. List only engineer_id.",
    "Which jobs tie for the highest total? Use state = 'completed'. Return every tied job; show region, job_id and total cents.",
    "Find people hired in both years; use hired_on. A single employee_code column, please.",
    "Which events occurred yesterday? Use recorded_at.",
    "For each sensor keep its latest reading. Then sum the retained readings per site. Return just site and total.",
])
def test_coordinated_metrics_keep_their_shared_context(request_text):
    assert split_subrequests(request_text) == [request_text]


@pytest.mark.parametrize(("request_text", "expected"), [
    ("Count orders and count customers", ["Count orders", "count customers"]),
    ("List customers and count orders", ["List customers", "count orders"]),
    ("Show total revenue and count customers", ["Show total revenue", "count customers"]),
    ("Show total revenue, then average refund amounts", ["Show total revenue", "average refund amounts"]),
    ("What SQL did we run and count orders?", ["What SQL did we run", "count orders?"]),
    ("Which orders were paid? Same filters, grouped by region",
     ["Which orders were paid?", "Same filters, grouped by region"]),
    ("Show the total and average amount by region; list customers",
     ["Show the total and average amount by region", "list customers"]),
    ("List orders named 'total and average; show tables' and also show the last query",
     ["List orders named 'total and average; show tables'", "show the last query"]),
    ("Which two orders have the highest amount? Show customer names from customers",
     ["Which two orders have the highest amount?", "Show customer names from customers"]),
    ("How many parcels per depot? Show names and counts from customers",
     ["How many parcels per depot?", "Show names and counts from customers"]),
    ("Which orders were paid? Use `billing_archive` and count orders",
      ["Which orders were paid?", "Use `billing_archive` and count orders"]),
    ("Count orders; use other. Show invoices", ["Count orders", "use other. Show invoices"]),
])
def test_independent_requests_still_split(request_text, expected):
    assert split_subrequests(request_text) == expected


def test_combined_metrics_reach_planner_and_return_one_grouped_result(scripted_model):
    path = create_database("shop")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE orders(region TEXT, amount INTEGER)")
        conn.executemany("INSERT INTO orders VALUES (?, ?)", [("East", 10), ("West", 40), ("East", 90)])

    question = "Show the total and average order amount by region"
    model = scripted_model([
        IntentResult(intent="data_question"),
        *v2_interp(question),
        PlanResult(requested_entity="orders", steps=[Step(
            id=1, kind="sql", description="Group orders by region and compute total and average amount",
            target_entity="orders", expected_grain="region",
            aggregates=[ReadAggregate(table="orders", column="amount", function=fn) for fn in ("SUM", "AVG")],
        )]),
        SqlResult(statements=[
            "SELECT region, SUM(amount), AVG(amount) FROM orders GROUP BY region ORDER BY region"
        ]),
    ])
    graph = build_graph(InMemorySaver(), model)
    result = graph.invoke(new_turn_state(question, "shop"), thread_config("combined-metrics"))

    assert [body["request"] for schema, body in model.calls if schema is PlanResult] == [question]
    assert result["execution_status"] == "done"
    assert len(result["results"]["result_sets"]) == 1
    assert result["results"]["rows"] == [["East", 100, 50.0], ["West", 40, 40.0]]


def test_single_identifier_inlines_row_eligibility_and_keeps_its_filters(scripted_model):
    path = create_database("workshop")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE rooms (room_code TEXT PRIMARY KEY NOT NULL);
            CREATE TABLE visits (id INTEGER PRIMARY KEY, room_ref TEXT REFERENCES rooms(room_code), visited_on TEXT);
            CREATE TABLE checks (visit_id INTEGER REFERENCES visits(id), verdict TEXT);
            INSERT INTO rooms VALUES ('A'), ('B'), ('C');
            INSERT INTO visits VALUES (1, 'A', '2026-06-01'), (2, 'A', '2026-06-02'), (3, 'C', '2026-05-01');
            INSERT INTO checks VALUES (1, 'pass');
        """)
    question = ("Find rooms where a June 2026 visit never got a check with verdict = 'pass'. "
                "Only show room_code once each, in alphabetical order.")
    plan = PlanResult(requested_entity="rooms", steps=[
        Step(id=1, kind="sql", description="Find June visits that still need a check", target_entity="rooms"),
        Step(id=2, kind="sql", description="List the room codes with at least one such visit", target_entity="rooms",
             predicates=[ReadPredicate(table="visits", column="visited_on", operator=op, value=value)
                         for op, value in [(">=", "2026-06-01"), ("<", "2026-07-01")]]),
    ])
    sql = ("SELECT r.room_code FROM rooms r WHERE EXISTS (SELECT 1 FROM visits v WHERE v.room_ref = r.room_code "
           "AND v.visited_on >= '2026-06-01' AND v.visited_on < '2026-07-01' AND NOT EXISTS "
           "(SELECT 1 FROM checks c WHERE c.visit_id = v.id AND c.verdict = 'pass')) ORDER BY r.room_code")
    model = scripted_model([IntentResult(intent="data_question"), *v2_interp(question), plan, SqlResult(statements=[sql]),
                            SqlResult(statements=[sql])])
    graph = build_graph(InMemorySaver(), model)
    result = graph.invoke(new_turn_state(question, "workshop"), thread_config("one-room-list"))

    steps = [body["step"] for schema, body in model.calls if schema is SqlResult]
    assert len(steps) == 1
    assert steps[0]["predicates"] == [item.model_dump() for item in plan.steps[1].predicates]
    assert result["execution_status"] == "done"
    assert len(result["results"]["result_sets"]) == 1
    assert result["results"]["rows"] == [["A"]]


def test_explicit_database_applies_to_each_subrequest_unless_overridden(scripted_model):
    for database, total in (("ledger", 2), ("other", 3)):
        with closing(sqlite3.connect(create_database(database))) as conn, conn:
            conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY)")
            conn.executemany("INSERT INTO orders DEFAULT VALUES", [()] * total)

    request = "Use ledger. Count orders; count orders; use other and count orders."
    graph = build_graph(InMemorySaver(), scripted_model([IntentResult(intent="data_question", requested_db="other")]))
    result = graph.invoke(new_turn_state(request, "other", auto_discover=True), thread_config("scoped-parts"))

    parts = result["subrequest_results"]
    assert result["execution_status"] == "done"
    assert [part["database"] for part in parts] == ["ledger", "ledger", "other"]
    assert [part["result_sets"][0]["rows"] for part in parts] == [[[2]], [[2]], [[3]]]


@pytest.mark.parametrize("question", [
    "Use ledger. For all orders, show the total amount.",
    "Use ledger. Make an order ledger showing the total amount.",
])
def test_leading_clause_does_not_hide_explicit_database(scripted_model, question):
    path = create_database("ledger")
    create_database("other")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("CREATE TABLE orders(amount INTEGER); INSERT INTO orders VALUES (30), (42);")
    model = scripted_model([
        *v2_interp(question),
        PlanResult(steps=[Step(id=1, kind="sql", description="Sum order amount")]),
        SqlResult(statements=["SELECT SUM(amount) FROM orders"]),
    ])
    graph = build_graph(InMemorySaver(), model)
    result = graph.invoke(new_turn_state(question, "other", auto_discover=True), thread_config("scoped-clause"))

    assert result["execution_status"] == "done"
    assert result["target_db"] == "ledger"
    assert result["results"]["rows"] == [[72]]


@pytest.mark.parametrize('classification', [IntentResult(intent='data_question', requested_db='other'),
                                          IntentResult(intent='db_task', db_action='use', requested_db='school')])
def test_source_sentence_does_not_replace_a_conversational_task(school, scripted_model, classification):
    create_database('other')
    task = 'Our registrar needs the student names in alphabetical order.'
    model = scripted_model([classification, *v2_interp(task),
                            PlanResult(steps=[Step(id=1, kind='sql', description=task)]),
                            SqlResult(statements=['SELECT name FROM students ORDER BY name'])])
    result = build_graph(InMemorySaver(), model).invoke(new_turn_state('Use school. ' + task, 'other'),
                                                        thread_config('conversational-source'))
    assert result['execution_status'] == 'done', result.get('last_error')
    assert result['target_db'] == 'school' and result['intent'] == 'data_question'
    assert model.calls[0][1]['request'] == task and model.calls[0][1]['selected_database'] == 'school'
    grid, = result['results']['result_sets']
    assert (grid['engine'], grid['rows']) == ('sqlite', [['Ana'], ['Ben'], ['Cleo']])


def test_selection_followed_by_sql_uses_the_read_engine(school, monkeypatch, scripted_model):
    from db.backends import sqlite_backend

    def no_snapshot(*args, **kwargs):
        pytest.fail('A source switch followed by reads must not copy the database or repeat its queries.')

    monkeypatch.setattr(sqlite_backend, 'make_sandbox', no_snapshot)
    model = scripted_model([IntentResult(intent='db_task', db_action='use', requested_db='school'),
                            PlanResult(steps=[Step(id=1, kind='sql', description='List names')]),
                            SqlResult(statements=['SELECT name FROM students ORDER BY name'])])
    result = build_graph(InMemorySaver(), model).invoke(new_turn_state('Switch to school and list names.', None),
                                                        thread_config('switch-and-read'))
    assert result['execution_status'] == 'done', result.get('last_error')
    assert result['active_db'] == 'school' and result['actual_engine_sql'] == ['SELECT name FROM students ORDER BY name']
    assert result['results']['result_sets'][0]['engine'] == 'sqlite'
