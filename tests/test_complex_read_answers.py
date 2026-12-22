import json
import sqlite3
from contextlib import closing

import pytest

import config
from agent.schemas import ColumnInspection, PlanResult, ReadAggregate, ReadColumn, ReadOrderKey, ReadPredicate, ReadRequirement, SqlResult, Step
from agent.nodes.planner import _inspectable_format_questions
from db import demo
from db.manager import create_database
from tests.conftest import v2_interp
from tests.test_conversation_approvals import _turn
from tests.test_web_api import client_for, open_workspace


def test_demo_revenue_requires_the_order_price_and_quantity(scripted_model):
    demo.load_sample()
    grouped = " FROM orders o JOIN customers c ON c.id = o.customer_id "
    valid = ("SELECT c.city, COUNT(o.id) AS orders, SUM(o.quantity * p.price) AS revenue" + grouped
             + "JOIN products p ON p.id = o.product_id GROUP BY c.city ORDER BY c.city")
    model = scripted_model([
        *v2_interp("For each city, show the number of orders and total revenue."),
        PlanResult(requested_entity="customers", steps=[Step(
            id=1, kind="sql", description="Return order count and revenue per city.", target_entity="customers",
            aggregates=[ReadAggregate(function="COUNT", table="orders", column="id")],
            group_by=[ReadColumn(table="customers", column="city")],
        )]),
        SqlResult(statements=["CREATE VIEW order_totals AS SELECT quantity FROM orders"]),
        SqlResult(statements=["SELECT c.city, COUNT(o.id), SUM(o.quantity) AS revenue" + grouped + "GROUP BY c.city"]),
        SqlResult(statements=[valid]),
    ])
    with client_for(model) as client:
        session = _turn(client, open_workspace(client), text="Use retail_demo. For each city, show the number of orders and total revenue.")
    run = session["run_history"][-1]
    assert run["status"] == "done", run["error"]
    assert run["validated_sql"] == [valid]
    assert run["result"]["rows"] == [["Austin", 3, 304.0], ["Boston", 2, 512.0], ["Chicago", 2, 174.0],
                                     ["Denver", 2, 343.0], ["Seattle", 3, 246.0]]


def test_unbound_read_requirement_identifies_the_rejected_column(school, scripted_model):
    request = 'List the students by their roll numbers.'
    model = scripted_model([*v2_interp(request, entity='students'), PlanResult(
        steps=[Step(id=1, kind='sql', description=request, target_entity='students')],
        read_requirements=[ReadRequirement(quote='roll numbers', rule='Sort by roll number.',
                                           columns=[ReadColumn(table='students', column='seat_number')])],
    )])
    with client_for(model) as client:
        view = _turn(client, open_workspace(client), text='Use school. ' + request)
    run = view['run_history'][-1]
    assert run['execution_status'] == 'cannot_answer'
    assert 'students.seat_number' in view['messages'][-1]['text']
    assert not run['result_sets'] and all(kind is not SqlResult for kind, _ in model.calls)


def test_requirement_can_bind_rows_of_a_visible_table(school, scripted_model):
    from agent.schemas import ReadReview, RequirementFinding

    request = 'Show enrollment by roll number and count every student in each group.'
    sql = 'SELECT roll_number, COUNT(*) FROM students GROUP BY roll_number ORDER BY roll_number'
    step = Step(id=1, kind='sql', description=request, target_entity='students')
    rule = ReadRequirement(quote='count every student', rule='Count all rows in each roll-number group.',
                           columns=[ReadColumn(table='students', column='*')])
    review = ReadReview(findings=[RequirementFinding(index=1, outcome='supported', detail='The grouped count includes every row.', sql_fragment='COUNT(*)')])
    model = scripted_model([*v2_interp(request), PlanResult(steps=[step], read_requirements=[rule]), SqlResult(statements=[sql]), review])
    with client_for(model) as client:
        view = _turn(client, open_workspace(client), text='Use school. ' + request)
    run = view['run_history'][-1]
    assert run['execution_status'] == 'done', run['error']
    assert run['result_sets'][0]['rows'] == [[50, 1], [125, 1], [250, 1]]
    assert any(kind is ReadReview for kind, _ in model.calls)


@pytest.mark.parametrize('sql_alias,label,heading', [
    (' AS arbitrary_label', '', 'devices_count'),
    (' AS arbitrary_label', ' Call the count missing_devices.', 'missing_devices'),
    ('', ' Call the count missing_devices.', 'missing_devices'),
])
def test_scalar_absence_count_heading_uses_entity_or_user_label(scripted_model, sql_alias, label, heading):
    path = create_database('inventory')
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript('CREATE TABLE devices(id INTEGER PRIMARY KEY); CREATE TABLE visits(device INTEGER REFERENCES devices(id));'
                           'INSERT INTO devices VALUES (1), (2); INSERT INTO visits VALUES (1);')
    question = 'How many devices have no visits?' + label
    sql = (f'SELECT COUNT(*){sql_alias} FROM devices d WHERE NOT EXISTS '
           '(SELECT 1 FROM visits v WHERE v.device = d.id)')
    step = Step(id=1, kind='sql', description=question, target_entity='devices')
    model = scripted_model([*v2_interp(question), PlanResult(steps=[step]), SqlResult(statements=[sql])])
    with client_for(model) as client:
        run = _turn(client, open_workspace(client), text='Use inventory. ' + question)['run_history'][-1]
    assert run['result_sets'][0]['rows'] == [[1]]
    assert run['result_sets'][0]['columns'] == [heading]


def test_revenue_without_grounded_formula_prompts_for_definition(scripted_model):
    path = create_database("inventory")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE sales (id INTEGER PRIMARY KEY, units INTEGER, list_price REAL, discount REAL)")
    model = scripted_model([*v2_interp("What was our revenue?"), PlanResult(steps=[Step(
        id=1, kind="sql", description="Use the total units as revenue.",
        aggregates=[ReadAggregate(function="SUM", table="sales", column="units")],
    )])])
    with client_for(model) as client:
        session = _turn(client, open_workspace(client), text="Use inventory. What was our revenue?")
    assert session["last_run"] is None
    assert session["pending"]["type"] == "clarify"
    assert "revenue" in " ".join(session["pending"]["questions"]).lower()
    assert all(schema is not SqlResult for schema, _ in model.calls)


def test_order_value_ranks_the_recorded_order_totals_not_the_order_line_values(scripted_model):
    path = create_database("purchases")
    (config.WORKSPACE_DIR / 'trusted_metrics.json').write_text(json.dumps([
        {'database': 'purchases', 'term': 'total order value', 'formula': 'SUM(orders.total_price)'}
    ]), encoding='utf8')
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE buyers (id INTEGER PRIMARY KEY, name TEXT NOT NULL);
            CREATE TABLE orders (id INTEGER PRIMARY KEY, buyer_id INTEGER REFERENCES buyers(id), total_price INTEGER);
            CREATE TABLE line_items (id INTEGER PRIMARY KEY, order_id INTEGER REFERENCES orders(id), extended_price INTEGER);
            INSERT INTO buyers VALUES (1, 'Taylor'), (2, 'Ali'), (3, 'Blake');
            INSERT INTO orders VALUES (1, 1, 110), (2, 1, 30), (3, 2, 500), (4, 3, 105);
            INSERT INTO line_items VALUES (1, 1, 310), (2, 2, 30), (3, 3, 150), (4, 4, 290);
        """)
    model = scripted_model([
        *v2_interp("Who are the top 2 buyers by total order value?"),
        PlanResult(requested_entity="buyers", steps=[Step(
            id=1, kind="sql", target_entity="buyers", description="Rank buyers by the sum of line item values.",
            aggregates=[ReadAggregate(table="line_items", column="extended_price", function="SUM")],
        )]),
        SqlResult(statements=["SELECT b.name, SUM(l.extended_price) AS total FROM buyers b JOIN orders o ON o.buyer_id = b.id "
                              "JOIN line_items l ON l.order_id = o.id GROUP BY b.id ORDER BY total DESC LIMIT 2"]),
        SqlResult(statements=["SELECT b.name, SUM(o.total_price) AS total FROM buyers b JOIN orders o ON o.buyer_id = b.id "
                              "GROUP BY b.id ORDER BY total DESC, b.id LIMIT 2"]),
    ])
    with client_for(model) as client:
        result = _turn(client, open_workspace(client), text=(
            "Use purchases. Who are the top 2 buyers by total order value? Show buyer name and total."
        ))
    run = result["run_history"][-1]
    assert run["status"] == "done", run["error"]
    assert run["result"]["rows"] == [["Ali", 500], ["Taylor", 140]]


@pytest.mark.parametrize('alias', ['', ' AS gross_magnitude'])
def test_positive_total_and_its_zero_fallback_return_one_result(scripted_model, alias):
    path = create_database("ledger")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("CREATE TABLE receipts(amount_cents INTEGER); INSERT INTO receipts VALUES (-16), (30);")
    sql = f"SELECT COALESCE(SUM(-amount_cents), 0){alias} FROM receipts WHERE amount_cents < 0"
    model = scripted_model([
        *v2_interp("Return the total refund as a positive amount."),
        PlanResult(requested_entity="receipts", steps=[
            Step(id=1, kind="sql", target_entity="receipts", description="Compute the positive refund total."),
            Step(id=2, kind="sql", target_entity="receipts", description="Return zero if no matching receipts exist."),
        ]),
        SqlResult(statements=[sql]),
        SqlResult(statements=[sql]),
    ])
    with client_for(model) as client:
        result = _turn(client, open_workspace(client), text=(
            "Use ledger. Return the total refund as a positive amount. Refunds have amount_cents < 0; return zero if there are no matches."
        ))
    run = result["run_history"][-1]
    assert run["status"] == "done", run["error"]
    assert run["result"]["columns"] == ["total_refund"]
    assert run["result"]["rows"] == [[16]]


def test_explicit_clipped_sum_recovers_from_an_empty_read_plan(scripted_model):
    path = create_database("shifts")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE rooms (room_code TEXT PRIMARY KEY NOT NULL);
            CREATE TABLE shifts (room_ref TEXT REFERENCES rooms(room_code), open_offset INTEGER, close_offset INTEGER);
            INSERT INTO rooms VALUES ('A'), ('B');
            INSERT INTO shifts VALUES ('A', -20, -10), ('A', -2, -4), ('A', 0, NULL);
        """)
    sql = ("SELECT r.room_code, COALESCE(SUM(MAX(0, s.close_offset - s.open_offset)), 0) AS minutes "
           "FROM rooms r LEFT JOIN shifts s ON s.room_ref = r.room_code AND s.close_offset IS NOT NULL "
           "GROUP BY r.room_code ORDER BY r.room_code")
    model = scripted_model([*v2_interp("For every room give room_code and total minutes."), PlanResult(), SqlResult(statements=[sql])])
    with client_for(model) as client:
        session = _turn(client, open_workspace(client), text=(
            "Use shifts. For every room give room_code and total minutes. For each shift with a known close_offset, "
            "count the positive part of close_offset minus open_offset. Zero if a room had no qualifying shifts. "
            "Sort by room_code ascending."
        ))

    assert session["pending"] is None
    run = session["run_history"][-1]
    assert run["status"] == "done", run["error"]
    assert run["result"]["rows"] == [["A", 10], ["B", 0]]


@pytest.mark.parametrize("label_request,expected_label", [("", "percentage"), ("Call it credited_share. ", "credited_share")])
def test_calendar_percentage_uses_days_and_a_single_labeled_output(scripted_model, label_request, expected_label):
    path = create_database("bookings")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE venues (id INTEGER PRIMARY KEY);
            CREATE TABLE visits (venue_id INTEGER NOT NULL REFERENCES venues(id), visited_on TEXT, state TEXT);
            CREATE TABLE credits (venue_id INTEGER NOT NULL REFERENCES venues(id), posted_on TEXT, state TEXT);
            INSERT INTO venues VALUES (1), (2), (3);
            INSERT INTO visits VALUES (1, '2026-06-01 09:00', 'completed'), (1, '2026-06-30 23:00', 'completed'),
                                      (2, '2026-06-01 09:00', 'completed'), (2, '2026-06-02 09:00', 'completed'),
                                      (3, '2026-06-01 09:00', 'completed'), (3, '2026-06-01 14:00', 'completed');
            INSERT INTO credits VALUES (1, '2026-06-15', 'posted'), (3, '2026-06-01', 'posted');
        """)
    sql = ("WITH active AS (SELECT venue_id FROM visits WHERE state = 'completed' AND visited_on >= '2026-06-01' "
           "AND visited_on < '2026-07-01' GROUP BY venue_id HAVING COUNT(DISTINCT visited_on) >= 2) "
           "SELECT COALESCE(ROUND(100.0 * COUNT(CASE WHEN EXISTS (SELECT 1 FROM credits c "
           "WHERE c.venue_id = a.venue_id AND c.state = 'posted' AND c.posted_on >= '2026-06-01' "
           "AND c.posted_on < '2026-07-01') THEN 1 END) / COUNT(*), 1), 0) AS credited_share FROM active a")
    model = scripted_model([
        *v2_interp("what percentage had a posted credit in June 2026?"),
        PlanResult(steps=[Step(id=1, kind="sql", target_entity="venues", description="Count venues by distinct visit dates.")]),
        SqlResult(statements=[sql]),
    ])
    with client_for(model) as client:
        session = _turn(client, open_workspace(client), text=(
            "Use bookings. Among venues with completed visits on two or more different calendar dates in June 2026, "
            f"what percentage had a posted credit in June 2026? {label_request}If nobody qualifies, use zero. "
            "Return one percentage rounded to one decimal place."
        ))

    run = session["run_history"][-1]
    assert run["status"] == "done", run["error"]
    assert len(run["result_sets"]) == 1
    assert run["result"]["columns"] == [expected_label]
    assert run["result"]["rows"] == [[50.0]]
    assert "COUNT(DISTINCT DATE(visited_on))" in run["validated_sql"][0]
    assert sum(schema is SqlResult for schema, _ in model.calls) == 1


@pytest.fixture
def freight_database():
    path = create_database("freight")
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript("""
            CREATE TABLE markets (id INTEGER PRIMARY KEY, name TEXT);
            CREATE TABLE carriers (id INTEGER PRIMARY KEY, market_id INTEGER REFERENCES markets(id));
            CREATE TABLE buyers (id INTEGER PRIMARY KEY, market_id INTEGER REFERENCES markets(id));
            CREATE TABLE contracts (id INTEGER PRIMARY KEY, buyer_id INTEGER REFERENCES buyers(id));
            CREATE TABLE shipments (id INTEGER PRIMARY KEY, freight_charge INTEGER,
                                    carrier_id INTEGER REFERENCES carriers(id), contract_id INTEGER REFERENCES contracts(id));
            INSERT INTO markets VALUES (1, 'North'), (2, 'South');
            INSERT INTO carriers VALUES (10, 1), (20, 2);
            INSERT INTO buyers VALUES (100, 2), (200, 1);
            INSERT INTO contracts VALUES (1000, 100), (2000, 200);
            INSERT INTO shipments VALUES (1, 12, 10, 1000), (2, 7, 20, 2000), (3, 31, 10, 1000);
        """)
    return path


@pytest.mark.parametrize("reply", ["buyer", "Please group it by the buyer’s market name.",
                                  "I'd like the buyer's market for this query, please."])
def test_multiple_grouping_paths_require_and_honor_the_selected_role(freight_database, scripted_model, reply):
    with client_for(scripted_model([])) as client:
        headers = open_workspace(client)
        session = _turn(client, headers, text="Use freight. Show total freight_charge grouped by market name.")
        pending = session["pending"]
        assert pending and pending["type"] == "clarify"
        assert "carriers" in pending["questions"][0] and "buyers" in pending["questions"][0]
        assert session["last_run"] is None
        result = _turn(client, headers, text=reply, interrupt_id=pending["id"])
    run = result["run_history"][-1]
    assert run["status"] == "done", run["error"]
    assert sorted(run["result"]["rows"]) == [["North", 7], ["South", 43]]
    assert "contracts" in run["validated_sql"][0]


def test_explicit_role_executes_its_own_path(freight_database, scripted_model):
    with client_for(scripted_model([])) as client:
        result = _turn(client, open_workspace(client), text="Use freight. Show total freight_charge grouped by the carrier's market name.")
    assert result["pending"] is None
    run = result["run_history"][-1]
    assert run["status"] == "done", run["error"]
    assert sorted(run["result"]["rows"]) == [["North", 43], ["South", 7]]


def test_calendar_dimension_is_computed_from_the_date_column(scripted_model):
    path = create_database("registry")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE registrations (id INTEGER PRIMARY KEY, registered_on TEXT NOT NULL);
            INSERT INTO registrations VALUES (1, '2026-01-25'), (2, '2026-02-25'), (3, '2026-02-26');
        """)
    sql = ("SELECT STRFTIME('%Y-%m', registered_on) AS month, COUNT(*) AS registrations "
           "FROM registrations GROUP BY 1 ORDER BY month")
    model = scripted_model([
        *v2_interp("Show the count of registrations by calendar month of registered_on."),
        PlanResult(requested_entity="registrations", steps=[Step(
            id=1, kind="sql", description="Count registrations by the calendar month of registered_on.",
            group_by=[ReadColumn(table="registrations", column="month")],
            aggregates=[ReadAggregate(function="COUNT", table="registrations", column="*")],
        )]),
        SqlResult(statements=[sql]),
    ])
    with client_for(model) as client:
        session = _turn(client, open_workspace(client), text="Use registry. Show the count of registrations by calendar month of registered_on.")
    run = session["run_history"][-1]
    assert run["status"] == "done", run["error"]
    assert run["result"]["rows"] == [["2026-01", 1], ["2026-02", 2]]


def test_all_tied_months_allow_a_projected_count_without_an_inferred_sort(scripted_model):
    path = create_database("registry")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE registrations (registered_on TEXT NOT NULL);
            INSERT INTO registrations VALUES ('2026-01-25'), ('2026-02-25');
        """)
    sql = ("WITH months AS (SELECT STRFTIME('%Y-%m', registered_on) AS month, COUNT(*) AS n "
           "FROM registrations GROUP BY 1) SELECT month, n FROM months WHERE n = (SELECT MAX(n) FROM months)")
    model = scripted_model([*v2_interp("Which calendar month had the most registrations?"), PlanResult(steps=[Step(
        id=1, kind="sql", description="Return the months with the most registrations.", target_entity="registrations",
        aggregates=[ReadAggregate(table="registrations", column="*", function="COUNT")],
        order_by=[ReadOrderKey(table="registrations", column="COUNT(*)", direction="DESC")],
    )]), SqlResult(statements=[sql])])
    with client_for(model) as client:
        session = _turn(client, open_workspace(client), text=(
            "Use registry. Which calendar month had the most registrations? "
            "Return the YYYY-MM month from registered_on and the count, including every month tied for first."
        ))
    run = session["run_history"][-1]
    assert run["status"] == "done", run["error"]
    assert sorted(run["result"]["rows"]) == [["2026-01", 1], ["2026-02", 1]]


def test_read_recovers_from_a_planner_database_selection_step(scripted_model):
    path = create_database("registry")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE registrations (status TEXT NOT NULL);
            INSERT INTO registrations VALUES ('ready'), ('pending');
        """)
    model = scripted_model([
        *v2_interp("Count registrations with status = 'ready'."),
        PlanResult(steps=[Step(id=1, kind="select_database", target_db="registry", description="Select registry")]),
        SqlResult(statements=["SELECT COUNT(*) AS total FROM registrations WHERE status = 'ready'"]),
    ])
    with client_for(model) as client:
        session = _turn(client, open_workspace(client), text="Use registry. Count registrations with status = 'ready'.")
    run = session["run_history"][-1]
    assert run["status"] == "done", run["error"]
    assert run["result"]["rows"] == [[1]]


def test_distinct_actor_count_keeps_eligibility_in_one_sql_result(scripted_model):
    path = create_database("registry")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE entries (operator_id INTEGER, registered_on TEXT NOT NULL);
            INSERT INTO entries VALUES (1, '2026-01-18'), (1, '2026-01-20'), (2, '2026-01-20'),
                                       (NULL, '2026-01-18'), (NULL, '2026-01-20');
        """)
    eligible = "SELECT operator_id FROM entries GROUP BY operator_id HAVING COUNT(DISTINCT registered_on) >= 2"
    correct = f"SELECT COUNT(operator_id) AS operator_count FROM ({eligible})"
    model = scripted_model([*v2_interp("How many distinct operators made entries on at least two different dates?"), PlanResult(steps=[Step(
        id=1, kind="sql", target_entity="entries", description="Find each operator with entries on multiple dates.",
        group_by=[ReadColumn(table="entries", column="operator_id")],
        aggregates=[ReadAggregate(table="entries", column="*", function="COUNT")],
    )]), SqlResult(statements=[eligible]), SqlResult(statements=[correct])])
    with client_for(model) as client:
        session = _turn(client, open_workspace(client), text=(
            "Use registry. How many distinct operators made entries on at least two different dates?"
        ))
    run = session["run_history"][-1]
    assert run["status"] == "done", run["error"]
    assert run["validated_sql"] == [correct]
    assert run["result"]["rows"] == [[1]]


def test_category_is_grounded_before_generating_a_nested_eligibility_query(scripted_model):
    path = create_database("lab")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE stations(id INTEGER PRIMARY KEY, station_code TEXT UNIQUE);
            CREATE TABLE readings(station_id INTEGER REFERENCES stations(id), instrument_id INTEGER,
                                  stage TEXT NOT NULL, outcome TEXT NOT NULL);
            INSERT INTO stations VALUES (1, 'A'), (2, 'B');
            INSERT INTO readings VALUES (1, 10, 'warmup', 'accepted'), (1, 10, 'pulse', 'accepted'),
                                        (2, 11, 'pulse', 'rejected'), (2, 11, 'warmup', 'rejected');
        """)
    sql = ("SELECT s.station_code FROM stations s WHERE EXISTS (SELECT 1 FROM readings r "
           "WHERE r.station_id = s.id AND r.outcome = 'accepted' GROUP BY r.instrument_id HAVING COUNT(*) >= 2) "
           "ORDER BY s.station_code")
    model = scripted_model([*v2_interp("List station_code for stations where an instrument had at least two accepted readings."), PlanResult(steps=[Step(
        id=1, kind="sql", target_entity="stations", description="Filter stage to accepted and group per instrument.",
        group_by=[ReadColumn(table="readings", column="instrument_id"), ReadColumn(table="stations", column="station_code")],
        predicates=[ReadPredicate(table="readings", column="stage", operator="=", value="accepted")],
    )]), SqlResult(statements=[sql])])
    with client_for(model) as client:
        session = _turn(client, open_workspace(client), text=(
            "Use lab. List station_code for stations where an instrument had at least two accepted readings. "
            "Sort by station_code ascending."
        ))
    run = session["run_history"][-1]
    assert run["status"] == "done", run["error"]
    assert run["result"]["rows"] == [["A"]]
    payload = next(data for schema, data in model.calls if schema is SqlResult)
    assert payload["step"]["predicates"] == [
        {"table": "readings", "column": "outcome", "operator": "=", "value": "accepted"},
    ]


def test_named_outcome_is_grounded_when_the_planner_omits_the_predicate(scripted_model):
    path = create_database("lab")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE stations(id INTEGER PRIMARY KEY, station_code TEXT UNIQUE);
            CREATE TABLE readings(station_id INTEGER REFERENCES stations(id), instrument_id INTEGER,
                                  stage TEXT NOT NULL, outcome TEXT NOT NULL);
            INSERT INTO stations VALUES (1, 'A'), (2, 'B');
            INSERT INTO readings VALUES (1, 10, 'warmup', 'accepted'), (1, 10, 'pulse', 'accepted'),
                                        (2, 11, 'pulse', 'rejected'), (2, 11, 'warmup', 'rejected');
        """)
    sql = ("SELECT s.station_code FROM stations s WHERE EXISTS (SELECT 1 FROM readings r "
           "WHERE r.station_id = s.id AND r.outcome = 'accepted' GROUP BY r.instrument_id HAVING COUNT(*) >= 2) "
           "ORDER BY s.station_code")
    model = scripted_model([*v2_interp("List station_code for stations where an instrument had at least two accepted readings."), PlanResult(steps=[Step(
        id=1, kind="sql", target_entity="stations",
        description="List stations where an instrument had at least two accepted readings.",
        group_by=[ReadColumn(table="stations", column="station_code")],
    )]), SqlResult(statements=[sql])])
    with client_for(model) as client:
        session = _turn(client, open_workspace(client), text=(
            "Use lab. List station_code for stations where an instrument had at least two accepted readings. "
            "Sort by station_code ascending."
        ))
    run = session["run_history"][-1]
    assert run["status"] == "done", run["error"]
    assert run["result"]["rows"] == [["A"]]
    payload = next(data for schema, data in model.calls if schema is SqlResult)
    assert payload["step"]["predicates"] == [
        {"table": "readings", "column": "outcome", "operator": "=", "value": "accepted"},
    ]


@pytest.mark.parametrize('include_inspection,repeat_question', [(False, False), (True, False), (True, True)])
def test_format_question_on_a_visible_column_is_inspected_instead_of_asked(scripted_model, include_inspection, repeat_question):
    path = create_database("lab")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE stations(id INTEGER PRIMARY KEY, station_code TEXT UNIQUE);
            CREATE TABLE readings(station_id INTEGER REFERENCES stations(id), outcome TEXT NOT NULL,
                                  recorded_at TEXT NOT NULL);
            INSERT INTO stations VALUES (1, 'A'), (2, 'B');
            INSERT INTO readings VALUES (1, 'accepted', '2026-10-05 10:00:00'),
                                        (2, 'accepted', '2026-09-05 10:00:00');
        """)
    sql = ("SELECT s.station_code FROM stations s WHERE EXISTS (SELECT 1 FROM readings r "
           "WHERE r.station_id = s.id AND r.outcome = 'accepted' "
           "AND r.recorded_at >= '2026-10-01' AND r.recorded_at < '2026-11-01') ORDER BY s.station_code")
    question = "Can you confirm the format of the recorded_at values in readings?"
    inspection = ColumnInspection(table='readings', column='recorded_at')
    model = scripted_model([
        *v2_interp("List station_code for stations with an accepted reading in October 2026."),
        PlanResult(questions=[question], inspect_columns=[inspection] if include_inspection else []),
        PlanResult(questions=[question]) if repeat_question else PlanResult(steps=[Step(
            id=1, kind="sql", target_entity="stations",
            description="List stations with an accepted October 2026 reading.",
            predicates=[ReadPredicate(table="readings", column="outcome", operator="=", value="accepted")],
        )]),
        SqlResult(statements=[sql]),
    ])
    with client_for(model) as client:
        session = _turn(client, open_workspace(client), text=(
            "Use lab. List station_code for stations with an accepted reading in October 2026. "
            "Sort by station_code ascending."
        ))
    assert not session['pending']
    run = session["run_history"][-1]
    assert run["status"] == "done", run["error"]
    assert run["result"]["rows"] == [["A"]]
    assert sum(schema is PlanResult for schema, _ in model.calls) == 2
    observations = next(body['column_observations'] for kind, body in model.calls if kind is SqlResult)
    expected_columns = ['recorded_at', 'outcome'] if repeat_question else ['recorded_at']
    assert [item['column'] for item in observations] == expected_columns
    assert run['counters']['value_inspections'] == len(expected_columns)


@pytest.mark.parametrize("question,inspect", [
    ("What is the stored format of the stamp values?", True),
    ("Can you confirm whether recorded_at is the billing date I should use?", False),
    ("What format should I display recorded_at in?", False),
])
def test_inspect_only_questions_about_stored_data(question, inspect):
    schema = {"records": {"kind": "table", "columns": [{"name": "stamp"}, {"name": "recorded_at"}]}}
    inspections, remaining = _inspectable_format_questions(PlanResult(questions=[question]), schema)
    assert [item.column for item in inspections] == (["stamp"] if inspect else [])
    assert remaining == ([] if inspect else [question])


def test_literal_status_question_uses_scoped_value_inspection(scripted_model):
    path = create_database("deliveries")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE loads (id INTEGER PRIMARY KEY, state TEXT);
            CREATE TABLE audits (state TEXT);
            INSERT INTO loads VALUES (1, 'DELIVERED'), (2, 'held');
        """)
    sql = "SELECT id FROM loads WHERE state = 'DELIVERED'"
    model = scripted_model([
        *v2_interp("List ids for delivered loads."),
        PlanResult(questions=['What value in the loads.state column indicates a load was delivered (e.g., "delivered")?']),
        PlanResult(steps=[Step(id=1, kind="sql", description="List delivered load ids", target_entity="loads",
                               predicates=[ReadPredicate(table="loads", column="state", operator="=", value="DELIVERED")])]),
        SqlResult(statements=[sql]),
    ])
    with client_for(model) as client:
        session = _turn(client, open_workspace(client), text="Use deliveries. List ids for delivered loads.")

    assert session["pending"] is None
    assert session["run_history"][-1]["result"]["rows"] == [[1]]
    observations = [body.get("column_observations") for kind, body in model.calls if kind is PlanResult][-1]
    assert [(obs["table"], obs["column"], obs["values"]) for obs in observations] == [("loads", "state", ["DELIVERED"])]


def test_status_question_without_example_inspects_the_named_outcome():
    schema = {"entries": {"kind": "table", "columns": [{"name": "disposition"}, {"name": "points"}]}}
    question = "What value in the entries.disposition column indicates a verified entry?"
    inspections, remaining = _inspectable_format_questions(
        PlanResult(questions=[question]), schema, "Keep each club's verified entry for a puzzle.")
    assert [(item.table, item.column, item.match_values) for item in inspections] == [("entries", "disposition", ["verified"])]
    assert remaining == []


@pytest.mark.parametrize("request_text,stored,predicates", [
    ("List ids from accepted tickets.", "A", []),
    ("List ids excluding accepted tickets.", "accepted", []),
    ("List ids from pending or accepted tickets.", "accepted", []),
    ("List ids from accepted tickets. Accepted is encoded as A.", "A", ["A"]),
])
def test_outcome_adjectives_do_not_invent_an_affirmative_status(request_text, stored, predicates, scripted_model):
    path = create_database("desk")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE tickets(id INTEGER PRIMARY KEY, status TEXT)")
        conn.execute("INSERT INTO tickets VALUES (1, ?)", (stored,))
    step = Step(id=1, kind="sql", target_entity="tickets", description="Read ticket ids.", predicates=[
        ReadPredicate(table="tickets", column="status", operator="=", value=value) for value in predicates
    ])
    model = scripted_model([*v2_interp(request_text), PlanResult(steps=[step]), SqlResult(statements=["SELECT id FROM tickets WHERE status = 'A'"])])
    with client_for(model) as client:
        _turn(client, open_workspace(client), text="Use desk. " + request_text)
    payload = next(data for schema, data in model.calls if schema is SqlResult)
    assert [p["value"] for p in payload["step"]["predicates"]] == predicates


def test_movielens_release_year_uses_the_documented_title_suffix(scripted_model):
    path = create_database("movielens_32m")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE movies (movieId INTEGER PRIMARY KEY, title TEXT, genres TEXT);
            CREATE TABLE ratings (movieId INTEGER REFERENCES movies(movieId), userId INTEGER, rating REAL, rated_on TEXT);
            INSERT INTO movies VALUES (1, 'First (1994)', 'Drama'), (2, '(1994) in the title (2005)', 'Drama'),
                                      (3, 'Other (1994)', 'Action');
            INSERT INTO ratings VALUES (1, 1, 3.5, '2000-01-01'), (1, 1, 4.0, '2000-01-02'),
                                       (2, 2, 5.0, '1994-01-10'), (3, 3, NULL, '2025-01-01'),
                                       (3, NULL, 5.0, '2025-01-15');
        """)
    (config.WORKSPACE_DIR / "trusted_metrics.json").write_text(json.dumps([{
        "database": "movielens_32m", "term": "release year", "aliases": ["released in"],
        "formula": "movies.title LIKE '%(YYYY)'",
    }]), encoding="utf-8")
    query = "SELECT COUNT(DISTINCT r.userId) AS distinct_users FROM ratings r JOIN movies m ON m.movieId = r.movieId"
    model = scripted_model([
        *v2_interp("How many distinct users rated a movie released in 1994?", entity="ratings"),
        PlanResult(requested_entity="ratings", steps=[Step(
            id=1, kind="sql", target_entity="ratings", expected_grain="scalar",
            description="Count distinct users for the requested catalog year.",
            aggregates=[ReadAggregate(table="ratings", column="userId", function="COUNT", distinct=True)],
        )]),
        SqlResult(statements=[query + " WHERE r.rated_on LIKE '1994-%'"]),
        SqlResult(statements=[query + " WHERE m.title LIKE '%(1994)'"]),
    ])
    with client_for(model) as client:
        session = _turn(client, open_workspace(client), text="Use movielens_32m. How many distinct users rated a movie released in 1994?")
    assert session["pending"] is None
    run = session["run_history"][-1]
    assert run["status"] == "done", run["error"]
    assert run["result"]["rows"] == [[2]]
    assert sum(schema is SqlResult for schema, _ in model.calls) == 2
    assert any("%(YYYY)" in json.dumps(payload) for _, payload in model.calls)


def test_catalog_lookalike_does_not_establish_a_title_encoding(scripted_model):
    path = create_database('local_archive')
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript('''CREATE TABLE movies(movieId INTEGER PRIMARY KEY, title TEXT);
            CREATE TABLE ratings(movieId INTEGER REFERENCES movies(movieId), userId INTEGER);
            INSERT INTO movies VALUES(1, 'Title (1994)'); INSERT INTO ratings VALUES(1, 7);''')
    request = 'How many distinct users rated a movie released in 1994?'
    plan = PlanResult(requested_entity='ratings', steps=[Step(id=1, kind='sql', target_entity='ratings',
                      description='Count distinct users.', expected_grain='scalar')])
    model = scripted_model([*v2_interp(request, entity='ratings'), plan,
                            SqlResult(statements=["SELECT COUNT(DISTINCT userId) FROM ratings JOIN movies USING(movieId) "
                                                  "WHERE title LIKE '%(1994)'"]),
                            SqlResult(cannot_do_reason='The archive does not document a release year.')])
    with client_for(model) as client:
        result = _turn(client, open_workspace(client), text=f'Use local_archive. {request}')
    run = result['run_history'][-1]
    assert run['execution_status'] == 'cannot_answer'
    assert not run['result_sets']


@pytest.mark.parametrize(('extra', 'heading'), [('', 'count_distinct_badge'), (' Label it june_badges.', 'june_badges')])
def test_scalar_distinct_count_heading_is_stable_unless_named(scripted_model, extra, heading):
    path = create_database('workshop')
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("CREATE TABLE arrivals(badge INTEGER, shift TEXT); "
                           "INSERT INTO arrivals VALUES(8, 'late'), (8, 'late'), (9, 'early'), (NULL, 'late');")
    request = 'How many distinct badges had a late shift?' + extra
    step = Step(id=1, kind='sql', target_entity='arrivals', expected_grain='scalar', description=request,
                aggregates=[ReadAggregate(table='arrivals', column='badge', function='COUNT', distinct=True)],
                predicates=[ReadPredicate(table='arrivals', column='shift', operator='=', value='late')])
    model = scripted_model([*v2_interp(request, entity='arrivals'), PlanResult(steps=[step]), SqlResult(statements=[
        "SELECT COUNT(DISTINCT a.badge) AS june_badges FROM arrivals a WHERE a.shift = 'late'"])])
    with client_for(model) as client:
        view = _turn(client, open_workspace(client), text='Use workshop. ' + request)
    run = view['run_history'][-1]
    assert run['status'] == 'done', run['error']
    assert run['result']['columns'] == [heading] and run['result']['rows'] == [[1]]


@pytest.mark.parametrize('requested_entity', ['stations', None])
def test_reader_outage_planner_grounds_a_rank_on_the_parent_key(monkeypatch, scripted_model, requested_entity):
    path = create_database('weather')
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript('''CREATE TABLE stations(id INTEGER PRIMARY KEY, name TEXT);
            CREATE TABLE labels(station_id INTEGER REFERENCES stations(id), token TEXT);
            CREATE TABLE readings(station_id INTEGER REFERENCES stations(id), temperature REAL);
            INSERT INTO stations VALUES(1,'Twin'),(2,'Twin'),(3,'North');
            INSERT INTO labels VALUES(1,'AIR'),(1,'AIR'),(2,'AIR'),(3,'FAIR');
            INSERT INTO readings VALUES(1,12), (2,8), (2,NULL), (3,90), (3,90);''')
    request = ("Which monitoring station with at least 2 readings has the highest average temperature? "
               "Include only stations with labels.token = 'AIR'.")
    step = Step(id=1, kind='sql', target_entity='stations', expected_grain='per_entity', description=request,
                predicates=[ReadPredicate(table='labels', column='token', operator='=', value='AIR')],
                group_by=[ReadColumn(table='labels', column='station_id')],
                aggregates=[ReadAggregate(table='readings', column='temperature', function='AVG')],
                order_by=[ReadOrderKey(table='readings', column='temperature', function='AVG', direction='DESC')], limit=1)
    draft = ("SELECT s.id,s.name,AVG(r.temperature) AS avg_temperature FROM stations s "
             "JOIN readings r ON r.station_id=s.id WHERE EXISTS(SELECT 1 FROM labels l "
             "WHERE l.station_id=s.id AND l.token='AIR') GROUP BY s.id,s.name HAVING COUNT(*)>=2 "
             "ORDER BY avg_temperature DESC,s.id LIMIT 1")
    monkeypatch.setattr('agent.nodes.dual_interpret.invoke_structured', lambda *a, **kw: (None, a[4]+1, 'timeout', None))
    model = scripted_model([PlanResult(requested_entity=requested_entity, steps=[step]), SqlResult(statements=[draft])])
    with client_for(model) as client:
        view = _turn(client, open_workspace(client), text='Use weather. ' + request)
    sql = next(ctx for kind, ctx in model.calls if kind is SqlResult)
    assert sql['step']['group_by'] == [{'table': 'stations', 'column': 'id'}]
    run = view['run_history'][-1]
    assert run['status'] == 'done', run['error']
    assert run['result']['rows'] == [[2, 'Twin', 8.0]]


def test_catalog_prefix_rejects_the_plausible_suffix_before_execution(scripted_model):
    path = create_database('library')
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript('''CREATE TABLE editions(id INTEGER PRIMARY KEY, label TEXT);
            CREATE TABLE visits(edition_id INTEGER REFERENCES editions(id), visitor_id INTEGER);
            INSERT INTO editions VALUES (1,'Y[2021] C'), (2,'A (2021)');
            INSERT INTO visits VALUES(1,7), (1,8), (2,9);''')
    (config.WORKSPACE_DIR / 'trusted_metrics.json').write_text(json.dumps([
        {'database': 'library', 'term': 'published in', 'formula': "editions.label LIKE 'Y[YYYY] %'"}
    ]), encoding='utf8')
    request = 'How many distinct visitors visited an edition published in 2021?'
    sql = 'SELECT COUNT(DISTINCT visitor_id) FROM visits JOIN editions ON editions.id = visits.edition_id WHERE label LIKE '
    model = scripted_model([*v2_interp(request, entity='visits'), PlanResult(requested_entity='visits', steps=[Step(
        id=1, kind='sql', target_entity='visits', expected_grain='scalar', description='Count distinct visitors.')]),
        SqlResult(statements=[sql + "'%(2021)'"]), SqlResult(statements=[sql + "'Y[2021] %'"])])
    with client_for(model) as client:
        run = _turn(client, open_workspace(client), text='Use library. ' + request)['run_history'][-1]
    assert run['status'] == 'done', run['error']
    assert run['result']['rows'] == [[2]]
    assert run['result']['columns'] == ['count_distinct_visitor_id']
    assert run['validated_sql'] == [
        'SELECT COUNT(DISTINCT visitor_id) AS "count_distinct_visitor_id" FROM visits '
        "JOIN editions ON editions.id = visits.edition_id WHERE label LIKE 'Y[2021] %'"
    ]
