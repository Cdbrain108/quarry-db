from contextlib import closing
import sqlite3

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from sqlglot import parse_one

from agent.evidence import verify_sql_evidence
from agent.graph import build_graph, thread_config
from agent.schemas import IntentResult, PlanResult, SqlResult, Step
from agent.state import new_turn_state
from db.inspector import get_schema
from db.manager import create_database
from tests.conftest import v2_interp


@pytest.fixture
def shop():
    path = create_database("shop")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, region TEXT, amount INTEGER)")
        conn.executemany("INSERT INTO orders VALUES (?, ?, ?)", [(1, "East", 10), (2, "West", 40), (3, "East", 90)])
    return path


def test_read_retries_extra_statements_and_unrequested_ids(shop, scripted_model):
    correct = "SELECT COUNT(*) FROM orders WHERE region = 'East'"
    model = scripted_model([
        *v2_interp("Count orders where region is 'East'."),
        PlanResult(steps=[Step(id=1, kind="sql", description="Count East region orders.")]),
        SqlResult(statements=[correct, "SELECT COUNT(*) FROM orders WHERE id = 0"]),
        SqlResult(statements=["SELECT COUNT(*) FROM orders WHERE region = 'East' AND id = 0"]),
        SqlResult(statements=[correct]),
    ])
    graph = build_graph(InMemorySaver(), model)
    result = graph.invoke(new_turn_state("Use shop. Count orders where region is 'East'.", "shop"), thread_config("read-repairs"))

    assert result["execution_status"] == "done"
    assert result["step_sql"] == [correct]
    assert result["results"]["rows"] == [[2]]
    assert [payload["attempt"] for schema, payload in model.calls if schema is SqlResult] == [1, 2, 3]


def test_requested_id_is_a_valid_filter(shop):
    state = {"intent": "data_question", "user_request": "Find the order with ID 3.", "plan": [{}]}
    schema = get_schema(shop)
    valid, error = verify_sql_evidence([parse_one("SELECT * FROM orders WHERE id = 3")], schema, state)
    assert valid, error


@pytest.mark.parametrize('condition,valid', [
    ('a.closed > b.opened AND b.closed > a.opened', True),
    ('b.opened < a.closed AND a.opened < b.closed', True),
    ('MAX(a.opened,b.opened) < MIN(a.closed,b.closed)', True),
    ('a.closed >= b.opened AND b.closed > a.opened', False),
    ('MAX(a.opened,b.opened) <= MIN(a.closed,b.closed)', False),
    ('a.closed > b.opened', False),
    ('a.closed > b.opened AND b.closed > a.opened AND b.serial < 0', False),
])
def test_pair_overlap_excludes_touching_and_unrequested_key_bounds(condition, valid):
    schema = {'leases': {'kind': 'table', 'columns': [{'name': 'serial', 'type': 'INTEGER', 'pk': 1},
                                                       {'name': 'opened'}, {'name': 'closed'}]}}
    request = 'List overlapping pairs of leases. Touching endpoints are fine. Put the smaller serial first.'
    query = f'SELECT a.serial, b.serial FROM leases a JOIN leases b ON a.serial < b.serial AND {condition} ORDER BY 1,2'
    accepted, error = verify_sql_evidence([parse_one(query, read='sqlite')], schema, {'intent': 'data_question', 'user_request': request})
    assert accepted == valid, error
    if valid:
        with closing(sqlite3.connect(':memory:')) as conn:
            conn.executescript('CREATE TABLE leases(serial, opened, closed); INSERT INTO leases VALUES (5,1,3),(7,3,6),(9,2,4);')
            assert conn.execute(query).fetchall() == [(5, 9), (7, 9)]


def test_year_filter_does_not_drop_midnight_or_later_on_the_final_day():
    schema = {'shipments': {'kind': 'table', 'columns': [{'name': 'dispatched_at', 'type': 'TIMESTAMP'}]}}
    request = 'How many shipments were dispatched in 2028?'
    query = "SELECT COUNT(*) FROM shipments WHERE dispatched_at >= '2028-01-01' AND dispatched_at < "
    state = {'intent': 'data_question', 'user_request': request}
    for end, valid in [('2028-12-31', False), ('2029-01-01', True)]:
        accepted, error = verify_sql_evidence([parse_one(query + repr(end))], schema, state)
        assert accepted == valid, error
    explicit = {**state, 'user_request': 'Count shipments from 2028-01-01 but before 2028-12-31.'}
    assert verify_sql_evidence([parse_one(query + "'2028-12-31'")], schema, explicit)[0]


def test_peak_use_requires_both_named_interval_endpoints(scripted_model):
    from agent.schemas import ReadReview, RequirementFinding

    path = create_database('network')
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript('''CREATE TABLE leases(port TEXT, opened INT, closed INT);
            INSERT INTO leases VALUES ('A',1,5), ('A',1,4), ('B',3,5), ('C',5,7);''')
    request = ('Show the maximum number of different ports active at one instant. '
               'opened is inclusive and closed exclusive.')
    starts = ('SELECT MAX(n) AS peak FROM (SELECT COUNT(DISTINCT port) AS n FROM leases GROUP BY opened)')
    membership = 'l.opened <= p.t AND l.closed > p.t'
    valid = ('WITH points AS (SELECT DISTINCT opened AS t FROM leases) '
             'SELECT MAX((SELECT COUNT(DISTINCT l.port) FROM leases l WHERE ' + membership + ')) AS peak FROM points p')
    model = scripted_model([*v2_interp(request), PlanResult(steps=[Step(id=1, kind='sql', description=request)]),
                            SqlResult(statements=[starts]), SqlResult(statements=[valid]), ReadReview(findings=[
                                RequirementFinding(index=1, outcome='supported', detail='Membership at the same instant.',
                                                   sql_fragment=membership)])])
    result = build_graph(InMemorySaver(), model).invoke(new_turn_state('Use network. ' + request, None),
                                                        thread_config('interval-membership'))
    assert result['execution_status'] == 'done', result.get('last_error')
    assert result['step_sql'] == [valid] and result['actual_engine_sql'] == [valid]
    assert result['results']['result_sets'][0]['rows'] == [[2]]
    assert result['telemetry']['counters']['data_statements'] == 1
    reviews = [body for schema, body in model.calls if schema is ReadReview]
    assert len(reviews) == 1 and reviews[0]['sql'] == valid
    assert {c['column'] for c in reviews[0]['requirements'][0]['columns']} == {'opened', 'closed'}


def test_interval_peak_keeps_idle_groups_and_rejects_arbitrary_group_member():
    schema = {'leases': {'kind': 'table', 'columns': [{'name': c} for c in ('zone', 'port', 'opened', 'closed')]},
              'zones': {'kind': 'table', 'columns': [{'name': 'name', 'pk': 1}]}}
    request = ('For each zone, show peak active ports at one instant, including idle zones. '
               'opened is inclusive and closed exclusive.')
    state = {'intent': 'data_question', 'user_request': request}
    points = 'SELECT DISTINCT zone, opened AS t FROM leases'
    levels = (f'SELECT p.zone, p.t, COUNT(DISTINCT l.port) AS n FROM ({points}) p JOIN leases l '
              'ON l.zone = p.zone AND l.opened <= p.t AND l.closed > p.t GROUP BY p.zone, p.t')
    valid = (f'SELECT z.name, COALESCE(MAX(s.n), 0) AS peak FROM zones z LEFT JOIN ({levels}) s '
             'ON s.zone = z.name GROUP BY z.name ORDER BY z.name')
    # Both boundaries occur in this variant, but the outer join takes an arbitrary port from the group.
    arbitrary = valid.replace('p.t, COUNT', 'l.port, COUNT').replace('s.zone = z.name', 's.port = z.name')
    assert not verify_sql_evidence([parse_one(arbitrary)], schema, state)[0]
    ok, reason = verify_sql_evidence([parse_one(valid)], schema, state)
    assert ok, reason
    with closing(sqlite3.connect(':memory:')) as conn:
        conn.executescript("""CREATE TABLE leases(zone, port, opened, closed); CREATE TABLE zones(name PRIMARY KEY);
            INSERT INTO zones VALUES ('busy'), ('idle'); INSERT INTO leases VALUES
            ('busy', 'a', 0, 3), ('busy', 'a', 1, 4), ('busy', 'b', 2, 4), ('busy', 'c', 4, 5);""")
        assert conn.execute(valid).fetchall() == [('busy', 2), ('idle', 0)]


def test_absence_count_uses_verified_import_key(school, scripted_model):
    with closing(sqlite3.connect(school)) as conn, conn:
        conn.executescript('''CREATE TABLE devices(device_id INTEGER); CREATE TABLE visits(device_id INTEGER, status TEXT);
            INSERT INTO devices VALUES (10), (20), (30); INSERT INTO visits VALUES (10, 'cancelled'), (20, 'final');''')
    request = "How many devices have never received a visit with status = 'final'?"
    step = Step(id=1, kind='sql', description='Count devices without a qualifying visit.',
                aggregates=[{'table': 'devices', 'column': '*', 'function': 'COUNT'}],
                predicates=[{'table': 'visits', 'column': 'device_id', 'operator': '=', 'value': 'devices.device_id'}])
    count = 'SELECT COUNT(*) FROM devices d WHERE NOT EXISTS (SELECT 1 FROM visits v WHERE '
    valid = count + "v.device_id = d.device_id AND v.status = 'final')"
    model = scripted_model([*v2_interp(request), PlanResult(steps=[step]),
                            SqlResult(statements=[count + "v.status = 'final')"]),
                            SqlResult(statements=[count + 'v.device_id = d.device_id)']), SqlResult(statements=[valid])])
    result = build_graph(InMemorySaver(), model).invoke(new_turn_state('Use school. ' + request, None),
                                                        thread_config('imported-absence-count'))
    assert result['execution_status'] == 'done', result.get('last_error')
    assert result['results']['rows'] == [[2]] and result['step_sql'] == [valid]
    assert result['telemetry']['counters']['data_statements'] == 1
    assert any(item['source'] == 'verified_key' for item in result['evidence_ledger'])


@pytest.mark.parametrize('request_text,target,condition,valid', [
    ('List edition labels.', 'archive', "label LIKE '%(2031)'", False),
    ('Which editions were published in 2031?', None, "label LIKE '%(2031)'", False),
    ('Which editions were published in 2031?', 'archive', "label LIKE '%(2031)'", False),
    ('Which editions were published in 2031?', 'archive', "label LIKE '%(2031)' OR label IS NULL", False),
    ('Which editions were published in 2031?', 'archive', "LOWER(label) LIKE '%(2031)'", False),
    ('Which editions were published in 2031?', 'archive', "published_on LIKE '2030-%'", False),
    ('Which editions were published in 2031?', 'archive', "published_on LIKE '%(2031)'", False),
    ('Which editions were published in 2031?', 'archive', "published_on LIKE '2031-%'", True),
    ("List editions whose label starts with '2031'.", 'archive', "label LIKE '2031%'", True),
    ("List editions whose label starts with '2031'.", 'archive', "label LIKE '%2031'", False),
    ("List labels that match 'AB2031%'.", 'archive', "label LIKE 'AB2031%'", True),
])
def test_year_like_filter_requires_grounding(request_text, target, condition, valid):
    schema = {'editions': {'kind': 'table', 'columns': [
        {'name': 'label', 'type': 'TEXT'}, {'name': 'published_on', 'type': 'DATE'},
    ]}}
    state = {'intent': 'data_question', 'user_request': request_text, 'target_db': target}
    accepted, reason = verify_sql_evidence([parse_one(f'SELECT label FROM editions WHERE {condition}')], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize('prior_source,read_result,operator,valid', [
    ('archive', True, 'LIKE', True),
    ('archive', True, 'NOT LIKE', False),
    ('archive', False, 'LIKE', False),
    ('other_archive', True, 'LIKE', False),
])
def test_year_like_filter_can_reuse_the_executed_predicate_on_the_same_source(prior_source, read_result, operator, valid):
    schema = {'editions': {'kind': 'table', 'columns': [{'name': 'label', 'type': 'TEXT'}]}}
    query = "SELECT label FROM editions WHERE label LIKE '%(2031)'"
    state = {
        'intent': 'data_question', 'user_request': 'List edition labels with the same filters.', 'target_db': 'archive',
        'prior_run': {'database': prior_source, 'read_result': read_result, 'reuse_filters': True, 'validated_sql': [query]},
    }
    sql = f"SELECT label FROM editions WHERE label {operator} '%(2031)'"
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize('named,heading', [('', 'sum_amount'), (' Label it gross.', 'gross')])
def test_grouped_total_heading_uses_the_named_source_column(shop, named, heading):
    from agent.nodes.static_check import static_check

    request = 'Show total amount by region.' + named
    schema = get_schema(shop)
    state = new_turn_state(request, 'shop')
    state.update(intent='data_question', schema=schema, plan=[{}], current_sql=[
        'SELECT region, SUM(amount) AS amt FROM orders GROUP BY region ORDER BY region',
    ])
    checked = static_check(state)
    assert not checked.get('last_error'), checked
    query, = checked.get('current_sql', state['current_sql'])
    with closing(sqlite3.connect(shop)) as conn:
        cursor = conn.execute(query)
        assert [col[0] for col in cursor.description] == ['region', heading]
        assert cursor.fetchall() == [('East', 100), ('West', 40)]


@pytest.mark.parametrize('fragment', ['Only orders with amount above 20.', 'Only orders placed in April 2026.'])
def test_filter_fragment_keeps_prior_grain_even_without_a_reader_spec(shop, scripted_model, fragment):
    from agent.nodes.intent import intent_check

    previous = 'SELECT region, SUM(amount) FROM orders GROUP BY region'
    run = {'run_id': 'by-region', 'database': 'shop', 'risk': 'read', 'status': 'done',
           'actual_engine_sql': [previous], 'validated_sql': [previous],
           'result_sets': [{'columns': ['region', 'SUM(amount)'], 'rows': [['East', 100], ['West', 40]]}]}
    state = new_turn_state(fragment, 'shop', run_history=[run])
    intent = intent_check(state, scripted_model([IntentResult(intent='data_question')]))
    assert intent['referenced_run_ids'] == ['by-region']
    assert intent['prior_run']['filter_refinement']
    if 'April' in fragment:
        with closing(sqlite3.connect(shop)) as conn, conn:
            conn.execute('ALTER TABLE orders ADD COLUMN placed_at DATE')
        state.update(intent, target_db='shop', plan=[{}])
        where = " FROM orders WHERE placed_at >= '2026-04-01' AND placed_at < '2026-05-01' GROUP BY region"
        for select, valid in [('SELECT region, SUM(amount)', True), ('SELECT region, MAX(amount)', False)]:
            accepted, reason = verify_sql_evidence([parse_one(select + where)], get_schema(shop), state)
            assert accepted == valid, reason
        return
    step = {'target_entity': 'orders', 'predicates': [{'table': 'orders', 'column': 'amount', 'operator': '>', 'value': 20}]}
    state.update(intent, target_db='shop', plan=[step])
    schema = get_schema(shop)
    for sql, valid in [
        ('SELECT * FROM orders WHERE amount > 20', False),
        ('SELECT region, MAX(amount) FROM orders WHERE amount > 20 GROUP BY region', False),
        ('SELECT region, SUM(amount) FROM orders WHERE amount > 20 GROUP BY region, id', False),
        ('SELECT o.region, SUM(o.amount) AS total FROM orders o WHERE o.amount > 20 GROUP BY o.region', True),
    ]:
        accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
        assert accepted == valid, (sql, reason)


def test_date_filter_preserves_a_prior_row_product_despite_lossy_plan(shop, scripted_model, monkeypatch):
    from agent.nodes.intent import intent_check

    with closing(sqlite3.connect(shop)) as conn, conn:
        conn.executescript('''
            CREATE TABLE items (item_id INTEGER PRIMARY KEY, category TEXT, unit_price REAL);
            ALTER TABLE orders ADD COLUMN item_ref INT REFERENCES items(item_id);
            ALTER TABLE orders ADD COLUMN placed_at DATE;
            INSERT INTO items VALUES (1, 'Tools', 2.5), (2, 'Books', 5.0);
            UPDATE orders SET item_ref = 1, placed_at = '2026-04-01' WHERE id = 1;
            UPDATE orders SET item_ref = 2, placed_at = '2026-04-30' WHERE id = 2;
            UPDATE orders SET item_ref = 1, placed_at = '2026-05-01' WHERE id = 3;
        ''')
    monkeypatch.setattr('config.WORKSPACE_DIR', shop.parent)
    (shop.parent / 'trusted_metrics.json').write_text('''[{
        "database": "shop", "term": "sales", "formula": "SUM(orders.amount * items.unit_price)",
        "amount_product": [["orders", "amount"], ["items", "unit_price"]]
    }]''', encoding='utf-8')
    select = 'SELECT i.category, SUM(o.amount * i.unit_price) AS sales, COUNT(o.id) AS lines'
    source = ' FROM orders o JOIN items i ON o.item_ref = i.item_id'
    group = ' GROUP BY i.category ORDER BY i.category'
    previous = select + source + group
    run = {'run_id': 'sales-by-category', 'database': 'shop', 'risk': 'read', 'status': 'done',
           'request': 'Show sales and the number of order lines by category.',
           'actual_engine_sql': [previous], 'validated_sql': [previous],
           'result_sets': [{'columns': ['category', 'sales', 'lines'], 'rows': [['Books', 200.0, 1], ['Tools', 250.0, 2]]}]}
    state = new_turn_state('Only orders placed in April 2026.', 'shop', run_history=[run])
    intent = intent_check(state, scripted_model([IntentResult(intent='data_question')]))
    assert intent['referenced_run_ids'] == ['sales-by-category']
    state.update(intent, target_db='shop', plan=[{'target_entity': 'items', 'aggregates': [
        {'table': 'orders', 'column': 'amount', 'function': 'SUM'},
    ]}])
    where = " WHERE o.placed_at >= '2026-04-01' AND o.placed_at < '2026-05-01'"
    correct = select + source + where + group
    for sql, valid in [
        (correct, True),
        (correct.replace('o.amount * i.unit_price', 'o.amount'), False),
        (correct.replace(" AND o.placed_at < '2026-05-01'", ''), False),
        (correct.replace('ORDER BY i.category', 'ORDER BY sales DESC'), False),
        (correct.replace(' GROUP BY', ' AND o.amount > 15 GROUP BY'), False),
    ]:
        accepted, reason = verify_sql_evidence([parse_one(sql)], get_schema(shop), state)
        assert accepted == valid, (sql, reason)
    with closing(sqlite3.connect(shop)) as conn:
        assert conn.execute(correct).fetchall() == [('Books', 200.0, 1), ('Tools', 25.0, 1)]


@pytest.mark.parametrize('column_type', ['DATE', 'TEXT'])
def test_april_refinement_needs_a_bindable_calendar_field(shop, scripted_model, monkeypatch, column_type):
    # Recognition of an explicit month is separate from binding its field: a
    # calendar fragment must fail closed when the field cannot be established
    # by the schema type, a user-named field, or fresh database evidence.
    from agent.nodes.intent import intent_check
    from agent.sql_constraints import explicit_calendar_month
    from db.class_profile import auto_prepare

    assert explicit_calendar_month('Only orders placed in April 2026.') == ('2026-04-01', '2026-05-01')
    assert explicit_calendar_month('Only orders with amount above 20.') is None
    assert explicit_calendar_month("Only orders with status 'April 2026'.") is None

    with closing(sqlite3.connect(shop)) as conn, conn:
        conn.executescript(f'''
            CREATE TABLE items (item_id INTEGER PRIMARY KEY, category TEXT, unit_price REAL);
            ALTER TABLE orders ADD COLUMN item_ref INT REFERENCES items(item_id);
            ALTER TABLE orders ADD COLUMN placed_at {column_type};
            INSERT INTO items VALUES (1, 'Tools', 2.5), (2, 'Books', 5.0);
            UPDATE orders SET item_ref = 1, placed_at = '2026-04-01' WHERE id = 1;
            UPDATE orders SET item_ref = 2, placed_at = '2026-04-30' WHERE id = 2;
            UPDATE orders SET item_ref = 1, placed_at = '2026-05-01' WHERE id = 3;
        ''')
    monkeypatch.setattr('config.WORKSPACE_DIR', shop.parent)
    (shop.parent / 'trusted_metrics.json').write_text('''[{
        "database": "shop", "term": "sales", "formula": "SUM(orders.amount * items.unit_price)",
        "amount_product": [["orders", "amount"], ["items", "unit_price"]]
    }]''', encoding='utf-8')
    select = 'SELECT i.category, SUM(o.amount * i.unit_price) AS sales, COUNT(o.id) AS lines'
    source = ' FROM orders o JOIN items i ON o.item_ref = i.item_id'
    group = ' GROUP BY i.category ORDER BY i.category'
    previous = select + source + group
    run = {'run_id': 'sales-by-category', 'database': 'shop', 'risk': 'read', 'status': 'done',
           'request': 'Show sales and the number of order lines by category.',
           'actual_engine_sql': [previous], 'validated_sql': [previous],
           'result_sets': [{'columns': ['category', 'sales', 'lines'], 'rows': [['Books', 200.0, 1], ['Tools', 250.0, 2]]}]}
    state = new_turn_state('Only orders placed in April 2026.', 'shop', run_history=[run])
    intent = intent_check(state, scripted_model([IntentResult(intent='data_question')]))
    assert intent['prior_run']['filter_refinement']
    state.update(intent, target_db='shop', plan=[{'target_entity': 'items', 'aggregates': [
        {'table': 'orders', 'column': 'amount', 'function': 'SUM'},
    ]}])
    where = " WHERE o.placed_at >= '2026-04-01' AND o.placed_at < '2026-05-01'"
    correct = select + source + where + group
    one_sided = correct.replace(" AND o.placed_at < '2026-05-01'", '')
    plain_sum = correct.replace('o.amount * i.unit_price', 'o.amount')

    def admitted(sql):
        return verify_sql_evidence([parse_one(sql)], get_schema(shop), state)

    if column_type == 'DATE':
        # Schema type binds the field without any profile.
        assert admitted(correct) == (True, None), admitted(correct)
        assert admitted(one_sided)[0] is False
        assert admitted(plain_sum)[0] is False
        return

    # TEXT with no profile: fail closed, even for the full bound pair.
    accepted, reason = admitted(correct)
    assert accepted is False and 'Cannot establish a calendar field' in reason, reason
    assert admitted(one_sided)[0] is False

    # A fresh profile (time role for placed_at) binds the field.
    auto_prepare(shop)
    assert admitted(correct) == (True, None), admitted(correct)
    assert admitted(one_sided)[0] is False
    assert admitted(plain_sum)[0] is False

    # A stale profile (file stamp changed) fails closed again.
    import os

    stamp = shop.stat()
    os.utime(shop, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000_000))
    accepted, reason = admitted(correct)
    assert accepted is False and 'Cannot establish a calendar field' in reason, reason
    assert admitted(one_sided)[0] is False


R1_SCHEMA = {
    "customers": {"kind": "table", "columns": [
        {"name": "id", "pk": True, "not_null": True}, {"name": "name"},
    ]},
    "orders": {"kind": "table", "columns": [
        {"name": "id", "pk": True, "not_null": True}, {"name": "customer_id"}, {"name": "product_id"}, {"name": "quantity"},
    ], "foreign_keys": [
        {"from": "orders.customer_id", "to": "customers.id"},
        {"from": "orders.product_id", "to": "products.id"},
    ]},
    "products": {"kind": "table", "columns": [
        {"name": "id", "pk": True, "not_null": True}, {"name": "category"}, {"name": "price"},
    ]},
}

R1_STEP = {
    "kind": "sql", "target_entity": "customers", "predicates": [], "aggregates": [],
    "group_by": [{"table": "customers", "column": "id"}, {"table": "customers", "column": "name"}],
    "having": [], "order_by": [], "limit": 1,
    "amount_product": [["orders", "quantity"], ["products", "price"]],
    "rank_amount_product": True,
    "required_joins": [{
        "entity_table": "products", "entity_column": "id",
        "fact_table": "orders", "fact_column": "product_id",
        "source": "declared_fk", "coverage": "declared",
    }],
}

R1_FROM = ("FROM customers c JOIN orders o ON o.customer_id = c.id "
           "JOIN products p ON p.id = o.product_id GROUP BY c.id, c.name "
           "ORDER BY total_spent DESC LIMIT 1")


def r1_check(sql, question):
    from sqlglot.optimizer.scope import traverse_scope

    from agent.sql_constraints import check_read_requirements

    scopes = traverse_scope(parse_one(sql, read="sqlite"))
    state = {"plan": [R1_STEP], "user_request": question, "target_db": "retail_demo",
             "backend": "sqlite", "clarifications": []}
    return check_read_requirements(scopes, R1_SCHEMA, state, R1_STEP, "customers", {"customer", "customers"})


def test_ranked_spend_keeps_unrequested_identity_internal():
    # 01/R1.1 defect: projected customers.id was never requested; the same
    # name/total values otherwise pass. GROUP BY / order keys stay internal.
    bad = f"SELECT c.id, c.name, SUM(o.quantity * p.price) AS total_spent {R1_FROM}"
    question = "Which customer spent the most money in total? Include their name and total spent."
    error = r1_check(bad, question)
    assert error is not None and "Keep customers.id internal" in error, error

    # Good form (03/R1): id groups the grain (same-name customers stay
    # distinct rows pre-limit) without being projected.
    good = f"SELECT c.name, SUM(o.quantity * p.price) AS total_spent {R1_FROM}"
    assert r1_check(good, question) is None

    # Explicitly requested identity is preserved.
    explicit = "Which customer spent the most money in total? Include their id and name and total spent."
    assert r1_check(bad, explicit) is None

    # No explicit projection labels: gate does not fire.
    assert r1_check(bad, "Which customer spent the most money in total?") is None

    # Direct-projection distinction: a column inside COUNT(...) is not a
    # projected key, so the helper must not treat it as one.
    from sqlglot.optimizer.scope import traverse_scope

    from agent.sql_constraints import _projected_columns

    counted = f"SELECT c.name, COUNT(c.id) AS n, SUM(o.quantity * p.price) AS total_spent {R1_FROM}"
    scopes = traverse_scope(parse_one(counted, read="sqlite"))
    assert ("customers", "id") not in _projected_columns(scopes[-1], R1_SCHEMA)


@pytest.mark.parametrize('join,counted,valid', [
    ('JOIN teams t ON e.team = t.id', 'e.team', True),
    ('JOIN teams t ON e.team = t.id', 'e.score', False),
    ('LEFT JOIN teams t ON e.team = t.id', 'e.team', False),
    ('JOIN teams t ON e.team = t.id OR t.id = 7', 'e.team', False),
    ('JOIN teams t ON e.team = t.id', 'DISTINCT e.team', False),
])
def test_group_minimum_count_over_nullable_equality_key(join, counted, valid):
    from sqlglot.optimizer.scope import build_scope
    from agent.sql_constraints import _missing_group_threshold

    schema = {'entries': {'columns': [{'name': 'team'}, {'name': 'score'}]},
              'teams': {'columns': [{'name': 'id', 'type': 'INTEGER', 'pk': 1}]}}
    sql = f'SELECT t.id FROM entries e {join} GROUP BY t.id HAVING COUNT({counted}) >= 2'
    error = _missing_group_threshold(build_scope(parse_one(sql)), schema, ('COUNT', 'entries', '*', False), '>=', 2)
    assert (error is None) == valid, error
    if counted == 'e.score':
        assert 'COUNT(*) >= 2' in error and 'entries' in error


@pytest.mark.parametrize('sql,valid', [
    ('SELECT name FROM orchards WHERE size < 3', True),
    ('SELECT DISTINCT name FROM orchards WHERE size < 3', False),
    ('SELECT name FROM orchards WHERE size < 3 GROUP BY name', False),
    ('SELECT name FROM (SELECT DISTINCT name FROM orchards WHERE size < 3)', False),
])
def test_filtered_label_lists_preserve_each_qualifying_row(sql, valid):
    schema = {'orchards': {'kind': 'table', 'columns': [{'name': 'id', 'pk': 1}, {'name': 'name'}, {'name': 'size'}]}}
    step = {'target_entity': 'orchards', 'group_by': [{'table': 'orchards', 'column': 'name'}]}
    state = {'intent': 'data_question', 'plan': [step], 'user_request': 'List orchard names where size < 3.'}
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("question,attempts,expected", [
    ("Which two orders have the highest amount?", [
        "SELECT id, amount FROM orders ORDER BY amount ASC LIMIT 2",
        "SELECT id, amount FROM orders ORDER BY amount DESC LIMIT 1",
        "SELECT id, amount AS value FROM orders ORDER BY value DESC LIMIT 2",
    ], [[3, 90], [2, 40]]),
    ("Show the sum of amount by region for orders.", [
        "SELECT SUM(amount) AS total FROM orders",
        "SELECT region, SUM(amount) FROM orders GROUP BY region, id",
        "WITH totals AS (SELECT region AS area, SUM(amount) AS total FROM orders GROUP BY 1) "
        "SELECT area, total FROM totals ORDER BY area",
    ], [["East", 100], ["West", 40]]),
    ("Show the total and average order amount by region.", [
        "SELECT region, SUM(amount) AS total FROM orders GROUP BY region",
        "SELECT region, SUM(amount) AS total, AVG(amount) AS mean FROM orders GROUP BY region ORDER BY region",
    ], [["East", 100, 50.0], ["West", 40, 40.0]]),
])
def test_graph_repairs_wrong_result_shapes_with_incomplete_plans(shop, scripted_model, question, attempts, expected):
    model = scripted_model([
        IntentResult(intent="data_question"),
        *v2_interp(question),
        PlanResult(steps=[Step(id=1, kind="sql", description="Read the requested report", target_entity="orders")]),
        *(SqlResult(statements=[sql]) for sql in attempts),
    ])
    graph = build_graph(InMemorySaver(), model)
    result = graph.invoke(new_turn_state(question, "shop"), thread_config("read-shape"))
    assert result["execution_status"] == "done"
    assert result["step_sql"] == [attempts[-1]]
    assert result["results"]["rows"] == expected
    calls = [payload for output, payload in model.calls if output is SqlResult]
    assert len(calls) == len(attempts)
    assert all(call["error"] for call in calls[1:])


def check_report(path, sql, **overrides):
    step = Step(id=1, kind="sql", description="Regional sales ranking", target_entity="orders",
                group_by=[{"table": "orders", "column": "region"}],
                order_by=[{"function": "SUM", "table": "orders", "column": "amount", "direction": "DESC"}], limit=2)
    state = {"intent": "data_question", "plan": [step.model_dump()], "user_request": "Run the sales report", **overrides}
    return verify_sql_evidence([parse_one(sql)], get_schema(path), state)


@pytest.mark.parametrize("sql,valid", [
    ("SELECT region r, SUM(amount) AS total FROM orders GROUP BY r ORDER BY 2 DESC, r LIMIT 2", True),
    ("WITH s AS (SELECT region r, SUM(amount) total FROM orders GROUP BY region) "
     "SELECT * FROM s ORDER BY total DESC FETCH FIRST 2 ROWS ONLY", True),
    ("SELECT SUM(amount) total FROM orders GROUP BY region ORDER BY total DESC LIMIT 2", False),
    ("SELECT region, SUM(amount) total FROM orders GROUP BY region ORDER BY AVG(amount) DESC LIMIT 2", False),
    ("SELECT region, SUM(amount) total FROM orders GROUP BY region ORDER BY region ASC, total DESC LIMIT 2", False),
    ("SELECT region, SUM(amount) total FROM orders GROUP BY region ORDER BY total ASC LIMIT 2", False),
    ("SELECT region, SUM(amount) total FROM orders GROUP BY region ORDER BY total DESC LIMIT 3", False),
    ("WITH decoy AS (SELECT region, SUM(amount) total FROM orders GROUP BY region) "
     "SELECT region, SUM(amount) FROM orders ORDER BY 2 DESC LIMIT 2", False),
])
def test_planned_dimensions_metric_direction_and_count(shop, sql, valid):
    accepted, reason = check_report(shop, sql)
    assert accepted == valid, reason


@pytest.mark.parametrize("question,sql,valid", [
    ("Top 2 orders sorted by amount, highest first",
     "SELECT amount FROM orders ORDER BY amount DESC LIMIT 2 OFFSET 0", True),
    ("Top 2 orders sorted by amount, highest first",
     "SELECT amount FROM orders ORDER BY amount ASC LIMIT 2", False),
    ("Top 2 orders sorted by amount, highest first",
     "SELECT amount FROM orders ORDER BY amount DESC LIMIT 2 OFFSET 1", False),
    ("Top 2 orders by amount, skipping the first one",
     "SELECT amount FROM orders ORDER BY amount DESC LIMIT 2 OFFSET 1", True),
    ("Top 2 orders by amount, skipping the first one",
     "SELECT amount FROM orders ORDER BY amount DESC LIMIT 2", False),
    ("Sort orders by region ascending, then amount in descending order",
     "SELECT id FROM orders ORDER BY region, amount DESC", True),
    ("Sort orders by region ascending, then amount in descending order",
     "SELECT id FROM orders ORDER BY region, amount ASC", False),
    ("Which two orders have the highest amount?",
     "WITH winners AS (SELECT amount FROM orders ORDER BY amount DESC LIMIT 2) "
     "SELECT amount FROM winners ORDER BY amount DESC", True),
    ("Which two orders have the highest amount?",
     "WITH candidates AS (SELECT amount FROM orders ORDER BY amount ASC LIMIT 2) "
     "SELECT amount FROM candidates ORDER BY amount DESC LIMIT 2", False),
    ("Group orders by the first 2 characters of region and count them.",
     "SELECT SUBSTR(region, 1, 2), COUNT(*) FROM orders GROUP BY 1", True),
    ("Which region has the most orders? Return every region tied for first.",
     "SELECT region, COUNT(*) AS n FROM orders GROUP BY region ORDER BY n DESC LIMIT 1", False),
])
def test_explicit_ranking_and_pagination(shop, question, sql, valid):
    accepted, reason = check_report(shop, sql, plan=[], requested_entity="orders", user_request=question)
    assert accepted == valid, reason


@pytest.mark.parametrize('select,valid', [
    ('SELECT region, shop_id, total FROM totals a WHERE NOT EXISTS (SELECT 1 FROM totals b '
     'WHERE b.region = a.region AND b.total > a.total) ORDER BY region, shop_id', True),
    ('SELECT region, shop_id, total FROM totals a WHERE NOT EXISTS (SELECT 1 FROM totals b '
     'WHERE b.region = a.region AND (b.total, -b.shop_id) > (a.total, -a.shop_id)) ORDER BY region, shop_id', False),
    ('SELECT region, shop_id, total FROM totals a WHERE NOT EXISTS (SELECT 1 FROM totals b '
     'WHERE b.region = a.region AND (b.total > a.total OR (b.total = a.total AND b.shop_id < a.shop_id))) '
     'ORDER BY region, shop_id', False),
    (', winners AS (SELECT *, DENSE_RANK() OVER (PARTITION BY region ORDER BY total DESC) AS rk FROM totals) '
     'SELECT region, shop_id, total FROM winners WHERE rk = 1 ORDER BY region, shop_id', True),
    (', winners AS (SELECT *, DENSE_RANK() OVER (PARTITION BY region ORDER BY total DESC, shop_id) AS rk FROM totals) '
     'SELECT region, shop_id, total FROM winners WHERE rk = 1 ORDER BY region, shop_id', False),
])
def test_tied_winners_rank_by_score_without_a_unique_key(select, valid):
    schema = {'shops': {'kind': 'table', 'columns': [{'name': 'shop_id', 'pk': 1}, {'name': 'region'}]},
              'sales': {'kind': 'table', 'columns': [{'name': 'shop_id'}, {'name': 'amount'}],
                        'foreign_keys': [{'from': 'shop_id', 'table': 'shops', 'to': 'shop_id'}]}}
    state = {'intent': 'data_question', 'plan': [{'target_entity': 'shops'}], 'user_request':
             'For each region, which shops have the largest sum of sales amount? Include all tied winners. '
             'Return region, shop_id, and total.'}
    sql = ('WITH totals AS (SELECT s.region, s.shop_id, SUM(p.amount) AS total FROM shops s '
           'JOIN sales p ON s.shop_id = p.shop_id GROUP BY s.region, s.shop_id) ' + select)
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("question,slice_sql,valid", [
    ("Show the sum of amount for each region.", "", True),
    ("Show the sum of amount for each region.", "LIMIT 1", False),
    ("Show the sum of amount for each region.", "LIMIT -1 OFFSET 1", False),
    ("Show a sample of the sum of amount for each region.", "LIMIT 1", True),
    ("Show the total amount by region, highest first.", "ORDER BY SUM(amount) DESC", True),
    ("Show the total amount by region, highest first.", "ORDER BY SUM(amount) DESC LIMIT 1", False),
])
def test_all_groups_and_explicit_samples(shop, question, slice_sql, valid):
    query = "SELECT region, SUM(amount) FROM orders GROUP BY region " + slice_sql
    assert check_report(shop, query, plan=[], requested_entity="orders", user_request=question)[0] == valid


@pytest.mark.parametrize("sql,valid", [
    ("SELECT region, AVG(amount) AS average FROM orders GROUP BY region HAVING 40 < AVG(amount)", True),
    ("WITH totals AS (SELECT region, AVG(amount) AS average FROM orders GROUP BY region) "
     "SELECT region, average FROM totals WHERE average > 40", True),
    ("SELECT region, AVG(amount) AS average FROM orders GROUP BY region", False),
    ("SELECT region, AVG(amount) AS average FROM orders GROUP BY region HAVING AVG(amount) >= 40", False),
    ("SELECT region, AVG(amount) AS average FROM orders GROUP BY region HAVING SUM(amount) > 40", False),
    ("SELECT region, AVG(amount) AS average FROM orders GROUP BY region HAVING AVG(amount) > 40 OR COUNT(*) = 1", False),
])
def test_typed_average_eligibility_must_filter_the_returned_groups(shop, sql, valid):
    step = {"having": [{"aggregate": "AVG", "column": {"table": "orders", "column": "amount"},
                        "operator": ">", "threshold": 40}]}
    accepted, reason = check_report(shop, sql, plan=[step], requested_entity="orders",
                                    user_request="Only include qualifying regional averages.")
    assert accepted == valid, reason


@pytest.mark.parametrize("extra_join,valid", [("", True), ("JOIN readings x ON x.station_id = s.id", False)])
def test_count_star_eligibility_requires_key_preserving_fact_grain(extra_join, valid):
    schema = {
        "stations": {"kind": "table", "columns": [{"name": "id", "pk": 1}]},
        "readings": {"kind": "table", "columns": [{"name": "station_id"}, {"name": "value"}],
                     "foreign_keys": [{"from": "station_id", "table": "stations", "to": "id"}]},
    }
    step = {"target_entity": "stations", "having": [
        {"aggregate": "COUNT", "column": {"table": "readings", "column": "*"}, "operator": ">=", "threshold": 2},
    ]}
    state = {"intent": "data_question", "user_request": "Report the stations' averages.", "plan": [step]}
    sql = ("SELECT s.id, AVG(r.value) FROM stations s JOIN readings r ON r.station_id = s.id "
           f"{extra_join} GROUP BY s.id HAVING COUNT(*) > 1")
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("condition,valid", [
    ("NOT EXISTS (SELECT 1 FROM orders o WHERE o.region_id = r.id AND o.state = 'paid')", True),
    ("NOT EXISTS (SELECT 1 FROM orders o WHERE o.state = 'paid')", False),
    ("NOT EXISTS (SELECT 1 FROM orders o JOIN regions x ON x.id = o.region_id "
     "WHERE o.region_id = x.id AND o.state = 'paid')", False),
    ("NOT EXISTS (SELECT 1 FROM orders o WHERE o.region_id = r.id AND o.state = 'void')", False),
    ("EXISTS (SELECT 1 FROM orders o WHERE o.region_id = r.id AND o.state = 'paid')", False),
])
def test_qualified_absence_filters_the_correlated_match(condition, valid):
    schema = {
        "regions": {"kind": "table", "columns": [{"name": "id", "pk": 1}, {"name": "name"}]},
        "orders": {"kind": "table", "columns": [{"name": "region_id"}, {"name": "state"}],
                   "foreign_keys": [{"from": "region_id", "table": "regions", "to": "id"}]},
    }
    step = {"target_entity": "regions", "include_unmatched": True, "predicates": [
        {"table": "orders", "column": "state", "operator": "=", "value": "paid"},
    ]}
    state = {"intent": "data_question", "user_request": "Which regions have no orders with state = 'paid'?", "plan": [step]}
    sql = f"SELECT r.name FROM regions r WHERE {condition}"
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("on_clause,marker,valid", [
    ("o.region_id = r.id AND o.state = 'paid'", "o.id", True),
    ("o.region_id = r.id AND o.state = 'paid'", "o.region_id", True),
    ("region_id = r.id AND o.state = 'paid'", "region_id", True),
    ("o.region_id = r.id AND o.state = 'paid'", "o.notes", False),
    ("o.region_id = r.id AND o.state = 'draft'", "o.id", False),
    ("o.state = 'paid'", "o.id", False),
])
def test_qualified_absence_allows_only_a_correlated_left_anti_join(on_clause, marker, valid):
    schema = {
        "regions": {"kind": "table", "columns": [{"name": "id", "pk": 1}, {"name": "name"}]},
        "orders": {"kind": "table", "columns": [
            {"name": "id", "pk": 1, "type": "INTEGER"}, {"name": "region_id"}, {"name": "state"}, {"name": "notes"},
        ], "foreign_keys": [{"from": "region_id", "table": "regions", "to": "id"}]},
    }
    state = {"intent": "data_question", "user_request": "Which region names have no orders with state = 'paid'?"}
    sql = f"SELECT r.name FROM regions r LEFT JOIN orders o ON {on_clause} WHERE {marker} IS NULL"
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("inner,projection,valid", [
    ("SELECT operator_id FROM runs GROUP BY operator_id", "COUNT(*)", False),
    ("SELECT operator_id FROM runs WHERE operator_id IS NOT NULL GROUP BY operator_id", "COUNT(*)", True),
    ("SELECT DISTINCT operator_id FROM runs", "COUNT(operator_id)", True),
    ("SELECT operator_id FROM runs", "COUNT(DISTINCT operator_id)", True),
    ("SELECT operator_id FROM runs", "COUNT(operator_id)", False),
])
def test_count_of_distinct_entities_preserves_id_grain_and_ignores_null_ids(inner, projection, valid):
    schema = {"runs": {"kind": "table", "columns": [{"name": "operator_id"}]}}
    state = {"intent": "data_question", "user_request": "How many distinct operators ran an event?"}
    sql = f"SELECT {projection} FROM ({inner}) AS eligible"
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("group,valid", [("operator_id", True), ("operator_id, day", False)])
def test_distinct_dates_must_be_counted_across_each_operators_rows(group, valid):
    schema = {"runs": {"kind": "table", "columns": [{"name": "operator_id"}, {"name": "started_at"}]}}
    state = {"intent": "data_question", "user_request": (
        "How many distinct operators worked on at least two different calendar dates? "
        "The first 10 characters of started_at are the date."
    )}
    sql = ("WITH activity AS (SELECT operator_id, SUBSTR(started_at, 1, 10) AS day FROM runs), "
           f"eligible AS (SELECT operator_id FROM activity GROUP BY {group} HAVING COUNT(DISTINCT day) >= 2) "
           "SELECT COUNT(DISTINCT operator_id) FROM eligible")
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


def test_scalar_distinct_count_keeps_the_group_in_its_eligibility_query():
    schema = {"runs": {"kind": "table", "columns": [{"name": "operator_id"}, {"name": "started_at"}]}}
    state = {"intent": "data_question", "user_request": (
        "How many distinct operators worked on at least two different calendar dates?"
    ), "plan": [{"target_entity": "runs", "group_by": [{"table": "runs", "column": "operator_id"}]}]}
    sql = ("WITH eligible AS (SELECT operator_id FROM runs WHERE operator_id IS NOT NULL GROUP BY operator_id "
           "HAVING COUNT(DISTINCT DATE(started_at)) >= 2) SELECT COUNT(*) FROM eligible")
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted, reason


@pytest.mark.parametrize('day,valid', [('logged_at', False), ('DATE(logged_at)', False), ('SUBSTR(logged_at,1,10)', True)])
def test_typed_distinct_day_minimum_counts_calendar_dates_in_eligible_ids(day, valid):
    schema = {'visits': {'kind': 'table', 'columns': [{'name': 'visitor_id'}, {'name': 'logged_at'}]}}
    step = {'target_entity': 'visits', 'having': [{'aggregate': 'COUNT_DISTINCT',
            'column': {'table': 'visits', 'column': 'logged_at'}, 'operator': '>=', 'threshold': 3}]}
    state = {'intent': 'data_question', 'user_request': 'How many distinct visitors came on at least three different calendar dates? '
            'The first 10 characters of logged_at are the date.', 'plan': [step]}
    sql = (f'SELECT COUNT(visitor_id) FROM (SELECT visitor_id FROM visits GROUP BY visitor_id '
           f'HAVING COUNT(DISTINCT {day}) >= 3)')
    accepted, reason = verify_sql_evidence([parse_one(sql, read='sqlite')], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize('threshold,valid', [('', False), ('HAVING COUNT(recorded_at) >= 4', False),
    ('HAVING COUNT(DISTINCT SUBSTR(recorded_at,1,10)) >= 3', False),
    ('HAVING COUNT(DISTINCT SUBSTR(recorded_at,1,10)) > 3', True)])
def test_scalar_date_minimum_survives_a_planner_that_omits_having(threshold, valid):
    schema = {'visits': {'columns': [{'name': 'visitor_id'}, {'name': 'recorded_at'}]}}
    request = ('How many distinct visitors came on more than three different calendar dates? '
               'The first 10 characters of recorded_at are the date.')
    sql = f'SELECT COUNT(visitor_id) FROM (SELECT visitor_id FROM visits GROUP BY visitor_id {threshold})'
    accepted, reason = verify_sql_evidence([parse_one(sql, read='sqlite')], schema, {'intent': 'data_question', 'user_request': request})
    assert accepted == valid, reason


@pytest.mark.parametrize('where,valid', [
    ("WHERE logged_at >= '2028-03-01' AND logged_at < '2028-04-01'", True),
    ("WHERE SUBSTR(logged_at, 1, 7) = '2028-03'", True),
    ("WHERE logged_at >= '2028-03-01' AND logged_at < '2028-03-31'", False),
    ('', False),
])
def test_scalar_distinct_days_requires_the_month_inside_eligibility(where, valid):
    schema = {'visits': {'kind': 'table', 'columns': [{'name': 'visitor_id'}, {'name': 'logged_at'}]}}
    request = ('How many distinct visitors came on at least two different calendar dates during March 2028? '
               'The first 10 characters of logged_at are the date.')
    sql = (f'SELECT COUNT(visitor_id) FROM (SELECT visitor_id FROM visits {where} GROUP BY visitor_id '
           'HAVING COUNT(DISTINCT SUBSTR(logged_at,1,10)) >= 2)')
    accepted, reason = verify_sql_evidence([parse_one(sql, read='sqlite')], schema, {'intent': 'data_question', 'user_request': request})
    assert accepted == valid, reason


@pytest.mark.parametrize("day, count_days, extra_group, valid", [
    ("DATE(o.recorded_at)", "DATE(b.recorded_at)", "", True),
    ("o.recorded_at", "DATE(b.recorded_at)", "", False),
    ("DATE(o.recorded_at)", "b.recorded_at", "", False),
    ("DATE(o.recorded_at)", "DATE(b.recorded_at)", ", DATE(b.recorded_at)", False),
])
def test_day_grain_is_checked_in_positive_and_negative_eligibility(day, count_days, extra_group, valid):
    schema = {
        "stations": {"kind": "table", "columns": [{"name": "id", "pk": 1}, {"name": "station_code"}]},
        "observations": {"kind": "table", "columns": [
            {"name": "station_id"}, {"name": "instrument_id"}, {"name": "recorded_at", "type": "TEXT"},
        ], "foreign_keys": [{"from": "station_id", "table": "stations", "to": "id"}]},
    }
    state = {"intent": "data_question", "user_request": (
        "List station_code where one instrument had at least two observations on one calendar date, "
        "and no instrument had observations on different dates at that station. Use recorded_at."
    )}
    sql = ("SELECT s.station_code FROM stations s WHERE EXISTS (SELECT 1 FROM observations o "
           f"WHERE o.station_id = s.id GROUP BY o.instrument_id, {day} HAVING COUNT(*) >= 2) "
           "AND NOT EXISTS (SELECT 1 FROM observations b WHERE b.station_id = s.id "
           f"GROUP BY b.instrument_id{extra_group} HAVING COUNT(DISTINCT {count_days}) > 1)")
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("projection,direction,valid", [
    ("r.operator_id", "ASC", True),
    ("r.operator_id", "DESC", False),
    ("r.operator_id, COUNT(*)", "ASC", False),
    ("MIN(r.job_id) AS operator_id", "ASC", False),
])
def test_only_named_column_prohibits_eligibility_measures_and_mislabeled_fields(projection, direction, valid):
    schema = {"runs": {"kind": "table", "columns": [{"name": "operator_id"}, {"name": "job_id"}]}}
    state = {"intent": "data_question", "user_request": (
        "Which operators did more than one job? List only operator_id in ascending order."
    )}
    sql = (f"SELECT {projection} FROM runs AS r GROUP BY r.operator_id HAVING COUNT(*) > 1 "
           f"ORDER BY r.operator_id {direction}")
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("projection, direction, valid", [
    ("code", "ASC", True), ("code", "DESC", False), ("code, capacity", "ASC", False),
])
def test_only_show_an_explicit_field_once_each(projection, direction, valid):
    schema = {"rooms": {"columns": [{"name": "code", "pk": 1}, {"name": "capacity"}]}}
    state = {"intent": "data_question", "user_request": "Only show code once each, in alphabetical order."}
    sql = f"SELECT DISTINCT {projection} FROM rooms ORDER BY code {direction}"
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("projection,group,valid", [
    ("engineer_id", "GROUP BY engineer_id", True),
    ("DISTINCT engineer_id", "", True),
    ("engineer_id", "GROUP BY visit_id", False),
])
def test_only_requested_foreign_key_can_be_the_output_grain(projection, group, valid):
    schema = {"visits": {"kind": "table", "columns": [{"name": "visit_id", "pk": 1}, {"name": "engineer_id"}]}}
    step = {"target_entity": "visits", "group_by": [{"table": "visits", "column": "engineer_id"}]}
    state = {"intent": "data_question", "plan": [step], "user_request": (
        "Which engineers visited a job? List only engineer_id in ascending order."
    )}
    sql = f"SELECT {projection} FROM visits WHERE engineer_id IS NOT NULL {group} ORDER BY engineer_id"
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], schema, state)
    assert accepted == valid, reason


@pytest.fixture
def observation_schema():
    return {
        "stations": {"kind": "table", "columns": [{"name": "station_id", "type": "INTEGER", "pk": 1},
                                                   {"name": "station_code"}, {"name": "zone"}]},
        "observations": {
            "kind": "table", "columns": [{"name": "observation_id", "type": "INTEGER", "pk": 1},
                                         {"name": "station_id"}, {"name": "instrument_id"}, {"name": "outcome"},
                                         {"name": "stage"}, {"name": "recorded_at"}],
            "foreign_keys": [{"from": "station_id", "table": "stations", "to": "station_id"}],
        },
        "instruments": {"kind": "table", "columns": [{"name": "instrument_id", "type": "INTEGER", "pk": 1},
                                                      {"name": "instrument_code"}, {"name": "class"}]},
        "procedures": {"kind": "table", "columns": [{"name": "stage"}, {"name": "class"}]},
    }


@pytest.mark.parametrize("counts,valid", [
    ("SELECT s.station_id, s.station_code, s.zone, COUNT(o.observation_id) AS n FROM stations s "
     "LEFT JOIN observations o ON o.station_id = s.station_id AND LOWER(o.outcome) = LOWER('accepted') "
     "GROUP BY s.station_id, s.station_code, s.zone", True),
    ("SELECT s.station_id, s.station_code, s.zone, "
     "COUNT(CASE WHEN o.outcome = 'accepted' THEN 1 END) AS n FROM stations s "
     "LEFT JOIN observations o ON o.station_id = s.station_id GROUP BY s.station_id", True),
    ("SELECT s.station_id, s.station_code, s.zone, "
     "COUNT(CASE WHEN o.outcome = 'accepted' THEN 1 ELSE 0 END) AS n FROM stations s "
     "LEFT JOIN observations o ON o.station_id = s.station_id GROUP BY s.station_id", False),
    ("SELECT s.station_id, s.station_code, s.zone, COUNT(o.observation_id) AS n, "
     "COUNT(CASE WHEN o.outcome = 'accepted' THEN 1 END) AS unused FROM stations s "
     "LEFT JOIN observations o ON o.station_id = s.station_id GROUP BY s.station_id", False),
])
def test_required_fact_filter_can_apply_to_the_returned_measure(counts, valid, observation_schema):
    step = {"target_entity": "stations", "group_by": [{"table": "stations", "column": "station_id"}],
            "aggregates": [{"table": "observations", "column": "observation_id", "function": "COUNT"}]}
    state = {"intent": "data_question", "plan": [step], "user_request": (
        "Which stations had more observations with outcome = 'accepted' than the average of the other stations "
        "in their zone? Return station_code and the observation count, sorted by station_code ascending."
    )}
    sql = (f"WITH counts AS ({counts}), peers AS (SELECT counts.*, COUNT(*) OVER (PARTITION BY zone) AS zone_n, "
           "SUM(n) OVER (PARTITION BY zone) AS zone_sum FROM counts) "
           "SELECT station_code, n FROM peers WHERE zone_n > 1 AND n > (zone_sum - n)*1.0/(zone_n - 1) "
           "ORDER BY station_code")
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], observation_schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("indicator,filtered,valid", [
    ("CASE WHEN a.station_id IS NOT NULL THEN 1 ELSE 0 END", "accepted", True),
    ("CASE WHEN a.station_id IS NOT NULL THEN 1 ELSE 0 END", "pending", False),
    ("CASE WHEN s.station_id IS NOT NULL THEN 1 ELSE 0 END", "accepted", False),
    ("CASE WHEN a.station_id IS NOT NULL THEN 1 ELSE 1 END", "accepted", False),
])
def test_filtered_optional_key_contributes_to_a_grouped_percentage(indicator, filtered, valid, observation_schema):
    state = {"intent": "data_question", "user_request": "Show the share by zone with outcome = 'accepted'.",
             "plan": [{"target_entity": "stations", "group_by": [{"table": "stations", "column": "zone"}]}]}
    sql = (f"SELECT s.zone, 100.0*SUM({indicator})/COUNT(*) FROM stations s LEFT JOIN "
           f"(SELECT DISTINCT station_id FROM observations WHERE outcome='{filtered}') a "
           "ON s.station_id=a.station_id GROUP BY s.zone")
    accepted, reason = verify_sql_evidence([parse_one(sql)], observation_schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("distinct,join,valid", [
    ("DISTINCT", "r.zone=v.zone AND r.stage=v.stage", True),
    ("DISTINCT", "r.zone=v.zone", False),
    ("", "r.zone=v.zone AND r.stage=v.stage", False),
])
def test_lookup_join_to_distinct_composite_key_keeps_fact_grain(distinct, join, valid, observation_schema):
    state = {"intent": "data_question", "user_request": "Return zone and observation_id for the selected stages.",
             "plan": [{"target_entity": "observations", "group_by": [
                 {"table": "stations", "column": "zone"}, {"table": "observations", "column": "observation_id"}]}]}
    sql = ("WITH runs AS (SELECT s.zone, o.stage, o.observation_id FROM observations o JOIN stations s "
           "ON o.station_id=s.station_id), "
           f"stages AS (SELECT {distinct} zone, stage FROM runs), "
           "ranked AS (SELECT zone, stage, DENSE_RANK() OVER (PARTITION BY zone ORDER BY stage DESC) AS rk FROM stages) "
           f"SELECT r.zone, r.observation_id FROM runs r JOIN ranked v ON {join} WHERE v.rk=2")
    accepted, reason = verify_sql_evidence([parse_one(sql)], observation_schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("filter_sql,valid", [
    ("o.instrument_id = i.instrument_id AND o.outcome = 'accepted'", True),
    ("o.instrument_id = i.instrument_id AND o.outcome = 'rejected'", False),
    ("o.outcome = 'accepted'", False),
])
def test_fact_conditions_in_correlated_eligibility_counts(filter_sql, valid, observation_schema):
    state = {"intent": "data_question", "user_request": (
        "Which instruments have an observation with outcome = 'accepted' for every stage required for their class? "
        "Ignore classes without required stages. List only instrument_code in ascending order."
    )}
    sql = ("SELECT i.instrument_code FROM instruments i WHERE EXISTS (SELECT 1 FROM procedures p WHERE p.class = i.class) "
           "AND (SELECT COUNT(DISTINCT p.stage) FROM procedures p WHERE p.class = i.class) = "
           f"(SELECT COUNT(DISTINCT o.stage) FROM observations o WHERE {filter_sql} "
           "AND EXISTS (SELECT 1 FROM procedures p WHERE p.class = i.class AND p.stage = o.stage)) "
           "ORDER BY i.instrument_code")
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], observation_schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("required_stage,valid", [
    ("o.stage = p.stage AND", True),
    ("", False),
])
def test_fact_conditions_in_nested_not_exists(required_stage, valid, observation_schema):
    state = {"intent": "data_question", "user_request": (
        "Which instruments have an observation with outcome = 'accepted' for every stage required for their class? "
        "Ignore classes without required stages. List only instrument_code in ascending order."
    )}
    sql = ("SELECT i.instrument_code FROM instruments i WHERE EXISTS (SELECT 1 FROM procedures p WHERE p.class = i.class) "
           "AND NOT EXISTS (SELECT 1 FROM procedures p WHERE p.class = i.class AND NOT EXISTS ("
           f"SELECT 1 FROM observations o WHERE o.instrument_id = i.instrument_id AND {required_stage} "
           "o.outcome = 'accepted')) ORDER BY i.instrument_code")
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], observation_schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("projection,valid", [
    ("COALESCE(SUM(ABS(amount_cents)), 0)", True),
    ("COALESCE(-SUM(amount_cents), 0)", True),
    ("-COALESCE(SUM(amount_cents), 0)", True),
    ("COALESCE(SUM(amount_cents), 0)", False),
    ("ABS(SUM(amount_cents))", False),
])
def test_explicit_positive_total_respects_sign_and_the_empty_result(projection, valid):
    schema = {"receipts": {"kind": "table", "columns": [{"name": "amount_cents"}, {"name": "status"}]}}
    step = {"aggregates": [{"table": "receipts", "column": "amount_cents", "function": "SUM"}]}
    state = {"intent": "data_question", "plan": [step], "user_request": (
        "Return the total rebate as a positive amount. Rebates are receipts with amount_cents < 0 and status = 'settled'. "
        "Return zero if there are no matches."
    )}
    sql = f"SELECT {projection} FROM receipts WHERE amount_cents < 0 AND status = 'settled'"
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("where,valid", [
    ("state = 'settled'", True),
    ("state <> 'void'", False),
    ("state = 'settled' AND amount_cents > 0", False),
])
def test_explicit_amount_difference_uses_the_named_status_and_keeps_credits(where, valid):
    schema = {
        "teams": {"kind": "table", "columns": [{"name": "id", "type": "INTEGER", "pk": 1},
                                                {"name": "name"}, {"name": "budget_cents"}]},
        "receipts": {"kind": "table", "columns": [{"name": "team_id"}, {"name": "state"}, {"name": "amount_cents"}]},
    }
    state = {"intent": "data_question", "requested_entity": "teams", "user_request": (
        "Which teams overspent? Return the name and overage. Overspent means sum of settled receipt amount_cents "
        "minus budget_cents is greater than zero; ignore voided receipts."
    )}
    sql = (f"SELECT teams.name, SUM(amount_cents) - budget_cents AS overage FROM teams "
           f"JOIN receipts ON receipts.team_id = teams.id WHERE {where} GROUP BY teams.id HAVING overage > 0")
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


def test_amount_difference_can_group_on_an_internal_operand_without_projecting_it():
    schema = {
        "teams": {"kind": "table", "columns": [{"name": "id", "pk": 1}, {"name": "name"}, {"name": "budget_cents"}]},
        "receipts": {"kind": "table", "columns": [{"name": "team_id"}, {"name": "state"}, {"name": "amount_cents"}]},
    }
    step = {"target_entity": "teams", "group_by": [{"table": "teams", "column": col} for col in ("name", "budget_cents")]}
    state = {"intent": "data_question", "plan": [step], "user_request": (
        "Which teams overspent? Return name and overage. Overspent means sum of paid receipt amount_cents "
        "minus budget_cents is greater than zero."
    )}
    sql = ("SELECT t.name, SUM(r.amount_cents) - t.budget_cents AS overage FROM teams t "
           "JOIN receipts r ON r.team_id = t.id WHERE r.state = 'paid' "
           "GROUP BY t.id, t.name, t.budget_cents HAVING overage > 0")
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted, reason
    assert not verify_sql_evidence([parse_one(sql.replace("t.id, ", ""))], schema, state)[0]


@pytest.mark.parametrize('projected,eligibility,valid', [
    ('SUM(r.minutes) - l.capacity', 'excess > 0', True),
    ('SUM(r.minutes) - l.capacity', 'l.capacity < SUM(r.minutes)', True),
    ('SUM(r.minutes) - l.capacity', 'SUM(r.minutes) > 0', False),
    ('SUM(r.minutes) - l.capacity', 'excess >= 0', False),
    ('SUM(r.minutes)', 'SUM(r.minutes) > l.capacity', False),
])
def test_group_sum_difference_checks_the_output_and_original_comparison(projected, eligibility, valid):
    from agent.nodes.planner import _ground_read_step

    schema = {'labs': {'columns': [{'name': 'id', 'pk': 1}, {'name': 'name'}, {'name': 'capacity'}]},
              'bookings': {'columns': [{'name': 'lab_id'}, {'name': 'minutes'}, {'name': 'status'}]}}
    step = {'target_entity': 'labs', 'group_by': [{'table': 'labs', 'column': 'id'}],
            'aggregates': [], 'predicates': [], 'order_by': [], 'having': [
                {'aggregate': 'SUM', 'column': {'table': 'bookings', 'column': 'minutes'}, 'operator': '>', 'threshold': 0},
            ]}
    state = {'intent': 'data_question', 'requested_entity': 'labs', 'user_request': (
        'Which labs exceeded capacity? Return name and excess. '
        'Excess means sum of accepted booking minutes minus capacity is greater than zero.'), 'plan': [step]}
    sql = (f"SELECT l.name, {projected} AS excess FROM labs l JOIN bookings r ON l.id = r.lab_id "
           f"WHERE r.status = 'accepted' GROUP BY l.id HAVING {eligibility}")
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason
    extra = f"{state['user_request']} Also require the sum of booking minutes to be positive."
    explicit = {**step}
    _ground_read_step(explicit, schema, extra)
    assert explicit['having'] == step['having']
    _ground_read_step(step, schema, state['user_request'])
    assert not step['having']


@pytest.mark.parametrize("group,extra,valid", [
    ("p.id, p.name", "", True),
    ("p.id", "", True),
    ("p.name", "", False),
    ("p.id, p.name, e.amount_cents", "", False),
    ("p.id, p.name", ", COUNT(*)", False),
])
def test_per_entity_grouping_keeps_same_name_entities_separate_without_extra_columns(group, extra, valid):
    schema = {
        "programs": {"kind": "table", "columns": [{"name": "id", "type": "INTEGER", "pk": 1}, {"name": "name"}]},
        "expenses": {"kind": "table", "columns": [{"name": "program_id"}, {"name": "amount_cents"}]},
    }
    state = {"intent": "data_question", "user_request": (
        "For each grant program, show its name and average amount_cents. Return only those two columns."
    ), "plan": [{"target_entity": "programs", "group_by": [{"table": "programs", "column": "name"}]}]}
    sql = (f"SELECT p.name, AVG(e.amount_cents){extra} FROM programs p JOIN expenses e ON e.program_id = p.id "
           f"GROUP BY {group}")
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


def test_only_label_needs_projection_when_grouping_by_entity_key(shop):
    step = {"target_entity": "orders", "group_by": [
        {"table": "orders", "column": "id"}, {"table": "orders", "column": "region"},
    ]}
    state = {"intent": "data_question", "user_request": "For each order, show its region and total amount.", "plan": [step]}
    sql = "SELECT region, SUM(amount) FROM orders GROUP BY id, region"
    accepted, reason = verify_sql_evidence([parse_one(sql)], get_schema(shop), state)
    assert accepted, reason
    assert not verify_sql_evidence([parse_one("SELECT SUM(amount) FROM orders GROUP BY id, region")], get_schema(shop), state)[0]


@pytest.mark.parametrize("group_key,valid", [("program_id", True), ("state", False)])
def test_grouped_lookup_can_project_a_label_instead_of_the_entity_key(group_key, valid):
    schema = {
        "programs": {"kind": "table", "columns": [{"name": "id", "pk": 1}, {"name": "name"}]},
        "expenses": {"kind": "table", "columns": [{"name": "program_id"}, {"name": "state"}, {"name": "amount_cents"}],
                     "foreign_keys": [{"from": "program_id", "table": "programs", "to": "id"}]},
    }
    state = {"intent": "data_question", "user_request": (
        "For each funded program with at least 2 expenses, show its name and average amount_cents. Return only those two columns."
    ), "plan": [{"target_entity": "programs", "group_by": [{"table": "programs", "column": "id"}]}]}
    sql = (f"WITH scores AS (SELECT {group_key} AS program_key, AVG(amount_cents) AS mean FROM expenses "
           f"GROUP BY {group_key} HAVING COUNT(*) >= 2) "
           "SELECT p.name, s.mean FROM programs p JOIN scores s ON p.id = s.program_key")
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


def test_fact_group_key_is_equivalent_to_joined_entity_key():
    schema = {
        "entries": {"kind": "table", "columns": [{"name": "team_id"}, {"name": "score"}]},
        "teams": {"kind": "table", "columns": [{"name": "id", "pk": 1}, {"name": "name"}]},
    }
    step = {"target_entity": "teams", "group_by": [{"table": "entries", "column": "team_id"}],
            "metric_relationships": [{"entity_table": "teams", "entity_column": "id",
                                      "fact_table": "entries", "fact_column": "team_id"}]}
    state = {"intent": "data_question", "plan": [step], "user_request": (
        "Which single team has the highest average score among teams with at least 2 entries?"
    )}
    sql = ("SELECT t.name, e.mean FROM (SELECT team_id, AVG(score) AS mean FROM entries "
           "GROUP BY team_id HAVING COUNT(*) >= 2) e JOIN teams t ON t.id = e.team_id "
           "ORDER BY e.mean DESC LIMIT 1")
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted, reason


@pytest.mark.parametrize("join_key,valid", [("zone", True), ("zone, n", False)])
def test_entity_grain_survives_only_a_unique_lookup_join_between_ctes(join_key, valid):
    schema = {"stations": {"kind": "table", "columns": [
        {"name": "id", "pk": 1}, {"name": "name"}, {"name": "zone"}, {"name": "n"},
    ]}}
    step = {"target_entity": "stations", "group_by": [{"table": "stations", "column": "id"}]}
    state = {"intent": "data_question", "plan": [step], "user_request": (
        "Which stations are above the average of the other stations in their zone? Return name and n."
    )}
    sql = ("WITH counts AS (SELECT id, name, zone, n FROM stations), "
           f"peers AS (SELECT zone, COUNT(*) AS size, SUM(n) AS total FROM counts GROUP BY {join_key}), "
           "comparison AS (SELECT c.name, c.n FROM counts c JOIN peers p ON p.zone = c.zone "
           "WHERE c.n * (p.size - 1) > p.total - c.n) SELECT name, n FROM comparison")
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("one_per_region,valid", [(False, True), (True, False)])
def test_tied_winners_keep_entity_rows_instead_of_collapsing_the_partition(one_per_region, valid):
    schema = {
        "sites": {"kind": "table", "columns": [{"name": "site_id", "pk": 1}, {"name": "region"}]},
        "jobs": {"kind": "table", "columns": [{"name": "job_id", "pk": 1}, {"name": "site_id"}, {"name": "cents"}]},
    }
    step = {"target_entity": "jobs", "group_by": [{"table": "sites", "column": "region"}]}
    state = {"intent": "data_question", "plan": [step], "user_request": (
        "Within each region, which jobs have the highest total cents? Return every tied job; show region, job_id and total."
    )}
    function = "ROW_NUMBER" if one_per_region else "DENSE_RANK"
    query = ("WITH totals AS (SELECT s.region, j.job_id, SUM(j.cents) AS total FROM jobs j "
             "JOIN sites s ON s.site_id = j.site_id GROUP BY s.region, j.job_id), "
             f"ranked AS (SELECT region, job_id, total, {function}() OVER (PARTITION BY region ORDER BY total DESC) AS r "
             "FROM totals) SELECT region, job_id, total FROM ranked WHERE r = 1")
    accepted, reason = verify_sql_evidence([parse_one(query)], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("join_key,valid", [("job_id", True), ("charge_id", False)])
def test_per_job_metrics_accept_independent_aggregates_at_the_job_grain(join_key, valid):
    schema = {
        "jobs": {"kind": "table", "columns": [{"name": "job_id", "pk": 1, "type": "INTEGER"}]},
        "visits": {"kind": "table", "columns": [{"name": "job_id"}],
                   "foreign_keys": [{"from": "job_id", "table": "jobs", "to": "job_id"}]},
        "charges": {"kind": "table", "columns": [{"name": "job_id"}, {"name": "charge_id"}, {"name": "cents"}],
                    "foreign_keys": [{"from": "job_id", "table": "jobs", "to": "job_id"}]},
    }
    step = {"target_entity": "jobs", "group_by": [{"table": "jobs", "column": "job_id"}],
            "metric_relationships": [
                {"entity_table": "jobs", "entity_column": "job_id", "fact_table": table, "fact_column": "job_id"}
                for table in ("visits", "charges")
            ]}
    state = {"intent": "data_question", "plan": [step], "user_request": (
        "For every job, including those with zero visits, show the job_id, visit count and total cents."
    )}
    sql = ("WITH visits_by_job AS (SELECT job_id, COUNT(*) AS n FROM visits GROUP BY job_id), "
           f"charges_by_job AS (SELECT {join_key} AS charge_key, SUM(cents) AS total FROM charges GROUP BY {join_key}) "
           "SELECT j.job_id, COALESCE(v.n, 0), COALESCE(c.total, 0) FROM jobs j "
           "LEFT JOIN visits_by_job v ON v.job_id = j.job_id LEFT JOIN charges_by_job c ON c.charge_key = j.job_id")
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("column,valid", [("visit_id", True), ("engineer_id", False)])
def test_grouped_count_star_satisfies_count_of_a_not_null_column(column, valid):
    schema = {
        "jobs": {"kind": "table", "columns": [{"name": "job_id", "pk": 1, "type": "INTEGER"}]},
        "visits": {"kind": "table", "columns": [{"name": "visit_id", "pk": 1, "type": "INTEGER"},
                                                {"name": "job_id"}, {"name": "engineer_id"}],
                   "foreign_keys": [{"from": "job_id", "table": "jobs", "to": "job_id"}]},
        "charges": {"kind": "table", "columns": [{"name": "charge_id", "pk": 1, "type": "INTEGER"},
                                                 {"name": "job_id"}, {"name": "cents"}],
                    "foreign_keys": [{"from": "job_id", "table": "jobs", "to": "job_id"}]},
    }
    step = {"target_entity": "jobs", "group_by": [{"table": "jobs", "column": "job_id"}],
            "aggregates": [{"table": "visits", "column": column, "function": "COUNT", "distinct": False},
                           {"table": "charges", "column": "cents", "function": "SUM", "distinct": False}],
            "metric_relationships": [
                {"entity_table": "jobs", "entity_column": "job_id", "fact_table": table, "fact_column": "job_id"}
                for table in ("visits", "charges")
            ]}
    state = {"intent": "data_question", "plan": [step], "requested_entity": "jobs"}
    sql = ("SELECT j.job_id, COALESCE(v.n, 0), COALESCE(c.total, 0) FROM jobs j "
           "LEFT JOIN (SELECT job_id, COUNT(*) AS n FROM visits GROUP BY job_id) v ON v.job_id = j.job_id "
           "LEFT JOIN (SELECT job_id, SUM(cents) AS total FROM charges GROUP BY job_id) c ON c.job_id = j.job_id")
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("projection,group,valid", [
    ("COUNT(v.visit_id), SUM(c.cents)", "j.job_id", False),
    ("COUNT(DISTINCT v.visit_id), SUM(c.cents)", "j.job_id", False),
    ("COUNT(DISTINCT v.visit_id), COUNT(DISTINCT c.charge_id)", "j.job_id", True),
    ("COUNT(v.visit_id), SUM(c.cents)", "v.visit_id, c.charge_id", True),
])
def test_aggregates_over_sibling_facts_check_multiplication_at_the_group_grain(projection, group, valid):
    schema = {
        "jobs": {"kind": "table", "columns": [{"name": "job_id", "pk": 1}]},
        "visits": {"kind": "table", "columns": [{"name": "visit_id", "pk": 1}, {"name": "job_id"}],
                   "foreign_keys": [{"from": "job_id", "table": "jobs", "to": "job_id"}]},
        "charges": {"kind": "table", "columns": [{"name": "charge_id", "pk": 1}, {"name": "job_id"}, {"name": "cents"}],
                    "foreign_keys": [{"from": "job_id", "table": "jobs", "to": "job_id"}]},
    }
    sql = (f"SELECT {projection} FROM jobs j LEFT JOIN visits v ON v.job_id = j.job_id "
           f"LEFT JOIN charges c ON c.job_id = j.job_id GROUP BY {group}")
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, {"intent": "data_question"})
    assert accepted == valid, reason
    if not valid:
        assert "fanout" in reason.lower()


@pytest.mark.parametrize("partition,order,valid", [
    ("s.site_id", "j.closed_at DESC, j.job_id DESC", True),
    ("s.site_id", "j.closed_at DESC, j.job_id ASC", False),
    ("s.region", "j.closed_at DESC, j.job_id DESC", False),
])
def test_latest_job_projection_accepts_partition_rank_at_the_site_grain(partition, order, valid):
    schema = {
        "service_sites": {"kind": "table", "columns": [{"name": "site_id", "pk": 1, "type": "INTEGER"},
                                                      {"name": "site_code"}, {"name": "region"}]},
        "jobs": {"kind": "table", "columns": [{"name": "site_id"}, {"name": "job_id"}, {"name": "closed_at"}],
                 "foreign_keys": [{"from": "site_id", "table": "service_sites", "to": "site_id"}]},
    }
    step = {"target_entity": "service_sites", "group_by": [{"table": "service_sites", "column": "site_code"}]}
    state = {"intent": "data_question", "plan": [step], "user_request": (
        "For each site, return the site code and job_id with the latest closed_at. When timestamps tie, choose the higher job_id. "
        "Return only those two columns, sorted by site code ascending."
    )}
    sql = ("SELECT site_code, job_id FROM (SELECT s.site_code, j.job_id, "
           f"ROW_NUMBER() OVER (PARTITION BY {partition} ORDER BY {order}) AS position "
           "FROM service_sites s JOIN jobs j ON s.site_id = j.site_id) WHERE position = 1 ORDER BY site_code")
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("selection,valid", [
    ("j.job_id = (SELECT other.job_id FROM jobs other WHERE other.site_id = s.site_id "
     "AND other.state = 'completed' ORDER BY other.closed_at DESC, other.job_id DESC LIMIT 1)", True),
    ("j.closed_at = (SELECT MAX(other.closed_at) FROM jobs other WHERE other.site_id = s.site_id "
     "AND other.state = 'completed') AND j.job_id = (SELECT MAX(other.job_id) FROM jobs other "
     "WHERE other.site_id = s.site_id AND other.closed_at = j.closed_at AND other.state = 'completed')", True),
    ("j.closed_at = (SELECT MAX(other.closed_at) FROM jobs other WHERE other.site_id = s.site_id "
     "AND other.state = 'completed')", False),
    ("j.job_id = (SELECT other.job_id FROM jobs other WHERE other.site_id = s.site_id "
     "ORDER BY other.closed_at DESC, other.job_id DESC LIMIT 1)", False),
    ("j.job_id = (SELECT other.job_id FROM jobs other WHERE other.state = 'completed' "
     "ORDER BY other.closed_at DESC, other.job_id DESC LIMIT 1)", False),
    ("NOT EXISTS (SELECT 1 FROM jobs other WHERE other.site_id = s.site_id "
     "AND other.state = 'completed' AND (other.closed_at, other.job_id) > (j.closed_at, j.job_id))", True),
    ("NOT EXISTS (SELECT 1 FROM jobs other WHERE other.site_id = s.site_id "
     "AND other.state = 'completed' AND (other.closed_at > j.closed_at OR "
     "(other.closed_at = j.closed_at AND other.job_id > j.job_id)))", True),
    ("NOT EXISTS (SELECT 1 FROM jobs other WHERE other.site_id = s.site_id "
     "AND other.state = 'completed' AND other.closed_at > j.closed_at)", False),
])
def test_latest_per_entity_tie_breaking_is_required_even_without_plan_groups(selection, valid):
    schema = {
        "service_sites": {"kind": "table", "columns": [{"name": "site_id", "pk": 1}, {"name": "site_code"}]},
        "jobs": {"kind": "table", "columns": [{"name": "job_id", "pk": 1}, {"name": "site_id"},
                                             {"name": "closed_at"}, {"name": "state"}],
                 "foreign_keys": [{"from": "site_id", "table": "service_sites", "to": "site_id"}]},
    }
    state = {"intent": "data_question", "plan": [{}], "user_request": (
        "For each site with a completed job (state = 'completed'), return the site code and the job_id with "
        "the latest closed_at. When timestamps tie, choose the higher job_id. Sort by site code."
    )}
    sql = ("SELECT s.site_code, j.job_id FROM service_sites s JOIN jobs j ON j.site_id = s.site_id "
           f"WHERE j.state = 'completed' AND {selection} ORDER BY s.site_code")
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], schema, state)
    assert accepted == valid, reason


def test_latest_ranked_cte_joined_on_row_number_one_is_accepted_without_plan_groups():
    schema = {
        "service_sites": {"kind": "table", "columns": [{"name": "site_id", "pk": 1}, {"name": "site_code"}]},
        "jobs": {"kind": "table", "columns": [{"name": "job_id", "pk": 1}, {"name": "site_id"},
                                             {"name": "closed_at"}, {"name": "state"}],
                 "foreign_keys": [{"from": "site_id", "table": "service_sites", "to": "site_id"}]},
    }
    state = {"intent": "data_question", "plan": [{}], "user_request": (
        "For each site with a completed job (state = 'completed'), return the site code and the job_id with "
        "the latest closed_at. When timestamps tie, choose the higher job_id. Sort by site code."
    )}
    sql = ("WITH ranked AS (SELECT j.site_id, j.job_id, ROW_NUMBER() OVER "
           "(PARTITION BY j.site_id ORDER BY j.closed_at DESC, j.job_id DESC) AS rn "
           "FROM jobs j WHERE j.state = 'completed') "
           "SELECT s.site_code, r.job_id FROM service_sites s "
           "JOIN ranked r ON r.site_id = s.site_id AND r.rn = 1 ORDER BY s.site_code")
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], schema, state)
    assert accepted, reason


def test_latest_ranked_cte_from_jobs_joining_sites_is_accepted_with_site_code_groups():
    schema = {
        "service_sites": {"kind": "table", "columns": [{"name": "site_id", "pk": 1}, {"name": "site_code"}]},
        "jobs": {"kind": "table", "columns": [{"name": "job_id", "pk": 1}, {"name": "site_id"},
                                             {"name": "closed_at"}, {"name": "state"}],
                 "foreign_keys": [{"from": "site_id", "table": "service_sites", "to": "site_id"}]},
    }
    step = {"target_entity": "service_sites",
            "group_by": [{"table": "service_sites", "column": "site_code"}]}
    state = {"intent": "data_question", "plan": [step], "user_request": (
        "For each site with a completed job (state = 'completed'), return the site code and the job_id with "
        "the latest closed_at. When timestamps tie, choose the higher job_id. Sort by site code."
    )}
    sql = ("WITH latest_completed AS (SELECT s.site_code, j.job_id, ROW_NUMBER() OVER "
           "(PARTITION BY j.site_id ORDER BY j.closed_at DESC, j.job_id DESC) AS rn "
           "FROM jobs j JOIN service_sites s ON j.site_id = s.site_id WHERE j.state = 'completed') "
           "SELECT site_code, job_id FROM latest_completed WHERE rn = 1 ORDER BY site_code ASC")
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], schema, state)
    assert accepted, reason


@pytest.mark.parametrize("with_groups", [True, False])
@pytest.mark.parametrize("sources", ["sites s JOIN ranked r", "ranked r JOIN sites s"])
@pytest.mark.parametrize("on,valid", [("r.site_id = s.site_id", True), ("r.job_id = s.site_id", False)])
def test_latest_row_can_rank_by_the_fact_key_before_joining_the_label(on, valid, sources, with_groups):
    schema = {
        "sites": {"kind": "table", "columns": [{"name": "site_id", "pk": 1}, {"name": "site_code"}]},
        "jobs": {"kind": "table", "columns": [{"name": "site_id"}, {"name": "job_id"}, {"name": "closed_at"}],
                 "foreign_keys": [{"from": "site_id", "table": "sites", "to": "site_id"}]},
    }
    step = {"target_entity": "sites"}
    if with_groups:
        step["group_by"] = [{"table": "sites", "column": "site_id"}]
    state = {"intent": "data_question", "plan": [step], "user_request": (
        "For each site, return the site code and job_id with the latest closed_at. When timestamps tie, choose the higher job_id."
    )}
    sql = ("WITH ranked AS (SELECT j.*, ROW_NUMBER() OVER (PARTITION BY site_id ORDER BY closed_at DESC, job_id DESC) "
           f"AS position FROM jobs j) SELECT s.site_code, r.job_id FROM {sources} ON {on} WHERE r.position = 1")
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("sql,valid", [
    ("SELECT AVG(value) AS median FROM samples", False),
    ("WITH means AS (SELECT AVG(value) AS result FROM samples) SELECT result AS median FROM means", False),
    ("WITH ordered AS (SELECT value, ROW_NUMBER() OVER (ORDER BY value) AS pos, COUNT(*) OVER () AS n "
     "FROM samples WHERE value IS NOT NULL) SELECT AVG(value) AS median FROM ordered WHERE pos BETWEEN (n+1)/2 AND (n+2)/2", True),
])
def test_mean_of_all_values_is_not_a_median(sql, valid):
    schema = {"samples": {"kind": "table", "columns": [{"name": "value"}]}}
    state = {"intent": "data_question", "user_request": "What is the median value? Ignore NULLs."}
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("filter_sql,request_suffix,valid", [
    ("value IS NOT NULL", "", True),
    ("value IS NOT NULL AND value BETWEEN 0 AND 0", "", False),
    ("value IS NOT NULL AND value = 0", " Use value = 0.", True),
    ("1 = 1", "", False),
])
def test_median_accepts_a_prefiltered_cte_without_treating_null_as_zero(filter_sql, request_suffix, valid):
    schema = {"samples": {"kind": "table", "columns": [{"name": "value"}]}}
    state = {"intent": "data_question", "user_request": "What is the median value? Ignore NULLs." + request_suffix}
    sql = (f"WITH known(v) AS (SELECT value FROM samples WHERE {filter_sql}), "
           "ordered AS (SELECT v, ROW_NUMBER() OVER (ORDER BY v) AS pos, COUNT(*) OVER () AS n FROM known) "
           "SELECT AVG(v) AS median FROM ordered WHERE pos BETWEEN (n+1)/2 AND (n+2)/2")
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("middle_rows, valid", [
    ("WHERE pos BETWEEN (n+1)/2 AND (n+2)/2", True),
    ("WHERE pos BETWEEN (n+1)/2 AND (n+3)/2", False),
    ("", False),
])
def test_median_can_select_the_middle_rows_in_a_separate_cte(middle_rows, valid):
    schema = {"samples": {"columns": [{"name": "value"}]}}
    state = {"intent": "data_question", "user_request": "What is the median value? Skip missing values."}
    sql = ("WITH ranked AS (SELECT value, ROW_NUMBER() OVER (ORDER BY value) AS pos, "
           "COUNT(*) OVER () AS n FROM samples WHERE value IS NOT NULL), "
           f"mids AS (SELECT value FROM ranked {middle_rows}) SELECT AVG(value) AS median FROM mids")
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("order,valid", [
    ("p.score DESC, p.region ASC", True),
    ("p.region ASC, p.score DESC", False),
    ("p.score ASC, p.region ASC", False),
])
def test_resumed_winner_checks_computed_measure_before_tie_breaker(shop, order, valid):
    previous = "SELECT region, SUM(amount) AS score FROM orders GROUP BY region"
    state = {
        "intent": "data_question", "target_db": "shop", "user_request": "Which one came out ahead?",
        "prior_run": {"database": "shop", "validated_sql": [previous],
                      "result_columns": ["region", "score"], "result_truncated": False},
        "clarifications": ["Highest score. Break ties by region ascending. Just region and score, please."],
        "plan": [{"limit": 1, "prior_result_order": [("score", "DESC"), ("region", "ASC")]}],
    }
    sql = f"SELECT p.region, p.score FROM ({previous}) p WHERE p.score IS NOT NULL ORDER BY {order} LIMIT 1"
    accepted, reason = verify_sql_evidence([parse_one(sql)], get_schema(shop), state)
    assert accepted == valid, reason


@pytest.mark.parametrize("formula,valid", [
    ("COALESCE(ROUND(100.0 * COUNT(DISTINCT c.job_id) / COUNT(DISTINCT j.id), 1), 0)", True),
    ("ROUND(100.0 * COUNT(DISTINCT c.job_id) / COUNT(DISTINCT j.id), 1)", False),
    ("COUNT(DISTINCT j.id)", False),
])
def test_scalar_percentage_does_not_project_its_denominator_and_handles_empty_populations(formula, valid):
    schema = {
        "jobs": {"kind": "table", "columns": [{"name": "id", "pk": 1}]},
        "charges": {"kind": "table", "columns": [{"name": "job_id"}, {"name": "status"}],
                    "foreign_keys": [{"from": "job_id", "table": "jobs", "to": "id"}]},
    }
    step = {"target_entity": "jobs", "group_by": [{"table": "jobs", "column": "id"}],
            "aggregates": [{"function": "COUNT", "table": "jobs", "column": "id"}],
            "metric_relationships": [{"entity_table": "jobs", "entity_column": "id", "fact_table": "charges", "fact_column": "job_id"}]}
    state = {"intent": "data_question", "plan": [step], "user_request": (
        "What percentage of jobs had a charge with status = 'paid'? Use every job in the denominator. "
        "Return one percentage rounded to one decimal place, or zero if no jobs match."
    )}
    sql = f"SELECT {formula} AS percentage FROM jobs j LEFT JOIN charges c ON c.job_id = j.id AND c.status = 'paid'"
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
    assert accepted == valid, reason


@pytest.fixture
def cohort_schema():
    path = create_database("cohorts")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE stations (id INTEGER PRIMARY KEY);
            CREATE TABLE visits (id INTEGER PRIMARY KEY, station_id INTEGER NOT NULL REFERENCES stations(id),
                                 visited_on TEXT NOT NULL, outcome TEXT);
            CREATE TABLE credits (station_id INTEGER NOT NULL REFERENCES stations(id), posted_on TEXT, state TEXT);
        """)
    return get_schema(path)


@pytest.mark.parametrize("numerator,denominator,valid", [
    ("n", "d", True), ("year_round", "d", False), ("n", "n", False), ("n", "year_round", False),
    ("n", "all_stations", False), ("uncorrelated", "d", False),
    ("separate_visits", "d", False), ("visits_count", "d", False),
])
def test_scalar_percentage_binds_filters_to_each_count(cohort_schema, numerator, denominator, valid):
    prefix = "v.visited_on >= '2026-06-01' AND v.visited_on < '2026-07-01'"
    from_stations = "SELECT COUNT(*) FROM stations s WHERE EXISTS (SELECT 1 FROM visits v WHERE "
    same_station = "v.station_id = s.id"
    queries = {
        "n": f"{from_stations}{same_station} AND {prefix} AND v.outcome='flagged')",
        "d": f"{from_stations}{same_station} AND {prefix})",
        "year_round": f"{from_stations}{same_station} AND v.outcome='flagged')",
        "all_stations": "SELECT COUNT(*) FROM stations",
        "uncorrelated": f"{from_stations}v.station_id <> s.id AND {prefix} AND v.outcome='flagged')",
        "separate_visits": f"{from_stations}{same_station} AND {prefix}) AND EXISTS "
                           f"(SELECT 1 FROM visits v WHERE {same_station} AND v.outcome='flagged')",
        "visits_count": f"SELECT COUNT(*) FROM visits v WHERE {prefix} AND v.outcome='flagged'",
    }
    sql = (f"WITH counts AS (SELECT ({queries[numerator]}) AS n, ({queries[denominator]}) AS d) "
           "SELECT CASE WHEN d = 0 THEN 0 ELSE ROUND(100.0 * n / d, 1) END AS percentage FROM counts")
    state = {"intent": "data_question", "plan": [{"target_entity": "stations"}], "user_request": (
        "Of the stations we visited in June 2026, what percentage had at least one visit whose outcome was 'flagged' "
        "that month? Count stations, not visits; if none qualified, use zero. Return one percentage rounded to one decimal place."
    )}
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], cohort_schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("aggregate,join,dates,valid", [
    ("CASE", "JOIN visits v ON v.station_id=s.id", "half_open", True),
    ("FILTER", "JOIN visits v ON v.station_id=s.id", "half_open", True),
    ("CASE", "JOIN visits v ON v.station_id=s.id", "calendar", True),
    ("CASE", "JOIN visits v ON v.station_id=s.id", "truncated", False),
    ("CASE", "CROSS JOIN visits v", "half_open", False),
    ("CASE", "JOIN visits v ON v.id=s.id", "half_open", False),
])
def test_scalar_percentage_counts_the_same_joined_population(cohort_schema, aggregate, join, dates, valid):
    numerator = ("COUNT(DISTINCT CASE WHEN v.outcome = 'flagged' THEN s.id END)" if aggregate == "CASE" else
                 "COUNT(DISTINCT s.id) FILTER (WHERE v.outcome = 'flagged')")
    period = {
        "half_open": "v.visited_on >= '2026-06-01' AND v.visited_on < '2026-07-01'",
        "calendar": "DATE(v.visited_on) BETWEEN '2026-06-01' AND '2026-06-30'",
        "truncated": "v.visited_on BETWEEN '2026-06-01' AND '2026-06-30'",
    }[dates]
    sql = (f"SELECT COALESCE(ROUND(100.0 * {numerator} / COUNT(DISTINCT s.id), 1), 0) AS percentage "
           f"FROM stations s {join} WHERE {period}")
    state = {"intent": "data_question", "plan": [{"target_entity": "stations"}], "user_request": (
        "Of the stations with visits in June 2026, what percentage had a visit whose outcome was 'flagged' that month? "
        "If none qualified, use zero. Return one percentage rounded to one decimal place."
    )}
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], cohort_schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("key,valid", [("DATE(visited_on)", True), ("SUBSTR(visited_on, 1, 10)", True), ("visited_on", False)])
def test_scalar_percentage_accepts_declared_foreign_keys_and_checks_date_grain(cohort_schema, key, valid):
    sql = ("WITH active AS (SELECT station_id FROM visits WHERE SUBSTR(visited_on, 1, 7) = '2026-06' "
           f"AND outcome = 'completed' GROUP BY station_id HAVING COUNT(DISTINCT {key}) >= 2) "
           "SELECT COALESCE(ROUND(100.0 * (SELECT COUNT(*) FROM active WHERE station_id IN "
           "(SELECT station_id FROM credits WHERE posted_on >= '2026-06-01' AND posted_on < '2026-07-01' AND state='posted')) "
           "/ NULLIF(COUNT(*), 0), 1), 0) AS percentage FROM active")
    state = {"intent": "data_question", "plan": [{"target_entity": "stations"}], "user_request": (
        "Among stations with completed visits on two or more different calendar dates in June 2026, what percentage had "
        "a posted credit in June 2026? Count stations, not visits or credits. If nobody qualifies, use zero. "
        "Return one percentage rounded to one decimal place."
    )}
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], cohort_schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("article,operator,correlation,extra_filter,valid", [
    ("a", "EXISTS", "=", "", True),
    ("a", "NOT EXISTS", "=", "", False),
    ("no", "NOT EXISTS", "=", "", True),
    ("no", "EXISTS", "=", "", False),
    ("no", "NOT EXISTS", "<>", "", False),
    ("no", "NOT EXISTS", "=", "AND posted_on < '2026-06-20'", False),
])
def test_scalar_percentage_binds_absence_only_to_the_qualifying_count(
    cohort_schema, article, operator, correlation, extra_filter, valid,
):
    sql = ("WITH active AS (SELECT DISTINCT station_id FROM visits WHERE SUBSTR(visited_on, 1, 7) = '2026-06') "
           f"SELECT COALESCE(ROUND(100.0 * COUNT(CASE WHEN {operator} (SELECT 1 FROM credits c "
           f"WHERE c.station_id {correlation} a.station_id AND c.state='posted' "
           f"AND SUBSTR(posted_on, 1, 7) = '2026-06' {extra_filter}) THEN 1 END) / COUNT(*), 1), 0) "
           "AS percentage FROM active a")
    state = {"intent": "data_question", "plan": [{"target_entity": "stations"}], "user_request": (
        f"Among stations with visits in June 2026, what percentage had {article} posted credit in June 2026? "
        "If nobody qualifies, use zero. Return one percentage rounded to one decimal place."
    )}
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], cohort_schema, state)
    assert accepted == valid, reason


def test_named_category_filter_beats_an_adjacent_common_verb(shop):
    state = {"intent": "data_question", "requested_entity": "orders", "plan": [{}],
             "user_request": "Eligible rows are orders where region = 'East' and amount > 50. Return the total."}
    valid, reason = verify_sql_evidence([parse_one("SELECT SUM(amount) FROM orders WHERE region = 'East' AND amount > 50")],
                                        get_schema(shop), state)
    assert valid, reason


@pytest.fixture
def sampling_schema(tmp_path):
    path = tmp_path / "sampling.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript("""
            CREATE TABLE sites(site_code TEXT PRIMARY KEY NOT NULL);
            CREATE TABLE sensors(sensor_id INTEGER PRIMARY KEY, region TEXT);
            CREATE TABLE readings(read_id INTEGER PRIMARY KEY, site_ref TEXT NOT NULL REFERENCES sites(site_code),
                sensor_ref INTEGER NOT NULL REFERENCES sensors(sensor_id), sampled_at TEXT, status TEXT, magnitude REAL);
            CREATE TABLE reviews(read_ref INTEGER NOT NULL REFERENCES readings(read_id), outcome TEXT);
        """)
    return get_schema(path)


@pytest.mark.parametrize("projection,correlation,valid", [
    ("DISTINCT s.site_code", "r.read_id", True), ("s.site_code", "r.read_id", False),
    ("DISTINCT s.site_code", "r.sensor_ref", False),
])
def test_missing_child_is_checked_on_the_selected_fact(sampling_schema, projection, correlation, valid):
    sql = (f"SELECT {projection} FROM sites s JOIN readings r ON r.site_ref=s.site_code WHERE NOT EXISTS "
           f"(SELECT 1 FROM reviews v WHERE v.read_ref={correlation} AND v.outcome='approved') ORDER BY s.site_code")
    step = {"target_entity": "sites", "predicates": [{"table": "reviews", "column": "outcome", "operator": "=", "value": "approved"}],
            "group_by": [{"table": "sites", "column": "site_code"}]}
    request = "Find sites with a reading for which no review was approved. Return just site_code once per site, in ascending order."
    accepted, reason = verify_sql_evidence([parse_one(sql)], sampling_schema, {"intent": "data_question", "plan": [step], "user_request": request})
    assert accepted == valid, reason


@pytest.mark.parametrize("operator,valid", [("=", True), ("!=", False)])
def test_no_matching_child_does_not_negate_its_outcome(sampling_schema, operator, valid):
    from agent.nodes.planner import _ground_read_step

    request = ("Find sites with a reading for which no review was approved. Use review outcome 'approved'. "
               "Return just site_code once per site, in ascending order.")
    predicate = {"table": "reviews", "column": "outcome", "operator": "!=", "value": "approved"}
    step = {"target_entity": "sites", "predicates": [predicate], "group_by": [], "order_by": [], "aggregates": []}
    sql = ("SELECT DISTINCT s.site_code FROM sites s JOIN readings r ON r.site_ref = s.site_code WHERE NOT EXISTS "
           f"(SELECT 1 FROM reviews v WHERE v.read_ref = r.read_id AND v.outcome {operator} 'approved') ORDER BY s.site_code")
    state = {"intent": "data_question", "user_request": request, "plan": [step]}
    accepted, reason = verify_sql_evidence([parse_one(sql)], sampling_schema, state)
    assert accepted == valid, reason
    _ground_read_step(step, sampling_schema, request)
    assert step["predicates"] == [{**predicate, "operator": "="}]


@pytest.mark.parametrize("distinct,extra_join,valid", [("DISTINCT ", "", True), ("", "", True),
    ("DISTINCT ", "JOIN readings r ON r.site_ref=s.site_code", False)])
def test_count_of_a_unique_non_null_key_matches_a_row_count(sampling_schema, distinct, extra_join, valid):
    # A DISTINCT key equals COUNT(*) on the entity, but not over duplicated joined rows.
    query = f"SELECT COUNT({distinct}s.site_code) FROM sites s {extra_join}"
    step = {"target_entity": "sites", "aggregates": [{"function": "COUNT", "table": "sites", "column": "*", "distinct": False}]}
    accepted, reason = verify_sql_evidence([parse_one(query)], sampling_schema,
        {"intent": "data_question", "user_request": "Count the rows.", "plan": [step]})
    assert accepted == valid, reason


@pytest.mark.parametrize("site_key,sensor_key,region,valid", [
    ("r.site_ref", "r.sensor_ref", "d.region='North'", True),
    ("r.read_id", "r.sensor_ref", "d.region='North'", False), ("r.site_ref", "r.read_id", "d.region='North'", False),
    ("r.site_ref", "r.sensor_ref", "d.region=LOWER('North')", False),
    ("r.site_ref", "r.sensor_ref", "LOWER(d.region)=LOWER('North')", True),
])
def test_global_coverage_checks_both_foreign_keys(sampling_schema, site_key, sensor_key, region, valid):
    request = "How many sites have an approved reading on every sensor in the North region? Return a single column named site_count."
    step = {"target_entity": "sites", "predicates": [
        {"table": "readings", "column": "status", "operator": "=", "value": "approved"},
        {"table": "sensors", "column": "region", "operator": "=", "value": "North"},
    ], "aggregates": [{"table": "sites", "column": "*", "function": "COUNT", "distinct": False}]}
    sql = ("SELECT COUNT(DISTINCT s.site_code) AS site_count FROM sites s WHERE NOT EXISTS (SELECT 1 FROM sensors d "
           f"WHERE {region} AND NOT EXISTS (SELECT 1 FROM readings r WHERE {site_key}=s.site_code "
           f"AND {sensor_key}=d.sensor_id AND r.status='approved'))")
    accepted, reason = verify_sql_evidence([parse_one(sql)], sampling_schema,
        {"intent": "data_question", "user_request": request, "plan": [step]})
    assert accepted == valid, reason


@pytest.mark.parametrize('date_expression,valid', [('DATE(sampled_at)', True), ('sampled_at', False), ('DATE(\'now\')', False)])
def test_percentage_can_count_distinct_preprojected_calendar_days(sampling_schema, date_expression, valid):
    request = ('Look at sites with verified readings on at least two different calendar dates in May 2026. '
               'What percentage of those sites had no approved review on any of those readings? '
               'Give one column named percentage rounded to one decimal place, or zero if nobody qualified.')
    sql = f'''WITH events AS (SELECT site_ref, read_id, {date_expression} AS day_key FROM readings
                  WHERE status='verified' AND sampled_at >= '2026-05-01' AND sampled_at < '2026-06-01'),
              eligible AS (SELECT site_ref FROM events GROUP BY site_ref HAVING COUNT(DISTINCT day_key) >= 2)
              SELECT COALESCE(ROUND(100.0 * SUM(CASE WHEN NOT EXISTS (SELECT 1 FROM reviews v JOIN events e
               ON e.read_id=v.read_ref WHERE e.site_ref=g.site_ref AND v.outcome='approved') THEN 1 ELSE 0 END)
               / COUNT(*),1),0) AS percentage FROM eligible g'''
    accepted, reason = verify_sql_evidence([parse_one(sql, read='sqlite')], sampling_schema,
        {'intent': 'data_question', 'user_request': request, 'plan': [{'target_entity': 'sites'}]})
    assert accepted == valid, reason


@pytest.mark.parametrize("population,valid", [("", True), (" CROSS JOIN sensors", False)])
def test_coverage_counts_the_full_entity_population_with_an_empty_requirement(sampling_schema, tmp_path, population, valid):
    request = "How many sites have an approved reading on every sensor in the North region? Return a single column named site_count."
    sql = (f"SELECT COUNT(*) AS site_count FROM sites s{population} WHERE NOT EXISTS "
           "(SELECT sensor_id FROM sensors WHERE region='North' EXCEPT "
           "SELECT sensor_ref FROM readings r WHERE r.site_ref=s.site_code AND r.status='approved')")
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], sampling_schema,
        {"intent": "data_question", "user_request": request, "plan": [{"target_entity": "sites"}]})
    assert accepted == valid, reason
    with closing(sqlite3.connect(tmp_path / "sampling.db")) as conn:
        conn.execute("INSERT INTO sites VALUES ('A'),('B')")
        assert (conn.execute(sql).fetchall() == [(2,)]) == valid


@pytest.mark.parametrize("partition,order,keep,measure,valid", [
    ("PARTITION BY region", "DESC", "WHERE pos=1", "COUNT(DISTINCT r.sensor_ref)", True),
    ("", "DESC", "WHERE pos=1", "COUNT(DISTINCT r.sensor_ref)", False),
    ("PARTITION BY region", "ASC", "WHERE pos=1", "COUNT(DISTINCT r.sensor_ref)", False),
    ("PARTITION BY region", "DESC", "", "COUNT(DISTINCT r.sensor_ref)", False),
    ("PARTITION BY region", "DESC", "WHERE pos=1", "COUNT(r.sensor_ref)", False),
])
def test_most_distinct_within_dimensions_preserves_ties_and_partitions(sampling_schema, partition, order, keep, measure, valid):
    request = ("For each sensor region, which sites have the most distinct sensors with approved readings? "
               "Include every site tied for first. Return region, site_code, sensor_count, ordered by region then site_code.")
    sql = (f"WITH totals AS (SELECT d.region, s.site_code, {measure} AS sensor_count FROM readings r "
           "JOIN sites s ON s.site_code=r.site_ref JOIN sensors d ON d.sensor_id=r.sensor_ref WHERE r.status='approved' "
           "GROUP BY d.region,s.site_code), ranked AS (SELECT *, DENSE_RANK() OVER "
           f"({partition} ORDER BY sensor_count {order}) pos FROM totals) SELECT region, site_code, sensor_count FROM ranked "
           f"{keep} ORDER BY region,site_code")
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], sampling_schema,
        {"intent": "data_question", "user_request": request, "plan": [{"target_entity": "sites"}]})
    assert accepted == valid, reason


@pytest.mark.parametrize("join_partition,extreme,returned,valid", [
    ("m.region=t.region AND", "MAX", "t.n", True), ("m.region=t.region AND", "MAX", "m.top_n", True),
    ("", "MAX", "t.n", False), ("m.region=t.region AND", "MIN", "t.n", False),
    ("m.region=t.region AND", "MAX", "1", False),
])
def test_tied_distinct_counts_can_join_the_partition_maximum(sampling_schema, join_partition, extreme, returned, valid):
    request = ("For each sensor region, which sites have the most distinct sensors with approved readings? "
               "Include every site tied for first. Return region, site_code, sensor_count, ordered by region then site_code.")
    sql = ("WITH totals AS (SELECT d.region, r.site_ref, COUNT(DISTINCT r.sensor_ref) AS n FROM readings r "
           "JOIN sensors d ON r.sensor_ref=d.sensor_id WHERE r.status='approved' GROUP BY d.region,r.site_ref), "
           f"best AS (SELECT region, {extreme}(n) AS top_n FROM totals GROUP BY region) "
           f"SELECT t.region, s.site_code, {returned} AS sensor_count FROM totals t JOIN best m "
           f"ON {join_partition} m.top_n=t.n JOIN sites s ON t.site_ref=s.site_code ORDER BY t.region,s.site_code")
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], sampling_schema,
        {"intent": "data_question", "user_request": request, "plan": [{"target_entity": "sites"}]})
    assert accepted == valid, reason


@pytest.mark.parametrize("condition,in_average,explicit,valid", [
    ("", False, False, True), ("AND magnitude > 0", False, False, False),
    ("AND magnitude > 0", True, False, False), ("AND magnitude > 0", False, True, True),
])
def test_known_measure_in_an_average_keeps_zero_and_negative_readings(sampling_schema, condition, in_average, explicit, valid):
    request = ("Which readings exceed the average known magnitude for the same sensor? "
               "A missing magnitude contributes to neither the average nor the answer. List only read_id and magnitude.")
    if explicit:
        request += " Only return positive magnitudes."
    sql = ("SELECT r.read_id,r.magnitude FROM readings r WHERE r.magnitude > (SELECT AVG(magnitude) "
           f"FROM readings a WHERE a.sensor_ref=r.sensor_ref {condition if in_average else ''}) "
           f"{'' if in_average else condition}")
    valid_sql, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], sampling_schema,
        {"intent": "data_question", "user_request": request, "plan": [{"target_entity": "readings"}]})
    assert valid_sql == valid, reason


def test_grounded_plan_keeps_a_whole_month_and_does_not_treat_missing_as_zero(sampling_schema):
    from agent.nodes.planner import _ground_read_step

    def predicate(column, operator, value):
        return {"table": "readings", "column": column, "operator": operator, "value": value}

    step = {"group_by": [], "order_by": [], "aggregates": [], "predicates": [
        predicate("sampled_at", ">=", "2024-02-01"), predicate("sampled_at", "<=", "2024-02-29"),
        predicate("magnitude", ">", 0),
    ]}
    _ground_read_step(step, sampling_schema, "Which February 2024 readings exceeded the average known magnitude?")
    assert step["predicates"] == [predicate("sampled_at", ">=", "2024-02-01"), predicate("sampled_at", "<", "2024-03-01")]


@pytest.mark.parametrize("correlation,inner_status,valid", [
    ("a.sensor_ref=r.sensor_ref", "approved", True),
    ("a.site_ref=r.site_ref", "approved", False),
    ("a.sensor_ref=r.sensor_ref", "pending", False),
    ("1=1", "approved", False),
])
def test_average_for_comparison_stays_internal(sampling_schema, correlation, inner_status, valid):
    request = ("Which approved readings exceed the average known magnitude for the same sensor? "
               "List only read_id and magnitude.")
    sql = ("SELECT r.read_id, r.magnitude FROM readings r WHERE r.status='approved' AND r.magnitude > "
           f"(SELECT AVG(a.magnitude) FROM readings a WHERE {correlation} AND a.status='{inner_status}')")
    step = {"target_entity": "readings", "group_by": [{"table": "readings", "column": "sensor_ref"}],
            "aggregates": [{"table": "readings", "column": "magnitude", "function": "AVG"}]}
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], sampling_schema,
        {"intent": "data_question", "user_request": request, "plan": [step]})
    assert accepted == valid, reason


def test_consecutive_dates_mean_any_eligible_pair(sampling_schema, tmp_path):
    request = ("Which sites had approved readings on two consecutive calendar dates, both in February 2024? "
               "Show each site_code once, sorted ascending.")
    dates = ("WITH days AS (SELECT DISTINCT site_ref, DATE(sampled_at) AS day FROM readings "
             "WHERE status='approved' AND sampled_at>='2024-02-01' AND sampled_at<'2024-03-01') ")
    pairs = (dates + "SELECT DISTINCT s.site_code FROM sites s JOIN days a ON a.site_ref=s.site_code "
             "JOIN days b ON b.site_ref=a.site_ref AND b.day=DATE(a.day,'+1 day') ORDER BY s.site_code")
    span = (dates + "SELECT s.site_code FROM sites s JOIN days a ON a.site_ref=s.site_code GROUP BY s.site_code "
            "HAVING COUNT(DISTINCT day)>=2 AND JULIANDAY(MAX(day))-JULIANDAY(MIN(day))=COUNT(DISTINCT day)-1 ORDER BY 1")
    with closing(sqlite3.connect(tmp_path / 'sampling.db')) as conn:
        conn.executescript("INSERT INTO sites VALUES ('A'),('B'),('C'),('D');")
        samples = [('A','02-02'), ('A','02-03'), ('A','02-21'), ('B','02-12'), ('B','02-12'),
                   ('C','02-29'), ('C','03-01'), ('D','02-10')]
        conn.executemany("INSERT INTO readings(site_ref,sensor_ref,sampled_at,status) VALUES (?,1,?,'approved')",
                         [(site, '2024-' + day) for site, day in samples])
        conn.execute("INSERT INTO readings(site_ref,sensor_ref,sampled_at,status) VALUES ('D',1,'2024-02-11','pending')")
        assert conn.execute(pairs).fetchall() == [('A',)] and conn.execute(span).fetchall() == []
    window = (dates.rstrip() + ", pairs AS (SELECT site_ref, day, LEAD(day) OVER (PARTITION BY site_ref ORDER BY day) AS nxt "
              "FROM days) SELECT DISTINCT s.site_code FROM pairs p JOIN sites s ON s.site_code=p.site_ref "
              "WHERE p.nxt=DATE(p.day, '+1 day') ORDER BY 1")
    via_site = pairs.replace('b.site_ref=a.site_ref', 'b.site_ref=s.site_code')
    two_sites = via_site.replace('JOIN days b', 'CROSS JOIN sites s2 JOIN days b').replace('b.site_ref=s.', 'b.site_ref=s2.')
    bounds = "{a}.status='approved' AND DATE({a}.sampled_at)>='2024-02-01' AND DATE({a}.sampled_at)<'2024-03-01'"
    direct = ("SELECT DISTINCT s.site_code FROM sites s JOIN readings a ON a.site_ref=s.site_code "
              "JOIN readings b ON b.site_ref=s.site_code AND DATE(b.sampled_at)=DATE(a.sampled_at,'+1 day') "
              f"WHERE {bounds.format(a='a')} AND {bounds.format(a='b')} ORDER BY s.site_code")
    for sql, valid in ((pairs, True), (window, True), (via_site, True), (two_sites, False), (span, False),
                       (direct, True), (direct.replace("b.status='approved'", "a.status='approved'"), False),
                       (direct.replace("DATE(b.sampled_at)<'2024-03-01'", "1=1"), False),
                       (pairs.replace("'+1 day'", "'+0 days'"), False),
                       (window.replace('PARTITION BY site_ref ', ''), False), (pairs.replace('b.site_ref=a.site_ref', '1=1'), False),
                       (pairs.replace('SELECT DISTINCT s.site_code', 'SELECT DISTINCT a.site_ref'), False)):
        accepted, reason = verify_sql_evidence([parse_one(sql, read='sqlite')], sampling_schema,
            {'intent': 'data_question', 'user_request': request, 'plan': [{'target_entity': 'sites'}]})
        assert accepted == valid, reason


def test_distinct_metric_can_use_a_declared_bridge_but_not_an_ambiguous_one(sampling_schema):
    from agent.nodes.planner import _ground_metric_entities
    from agent.schemas import PlanResult, Step
    from db.relationships import resolve_metric_relationship

    state = {'user_request': 'Which sites counted the most distinct sensors with approved readings?'}
    result = PlanResult(requested_entity='sites', steps=[Step(id=1, kind='sql', target_entity='sites', description='Tally sensors',
                        aggregates=[{'table':'sensors', 'column':'sensor_id', 'function':'COUNT', 'distinct':True}])])
    def ground(schema):
        plan = [result.steps[0].model_dump()]
        _, error = _ground_metric_entities(result, plan, state, schema, [], lambda a, b: resolve_metric_relationship(schema, a, b))
        return plan[0], error

    step, error = ground(sampling_schema)
    assert error is None and {(r['fact_table'], r['entity_table']) for r in step['required_joins']} == {
        ('readings', 'sites'), ('readings', 'sensors')}
    ambiguous = {**sampling_schema, 'other_readings': sampling_schema['readings']}
    assert ground(ambiguous)[1] is None  # The request names readings explicitly.
    state['user_request'] = 'Which sites counted the most distinct sensors?'
    assert ground(ambiguous)[1]


def test_tied_winner_plan_binds_group_and_sort_to_the_requested_dimension(sampling_schema):
    from agent.nodes.planner import _ground_read_step

    request = ("For each sensor region, which sites have the most distinct sensors with approved readings? "
               "Include every site tied for first. Return region, site_code, sensor_count, ordered by region then site_code.")
    step = {
        "target_entity": "site_code", "predicates": [],
        "aggregates": [{"table": "readings", "column": "sensor_ref", "function": "COUNT", "distinct": True}],
        "group_by": [{"table": "sensors", "column": "region"}, {"table": "readings", "column": "site_ref"}],
        "order_by": [{"table": "sensors", "column": "region", "direction": "ASC"},
                     {"table": "readings", "column": "site_ref", "direction": "ASC"}],
    }
    _ground_read_step(step, sampling_schema, request)
    assert step["group_by"] == [{"table": "sensors", "column": "region"}, {"table": "sites", "column": "site_code"}]
    assert step["order_by"] == [dict(key, direction="ASC") for key in step["group_by"]]
    assert step["required_joins"] == [{"entity_table": "sites", "entity_column": "site_code", "fact_table": "readings",
                                       "fact_column": "site_ref", "source": "declared_fk", "coverage": "declared"}]


@pytest.mark.parametrize("partition,tie,eligibility,label,valid", [
    ("sensor_ref, site_ref", "DESC", "AND magnitude IS NOT NULL", "score", True),
    ("sensor_ref", "DESC", "AND magnitude IS NOT NULL", "score", False),
    ("site_ref", "DESC", "AND magnitude IS NOT NULL", "score", False),
    ("sensor_ref, site_ref", "ASC", "AND magnitude IS NOT NULL", "score", False),
    ("sensor_ref, site_ref", "DESC", "", "score", False),
    ("sensor_ref, site_ref", "DESC", "AND magnitude IS NOT NULL", "total", False),
])
def test_sum_of_latest_known_rows_uses_both_keys(sampling_schema, partition, tie, eligibility, label, valid):
    request = ("Score every site: for each sensor keep its most recent verified reading with known magnitude for that site. "
               "Use sampled_at for recency and the larger read_id when times tie. Then sum the retained magnitude per site. "
               "Return just site_code and score, ordered by site_code ascending.")
    sql = (f"WITH ranked AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY {partition} ORDER BY sampled_at DESC, read_id {tie}) rn "
           f"FROM readings WHERE status='verified' {eligibility}) SELECT s.site_code, COALESCE(SUM(r.magnitude),0) AS {label} "
           "FROM sites s LEFT JOIN ranked r ON r.site_ref=s.site_code AND r.rn=1 GROUP BY s.site_code ORDER BY s.site_code")
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], sampling_schema,
        {"intent": "data_question", "user_request": request, "plan": [{"target_entity": "sites"}]})
    assert accepted == valid, reason


@pytest.mark.parametrize("status,end,join,total,valid", [
    ("verified", "2026-05-01", "LEFT JOIN", "COALESCE(SUM(r.magnitude),0)", True),
    ("rejected", "2026-05-01", "LEFT JOIN", "COALESCE(SUM(r.magnitude),0)", False),
    ("verified", "2026-06-01", "LEFT JOIN", "COALESCE(SUM(r.magnitude),0)", False),
    ("verified", "2026-05-01", "JOIN", "COALESCE(SUM(r.magnitude),0)", False),
    ("verified", "2026-05-01", "LEFT JOIN", "SUM(r.magnitude)", False),
])
def test_latest_row_rollup_proves_eligibility_and_empty_score(sampling_schema, status, end, join, total, valid):
    request = ("For each sensor keep its most recent April 2026 verified reading with known magnitude for that site. "
               "Use sampled_at for recency and the larger read_id when times tie. Then sum the retained magnitude per site; "
               "a site with none scores zero. Return just site_code and score, ordered by site_code ascending.")
    sql = ("WITH ranked AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY site_ref,sensor_ref ORDER BY sampled_at DESC, "
           f"read_id DESC) rn FROM readings WHERE status='{status}' AND sampled_at>='2026-04-01' AND sampled_at<'{end}' "
           f"AND magnitude IS NOT NULL) SELECT s.site_code, {total} AS score FROM sites s {join} ranked r "
           "ON r.site_ref=s.site_code AND r.rn=1 GROUP BY s.site_code ORDER BY 1")
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], sampling_schema,
        {"intent": "data_question", "user_request": request, "plan": [{"target_entity": "sites"}]})
    assert accepted == valid, reason


@pytest.mark.parametrize("day,negative,join,member_eligible,valid", [
    ("DATE(sampled_at)", "NOT EXISTS", "r.read_id", True, True),
    ("sampled_at", "NOT EXISTS", "r.read_id", True, False),
    ("DATE(sampled_at)", "EXISTS", "r.read_id", True, False),
    ("DATE(sampled_at)", "NOT EXISTS", "r.sensor_ref", True, False),
    ("DATE(sampled_at)", "NOT EXISTS", "r.read_id", False, False),
])
def test_percentage_without_a_matching_grandchild(sampling_schema, day, negative, join, member_eligible, valid):
    request = ("Look at sites with verified readings on at least two different calendar dates in May 2026. "
               "What percentage of those sites had no approved review on any of those readings? "
               "Give one column named percentage rounded to one decimal place, or zero if nobody qualified.")
    filters = "status='verified' AND sampled_at >= '2026-05-01' AND sampled_at < '2026-06-01'"
    sql = (f"WITH eligible AS (SELECT site_ref FROM readings WHERE {filters} GROUP BY site_ref HAVING COUNT(DISTINCT {day})>=2) "
           f"SELECT COALESCE(ROUND(100.0*SUM(CASE WHEN {negative} (SELECT 1 FROM readings r JOIN reviews v ON v.read_ref={join} "
           f"WHERE r.site_ref=g.site_ref AND v.outcome='approved' {'AND ' + filters if member_eligible else ''}) THEN 1 ELSE 0 END) "
           "/ COUNT(*),1),0) AS percentage FROM eligible g")
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], sampling_schema,
        {"intent": "data_question", "user_request": request, "plan": [{"target_entity": "sites"}]})
    assert accepted == valid, reason


@pytest.mark.parametrize("distinct_entities", [False, True])
def test_percentage_repairs_event_level_absence_before_execution(sampling_schema, tmp_path, distinct_entities):
    from agent.sql_constraints import normalize_percentage_sql

    request = ("Look at sites with verified readings on at least two different calendar dates in May 2026. "
               "What percentage of those sites had no approved review on any of those readings? "
               "Give one column named percentage rounded to one decimal place, or zero if nobody qualified.")
    filters = "r.status='verified' AND r.sampled_at >= '2026-05-01' AND r.sampled_at < '2026-06-01'"
    eligible = (f"SELECT r.site_ref FROM readings r WHERE {filters} GROUP BY r.site_ref "
                "HAVING COUNT(DISTINCT DATE(r.sampled_at))>=2")
    missing = "NOT EXISTS (SELECT 1 FROM reviews v WHERE v.read_ref=r.read_id AND v.outcome='approved')"
    if distinct_entities:
        counts = f"COUNT(DISTINCT CASE WHEN {missing} THEN r.site_ref END) / COUNT(DISTINCT r.site_ref)"
        population = f"readings r WHERE {filters} AND r.site_ref IN ({eligible})"
    else:
        counts = f"SUM(CASE WHEN {missing} THEN 1 ELSE 0 END) / COUNT(*)"
        population = f"({eligible}) g JOIN readings r ON r.site_ref=g.site_ref AND {filters}"
    draft = parse_one(f"SELECT COALESCE(ROUND(100.0 * {counts},1),0) AS percentage FROM {population}", read="sqlite")
    state = {"intent": "data_question", "user_request": request, "plan": [{"target_entity": "sites"}]}
    assert not verify_sql_evidence([draft], sampling_schema, state)[0]
    corrected = normalize_percentage_sql(draft, sampling_schema, request)
    assert corrected
    ok, error = verify_sql_evidence([parse_one(corrected, read="sqlite")], sampling_schema, state)
    assert ok, error
    with closing(sqlite3.connect(tmp_path / "sampling.db")) as conn:
        conn.executescript("""
            INSERT INTO sites VALUES ('A'),('B'),('C'),('D');
            INSERT INTO sensors VALUES (10,'West');
            INSERT INTO readings VALUES
                (1,'A',10,'2026-05-07','verified',1),(2,'A',10,'2026-05-09','verified',1),
                (3,'B',10,'2026-05-17','verified',1),(4,'B',10,'2026-05-19','verified',1),
                (5,'B',10,'2026-05-09','pending',1),(6,'B',10,'2026-06-01','verified',1),
                (7,'C',10,'2026-05-17 12:00','verified',1),(8,'C',10,'2026-05-17 14:00','verified',1);
            INSERT INTO reviews VALUES (1,'approved'),(1,'approved'),(4,'pending'),(5,'approved'),(6,'approved');
        """)
        assert conn.execute(draft.sql(dialect="sqlite")).fetchone() != (50.0,)
        assert conn.execute(corrected).fetchall() == [(50.0,)]
        conn.execute("DELETE FROM readings")
        assert conn.execute(corrected).fetchall() == [(0,)]


@pytest.fixture
def diary_schema(tmp_path):
    from evals import rehearsal_diary

    directory = tmp_path / "diary"
    rehearsal_diary.prepare(directory, 802832)
    return get_schema(directory / "rehearsal_diary.db")


@pytest.mark.parametrize("comparison,valid", [
    ("a.begins < b.ends", True), ("b.ends > a.begins", True),
    ("a.begins > b.ends", False), ("a.begins < a.ends", False),
])
def test_overlapping_pairs_compare_the_other_bookings_endpoint(diary_schema, comparison, valid):
    state = {"intent": "data_question", "user_request": "Return pairs of firm bookings that overlap.", "plan": [{
        "target_entity": "bookings", "predicates": [{"table": "bookings", "column": "begins", "operator": "<", "value": "b.ends"}],
    }]}
    sql = (f"SELECT a.ticket, b.ticket FROM bookings a JOIN bookings b ON b.room_ref=a.room_ref AND {comparison} "
           "WHERE a.ticket < b.ticket AND b.begins < a.ends AND a.state='firm' AND b.state='firm'")
    accepted, reason = verify_sql_evidence([parse_one(sql)], diary_schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("overlap,valid", [
    ("b.room_ref=r.room_code AND b.begins<660 AND b.ends>600", True),
    ("b.begins<660 AND b.ends>600", False), ("b.room_ref=r.room_code AND b.begins<660", False),
])
def test_free_slot_requires_both_bounds_in_the_correlated_match(diary_schema, overlap, valid):
    step = {"target_entity": "rooms", "predicates": [
        {"table": "bookings", "column": col, "operator": op, "value": value}
        for col, op, value in [("begins", "<", 660), ("ends", ">", 600), ("state", "=", "firm")]
    ]}
    state = {"intent": "data_question", "user_request": "Which rooms are free? Only firm bookings block time.", "plan": [step]}
    sql = f"SELECT r.room_code FROM rooms r WHERE NOT EXISTS (SELECT 1 FROM bookings b WHERE b.state='firm' AND {overlap})"
    accepted, reason = verify_sql_evidence([parse_one(sql)], diary_schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize('blocking,valid', [
    ("b.begins < 80 AND b.ends > 20 AND b.state = 'confirmed'", True),
    ("b.begins <= 80 AND b.ends > 20 AND b.state = 'confirmed'", False),
    ("b.begins < 80 AND b.ends > 20", False),
    ("b.begins < 80 AND b.ends > 20 AND b.state = 'draft'", False),
])
def test_free_slot_requires_user_bounds_and_status_even_without_planner_predicates(diary_schema, blocking, valid):
    request = ('Which rooms are free for the whole 20 to 80 slot? Only confirmed bookings block time, '
               "and one that ends at 20 or starts at 80 doesn't get in the way. Give me just room_code in alphabetical order.")
    sql = f'SELECT r.room_code FROM rooms r WHERE NOT EXISTS (SELECT 1 FROM bookings b WHERE b.room_ref = r.room_code AND {blocking}) ORDER BY r.room_code'
    accepted, reason = verify_sql_evidence([parse_one(sql)], diary_schema, {'intent': 'data_question', 'user_request': request})
    assert accepted == valid, reason


@pytest.mark.parametrize("match,valid", [
    ("f.ticket=c.firing_ticket AND c.verdict='pass'", True),
    ("c.verdict='pass'", False),
    ("f.ticket=c.firing_ticket AND c.verdict='fail'", False),
])
def test_missing_check_must_be_correlated_to_the_same_firing(match, valid):
    schema = {
        "kilns": {"columns": [{"name": "code", "pk": 1}]},
        "firings": {"columns": [{"name": "ticket", "pk": 1}, {"name": "kiln_code"}, {"name": "outcome"}],
                    "foreign_keys": [{"from": "kiln_code", "table": "kilns", "to": "code"}]},
        "checks": {"columns": [{"name": "firing_ticket"}, {"name": "verdict"}],
                   "foreign_keys": [{"from": "firing_ticket", "table": "firings", "to": "ticket"}]},
    }
    state = {"intent": "data_question", "plan": [{"target_entity": "kilns"}], "user_request": (
        "List every kiln where a firing had outcome = 'released' but that firing never got a check with verdict = 'pass'."
    )}
    for sql in (
        f"SELECT DISTINCT k.code FROM kilns k JOIN firings f ON f.kiln_code=k.code WHERE f.outcome='released' "
        f"AND NOT EXISTS (SELECT 1 FROM checks c WHERE {match})",
        f"SELECT k.code FROM kilns k WHERE EXISTS (SELECT 1 FROM firings f WHERE f.kiln_code=k.code "
        f"AND f.outcome='released' AND NOT EXISTS (SELECT 1 FROM checks c WHERE {match}))",
    ):
        accepted, reason = verify_sql_evidence([parse_one(sql)], schema, state)
        assert accepted == valid, reason

    reversed_match = ("SELECT k.code FROM kilns k WHERE NOT EXISTS (SELECT 1 FROM firings f WHERE f.kiln_code=k.code "
                      "AND f.outcome='released' AND NOT EXISTS (SELECT 1 FROM checks c WHERE "
                      "f.ticket=c.firing_ticket AND c.verdict='pass'))")
    assert not verify_sql_evidence([parse_one(reversed_match)], schema, state)[0]


@pytest.mark.parametrize("apply_filter,valid", [("AND b.state='firm'", True), ("", False)])
def test_union_event_times_carry_the_partition_into_a_correlated_count(diary_schema, apply_filter, valid):
    state = {"intent": "data_question", "plan": [{"target_entity": "rooms", "predicates": [
        {"table": "bookings", "column": "state", "operator": "=", "value": "firm"},
    ]}]}
    sql = ("WITH instants AS (SELECT r.wing, b.begins AS t FROM rooms r JOIN bookings b ON r.room_code=b.room_ref "
           "UNION ALL SELECT r.wing, b.ends FROM rooms r JOIN bookings b ON r.room_code=b.room_ref), "
           "counts AS (SELECT i.wing, (SELECT COUNT(DISTINCT b.room_ref) FROM bookings b JOIN rooms r ON r.room_code=b.room_ref "
           f"WHERE r.wing=i.wing AND b.begins<=i.t AND b.ends>i.t {apply_filter}) AS n FROM instants i) "
           "SELECT wing, MAX(n) FROM counts GROUP BY wing")
    accepted, reason = verify_sql_evidence([parse_one(sql)], diary_schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("duration,join,valid", [
    ("COALESCE(SUM(b.ends - b.begins), 0)", "LEFT", True),
    ("COALESCE(SUM(b.begins - b.ends), 0)", "LEFT", False), ("COALESCE(SUM(b.ends), 0)", "LEFT", False),
    ("SUM(b.ends - b.begins)", "LEFT", False), ("SUM(b.ends - b.begins)", "INNER", False),
])
def test_filtered_duration_includes_idle_rooms(diary_schema, duration, join, valid):
    step = {"target_entity": "rooms", "predicates": [{"table": "bookings", "column": "state", "operator": "=", "value": "firm"}]}
    state = {"intent": "data_question", "plan": [step], "user_request": (
        "For every room give its capacity and the sum of ends minus begins for each firm booking; use zero for no firm bookings."
    )}
    sql = (f"SELECT r.room_code, r.capacity, {duration} FROM rooms r {join} JOIN bookings b "
           "ON b.room_ref=r.room_code AND b.state='firm' GROUP BY r.room_code, r.capacity")
    accepted, reason = verify_sql_evidence([parse_one(sql)], diary_schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("duration,join,valid", [
    ("COALESCE(SUM(MAX(0, b.ends - b.begins)), 0)", "LEFT", True),
    ("COALESCE(SUM(CASE WHEN b.ends > b.begins THEN b.ends - b.begins ELSE 0 END), 0)", "LEFT", True),
    ("COALESCE(SUM(b.ends - b.begins), 0)", "LEFT", False),
    ("MAX(COALESCE(SUM(b.ends - b.begins), 0), 0)", "LEFT", False),
    ("SUM(MAX(0, b.ends - b.begins))", "LEFT", False),
    ("COALESCE(SUM(MAX(0, b.ends - b.begins)), 0)", "INNER", False),
])
def test_clipped_duration_applies_to_each_eligible_row_and_preserves_idle_rooms(diary_schema, duration, join, valid):
    step = {"target_entity": "rooms", "predicates": [{"table": "bookings", "column": "state", "operator": "=", "value": "firm"}]}
    state = {"intent": "data_question", "plan": [step], "user_request": (
        "Give me room_code and total minutes for every room, even ones that sat idle. For each firm booking, count "
        "the positive part of ends minus begins; a negative difference contributes zero. Zero if a room had no qualifying bookings."
    )}
    sql = (f"SELECT r.room_code, {duration} AS total_minutes FROM rooms r {join} JOIN bookings b "
           "ON b.room_ref=r.room_code AND b.state='firm' GROUP BY r.room_code")
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], diary_schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("state_filter, valid", [("firm", True), ("tentative", False)])
def test_clipped_duration_accepts_eligibility_inside_the_sum(diary_schema, state_filter, valid):
    step = {"target_entity": "rooms", "predicates": [{"table": "bookings", "column": "state", "operator": "=", "value": "firm"}]}
    state = {"intent": "data_question", "plan": [step], "user_request": (
        "Give me room_code and minutes for every room, even ones that sat idle. For each firm booking count "
        "the positive part of ends minus begins. Zero if a room had no qualifying bookings."
    )}
    sql = (f"SELECT r.room_code, COALESCE(SUM(CASE WHEN b.state='{state_filter}' THEN MAX(0, b.ends-b.begins) "
           "ELSE 0 END), 0) AS minutes FROM rooms r LEFT JOIN bookings b ON b.room_ref=r.room_code GROUP BY r.room_code")
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], diary_schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("known_filter,extra_requirement,valid", [
    ("b.ends IS NOT NULL", "", True),
    ("b.ends >= 0", "", False),
    ("b.ends >= 0", " Require ends >= 0.", True),
])
def test_clipped_duration_does_not_apply_the_zero_floor_to_a_known_operand(diary_schema, known_filter, extra_requirement, valid):
    state = {"intent": "data_question", "plan": [{"target_entity": "rooms"}], "user_request": (
        "Give me room_code and minutes for every room, even ones that sat idle. For each booking with a known ends, "
        "count the positive part of ends minus begins. Zero if a room had no qualifying bookings." + extra_requirement
    )}
    sql = ("SELECT r.room_code, COALESCE(SUM(MAX(0, b.ends - b.begins)), 0) AS minutes "
           f"FROM rooms r LEFT JOIN bookings b ON b.room_ref = r.room_code AND {known_filter} GROUP BY r.room_code")
    accepted, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], diary_schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("extra,valid", [("", True), (", COUNT(DISTINCT b.room_ref)", False)])
def test_request_for_just_names_keeps_eligibility_counts_internal(diary_schema, extra, valid):
    state = {"intent": "data_question", "user_request": "I only need the troupe names once each, alphabetically."}
    sql = (f"SELECT b.troupe {extra} FROM bookings b JOIN rooms r ON r.room_code=b.room_ref WHERE b.state='firm' "
           "GROUP BY b.troupe HAVING COUNT(DISTINCT r.wing)>1 ORDER BY b.troupe")
    accepted, reason = verify_sql_evidence([parse_one(sql)], diary_schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("denominator,valid", [("COUNT(DISTINCT zone)", True), ("COUNT(*)", False), ("COUNT(station_id)", False)])
def test_every_zone_counts_distinct_zones_in_the_denominator(observation_schema, denominator, valid):
    sql = ("SELECT o.instrument_id FROM observations o JOIN stations s ON s.station_id=o.station_id "
           f"GROUP BY o.instrument_id HAVING COUNT(DISTINCT s.zone) = (SELECT {denominator} FROM stations)")
    state = {"intent": "data_question", "user_request": "Which instruments have observations in every zone?"}
    accepted, reason = verify_sql_evidence([parse_one(sql)], observation_schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("signed_runs,valid", [("COUNT(p.operator_tag)", False), ("MAX(p.n)", True)])
def test_preaggregating_only_one_sibling_still_duplicates_its_rebate_total(signed_runs, valid, tmp_path):
    from evals import press_archive

    directory = tmp_path / "press"
    press_archive.prepare(directory, 211867)
    schema = get_schema(directory / "press_archive.db")
    press = "press_runs" if not valid else "(SELECT volume_ref, COUNT(operator_tag) n FROM press_runs GROUP BY volume_ref)"
    sql = (f"SELECT e.edition_code, {signed_runs}, COALESCE(SUM(r.rebate),0) FROM editions e "
           f"LEFT JOIN {press} p ON p.volume_ref=e.edition_code "
           "LEFT JOIN (SELECT book_ref, SUM(credit_cents) rebate FROM rebates WHERE decision='allowed' GROUP BY book_ref) r "
           "ON r.book_ref=e.edition_code GROUP BY e.edition_code")
    accepted, reason = verify_sql_evidence([parse_one(sql)], schema, {"intent": "data_question"})
    assert accepted == valid, reason


@pytest.mark.parametrize("numerator,valid", [
    ("COUNT(DISTINCT CASE WHEN o.outcome='accepted' THEN s.station_id END)", True),
    ("COUNT(DISTINCT CASE WHEN o.outcome='rejected' THEN s.station_id END)", False),
    ("COUNT(DISTINCT CASE WHEN o.outcome='accepted' THEN s.station_id ELSE 0 END)", False),
    ("SUM(CASE WHEN EXISTS (SELECT 1 FROM observations x WHERE x.station_id=s.station_id AND x.outcome='accepted') "
     "THEN 1 ELSE 0 END)", True),
    ("SUM(CASE WHEN EXISTS (SELECT 1 FROM observations x WHERE x.outcome='accepted') THEN 1 ELSE 0 END)", False),
])
def test_group_share_binds_the_child_filter_to_counted_parents(observation_schema, numerator, valid):
    state = {"intent": "data_question", "user_request": "Show the percentage of stations by zone with outcome = 'accepted'.",
             "plan": [{"target_entity": "stations"}]}
    join = "LEFT JOIN observations o ON o.station_id=s.station_id" if numerator.startswith("COUNT") else ""
    sql = f"SELECT s.zone, ROUND(100.0*{numerator}/COUNT(DISTINCT s.station_id),1) FROM stations s {join} GROUP BY s.zone"
    accepted, reason = verify_sql_evidence([parse_one(sql)], observation_schema, state)
    assert accepted == valid, reason


@pytest.mark.parametrize("previous,valid", [
    ("SELECT LAG(begins) OVER (PARTITION BY room_ref ORDER BY ticket) FROM bookings b "
     "WHERE b.room_ref=a.room_ref ORDER BY ticket LIMIT 1", False),
    ("SELECT b.begins FROM bookings b WHERE b.room_ref=a.room_ref AND b.ticket<a.ticket ORDER BY b.ticket DESC LIMIT 1", True),
    ("SELECT prev FROM (SELECT ticket, LAG(begins) OVER (PARTITION BY room_ref ORDER BY ticket) AS prev "
     "FROM bookings) AS history WHERE history.ticket=a.ticket", True),
])
def test_preceding_measure_cannot_be_the_lag_of_the_first_row(diary_schema, previous, valid):
    sql = f"SELECT a.ticket FROM bookings a WHERE a.begins < ({previous}) ORDER BY a.ticket"
    state = {"intent": "data_question", "user_request": "Find bookings that began earlier than their preceding booking by ticket."}
    accepted, reason = verify_sql_evidence([parse_one(sql)], diary_schema, state)
    assert accepted == valid, reason


def test_calendar_like_dismissed_only_after_exact_bounds_proved():
    # H2 one-directional rule: a redundant planner LIKE for the requested
    # calendar period is dismissed only once exact half-open bounds are
    # already proved in the same predicate scope. LIKE alone never promotes.
    from sqlglot.optimizer.scope import traverse_scope

    from agent.sql_constraints import check_read_requirements

    schema = {"firings": {"kind": "table", "columns": [
        {"name": "firing_id", "type": "INTEGER", "pk": True},
        {"name": "kiln_id", "type": "INTEGER"},
        {"name": "operator_id", "type": "INTEGER"},
        {"name": "started_at", "type": "TEXT"},
        {"name": "ended_at", "type": "TEXT"},
    ], "foreign_keys": []}}
    request = ("How many distinct operators ran a firing on at least two different calendar dates "
               "during June 2026? The first 10 characters of started_at are the date.")
    like = [{"table": "firings", "column": "started_at", "operator": "like", "value": "2026-06%"}]
    bounds = [{"table": "firings", "column": "started_at", "operator": ">=", "value": "2026-06-01"},
              {"table": "firings", "column": "started_at", "operator": "<", "value": "2026-07-01"}]

    def step(predicates):
        return {"predicates": predicates,
                "aggregates": [{"table": "firings", "column": "operator_id", "function": "COUNT", "distinct": True}],
                "group_by": [], "having": [{"aggregate": "COUNT_DISTINCT", "column": {"table": "firings", "column": "started_at"},
                                             "operator": ">=", "threshold": 2}],
                "order_by": [], "limit": None, "offset": None,
                "description": "Count distinct operators with firings on at least two different calendar dates in June 2026.",
                "target_entity": "operator", "write_actions": []}

    def check(sql, predicates, text=request):
        stp = step([dict(p) for p in predicates])
        state = {"backend": "sqlite", "plan": [stp], "user_request": text, "target_db": None,
                 "clarifications": [], "prior_run": {}, "federated_dbs": []}
        return check_read_requirements(traverse_scope(parse_one(sql, read="sqlite")), schema, state, stp, "firings", {"firings"})

    def q(cond):
        return ("SELECT COUNT(*) AS distinct_operators FROM (SELECT operator_id FROM firings WHERE " + cond +
                " GROUP BY operator_id HAVING COUNT(DISTINCT substr(started_at, 1, 10)) >= 2) AS qualifying;")

    exact = "started_at >= '2026-06-01' AND started_at < '2026-07-01'"
    # Exact bounds + planner LIKE predicate: redundant LIKE dismissed, admitted.
    assert check(q(exact + " AND operator_id IS NOT NULL"), like) is None
    # LIKE-only SQL is not promoted to exact bounds.
    error = check(q("started_at LIKE '2026-06%'"), like)
    assert error is not None and "< '2026-07-01'" in error, error
    # Explicitly stated LIKE wording retains the literal predicate.
    error = check(q(exact), like, request + " Use started_at like '2026-06%'.")
    assert error is not None and "2026-06%" in error, error
    # Bounds on the wrong field do not discharge the planner LIKE.
    error = check(q("ended_at >= '2026-06-01' AND ended_at < '2026-07-01'"), like)
    assert error is not None, error
    # Pre-existing '-%' admission intact when bounds are the planned predicates.
    like_sql = ("SELECT COUNT(DISTINCT operator_id) AS distinct_operators FROM "
                "(SELECT operator_id FROM firings WHERE started_at LIKE '2026-06-%' "
                "GROUP BY operator_id HAVING COUNT(DISTINCT substr(started_at, 1, 10)) >= 2) AS qualifying;")
    assert check(like_sql, bounds) is None


def test_calendar_in_prover_admits_only_prefix_gated_in_lists():
    # H2 prover: a conjunct `group_key IN (SELECT group_key … HAVING …)` proves
    # the calendar threshold only when the inner scope itself satisfies the
    # grouped-threshold check (prefix-only COUNT(DISTINCT substr(...,1,10))).
    from sqlglot.optimizer.scope import traverse_scope

    from agent.sql_constraints import check_read_requirements

    schema = {"firings": {"kind": "table", "columns": [
        {"name": "firing_id", "type": "INTEGER", "pk": True},
        {"name": "kiln_id", "type": "INTEGER"},
        {"name": "operator_id", "type": "INTEGER"},
        {"name": "started_at", "type": "TEXT"},
        {"name": "ended_at", "type": "TEXT"},
    ], "foreign_keys": []}}
    request = ("How many distinct operators ran a firing on at least two different calendar dates "
               "during June 2026? The first 10 characters of started_at are the date.")
    bounds = [{"table": "firings", "column": "started_at", "operator": ">=", "value": "2026-06-01"},
              {"table": "firings", "column": "started_at", "operator": "<", "value": "2026-07-01"}]
    like = [{"table": "firings", "column": "started_at", "operator": "like", "value": "2026-06%"}]

    def step(predicates):
        return {"predicates": predicates,
                "aggregates": [{"table": "firings", "column": "operator_id", "function": "COUNT", "distinct": True}],
                "group_by": [], "having": [{"aggregate": "COUNT_DISTINCT", "column": {"table": "firings", "column": "started_at"},
                                             "operator": ">=", "threshold": 2}],
                "order_by": [], "limit": None, "offset": None,
                "description": "Count distinct operators with firings on at least two different calendar dates in June 2026.",
                "target_entity": "operator", "write_actions": []}

    def check(sql, predicates, text=request):
        stp = step([dict(p) for p in predicates])
        state = {"backend": "sqlite", "plan": [stp], "user_request": text, "target_db": None,
                 "clarifications": [], "prior_run": {}, "federated_dbs": []}
        return check_read_requirements(traverse_scope(parse_one(sql, read="sqlite")), schema, state, stp, "firings", {"firings"})

    def q(cond):
        return ("SELECT COUNT(*) AS distinct_operators FROM (SELECT operator_id FROM firings WHERE " + cond +
                " GROUP BY operator_id HAVING COUNT(DISTINCT substr(started_at, 1, 10)) >= 2) AS qualifying;")

    substr_bounds = "substr(started_at, 1, 10) >= '2026-06-01' AND substr(started_at, 1, 10) < '2026-07-01'"
    raw_bounds = "started_at >= '2026-06-01' AND started_at < '2026-07-01'"
    inner = ("SELECT operator_id FROM firings WHERE " + substr_bounds +
             " GROUP BY operator_id HAVING COUNT(DISTINCT substr(started_at, 1, 10)) >= 2")
    d2 = f"SELECT COUNT(DISTINCT operator_id) AS distinct_operator_count FROM firings WHERE {substr_bounds} AND operator_id IN ({inner});"
    d1 = ("SELECT COUNT(*) AS distinct_operator_count FROM (SELECT operator_id FROM firings "
          f"WHERE {substr_bounds} GROUP BY operator_id HAVING COUNT(DISTINCT substr(started_at, 1, 10)) >= 2) AS t;")
    c08 = ("SELECT COUNT(*) AS distinct_operators FROM (SELECT operator_id FROM firings "
           f"WHERE operator_id IS NOT NULL AND {raw_bounds} "
           "GROUP BY operator_id HAVING COUNT(DISTINCT SUBSTR(started_at, 1, 10)) >= 2) eligible")

    # IN-form prover admits the gated list; raw outer bounds with substr inner also admit.
    assert check(d2, bounds) is None, check(d2, bounds)
    assert check(d2.replace("substr(started_at, 1, 10) >= '2026-06-01'", "started_at >= '2026-06-01'")
                      .replace("substr(started_at, 1, 10) < '2026-07-01'", "started_at < '2026-07-01'"), bounds) is None
    # Checks-08 correct draft and candidate-10 exact+IS NOT NULL forms still admit.
    assert check(c08, bounds) is None
    assert check(q(raw_bounds + " AND operator_id IS NOT NULL"), like) is None
    # Raw-timestamp counting inside IN / COUNT(*) forms does not prove calendar dates.
    assert check(d2.replace("COUNT(DISTINCT substr(started_at, 1, 10))", "COUNT(DISTINCT started_at)"), bounds) is not None
    assert check(c08.replace("COUNT(DISTINCT SUBSTR(started_at, 1, 10))", "COUNT(DISTINCT started_at)"), bounds) is not None
    # Wrong month does not discharge the requested period.
    july = d2.replace("'2026-06-01'", "'2026-07-01'").replace("'2026-07-01' AND substr(started_at, 1, 10) < '2026-07-01'",
                                                                 "'2026-08-01' AND substr(started_at, 1, 10) < '2026-08-01'")
    assert check(july, bounds) is not None
    # NOT IN and uncorrelated EXISTS are not IN-provers.
    assert check(d2.replace("operator_id IN", "operator_id NOT IN"), bounds) is not None
    exists_sql = ("SELECT COUNT(DISTINCT operator_id) FROM firings WHERE " + substr_bounds +
                  f" AND EXISTS ({inner})")
    assert check(exists_sql, bounds) is not None
    # D1 COUNT(*) without IS NOT NULL still rejected.
    assert check(d1, bounds) is not None


def test_planner_required_join_predicate_is_not_demanded_as_filter():
    # Candidate-15 R3: a planner encoding a required join as a dot-value
    # predicate ('products.id') must not be demanded as a literal filter;
    # a non-join dot-value predicate is still rejected.
    from sqlglot.optimizer.scope import traverse_scope

    from agent.sql_constraints import check_read_requirements

    schema = {
        "customers": {"kind": "table", "columns": [
            {"name": "id", "type": "INTEGER", "pk": 1}, {"name": "name", "type": "TEXT"},
            {"name": "city", "type": "TEXT"}], "foreign_keys": []},
        "orders": {"kind": "table", "columns": [
            {"name": "id", "type": "INTEGER", "pk": 1}, {"name": "customer_id", "type": "INTEGER"},
            {"name": "product_id", "type": "INTEGER"}, {"name": "quantity", "type": "INTEGER"},
            {"name": "ordered_on", "type": "TEXT"}],
            "foreign_keys": [{"table": "customers", "from": "customer_id", "to": "id"},
                             {"table": "products", "from": "product_id", "to": "id"}]},
        "products": {"kind": "table", "columns": [
            {"name": "id", "type": "INTEGER", "pk": 1}, {"name": "price", "type": "REAL"}], "foreign_keys": []},
    }
    bounds = [{"table": "orders", "column": "ordered_on", "operator": ">=", "value": "2026-04-01"},
              {"table": "orders", "column": "ordered_on", "operator": "<", "value": "2026-05-01"}]
    join_pred = {"table": "orders", "column": "product_id", "operator": "=", "value": "products.id"}

    def step(predicates):
        return {"predicates": predicates, "aggregates": [], "group_by": [], "having": [],
                "order_by": [], "limit": None, "offset": None,
                "amount_product": [["orders", "quantity"], ["products", "price"]],
                "required_joins": [{"entity_table": "products", "entity_column": "id",
                                    "fact_table": "orders", "fact_column": "product_id",
                                    "source": "declared_fk", "coverage": "declared"}],
                "description": "April revenue", "target_entity": "orders", "write_actions": []}

    request = "How much revenue did we make in April 2026?"

    def check(sql, predicates):
        stp = step([dict(p) for p in predicates])
        state = {"backend": "sqlite", "plan": [stp], "user_request": request, "target_db": None,
                 "clarifications": [], "prior_run": {}, "federated_dbs": []}
        return check_read_requirements(traverse_scope(parse_one(sql, read="sqlite")), schema, state, stp, "orders", {"order", "orders"})

    plain = ("SELECT SUM(orders.quantity * products.price) AS revenue FROM orders "
             "JOIN products ON orders.product_id = products.id "
             "WHERE orders.ordered_on >= '2026-04-01' AND orders.ordered_on < '2026-05-01'")
    joined = plain + " AND orders.product_id = products.id"
    assert check(plain, bounds + [join_pred]) is None
    assert check(joined, bounds + [join_pred]) is None
    non_join = {"table": "orders", "column": "customer_id", "operator": "=", "value": "products.id"}
    error = check(plain, bounds + [non_join])
    assert error is not None and "customer_id" in error, error


def test_review_read_retries_transient_provider_failure(monkeypatch, tmp_path):
    # Candidate-15 T3: ReadReview gets up to 3 attempts (deadline-capped), so a
    # transient 429 on the first route falls back instead of failing the turn.
    import httpx
    from unittest.mock import Mock

    from openai import APIStatusError

    import agent.llm as llm_mod
    from agent.key_pool import Credential, clear_cooldowns
    from agent.nodes.review_read import review_read
    from agent.schemas import ReadReview

    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setattr("agent.llm.config.LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_FALLBACK_PROVIDERS", "inception")
    monkeypatch.setenv("GROQ_API_KEY", "groq-test")
    monkeypatch.setenv("INCEPTION_API_KEY", "inc-test")
    sent = []
    reply = ReadReview(findings=[{"index": 1, "outcome": "supported", "detail": "ok",
                                  "sql_fragment": "SELECT operator_id FROM firings"}])

    def client(route, **_options):
        def invoke(_prompt):
            sent.append(route)
            if route == "groq":
                raise APIStatusError(
                    "quota", response=httpx.Response(429, request=httpx.Request("POST", "https://example.test")),
                    body=None)
            return reply

        mocked = Mock()
        mocked.with_structured_output.return_value.invoke.side_effect = invoke
        return mocked

    clear_cooldowns()
    monkeypatch.setattr(llm_mod, "get_llm", client)
    monkeypatch.setattr(llm_mod, "pool_for_route", lambda route, key_name=None: [Credential(f"{route}-key")])
    schema = {"firings": {"kind": "table", "columns": [
        {"name": "operator_id", "type": "INTEGER"}, {"name": "started_at", "type": "TEXT"}], "foreign_keys": []}}
    step = {"read_requirements": [{"quote": "operator runs", "columns": [{"table": "firings", "column": "operator_id"}]}],
            "applied_definitions": []}
    state = {"plan": [step], "step_index": 0, "user_request": "Which operators ran firings?",
             "current_sql": ["SELECT operator_id FROM firings"], "schema": schema,
             "model_calls": 0, "model_route": "groq", "evidence_ledger": [], "clarification_qa": []}
    try:
        out = review_read(state, None)
    finally:
        clear_cooldowns()
    assert sent == ["groq", "inception"], sent
    assert not out.get("last_error") and not out.get("status"), out


def test_declared_fk_pair_predicates_are_not_demanded_as_filters():
    # Candidate-17 R2: declared FK pairs among draft-scoped tables are verified
    # joins, so planner dot-value join predicates are not demanded as literal
    # filters; non-FK dot pairs and genuine literal predicates still fail.
    from sqlglot.optimizer.scope import traverse_scope

    from agent.sql_constraints import check_read_requirements

    schema = {
        "customers": {"kind": "table", "columns": [
            {"name": "id", "type": "INTEGER", "pk": 1, "not_null": True},
            {"name": "name", "type": "TEXT", "pk": 0, "not_null": True},
            {"name": "city", "type": "TEXT", "pk": 0, "not_null": True}], "foreign_keys": []},
        "orders": {"kind": "table", "columns": [
            {"name": "id", "type": "INTEGER", "pk": 1, "not_null": True},
            {"name": "product_id", "type": "INTEGER", "pk": 0, "not_null": True},
            {"name": "customer_id", "type": "INTEGER", "pk": 0, "not_null": True},
            {"name": "quantity", "type": "INTEGER", "pk": 0, "not_null": True},
            {"name": "ordered_on", "type": "TEXT", "pk": 0, "not_null": True}],
            "foreign_keys": [{"table": "products", "from": "product_id", "to": "id"},
                             {"table": "customers", "from": "customer_id", "to": "id"}]},
        "products": {"kind": "table", "columns": [
            {"name": "id", "type": "INTEGER", "pk": 1, "not_null": True},
            {"name": "name", "type": "TEXT", "pk": 0, "not_null": True},
            {"name": "category", "type": "TEXT", "pk": 0, "not_null": True},
            {"name": "price", "type": "REAL", "pk": 0, "not_null": True}], "foreign_keys": []},
    }
    request = "For each city, show the number of orders and total revenue."
    join_preds = [{"table": "orders", "column": "customer_id", "operator": "=", "value": "customers.id"},
                  {"table": "orders", "column": "product_id", "operator": "=", "value": "products.id"}]

    def step(predicates):
        return {"predicates": predicates,
                "aggregates": [{"table": "orders", "column": "id", "function": "COUNT", "distinct": False}],
                "amount_product": [["orders", "quantity"], ["products", "price"]],
                "group_by": [{"table": "customers", "column": "city"}],
                "having": [], "order_by": [], "limit": None, "offset": None,
                "required_joins": [{"entity_table": "products", "entity_column": "id",
                                    "fact_table": "orders", "fact_column": "product_id",
                                    "source": "declared_fk", "coverage": "declared"}],
                "description": "Orders and revenue by city", "target_entity": "customers", "write_actions": []}

    def check(sql, predicates):
        stp = step([dict(p) for p in predicates])
        state = {"backend": "sqlite", "plan": [stp], "user_request": request, "target_db": None,
                 "clarifications": [], "prior_run": {}, "federated_dbs": []}
        return check_read_requirements(traverse_scope(parse_one(sql, read="sqlite")), schema, state, stp,
                                       "customers", {"customer", "customers"})

    d1 = ("SELECT customers.city, COUNT(orders.id) AS order_count, SUM(orders.quantity * products.price) AS revenue "
          "FROM customers JOIN orders ON customers.id = orders.customer_id "
          "JOIN products ON orders.product_id = products.id GROUP BY customers.city")
    d2 = ("SELECT customers.city, COUNT(orders.id), SUM(orders.quantity * products.price) "
          "FROM customers JOIN orders ON customers.id = orders.customer_id "
          "JOIN products ON products.id = orders.product_id GROUP BY customers.city")
    d3 = d1.replace("GROUP BY", "WHERE orders.customer_id = customers.id GROUP BY")
    # Both planner join predicates are declared FK pairs among scoped tables.
    assert check(d1, join_preds) is None, check(d1, join_preds)
    assert check(d2, join_preds) is None, check(d2, join_preds)
    assert check(d3, join_preds) is None, check(d3, join_preds)
    # Non-FK dot pairs are still demanded as filters, and genuine literals too.
    wrong_pair = {"table": "orders", "column": "customer_id", "operator": "=", "value": "products.id"}
    assert check(d1, [wrong_pair, join_preds[1]]) is not None
    city_pair = {"table": "customers", "column": "city", "operator": "=", "value": "orders.id"}
    assert check(d1, join_preds + [city_pair]) is not None
    literal = {"table": "orders", "column": "quantity", "operator": ">=", "value": 5}
    assert check(d1, join_preds + [literal]) is not None
    assert check(d1.replace("GROUP BY", "WHERE orders.quantity >= 5 GROUP BY"), join_preds + [literal]) is None


def test_direct_output_names_survive_explicit_projection():
    # Astra 01: a requested physical field supplied by renaming another direct
    # field is a disguised swap; computed headings and explicit renames pass.
    from sqlglot.optimizer.scope import traverse_scope

    from agent.sql_constraints import _explicit_output_contract_error, check_read_requirements

    schema = {"parcels": {"kind": "table", "columns": [
        {"name": "parcel_id", "pk": True}, {"name": "zone"}, {"name": "cost"}]}}
    request = "Return just zone and parcel_id."

    def helper(sql, text=request):
        root = traverse_scope(parse_one(sql, read="sqlite"))[-1]
        return _explicit_output_contract_error(root, schema, text)

    step = {"target_entity": "parcels", "predicates": [], "aggregates": [], "group_by": [],
            "having": [], "order_by": [], "limit": None, "offset": None, "write_actions": []}
    state = {"backend": "sqlite", "user_request": request, "target_db": None,
             "plan": [step], "prior_run": {}, "clarifications": [], "federated_dbs": []}
    swap = "SELECT p.parcel_id AS zone, p.zone AS parcel_id FROM parcels p"
    error = check_read_requirements(traverse_scope(parse_one(swap, read="sqlite")), schema, state, step,
                                    "parcels", {"parcel", "parcels"})
    assert "Detected projected columns: parcel_id, zone" in (error or ""), error
    for sql in ("SELECT parcel_id AS zone, parcel_id FROM parcels",
                "WITH q AS (SELECT cost AS x, parcel_id FROM parcels) SELECT x AS zone, parcel_id FROM q"):
        assert helper(sql), sql
    assert helper("SELECT cost AS zone, parcel_id FROM parcels",
                  "Compare cost to zone. Return just zone and parcel_id.")
    assert helper("SELECT zone AS ZONE, parcel_id FROM parcels") is None
    assert helper("SELECT zone AS region, SUM(cost) AS total FROM parcels GROUP BY zone",
                  "Return only region and total.") is None
    assert helper("SELECT cost AS zone, parcel_id FROM parcels",
                  "Rename cost to zone. Return just zone and parcel_id.") is None
    assert helper("SELECT * FROM parcels") is None
    assert helper("SELECT cost AS zone, parcel_id FROM parcels", "Return zone and parcel_id.") is None


def test_second_distinct_fanout_guard_and_decoy_scope():
    # Candidate-21 04/06: self-join fanout on a non-key copies equality is
    # rejected under a second-distinct requirement (single-pass dense rank
    # passes), and bounds confined to an unused decoy CTE do not discharge
    # the requested period predicates on the outer query.
    from sqlglot import parse_one as _parse_one
    from sqlglot.optimizer.scope import traverse_scope

    from agent.evidence import verify_sql_evidence
    from agent.sql_constraints import check_read_requirements, second_distinct_rank_requirement

    schema = {
        "editions": {"kind": "table", "columns": [
            {"name": "edition_code", "type": "TEXT", "pk": 1}, {"name": "imprint", "type": "TEXT"}],
            "foreign_keys": []},
        "press_runs": {"kind": "table", "columns": [
            {"name": "batch_no", "type": "INTEGER", "pk": 1}, {"name": "volume_ref", "type": "TEXT"},
            {"name": "printed_on", "type": "TEXT"}, {"name": "disposition", "type": "TEXT"},
            {"name": "copies", "type": "INTEGER"}, {"name": "operator_tag", "type": "TEXT"}],
            "foreign_keys": [{"table": "editions", "from": "volume_ref", "to": "edition_code"}]},
    }
    prompt = ("Within an imprint, consider the distinct copies values of its released press runs. "
              "I want all the batch numbers at the second-largest such value, including ties. "
              "Skip imprints with fewer than two sizes. Use disposition 'released'. "
              "Return imprint and batch_no sorted first by imprint and then by batch_no, both ascending.")
    req = second_distinct_rank_requirement(prompt, schema)
    assert req is not None
    assert [(c["table"], c["column"]) for c in req["columns"]] == [
        ("editions", "imprint"), ("press_runs", "copies"), ("press_runs", "batch_no")]
    step = {"description": prompt, "kind": "sql", "read_requirements": [req]}
    state = {"intent": "data_question", "user_request": prompt, "plan": [step], "step_index": 0,
             "backend": "sqlite", "clarifications": [], "clarification_qa": []}
    fanout = ("WITH rel AS (SELECT e.imprint, p.batch_no, p.copies, DENSE_RANK() OVER "
              "(PARTITION BY e.imprint ORDER BY p.copies DESC) AS rk FROM editions e "
              "JOIN press_runs p ON p.volume_ref=e.edition_code WHERE p.disposition='released') "
              "SELECT b.imprint, b.batch_no FROM rel a JOIN rel b "
              "ON a.imprint=b.imprint AND a.copies=b.copies WHERE a.rk=2")
    ok, reason = verify_sql_evidence([_parse_one(fanout, read="sqlite")], schema, state)
    assert not ok and "Fanout risk" in (reason or ""), reason
    dense = ("WITH ranked AS (SELECT e.imprint, p.batch_no, DENSE_RANK() OVER "
             "(PARTITION BY e.imprint ORDER BY p.copies DESC) AS rk FROM editions e "
             "JOIN press_runs p ON p.volume_ref=e.edition_code WHERE p.disposition='released') "
             "SELECT imprint, batch_no FROM ranked WHERE rk=2 ORDER BY imprint, batch_no")
    assert verify_sql_evidence([_parse_one(dense, read="sqlite")], schema, state) == (True, None)

    # Predicate scope: bounds only inside an unused decoy CTE do not prove
    # the outer query's requested calendar bounds.
    firings = {"firings": {"kind": "table", "columns": [
        {"name": "firing_id", "type": "INTEGER", "pk": True},
        {"name": "operator_id", "type": "INTEGER"},
        {"name": "started_at", "type": "TEXT"}], "foreign_keys": []}}
    bounds = [{"table": "firings", "column": "started_at", "operator": ">=", "value": "2026-06-01"},
              {"table": "firings", "column": "started_at", "operator": "<", "value": "2026-07-01"}]
    fstep = {"predicates": bounds,
             "aggregates": [{"table": "firings", "column": "operator_id", "function": "COUNT", "distinct": True}],
             "group_by": [], "having": [{"aggregate": "COUNT_DISTINCT", "column": {"table": "firings", "column": "started_at"},
                                         "operator": ">=", "threshold": 2}],
             "order_by": [], "limit": None, "offset": None,
             "description": "distinct calendar dates in June 2026", "target_entity": "firings", "write_actions": []}
    fstate = {"backend": "sqlite", "plan": [fstep], "target_db": None, "clarifications": [],
              "prior_run": {}, "federated_dbs": []}
    decoy_sql = ("WITH decoy AS (SELECT operator_id FROM firings "
                 "WHERE started_at >= '2026-06-01' AND started_at < '2026-07-01' "
                 "GROUP BY operator_id HAVING COUNT(DISTINCT substr(started_at, 1, 10)) >= 2) "
                 "SELECT COUNT(DISTINCT operator_id) FROM firings WHERE operator_id IS NOT NULL")
    fstate["user_request"] = ("How many distinct operators ran a firing on at least two different "
                              "calendar dates during June 2026? The first 10 characters of started_at are the date.")
    err = check_read_requirements(traverse_scope(_parse_one(decoy_sql, read="sqlite")), firings, fstate, fstep,
                                  "firings", {"firings"})
    assert err is not None, err


def test_request_shape_anaphora_and_fk_order_equivalence():
    # SYN-03: "(ascending|descending) by those/these/both…" resolves to the
    # uniquely named columns in the same sentence (count-verified), explicit
    # sorts win, and FK-equivalent sort keys bind to the requested ordering.
    from agent.sql_constraints import _request_shape

    schema = {
        "editions": {"kind": "table", "columns": [
            {"name": "id", "type": "INTEGER", "pk": 1},
            {"name": "edition_code", "type": "TEXT"},
            {"name": "batch_no", "type": "INTEGER"}], "foreign_keys": []},
        "customers": {"kind": "table", "columns": [
            {"name": "id", "type": "INTEGER", "pk": 1},
            {"name": "name", "type": "TEXT"}], "foreign_keys": []},
        "orders": {"kind": "table", "columns": [
            {"name": "id", "type": "INTEGER", "pk": 1},
            {"name": "customer_id", "type": "INTEGER"},
            {"name": "product_id", "type": "INTEGER"},
            {"name": "quantity", "type": "INTEGER"}],
            "foreign_keys": [{"table": "customers", "from": "customer_id", "to": "id"},
                             {"table": "products", "from": "product_id", "to": "id"}]},
        "products": {"kind": "table", "columns": [
            {"name": "id", "type": "INTEGER", "pk": 1},
            {"name": "price", "type": "REAL"}], "foreign_keys": []},
    }
    entity_names = {"edition", "editions"}

    _, ordering, _, _ = _request_shape(
        "Show edition_code and batch_no, ascending by those two fields.", schema, "editions", entity_names)
    assert ordering == [(None, "editions", "edition_code", None, False),
                        (None, "editions", "batch_no", None, False)], ordering
    _, ordering, _, _ = _request_shape(
        "Show edition_code and batch_no, descending by those two fields.", schema, "editions", entity_names)
    assert ordering == [(None, "editions", "edition_code", None, True),
                        (None, "editions", "batch_no", None, True)], ordering
    # Count mismatch ("three" vs two named columns) is unresolved.
    _, ordering, _, _ = _request_shape(
        "Show edition_code and batch_no, ascending by those three fields.", schema, "editions", entity_names)
    assert ordering == [], ordering
    # An explicit stated sort takes precedence; the anaphora is ignored.
    _, ordering, _, _ = _request_shape(
        "Show edition_code ordered by edition_code descending, ascending by those two fields.",
        schema, "editions", entity_names)
    assert ordering == [(None, "editions", "edition_code", None, True)], ordering

    # Admission: anaphoric order enforced in both directions.
    def admitted(sql, request, step):
        state = {"intent": "data_question", "user_request": request, "plan": [step],
                 "target_db": None, "backend": "sqlite", "clarifications": [], "prior_run": {},
                 "federated_dbs": []}
        return verify_sql_evidence([parse_one(sql, read="sqlite")], schema, state)

    edition_step = {"group_by": [{"table": "editions", "column": "edition_code"},
                                 {"table": "editions", "column": "batch_no"}],
                    "aggregates": [{"table": "editions", "column": "id", "function": "COUNT", "distinct": False}]}
    asc_sql = ("SELECT edition_code, batch_no, COUNT(*) AS n FROM editions "
               "GROUP BY edition_code, batch_no ORDER BY edition_code ASC, batch_no ASC")
    desc_sql = asc_sql.replace("ASC", "DESC")
    assert admitted(asc_sql, "Show edition_code and batch_no, ascending by those two fields.", edition_step) == (True, None)
    assert admitted(desc_sql, "Show edition_code and batch_no, descending by those two fields.", edition_step) == (True, None)
    wrong_dir, why = admitted(desc_sql, "Show edition_code and batch_no, ascending by those two fields.", edition_step)
    assert not wrong_dir and why, why

    # FK-equivalent sort binding: requested customers.id order admits the
    # orders.customer_id spelling; a non-equivalent key still rejects, and a
    # legitimate extra tail key beyond the requested order is admitted.
    cust_step = {"group_by": [{"table": "orders", "column": "customer_id"}],
                 "aggregates": [{"table": "orders", "column": "id", "function": "COUNT", "distinct": False}],
                 "order_by": [{"table": "customers", "column": "id", "direction": "ASC"}]}
    fk_sql = ("SELECT o.customer_id, COUNT(*) AS n FROM orders o "
              "GROUP BY o.customer_id ORDER BY o.customer_id ASC")
    assert admitted(fk_sql, "List orders grouped by customer.", cust_step) == (True, None)
    tail_sql = fk_sql + ", o.id ASC"
    assert admitted(tail_sql, "List orders grouped by customer.", cust_step) == (True, None)
    bad_sql = fk_sql.replace("o.customer_id ASC", "o.product_id ASC")
    wrong, why = admitted(bad_sql, "List orders grouped by customer.", cust_step)
    assert not wrong and why, why


def test_explicit_output_contract_detection_only():
    # B3 detection: an explicit "return just <cols>" list is checked against
    # the draft's projected headings (detection only, no rewrite); broad
    # requests, multi-plan, federated, and star projections are unaffected.
    from sqlglot.optimizer.scope import traverse_scope

    from agent.sql_constraints import _explicit_output_contract_error, check_read_requirements

    schema = {
        "patrons": {"kind": "table", "columns": [
            {"name": "p_id", "pk": True}, {"name": "p_name"}]},
        "orders": {"kind": "table", "columns": [
            {"name": "o_id", "pk": True}, {"name": "p_id"}, {"name": "amount"}]},
    }
    step = {"target_entity": "patrons", "predicates": [],
            "aggregates": [{"function": "SUM", "table": "orders", "column": "amount", "alias": "total_spend"}],
            "group_by": [{"table": "patrons", "column": "p_id"}, {"table": "patrons", "column": "p_name"}],
            "having": [], "order_by": [], "limit": None, "offset": None,
            "description": "Patron totals.", "write_actions": []}
    from_clause = "FROM patrons p JOIN orders o ON o.p_id = p.p_id GROUP BY p.p_id, p.p_name"
    req = "List patron totals. Return just p_name and total_spend."
    good = f"SELECT p.p_name, SUM(o.amount) AS total_spend {from_clause}"

    def helper(sql, request=req, sch=schema):
        return _explicit_output_contract_error(traverse_scope(parse_one(sql, read="sqlite"))[-1], sch, request)

    def run_check(sql, request=req, plan=None, federated=None):
        state = {"backend": "sqlite", "plan": plan if plan is not None else [step],
                 "user_request": request, "target_db": None, "clarifications": [],
                 "prior_run": {}, "federated_dbs": federated or []}
        return check_read_requirements(traverse_scope(parse_one(sql, read="sqlite")), schema, state, step,
                                       "patrons", {"patron", "patrons"})

    assert helper(good) is None
    assert run_check(good) is None
    missing = f"SELECT p.p_name {from_clause}"
    err = helper(missing)
    assert err is not None and "total_spend" in err and "Detected projected columns: p_name" in err
    assert "Return just p_name, total_spend" in run_check(missing)
    extra = f"SELECT p.p_id, p.p_name, SUM(o.amount) AS total_spend {from_clause}"
    err = helper(extra)
    assert err is not None and "p_id, p_name, total_spend" in err
    reordered = f"SELECT SUM(o.amount) AS total_spend, p.p_name {from_clause}"
    err = helper(reordered)
    assert err is not None and "total_spend, p_name" in err
    assert helper(good, "List patron totals.") is None
    assert helper(good, "Return p_name and total_spend.") is None
    assert "Detected projected columns" in run_check(missing)
    multi = run_check(missing, plan=[step, dict(step)])
    assert multi is None or "Detected projected columns" not in multi
    fed = run_check(missing, federated=["otherdb"])
    assert fed is None or "Detected projected columns" not in fed
    assert helper("SELECT * FROM patrons p JOIN orders o ON o.p_id = p.p_id") is None
    renamed = f"SELECT p.p_name AS patron_name, SUM(o.amount) AS total_spend {from_clause}"
    assert helper(renamed, "Return just patron_name and total_spend.") is None
    composite = {"entries": {"kind": "table", "columns": [
        {"name": "ek1", "pk": True}, {"name": "ek2", "pk": True}, {"name": "label"}]}}
    assert helper("SELECT ek1, ek2, label FROM entries", "Return just ek1 and ek2 and label.", composite) is None
    err = helper("SELECT ek1, label FROM entries", "Return just ek1 and ek2 and label.", composite)
    assert err is not None and "ek1, label" in err


def test_c2_wrong_grain_having_declared_rank_rejects(tmp_path):
    # Candidate-22 C2: a declared per-job rank grain cannot be satisfied by a
    # regional HAVING; correct grains, FK-form grouping, CTE hide-key tails,
    # undeclared regional aggregates, rank oracles, and scalars pass.
    import sqlite3 as _sqlite3

    from sqlglot import parse_one as _po

    from agent.evidence import verify_sql_evidence
    from db.inspector import get_schema as _get_schema

    db_path = tmp_path / "field_service.db"
    conn = _sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE service_sites(site_id INTEGER PRIMARY KEY, site_code TEXT NOT NULL UNIQUE, region TEXT NOT NULL);
        CREATE TABLE jobs(job_id INTEGER PRIMARY KEY, site_id INTEGER NOT NULL REFERENCES service_sites(site_id),
                          state TEXT NOT NULL, closed_at TEXT);
        CREATE TABLE charges(charge_id INTEGER PRIMARY KEY, job_id INTEGER NOT NULL REFERENCES jobs(job_id),
                             amount_cents INTEGER NOT NULL, status TEXT NOT NULL);
        INSERT INTO service_sites VALUES (1,'N-01','North'),(2,'S-01','South'),(3,'N-04','North'),(4,'W-01','West'),(5,'W-03','West');
        INSERT INTO jobs VALUES (1,1,'completed','2026-09-30 19:00:00'),(2,1,'completed','2026-09-30 19:00:00'),
                                (3,3,'completed','2026-09-01 00:00:00'),(4,1,'cancelled','2026-10-01 00:00:00'),
                                (5,2,'completed','2026-09-16 11:00:00'),(6,2,'pending',NULL),
                                (7,4,'completed','2026-08-31 23:59:59'),(8,4,'completed','2026-09-25 09:00:00'),
                                (9,1,'cancelled','2026-09-30 23:59:59');
        INSERT INTO charges VALUES (1,1,3014,'cleared'),(2,1,3014,'cleared'),(3,2,6028,'cleared'),
                                   (4,3,6027,'cleared'),(5,4,12056,'cleared'),(6,5,2544,'cleared'),
                                   (7,7,427,'cleared'),(8,7,-19,'cleared'),(9,7,121,'cleared'),
                                   (10,7,-17,'cleared'),(11,7,46,'cleared'),(12,3,12056,'pending'),
                                   (13,6,13,'pending'),(14,8,36,'pending');
    """)
    conn.commit()
    conn.close()
    schema = _get_schema(str(db_path))
    req_short = ("Within each region, which completed jobs have the highest total cleared charge amount_cents? "
                 "Use state = 'completed' and status = 'cleared'. Show region, job_id and total cleared charge cents. "
                 "Sort by region ascending and then job_id ascending.")
    links = [{"entity_table": "jobs", "entity_column": "job_id", "fact_table": "charges",
              "fact_column": "job_id", "source": "declared_fk", "coverage": "declared"}]
    site_link = [{"entity_table": "service_sites", "entity_column": "site_id", "fact_table": "jobs",
                  "fact_column": "site_id", "source": "declared_fk", "coverage": "declared"}]
    preds = [{"table": "jobs", "column": "state", "operator": "=", "value": "completed"},
             {"table": "charges", "column": "status", "operator": "=", "value": "cleared"}]
    aggs = [{"table": "charges", "column": "amount_cents", "function": "SUM"}]
    having = [{"aggregate": "SUM", "column": {"table": "charges", "column": "amount_cents"},
               "operator": ">=", "threshold": 6028}]
    reqire = [{"quote": "Within each region, which completed jobs tie for the highest total cleared charge amount_cents?",
               "columns": [{"table": "service_sites", "column": "region"},
                           {"table": "jobs", "column": "job_id"},
                           {"table": "charges", "column": "amount_cents"}],
               "rule": "Compute per-job SUM(amount_cents) for jobs with a cleared charge, then "
                       "DENSE_RANK() OVER (PARTITION BY region ORDER BY total DESC) per region, "
                       "keep rank=1 preserving all ties. Group by region and job_id."}]
    join = ("FROM jobs j JOIN service_sites s ON s.site_id = j.site_id JOIN charges c ON c.job_id = j.job_id "
            "WHERE j.state = 'completed' AND c.status = 'cleared' ")
    sel = "SELECT s.region, j.job_id, SUM(c.amount_cents) AS total_cleared_charge_cents "
    wrong = sel + join + "GROUP BY s.region HAVING SUM(c.amount_cents) >= 6028 ORDER BY s.region, j.job_id"
    correct = sel + join + "GROUP BY s.region, j.job_id HAVING SUM(c.amount_cents) >= 6028 ORDER BY s.region, j.job_id"
    fk_form = sel + join + "GROUP BY s.region, c.job_id HAVING SUM(c.amount_cents) >= 6028 ORDER BY s.region, j.job_id"
    cte_wrong = ("WITH regional AS (SELECT s.region AS region, SUM(c.amount_cents) AS total " + join +
                 "GROUP BY s.region HAVING SUM(c.amount_cents) >= 6028) "
                 "SELECT region, total FROM regional ORDER BY region")
    cte_hidekey = ("WITH per_job AS (SELECT s.region AS region, j.job_id AS job_id, SUM(c.amount_cents) AS total " + join +
                   "GROUP BY s.region, j.job_id HAVING SUM(c.amount_cents) >= 6028) "
                   "SELECT region, job_id, total FROM per_job ORDER BY region, job_id")
    rank_oracle = ("WITH amounts AS (SELECT c.job_id AS job_id, SUM(c.amount_cents) AS total FROM charges c "
                   "WHERE c.status = 'cleared' GROUP BY c.job_id), "
                   "job_totals AS (SELECT s.region AS region, j.job_id AS job_id, a.total AS total "
                   "FROM jobs j JOIN amounts a ON a.job_id = j.job_id JOIN service_sites s ON s.site_id = j.site_id "
                   "WHERE j.state = 'completed') "
                   "SELECT region, job_id, total FROM job_totals cur WHERE NOT EXISTS "
                   "(SELECT 1 FROM job_totals other WHERE other.region = cur.region AND other.total > cur.total) "
                   "ORDER BY region, job_id")
    window_rank = ("WITH per_job AS (SELECT s.region AS region, j.job_id AS job_id, SUM(c.amount_cents) AS total " + join +
                   "GROUP BY s.region, j.job_id), ranked AS (SELECT region, job_id, total, "
                   "DENSE_RANK() OVER (PARTITION BY region ORDER BY total DESC) AS rk FROM per_job) "
                   "SELECT region, job_id, total FROM ranked WHERE rk = 1 ORDER BY region, job_id")
    regional = ("SELECT s.region, SUM(c.amount_cents) AS total_cleared_charge_cents " + join +
                "GROUP BY s.region HAVING SUM(c.amount_cents) >= 6028 ORDER BY s.region")
    scalar = "SELECT COUNT(*) FROM jobs WHERE state = 'completed'"

    def mkstep(**kw):
        step = {"kind": "sql", "target_entity": "jobs", "description": req_short,
                "predicates": preds, "aggregates": aggs,
                "metric_relationships": links, "required_joins": site_link,
                "group_by": [{"table": "service_sites", "column": "region"}],
                "having": having, "order_by": [], "limit": None}
        step.update(kw)
        return step

    def admitted(step, sql, request=req_short):
        state = {"intent": "data_question", "plan": [step], "user_request": request,
                 "target_db": "field_service", "backend": "sqlite", "clarifications": []}
        ok, _err = verify_sql_evidence([_po(sql, read="sqlite")], schema, state)
        return ok

    assert admitted(mkstep(tie_policy="all_ties"), wrong) is False
    assert admitted(mkstep(tie_policy="all_ties"), correct) is True
    assert admitted(mkstep(read_requirements=reqire), wrong) is False
    assert admitted(mkstep(read_requirements=reqire), correct) is True
    assert admitted(mkstep(tie_policy="all_ties"), fk_form) is True
    assert admitted(mkstep(tie_policy="all_ties", metric_relationships=[], required_joins=[]), cte_wrong) is False
    assert admitted(mkstep(tie_policy="all_ties", metric_relationships=[], required_joins=[]), cte_hidekey) is True
    hidekey = ("SELECT s.region, SUM(c.amount_cents) AS total_cleared_charge_cents " + join +
               "GROUP BY s.region, j.job_id HAVING SUM(c.amount_cents) >= 6028 ORDER BY s.region")
    assert admitted(mkstep(tie_policy="all_ties", metric_relationships=[], required_joins=[]), hidekey) is True
    reg_req = ("Show the total cleared charge amount_cents by region for completed jobs with "
               "cleared charges, having a total of at least 6028. Sort by region ascending.")
    assert admitted(mkstep(metric_relationships=[], required_joins=[], target_entity="service_sites"),
                    regional, request=reg_req) is True
    oracle_step = mkstep(group_by=[{"table": "service_sites", "column": "region"},
                                   {"table": "jobs", "column": "job_id"}], having=[])
    assert admitted(oracle_step, rank_oracle) is True
    assert admitted(oracle_step, window_rank) is True
    scalar_step = {"kind": "sql", "target_entity": "jobs",
                   "predicates": [{"table": "jobs", "column": "state", "operator": "=", "value": "completed"}],
                   "aggregates": [{"table": "jobs", "column": "*", "function": "COUNT"}]}
    assert admitted(scalar_step, scalar, request="How many completed jobs are there?") is True
    # Execution grids on the recreated fixture (WRONG merges jobs regionally).
    conn = _sqlite3.connect(db_path)
    try:
        assert conn.execute(wrong).fetchall() == [("North", 1, 18083)]
        assert conn.execute(correct).fetchall() == [("North", 1, 6028), ("North", 2, 6028)]
    finally:
        conn.close()


def test_masterfix_a5_stated_entity_label_authorization():
    # Candidate-23 master-fixes 02 (A5/O2): bare/qualified/possessive target
    # labels authorize; another entity's label, unknown tables, ordering by,
    # filter clauses, negations, and "without" forms must not authorize.
    from agent.sql_constraints import _stated_entity_labels

    schema = {
        "customers": {"kind": "table", "columns": [
            {"name": "id", "type": "INTEGER", "pk": 1}, {"name": "name", "type": "TEXT"},
            {"name": "city", "type": "TEXT"}], "foreign_keys": []},
        "products": {"kind": "table", "columns": [
            {"name": "id", "type": "INTEGER", "pk": 1}, {"name": "name", "type": "TEXT"},
            {"name": "price", "type": "REAL"}], "foreign_keys": []},
        "orders": {"kind": "table", "columns": [
            {"name": "id", "type": "INTEGER", "pk": 1}, {"name": "customer_id", "type": "INTEGER"},
            {"name": "product_id", "type": "INTEGER"}, {"name": "quantity", "type": "INTEGER"}],
            "foreign_keys": []},
    }
    for req in ("Include name and total spent.", "Include the name and total spent.",
                "Give me their name and total spent.", "Give name and city.",
                "Return customers.name and total spent.", "Return name without taxes."):
        assert ("customers", "name") in _stated_entity_labels(req, schema, "customers"), req
    for req in ("Return product name and total spent.", "Return the product's name and total spent.",
                "Return products' name and total spent.", "Return products.name and total spent.",
                "Return name of the product and total spent.", "Return unknown_tbl.name and total spent.",
                "Show customers ordered by name.", "Include customers with name = 'Ari' and total spent.",
                "Do not include their name. Return total spent.", "Return id without their name.",
                "Return total spend, without name."):
        assert ("customers", "name") not in _stated_entity_labels(req, schema, "customers"), req
