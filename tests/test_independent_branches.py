from contextlib import closing
import sqlite3

import pytest

import config
from agent.nodes.static_check import static_check
from agent.routing import after_static_check
from agent.spec_bridge import spec_to_step
from agent.state import new_turn_state
from db.inspector import get_schema


ITEMS = 'SELECT o.client_id AS k, SUM(i.amount) AS amount FROM items i JOIN orders o ON o.id=i.order_id GROUP BY o.client_id'
TICKETS = 'SELECT client_id AS k, COUNT(id) AS n FROM tickets GROUP BY client_id'
SELECT = 'SELECT c.id, COALESCE(a.amount,0), COALESCE(b.n,0) FROM clients c'
FLAT = '''SELECT c.id, SUM(i.amount), COUNT(b.id) FROM clients c
    LEFT JOIN orders o ON o.client_id=c.id LEFT JOIN items i ON i.order_id=o.id
    LEFT JOIN tickets b ON b.client_id=c.id GROUP BY c.id ORDER BY c.id'''


@pytest.fixture
def branch_query(workspace, monkeypatch):
    path = workspace / 'service.db'
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript('''CREATE TABLE clients(id INTEGER PRIMARY KEY);
            CREATE TABLE orders(id INTEGER PRIMARY KEY, client_id INTEGER REFERENCES clients(id));
            CREATE TABLE items(id INTEGER PRIMARY KEY, order_id INTEGER REFERENCES orders(id), amount INT);
            CREATE TABLE tickets(id INTEGER PRIMARY KEY, client_id INTEGER REFERENCES clients(id));
            INSERT INTO clients VALUES(1),(2),(3);
            INSERT INTO orders VALUES(10,1),(11,1),(12,2);
            INSERT INTO items VALUES(20,10,5),(21,10,5),(22,11,11),(23,12,7);
            INSERT INTO tickets VALUES(30,1),(31,1),(32,3);''')
    schema = get_schema(path)
    state = new_turn_state('Return client id, item amount and ticket count for each client.', 'service')
    state.update(intent='data_question', target_db='service', live_schema=schema, schema=schema)
    spec = dict(entity='clients', measures=[{'aggregate': 'SUM', 'column': {'table': 'items', 'column': 'amount'}},
                {'aggregate': 'COUNT', 'column': {'table': 'tickets', 'column': 'id'}}],
                group_by=[{'table': 'clients', 'column': 'id'}], confidence='high', inclusion_policy='include_unmatched')
    monkeypatch.setattr(config, 'NEW_FLOW', True)
    step = spec_to_step(spec, schema, state)
    assert {(j['fact_table'], j['entity_table']) for j in step['required_joins']} == {('items', 'orders')}
    return path, {**state, 'plan': [step]}


def test_flat_multihop_goes_to_repair_even_without_planner_measures(branch_query):
    path, state = branch_query
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute(FLAT).fetchone() == (1, 42, 6)
    for step in [state['plan'][0], {'kind': 'sql', 'description': 'Report client metrics'}]:
        candidate = {**state, 'plan': [step], 'current_sql': [FLAT]}
        checked = static_check(candidate)
        assert 'fanout' in (checked.get('last_error') or '').lower()
        # B1: this multihop shape has no provable branch shape, so no
        # branch-repair claim is made; the fanout failure is terminal
        # (respond) instead of looping through generic generate retries.
        assert checked.get('status') == 'failed'
        assert after_static_check({**candidate, **checked}) == 'respond'


@pytest.mark.parametrize('query', [
    f'WITH a AS ({ITEMS}), b AS ({TICKETS}) {SELECT} LEFT JOIN a ON a.k=c.id LEFT JOIN b ON b.k=c.id ORDER BY c.id',
    f'{SELECT} LEFT JOIN ({ITEMS}) a ON a.k=c.id LEFT JOIN ({TICKETS}) b ON b.k=c.id ORDER BY c.id',
])
def test_complete_multihop_key_reaches_sandbox_and_returns_exact_rows(branch_query, query):
    path, state = branch_query
    candidate = {**state, 'current_sql': [query]}
    checked = static_check(candidate)
    assert not checked.get('last_error'), checked
    assert after_static_check({**candidate, **checked}) == 'sandbox_run'
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute(query).fetchall() == [(1, 21, 2), (2, 7, 0), (3, 0, 1)]


@pytest.mark.parametrize('items', [ITEMS.replace('GROUP BY o.client_id', 'GROUP BY o.client_id, o.id'),
                                   ITEMS.replace('o.id=i.order_id', 'o.id=i.id'),
                                   ITEMS.replace('GROUP BY', 'JOIN items extra ON extra.order_id=o.id GROUP BY')])
def test_each_branch_must_reach_entity_grain_without_multiplication(branch_query, items):
    _, state = branch_query
    query = f'{SELECT} LEFT JOIN ({items}) a ON a.k=c.id LEFT JOIN ({TICKETS}) b ON b.k=c.id'
    assert static_check({**state, 'current_sql': [query]}).get('last_error')


def test_row_product_uses_one_event_grain(workspace):
    path = workspace / 'usage.db'
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript('''CREATE TABLE regions(id INTEGER PRIMARY KEY, label TEXT);
            CREATE TABLE rates(id INTEGER PRIMARY KEY, price INT);
            CREATE TABLE calls(id INTEGER PRIMARY KEY, region_id INT REFERENCES regions(id),
                               rate_id INT REFERENCES rates(id), minutes INT);
            INSERT INTO regions VALUES (1,'East'); INSERT INTO rates VALUES (7,5),(8,3);
            INSERT INTO calls VALUES (1,1,7,10),(2,1,8,2);''')
        query = '''SELECT r.label, COUNT(c.id), SUM(c.minutes * p.price) FROM calls c
            JOIN regions r ON r.id=c.region_id JOIN rates p ON p.id=c.rate_id GROUP BY r.label'''
        assert conn.execute(query).fetchall() == [('East', 2, 56)]
    schema = get_schema(path)
    state = new_turn_state('Return the number of calls and total charge by region.', 'usage')
    state.update(intent='data_question', live_schema=schema, schema=schema, current_sql=[query],
                 plan=[{'kind':'sql', 'description':'Report charges', 'target_entity':'regions',
                        'amount_product':[['calls','minutes'],['rates','price']]}])
    checked = static_check(state)
    assert not checked.get('last_error'), checked


def test_ranked_amount_product_ignores_plain_step_tiebreak(workspace):
    path = workspace / 'usage.db'
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript('''CREATE TABLE regions(id INTEGER PRIMARY KEY, label TEXT);
            CREATE TABLE rates(id INTEGER PRIMARY KEY, price INT);
            CREATE TABLE calls(id INTEGER PRIMARY KEY, region_id INT REFERENCES regions(id),
                               rate_id INT REFERENCES rates(id), minutes INT);
            INSERT INTO regions VALUES (1,'East'),(2,'West'); INSERT INTO rates VALUES (7,5),(8,3);
            INSERT INTO calls VALUES (1,1,7,10),(2,2,8,2);''')
    schema = get_schema(path)
    state = new_turn_state('Which region spent the most?', 'usage')
    step = {'kind': 'sql', 'description': 'Rank regions by total charge', 'target_entity': 'regions',
            'amount_product': [['calls', 'minutes'], ['rates', 'price']], 'rank_amount_product': True,
            'group_by': [{'table': 'regions', 'column': 'id'}, {'table': 'regions', 'column': 'label'}],
            'order_by': [{'table': 'regions', 'column': 'label', 'function': None, 'distinct': None, 'direction': 'ASC'}],
            'limit': 1}
    state.update(intent='data_question', live_schema=schema, schema=schema, plan=[step])
    good = '''SELECT r.label, SUM(c.minutes * p.price) AS total FROM calls c
        JOIN regions r ON r.id=c.region_id JOIN rates p ON p.id=c.rate_id GROUP BY r.id, r.label ORDER BY total DESC LIMIT 1'''
    checked = static_check({**state, 'current_sql': [good]})
    assert not checked.get('last_error'), checked
    bad = good.replace('ORDER BY total DESC', 'ORDER BY r.label ASC')
    assert 'Rank the customers' in (static_check({**state, 'current_sql': [bad]}).get('last_error') or '')


def test_group_minimum_requires_count_star_or_nonnull_key(workspace):
    from sqlglot import parse_one
    from sqlglot.optimizer.scope import traverse_scope

    from agent.sql_constraints import _missing_count_minimum

    path = workspace / 'catalog.db'
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript('''CREATE TABLE movies(movieId BIGINT PRIMARY KEY, title TEXT, genres TEXT);
            CREATE TABLE ratings(userId BIGINT, movieId BIGINT, rating REAL);''')
    schema = get_schema(path)
    request = 'Among Drama movies with at least 500 ratings, which has the highest average rating?'
    base = ("SELECT m.title, AVG(r.rating) AS avg_rating FROM movies m JOIN ratings r ON r.movieId = m.movieId "
            "WHERE m.genres = 'Drama' GROUP BY m.movieId, m.title HAVING {having} >= 500 ORDER BY avg_rating DESC LIMIT 1")
    for having, accepted in [('COUNT(r.rating)', False), ('COUNT(*)', True), ('COUNT(DISTINCT r.userId)', False)]:
        root = traverse_scope(parse_one(base.format(having=having), read='sqlite'))[-1]
        assert (_missing_count_minimum(root, request, schema) is None) is accepted, having
    # Without uniqueness evidence even COUNT(*) can count the same rating twice.
    schema['movies']['columns'][0]['pk'] = 0
    root = traverse_scope(parse_one(base.format(having='COUNT(*)'), read='sqlite'))[-1]
    assert _missing_count_minimum(root, request, schema)


def test_row_minimum_must_not_count_repeated_memberships(workspace):
    path = workspace / 'meetings.db'
    with closing(sqlite3.connect(path)) as db:
        db.executescript('''CREATE TABLE teams(id INTEGER PRIMARY KEY);
            CREATE TABLE entries(team INTEGER, score REAL);
            CREATE TABLE memberships(team INTEGER, label TEXT);
            INSERT INTO teams VALUES (1),(2);
            INSERT INTO entries VALUES (1,9),(2,NULL),(2,4);
            INSERT INTO memberships VALUES (1,'open'),(1,'open'),(2,'open');''')
        query = '''SELECT t.id, AVG(e.score) FROM teams t JOIN entries e ON e.team=t.id
            {membership} GROUP BY t.id HAVING COUNT({counted}) >= 2'''
        raw = "JOIN memberships m ON t.id=m.team WHERE m.label='open'"
        unique = "JOIN (SELECT DISTINCT team FROM memberships WHERE label='open') m ON t.id=m.team"
        exists = "WHERE EXISTS (SELECT 1 FROM memberships m WHERE m.team=t.id AND m.label='open')"
        assert db.execute(query.format(membership=raw, counted='*')).fetchall() == [(1, 9), (2, 4)]
        assert db.execute(query.format(membership=unique, counted='*')).fetchall() == [(2, 4)]
    schema = get_schema(path)
    state = new_turn_state('Return the average score for teams with at least two entries.', 'meetings')
    step = {'kind': 'sql', 'description': 'Report qualifying teams', 'target_entity': 'teams',
            'group_by': [{'table': 'teams', 'column': 'id'}],
            'having': [{'aggregate': 'COUNT', 'column': {'table': 'entries', 'column': '*'}, 'operator': '>=', 'threshold': 2}],
            'predicates': [{'table': 'memberships', 'column': 'label', 'operator': '=', 'value': 'open'}]}
    state.update(intent='data_question', schema=schema, live_schema=schema, plan=[step])
    for membership, counted, valid in [(raw, '*', False), (raw, 'e.team', False), (unique, '*', True),
                                       (exists, 'e.team', True), (unique, 'e.score', False)]:
        checked = static_check({**state, 'current_sql': [query.format(membership=membership, counted=counted)]})
        assert (not checked.get('last_error')) == valid, (membership, counted, checked.get('last_error'))


def test_antijoin_on_verified_identity_key_reaches_sandbox(workspace):
    path = workspace / 'catalog.db'
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript('''CREATE TABLE movies(movieId BIGINT, title TEXT);
            CREATE TABLE ratings(userId BIGINT, movieId BIGINT, rating REAL);
            INSERT INTO movies VALUES (1,'Alpha'),(2,'Beta'),(3,'Gamma');
            INSERT INTO ratings VALUES (10,1,5.0),(11,1,4.0);''')
    schema = get_schema(path)
    state = new_turn_state('How many movies have never received a rating?', 'catalog')
    link = {'entity_table': 'movies', 'entity_column': 'movieId', 'fact_table': 'ratings',
            'fact_column': 'movieId', 'source': 'verified_key', 'coverage': 'sampled'}
    step = {'kind': 'sql', 'description': 'Count movies with no ratings', 'target_entity': 'movies',
            'expected_grain': 'scalar', 'aggregates': [{'table': 'movies', 'column': 'movieId', 'function': 'COUNT'}],
            'required_joins': [link]}
    state.update(intent='data_question', live_schema=schema, schema=schema, plan=[step])
    query = ('SELECT COUNT(m.movieId) FROM movies m LEFT JOIN ratings r ON r.movieId = m.movieId '
             'WHERE r.movieId IS NULL')
    checked = static_check({**state, 'current_sql': [query]})
    assert not checked.get('last_error'), checked
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute(query).fetchall() == [(2,)]

    # The correlated NOT EXISTS form associates the same metric link.
    correlated = ('SELECT COUNT(m.movieId) FROM movies m WHERE NOT EXISTS '
                  '(SELECT 1 FROM ratings r WHERE r.movieId = m.movieId)')
    checked = static_check({**state, 'current_sql': [correlated]})
    assert not checked.get('last_error'), checked


@pytest.mark.parametrize('verified', [True, False], ids=['verified-key', 'composite-fk'])
def test_flat_and_grouped_complete_keys(workspace, monkeypatch, verified):
    path = workspace / 'billing.db'
    tenant = '' if verified else ', tenant INT'
    pk = '' if verified else ', PRIMARY KEY(tenant,id)'
    fk = '' if verified else ', FOREIGN KEY(tenant,client_id) REFERENCES clients'
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(f'''CREATE TABLE clients(id INT{tenant}{pk});
            CREATE TABLE charges(id INTEGER PRIMARY KEY, client_id INT, amount INT{tenant}{fk});
            CREATE TABLE credits(id INTEGER PRIMARY KEY, client_id INT{tenant}{fk});''')
        extra = '' if verified else ',9'
        conn.executescript(f'''INSERT INTO clients VALUES(1{extra}),(2{extra});
            INSERT INTO charges VALUES (7,1,11{extra}),(8,1,11{extra});
            INSERT INTO credits VALUES (4,1{extra}),(5,1{extra});''')
        if not verified:
            conn.executescript('INSERT INTO clients VALUES(1,8); INSERT INTO charges VALUES(9,1,7,8);')
    schema = get_schema(path)
    state = new_turn_state('Return client keys, charge total and credit count per client.', 'billing')
    state.update(intent='data_question', target_db='billing', schema=schema, live_schema=schema)
    monkeypatch.setattr(config, 'NEW_FLOW', True)
    spec = dict(entity='clients', confidence='high', group_by=[{'table':'clients','column':k} for k in
                (['id'] if verified else ['tenant','id'])], measures=[
                {'aggregate':'SUM','column':{'table':'charges','column':'amount'}},
                {'aggregate':'COUNT','column':{'table':'credits','column':'id'}}])
    step = spec_to_step(spec, schema, state)
    assert step and all(link['source'] == ('verified_key' if verified else 'declared_fk')
                        for link in step['metric_relationships'])
    group = 'client_id' if verified else 'tenant,client_id'
    label = 'c.id' if verified else 'c.tenant,c.id'
    join_a = 'a.client_id=c.id' + ('' if verified else ' AND a.tenant=c.tenant')
    join_b = join_a.replace('a.', 'b.')
    flat = f'''SELECT {label},SUM(a.amount),COUNT(b.id) FROM clients c LEFT JOIN charges a ON {join_a}
               LEFT JOIN credits b ON {join_b} GROUP BY {label} ORDER BY {label}'''
    good = f'''SELECT {label},COALESCE(a.amount,0),COALESCE(b.n,0) FROM clients c
        LEFT JOIN (SELECT {group},SUM(amount) AS amount FROM charges GROUP BY {group}) a ON {join_a}
        LEFT JOIN (SELECT {group},COUNT(id) AS n FROM credits GROUP BY {group}) b ON {join_b} ORDER BY {label}'''
    def gate(query):
        return static_check({**state, 'plan':[step], 'current_sql':[query]}).get('last_error')
    assert gate(flat)
    assert not gate(good), gate(good)
    if not verified:
        assert gate(good.replace(' AND b.tenant=c.tenant',''))
    with closing(sqlite3.connect(path)) as conn:
        assert conn.execute(good).fetchall() == ([(1,22,2),(2,0,0)] if verified else [(8,1,7,0),(9,1,22,2),(9,2,0,0)])
