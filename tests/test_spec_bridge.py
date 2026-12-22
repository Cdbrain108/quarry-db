"""Tests for the direct TaskSpec -> Step compiler (spec_bridge) bypassing planner LLM on high confidence."""
import os
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent.graph import build_graph, pending_interrupt, thread_config
from agent.hitl import approval_from_card
from agent.nodes.reconcile import diff_specs, reconcile_node
from agent.routing import after_reconcile
from agent.schemas import IntentResult, ReadReview, RequirementFinding, ResponseResult, SqlResult
from agent.spec_bridge import bridge_spec_to_plan, can_bridge_spec, spec_to_step
from agent.spec_schemas import ColumnRef, Filter, Interpretation, Measure, TaskSpec, TimeRange, Unknown
from agent.state import new_turn_state
from db.class_profile import auto_prepare
from db.manager import database_path
from tests.conftest import ScriptedModel


class TestSpecBridge(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "campus.db"
        conn = sqlite3.connect(self.db_path)
        conn.executescript(Path("evals/fixtures/classroom_campus.sql").read_text(encoding="utf-8"))
        conn.execute("ALTER TABLE bookings ADD COLUMN booked_at TEXT DEFAULT '2026-03-05'")
        conn.commit()
        conn.close()
        self.schema = auto_prepare(self.db_path, max_seconds=2.0)["schema"]

    def tearDown(self):
        self.tmp.cleanup()

    def test_derived_comparison_goes_to_planner_without_overriding_evidence_conflicts(self):
        request = 'Show labs whose total booked minutes exceed the average lab total.'
        spec = TaskSpec(restated_request=request, entity='labs', tables_needed=['labs', 'bookings'],
                        measures=[Measure(name='total', aggregate='SUM', column=ColumnRef(table='bookings', column='minutes'))],
                        requires_planning=True, confidence='high').model_dump()
        state = {'user_request': request, 'intent': 'data_question', 'status': 'running', 'live_schema': self.schema, 'interp_a': spec}
        # Bridge-if-verified: can_bridge_spec no longer hard-rejects on
        # requires_planning alone, but this derived-comparison spec has no
        # deterministic verified SQL, so it stays planner-owned at bridging.
        self.assertIsNone(bridge_spec_to_plan(spec, state))
        self.assertEqual(after_reconcile({**state, **reconcile_node(state)}), 'planner')
        absent = {**spec, 'missing_facts': ['The requested approval date is unavailable.']}
        self.assertEqual(reconcile_node({**state, 'interp_a': absent})['execution_status'], 'cannot_answer')
        unknown = {'term': 'average', 'options': ['Over active labs', 'Over all labs']}
        self.assertEqual(reconcile_node({**state, 'interp_b': {**spec, 'unknowns': [unknown]}})['decision_verdict'], 'clarify')

    def test_outer_counts_stay_on_their_respective_facts(self):
        facts = ['bookings', 'inspections']
        spec = TaskSpec(restated_request='For every lab, count bookings and inspections.', entity='labs',
                        inclusion_policy='include_unmatched', tables_needed=['labs', *facts], confidence='high',
                        measures=[Measure(name=t, aggregate='COUNT', column=ColumnRef(table=t, column='*')) for t in facts])
        with patch('config.NEW_FLOW', True):
            step = spec_to_step(spec.model_dump(), self.schema)
        self.assertEqual([(a['table'], a['column']) for a in step['aggregates']], [(t, 'lab_id') for t in facts])

    def test_spec_to_step_preserves_inclusion_ties_time_range_and_requirements(self):
        spec = TaskSpec(
            restated_request="List all labs with total booked minutes in March 2026 including unmatched labs, keeping ties",
            entity="labs",
            measures=[Measure(name="total_minutes", aggregate="SUM", column=ColumnRef(table="bookings", column="minutes"))],
            filters=[Filter(column=ColumnRef(table="labs", column="campus"), operator="=", value="South", origin="user_words")],
            group_by=[ColumnRef(table="labs", column="name")],
            time_range=TimeRange(column=ColumnRef(table="bookings", column="booked_at"), meaning="March 2026", start="2026-03-01", end="2026-04-01"),
            order_by=["SUM(bookings.minutes) DESC", "labs.name ASC"],
            limit=2,
            inclusion_policy="include_unmatched",
            tie_policy="all_ties",
            tables_needed=["labs", "bookings"],
            confidence="high",
        ).model_dump()
        state = {
            "intent": "data_question",
            "user_request": "Top 2 labs in March 2026 from South campus including labs with zero bookings, keeping all ties",
            "live_schema": self.schema,
        }
        import config

        with patch.object(config, "NEW_FLOW", False):
            self.assertFalse(can_bridge_spec(spec, self.schema, state))
        with patch.object(config, "NEW_FLOW", True):
            step = spec_to_step(spec, self.schema, state)

        self.assertIsNotNone(step)
        self.assertEqual(step["step_source"], "spec_bridge")
        self.assertEqual(step["target_entity"], "labs")
        self.assertTrue(step["include_unmatched"])
        # all_ties clears exact row cap from Step.limit so result review doesn't truncate tied winners
        self.assertIsNone(step["limit"])
        self.assertEqual(step["expected_grain"], "per_entity")
        preds = {(p["table"], p["column"], p["operator"], p["value"]) for p in step["predicates"]}
        self.assertIn(("labs", "campus", "=", "South"), preds)
        self.assertIn(("bookings", "booked_at", ">=", "2026-03-01"), preds)
        self.assertIn(("bookings", "booked_at", "<", "2026-04-01"), preds)
        self.assertTrue(step["metric_relationships"])
        self.assertEqual(step["metric_relationships"][0]["fact_table"], "bookings")
        rules = " ".join(req["rule"] for req in step.get("read_requirements", []))
        self.assertIn("LEFT JOIN", step["description"])
        self.assertIn("tied", rules)
        self.assertIn("half-open", rules)

    def test_whole_month_is_a_range_but_two_requested_dates_stay_a_set(self):
        column = ColumnRef(table='bookings', column='booked_at')
        spec = TaskSpec(restated_request='Count bookings', entity='bookings', confidence='high',
                        tables_needed=['bookings'], filters=[Filter(column=column, operator='in',
                        value="['2028-02-01', '2028-03-01']", origin='user_words')]).model_dump()
        state = {'live_schema': self.schema, 'interp_a': spec, 'interp_b': spec}
        result = reconcile_node({**state, 'user_request': 'Count bookings during February 2028 using booked_at.'})['spec']
        self.assertEqual(result['filters'], [])
        self.assertEqual((result['time_range']['start'], result['time_range']['end']), ('2028-02-01', '2028-03-01'))
        dates = reconcile_node({**state, 'user_request': 'Count bookings with booked_at on either 2028-02-01 or 2028-03-01.'})['spec']
        self.assertEqual(dates['filters'], spec['filters'])
        self.assertIsNone(dates['time_range'])

    def test_whole_calendar_year_keeps_the_final_day_across_readers_and_bridge(self):
        column = ColumnRef(table='shipments', column='dispatched_at')
        request = 'How many shipments were dispatched in 2028?'
        schema = {'shipments': {'kind': 'table', 'columns': [{'name': 'dispatched_at', 'type': 'TIMESTAMP'}]}}
        span = TimeRange(column=column, meaning='dispatch date', start='2028-01-01', end='2028-12-31')
        spec = TaskSpec(restated_request=request, entity='shipments', measures=[Measure(name='shipments', aggregate='COUNT')],
                        time_range=span, confidence='high').model_dump()
        alternate = {**spec, 'time_range': {**spec['time_range'], 'end': '2029-01-01'}, 'filters': [
            Filter(column=column, operator='between', value='2028-01-01 AND 2028-12-31 23:59:59', origin='user_words').model_dump()]}
        state = {'intent': 'data_question', 'user_request': request, 'live_schema': schema, 'interp_a': spec}
        with patch('config.NEW_FLOW', True):
            for other in (None, alternate):
                result = reconcile_node({**state, 'interp_b': other})
                self.assertEqual(result['spec']['time_range']['end'], '2029-01-01')
                self.assertEqual(result['spec']['filters'], [])
            step = spec_to_step(spec, schema, state)
        self.assertEqual([(p['operator'], p['value']) for p in step['predicates']], [('>=', '2028-01-01'), ('<', '2029-01-01')])
        self.assertNotIn('2028-12-31', str(step['read_requirements']))

    def test_tie_break_resolves_a_reader_split_only_with_an_agreed_secondary_order(self):
        spec = TaskSpec(restated_request='Rank campuses', entity='labs', limit=2,
                        group_by=[ColumnRef(table='labs', column='campus')], tables_needed=['labs', 'bookings'],
                        measures=[Measure(name='total', aggregate='SUM', column=ColumnRef(table='bookings', column='minutes'))],
                        order_by=['total DESC', 'labs.campus ASC']).model_dump()
        state = {'live_schema': self.schema, 'interp_a': spec, 'user_request':
                 'Top 2 campuses by total minutes, breaking ties by ascending campus.'}
        ties = {**spec, 'tie_policy': 'all_ties'}
        result = reconcile_node({**state, 'interp_b': ties})
        self.assertEqual(result['spec']['tie_policy'], 'exact_limit')
        for changed in ({**ties, 'order_by': ['total DESC', 'labs.campus DESC']},
                        {**ties, 'order_by': ['total DESC']}):
            self.assertIn('questions', reconcile_node({**state, 'interp_b': changed}))

    def test_absence_of_matching_children_does_not_request_all_parents(self):
        spec = TaskSpec(restated_request='Report lab names', entity='labs', confidence='high',
                        filters=[Filter(column=ColumnRef(table='bookings', column='minutes'), operator='>', value='8', origin='user_words')],
                        tables_needed=['labs', 'bookings'], inclusion_policy='include_unmatched').model_dump()
        state = {'live_schema': self.schema, 'interp_a': spec, 'interp_b': spec}
        absent = reconcile_node({**state, 'user_request': 'Which lab names have no bookings with minutes > 8?'})['spec']
        self.assertEqual(absent['inclusion_policy'], 'matched_only')
        outer = reconcile_node({**state, 'user_request': 'List all labs, including labs that have no bookings with minutes > 8.'})['spec']
        self.assertEqual(outer['inclusion_policy'], 'include_unmatched')

    def test_slot_availability_reconciles_zero_matches_and_anti_join(self):
        request = "Which labs are free for the 90 to 150 slot? Only confirmed reservations block time. Touching endpoints do not overlap. Return just lab_id."
        schema = {**self.schema, 'reservations': {'kind': 'table', 'columns': [
            {'name': 'lab_id', 'type': 'INTEGER'}, {'name': 'starts', 'type': 'INTEGER'},
            {'name': 'ends', 'type': 'INTEGER'}, {'name': 'state', 'type': 'TEXT'}],
            'foreign_keys': [{'from': 'lab_id', 'table': 'labs', 'to': 'lab_id'}]}}
        def filter_on(column, op, value):
            return Filter(column=ColumnRef(table='reservations', column=column), operator=op, value=value,
                          origin='user_words').model_dump()

        spec = TaskSpec(restated_request=request, entity='labs', tables_needed=['labs', 'reservations'],
                        requires_planning=True).model_dump()
        status = filter_on('state', '=', 'confirmed')
        grouped = {**spec, 'filters': [status], 'group_by': [{'table': 'labs', 'column': 'lab_id'}],
                   'having': [{'aggregate': 'COUNT', 'column': {'table': 'reservations', 'column': '*'},
                               'operator': '=', 'threshold': 0}]}
        anti = {**spec, 'filters': [status, filter_on('starts', '<', '150'), filter_on('ends', '>', '90')]}
        state = {'user_request': request, 'live_schema': schema, 'interp_a': grouped, 'interp_b': anti}
        self.assertEqual(reconcile_node(state), {'spec': None})
        other = {**anti, 'filters': [*anti['filters'], filter_on('state', '!=', 'held')]}
        self.assertIn('questions', reconcile_node({**state, 'interp_b': other}))

    def test_scalar_distinct_days_reconciles_inner_group_and_month_spelling(self):
        request = ('How many distinct visitors arrived on at least two different calendar dates during March 2028? '
                   'The first 10 characters of arrived_at are the date.')
        schema = {'arrivals': {'kind': 'table', 'columns': [{'name': 'arrived_at', 'type': 'TEXT'},
                                                          {'name': 'visitor_id', 'type': 'INTEGER'}]}}
        day = ColumnRef(table='arrivals', column='arrived_at')
        visitor = ColumnRef(table='arrivals', column='visitor_id')
        month = Filter(column=day, operator='like', value='2028-03%', origin='user_words')
        spec = TaskSpec(restated_request=request, entity='arrivals', tables_needed=['arrivals'], requires_planning=True,
                        measures=[Measure(name='visitors', aggregate='COUNT_DISTINCT', column=visitor)],
                        filters=[month]).model_dump()
        other = {**spec, 'group_by': [visitor.model_dump(), day.model_dump()], 'having': [
            {'aggregate': 'COUNT', 'column': day.model_dump(), 'operator': '>=', 'threshold': 2}], 'filters': [
            month.model_copy(update={'value': '2028-03-%'}).model_dump(),
            Filter(column=visitor, operator='not_null', origin='user_words').model_dump()]}
        self.assertEqual(reconcile_node({'user_request': request, 'live_schema': schema,
                                         'interp_a': spec, 'interp_b': other}), {'spec': None})

        correct = {**spec, 'having': [{'aggregate': 'COUNT_DISTINCT', 'column': day.model_dump(),
                                       'operator': '>=', 'threshold': 2}]}
        derived = {**spec, 'group_by': [visitor.model_dump()], 'having': [
            {**correct['having'][0], 'column': visitor.model_dump()}], 'missing_facts': [
            'No separate date column or function for the first 10 characters of arrived_at for HAVING; requires derivation.']}
        state = {'user_request': request, 'live_schema': schema, 'interp_a': correct, 'interp_b': derived}
        result = reconcile_node(state)
        self.assertFalse(result.get('questions'), result)
        self.assertTrue(result['spec']['requires_planning'])
        other_gap = {**derived, 'missing_facts': [*derived['missing_facts'], 'The visitor identity is not documented.']}
        self.assertTrue(reconcile_node({**state, 'interp_b': other_gap}).get('questions'))

    def test_anti_join_count_reconciliation_uses_requested_child_with_verified_parent_key(self):
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.executescript('CREATE TABLE devices(device_id INT, label TEXT); CREATE TABLE visits(device_id INT);'
                               'INSERT INTO devices VALUES (1, NULL), (2, NULL); INSERT INTO visits VALUES (1);')
        schema = auto_prepare(self.db_path)['schema']
        request = 'How many devices have never received a visit?'
        measure = dict(name='devices', aggregate='COUNT', column=dict(table='devices', column='device_id'))
        spec = dict(restated_request=request, entity='devices', measures=[measure])
        other = {**spec, 'tables_needed': ['devices', 'visits'], 'measures': [{**measure, 'column': {'table': 'devices', 'column': '*'}}]}
        state = dict(user_request=request, live_schema=schema, target_db='campus', interp_a=spec, interp_b=other)
        with patch('config.WORKSPACE_DIR', self.db_path.parent):
            out = reconcile_node(state)
            self.assertEqual(out['spec']['measures'][0]['column'], other['measures'][0]['column'])
            nullable = {**spec, 'measures': [{**measure, 'column': {'table': 'devices', 'column': 'label'}}]}
            self.assertIn('questions', reconcile_node({**state, 'interp_a': nullable}))

    def test_ranked_entity_label_keeps_identifying_key_and_requested_ties(self):
        label = {'table': 'labs', 'column': 'name'}
        key = {'table': 'labs', 'column': 'lab_id'}
        metric = Measure(name='minutes', aggregate='SUM', column=ColumnRef(table='bookings', column='minutes'))
        spec = TaskSpec(restated_request='Rank labs', entity='labs', group_by=[label], measures=[metric], limit=1,
                        order_by=['minutes DESC'], tables_needed=['labs', 'bookings']).model_dump()
        state = {'user_request': 'Which lab booked the most minutes? Include its name and total minutes.',
                 'live_schema': self.schema, 'interp_a': spec,
                 'interp_b': {**spec, 'group_by': [key, label], 'tie_policy': 'all_ties'}}
        result = reconcile_node(state)['spec']
        self.assertEqual(result['group_by'], [key, label])
        self.assertEqual(result['tie_policy'], 'exact_limit')
        tied = reconcile_node({**state, 'user_request': state['user_request'] + ' Include all ties.'})
        self.assertNotEqual((tied.get('spec') or {}).get('tie_policy'), 'exact_limit')

    def test_eligibility_count_secondary_does_not_force_tie_clarification(self):
        # Trial-02 M1 shape: one reader slips to all_ties with limit=1 while the other
        # ranks secondarily by the shared eligibility count. No tie language in the
        # request, so the split resolves with the canonical entity-key tail instead
        # of asking the user to choose between identical paraphrases.
        request = 'Which single lab has the highest average booked minutes among labs with at least 10 bookings?'
        having = [{'aggregate': 'COUNT', 'column': {'table': 'bookings', 'column': '*'},
                   'operator': '>=', 'threshold': 10}]
        measures = [Measure(name='avg_minutes', aggregate='AVG', column=ColumnRef(table='bookings', column='minutes')),
                    Measure(name='booking_count', aggregate='COUNT', column=ColumnRef(table='bookings', column='*'))]
        base = dict(entity='labs', measures=measures, having=having, limit=1,
                    tables_needed=['labs', 'bookings'])
        slipped = TaskSpec(restated_request=request, group_by=[ColumnRef(table='labs', column='lab_id')],
                           order_by=['avg_minutes DESC'], tie_policy='all_ties', **base).model_dump()
        ranked = TaskSpec(restated_request='Find the single lab with the highest average booked minutes among labs that have received at least 10 bookings.',
                          group_by=[ColumnRef(table='labs', column='lab_id'), ColumnRef(table='labs', column='name')],
                          order_by=['avg_minutes DESC', 'booking_count DESC'], tie_policy='exact_limit', **base).model_dump()
        state = {'user_request': request, 'live_schema': self.schema, 'interp_a': slipped}
        result = reconcile_node({**state, 'interp_b': ranked})
        self.assertFalse(result.get('questions'), result)
        self.assertEqual(result['spec']['tie_policy'], 'exact_limit')
        self.assertEqual(result['spec']['order_by'], ['avg_minutes DESC', 'labs.lab_id ASC'])
        self.assertEqual([m['name'] for m in result['spec']['measures']], ['avg_minutes'])
        # Genuine ambiguity is preserved: explicit ties, a non-eligibility secondary,
        # a different primary, or a different limit all still clarify.
        for changed_state, changed_b in (
                ({**state, 'user_request': request + ' Include all ties.'}, ranked),
                (state, {**ranked, 'measures': [ranked['measures'][0],
                    Measure(name='total_minutes', aggregate='SUM', column=ColumnRef(table='bookings', column='minutes')).model_dump()],
                    'order_by': ['avg_minutes DESC', 'total_minutes DESC']}),
                (state, {**ranked, 'order_by': ['booking_count DESC', 'avg_minutes DESC']}),
                (state, {**ranked, 'limit': 3})):
            self.assertIn('questions', reconcile_node({**changed_state, 'interp_b': changed_b}))

    def test_nested_eligibility_uses_explicit_comparisons_and_only_redundant_nonnulls(self):
        campus = Filter(column=ColumnRef(table='labs', column='campus'), operator='=', value='South', origin='user_words')
        minutes = Filter(column=ColumnRef(table='bookings', column='minutes'), operator='>', value='37', origin='user_words')
        request = "Which labs with campus = 'South' have no bookings with minutes > 37?"
        spec = TaskSpec(restated_request=request, entity='labs', tables_needed=['labs', 'bookings'],
                        requires_planning=True, filters=[campus]).model_dump()
        full = {**spec, 'filters': [campus.model_dump(), minutes.model_dump()]}
        state = {'user_request': request, 'live_schema': self.schema, 'interp_a': spec, 'interp_b': full}
        self.assertNotIn('questions', reconcile_node(state))
        disputed = {**spec, 'filters': [campus.model_dump(), {**minutes.model_dump(), 'value': '73'}]}
        self.assertIn('questions', reconcile_node({**state, 'interp_b': disputed}))
        for column, redundant in [('booking_id', True), ('booked_at', False)]:
            present = Filter(column=ColumnRef(table='bookings', column=column), operator='not_null', origin='user_words')
            other = {**full, 'filters': [*full['filters'], present.model_dump()]}
            output = reconcile_node({**state, 'user_request': "Only compare labs with a qualifying booking with minutes > 37 and campus = 'South'.",
                                     'interp_a': full, 'interp_b': other})
            self.assertEqual('questions' not in output, redundant)

    def test_positive_negative_only_sum_and_explicit_exclusive_endpoint(self):
        amount = ColumnRef(table='bookings', column='minutes')
        date = ColumnRef(table='bookings', column='booked_at')
        spec = TaskSpec(restated_request='Find the refunded minutes', entity='bookings',
                        tables_needed=['bookings'], measures=[Measure(name='total', aggregate='SUM', column=amount)],
                        filters=[Filter(column=amount, operator='<', value='0', origin='user_words')],
                        time_range=TimeRange(column=date, meaning='requested dates', start='2028-01-15', end='2028-02-05')).model_dump()
        other = {**spec, 'measures': [{**spec['measures'][0], 'formula': 'ABS(SUM(bookings.minutes))'}],
                 'time_range': {**spec['time_range'], 'end': '2028-02-04'}}
        request = ('Return the total as a positive amount for minutes < 0. Use booked_at dates from 2028-01-15 inclusive '
                   'to 2028-02-04 exclusive. Return zero if there are no matches.')
        state = {'live_schema': self.schema, 'interp_a': spec, 'interp_b': other, 'user_request': request}
        result = reconcile_node(state)['spec']
        self.assertEqual(result['time_range']['end'], '2028-02-04')
        self.assertTrue(result['measures'][0]['formula'])
        different = {**other, 'measures': [{**other['measures'][0], 'formula': 'SUM(minutes * minutes)'}]}
        self.assertIn('questions', reconcile_node({**state, 'interp_b': different}))

    def test_order_value_ranking_binds_recorded_order_total(self):
        schema = {
            "customer": {"kind": "table", "columns": [{"name": "c_custkey", "type": "INT", "pk": 1},
                                                      {"name": "c_name", "type": "TEXT", "pk": 0}], "foreign_keys": []},
            "orders": {"kind": "table", "columns": [{"name": "o_orderkey", "type": "INT", "pk": 1},
                                                    {"name": "o_custkey", "type": "INT", "pk": 0},
                                                    {"name": "o_totalprice", "type": "REAL", "pk": 0}],
                       "foreign_keys": [{"table": "customer", "from": "o_custkey", "to": "c_custkey"}]},
            "lineitem": {"kind": "table", "columns": [{"name": "l_orderkey", "type": "INT", "pk": 0},
                                                      {"name": "l_extendedprice", "type": "REAL", "pk": 0}],
                         "foreign_keys": [{"table": "orders", "from": "l_orderkey", "to": "o_orderkey"}]},
        }
        spec = {"restated_request": "Top customers by total order value", "entity": "customer", "confidence": "high",
                "measures": [{"name": "total_order_value", "aggregate": "SUM",
                              "column": {"table": "lineitem", "column": "l_extendedprice"}, "formula": ""}],
                "group_by": [{"table": "customer", "column": "c_name"}], "order_by": ["total_order_value DESC"],
                "limit": 3, "tables_needed": ["customer", "orders", "lineitem"]}
        state = {"intent": "data_question",
                 "user_request": "Who are the top 3 customers by total order value? Show customer name and total.",
                 "live_schema": schema}
        with patch("config.NEW_FLOW", True), patch('config.WORKSPACE_DIR', self.db_path.parent):
            (self.db_path.parent / 'trusted_metrics.json').write_text(json.dumps([
                {'database': 'trade', 'term': 'total order value', 'formula': 'SUM(orders.o_totalprice)'}
            ]), encoding='utf8')
            step = spec_to_step(spec, schema, {**state, 'target_db': 'trade'})
            other = spec_to_step(spec, schema, {**state, 'target_db': 'unrelated'})
            key = {'table': 'customer', 'column': 'c_custkey'}
            by_label = {**spec, 'tables_needed': ['orders', 'customer'], 'measures': [
                {**spec['measures'][0], 'column': {'table': 'orders', 'column': 'o_totalprice'}},
            ]}
            reconciled = reconcile_node({**state, 'target_db': 'trade', 'interp_a': by_label,
                                         'interp_b': {**by_label, 'group_by': [key, *by_label['group_by']]}})
        self.assertEqual(other['aggregates'][0]['table'], 'lineitem')
        self.assertIsNotNone(step)
        self.assertEqual(step["aggregates"][0]["table"], "orders")
        self.assertEqual(step["aggregates"][0]["column"], "o_totalprice")
        self.assertEqual(step["order_by"][0]["direction"], "DESC")
        self.assertEqual([link["fact_table"] for link in step["metric_relationships"]], ["orders"])
        self.assertEqual(reconciled['plan'][0]['group_by'], [key, *by_label['group_by']])

    def test_low_confidence_or_unknowns_do_not_bypass_planner(self):
        spec = TaskSpec(
            restated_request="Count labs",
            entity="labs",
            measures=[Measure(name="cnt", aggregate="COUNT")],
            tables_needed=["labs"],
            confidence="medium",
        ).model_dump()
        state = {"intent": "data_question", "user_request": "Count labs", "live_schema": self.schema}
        self.assertFalse(can_bridge_spec(spec, self.schema, state))
        out = reconcile_node({"interp_a": spec, "interp_b": spec, "live_schema": self.schema, **state})
        self.assertIsNone(out.get("plan"))
        self.assertEqual(after_reconcile({**state, "status": "running", **out}), "planner")

    def test_recorded_total_uses_the_requested_fact_and_field(self):
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.executescript('''CREATE TABLE wards(id INTEGER PRIMARY KEY, label TEXT);
                CREATE TABLE audits(id INTEGER PRIMARY KEY, ward_id INTEGER REFERENCES wards(id), loss_total REAL);
                CREATE TABLE observations(audit_id INTEGER REFERENCES audits(id), estimate REAL);''')
        schema = auto_prepare(self.db_path, max_seconds=2)['schema']
        request = 'Top 2 wards by total audit loss.'
        spec = {'restated_request': request, 'entity': 'wards', 'confidence': 'high', 'limit': 2,
                'measures': [{'name': 'total_loss', 'aggregate': 'SUM', 'column': {'table': 'observations', 'column': 'estimate'}}],
                'group_by': [{'table': 'wards', 'column': 'id'}], 'order_by': ['total_loss DESC'],
                'tables_needed': ['wards', 'audits', 'observations']}
        (self.db_path.parent / 'trusted_metrics.json').write_text(json.dumps([
            {'database': 'campus', 'term': 'total audit loss', 'formula': 'SUM(audits.loss_total)'}
        ]), encoding='utf8')
        with patch('config.NEW_FLOW', True), patch('config.WORKSPACE_DIR', self.db_path.parent):
            step = spec_to_step(spec, schema, {'user_request': request, 'target_db': 'campus'})
        self.assertEqual([(a['table'], a['column']) for a in step['aggregates']], [('audits', 'loss_total')])
        self.assertEqual([l['fact_table'] for l in step['metric_relationships']], ['audits'])
        self.assertFalse(step.get('required_joins'))

    def station_ranking(self):
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.executescript("""
                CREATE TABLE stations (id INTEGER PRIMARY KEY, name TEXT);
                CREATE TABLE readings (station_id INTEGER REFERENCES stations(id), temperature REAL);
                INSERT INTO stations VALUES (1, 'North'), (2, 'South'), (3, 'West');
                INSERT INTO readings VALUES (1, 10), (1, NULL), (2, 20), (3, 9), (3, 9), (3, 9);
            """)
        request = "Which station has the highest average temperature with at least 2 readings?"
        spec = TaskSpec.model_validate({
            "restated_request": request, "entity": "stations", "confidence": "high",
            "tables_needed": ["stations", "readings"],
            "group_by": [{"table": "stations", "column": c} for c in ("id", "name")],
            "measures": [{"name": "avg_temperature", "aggregate": "AVG",
                          "column": {"table": "readings", "column": "temperature"}}],
            "having": [{"aggregate": "COUNT", "column": {"table": "readings", "column": "*"},
                        "operator": ">=", "threshold": 2}],
            "order_by": ["avg_temperature DESC"], "limit": 1,
        })
        with_count = spec.model_copy(update={"measures": [*spec.measures, Measure(
            name="reading_count", aggregate="COUNT", column=ColumnRef(table="readings", column="*"),
        )]})
        return request, spec, with_count

    def test_group_threshold_compiles_without_sql_model_and_survives_missing_projection(self):
        import config

        with patch.object(config, "WORKSPACE_DIR", self.db_path.parent), patch.object(config, "NEW_FLOW", True):
            request, spec, with_count = self.station_ranking()
            self.assertFalse(diff_specs(spec.model_dump(), with_count.model_dump()))
            different = spec.model_copy(update={"having": [spec.having[0].model_copy(update={"threshold": 3})]})
            self.assertEqual([diff.field for diff in diff_specs(spec.model_dump(), different.model_dump())], ["having"])
            model = ScriptedModel([IntentResult(intent="data_question"),
                                   Interpretation(reader="A", spec=spec), Interpretation(reader="B", spec=with_count)])
            graph = build_graph(InMemorySaver(), model)
            result = graph.invoke(new_turn_state(request, "campus"), thread_config("threshold"))
            self.assertEqual(result["status"], "done", result.get("last_error"))
            self.assertEqual(result["results"]["rows"], [[1, "North", 10.0]])
            self.assertNotIn(SqlResult, [model_type for model_type, _ in model.calls])

    def test_group_threshold_projection_follows_users_words_in_either_reader_order(self):
        request, spec, with_count = self.station_ranking()
        for first, second, suffix, values in (
            (with_count, spec, "", [1, "North", 10.0]),
            (spec, with_count, " Include the number of readings.", [1, "North", 10.0, 2]),
            (spec, spec, " Also show the reading count.", [1, "North", 10.0, 2]),
        ):
            with self.subTest(suffix=suffix), patch('config.WORKSPACE_DIR', self.db_path.parent), patch('config.NEW_FLOW', True):
                model = ScriptedModel([IntentResult(intent="data_question"), Interpretation(reader="A", spec=first),
                                       Interpretation(reader="B", spec=second)])
                result = build_graph(InMemorySaver(), model).invoke(new_turn_state(request + suffix, "campus"), thread_config("projection"))
                self.assertEqual(result["status"], "done", result.get("last_error"))
                self.assertEqual(result["results"]["rows"], [values])

    def test_threshold_clarification_and_review_edit_replace_the_previous_minimum(self):
        request, spec, _ = self.station_ranking()
        other = spec.model_copy(update={"having": [spec.having[0].model_copy(update={"threshold": 3})]})
        with patch('config.WORKSPACE_DIR', self.db_path.parent), patch('config.NEW_FLOW', True):
            model = ScriptedModel([IntentResult(intent="data_question"),
                                   Interpretation(reader="A", spec=spec), Interpretation(reader="B", spec=other),
                                   Interpretation(reader="A", spec=spec), Interpretation(reader="B", spec=spec),
                                   Interpretation(reader="A", spec=other), Interpretation(reader="B", spec=other)])
            graph = build_graph(InMemorySaver(), model)
            cfg = thread_config("revised-minimum")
            initial = new_turn_state(request.replace("at least 2 readings", "enough readings"), "campus")
            graph.invoke({**initial, "revision_requires_approval": True}, cfg)
            self.assertEqual(pending_interrupt(graph.get_state(cfg))["type"], "clarify")
            graph.invoke(Command(resume="At least 2 readings."), cfg)
            before = graph.get_state(cfg)
            self.assertEqual(before.values.get("read_preview", {}).get("rows"), [[1, "North", 10.0]], before.values.get("last_error"))
            old_card = pending_interrupt(before)
            graph.invoke(Command(resume={"feedback": "Actually, use at least 3 readings instead."}), cfg)
            after = graph.get_state(cfg)
            self.assertEqual(after.values.get("read_preview", {}).get("rows"), [[3, "West", 9.0]], after.values.get("last_error"))
            new_card = pending_interrupt(after)
            self.assertNotEqual(new_card['id'], old_card['id'])
            graph.invoke(Command(resume=approval_from_card(old_card, None)), cfg)
            self.assertEqual(pending_interrupt(graph.get_state(cfg))['id'], new_card['id'])
            result = graph.invoke(Command(resume=approval_from_card(new_card, None)), cfg)
            self.assertEqual(result['results']['rows'], [[3, 'West', 9.0]])

    def test_threshold_does_not_project_an_unrequested_nullable_measure_count(self):
        request, spec, _ = self.station_ranking()
        extra = Measure(name='sample_count', aggregate='COUNT', column=spec.measures[0].column)
        other = spec.model_copy(update={'measures': [*spec.measures, extra]})
        with patch('config.WORKSPACE_DIR', self.db_path.parent), patch('config.NEW_FLOW', True):
            schema = auto_prepare(self.db_path)['schema']
            base = {'live_schema': schema, 'target_db': 'campus', 'user_request': request,
                    'interp_a': other.model_dump(), 'interp_b': spec.model_dump()}
            actual = reconcile_node(base)
            self.assertEqual(actual.get('spec', {}).get('measures'), spec.model_dump()['measures'])
            counted = reconcile_node({**base, 'user_request': request + ' Also show the count of non-null temperatures.'})
            self.assertTrue(counted.get('questions'))

    def test_filter_only_reader_inherits_verified_prior_grain_before_comparison(self):
        schema = self.schema
        prior = TaskSpec(restated_request='Total booked minutes by lab', entity='bookings',
                         measures=[Measure(name='total', aggregate='SUM', column=ColumnRef(table='bookings', column='minutes'))],
                         group_by=[ColumnRef(table='bookings', column='lab_id')], tables_needed=['bookings'])
        condition = Filter(column=ColumnRef(table='labs', column='campus'), operator='=', value='South', origin='user_words')
        partial = TaskSpec(restated_request='Only South campus', entity='labs', filters=[condition], tables_needed=['labs'])
        full = prior.model_copy(update={'filters': [condition], 'tables_needed': ['labs', 'bookings']})
        state = {'live_schema': schema, 'user_request': 'Only South campus.', 'prior_run': {'spec': prior.model_dump()},
                 'interp_a': full.model_dump(), 'interp_b': partial.model_dump()}
        self.assertEqual(reconcile_node(state).get('spec', {}).get('group_by'), prior.model_dump()['group_by'])
        conflict = partial.model_copy(update={'filters': [condition.model_copy(update={'value': 'North'})]})
        self.assertTrue(reconcile_node({**state, 'interp_b': conflict.model_dump()}).get('questions'))

    def test_filtered_fact_count_ranking_displays_the_named_entities(self):
        _, base, _ = self.station_ranking()
        request = 'List the top 2 stations by number of readings with temperature >= 9.'
        spec = base.model_copy(update={
            'restated_request': request, 'having': [], 'group_by': [base.group_by[0]], 'limit': 2,
            'measures': [Measure(name='reading_count', aggregate='COUNT', column=ColumnRef(table='readings', column='*'))],
            'filters': [Filter(column=ColumnRef(table='readings', column='temperature'), operator='>=', value='9', origin='user_words')],
            'order_by': ['reading_count'],
        })
        with patch('config.WORKSPACE_DIR', self.db_path.parent), patch('config.NEW_FLOW', True):
            for rank, direction, expected in [('top', 'DESC', [[3, 'West', 3], [1, 'North', 1]]),
                                               ('bottom', 'ASC', [[1, 'North', 1], [2, 'South', 1]])]:
                explicit = spec.model_copy(update={'order_by': [f'reading_count {direction}']})
                model = ScriptedModel([IntentResult(intent='data_question'), Interpretation(reader='A', spec=spec),
                                       Interpretation(reader='B', spec=explicit)])
                result = build_graph(InMemorySaver(), model).invoke(new_turn_state(request.replace('top', rank), 'campus'), thread_config(rank))
                self.assertEqual(result['status'], 'done', result.get('last_error'))
                self.assertEqual(result['results']['rows'], expected)
                self.assertEqual(result['results']['columns'][-1], 'readings_count')
            schema = auto_prepare(self.db_path, max_seconds=2)['schema']
            for keys, directions in [(['reading_count ASC', 'stations.name DESC'], ['ASC', 'DESC']),
                                     (['reading_count', 'stations.name'], ['DESC', 'ASC'])]:
                step = spec_to_step({**spec.model_dump(), 'order_by': keys}, schema, {'user_request': request})
                self.assertEqual([k['direction'] for k in step['order_by']], directions)

    def test_equivalent_aggregate_spellings_do_not_require_a_business_decision(self):
        _, base, _ = self.station_ranking()
        schema = auto_prepare(self.db_path, max_seconds=2)['schema']
        ref = ColumnRef(table='stations', column='id')
        wrapped = [Measure(name='n', aggregate='COUNT', column=ref, formula='COUNT(stations.id)'),
                   Measure(name='s', aggregate='NONE', formula='SUM(readings.temperature * stations.id)')]
        typed = [Measure(name='n', aggregate='COUNT', column=ref.model_copy(update={'column': '*'})),
                 Measure(name='s', aggregate='SUM', formula='stations.id * readings.temperature')]

        def compare(a, b):
            specs = [base.model_copy(update={'measures': items, 'order_by': [], 'having': []}).model_dump()
                     for items in (a, b)]
            return [diff.field for diff in diff_specs(*specs, schema)]

        self.assertEqual(compare(wrapped, typed), [])
        nullable = ColumnRef(table='readings', column='temperature')
        self.assertIn('measures', compare([Measure(name='n', aggregate='COUNT', column=nullable, formula='COUNT(readings.temperature)')],
                                          [Measure(name='n', aggregate='COUNT', column=nullable.model_copy(update={'column': '*'}))]))
        self.assertIn('measures', compare([Measure(name='n', aggregate='COUNT_DISTINCT', column=ref)], [wrapped[0]]))
        self.assertIn('measures', compare([wrapped[1]], [Measure(name='s', aggregate='SUM', formula='readings.temperature + stations.id')]))
        self.assertEqual(compare([Measure(name='s', aggregate='SUM', formula='(readings.temperature * stations.id)')],
                                 [wrapped[1]]), [])
        self.assertEqual(compare([Measure(name='s', aggregate='SUM', formula='temperature * id')],
                                 [wrapped[1]]), [])
        self.assertIn('measures', compare([Measure(name='s', aggregate='SUM', formula='readings.temperature * stations.temperature')],
                                          [wrapped[1]]))

    def test_rank_picks_the_requested_order_and_does_not_project_enrichment(self):
        _, base, _ = self.station_ranking()
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute("ALTER TABLE stations ADD COLUMN district TEXT DEFAULT 'Central'")
            conn.execute("UPDATE stations SET district = 'Western' WHERE id = 2")
        request = 'Show the bottom 1 stations by number of readings with temperature >= 9.'
        spec = base.model_copy(update={
            'restated_request': request, 'having': [],
            'group_by': [*base.group_by, ColumnRef(table='stations', column='district')],
            'measures': [Measure(name='n', aggregate='COUNT', column=ColumnRef(table='readings', column='*'))],
            'filters': [Filter(column=ColumnRef(table='readings', column='temperature'), operator='>=', value='9', origin='user_words')],
            'order_by': ['n ASC'],
        })
        for suffix, first, second, expected in (
            ('', ['n ASC'], ['n ASC', 'stations.id ASC'], [1, 'North', 1]),
            (' Break ties by name descending.', ['n ASC', 'stations.name DESC'], ['n ASC'], [2, 'South', 1]),
            (' Break ties by district descending.', ['n ASC', 'stations.district DESC'], ['n ASC'], [2, 'South', 1]),
            (' Show district.', ['n ASC'], ['n ASC'], [1, 'North', 'Central', 1]),
        ):
            with self.subTest(suffix=suffix), patch('config.WORKSPACE_DIR', self.db_path.parent), patch('config.NEW_FLOW', True):
                model = ScriptedModel([IntentResult(intent='data_question'),
                                       Interpretation(reader='A', spec=spec.model_copy(update={'order_by': first})),
                                       Interpretation(reader='B', spec=spec.model_copy(update={'order_by': second}))])
                result = build_graph(InMemorySaver(), model).invoke(new_turn_state(request + suffix, 'campus'), thread_config('rank-keys'))
                self.assertEqual(result.get('status'), 'done', result.get('questions') or result.get('last_error'))
                self.assertEqual(result['results']['rows'], [expected])
                self.assertNotIn(SqlResult, [model_type for model_type, _ in model.calls])

    def test_catalog_year_uses_the_bound_operator_and_counts_distinct_visitors(self):
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.executescript('''CREATE TABLE editions(id INTEGER PRIMARY KEY, label TEXT);
                CREATE TABLE visits(edition_id INTEGER REFERENCES editions(id), visitor_id INTEGER);
                INSERT INTO editions VALUES (1,'Y[2021] C'), (2,'Y[2020] B'), (3,'A (2021)');
                INSERT INTO visits VALUES (1,30), (1,30), (1,40), (2,50), (3,60);''')
        glossary = [{'database': 'campus', 'term': 'published in', 'formula': "editions.label LIKE 'Y[YYYY] %'"}]
        (self.db_path.parent / 'trusted_metrics.json').write_text(json.dumps(glossary), encoding='utf8')
        request = 'How many distinct visitors visited an edition published in 2021?'
        spec = TaskSpec(restated_request=request, entity='editions', tables_needed=['editions', 'visits'], confidence='high',
                        measures=[Measure(name='visitors', aggregate='COUNT_DISTINCT', column=ColumnRef(table='visits', column='visitor_id'))],
                        filters=[Filter(column=ColumnRef(table='editions', column='label'), operator='like', value='Y[2021] %', origin='user_words')])
        other = spec.model_copy(update={'filters': [spec.filters[0].model_copy(update={'operator': '='})]})
        with patch('config.WORKSPACE_DIR', self.db_path.parent), patch('config.NEW_FLOW', True):
            model = ScriptedModel([IntentResult(intent='data_question'), Interpretation(reader='A', spec=other), Interpretation(reader='B', spec=spec)])
            out = build_graph(InMemorySaver(), model).invoke(new_turn_state(request, 'campus'), thread_config('catalog-year'))
        self.assertEqual(out['status'], 'done', out.get('last_error'))
        self.assertEqual(out['results']['rows'], [[2]])
        self.assertEqual(out['results']['columns'], ['count_distinct_visitor_id'])
        self.assertEqual(out['plan'][0]['predicates'][0]['operator'], 'like')

    def test_limit_one_only_disappears_for_scalar_aggregates(self):
        request = 'What was the total booked time?'
        total = TaskSpec(restated_request=request, entity='bookings', tables_needed=['bookings'],
                         measures=[Measure(name='booked_time', aggregate='SUM', column=ColumnRef(table='bookings', column='minutes'))])

        def reconcile(spec):
            return reconcile_node({'user_request': request, 'live_schema': self.schema,
                                   'interp_a': spec.model_copy(update={'limit': 1}).model_dump(), 'interp_b': spec.model_dump()})

        self.assertIn('spec', reconcile(total))
        self.assertIsNone(reconcile(total)['spec']['limit'])
        grouped = total.model_copy(update={'group_by': [ColumnRef(table='bookings', column='lab_id')]})
        self.assertTrue(reconcile(grouped).get('questions'))
        listed = total.model_copy(update={'measures': [total.measures[0].model_copy(update={'aggregate': 'NONE'})]})
        self.assertTrue(reconcile(listed).get('questions'))

    def test_explicit_fact_count_ranks_entities_with_duplicate_names_and_nullable_observers(self):
        _, spec, _ = self.station_ranking()
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute("UPDATE stations SET name = 'Twin' WHERE id IN (1, 2)")
            conn.execute('ALTER TABLE readings ADD COLUMN observer_id INT')
        request = 'Show the top 2 stations by number of high-temperature readings (temperature >= 9).'
        spec = spec.model_copy(update={'restated_request': request, 'having': [], 'limit': 2,
            'measures': [Measure(name='reading_count', aggregate='COUNT', column=ColumnRef(table='readings', column='*'))],
            'order_by': ['reading_count DESC'], 'filters': [Filter(column=ColumnRef(table='readings', column='temperature'),
                                                                  operator='>=', value='9', origin='user_words')]})
        other = spec.model_copy(update={'entity': 'readings', 'group_by': [spec.group_by[1]], 'measures': [Measure(
            name='reading_count', aggregate='COUNT', column=ColumnRef(table='readings', column='observer_id'))]})
        with patch('config.WORKSPACE_DIR', self.db_path.parent), patch('config.NEW_FLOW', True):
            model = ScriptedModel([IntentResult(intent='data_question'), Interpretation(reader='A', spec=other),
                                   Interpretation(reader='B', spec=spec)])
            out = build_graph(InMemorySaver(), model).invoke(new_turn_state(request, 'campus'), thread_config('row-rank'))
            self.assertEqual(out['status'], 'done', out.get('questions') or out.get('last_error'))
            self.assertEqual(out['results']['rows'], [[3, 'West', 3], [1, 'Twin', 1]])
            state = {'interp_a': other.model_dump(), 'interp_b': spec.model_dump(), 'target_db': 'campus',
                     'schema': auto_prepare(self.db_path)['schema']}
            for metric in ('known observers', 'distinct observers', 'readings with non-null observer_id'):
                result = reconcile_node({**state, 'user_request': f'Top 2 stations by number of {metric}.'})
                self.assertEqual(result.get('decision_verdict'), 'clarify', metric)

    def test_membership_uses_the_catalog_field_without_multiplying_observations(self):
        _, spec, _ = self.station_ranking()
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.executescript('''ALTER TABLE stations ADD COLUMN codes TEXT;
                CREATE TABLE labels(station_id INTEGER REFERENCES stations(id), token TEXT);
                UPDATE stations SET codes = CASE WHEN id = 1 THEN 'FAIR' ELSE 'AIR|SOIL' END;
                INSERT INTO labels VALUES(1, 'FAIR'), (2, 'AIR'), (2, 'AIR'), (3, 'AIR'), (3, 'SOIL');''')
        glossary = {'database': 'campus', 'term': 'sampling category',
                    'membership': {'member': 'labels.token', 'packed': 'stations.codes'}}
        request = 'Among AIR stations with at least 2 readings, which has the highest average temperature?'
        options = ["stations.codes contains 'AIR' (string match with LIKE)", "labels.token = 'AIR' (exact match)"]
        member = Filter(column=ColumnRef(table='labels', column='token'), operator='=', value='AIR', origin='user_words')
        spec = spec.model_copy(update={'restated_request': request, 'tables_needed': [*spec.tables_needed, 'labels'], 'filters': [member]})
        unsure = spec.model_copy(update={'confidence': 'medium', 'unknowns': [Unknown(term='AIR', options=options)],
                                         'group_by': spec.group_by[:1], 'inclusion_policy': 'include_unmatched'})
        with patch('config.WORKSPACE_DIR', self.db_path.parent), patch('config.NEW_FLOW', True):
            catalog = self.db_path.parent / 'trusted_metrics.json'
            catalog.write_text(json.dumps([glossary]), encoding='utf8')
            model = ScriptedModel([IntentResult(intent='data_question'), Interpretation(reader='A', spec=unsure),
                                   Interpretation(reader='B', spec=spec)])
            result = build_graph(InMemorySaver(), model).invoke(new_turn_state(request, 'campus'), thread_config('membership'))
            self.assertEqual(result['status'], 'done', result.get('questions') or result.get('last_error'))
            self.assertEqual(result['results']['rows'], [[3, 'West', 9.0]])
            schema = auto_prepare(self.db_path)['schema']
            state = {'interp_a': unsure.model_dump(), 'interp_b': spec.model_dump(), 'user_request': request,
                     'target_db': 'campus', 'schema': schema}
            incomplete = spec.model_copy(update={
                'restated_request': "Find the highest average for stations with sampling category 'AIR'.",
                'filters': [member.model_copy(update={'value': '', 'evidence_type': 'catalog_definition'})],
            })
            recovered = reconcile_node({**state, 'interp_a': incomplete.model_dump(), 'interp_b': None})
            self.assertEqual(recovered['plan'][0]['predicates'][0]['value'], 'AIR')
            self.assertIn('verified_read_sql', recovered['plan'][0])
            unsupported = reconcile_node({**state, 'interp_a': incomplete.model_dump(), 'interp_b': None,
                                          'user_request': request.replace('AIR stations', 'AIR or SOIL stations')})
            self.assertNotIn('plan', unsupported)
            omitted = spec.model_copy(update={'restated_request': 'Find the single best station in the AIR sampling category.',
                                              'filters': [member.model_copy(update={'value': '', 'evidence_type': 'schema_fact'})]})
            result = reconcile_node({**state, 'interp_a': omitted.model_dump(), 'interp_b': spec.model_dump()})
            self.assertEqual(result['plan'][0]['predicates'][0]['value'], 'AIR', result)
            different = spec.model_copy(update={'filters': [member.model_copy(update={'value': 'SOIL'})]})
            extra = unsure.model_copy(update={'unknowns': [Unknown(term='AIR', options=[*options, "labels.token = 'SOIL'"])]})
            for change in ({'interp_b': different.model_dump()}, {'interp_a': extra.model_dump()}, {'target_db': 'unrelated'}):
                self.assertEqual(reconcile_node({**state, **change}).get('decision_verdict'), 'clarify')

    def test_catalog_metric_with_two_definitions_or_no_fact_path_does_not_resolve_reader_disagreement(self):
        _, spec, _ = self.station_ranking()
        schema = auto_prepare(self.db_path)['schema']
        request = 'Top 2 stations by recorded heat.'
        base = {**spec.model_dump(), 'restated_request': request, 'having': [], 'limit': 2}
        second = {**base, 'measures': [{**base['measures'][0], 'aggregate': 'SUM'}]}
        metric = {'database': 'campus', 'term': 'recorded heat', 'formula': 'SUM(readings.temperature)'}
        state = {'interp_a': base, 'interp_b': second, 'schema': schema, 'target_db': 'campus', 'user_request': request}
        with patch('config.WORKSPACE_DIR', self.db_path.parent), patch('config.NEW_FLOW', True):
            catalog = self.db_path.parent / 'trusted_metrics.json'
            catalog.write_text(json.dumps([metric, {**metric, 'formula': 'AVG(readings.temperature)'}]), encoding='utf8')
            self.assertEqual(reconcile_node(state).get('decision_verdict'), 'clarify')
            catalog.write_text(json.dumps([metric]), encoding='utf8')
            schema['readings'] = {**schema['readings'], 'foreign_keys': []}
            self.assertEqual(reconcile_node(state).get('decision_verdict'), 'clarify')
            schema['readings']['foreign_keys'] = [
                {'id': i, 'from': col, 'table': 'stations', 'to': 'id'}
                for i, col in enumerate(('station_id', 'other_station_id'))]
            schema['readings']['columns'] = [*schema['readings']['columns'], {'name': 'other_station_id', 'type': 'INT'}]
            self.assertEqual(reconcile_node(state).get('decision_verdict'), 'clarify')

    def test_catalog_product_resolves_a_named_money_metric_only(self):
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.executescript('''CREATE TABLE patrons(patron_id INTEGER PRIMARY KEY, name TEXT);
                CREATE TABLE rates(rate_id INTEGER PRIMARY KEY, price REAL);
                CREATE TABLE visits(patron_ref INT REFERENCES patrons(patron_id), rate_ref INT REFERENCES rates(rate_id), units INT);''')
        request = 'Which patron spent the most money? Include their name and amount spent.'
        measure = {'name': 'cost', 'aggregate': 'SUM', 'column': {'table': 'visits', 'column': 'units'}}
        key, label = [{'table': 'patrons', 'column': c} for c in ('patron_id', 'name')]
        common = {'restated_request': request, 'entity': 'patrons', 'order_by': ['cost DESC'],
                  'tables_needed': ['patrons', 'rates', 'visits']}
        simple = TaskSpec.model_validate({**common, 'measures': [measure], 'group_by': [label], 'unknowns': [
            {'term': 'spent the most money', 'options': ['amount (SUM(visits.units * rates.price))', 'units (SUM(visits.units))']},
        ]}).model_dump()
        product = TaskSpec.model_validate({**common, 'group_by': [key, label], 'limit': 1,
                                          'measures': [{**measure, 'column': None, 'formula': 'rates.price * visits.units'}],
                                          'order_by': ['cost DESC', 'patrons.name ASC']}).model_dump()
        catalog = {'database': 'campus', 'term': 'amount spent', 'aliases': ['spent the most money'],
                   'formula': 'SUM(visits.units * rates.price)', 'amount_product': [['visits', 'units'], ['rates', 'price']]}
        (self.db_path.parent / 'trusted_metrics.json').write_text(json.dumps([catalog]), encoding='utf8')
        state = {'live_schema': auto_prepare(self.db_path)['schema'], 'intent': 'data_question', 'backend': 'sqlite',
                 'user_request': request, 'target_db': 'campus', 'interp_a': simple, 'interp_b': product}
        with patch('config.WORKSPACE_DIR', self.db_path.parent):
            result = reconcile_node(state)
            self.assertEqual(result.get('spec', {}).get('measures'), product['measures'], result)
            for overrides in ({'target_db': 'different'}, {'user_request': request + ' This time use units instead.'},
                              {'interp_a': {**simple, 'filters': [Filter(column=ColumnRef(table='visits', column='units'),
                                                                        operator='>', value='1', origin='user_words').model_dump()]}}):
                self.assertEqual(reconcile_node({**state, **overrides}).get('decision_verdict'), 'clarify')

    def test_matched_child_group_uses_a_verified_parent_key_on_an_import(self):
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.executescript('''CREATE TABLE gauges(gauge_id INTEGER UNIQUE, name TEXT);
                CREATE TABLE samples(gauge_id INTEGER, pressure REAL);
                INSERT INTO gauges VALUES(8,'Twin'), (9,'Twin');
                INSERT INTO samples VALUES(8,4), (8,NULL), (9,7), (9,9), (NULL,99), (NULL,99);''')
        request = 'Which gauge with at least 2 samples has the highest average pressure?'
        spec = TaskSpec(restated_request=request, entity='gauges', confidence='high', limit=1,
                        tables_needed=['samples', 'gauges'], order_by=['mean_pressure DESC'],
                        measures=[Measure(name='mean_pressure', aggregate='AVG', column=ColumnRef(table='samples', column='pressure'))],
                        group_by=[ColumnRef(table='gauges', column=c) for c in ('gauge_id', 'name')])
        child = spec.model_copy(update={'entity': 'samples', 'group_by': [ColumnRef(table='samples', column='gauge_id')]})
        with patch('config.WORKSPACE_DIR', self.db_path.parent), patch('config.NEW_FLOW', True):
            model = ScriptedModel([IntentResult(intent='data_question'), Interpretation(reader='A', spec=child),
                                   Interpretation(reader='B', spec=spec)])
            out = build_graph(InMemorySaver(), model).invoke(new_turn_state(request, 'campus'), thread_config('import-key'))
            self.assertEqual(out['status'], 'done', out.get('questions') or out.get('last_error'))
            self.assertEqual(out['results']['rows'], [[9, 'Twin', 8.0]])

    def test_partial_composite_keys_and_unmatched_populations_are_not_equivalent_groups(self):
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.executescript('''CREATE TABLE probes(site INT NOT NULL, slot INT NOT NULL, PRIMARY KEY(site,slot));
                CREATE TABLE samples(site INT, slot INT, reading REAL, FOREIGN KEY(site,slot) REFERENCES probes);''')
        schema = auto_prepare(self.db_path)['schema']
        request = 'Which probe with at least 2 samples has the highest average reading?'
        parent = {'restated_request': request, 'entity': 'probes', 'limit': 1, 'tables_needed': ['probes', 'samples'],
                  'measures': [{'aggregate': 'AVG', 'name': 'mean', 'column': {'table': 'samples', 'column': 'reading'}}],
                  'group_by': [{'table': 'probes', 'column': c} for c in ('site', 'slot')]}
        child = {**parent, 'entity': 'samples', 'group_by': [{'table': 'samples', 'column': c} for c in ('site', 'slot')]}
        state = {'user_request': request, 'schema': schema}
        self.assertIsNotNone(reconcile_node({**state, 'interp_a': child, 'interp_b': parent}).get('spec'))
        for a, b in (({**child, 'group_by': child['group_by'][:1]}, {**parent, 'group_by': parent['group_by'][:1]}),
                     ({**child, 'inclusion_policy': 'include_unmatched'}, {**parent, 'inclusion_policy': 'include_unmatched'})):
            result = reconcile_node({**state, 'user_request': 'Rank all probes, including those with no samples.',
                                     'interp_a': a, 'interp_b': b})
            self.assertEqual(result.get('decision_verdict'), 'clarify')

    def test_end_to_end_graph_skips_planner_llm_call_on_high_confidence_spec(self):
        import config

        ws_tmp = Path(self.tmp.name) / "ws"
        ws_tmp.mkdir(parents=True, exist_ok=True)
        db_name = "spec_bridge_test"
        with patch.object(config, "WORKSPACE_DIR", ws_tmp), patch.object(config, "NEW_FLOW", True):
            target_path = database_path(db_name)
            target_path.write_bytes(self.db_path.read_bytes())
            spec_obj = TaskSpec(
                restated_request="Total booked minutes per South campus lab",
                entity="labs",
                measures=[Measure(name="total_minutes", aggregate="SUM", column=ColumnRef(table="bookings", column="minutes"))],
                filters=[Filter(column=ColumnRef(table="labs", column="campus"), operator="=", value="South", origin="user_words")],
                group_by=[ColumnRef(table="labs", column="name")],
                order_by=["labs.name ASC"],
                inclusion_policy="include_unmatched",
                tie_policy="exact_limit",
                tables_needed=["labs", "bookings"],
                confidence="high",
            )
            # Notice NO PlanResult is queued -- planner LLM is completely bypassed!
            model = ScriptedModel([
                IntentResult(intent="data_question"),
                Interpretation(reader="A", spec=spec_obj),
                Interpretation(reader="B", spec=spec_obj),
                SqlResult(statements=[
                    "SELECT labs.name, COALESCE(SUM(bookings.minutes), 0) AS total_minutes "
                    "FROM labs LEFT JOIN bookings ON bookings.lab_id = labs.lab_id "
                    "WHERE labs.campus = 'South' GROUP BY labs.name ORDER BY labs.name ASC"
                ]),
                ResponseResult(message="Orchid had 60 booked minutes and Maple had 0 booked minutes."),
            ])
            graph = build_graph(InMemorySaver(), llm=model)
            cfg = thread_config("spec-bridge-e2e")
            initial = new_turn_state(
                user_request="Show total booked minutes per South campus lab including labs with zero bookings",
                active_db=db_name,
                backend="sqlite",
            )
            result = graph.invoke(initial, cfg)
            self.assertEqual(result["status"], "done", result.get("last_error"))
            self.assertEqual(result["plan"][0]["step_source"], "spec_bridge")
            self.assertEqual(result["results"]["rows"], [["Maple", 0], ["Orchid", 60]])
            called_schemas = [c[0].__name__ for c in model.calls]
            self.assertNotIn("PlanResult", called_schemas)

    def test_plan_tie_policy_governs_implicit_limit(self):
        # Agreed all-ties plan: no implicit LIMIT 1, tie-cutting forms reject;
        # explicit caps and legacy steps keep prior behaviour; eligibility
        # ("exactly one rating") never becomes an output cap.
        from sqlglot import parse_one
        from sqlglot.optimizer.scope import traverse_scope

        from agent.sql_constraints import check_read_requirements

        schema = {
            "movies": {"kind": "table",
                       "columns": [{"name": "movieId", "type": "INTEGER", "pk": 1}, {"name": "title", "type": "TEXT"}],
                       "foreign_keys": []},
            "ratings": {"kind": "table",
                        "columns": [{"name": "movieId", "type": "INTEGER"}, {"name": "userId", "type": "INTEGER"},
                                    {"name": "rating", "type": "REAL"}],
                        "foreign_keys": [{"table": "movies", "from": "movieId", "to": "movieId"}]},
        }
        base_step = {
            "metric_relationships": [{"entity_table": "movies", "entity_column": "movieId",
                                      "fact_table": "ratings", "fact_column": "movieId", "source": "verified_key"}],
            "aggregates": [{"function": "AVG", "table": "ratings", "column": "rating"}],
            "group_by": [{"table": "movies", "column": "movieId"}, {"table": "movies", "column": "title"}],
            "having": [{"aggregate": "COUNT", "column": {"table": "ratings", "column": "*"},
                        "operator": ">=", "threshold": 2}],
            "order_by": [{"function": "AVG", "table": "ratings", "column": "rating", "direction": "DESC"}],
        }
        question = "Among movies with at least 2 ratings, which has the highest average rating?"
        join = " FROM movies m JOIN ratings r ON m.movieId = r.movieId "
        base = ("SELECT m.movieId, m.title, AVG(r.rating) AS score" + join +
                "GROUP BY m.movieId, m.title HAVING COUNT(*) >= 2")
        dense = ("WITH scores AS (" + base + "), ranked AS (SELECT movieId, title, score, "
                 "DENSE_RANK() OVER (ORDER BY score DESC) AS rk FROM scores) "
                 "SELECT movieId, title, score FROM ranked WHERE rk = 1 ORDER BY score DESC, movieId ASC")
        limit_1 = base + " ORDER BY score DESC, movieId ASC LIMIT 1"

        def admitted(step, sql, request=question):
            scopes = traverse_scope(parse_one(sql, read="sqlite"))
            return check_read_requirements(scopes, schema, {"plan": [step], "user_request": request},
                                           step, "movies", {"movies", "movie"}) is None

        all_ties = {**base_step, "tie_policy": "all_ties", "limit": None}
        exact = {**base_step, "tie_policy": "exact_limit", "limit": 1}
        self.assertTrue(admitted(all_ties, dense))
        self.assertFalse(admitted(all_ties, limit_1))
        self.assertFalse(admitted(all_ties, dense.replace(" HAVING COUNT(*) >= 2", "")))
        self.assertTrue(admitted(all_ties, dense, question + " Include all ties."))
        self.assertTrue(admitted(exact, limit_1))
        self.assertFalse(admitted(exact, dense))
        self.assertFalse(admitted(dict(base_step), dense))
        self.assertTrue(admitted(dict(base_step), limit_1))
        # Eligibility cardinality is not an output cap under an all-ties plan.
        self.assertTrue(admitted(all_ties, dense,
                                  "Among movies with exactly one rating, which has the highest average rating?"))
        # Output-directed exact-one wording is an explicit cap and wins.
        self.assertFalse(admitted(all_ties, dense, question + " Return exactly one row."))
        self.assertTrue(admitted(all_ties, limit_1, question + " Return exactly one row."))

    def test_spec_bridge_carries_agreed_tie_policy_onto_step(self):
        from agent.spec_bridge import spec_to_step

        schema = {
            "movies": {"kind": "table",
                       "columns": [{"name": "movieId", "type": "INTEGER", "pk": 1}, {"name": "title", "type": "TEXT"}],
                       "foreign_keys": []},
            "ratings": {"kind": "table",
                        "columns": [{"name": "movieId", "type": "INTEGER"}, {"name": "userId", "type": "INTEGER"},
                                    {"name": "rating", "type": "REAL"}],
                        "foreign_keys": [{"table": "movies", "from": "movieId", "to": "movieId"}]},
        }
        request = "Among movies with at least 2 ratings, which has the highest average rating?"
        state = {"intent": "data_question", "user_request": request, "live_schema": schema,
                 "target_db": None, "backend": "sqlite"}
        for policy, expected_limit in (("all_ties", None), ("exact_limit", 1)):
            spec = TaskSpec(
                restated_request=request, entity="movies", tables_needed=["movies", "ratings"],
                measures=[Measure(name="average_rating", aggregate="AVG",
                                  column=ColumnRef(table="ratings", column="rating"))],
                group_by=[ColumnRef(table="movies", column="movieId"),
                          ColumnRef(table="movies", column="title")],
                having=[{"aggregate": "COUNT", "column": {"table": "ratings", "column": "*"},
                         "operator": ">=", "threshold": 2}],
                order_by=["average_rating DESC", "movies.movieId ASC"], limit=1,
                tie_policy=policy, confidence="high").model_dump()
            with patch("config.NEW_FLOW", True):
                step = spec_to_step(spec, schema, state)
            self.assertIsNotNone(step)
            self.assertEqual(step["tie_policy"], policy)
            self.assertEqual(step["limit"], expected_limit)

    def test_multiword_measure_alias_restores_ranking_key(self):
        # T4 alias fallback: a multi-word measure alias in order_by cannot match
        # the single-token order regex; exact alias match restores the metric key.
        schema = {
            "customer": {"kind": "table",
                         "columns": [{"name": "c_custkey", "type": "INTEGER", "pk": 1}, {"name": "c_name", "type": "TEXT"}],
                         "foreign_keys": []},
            "orders": {"kind": "table",
                       "columns": [{"name": "o_custkey", "type": "INTEGER"}, {"name": "o_totalprice", "type": "REAL"}],
                       "foreign_keys": [{"table": "customer", "from": "o_custkey", "to": "c_custkey"}]},
        }
        request = "Who are the top 3 customers by total order value? Show customer name and total."

        def compile_step(order_by):
            spec = TaskSpec(
                restated_request=request, entity="customer", tables_needed=["customer", "orders"],
                measures=[Measure(name="total order value", aggregate="SUM",
                                  column=ColumnRef(table="orders", column="o_totalprice"))],
                group_by=[ColumnRef(table="customer", column="c_custkey"),
                          ColumnRef(table="customer", column="c_name")],
                order_by=order_by, limit=3, confidence="high").model_dump()
            state = {"intent": "data_question", "user_request": request, "live_schema": schema,
                     "target_db": None, "backend": "sqlite"}
            with patch("config.NEW_FLOW", True):
                return spec_to_step(spec, schema, state)

        step = compile_step(["total order value desc"])
        self.assertIsNotNone(step)
        self.assertEqual(step["order_by"][0]["table"], "orders")
        self.assertEqual(step["order_by"][0]["column"], "o_totalprice")
        self.assertEqual(step["order_by"][0]["direction"], "DESC")
        # Unknown multi-word text still drops (notes only), never invents a key.
        step = compile_step(["some unknown words desc"])
        self.assertIsNotNone(step)
        self.assertFalse(any(k.get("column") == "o_totalprice" for k in step["order_by"]))

    def test_sibling_totals_compile_and_flat_draft_rejected(self):
        # Candidate-21 C1: declared both-children measures compile to
        # per-branch pre-aggregates (zero parents retained, filter inside its
        # branch); the flat fanout draft is still rejected by evidence.
        import sqlite3

        import sqlglot

        from agent.evidence import verify_sql_evidence
        from agent.spec_bridge import bridge_spec_to_plan
        from db.inspector import schema_from_connection

        def fixture():
            conn = sqlite3.connect(':memory:')
            self.addCleanup(conn.close)
            conn.executescript("""
                CREATE TABLE jobs (job_id INTEGER PRIMARY KEY);
                CREATE TABLE visits (job_id INTEGER NOT NULL REFERENCES jobs(job_id));
                CREATE TABLE charges (job_id INTEGER NOT NULL REFERENCES jobs(job_id),
                                      cents INTEGER NOT NULL, status TEXT NOT NULL);
                INSERT INTO jobs VALUES (1),(2),(3),(4);
                INSERT INTO visits VALUES (1),(1),(2);
                INSERT INTO charges VALUES (1,7,'paid'),(1,7,'paid'),(1,9,'due'),(2,6,'due'),(3,8,'paid');
            """)
            schema = schema_from_connection(conn)
            question = ("For every job, including those with zero visits, show only job_id, the number "
                        "of visits, and the total cents of charges with status = 'paid'. "
                        "Use zero if there are no qualifying charges. Sort by job_id ascending.")
            spec = TaskSpec(
                restated_request=question, entity='jobs', tables_needed=['jobs', 'visits', 'charges'],
                confidence='high', inclusion_policy='include_unmatched',
                group_by=[dict(table='jobs', column='job_id')], order_by=['job_id ASC'],
                measures=[dict(name='visits_count', aggregate='COUNT', column=dict(table='visits', column='job_id')),
                          dict(name='total', aggregate='SUM', column=dict(table='charges', column='cents'))],
                filters=[dict(column=dict(table='charges', column='status'), operator='=', value='paid',
                              origin='user_words')],
            ).model_dump()
            return conn, schema, question, spec

        def compile_sql(conn, schema, question, spec):
            state = dict(intent='data_question', backend='sqlite', live_schema=schema,
                         user_request=question, spec=spec, step_index=0)
            with patch('config.NEW_FLOW', True):
                result = bridge_spec_to_plan(spec, state) or {}
            state.update(result)
            return state, (result.get('plan') or [{}])[0].get('verified_read_sql')

        conn, schema, question, spec = fixture()
        state, sql = compile_sql(conn, schema, question, spec)
        self.assertIsNotNone(sql)
        self.assertEqual(conn.execute(sql).fetchall(), [(1, 2, 14), (2, 1, 0), (3, 0, 8), (4, 0, 0)])
        ok, reason = verify_sql_evidence([sqlglot.parse_one(sql, read='sqlite')], schema, state)
        self.assertTrue(ok, reason)
        flat = """SELECT j.job_id, COUNT(v.job_id), COALESCE(SUM(c.cents),0) FROM jobs j
                  LEFT JOIN visits v ON j.job_id=v.job_id
                  LEFT JOIN charges c ON j.job_id=c.job_id AND c.status='paid'
                  GROUP BY j.job_id ORDER BY j.job_id"""
        self.assertEqual(conn.execute(flat).fetchone(), (1, 4, 28))
        ok, reason = verify_sql_evidence([sqlglot.parse_one(flat, read='sqlite')], schema, state)
        self.assertFalse(ok)
        self.assertIn('fanout', reason.lower())

        def declines(mutator):
            conn2, schema2, question2, spec2 = fixture()
            mutator(conn2, schema2, question2, spec2)
            q2 = question2
            if 'unstated' in mutator.__name__:
                q2 = q2.replace('number of visits', 'number of guests')
            if 'escaped' in mutator.__name__:
                q2 = q2.replace("'paid'", "'paid''back'")
            if 'no_zero' in mutator.__name__:
                q2 = q2.split('Use zero')[0]
            _, compiled = compile_sql(conn2, schema2, q2, spec2)
            self.assertIsNone(compiled, mutator.__name__)

        def unstated(conn, schema, q, spec):
            pass

        def escaped(conn, schema, q, spec):
            pass

        def composite(conn, schema, q, spec):
            schema['jobs']['columns'].append(dict(name='tenant', pk=2, type='INTEGER'))

        def no_zero(conn, schema, q, spec):
            pass

        def unproved(conn, schema, q, spec):
            spec['filters'][0]['origin'] = 'default'

        def nullable(conn, schema, q, spec):
            schema['charges']['columns'][1]['not_null'] = False

        def mixed_affinity(conn, schema, q, spec):
            schema['visits']['columns'][0]['type'] = 'TEXT'

        def distinct_count(conn, schema, q, spec):
            spec['measures'][0]['aggregate'] = 'COUNT_DISTINCT'

        def rank_limit(conn, schema, q, spec):
            spec['limit'] = 2

        def having_sum(conn, schema, q, spec):
            spec['limit'] = None
            spec['having'] = [dict(aggregate='SUM', column=dict(table='charges', column='cents'),
                                   operator='>', threshold=10)]

        for mutator in (unstated, escaped, composite, no_zero, unproved, nullable,
                        mixed_affinity, distinct_count, rank_limit, having_sum):
            with self.subTest(mutator=mutator.__name__):
                declines(mutator)

    def test_bridge_if_verified_planner_owned_specs_stay_with_planner(self):
        # M1: requires_planning no longer hard-rejects bridging, but a
        # planner-owned spec without deterministic verified SQL must not bridge.
        from agent.spec_bridge import bridge_spec_to_plan

        schema = {
            "movies": {"kind": "table",
                       "columns": [{"name": "movieId", "type": "INTEGER", "pk": 1}, {"name": "title", "type": "TEXT"}],
                       "foreign_keys": []},
            "ratings": {"kind": "table",
                        "columns": [{"name": "movieId", "type": "INTEGER"}, {"name": "userId", "type": "INTEGER"},
                                    {"name": "rating", "type": "REAL"}],
                        "foreign_keys": [{"table": "movies", "from": "movieId", "to": "movieId"}]},
            "customers": {"kind": "table",
                          "columns": [{"name": "id", "type": "INTEGER", "pk": 1}, {"name": "name", "type": "TEXT"}],
                          "foreign_keys": []},
            "orders": {"kind": "table",
                       "columns": [{"name": "id", "type": "INTEGER", "pk": 1}, {"name": "customer_id", "type": "INTEGER"},
                                   {"name": "quantity", "type": "INTEGER"}],
                       "foreign_keys": [{"table": "customers", "from": "customer_id", "to": "id"}]},
            "products": {"kind": "table",
                         "columns": [{"name": "id", "type": "INTEGER", "pk": 1}, {"name": "price", "type": "REAL"}],
                         "foreign_keys": []},
        }
        request = "Which single movie has the highest average rating among movies with at least 200 ratings?"

        def ranked_spec(**overrides):
            spec = {"restated_request": request, "entity": "movies", "tables_needed": ["movies", "ratings"],
                    "measures": [{"name": "average_rating", "aggregate": "AVG",
                                  "column": {"table": "ratings", "column": "rating"}}],
                    "filters": [], "group_by": [{"table": "movies", "column": "movieId"},
                                                {"table": "movies", "column": "title"}],
                    "having": [{"column": {"table": "ratings", "column": "*"}, "aggregate": "COUNT",
                                "operator": ">=", "threshold": 200}],
                    "time_range": None, "order_by": ["average_rating DESC", "movies.movieId ASC"],
                    "limit": 1, "inclusion_policy": "matched_only", "tie_policy": "exact_limit",
                    "assumptions": [], "unknowns": [], "missing_facts": [],
                    "requires_planning": True, "confidence": "high"}
            return {**spec, **overrides}

        def bridge(spec, schema_=schema, text=request):
            state = {"intent": "data_question", "user_request": text, "live_schema": schema_,
                     "target_db": None, "backend": "sqlite", "status": "running"}
            with patch("config.NEW_FLOW", True):
                return bridge_spec_to_plan(spec, state)

        # Verified ranking compiles even though the spec asks for planning.
        plan = bridge(ranked_spec())
        self.assertIsNotNone(plan)
        self.assertTrue(plan["plan"][0].get("verified_read_sql"))
        # Missing facts still hard-reject bridging.
        self.assertIsNone(bridge(ranked_spec(missing_facts=["unavailable fact"])))
        # Planner-owned product spec without deterministic verified SQL: no bridge.
        product_spec = {"restated_request": "Which customer spent the most in total?",
                        "entity": "customers", "tables_needed": ["customers", "orders", "products"],
                        "measures": [{"name": "total_spent", "aggregate": "SUM",
                                      "column": {"table": "orders", "column": "quantity"},
                                      "formula": "SUM(orders.quantity * products.price)"}],
                        "filters": [], "group_by": [{"table": "customers", "column": "id"},
                                                    {"table": "customers", "column": "name"}],
                        "having": [], "time_range": None, "order_by": ["total_spent DESC"], "limit": 1,
                        "inclusion_policy": "matched_only", "tie_policy": "exact_limit",
                        "assumptions": [], "unknowns": [], "missing_facts": [],
                        "requires_planning": True, "confidence": "high"}
        self.assertIsNone(bridge(product_spec, text="Which customer spent the most in total?"))
        # Unsupported aggregate never gains verified SQL through the bridge.
        median = ranked_spec(measures=[{"name": "median_rating", "aggregate": "MEDIAN",
                                         "column": {"table": "ratings", "column": "rating"}}],
                             order_by=["median_rating DESC", "movies.movieId ASC"], requires_planning=False)
        bridged = bridge(median)
        self.assertTrue(bridged is None or not bridged["plan"][0].get("verified_read_sql"))


def _carrier_fixture(tmp_path):
    db_path = Path(tmp_path) / "carriers.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        "CREATE TABLE labs (lab_id INTEGER PRIMARY KEY, name TEXT, campus TEXT);"
        "CREATE TABLE bookings (booking_id INTEGER PRIMARY KEY,"
        " lab_id INTEGER NOT NULL REFERENCES labs(lab_id), minutes INTEGER, booked_at TEXT);"
        "INSERT INTO labs VALUES (1, 'Alpha', 'North'), (2, 'Beta', 'South'), (3, 'Gamma', 'North');"
        "INSERT INTO bookings VALUES (1,1,30,'2026-03-01'),(2,1,20,'2026-03-02'),"
        "(3,2,10,'2026-03-01'),(4,2,10,'2026-03-03'),(5,2,5,'2026-03-04'),(6,3,40,'2026-03-05');"
    )
    conn.commit()
    conn.close()
    return db_path, auto_prepare(db_path, max_seconds=2.0)["schema"]


def _carrier_grouped_spec(**extra):
    spec = TaskSpec(
        restated_request="Total booked minutes per lab, skipping the first rows",
        entity="labs",
        measures=[Measure(name="total", aggregate="SUM", column=ColumnRef(table="bookings", column="minutes"))],
        group_by=[ColumnRef(table="labs", column="name")],
        order_by=["labs.name ASC"],
        tables_needed=["labs", "bookings"],
        confidence="high",
        **extra,
    )
    return spec.model_dump()


def test_carrier_offset_explicit_zero_and_absent(tmp_path):
    # Candidate-22 carriers: offset/distinct default inert; explicit 0 kept.
    import pytest
    from pydantic import ValidationError

    _, schema = _carrier_fixture(tmp_path)
    state = {"intent": "data_question", "user_request": "Total minutes per lab name", "live_schema": schema}
    with patch("config.NEW_FLOW", True):
        step = spec_to_step(_carrier_grouped_spec(offset=2), schema, state)
        assert step is not None and step["offset"] == 2
        assert step["result_distinct"] is None
        assert "OFFSET 2" in step["description"]
        assert spec_to_step(_carrier_grouped_spec(offset=0), schema, state)["offset"] == 0
        legacy = _carrier_grouped_spec()
        legacy.pop("offset")
        legacy.pop("result_distinct")
        step_legacy = spec_to_step(legacy, schema, state)
        assert step_legacy["offset"] is None and step_legacy["result_distinct"] is None
    assert TaskSpec(restated_request="x", entity="labs").offset is None
    with pytest.raises(ValidationError):
        TaskSpec(restated_request="x", entity="labs", offset=-1)
    with pytest.raises(ValidationError):
        TaskSpec(restated_request="x", entity="labs", result_distinct="bogus")


def test_carrier_distinct_spec_emits_select_distinct_and_dedups(tmp_path):
    db_path, schema = _carrier_fixture(tmp_path)
    spec = TaskSpec(
        restated_request="List distinct lab ids from bookings",
        entity="bookings",
        measures=[Measure(name="lab", aggregate="NONE", column=ColumnRef(table="bookings", column="lab_id"))],
        order_by=["bookings.lab_id ASC"],
        tables_needed=["bookings"],
        result_distinct="distinct",
        confidence="high",
    ).model_dump()
    state = {"intent": "data_question", "user_request": "List distinct lab ids from bookings",
             "live_schema": schema, "target_db": "carriers_demo"}
    with patch("config.NEW_FLOW", True):
        plan = bridge_spec_to_plan(spec, state)
    assert plan is not None
    step = plan["plan"][0]
    assert step["result_distinct"] == "distinct"
    sql = step.get("verified_read_sql") or ""
    assert "SELECT DISTINCT" in sql
    conn = sqlite3.connect(db_path)
    try:
        deduped = [r[0] for r in conn.execute(sql)]
        plain = [r[0] for r in conn.execute("SELECT lab_id FROM bookings ORDER BY lab_id")]
    finally:
        conn.close()
    assert deduped == [1, 2, 3]
    assert plain == [1, 1, 2, 2, 2, 3]
    with patch("config.NEW_FLOW", True):
        plain_plan = bridge_spec_to_plan({**spec, "result_distinct": None}, state)
    assert plain_plan is not None
    assert plain_plan["plan"][0]["result_distinct"] is None
    assert "SELECT DISTINCT" not in (plain_plan["plan"][0].get("verified_read_sql") or "")


def test_carrier_checker_respects_result_mode(tmp_path):
    from sqlglot import parse_one
    from sqlglot.optimizer.scope import traverse_scope

    from agent.sql_constraints import check_read_requirements

    _, schema = _carrier_fixture(tmp_path)

    def distinct_check(sql, step):
        state = {"plan": [step], "user_request": "List lab identifiers from bookings.",
                 "backend": "sqlite", "clarifications": [], "target_db": "carriers_demo"}
        return check_read_requirements(traverse_scope(parse_one(sql, read="sqlite")),
                                       schema, state, step, step["target_entity"],
                                       {step["target_entity"]})

    base_step = {"kind": "sql", "target_entity": "bookings", "predicates": [], "aggregates": [],
                 "group_by": [], "having": [], "order_by": [], "limit": None, "offset": None}
    distinct_step = {**base_step, "result_distinct": "distinct"}
    error = distinct_check("SELECT lab_id FROM bookings", distinct_step)
    assert error is not None and "SELECT DISTINCT" in error
    assert distinct_check("SELECT DISTINCT lab_id FROM bookings", distinct_step) is None
    error_all = distinct_check("SELECT DISTINCT lab_id FROM bookings",
                                {**base_step, "result_distinct": "all"})
    assert error_all is not None and "duplicate" in error_all.casefold()
    assert distinct_check("SELECT lab_id FROM bookings", base_step) is None
    assert distinct_check("SELECT DISTINCT lab_id FROM bookings", base_step) is None


def test_carrier_diff_specs_flags_disagreement_only(tmp_path):
    _, schema = _carrier_fixture(tmp_path)
    a = _carrier_grouped_spec()
    assert [d.field for d in diff_specs(a, dict(a), schema)] == []
    legacy_a = {k: v for k, v in a.items() if k not in ("offset", "result_distinct")}
    legacy_b = {k: v for k, v in a.items() if k not in ("offset", "result_distinct")}
    assert [d.field for d in diff_specs(legacy_a, legacy_b, schema)] == []
    assert "offset" in [d.field for d in diff_specs(a, {**a, "offset": 3}, schema)]
    assert "result_distinct" in [d.field for d in diff_specs(a, {**a, "result_distinct": "distinct"}, schema)]
    assert "offset" not in [d.field for d in diff_specs(a, {**a, "offset": 0}, schema)]


def test_carrier_intent_ir_equivalence():
    from agent.intent_ir import IntentIR, RankSpec, equivalent_ir

    ir = IntentIR(entity_table="labs", result_distinct="distinct", rank=RankSpec(by_alias="total", offset=2))
    assert ir.result_distinct == "distinct"
    assert ir.rank.offset == 2
    assert IntentIR(entity_table="labs").result_distinct is None
    assert RankSpec(by_alias="total").offset is None
    equal, diffs = equivalent_ir(ir, IntentIR(entity_table="labs"))
    assert not equal and "result_distinct" in diffs and "rank" in diffs
    none_ir = IntentIR(entity_table="labs", rank=RankSpec(by_alias="total"))
    zero_ir = IntentIR(entity_table="labs", result_distinct="all", rank=RankSpec(by_alias="total", offset=0))
    assert equivalent_ir(none_ir, zero_ir) == (True, [])


def test_masterfix_a8_bounds_and_strict_int_types():
    # Candidate-23 master-fixes 05/06 + minor strict fix: int64 cap holds on
    # TaskSpec/Step, and bool/string/float limit/offset are rejected at the
    # schema layer (no True->1 / "5"->5 coercion); bridge re-checks raw dicts.
    import pytest
    from pydantic import ValidationError

    from agent.schemas import Step

    assert TaskSpec(restated_request="x", entity="t", limit=10**18).limit == 10**18
    assert TaskSpec(restated_request="x", entity="t", limit=(1 << 63) - 1).limit == (1 << 63) - 1
    for bad in (-1, 10**19, 1 << 63, True, "5", 1.5):
        for field in ("limit", "offset"):
            with pytest.raises(ValidationError):
                TaskSpec(restated_request="x", entity="t", **{field: bad})
            with pytest.raises(ValidationError):
                Step(id=1, kind="sql", description="q", **{field: bad})


def test_masterfix_a11_bridge_rejects_and_a13_leading_dir():
    # Candidate-23 master-fixes 04 (A8/A11/A13 + grounding minor fix): bridge
    # raw-dict bounds/enums reject; 1e18 compiles; leading-dir order keys
    # parse with their own direction preserved (no appended contradiction).
    schema = {"labs": {"kind": "table", "columns": [
        {"name": "lab_id", "type": "INTEGER", "pk": 1}, {"name": "name", "type": "TEXT"}],
        "foreign_keys": []}}
    base = {
        "restated_request": "List labs", "entity": "labs", "confidence": "high",
        "tables_needed": ["labs"],
        "measures": [{"name": "lab_name", "aggregate": "NONE", "column": {"table": "labs", "column": "name"}}],
        "group_by": [], "filters": [], "having": [], "order_by": ["labs.name ASC"],
        "inclusion_policy": "matched_only", "tie_policy": "exact_limit", "limit": 5, "offset": 0,
    }
    state = {"intent": "data_question", "backend": "sqlite", "live_schema": schema, "user_request": "List labs"}
    with patch("config.NEW_FLOW", True):
        assert spec_to_step({**base, "limit": 10**18, "offset": 10**18}, schema, state) is not None
        for key, bad_val in [
            ("limit", 10**19), ("offset", 10**19), ("limit", -1), ("offset", -1),
            ("offset", True), ("limit", "5"),
            ("tie_policy", "bogus"), ("tie_policy", ""),
            ("inclusion_policy", "bogus"), ("result_distinct", "bogus"),
            ("filters", [{"column": {"table": "labs", "column": "name"}, "operator": "bogus",
                          "value": "x", "origin": "user_words"}]),
            ("measures", [{"name": "m", "aggregate": "BOGUS", "column": {"table": "labs", "column": "name"}}]),
            ("having", [{"aggregate": "COUNT", "column": {"table": "labs", "column": "*"},
                         "operator": "??", "threshold": 1}]),
        ]:
            mut = {**base, key: bad_val}
            assert not can_bridge_spec(mut, schema, state), mut
            assert spec_to_step(mut, schema, state) is None, mut

    rated_schema = {
        "movies": {"kind": "table", "columns": [
            {"name": "movieId", "type": "INTEGER", "pk": 1}, {"name": "title", "type": "TEXT"}],
            "foreign_keys": []},
        "ratings": {"kind": "table", "columns": [
            {"name": "movieId", "type": "INTEGER"}, {"name": "rating", "type": "REAL"}],
            "foreign_keys": [{"table": "movies", "from": "movieId", "to": "movieId"}]},
    }
    lead_spec = {
        "restated_request": "Highest average rating movie", "entity": "movies", "confidence": "high",
        "tables_needed": ["movies", "ratings"],
        "measures": [{"name": "avg_rating", "aggregate": "AVG",
                      "column": {"table": "ratings", "column": "rating"}}],
        "group_by": [{"table": "movies", "column": "movieId"}, {"table": "movies", "column": "title"}],
        "having": [{"aggregate": "COUNT", "column": {"table": "ratings", "column": "*"},
                    "operator": ">=", "threshold": 200}],
        "order_by": ["desc avg_rating"], "limit": 1,
        "inclusion_policy": "matched_only", "tie_policy": "exact_limit",
    }
    rated_state = {"intent": "data_question", "backend": "sqlite", "live_schema": rated_schema,
                   "user_request": "Which movie with at least 200 ratings has the highest average rating?"}
    with patch("config.NEW_FLOW", True):
        lead_step = spec_to_step(lead_spec, rated_schema, rated_state)
        assert lead_step is not None and len(lead_step["order_by"]) == 1
        assert lead_step["order_by"][0]["direction"] == "DESC"
        assert lead_step["order_by"][0]["function"] == "AVG"
        # Minor fix (verification §3 A13 residual, grounding option): a bare
        # leading direction is preserved verbatim instead of being contradicted
        # by an appended primary direction, so it parses to its own ASC key.
        asc_step = spec_to_step({**lead_spec, "order_by": ["asc avg_rating"]}, rated_schema, rated_state)
        assert asc_step is not None and len(asc_step["order_by"]) == 1
        assert asc_step["order_by"][0]["direction"] == "ASC"
        assert asc_step["order_by"][0]["function"] == "AVG"
        # Explicitly contradictory leading+trailing directions still parse to
        # no clean key (step returned with that item dropped, per patch 04).
        contra = spec_to_step({**lead_spec, "order_by": ["asc avg_rating desc"]}, rated_schema, rated_state)
        assert contra is not None and contra["order_by"] == []


def test_masterfix_a10_pkless_group_by_preserved():
    # Candidate-23 master-fixes 03 (A10): a PK-less entity keeps its flat
    # group_by through reconcile instead of erasing to [].
    import copy as _copy

    pkless = {"customers": {"kind": "table", "columns": [
        {"name": "name", "type": "TEXT"}, {"name": "city", "type": "TEXT"}], "foreign_keys": []}}
    flat_grp = {
        "restated_request": "List customer cities", "entity": "customers",
        "measures": [], "filters": [], "having": [], "order_by": ["customers.city ASC"],
        "group_by": [{"table": "customers", "column": "city"}],
        "tables_needed": ["customers"], "confidence": "high",
    }
    with patch("config.NEW_FLOW", True):
        out = reconcile_node({
            "intent": "data_question", "backend": "sqlite", "live_schema": pkless,
            "user_request": "List customer cities",
            "interp_a": _copy.deepcopy(flat_grp), "interp_b": _copy.deepcopy(flat_grp)})
    assert out.get("spec", {}).get("group_by") == [{"table": "customers", "column": "city"}], out


if __name__ == "__main__":
    unittest.main()
