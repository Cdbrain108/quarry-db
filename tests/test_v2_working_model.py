"""End-to-end verification tests for Quarry DB V2 Production modules (offline, zero API keys)."""
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

import config
from agent.nodes.reconcile import diff_specs, reconcile_deterministic, reconcile_node, validate_spec_columns
from agent.sql_constraints import ground_spec_interval
from agent.nodes.review_result import evaluate_result_deterministically, review_result
from agent.spec_schemas import TaskSpec
from db.class_profile import auto_prepare, probe_distinct_like, value_hits


class TestQuarryV2Production(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "classroom_campus.db"
        fixture = Path(__file__).resolve().parent.parent / "evals" / "fixtures" / "classroom_campus.sql"
        conn = sqlite3.connect(self.db_path)
        conn.executescript(fixture.read_text(encoding="utf-8"))
        conn.commit()
        conn.close()

    def tearDown(self):
        self.tmp.cleanup()

    def test_v2_enabled_by_default(self):
        if os.getenv("QUARRY_NEW_FLOW") == "0":
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("QUARRY_NEW_FLOW", None)
                self.assertEqual(config.get_setting("QUARRY_NEW_FLOW", "1"), "1")
        else:
            self.assertTrue(config.NEW_FLOW)

    def test_auto_prepare_and_value_hits_and_high_card_probe(self):
        result = auto_prepare(self.db_path, max_seconds=2.0)
        schema = result["schema"]
        roles = result["roles"]
        self.assertEqual(roles["labs.campus"], "dimension")
        self.assertEqual(roles["bookings.minutes"], "metric")
        hits = value_hits(self.db_path, schema, "For every lab on the South campus, show bookings")
        self.assertTrue(any(h["table"] == "labs" and h["column"] == "campus" and h["stored_value"] == "South" for h in hits))
        probed = probe_distinct_like(self.db_path, "labs", "campus", "sou")
        self.assertIn("South", probed)

    def test_task_spec_rejects_extra_fields(self):
        spec = TaskSpec(
            restated_request="List South campus labs with booked minutes and inspection count",
            entity="labs",
            inclusion_policy="include_unmatched",
            tie_policy="exact_limit",
            tables_needed=["labs", "bookings", "inspections"],
        )
        self.assertEqual(spec.inclusion_policy, "include_unmatched")
        with self.assertRaises(ValidationError):
            TaskSpec(restated_request="x", entity="labs", hallucinated_key="nope")

    def test_reconcile_node_agreement_conflict_abstain_and_fallback(self):
        schema = auto_prepare(self.db_path)["schema"]
        spec_a = {
            "restated_request": "Sum booked minutes per South campus lab",
            "entity": "labs",
            "tables_needed": ["labs", "bookings"],
            "measures": [{"name": "booked_minutes", "aggregate": "SUM", "column": {"table": "bookings", "column": "minutes"}}],
            "filters": [{"column": {"table": "labs", "column": "campus"}, "operator": "=", "value": "South", "origin": "user_words"}],
            "inclusion_policy": "include_unmatched",
            "tie_policy": "exact_limit",
        }
        # 1. Exact agreement -> populates state["spec"] with 0 LLM calls
        out_ok = reconcile_node({"interp_a": spec_a, "interp_b": dict(spec_a), "live_schema": schema, "evidence_ledger": []})
        self.assertEqual(out_ok["spec"]["entity"], "labs")
        self.assertEqual(out_ok["requested_entity"], "labs")

        # 2. Material conflict -> routes to clarify with numbered options
        spec_b = {**spec_a, "inclusion_policy": "matched_only", "restated_request": "Only labs with bookings"}
        out_clarify = reconcile_node({"interp_a": spec_a, "interp_b": spec_b, "live_schema": schema, "clarify_rounds": 0})
        self.assertEqual(out_clarify["decision_verdict"], "clarify")
        self.assertIn("1.", out_clarify["questions"][0])
        self.assertIn("2.", out_clarify["questions"][0])

        # 3. Missing structured fact -> honest abstention
        spec_miss = {**spec_a, "missing_facts": ["No country column exists in labs."]}
        out_abstain = reconcile_node({"interp_a": spec_miss, "interp_b": spec_miss, "live_schema": schema})
        self.assertEqual(out_abstain["decision_verdict"], "abstain")
        self.assertEqual(out_abstain["execution_status"], "cannot_answer")

        # 3b. Both readers missing a fact but disagreeing on computable measures -> clarify, not abstain
        spec_b_miss = {
            **spec_a,
            "measures": [{"name": "booking_count", "aggregate": "COUNT", "column": {"table": "bookings", "column": "minutes"}}],
            "restated_request": "Count bookings per South campus lab",
            "missing_facts": ["No rating column exists."],
        }
        spec_a_miss = {**spec_a, "missing_facts": ["No rating column exists."]}
        rec = reconcile_deterministic(spec_a_miss, spec_b_miss, schema)
        self.assertEqual(rec.decision, "ask_user")
        self.assertEqual(len(rec.options), 2)

        # 4. Graceful fallback if both readers failed/timed out
        out_fallback = reconcile_node({"interp_a": None, "interp_b": None, "live_schema": schema})
        self.assertIsNone(out_fallback["spec"])

        # 5. Hallucinated column rejected deterministically
        bad_spec = {**spec_a, "filters": [{"column": {"table": "labs", "column": "country"}, "operator": "=", "value": "India", "origin": "user_words"}]}
        errs = validate_spec_columns(bad_spec, schema)
        self.assertTrue(any("labs.country" in e for e in errs))

    def test_reconcile_child_row_count_uses_the_proven_match_key(self):
        schema = auto_prepare(self.db_path)['schema']
        request = 'For every lab, including labs with zero bookings, return its name and the number of bookings.'
        spec = dict(restated_request=request, entity='labs', tables_needed=['labs', 'bookings'],
                    inclusion_policy='include_unmatched', measures=[dict(name='booking_count', aggregate='COUNT',
                    column={'table': 'bookings', 'column': 'invented_key'})])
        state = {'live_schema': schema, 'user_request': request, 'interp_a': spec}
        out = reconcile_node(state)
        self.assertEqual(out.get('spec', {}).get('measures', [{}])[0].get('column'), {'table':'bookings', 'column':'lab_id'})
        qualified = reconcile_node({**state, 'user_request': 'Return the number of bookings with known invented_key.'})
        self.assertEqual(qualified['execution_status'], 'cannot_answer')

        def count(column):
            return {**spec, 'measures': [dict(name='n', aggregate='COUNT', column={'table': 'bookings', 'column': column})]}

        pair = {**state, 'interp_a': count('*'), 'interp_b': count('booking_id')}
        self.assertEqual(reconcile_node(pair).get('spec', {}).get('measures', [{}])[0].get('column'),
                         {'table': 'bookings', 'column': 'lab_id'})
        schema['bookings']['columns'].append({'name': 'optional_note', 'type': 'TEXT'})
        self.assertEqual(reconcile_node({**pair, 'interp_b': count('optional_note')})['decision_verdict'], 'clarify')

    def test_reconcile_entity_grain_even_when_only_the_label_is_projected(self):
        schema = auto_prepare(self.db_path)['schema']
        request = 'For each campus lab with bookings, return its name and average minutes.'
        label, key = ({'table': 'labs', 'column': c} for c in ('name', 'lab_id'))
        spec = dict(restated_request=request, entity='labs', tables_needed=['labs','bookings'], group_by=[label],
                    measures=[dict(name='mean_minutes', aggregate='AVG', column={'table':'bookings','column':'minutes'})])
        state = {'live_schema':schema, 'user_request':request, 'interp_a':spec, 'interp_b':{**spec, 'group_by':[key,label]}}
        out = reconcile_node(state)
        self.assertIn(key, out.get('spec', {}).get('group_by', []))
        self.assertEqual(reconcile_node({**state, 'user_request':'Give the average by lab name.'})['decision_verdict'], 'clarify')

    def test_reconcile_tied_month_from_the_stated_timestamp(self):
        schema = {'visits': {'kind':'table', 'columns':[{'name':'arrived_at', 'type':'TEXT'}]}}
        ref = {'table':'visits', 'column':'arrived_at'}
        request = 'Which month had the most visits? Return the YYYY-MM month from arrived_at and count, including all months tied for first.'
        count = {'aggregate':'COUNT', 'column':{'table':'visits','column':'*'}, 'name':'visits'}
        spec = dict(restated_request=request, entity='visits', tables_needed=['visits'], group_by=[ref],
                    measures=[count], order_by=['visits DESC'], tie_policy='all_ties')
        projection = {'aggregate':'NONE', 'name':'month', 'formula':"strftime('%Y-%m', arrived_at)"}
        state = {'user_request':request, 'live_schema':schema, 'interp_a':spec}
        out = reconcile_node({**state, 'interp_b':{**spec, 'limit':1, 'measures':[count,projection]}})
        self.assertEqual(out.get('spec',{}).get('tie_policy'), 'all_ties')
        different = {**projection, 'formula':"strftime('%m', arrived_at)"}
        self.assertEqual(reconcile_node({**state,'interp_b':{**spec,'measures':[count,different]}})['decision_verdict'], 'clarify')
        # A fact month cannot have zero rows. A reader's placeholder is not a user ambiguity.
        having = dict(aggregate='COUNT', column=count['column'], operator='=', threshold=0)
        fallback = reconcile_node({**state, 'interp_b':{**spec, 'having':[having]}})
        self.assertFalse(fallback.get('questions') or (fallback.get('spec') or {}).get('having'))
        plausible = {**having, 'operator':'>=', 'threshold':4}
        self.assertEqual(reconcile_node({**state, 'interp_b':{**spec, 'having':[plausible]}})['decision_verdict'], 'clarify')

    def test_scalar_count_with_inner_date_threshold_reconciles_at_scalar_grain(self):
        schema = {'events':{'kind':'table','columns':[{'name':'maker_id'}, {'name':'made_at','type':'TEXT'}]}}
        key, day = ({'table':'events','column':c} for c in ('maker_id','made_at'))
        request = 'How many distinct makers worked on at least two different calendar dates in May 2024? The first 10 characters of made_at are the date.'
        span = {'meaning':'May 2024','column':day,'start':'2024-05-01','end':'2024-06-01'}
        known = {'column':key,'operator':'not_null','origin':'user_words'}
        spec = dict(restated_request=request, entity='events', measures=[dict(name='makers',aggregate='COUNT_DISTINCT',column=key)],
                    having=[dict(aggregate='COUNT_DISTINCT',column=day,operator='>=',threshold=2)], filters=[known], time_range=span)
        duplicate = {'column':day,'operator':'between','value':'2024-05-01, 2024-06-01','origin':'user_words'}
        out = reconcile_node({'user_request':request,'live_schema':schema,'interp_a':{**spec,'group_by':[key], 'filters':[known,duplicate]},'interp_b':{**spec, 'filters':[]}})
        self.assertEqual(out.get('spec',{}).get('group_by'), [])
        self.assertEqual(len(out['spec']['having']), 1)
        self.assertEqual([f['operator'] for f in out['spec']['filters']], ['not_null'])

        # A count of distinct date prefixes belongs to eligibility, even when a reader projects it.
        extra = dict(name='days', aggregate='COUNT_DISTINCT', column=day, formula='SUBSTR(made_at, 1, 10)')
        nested = {**spec, 'group_by': [key], 'measures': [*spec['measures'], extra],
                  'having': [{**spec['having'][0], 'aggregate': 'COUNT'}]}
        out = reconcile_node({'user_request': request, 'live_schema': schema,
                              'interp_a': {**spec, 'having': []}, 'interp_b': nested})
        self.assertFalse(out.get('questions') or out.get('cannot_do_reason'))
        if out['spec'] is not None:
            self.assertEqual(out['spec']['group_by'], [])
            self.assertEqual(len(out['spec']['measures']), 1)
            self.assertEqual(out['spec']['having'], spec['having'])

        unavailable = {'term': 'day', 'options': ['First 10 characters of made_at', 'A date column (none exists in schema)']}
        state = {'user_request': request, 'live_schema': schema, 'interp_b': spec}
        self.assertFalse(reconcile_node({**state, 'interp_a': {**spec, 'unknowns': [unavailable]}}).get('questions'))
        ambiguous = {**unavailable, 'options': ['Calendar date in UTC', 'Calendar date in local time']}
        self.assertTrue(reconcile_node({**state, 'interp_a': {**spec, 'unknowns': [ambiguous]}}).get('questions'))

    def test_an_explicit_group_sum_difference_is_planned_at_the_entity_grain(self):
        schema = auto_prepare(self.db_path)['schema']
        schema['labs']['columns'].append({'name': 'capacity_minutes', 'type': 'INTEGER'})
        schema['bookings']['columns'].append({'name': 'status', 'type': 'TEXT'})
        request = ('Which labs exceeded capacity? Return name and excess. '
                   'Excess means sum of accepted booking minutes minus capacity_minutes is greater than zero.')
        amount = {'table': 'bookings', 'column': 'minutes'}
        label, budget = [{'table': 'labs', 'column': c} for c in ('name', 'capacity_minutes')]
        formula = dict(name='excess', aggregate='NONE', formula='SUM(bookings.minutes) - labs.capacity_minutes')
        spec = dict(restated_request=request, entity='labs', tables_needed=['labs', 'bookings'], group_by=[label],
                    measures=[formula], inclusion_policy='include_unmatched')
        wrong = {**spec, 'inclusion_policy': 'matched_only', 'group_by': [label, budget],
                 'measures': [{**formula, 'aggregate': 'SUM', 'column': amount}],
                 'having': [dict(aggregate='SUM', column=amount, operator='>', threshold=0)]}
        state = {'user_request': request, 'live_schema': schema, 'interp_a': spec, 'interp_b': wrong}
        self.assertIsNone(reconcile_node(state)['spec'])
        unsupported = 'The having field requires a literal numeric threshold and cannot express a column comparison.'
        self.assertIsNone(reconcile_node({**state, 'interp_a': {**spec, 'missing_facts': [unsupported]}})['spec'])
        missing = {**spec, 'missing_facts': [unsupported, 'The actual allocation is unavailable.']}
        self.assertEqual(reconcile_node({**state, 'interp_a': missing})['decision_verdict'], 'clarify')
        conditional = {**wrong, 'measures': [{**formula, 'formula': (
            "SUM(CASE WHEN bookings.status != 'rejected' THEN bookings.minutes ELSE 0 END) - labs.capacity_minutes"
        )}]}
        self.assertIsNone(reconcile_node({**state, 'interp_b': conditional})['spec'])
        self.assertEqual(reconcile_node({**state, 'user_request': request.replace('capacity_minutes', 'unknown_limit')})['decision_verdict'], 'clarify')
        changed = {**wrong, 'measures': [{**formula, 'formula': 'SUM(bookings.minutes) + labs.capacity_minutes'}]}
        self.assertEqual(reconcile_node({**state, 'interp_b': changed})['decision_verdict'], 'clarify')

    def test_positive_total_preserves_requested_empty_result(self):
        schema = {'entries':{'columns':[{'name':'delta','type':'INTEGER'}]}}
        ref = {'table':'entries','column':'delta'}
        request = 'Return the total as a positive amount. Use delta < 0; return zero if there are no matches.'
        measure = dict(name='magnitude', aggregate='SUM', column=ref)
        spec = dict(restated_request=request, entity='entries', filters=[dict(column=ref,operator='<',value='0',origin='user_words')])
        def reconcile(first, second, text=request):
            return reconcile_node({'live_schema':schema, 'user_request':text,
                'interp_a':{**spec,'measures':[{**measure,'formula':first}]},
                'interp_b':{**spec,'measures':[{**measure,'formula':second}]}})
        wrapped = 'ABS(COALESCE(SUM(delta), 0))'
        plain = 'SUM(ABS(delta))'
        out = reconcile(wrapped, plain)
        self.assertIn('COALESCE', out.get('spec', {}).get('measures', [{}])[0].get('formula','').upper())
        self.assertEqual(reconcile(wrapped, plain, request.split(';')[0])['decision_verdict'], 'clarify')
        self.assertEqual(reconcile(wrapped.replace(', 0', ', 1'), plain)['decision_verdict'], 'clarify')
        self.assertEqual(reconcile('ABS(delta)', plain).get('spec', {}).get('measures', [{}])[0].get('formula'),
                         'COALESCE(ABS(SUM(entries.delta)), 0)')
        self.assertEqual(reconcile('ABS(delta + 1)', plain)['decision_verdict'], 'clarify')

    def test_reconcile_group_key_calendar_and_glossary_equivalences(self):
        def col(name, typ="INT"):
            return {"name": name, "type": typ, "pk": 0}
        movies_schema = {
            "movies": {"kind": "table", "columns": [col("movieId", "BIGINT"), col("title", "TEXT")], "foreign_keys": []},
            "ratings": {"kind": "table", "columns": [col("userId", "BIGINT"), col("movieId", "BIGINT"), col("rating", "REAL")], "foreign_keys": []},
        }
        movies_schema['movies']['columns'][0]['pk'] = 1
        movies_schema['ratings']['foreign_keys'] = [{'table': 'movies', 'from': 'movieId', 'to': 'movieId'}]
        measure = {"name": "five_star", "aggregate": "COUNT", "column": {"table": "ratings", "column": "rating"}}
        filt = {"column": {"table": "ratings", "column": "rating"}, "operator": "=", "value": "5", "origin": "user_words"}
        spec_a = {"restated_request": "Top movies", "entity": "ratings", "measures": [measure], "filters": [filt],
                  "group_by": [{"table": "ratings", "column": "movieId"}], "order_by": ["five_star DESC"], "limit": 5,
                  "tables_needed": ["ratings", "movies"]}
        spec_b = {**spec_a, "entity": "movies", "group_by": [{"table": "movies", "column": "movieId"}],
                  "tables_needed": ["movies", "ratings"]}
        rec = reconcile_deterministic(spec_a, spec_b, movies_schema)
        self.assertEqual(rec.decision, "continue")
        self.assertEqual(rec.final_spec.entity, "movies")

        orders_schema = {"orders": {"kind": "table", "columns": [col("o_orderdate", "TEXT"), col("o_totalprice", "REAL")], "foreign_keys": []}}
        timed = {"restated_request": "1995 total", "entity": "orders",
                 "measures": [{"name": "total", "aggregate": "SUM", "column": {"table": "orders", "column": "o_totalprice"}}],
                 "time_range": {"column": {"table": "orders", "column": "o_orderdate"}, "meaning": "1995", "start": "1995-01-01", "end": "1996-01-01"},
                 "tables_needed": ["orders"]}
        between = {**timed, "time_range": None,
                   "filters": [{"column": {"table": "orders", "column": "o_orderdate"}, "operator": "between", "value": "1995-01-01|1996-01-01", "origin": "user_words"}]}
        rec = reconcile_deterministic(timed, between, orders_schema)
        self.assertEqual(rec.decision, "continue")
        self.assertIsNotNone(rec.final_spec.time_range)

        # Space-separated full-period bounds ground to the requested calendar period.
        interval = ("orders", "o_orderdate", "1995-01-01", "1996-01-01")
        space_between = {**timed, "time_range": None,
                         "filters": [{"column": {"table": "orders", "column": "o_orderdate"}, "operator": "between",
                                      "value": "1995-01-01 1995-12-31 23:59:59", "origin": "user_words"}]}
        grounded = ground_spec_interval(space_between, interval)
        self.assertEqual(grounded["filters"], [])
        self.assertEqual(grounded["time_range"]["end"], "1996-01-01")
        # Explicit cutoff outside the requested period is not rewritten.
        explicit = {**space_between, "filters": [{**space_between["filters"][0], "value": "1995-03-01 1995-03-10 23:59:59"}]}
        self.assertEqual(ground_spec_interval(explicit, interval), explicit)
        self.assertEqual(ground_spec_interval(space_between, None), space_between)
        dated_schema = {"orders": {"kind": "table", "columns": [col("o_orderdate", "DATE"), col("o_totalprice", "REAL")], "foreign_keys": []}}
        out = reconcile_node({"interp_a": timed, "interp_b": space_between, "live_schema": dated_schema,
                              "user_request": "What was the total o_totalprice of orders placed in 1995?",
                              "evidence_ledger": []})
        self.assertNotIn("questions", out)
        self.assertIsNotNone(out.get("spec"))

        films_schema = {"films": {"kind": "table", "columns": [col("id"), col("title", "TEXT")], "foreign_keys": []}}
        count = {"name": "film_count", "aggregate": "COUNT", "column": {"table": "films", "column": "id"}}
        plain = {"restated_request": "Count 1994 films", "entity": "films", "measures": [count], "tables_needed": ["films"]}
        grounded = {**plain, "filters": [{"column": {"table": "films", "column": "title"}, "operator": "like", "value": "%(1994)",
                                           "origin": "user_words", "evidence_type": "catalog_definition"}]}
        glossary = [{"term": "release year", "formula": "films.title LIKE '%(YYYY)'"}]
        rec = reconcile_deterministic(plain, grounded, films_schema, glossary=glossary)
        self.assertEqual(rec.decision, "continue")
        self.assertEqual(len(rec.final_spec.filters), 1)

        # Documented catalog suffix: redundant trailing % rewrites to the pattern.
        suffix_spec = {"restated_request": "Count distinct users who rated a 1994 movie", "entity": "ratings",
                       "measures": [{"name": "users", "aggregate": "COUNT_DISTINCT", "column": {"table": "ratings", "column": "userId"}}],
                       "filters": [{"column": {"table": "movies", "column": "title"}, "operator": "like", "value": "%(1994)%", "origin": "user_words"}],
                       "tables_needed": ["ratings", "movies"]}
        # reconcile_node loads catalog patterns from the target database's
        # trusted_metrics.json; provision that glossary in the tmp workspace.
        (Path(self.tmp.name) / "trusted_metrics.json").write_text(
            '[{"database": "moviedb", "term": "release year", "aliases": ["released in", "release year"],'
            ' "formula": "movies.title LIKE \'%(YYYY)\'", "notes": "parenthesized suffix"}]',
            encoding="utf-8")

        def suffix_out(spec, question):
            with patch.object(config, "WORKSPACE_DIR", Path(self.tmp.name)):
                return reconcile_node({"interp_a": spec, "interp_b": dict(spec), "live_schema": movies_schema,
                                       "target_db": "moviedb", "user_request": question, "evidence_ledger": []})

        out = suffix_out(suffix_spec, "How many distinct users rated a movie released in 1994?")
        self.assertEqual(out["spec"]["filters"][0]["value"], "%(1994)")
        self.assertEqual(out["spec"]["filters"][0]["evidence_type"], "catalog_definition")
        wrong_column = {**suffix_spec, "filters": [{"column": {"table": "ratings", "column": "userId"}, "operator": "like", "value": "%(1994)%", "origin": "user_words"}]}
        out = suffix_out(wrong_column, "How many distinct users rated a movie released in 1994?")
        self.assertEqual(out["spec"]["filters"][0]["value"], "%(1994)%")
        out = suffix_out(suffix_spec,
                         "How many distinct users rated a movie released in 1994, including titles containing (1994) anywhere?")
        self.assertEqual(out["spec"]["filters"][0]["value"], "%(1994)%")
        out = suffix_out(suffix_spec, "How many distinct users rated a movie with (1994) in the title?")
        self.assertEqual(out["spec"]["filters"][0]["value"], "%(1994)%")

        # An entity label need not identify a row, even if both readers call it the entity.
        by_key = {**spec_a, "entity": "movies", "group_by": [{"table": "movies", "column": "movieId"}]}
        by_label = {**spec_b, "group_by": [{"table": "movies", "column": "title"}]}
        rec = reconcile_deterministic(by_label, by_key, movies_schema)
        self.assertEqual(rec.decision, "ask_user")

        # A dimension value can exist without any corresponding fact rows.
        retail_schema = {
            "customers": {"kind": "table", "columns": [col("id"), col("city", "TEXT")], "foreign_keys": []},
            "orders": {"kind": "table", "columns": [col("id"), col("customer_id"), col("quantity")], "foreign_keys": []},
            "products": {"kind": "table", "columns": [col("id"), col("price")], "foreign_keys": []},
        }
        measures = [{"name": "n", "aggregate": "COUNT", "column": {"table": "orders", "column": "id"}},
                    {"name": "revenue", "aggregate": "SUM", "column": None, "formula": "SUM(orders.quantity * products.price)"}]
        matched = {"restated_request": "For each city, show orders and revenue", "entity": "orders",
                   "measures": measures, "group_by": [{"table": "customers", "column": "city"}],
                   "inclusion_policy": "matched_only", "tables_needed": ["orders", "customers", "products"]}
        unmatched = {**matched, "restated_request": "For each city in customers, show orders and revenue",
                     "entity": "customers", "inclusion_policy": "include_unmatched"}
        rec = reconcile_deterministic(matched, unmatched, retail_schema)
        self.assertEqual(rec.decision, "ask_user")
        self.assertIn("inclusion_policy", [diff.field for diff in rec.differences])

        # No declared join and no metric definition: these are genuinely different measures.
        trade_schema = {
            "customer": {"kind": "table", "columns": [col("c_custkey"), col("c_name", "TEXT")], "foreign_keys": []},
            "orders": {"kind": "table", "columns": [col("o_orderkey"), col("o_totalprice", "REAL")], "foreign_keys": []},
            "lineitem": {"kind": "table", "columns": [col("l_extendedprice", "REAL")], "foreign_keys": []},
        }
        by_line = {"restated_request": "Top customers by order value", "entity": "customer",
                   "measures": [{"name": "total_order_value", "aggregate": "SUM", "column": {"table": "lineitem", "column": "l_extendedprice"}}],
                   "group_by": [{"table": "customer", "column": "c_name"}], "order_by": ["total_order_value DESC"], "limit": 3,
                   "tables_needed": ["customer", "orders", "lineitem"]}
        by_order = {**by_line, "measures": [{"name": "total_order_value", "aggregate": "SUM", "column": {"table": "orders", "column": "o_totalprice"}}],
                    "tables_needed": ["customer", "orders"]}
        out = reconcile_node({"interp_a": by_line, "interp_b": by_order, "live_schema": trade_schema,
                              "user_request": "Who are the top 3 customers by total order value? Show customer name and total.",
                              "evidence_ledger": []})
        self.assertEqual(out['decision_verdict'], 'clarify')

        # Superlative restatements imply DESC for a bare order_by; formula aliases normalize.
        avg_measure = {"name": "average_rating", "aggregate": "AVG", "column": {"table": "ratings", "column": "rating"}}
        ranked = {"restated_request": "Which movie has the highest average rating?", "entity": "movies",
                  "measures": [avg_measure], "group_by": [{"table": "movies", "column": "movieId"}],
                  "order_by": ["average_rating DESC"], "limit": 1, "tables_needed": ["movies", "ratings"]}
        bare = {**ranked, "order_by": ["average_rating"]}
        self.assertEqual(reconcile_deterministic(ranked, bare, movies_schema).decision, "continue")

        formula_a = {"restated_request": "Who spent the most?", "entity": "movies",
                     "measures": [{"name": "total_spent", "aggregate": "SUM", "column": None,
                                   "formula": "SUM(orders.quantity * products.price)"}],
                     "group_by": [{"table": "movies", "column": "movieId"}], "order_by": ["total_spent DESC"], "limit": 1,
                     "tables_needed": ["movies", "ratings"]}
        formula_b = {**formula_a, "measures": [{"name": "total_spent", "aggregate": "SUM",
                                                 "column": {"table": "ratings", "column": "rating"},
                                                 "formula": "SUM(orders.quantity * products.price)"}]}
        self.assertEqual(reconcile_deterministic(formula_a, formula_b, movies_schema).decision, "continue")

        # Bare product terms qualify only on a unique in-scope column owner.
        qualified = {**formula_a, "tables_needed": ["orders", "products"],
                     "measures": [{"name": "total_spent", "aggregate": "SUM", "column": None,
                                   "formula": "orders.quantity * products.price"}]}
        shared_schema = {"orders": {"kind": "table", "columns": [col("quantity"), col("price")], "foreign_keys": []},
                         "products": {"kind": "table", "columns": [col("price")], "foreign_keys": []}}
        bare_ambiguous = {**qualified, "measures": [{"name": "total_spent", "aggregate": "SUM", "column": None,
                                                     "formula": "quantity * price"}]}
        self.assertIn("measures", [d.field for d in diff_specs(bare_ambiguous, qualified, shared_schema)])
        unique_schema = {"orders": {"kind": "table", "columns": [col("quantity")], "foreign_keys": []},
                         "products": {"kind": "table", "columns": [col("price")], "foreign_keys": []}}
        bare_unique = {**qualified, "measures": [{"name": "total_spent", "aggregate": "SUM", "column": None,
                                                  "formula": "(quantity * price)"}]}
        self.assertEqual([d.field for d in diff_specs(bare_unique, qualified, unique_schema)], [])

        # Scalar entity label: same measures/filters, different prose entity.
        scalar_a = {"restated_request": "Count distinct users who rated a 1994 movie", "entity": "ratings",
                    "measures": [{"name": "users", "aggregate": "COUNT_DISTINCT", "column": {"table": "ratings", "column": "userId"}}],
                    "filters": [{"column": {"table": "movies", "column": "title"}, "operator": "like", "value": "%(1994)", "origin": "user_words"}],
                    "tables_needed": ["ratings", "movies"]}
        scalar_b = {**scalar_a, "entity": "movies"}
        self.assertEqual(reconcile_deterministic(scalar_a, scalar_b, movies_schema).decision, "continue")

        # Limit-1 winner: omitted group_by vs explicit entity-key group.
        omitted = {**ranked, "group_by": []}
        self.assertEqual(reconcile_deterministic(omitted, ranked, movies_schema).decision, "continue")

        # Anti-join marker: prefer the spec carrying the is-null relation filter.
        anti_a = {"restated_request": "Count movies never rated", "entity": "movies",
                  "measures": [{"name": "n", "aggregate": "COUNT", "column": {"table": "movies", "column": "movieId"}}],
                  "filters": [{"column": {"table": "ratings", "column": "movieId"}, "operator": "is_null", "value": "", "origin": "user_words"}],
                  "tables_needed": ["movies", "ratings"]}
        anti_b = {"restated_request": "Count movies never rated", "entity": "movies",
                  "measures": [{"name": "n", "aggregate": "COUNT_DISTINCT", "column": {"table": "movies", "column": "movieId"}}],
                  "tables_needed": ["movies", "ratings"]}
        out = reconcile_node({"interp_a": anti_a, "interp_b": anti_b, "live_schema": movies_schema,
                              "user_request": "How many movies have never received a rating?", "evidence_ledger": []})
        self.assertEqual(len(out["spec"]["filters"]), 1)

    def test_reconcile_noncomputable_unknowns_abstain_and_prior_refinement_carries(self):
        schema = auto_prepare(self.db_path)["schema"]
        bogus = {"restated_request": "Humidity per lab", "entity": "labs", "tables_needed": ["labs"],
                 "missing_facts": ["No humidity column exists."],
                 "unknowns": [{"term": "humidity", "options": [
                     "Humidity is a value in an implicit column not present in schema",
                     "Humidity is encoded in labs.name text (no glossary evidence)"]}]}
        rec = reconcile_deterministic(bogus, dict(bogus), schema)
        self.assertEqual(rec.decision, "cannot_answer")

        prior = {"restated_request": "Total by ship mode", "entity": "lineitem", "confidence": "high",
                 "measures": [{"name": "total", "aggregate": "SUM", "column": {"table": "lineitem", "column": "l_extendedprice"}}],
                 "group_by": [{"table": "lineitem", "column": "l_shipmode"}], "tables_needed": ["lineitem"]}
        refinement = {"restated_request": "Only urgent orders", "entity": "orders", "tables_needed": ["orders"],
                      "filters": [{"column": {"table": "orders", "column": "o_orderpriority"}, "operator": "=", "value": "1-URGENT", "origin": "user_words"}]}
        orders_schema = {
            "orders": {"kind": "table", "columns": [{"name": "o_orderpriority", "type": "TEXT", "pk": 0}], "foreign_keys": []},
            "lineitem": {"kind": "table", "columns": [{"name": "l_extendedprice", "type": "REAL", "pk": 0},
                                                     {"name": "l_shipmode", "type": "TEXT", "pk": 0}], "foreign_keys": []},
        }
        out = reconcile_node({"interp_a": refinement, "interp_b": dict(refinement), "live_schema": orders_schema,
                              "prior_run": {"spec": prior}, "evidence_ledger": []})
        self.assertEqual(out["spec"]["entity"], "lineitem")
        self.assertEqual(out["spec"]["measures"][0]["column"]["column"], "l_extendedprice")
        self.assertEqual(out["spec"]["group_by"][0]["column"], "l_shipmode")

    def test_review_result_catches_fanout_and_rolls_back_sandbox_state(self):
        state = {
            "intent": "data_question",
            "step_index": 1,
            "plan": [{"kind": "sql", "target_entity": "labs", "expected_grain": "per_entity"}],
            "live_schema": {"labs": {"row_count": 3}},
            "sql_batches": [["SELECT l.name, b.minutes FROM labs l JOIN bookings b ON b.lab_id = l.id"]],
            "step_sql": ["SELECT l.name, b.minutes FROM labs l JOIN bookings b ON b.lab_id = l.id"],
            "actual_engine_sql": ["SELECT l.name, b.minutes FROM labs l JOIN bookings b ON b.lab_id = l.id"],
            "read_preview": {
                "result_sets": [{
                    "columns": ["name", "minutes"],
                    "rows": [("Orchid", 30), ("Orchid", 30), ("Cedar", 0)],
                    "truncated": False,
                }]
            },
            "critic_rounds": 0,
        }
        out = review_result(state)
        self.assertEqual(out["result_review"]["verdict"], "retry")
        self.assertEqual(out["step_index"], 0)
        self.assertEqual(out["sql_batches"], [])
        self.assertEqual(out["critic_rounds"], 1)
        self.assertIn("Pre-aggregate", out["last_error"])

        clean = evaluate_result_deterministically(
            rows=[("Cedar", 0), ("Orchid", 60)],
            columns=["name", "minutes"],
            expected_entity="labs",
            expected_grain="per_entity",
            entity_row_count=3,
        )
        self.assertEqual(clean.verdict, "accept")

    def test_review_result_empty_filter_isolation(self):
        schema = auto_prepare(self.db_path)["schema"]
        base_state = {
            "intent": "data_question",
            "sandbox_path": str(self.db_path),
            "live_schema": schema,
            "requested_entity": "labs",
            "step_index": 1,
            "sql_batches": [["dummy"]],
            "step_sql": ["dummy"],
            "actual_engine_sql": ["dummy"],
            "plan": [{"target_entity": "labs", "expected_grain": "per_entity"}],
        }

        # 1. Misspelled/case-mismatched filter -> pinpoints filter and stored spelling 'South'.
        typo_state = {
            **base_state,
            "read_preview": {
                "result_sets": [{
                    "sql": "SELECT name FROM labs WHERE campus = 'south'",
                    "columns": ["name"],
                    "rows": [],
                }],
            },
        }
        typo_out = review_result(typo_state)
        self.assertEqual(typo_out["result_review"]["verdict"], "retry")
        self.assertIn("South", typo_out["result_review"]["retry_reason"])
        self.assertEqual(typo_out["step_index"], 0)
        self.assertEqual(typo_out["sql_batches"], [])

        # 2. Genuine non-existent single filter -> accepted without spurious retry.
        genuine_state = {
            **base_state,
            "read_preview": {
                "result_sets": [{
                    "sql": "SELECT name FROM labs WHERE campus = 'Mars'",
                    "columns": ["name"],
                    "rows": [],
                }],
            },
        }
        genuine_out = review_result(genuine_state)
        self.assertEqual(genuine_out["result_review"]["verdict"], "accept")

        # 3. Conflicting filters (each matches >0 rows) -> retry naming both filters.
        conflict_state = {
            **base_state,
            "read_preview": {
                "result_sets": [{
                    "sql": "SELECT name FROM labs WHERE campus = 'North' AND name = 'Orchid'",
                    "columns": ["name"],
                    "rows": [],
                }],
            },
        }
        conflict_out = review_result(conflict_state)
        self.assertEqual(conflict_out["result_review"]["verdict"], "retry")
        self.assertIn("Orchid", conflict_out["result_review"]["retry_reason"])

        # 4. Inner-join drop -> retry mentioning LEFT JOIN.
        join_drop_state = {
            **base_state,
            "read_preview": {
                "result_sets": [{
                    "sql": "SELECT l.name FROM labs l JOIN bookings b ON b.lab_id = l.lab_id WHERE l.name = 'Maple'",
                    "columns": ["name"],
                    "rows": [],
                }],
            },
        }
        join_drop_out = review_result(join_drop_state)
        self.assertEqual(join_drop_out["result_review"]["verdict"], "retry")
        self.assertIn("LEFT JOIN", join_drop_out["result_review"]["retry_reason"])

    def test_strict_slot_rescue_requires_proven_absence_and_single_option(self):
        # B2: a reader unknown may be discharged only inside the strict-slot
        # rescue, only with a schema-proven non-null COUNT absence proof and
        # a single computable option stating every slot predicate.
        import copy

        def slot_schema(ticket_pk=1):
            return {
                "rooms": {"kind": "table", "columns": [
                    {"name": "room_code", "type": "TEXT", "pk": 1, "not_null": True},
                    {"name": "wing", "type": "TEXT", "pk": 0, "not_null": True},
                    {"name": "capacity", "type": "INTEGER", "pk": 0, "not_null": True}], "foreign_keys": []},
                "bookings": {"kind": "table", "columns": [
                    {"name": "ticket", "type": "INTEGER", "pk": ticket_pk, "not_null": False},
                    {"name": "room_ref", "type": "TEXT", "pk": 0, "not_null": True},
                    {"name": "begins", "type": "INTEGER", "pk": 0, "not_null": True},
                    {"name": "ends", "type": "INTEGER", "pk": 0, "not_null": True},
                    {"name": "troupe", "type": "TEXT", "pk": 0, "not_null": True},
                    {"name": "state", "type": "TEXT", "pk": 0, "not_null": True}],
                    "foreign_keys": [{"table": "rooms", "from": "room_ref", "to": "room_code", "id": 0, "seq": 0}]},
            }

        prompt = ("use rehearsal_diary. I'd like a room for the whole 600 to 660 slot. What's free? "
                  "Only firm bookings block time, and one that ends at 600 or starts at 660 doesn't get in the way. "
                  "Give me just room_code in alphabetical order.")
        interp_a = {
            "restated_request": "Find rooms available for 600 to 660; only firm bookings block; "
                                "endpoint-touching bookings do not conflict. Return room_code alphabetical.",
            "entity": "rooms", "measures": [], "filters": [], "group_by": [], "having": [],
            "time_range": None, "order_by": ["rooms.room_code"], "limit": None,
            "inclusion_policy": "matched_only", "tie_policy": "exact_limit",
            "tables_needed": ["rooms", "bookings"], "assumptions": [],
            "unknowns": [], "missing_facts": [], "requires_planning": True, "confidence": "high"}
        interp_b = {
            "restated_request": "Return room_code alphabetical for rooms with no firm bookings overlapping "
                                "600-660 (begins < 660 AND ends > 600).",
            "entity": "rooms", "measures": [],
            "filters": [{"column": {"table": "bookings", "column": "state"}, "operator": "=", "value": "firm",
                         "origin": "user_words", "evidence_type": "observed_value",
                         "why": "Only firm bookings block time."}],
            "group_by": [{"table": "rooms", "column": "room_code"}],
            "having": [{"aggregate": "COUNT", "column": {"table": "bookings", "column": "ticket"},
                        "operator": "=", "threshold": 0}],
            "time_range": None, "order_by": ["rooms.room_code ASC"], "limit": None,
            "inclusion_policy": "include_unmatched", "tie_policy": "exact_limit",
            "tables_needed": ["rooms", "bookings"], "assumptions": [],
            "unknowns": [{"term": "Logical filter details", "options": [
                "NOT EXISTS (bookings where room_ref = room_code AND state = 'firm' AND begins < 660 AND ends > 600)"]}],
            "missing_facts": [], "requires_planning": True, "confidence": "high"}

        def run(b=None, schema=None, request=None):
            return reconcile_node(
                {"intent": "data_question", "target_db": "rehearsal_diary", "backend": "sqlite",
                 "live_schema": schema or slot_schema(), "user_request": request or prompt,
                 "clarifications": [], "interp_a": copy.deepcopy(interp_a),
                 "interp_b": copy.deepcopy(b or interp_b)})

        def rescued(out):
            return "questions" not in out

        # INTEGER PRIMARY KEY ticket is schema-proven non-null: COUNT(ticket)=0 proves absence.
        self.assertTrue(rescued(run()), run())
        b_star = copy.deepcopy(interp_b)
        b_star["having"][0]["column"] = {"table": "bookings", "column": "*"}
        self.assertTrue(rescued(run(b_star)))
        # Nullable ticket: COUNT(ticket)=0 does not prove absence.
        self.assertFalse(rescued(run(schema=slot_schema(ticket_pk=0))))
        # Multi-option unknown is not discharged.
        b_multi = copy.deepcopy(interp_b)
        b_multi["unknowns"] = [{"term": "Logical filter details", "options": [
            "NOT EXISTS (begins < 660 AND ends > 600 and state = 'firm')", "any firm booking regardless of time"]}]
        self.assertFalse(rescued(run(b_multi)))
        # No strict slot in the request: no blanket relaxation.
        plain = ("use rehearsal_diary. Which rooms have no firm bookings? "
                 "Give me just room_code in alphabetical order.")
        self.assertFalse(rescued(run(request=plain)))

    def test_rank_companion_t4_shape_resolves_without_tie_wording(self):
        # Tie-policy-only split plus the exact-limit PK tail: auto-resolves to
        # the exact-limit reader; explicit tie wording still clarifies.
        schema = {
            "movies": {"kind": "table", "columns": [
                {"name": "movieId", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "title", "type": "TEXT", "pk": 0, "not_null": False}], "foreign_keys": []},
            "ratings": {"kind": "table", "columns": [
                {"name": "movieId", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "rating", "type": "REAL", "pk": 0, "not_null": False}],
                "foreign_keys": [{"table": "movies", "from": "movieId", "to": "movieId"}]},
        }

        def spec(tie, order):
            return {"restated_request": "Which single movie has the highest average rating among movies with at least 200 ratings?",
                    "entity": "movies",
                    "measures": [{"name": "avg_rating", "aggregate": "AVG",
                                  "column": {"table": "ratings", "column": "rating"}, "formula": ""}],
                    "filters": [], "group_by": [{"table": "movies", "column": "movieId"}],
                    "having": [{"aggregate": "COUNT", "column": {"table": "ratings", "column": "*"},
                                "operator": ">=", "threshold": 200}],
                    "time_range": None, "order_by": order, "limit": 1,
                    "inclusion_policy": "matched_only", "tie_policy": tie,
                    "tables_needed": ["movies", "ratings"], "assumptions": [], "unknowns": [],
                    "missing_facts": [], "requires_planning": False, "confidence": "high"}

        request = "Which single movie has the highest average rating among movies with at least 200 ratings?"

        def run(a, b, text):
            return reconcile_node({"intent": "data_question", "target_db": "movielens_32m", "backend": "sqlite",
                                   "live_schema": schema, "user_request": text, "clarifications": [],
                                   "interp_a": a, "interp_b": b})

        ties = spec("all_ties", ["avg_rating DESC"])
        exact = spec("exact_limit", ["avg_rating DESC", "movies.movieId ASC"])
        out = run(ties, exact, request)
        self.assertFalse(out.get("questions"), out)
        self.assertEqual(out["spec"]["tie_policy"], "exact_limit")
        self.assertEqual(out["spec"]["limit"], 1)
        self.assertIn("questions", run(ties, exact, request + " Include all ties."))

    def test_rank_companion_grouped_label_tail_resolves(self):
        # R1: an ASC plain-column tail is allowed only for a grouped entity
        # label when both specs group at the complete identity; the canonical
        # identity tail is restored by _complete_rank_order.
        import copy

        schema = {
            "customers": {"kind": "table", "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "name", "type": "TEXT", "pk": 0, "not_null": False},
                {"name": "city", "type": "TEXT", "pk": 0, "not_null": False}], "foreign_keys": []},
            "orders": {"kind": "table", "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "customer_id", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "product_id", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "quantity", "type": "INTEGER", "pk": 0, "not_null": False}],
                "foreign_keys": [{"table": "customers", "from": "customer_id", "to": "id"},
                                 {"table": "products", "from": "product_id", "to": "id"}]},
            "products": {"kind": "table", "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "price", "type": "REAL", "pk": 0, "not_null": False}], "foreign_keys": []},
        }
        request = "Which customer spent the most money in total? Include their name and total spent."

        def spec(tie, order):
            return {"restated_request": request, "entity": "customers",
                    "measures": [{"name": "total_spent", "aggregate": "SUM",
                                  "column": {"table": "orders", "column": "quantity"},
                                  "formula": "SUM(orders.quantity * products.price)"}],
                    "filters": [],
                    "group_by": [{"table": "customers", "column": "id"}, {"table": "customers", "column": "name"}],
                    "having": [], "time_range": None, "order_by": order, "limit": 1,
                    "inclusion_policy": "matched_only", "tie_policy": tie,
                    "tables_needed": ["customers", "orders", "products"], "assumptions": [], "unknowns": [],
                    "missing_facts": [], "requires_planning": False, "confidence": "high"}

        def run(a, b, text=request):
            return reconcile_node({"intent": "data_question", "target_db": "shop", "backend": "sqlite",
                                   "live_schema": schema, "user_request": text, "clarifications": [],
                                   "interp_a": copy.deepcopy(a), "interp_b": copy.deepcopy(b)})

        exact = spec("exact_limit", ["total_spent DESC"])
        labelled = spec("all_ties", ["total_spent DESC", "customers.name ASC"])
        out = run(exact, labelled)
        self.assertFalse(out.get("questions"), out)
        self.assertEqual(out["spec"]["order_by"], ["total_spent DESC", "customers.id ASC"])
        # Explicit tie wording, non-grouped extra, label DESC, different primary: clarify.
        self.assertTrue(run(exact, labelled, request + " Break ties by customer name ascending.").get("questions"))
        city = spec("all_ties", ["total_spent DESC", "customers.city ASC"])
        self.assertTrue(run(exact, city).get("questions"))
        desc = spec("all_ties", ["total_spent DESC", "customers.name DESC"])
        self.assertTrue(run(exact, desc).get("questions"))
        flipped = spec("all_ties", ["total_spent ASC", "customers.name ASC"])
        self.assertTrue(run(exact, flipped).get("questions"))

    def test_identity_fallback_and_single_reader_tie_normalization(self):
        # Candidate-13 (1): no-PK schemas fall back to the verified identity
        # recorded in group_keys; declared-PK identity is unchanged.
        from agent.nodes.reconcile import _ground_calendar_grain, _identity_pairs
        from agent.spec_bridge import bridge_spec_to_plan

        no_pk = {"movies": {"kind": "table", "columns": [
            {"name": "movieId", "type": "INTEGER", "pk": 0, "not_null": False},
            {"name": "title", "type": "TEXT", "pk": 0, "not_null": False}], "foreign_keys": []}}
        self.assertEqual(_identity_pairs(no_pk, "movies", {"movies": {"movieid"}}), {("movies", "movieId")})
        self.assertEqual(_identity_pairs(no_pk, "movies", None), set())
        with_pk = {"movies": {"kind": "table", "columns": [
            {"name": "movieId", "type": "INTEGER", "pk": 1, "not_null": True}], "foreign_keys": []}}
        self.assertEqual(_identity_pairs(with_pk, "movies", None), {("movies", "movieId")})

        # Candidate-13 (2): a lone all_ties reader on a singular highest/lowest
        # request (no tie wording, no explicit cap) normalizes to exact_limit/1
        # and bridges to verified LIMIT-1 SQL; guarded wordings stay all_ties.
        schema = {
            "movies": {"kind": "table", "columns": [
                {"name": "movieId", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "title", "type": "TEXT", "pk": 0, "not_null": False}], "foreign_keys": []},
            "ratings": {"kind": "table", "columns": [
                {"name": "movieId", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "rating", "type": "REAL", "pk": 0, "not_null": False}],
                "foreign_keys": [{"table": "movies", "from": "movieId", "to": "movieId"}]},
        }
        base = {"entity": "movies", "tie_policy": "all_ties", "limit": None,
                "measures": [{"name": "avg_rating", "aggregate": "AVG",
                              "column": {"table": "ratings", "column": "rating"}, "formula": ""}],
                "filters": [], "group_by": [{"table": "movies", "column": "movieId"}],
                "having": [{"aggregate": "COUNT", "column": {"table": "ratings", "column": "*"},
                            "operator": ">=", "threshold": 200}],
                "time_range": None, "order_by": ["avg_rating DESC"],
                "inclusion_policy": "matched_only", "tables_needed": ["movies", "ratings"],
                "assumptions": [], "unknowns": [], "missing_facts": [], "confidence": "high"}
        singular = "Which single movie has the highest average rating among movies with at least 200 ratings?"
        normalized = _ground_calendar_grain(dict(base), singular, schema)
        self.assertEqual((normalized["tie_policy"], normalized["limit"]), ("exact_limit", 1))
        state = {"intent": "data_question", "user_request": singular, "live_schema": schema,
                 "target_db": None, "backend": "sqlite", "status": "running"}
        with patch("config.NEW_FLOW", True):
            bridged = bridge_spec_to_plan({**normalized, "restated_request": singular,
                                           "group_by": [{"table": "movies", "column": "movieId"},
                                                        {"table": "movies", "column": "title"}]}, state)
        self.assertIsNotNone(bridged)
        self.assertIn("LIMIT 1", bridged["plan"][0]["verified_read_sql"])
        for text in (singular + " Include all ties.",
                     singular + " (tied for first)",
                     "Show the top 2 movies by highest average rating among movies with at least 200 ratings.",
                     "List movies ordered by average rating descending.",
                     singular + " Return exactly one row."):
            kept = _ground_calendar_grain(dict(base), text, schema)
            self.assertEqual((kept["tie_policy"], kept["limit"]), ("all_ties", None), text)

    def test_unknowns_only_tie_split_rescues_under_guards(self):
        # Candidate-15 M1: an unknowns-only ask whose grounded diffs are only
        # the tie envelope (exactly one unknown, no missing facts) reuses the
        # eligibility/rank-companion rescues and discharges the unknown.
        import copy
        from unittest.mock import patch as _patch

        from agent.nodes import reconcile as _R

        def movie_schema(pk):
            return {
                "movies": {"kind": "table", "columns": [
                    {"name": "movieId", "type": "INTEGER", "pk": pk, "not_null": True},
                    {"name": "title", "type": "TEXT", "pk": 0, "not_null": False}], "foreign_keys": []},
                "ratings": {"kind": "table", "columns": [
                    {"name": "movieId", "type": "INTEGER", "pk": 0, "not_null": False},
                    {"name": "rating", "type": "REAL", "pk": 0, "not_null": False},
                    {"name": "userId", "type": "INTEGER", "pk": 0, "not_null": False}],
                    "foreign_keys": [{"table": "movies", "from": "movieId", "to": "movieId"}]},
            }

        request = "Which single movie has the highest average rating among movies with at least 200 ratings?"

        def spec(tie, order, unknowns=None, measures=None, filters=None, limit=1, having=None):
            return {"restated_request": request, "entity": "movies",
                    "measures": measures or [{"name": "avg_rating", "aggregate": "AVG",
                                              "column": {"table": "ratings", "column": "rating"}, "formula": ""},
                                             {"name": "num_ratings", "aggregate": "COUNT",
                                              "column": {"table": "ratings", "column": "*"}, "formula": ""}],
                    "filters": filters or [],
                    "group_by": [{"table": "movies", "column": "movieId"}, {"table": "movies", "column": "title"}],
                    "having": having if having is not None else
                    [{"aggregate": "COUNT", "column": {"table": "ratings", "column": "*"},
                      "operator": ">=", "threshold": 200}],
                    "time_range": None, "order_by": order, "limit": limit,
                    "inclusion_policy": "matched_only", "tie_policy": tie,
                    "tables_needed": ["movies", "ratings"], "assumptions": [],
                    "unknowns": unknowns or [], "missing_facts": [], "requires_planning": False,
                    "confidence": "high"}

        avg_only = [{"name": "avg_rating", "aggregate": "AVG",
                     "column": {"table": "ratings", "column": "rating"}, "formula": ""}]
        exact = spec("exact_limit", ["avg_rating DESC", "movies.movieId ASC"], measures=avg_only,
                     unknowns=[{"term": "ties at the top", "options": ["exact one winner", "all tied winners"]}])
        ties = spec("all_ties", ["avg_rating DESC"], measures=copy.deepcopy(avg_only))

        def run(a, b, text=request, pk=1, verified=False):
            state = {"intent": "data_question", "user_request": text, "live_schema": movie_schema(pk),
                     "target_db": "moviesdb", "backend": "sqlite", "status": "running",
                     "interp_a": copy.deepcopy(a), "interp_b": copy.deepcopy(b)}
            if not verified:
                return reconcile_node(state)
            orig = _R._resolve_joins

            def fake(entity, referenced, sch, st, *, child_to_parent=False):
                if entity == "movies" and set(referenced) == {"ratings"}:
                    return [{"entity_table": "movies", "entity_column": "movieId",
                             "fact_table": "ratings", "fact_column": "movieId",
                             "source": "verified_key", "coverage": "sampled"}]
                return orig(entity, referenced, sch, st, child_to_parent=child_to_parent)

            with _patch.object(_R, "_resolve_joins", fake):
                return reconcile_node(state)

        out = run(exact, ties)
        self.assertFalse(out.get("questions"), out)
        self.assertEqual(out["spec"]["tie_policy"], "exact_limit")
        self.assertEqual(out["spec"]["limit"], 1)
        self.assertEqual(out["spec"]["unknowns"], [])
        verified_out = run(exact, ties, pk=0, verified=True)
        self.assertFalse(verified_out.get("questions"), verified_out)

        two_unknowns = copy.deepcopy(exact)
        two_unknowns["unknowns"].append({"term": "second", "options": ["x", "y"]})
        extra_measure = copy.deepcopy(ties)
        extra_measure["measures"] = [*extra_measure["measures"],
                                     {"name": "avg_user", "aggregate": "AVG",
                                      "column": {"table": "ratings", "column": "userId"}, "formula": ""}]
        extra_filter = copy.deepcopy(ties)
        extra_filter["filters"] = [{"column": {"table": "ratings", "column": "rating"}, "operator": ">=",
                                    "value": "4", "origin": "user_words"}]
        flipped = copy.deepcopy(ties)
        flipped["order_by"] = ["avg_rating ASC"]
        capped = copy.deepcopy(ties)
        capped["limit"] = 2
        missing = copy.deepcopy(exact)
        missing["missing_facts"] = ["some fact"]
        negatives = [
            run(exact, ties, text=request + " Include all ties."),
            run(two_unknowns, ties, pk=0),
            run(exact, extra_measure),
            run(exact, extra_filter),
            run(exact, capped),
            run(exact, flipped),
            run(missing, ties),
            run(exact, ties, pk=0),
        ]
        for out in negatives:
            self.assertTrue(out.get("questions") or not out.get("spec"), out)

    def test_explicit_month_last_day_bound_normalizes_to_half_open(self):
        # R3: same-column >=first present, a <last_day / <=last_day upper bound
        # (filter or time_range end) becomes <next-month-first; cut-off wording,
        # ISO, mid-month, missing-lower, other-month, and year-only stay intact.
        import copy

        from agent.nodes.reconcile import _ground_explicit_month

        def month_spec(upper_op, upper, lower="2026-04-01", tr_end=None):
            return {"entity": "orders",
                    "measures": [{"name": "revenue", "aggregate": "SUM", "column": None,
                                  "formula": "SUM(orders.quantity * products.price)"}],
                    "filters": [{"column": {"table": "orders", "column": "ordered_on"}, "operator": ">=",
                                 "value": lower, "origin": "user_words"},
                                {"column": {"table": "orders", "column": "ordered_on"}, "operator": upper_op,
                                 "value": upper, "origin": "user_words"}],
                    "group_by": [], "having": [],
                    "time_range": {"column": {"table": "orders", "column": "ordered_on"}, "meaning": "April 2026",
                                   "start": lower, "end": tr_end or upper},
                    "order_by": [], "limit": None, "inclusion_policy": "matched_only", "tie_policy": "exact_limit",
                    "tables_needed": ["orders", "products"], "unknowns": [], "missing_facts": [],
                    "requires_planning": False, "restated_request": "x"}

        april = "How much revenue did we make in April 2026?"
        grounded = _ground_explicit_month(month_spec("<", "2026-04-30"), april)
        self.assertEqual(grounded["filters"][1]["value"], "2026-05-01")
        self.assertEqual(grounded["time_range"]["end"], "2026-05-01")
        grounded = _ground_explicit_month(month_spec("<=", "2026-04-30"), april)
        self.assertEqual(grounded["filters"][1]["operator"], "<")
        self.assertEqual(grounded["filters"][1]["value"], "2026-05-01")
        for text, spec in (
                ("How much revenue in April 2026 before April 30?", month_spec("<", "2026-04-30")),
                ("Revenue from 2026-04-01 to 2026-04-29 in April 2026?", month_spec("<", "2026-04-30")),
                (april, month_spec("<", "2026-04-15")),
                ("Revenue in March 2026?", month_spec("<", "2026-04-30")),
                ("Revenue in April 2026 excluding April 30?", month_spec("<", "2026-04-30")),
                ("Revenue in 2026?", month_spec("<", "2026-04-30"))):
            self.assertEqual(_ground_explicit_month(copy.deepcopy(spec), text)["filters"][-1]["value"],
                             spec["filters"][-1]["value"], text)
        no_lower = month_spec("<", "2026-04-30")
        no_lower["filters"] = no_lower["filters"][1:]
        no_lower["time_range"] = {"column": {"table": "orders", "column": "ordered_on"}, "meaning": "x",
                                  "start": "", "end": "2026-04-30"}
        self.assertEqual(_ground_explicit_month(no_lower, april)["filters"][0]["value"], "2026-04-30")

        schema = {
            "customers": {"kind": "table", "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "name", "type": "TEXT", "pk": 0, "not_null": False},
                {"name": "city", "type": "TEXT", "pk": 0, "not_null": False}], "foreign_keys": []},
            "orders": {"kind": "table", "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "customer_id", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "product_id", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "quantity", "type": "INTEGER", "pk": 0, "not_null": True},
                {"name": "ordered_on", "type": "TEXT", "pk": 0, "not_null": False}],
                "foreign_keys": [{"table": "customers", "from": "customer_id", "to": "id"},
                                 {"table": "products", "from": "product_id", "to": "id"}]},
            "products": {"kind": "table", "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "price", "type": "REAL", "pk": 0, "not_null": False}], "foreign_keys": []},
        }
        out = reconcile_node({"intent": "data_question", "target_db": "shop", "backend": "sqlite",
                              "live_schema": schema,
                              "user_request": "How much revenue did we make in April 2026 before April 30?",
                              "interp_a": month_spec("<", "2026-05-01", tr_end="2026-05-01"),
                              "interp_b": month_spec("<", "2026-04-30")})
        self.assertTrue(out.get("questions") and not out.get("spec"), out)

    def test_complete_key_empty_group_side_rescues_only_under_guards(self):
        # R1 extension: empty group_by on the same entity rescues to the
        # complete-key side only with equal inclusions/tables and limit-1 or
        # shared include_unmatched; ties, secondary wording, scalar, arbitrary
        # columns, inclusion splits, primary and cap mismatches still clarify.
        import copy

        schema = {
            "customers": {"kind": "table", "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "name", "type": "TEXT", "pk": 0, "not_null": False},
                {"name": "city", "type": "TEXT", "pk": 0, "not_null": False}], "foreign_keys": []},
            "orders": {"kind": "table", "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "customer_id", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "product_id", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "quantity", "type": "INTEGER", "pk": 0, "not_null": True}],
                "foreign_keys": [{"table": "customers", "from": "customer_id", "to": "id"},
                                 {"table": "products", "from": "product_id", "to": "id"}]},
            "products": {"kind": "table", "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "price", "type": "REAL", "pk": 0, "not_null": False}], "foreign_keys": []},
        }
        request = "Which customer spent the most money in total? Include their name and total spent."

        def cust_spec(group, order, limit=1, incl="include_unmatched"):
            return {"restated_request": "Find customer who spent most", "entity": "customers",
                    "measures": [{"name": "total_spent", "aggregate": "SUM", "column": None,
                                  "formula": "SUM(orders.quantity * products.price)"}],
                    "filters": [], "group_by": [{"table": "customers", "column": c} for c in group],
                    "having": [], "time_range": None, "order_by": order, "limit": limit,
                    "inclusion_policy": incl, "tie_policy": "exact_limit",
                    "tables_needed": ["customers", "orders", "products"], "assumptions": [], "unknowns": [],
                    "missing_facts": [], "requires_planning": False, "confidence": "high"}

        def run_pair(a, b, text=request):
            return reconcile_node({"intent": "data_question", "target_db": "shop", "backend": "sqlite",
                                   "live_schema": schema, "user_request": text,
                                   "interp_a": copy.deepcopy(a), "interp_b": copy.deepcopy(b)})

        complete = cust_spec(["id", "name"], ["total_spent DESC"])
        empty = cust_spec([], ["total_spent DESC", "customers.name ASC"])
        out = run_pair(empty, complete)
        self.assertFalse(out.get("questions"), out)
        self.assertEqual(out["spec"]["group_by"],
                         [{"table": "customers", "column": "id"}, {"table": "customers", "column": "name"}])
        self.assertEqual([o.casefold() for o in out["spec"]["order_by"]],
                         ["total_spent desc", "customers.id asc"])
        self.assertEqual(out["spec"]["inclusion_policy"], "include_unmatched")
        self.assertEqual(out["spec"]["limit"], 1)

        matched = run_pair(cust_spec([], ["total_spent DESC"], incl="matched_only"),
                           cust_spec(["id", "name"], ["total_spent DESC"], incl="matched_only"))
        self.assertFalse(matched.get("questions"), matched)
        self.assertEqual(matched["spec"]["inclusion_policy"], "matched_only")

        negatives = [
            run_pair(empty, complete, request + " Include all ties."),
            run_pair(empty, complete, request + ", then by name."),
            run_pair(cust_spec([], ["total_spent DESC"], limit=None, incl="matched_only"),
                     cust_spec(["id", "name"], ["total_spent DESC"], limit=None, incl="matched_only")),
            run_pair(empty, cust_spec(["id", "city"], ["total_spent DESC"])),
            run_pair(cust_spec([], ["total_spent DESC", "customers.name ASC"], incl="matched_only"), complete),
            run_pair(cust_spec([], ["customers.name ASC"]), complete),
            run_pair(cust_spec([], ["total_spent DESC", "customers.name ASC"], limit=2), complete),
        ]
        for out in negatives:
            self.assertTrue(out.get("questions") and not out.get("spec"), out)
        # Pre-existing label-only shape still rescues via the complete-key path.
        self.assertFalse(run_pair(cust_spec(["name"], ["total_spent DESC"]), complete).get("questions"))

    def test_redundant_notnull_on_aggregated_column_rescues(self):
        # S2: a not_null filter on a column both readers aggregate with a
        # null-ignoring aggregate (AVG) cannot change the measure; known/
        # non-null wording still clarifies.
        import copy

        schema = {
            "movies": {"kind": "table", "columns": [
                {"name": "movieId", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "title", "type": "TEXT", "pk": 0, "not_null": False}], "foreign_keys": []},
            "ratings": {"kind": "table", "columns": [
                {"name": "movieId", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "rating", "type": "REAL", "pk": 0, "not_null": False}],
                "foreign_keys": [{"table": "movies", "from": "movieId", "to": "movieId"}]},
        }

        def spec(with_notnull):
            return {"restated_request": "highest average rating", "entity": "movies",
                    "measures": [{"name": "avg_rating", "aggregate": "AVG",
                                  "column": {"table": "ratings", "column": "rating"}, "formula": ""}],
                    "filters": ([{"column": {"table": "ratings", "column": "rating"}, "operator": "not_null",
                                  "value": True, "origin": "user_words"}] if with_notnull else []),
                    "group_by": [{"table": "movies", "column": "movieId"}, {"table": "movies", "column": "title"}],
                    "having": [{"aggregate": "COUNT", "column": {"table": "ratings", "column": "*"},
                                "operator": ">=", "threshold": 200}],
                    "time_range": None, "order_by": ["avg_rating DESC", "movies.movieId ASC"], "limit": 1,
                    "inclusion_policy": "matched_only", "tie_policy": "exact_limit",
                    "tables_needed": ["movies", "ratings"], "assumptions": [], "unknowns": [],
                    "missing_facts": [], "requires_planning": False, "confidence": "high"}

        def run(a, b, text):
            return reconcile_node({"intent": "data_question", "target_db": "moviesdb", "backend": "sqlite",
                                   "live_schema": schema, "user_request": text, "clarifications": [],
                                   "interp_a": copy.deepcopy(a), "interp_b": copy.deepcopy(b)})

        request = "Which single movie has the highest average rating among movies with at least 200 ratings?"
        out = run(spec(False), spec(True), request)
        self.assertFalse(out.get("questions"), out)
        self.assertTrue(run(spec(False), spec(True), request + " Only known ratings count.").get("questions"))

    def test_single_bound_between_duplicate_of_time_range_dropped(self):
        # S3: a single-bound between duplicating the time_range column/start is
        # dropped in ground_reader; two-bound and no-time_range forms stay.
        import copy

        from agent.nodes.reconcile import _ground_explicit_month

        schema = {
            "orders": {"kind": "table", "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "ordered_on", "type": "TEXT", "pk": 0, "not_null": False},
                {"name": "quantity", "type": "INTEGER", "pk": 0, "not_null": True}], "foreign_keys": []},
            "products": {"kind": "table", "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "price", "type": "REAL", "pk": 0, "not_null": False}], "foreign_keys": []},
        }
        request = "How much revenue did we make in April 2026?"

        def spec(between_value, with_range=True):
            return {"restated_request": request, "entity": "orders",
                    "measures": [{"name": "revenue", "aggregate": "SUM",
                                  "column": {"table": "orders", "column": "quantity"},
                                  "formula": "SUM(orders.quantity * products.price)"}],
                    "filters": [{"column": {"table": "orders", "column": "ordered_on"}, "operator": "between",
                                 "value": between_value, "origin": "user_words"}],
                    "group_by": [], "having": [],
                    "time_range": ({"column": {"table": "orders", "column": "ordered_on"}, "meaning": "April 2026",
                                    "start": "2026-04-01", "end": "2026-05-01"} if with_range else None),
                    "order_by": [], "limit": None, "inclusion_policy": "matched_only", "tie_policy": "exact_limit",
                    "tables_needed": ["orders", "products"], "assumptions": [], "unknowns": [],
                    "missing_facts": [], "requires_planning": False, "confidence": "high"}

        def run(a, b):
            return reconcile_node({"intent": "data_question", "target_db": "shop", "backend": "sqlite",
                                   "live_schema": schema, "user_request": request, "clarifications": [],
                                   "interp_a": copy.deepcopy(a), "interp_b": copy.deepcopy(b)})

        # The drop lives in ground_reader (not the upper-bound helper): a
        # single-bound between duplicating time_range column/start is dropped
        # there; two-bound and no-time_range forms reach diffing untouched.
        grounded = _ground_explicit_month(spec("2026-04-01"), request)
        self.assertEqual(len(grounded["filters"]), 1)
        # Pair continues through reconcile_node. The two-bound form is already
        # normalized by ground_spec_interval's pair handling (pre-existing),
        # while the single-bound duplicate is dropped by ground_reader (S3).
        half_open = spec("2026-04-01")
        half_open["filters"] = []
        self.assertFalse(run(half_open, spec("2026-04-01")).get("questions"))
        self.assertFalse(run(half_open, spec("2026-04-01|2026-05-01")).get("questions"))

    def test_tie_split_with_proven_notnull_filter_rescues(self):
        # Candidate-17 M5: a tie-policy split plus a proven-redundant NOT NULL
        # filter (AVG column aggregated by both readers) resolves to
        # exact_limit; tie wording, real filters, non-aggregated not-null,
        # unequal caps, known wording, primary and measure changes clarify.
        import copy

        schema = {
            "movies": {"kind": "table", "columns": [
                {"name": "movieId", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "title", "type": "TEXT", "pk": 0, "not_null": False},
                {"name": "genres", "type": "TEXT", "pk": 0, "not_null": False}], "foreign_keys": []},
            "movie_genres": {"kind": "table", "columns": [
                {"name": "movieId", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "genre", "type": "TEXT", "pk": 0, "not_null": False}],
                "foreign_keys": [{"table": "movies", "from": "movieId", "to": "movieId"}]},
            "ratings": {"kind": "table", "columns": [
                {"name": "userId", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "movieId", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "rating", "type": "REAL", "pk": 0, "not_null": False},
                {"name": "timestamp", "type": "INTEGER", "pk": 0, "not_null": False}],
                "foreign_keys": [{"table": "movies", "from": "movieId", "to": "movieId"}]},
        }
        request = "Among Drama movies with at least 500 ratings, which has the highest average rating?"
        genre = {"column": {"table": "movie_genres", "column": "genre"}, "operator": "=",
                 "value": "Drama", "origin": "user_words", "evidence_type": "schema_fact", "why": "Drama genre"}

        def spec(tie, filters, measures=None, order=None, limit=1):
            return {"restated_request": request, "entity": "movies",
                    "measures": measures or [{"name": "avg_rating", "aggregate": "AVG",
                                              "column": {"table": "ratings", "column": "rating"}, "formula": ""}],
                    "filters": filters,
                    "group_by": [{"table": "movies", "column": "movieId"}, {"table": "movies", "column": "title"}],
                    "having": [{"aggregate": "COUNT", "column": {"table": "ratings", "column": "*"},
                                "operator": ">=", "threshold": 500}],
                    "time_range": None, "order_by": order or ["avg_rating DESC"], "limit": limit,
                    "inclusion_policy": "matched_only", "tie_policy": tie,
                    "tables_needed": ["movies", "ratings", "movie_genres"], "assumptions": [], "unknowns": [],
                    "missing_facts": [], "requires_planning": False, "confidence": "high"}

        notnull_rating = {"column": {"table": "ratings", "column": "rating"}, "operator": "not_null",
                          "value": "", "origin": "default", "evidence_type": "schema_fact", "why": "x"}
        ties = spec("all_ties", [dict(genre)])
        exact = spec("exact_limit", [dict(genre), dict(notnull_rating)])

        def run(a, b, text=request):
            return reconcile_node({"intent": "data_question", "target_db": "moviesdb", "backend": "sqlite",
                                   "live_schema": schema, "user_request": text, "clarifications": [],
                                   "interp_a": copy.deepcopy(a), "interp_b": copy.deepcopy(b)})

        out = run(ties, exact)
        self.assertFalse(out.get("questions"), out)
        self.assertEqual(out["spec"]["tie_policy"], "exact_limit")
        self.assertEqual(out["spec"]["limit"], 1)

        comedy = copy.deepcopy(exact)
        comedy["filters"][-1] = {"column": {"table": "movie_genres", "column": "genre"}, "operator": "=",
                                 "value": "Comedy", "origin": "user_words", "evidence_type": "schema_fact", "why": "x"}
        nonagg = copy.deepcopy(exact)
        nonagg["filters"][-1] = {"column": {"table": "ratings", "column": "userId"}, "operator": "not_null",
                                 "value": "", "origin": "default", "evidence_type": "schema_fact", "why": "x"}
        capped = copy.deepcopy(exact)
        capped["limit"] = 2
        flipped = copy.deepcopy(exact)
        flipped["order_by"] = ["avg_rating ASC"]
        diff_measure = copy.deepcopy(exact)
        diff_measure["measures"] = [{"name": "sum_rating", "aggregate": "SUM",
                                     "column": {"table": "ratings", "column": "rating"}, "formula": ""}]
        negatives = [
            run(ties, exact, text=request + " Breaking ties by movieId."),
            run(ties, comedy),
            run(ties, nonagg),
            run(ties, capped),
            run(ties, diff_measure),
            run(ties, exact, text="Among Drama movies with at least 500 known ratings, "
                                  "which has the highest average rating?"),
            run(ties, flipped),
        ]
        for out in negatives:
            self.assertTrue(out.get("questions") and not out.get("spec"), out)

    def test_glossary_formula_discharges_unknown_only_on_exact_match(self):
        # S4: with grounded diffs empty, one unknown whose term/alias matches a
        # glossary entry whose formula equals the agreed material measure
        # discharges; a formula mismatch still clarifies.
        import copy

        from agent.nodes.reconcile import reconcile_deterministic

        schema = {
            "orders": {"kind": "table", "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "quantity", "type": "INTEGER", "pk": 0, "not_null": True}], "foreign_keys": []},
            "products": {"kind": "table", "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "price", "type": "REAL", "pk": 0, "not_null": False}], "foreign_keys": []},
        }
        measure = {"name": "revenue", "aggregate": "SUM", "column": {"table": "orders", "column": "quantity"},
                   "formula": "SUM(orders.quantity * products.price)"}
        base = {"restated_request": "total revenue", "entity": "orders", "measures": [measure],
                "filters": [], "group_by": [], "having": [], "time_range": None, "order_by": [],
                "limit": None, "inclusion_policy": "matched_only", "tie_policy": "exact_limit",
                "tables_needed": ["orders", "products"], "assumptions": [], "unknowns": [],
                "missing_facts": [], "requires_planning": False, "confidence": "high"}
        with_unknown = {**copy.deepcopy(base),
                        "unknowns": [{"term": "revenue", "options": ["SUM(orders.quantity * products.price)",
                                                                     "plain quantity sum"]}]}
        state = {"user_request": "What is the total revenue?", "target_db": "shop", "backend": "sqlite"}
        glossary = [{"term": "revenue", "aliases": [], "formula": "SUM(orders.quantity * products.price)"}]
        rec = reconcile_deterministic(with_unknown, copy.deepcopy(base), schema, glossary=glossary, state=state)
        self.assertEqual(rec.decision, "continue")
        self.assertEqual(rec.final_spec.unknowns, [])
        wrong = [{**glossary[0], "formula": "SUM(orders.quantity)"}]
        rec = reconcile_deterministic(copy.deepcopy(with_unknown), copy.deepcopy(base), schema,
                                     glossary=wrong, state=state)
        self.assertEqual(rec.decision, "ask_user")

    def test_planner_literal_slots_corroborated_only(self):
        # Candidate-21 C2: blank equality slots defer to planning only when the
        # other reader's literal is corroborated by exact stated requirements
        # and quoted request evidence; every deviation still clarifies.
        import copy
        import sqlite3
        from unittest.mock import patch as _patch

        from agent.spec_schemas import TaskSpec
        from db.inspector import schema_from_connection

        con = sqlite3.connect(':memory:')
        self.addCleanup(con.close)
        con.executescript("""
            CREATE TABLE jobs (job_id INTEGER PRIMARY KEY, region TEXT, state TEXT);
            CREATE TABLE charges (job_id INTEGER REFERENCES jobs, amount INTEGER, status TEXT);
        """)
        schema = schema_from_connection(con)
        question = ("For each region show every job tied for highest total charge amount. "
                    "Use state = 'completed' and status = 'cleared'. Only jobs with qualifying charges.")

        def ref(table, column):
            return dict(table=table, column=column)

        reader_a = TaskSpec(
            restated_request=question, entity='jobs', tables_needed=['jobs', 'charges'],
            requires_planning=True, confidence='high', tie_policy='all_ties',
            group_by=[ref('jobs', 'region'), ref('jobs', 'job_id')],
            measures=[dict(name='total', aggregate='SUM', column=ref('charges', 'amount'))],
            filters=[dict(column=ref(t, c), operator='=', value=v, origin='user_words')
                     for t, c, v in [('jobs', 'state', 'completed'), ('charges', 'status', 'cleared')]],
            having=[dict(aggregate='COUNT', column=ref('charges', '*'), operator='>', threshold=0)],
        ).model_dump()
        reader_b = {**copy.deepcopy(reader_a),
                    'filters': [dict(f, value='') for f in reader_a['filters']], 'having': []}

        def decide(a, b, text=question):
            with _patch('config.NEW_FLOW', True):
                return reconcile_node(dict(intent='data_question', backend='sqlite', live_schema=schema,
                                           user_request=text, interp_a=copy.deepcopy(a),
                                           interp_b=copy.deepcopy(b)))

        for a, b in ((reader_a, reader_b), (reader_b, reader_a)):
            self.assertEqual(decide(a, b), {'spec': None})
        self.assertEqual([f['value'] for f in reader_b['filters']], ['', ''])

        # Agreed material carriers (offset/result_distinct) must not be
        # discarded with the flat spec: both orders clarify instead of
        # {'spec': None}. Unequal carriers also clarify (unchanged).
        for carrier in ({'offset': 1}, {'result_distinct': 'all'}, {'result_distinct': 'distinct'},
                        {'offset': 1, 'result_distinct': 'all'}):
            for a, b in ((reader_a, reader_b), (reader_b, reader_a)):
                aa, bb = copy.deepcopy(a), copy.deepcopy(b)
                aa.update(carrier); bb.update(carrier)
                out = decide(aa, bb)
                self.assertNotEqual(out, {'spec': None}, carrier)
                self.assertTrue(out.get('questions'), (carrier, out))
        for ca, cb in (({'offset': 1}, {'offset': 2}),
                       ({'result_distinct': 'distinct'}, {'result_distinct': 'all'})):
            aa, bb = copy.deepcopy(reader_a), copy.deepcopy(reader_b)
            aa.update(ca); bb.update(cb)
            self.assertTrue(decide(aa, bb).get('questions'), (ca, cb))

        def variant(mutate):
            a, b = copy.deepcopy(reader_a), copy.deepcopy(reader_b)
            mutate(a, b)
            return decide(a, b)

        self.assertTrue(variant(lambda a, b: a['filters'][1].update(value='Cleared')).get('questions'))
        self.assertTrue(variant(lambda a, b: b['filters'].append(dict(b['filters'][0]))).get('questions'))
        self.assertTrue(variant(lambda a, b: b['filters'][1].update(origin='default')).get('questions'))
        self.assertTrue(variant(lambda a, b: a['filters'][0].update(value='open')).get('questions'))
        self.assertTrue(variant(lambda a, b: a['having'][0].update(threshold=2)).get('questions'))
        for suffix in (" Exclude pending.", " Or status = 'pending'.", " Also status = ''.",
                       " Also state = 'completed'."):
            self.assertTrue(decide(reader_a, reader_b, text=question + suffix).get('questions'), suffix)
        ambiguous = copy.deepcopy(reader_a)
        schema['jobs']['columns'].append(dict(name='status', type='TEXT'))
        self.assertTrue(decide(ambiguous, reader_b).get('questions'))
        schema['jobs']['columns'].pop()
        missing = copy.deepcopy(reader_b)
        missing['missing_facts'] = ['unknown unit']
        self.assertNotEqual(decide(reader_a, missing), {'spec': None})

    def test_formula_count_and_label_unknown_discharges(self):
        # Candidate-19 A/B: COUNT(formula) spelling of the eligibility row
        # count drops like the typed COUNT; a catalog label unknown with the
        # catalog spelling among its options discharges. Ranked/DISTINCT/
        # fact-count requests and disagreeing or non-catalog filters clarify.
        import copy

        schema = {
            "movies": {"kind": "table", "columns": [
                {"name": "movieId", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "title", "type": "TEXT", "pk": 0, "not_null": False},
                {"name": "genres", "type": "TEXT", "pk": 0, "not_null": False}], "foreign_keys": []},
            "movie_genres": {"kind": "table", "columns": [
                {"name": "movieId", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "genre", "type": "TEXT", "pk": 0, "not_null": False}],
                "foreign_keys": [{"table": "movies", "from": "movieId", "to": "movieId"}]},
            "ratings": {"kind": "table", "columns": [
                {"name": "userId", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "movieId", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "rating", "type": "REAL", "pk": 0, "not_null": False},
                {"name": "timestamp", "type": "INTEGER", "pk": 0, "not_null": False}],
                "foreign_keys": [{"table": "movies", "from": "movieId", "to": "movieId"}]},
        }
        request = "Among Drama movies with at least 500 ratings, which has the highest average rating?"
        drama = [{"column": {"table": "movie_genres", "column": "genre"}, "operator": "=",
                  "value": "Drama", "origin": "user_words", "evidence_type": "catalog_definition"}]

        def spec(measures, filters, unknowns=None, order=None):
            return {"restated_request": request, "entity": "movies", "measures": measures,
                    "filters": filters, "group_by": [{"table": "movies", "column": "movieId"}],
                    "having": [{"aggregate": "COUNT", "column": {"table": "ratings", "column": "*"},
                                "operator": ">=", "threshold": 500}],
                    "time_range": None, "order_by": order or ["avg_rating DESC"], "limit": 1,
                    "inclusion_policy": "matched_only", "tie_policy": "exact_limit",
                    "tables_needed": ["movies", "movie_genres", "ratings"], "assumptions": [],
                    "unknowns": unknowns or [], "missing_facts": [], "requires_planning": False,
                    "confidence": "high"}

        avg_only = [{"name": "avg_rating", "aggregate": "AVG",
                     "column": {"table": "ratings", "column": "rating"}, "formula": ""}]
        with_count = [*copy.deepcopy(avg_only),
                      {"name": "rating_count", "aggregate": "COUNT",
                       "column": {"table": "ratings", "column": "*"}, "formula": "COUNT(ratings.movieId)"}]

        def run(a, b, text=request):
            return reconcile_node({"intent": "data_question", "target_db": "moviesdb", "backend": "sqlite",
                                   "live_schema": schema, "user_request": text, "clarifications": [],
                                   "interp_a": copy.deepcopy(a), "interp_b": copy.deepcopy(b)})

        plain = spec(copy.deepcopy(avg_only), copy.deepcopy(drama))
        counted = spec(copy.deepcopy(with_count), copy.deepcopy(drama))
        self.assertFalse(run(plain, counted).get("questions"))
        ranked = copy.deepcopy(counted)
        ranked["order_by"] = ["avg_rating DESC", "rating_count DESC"]
        self.assertTrue(run(plain, ranked).get("questions"))
        distinct = copy.deepcopy(counted)
        distinct["measures"][1]["formula"] = "COUNT(DISTINCT ratings.movieId)"
        self.assertTrue(run(plain, distinct).get("questions"))
        fact_request = ("Among Drama movies, show the number of ratings for the movie with the "
                        "highest average rating among those with at least 500 ratings?")
        self.assertTrue(run(plain, counted, text=fact_request).get("questions"))

        unknown = [{"term": "exact genre label for Drama", "options": ["Drama", "drama", "DRAMA"]}]
        hesitant = spec(copy.deepcopy(avg_only), copy.deepcopy(drama), unknowns=copy.deepcopy(unknown))
        hesitant["group_by"] = [{"table": "movies", "column": "movieId"}, {"table": "movies", "column": "title"}]
        plain["group_by"] = copy.deepcopy(hesitant["group_by"])
        self.assertFalse(run(plain, hesitant).get("questions"))
        lower = copy.deepcopy(hesitant)
        lower["filters"] = [{**drama[0], "value": "drama"}]
        self.assertFalse(run(plain, lower).get("questions"))
        comedy = copy.deepcopy(hesitant)
        comedy["filters"] = [{**drama[0], "value": "Comedy"}]
        self.assertTrue(run(plain, comedy).get("questions"))
        non_catalog = copy.deepcopy(plain)
        non_catalog["filters"] = [{**drama[0], "evidence_type": "schema_fact"}]
        self.assertTrue(run(non_catalog, hesitant).get("questions"))
        both_hesitant = copy.deepcopy(plain)
        both_hesitant["unknowns"] = copy.deepcopy(unknown)
        self.assertTrue(run(both_hesitant, hesitant).get("questions"))

    def test_mixed_group_notnull_and_norm_entity(self):
        # Candidate-19 C/E: FK+label mixed groups rebind to the complete key
        # (non-label parent groups and non-join notnull still clarify), and
        # dotted entity labels resolve to their table's grain.
        import copy

        from agent.nodes.reconcile import _norm_entity

        schema = {
            "movies": {"kind": "table", "columns": [
                {"name": "movieId", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "title", "type": "TEXT", "pk": 0, "not_null": False},
                {"name": "genres", "type": "TEXT", "pk": 0, "not_null": False}], "foreign_keys": []},
            "ratings": {"kind": "table", "columns": [
                {"name": "movieId", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "rating", "type": "REAL", "pk": 0, "not_null": False},
                {"name": "timestamp", "type": "INTEGER", "pk": 0, "not_null": False}],
                "foreign_keys": [{"table": "movies", "from": "movieId", "to": "movieId"}]},
        }
        request = "Which single movie has the highest average rating among movies with at least 200 ratings?"

        def spec(group, filters):
            return {"restated_request": request, "entity": "movies",
                    "measures": [{"name": "avg_rating", "aggregate": "AVG",
                                  "column": {"table": "ratings", "column": "rating"}, "formula": ""}],
                    "filters": filters, "group_by": group,
                    "having": [{"aggregate": "COUNT", "column": {"table": "ratings", "column": "*"},
                                "operator": ">=", "threshold": 200}],
                    "time_range": None, "order_by": ["avg_rating DESC"], "limit": 1,
                    "inclusion_policy": "matched_only", "tie_policy": "exact_limit",
                    "tables_needed": ["movies", "ratings"], "assumptions": [], "unknowns": [],
                    "missing_facts": [], "requires_planning": False, "confidence": "high"}

        def run(a, b, text=request):
            return reconcile_node({"intent": "data_question", "target_db": "moviesdb", "backend": "sqlite",
                                   "live_schema": schema, "user_request": text, "clarifications": [],
                                   "interp_a": copy.deepcopy(a), "interp_b": copy.deepcopy(b)})

        complete = spec([{"table": "movies", "column": "movieId"}], [])
        notnull_join = [{"column": {"table": "ratings", "column": "movieId"}, "operator": "not_null",
                         "value": "", "origin": "default"}]
        mixed = spec([{"table": "ratings", "column": "movieId"}, {"table": "movies", "column": "title"}], notnull_join)
        self.assertFalse(run(complete, mixed).get("questions"))
        bad_label = spec([{"table": "ratings", "column": "movieId"}, {"table": "movies", "column": "genres"}], notnull_join)
        self.assertTrue(run(complete, bad_label).get("questions"))
        bad_nn = copy.deepcopy(mixed)
        bad_nn["filters"] = [{"column": {"table": "ratings", "column": "timestamp"}, "operator": "not_null",
                              "value": "", "origin": "default"}]
        self.assertTrue(run(complete, bad_nn).get("questions"))
        self.assertTrue(run(complete, mixed, text=request + " Only known ratings count.").get("questions"))
        self.assertEqual(_norm_entity("movies.movieId", schema), "movies")
        self.assertEqual(_norm_entity("movies.nope", schema), "movies.nope")
        self.assertEqual(_norm_entity("movies", schema), "movies")

    def test_empty_value_stated_precedence_rescue(self):
        # Candidate-19 D: winner carries the request-stated literal, loser the
        # same column/op with an empty value; without a stated literal in the
        # request, with a different winner value, or notnull-only, it clarifies.
        import copy

        schema = {
            "movies": {"kind": "table", "columns": [
                {"name": "movieId", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "title", "type": "TEXT", "pk": 0, "not_null": False}], "foreign_keys": []},
            "ratings": {"kind": "table", "columns": [
                {"name": "movieId", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "rating", "type": "REAL", "pk": 0, "not_null": False}],
                "foreign_keys": [{"table": "movies", "from": "movieId", "to": "movieId"}]},
        }
        request = "Show the top 5 movies by number of five-star ratings (rating = 5)."

        def spec(value):
            return {"restated_request": "x", "entity": "movies",
                    "measures": [{"name": "five_star_count", "aggregate": "COUNT",
                                  "column": {"table": "ratings", "column": "*"}, "formula": ""}],
                    "filters": [{"column": {"table": "ratings", "column": "rating"}, "operator": "=",
                                 "value": value, "origin": "user_words"}],
                    "group_by": [{"table": "movies", "column": "movieId"}, {"table": "movies", "column": "title"}],
                    "having": [], "time_range": None,
                    "order_by": ["five_star_count DESC", "movies.movieId ASC"], "limit": 5,
                    "inclusion_policy": "matched_only", "tie_policy": "exact_limit",
                    "tables_needed": ["movies", "ratings"], "assumptions": [], "unknowns": [],
                    "missing_facts": [], "requires_planning": False, "confidence": "high"}

        def run(a, b, text=request):
            return reconcile_node({"intent": "data_question", "target_db": "moviesdb", "backend": "sqlite",
                                   "live_schema": schema, "user_request": text, "clarifications": [],
                                   "interp_a": copy.deepcopy(a), "interp_b": copy.deepcopy(b)})

        self.assertFalse(run(spec("5"), spec("")).get("questions"))
        self.assertTrue(run(spec("5"), spec(""),
                            text="Show the top 5 movies by number of five-star ratings.").get("questions"))
        self.assertTrue(run(spec("4"), spec("")).get("questions"))
        nn_only = spec("5")
        nn_only["filters"] = [{"column": {"table": "ratings", "column": "rating"}, "operator": "not_null",
                               "value": "", "origin": "default"}]
        self.assertTrue(run(spec("5"), nn_only).get("questions"))

    def test_complete_key_grain_and_redundant_notnull_rescues(self):
        schema = {
            "movies": {"kind": "table", "columns": [
                {"name": "movieId", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "title", "type": "TEXT", "pk": 0, "not_null": False}], "foreign_keys": []},
            "ratings": {"kind": "table", "columns": [
                {"name": "movieId", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "rating", "type": "REAL", "pk": 0, "not_null": False}],
                "foreign_keys": [{"table": "movies", "from": "movieId", "to": "movieId"}]},
            "customers": {"kind": "table", "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "name", "type": "TEXT", "pk": 0, "not_null": False}], "foreign_keys": []},
            "orders": {"kind": "table", "columns": [
                {"name": "id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "customer_id", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "quantity", "type": "INTEGER", "pk": 0, "not_null": False}],
                "foreign_keys": [{"table": "customers", "from": "customer_id", "to": "id"}]},
        }

        def base(entity, group_table, measure, having=None):
            return {"restated_request": "ranked summary", "entity": entity, "measures": [measure],
                    "filters": [], "group_by": [{"table": group_table[0], "column": group_table[1]}],
                    "having": having or [], "time_range": None, "order_by": ["metric DESC"], "limit": 1,
                    "inclusion_policy": "matched_only", "tie_policy": "exact_limit",
                    "tables_needed": [entity, "ratings" if entity == "movies" else "orders"],
                    "assumptions": [], "unknowns": [], "missing_facts": [], "requires_planning": False,
                    "confidence": "high"}

        avg = {"name": "metric", "aggregate": "AVG", "column": {"table": "ratings", "column": "rating"}, "formula": ""}
        having = [{"aggregate": "COUNT", "column": {"table": "ratings", "column": "*"}, "operator": ">=", "threshold": 200}]
        complete = base("movies", ("movies", "movieId"), avg, having)
        by_fk = base("movies", ("ratings", "movieId"), avg, having)
        request = "Which single movie has the highest average rating among movies with at least 200 ratings?"

        def run(a, b, text):
            return reconcile_node({"intent": "data_question", "target_db": "movielens_32m", "backend": "sqlite",
                                   "live_schema": schema, "user_request": text, "clarifications": [],
                                   "interp_a": a, "interp_b": b})

        out = run(complete, by_fk, request)
        self.assertFalse(out.get("questions"), out)
        self.assertEqual(out["spec"]["group_by"], [{"table": "movies", "column": "movieId"}])

        # Redundant not-null on the sole fact->entity join column: inner join
        # already excludes those rows under matched_only at the complete key.
        qty = {"name": "metric", "aggregate": "SUM", "column": {"table": "orders", "column": "quantity"}, "formula": ""}
        plain = base("customers", ("customers", "id"), qty)
        plain["group_by"] = [{"table": "customers", "column": "id"}, {"table": "customers", "column": "name"}]
        plain["tables_needed"] = ["customers", "orders"]
        with_nn = {**plain, "filters": [{"column": {"table": "orders", "column": "customer_id"},
                                          "operator": "not_null", "value": True, "origin": "user_words"}]}
        cust_request = "Which customer has the highest total quantity? Show customer name and total."
        out = run(plain, with_nn, cust_request)
        self.assertFalse(out.get("questions"), out)
        self.assertIn("questions", run(plain, with_nn, cust_request + " Only known quantities count."))

    def test_parent_key_owner_predecessor_and_peak_grounding(self):
        from agent.nodes.reconcile import _ground_parent_key_owner, _ground_predecessor_comparison
        from agent.sql_constraints import concurrent_peak_requirement

        schema = {
            "rooms": {"kind": "table", "columns": [
                {"name": "room_code", "type": "TEXT", "pk": 1, "not_null": True}], "foreign_keys": []},
            "bookings": {"kind": "table", "columns": [
                {"name": "ticket", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "room_ref", "type": "TEXT", "pk": 0, "not_null": True},
                {"name": "begins", "type": "INTEGER", "pk": 0, "not_null": True},
                {"name": "ends", "type": "INTEGER", "pk": 0, "not_null": True},
                {"name": "copies", "type": "INTEGER", "pk": 0, "not_null": True}],
                "foreign_keys": [{"table": "rooms", "from": "room_ref", "to": "room_code"}]},
        }
        # B3: group_by naming the parent key under the child rebinds to the parent.
        spec = {"entity": "rooms", "tables_needed": ["rooms", "bookings"],
                "group_by": [{"table": "bookings", "column": "room_code"}]}
        grounded = _ground_parent_key_owner(spec, schema)
        self.assertEqual(grounded["group_by"], [{"table": "rooms", "column": "room_code"}])
        # Already-valid owner is untouched.
        valid = {"entity": "rooms", "tables_needed": ["rooms", "bookings"],
                 "group_by": [{"table": "rooms", "column": "room_code"}]}
        self.assertIs(_ground_parent_key_owner(valid, schema), valid)

        # P3 predecessor: explicit relative comparison becomes a nested-read plan.
        pred_spec = {"entity": "bookings", "tables_needed": ["rooms", "bookings"],
                     "group_by": [{"table": "rooms", "column": "room_code"}],
                     "filters": [{"column": {"table": "bookings", "column": "copies"}, "operator": ">",
                                  "value": "0.5 * preceding.copies", "origin": "user_words"}],
                     "assumptions": []}
        request = "Show bookings sequenced by ticket where copies exceed half the preceding copies per room."
        grounded = _ground_predecessor_comparison(pred_spec, request, schema)
        self.assertTrue(grounded["requires_planning"])
        self.assertEqual(grounded["filters"], [])
        self.assertIn("preceding", grounded["assumptions"][0]["text"])

        # P3 peak: named boundaries + peak/same-instant/distinct wording grounds the sweep.
        peak_req = ("What is the peak number of distinct rooms occupied at the same instant, "
                    "with begins inclusive and ends exclusive?")
        peak = concurrent_peak_requirement(peak_req, schema)
        self.assertIsNotNone(peak)
        self.assertIn("Peak occupancy", peak["rule"])
        self.assertIsNone(concurrent_peak_requirement(
            "What is the largest number of rooms occupied at the same instant, "
            "with begins inclusive and ends exclusive?", schema))

    def test_conditional_sum_canonicalizes_only_with_matching_guard(self):
        # C1: COALESCE(SUM(CASE WHEN <spec filter> THEN col ELSE 0 END),0) is the
        # same measure as typed SUM(col) with that filter; different columns,
        # literals, or nullable counts remain genuine differences.
        import copy

        schema = {
            "jobs": {"kind": "table", "columns": [
                {"name": "job_id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "site_id", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "state", "type": "TEXT", "pk": 0, "not_null": False}],
                "foreign_keys": [{"table": "service_sites", "from": "site_id", "to": "site_id"}]},
            "service_sites": {"kind": "table", "columns": [
                {"name": "site_id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "region", "type": "TEXT", "pk": 0, "not_null": False}], "foreign_keys": []},
            "visits": {"kind": "table", "columns": [
                {"name": "visit_id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "job_id", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "engineer_id", "type": "INTEGER", "pk": 0, "not_null": False}],
                "foreign_keys": [{"table": "jobs", "from": "job_id", "to": "job_id"}]},
            "charges": {"kind": "table", "columns": [
                {"name": "charge_id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "job_id", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "amount_cents", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "status", "type": "TEXT", "pk": 0, "not_null": False}],
                "foreign_keys": [{"table": "jobs", "from": "job_id", "to": "job_id"}]},
        }
        request = ("For every job, including those with zero visits, show only job_id, the number of visits, "
                   "and the total amount_cents of its charges with status = 'cleared'. "
                   "Use zero if there are no qualifying charges. Sort by job_id ascending.")
        cleared = {"column": {"table": "charges", "column": "status"}, "operator": "=", "value": "cleared",
                   "origin": "user_words"}

        def spec(amount_measure):
            return {"restated_request": request, "entity": "jobs",
                    "measures": [{"name": "visit_count", "aggregate": "COUNT",
                                  "column": {"table": "visits", "column": "*"}, "formula": ""}, amount_measure],
                    "filters": [dict(cleared)], "group_by": [{"table": "jobs", "column": "job_id"}],
                    "having": [], "time_range": None, "order_by": ["jobs.job_id ASC"], "limit": None,
                    "inclusion_policy": "include_unmatched", "tie_policy": "exact_limit",
                    "tables_needed": ["jobs", "visits", "charges"], "assumptions": [], "unknowns": [],
                    "missing_facts": [], "requires_planning": False, "confidence": "high"}

        typed = spec({"name": "cleared_amount", "aggregate": "SUM",
                      "column": {"table": "charges", "column": "amount_cents"}, "formula": ""})
        conditional = spec({"name": "cleared_amount", "aggregate": "SUM",
                            "column": {"table": "charges", "column": "amount_cents"},
                            "formula": "COALESCE(SUM(CASE WHEN charges.status = 'cleared' THEN charges.amount_cents ELSE 0 END), 0)"})

        def run(a, b):
            return reconcile_node({"intent": "data_question", "target_db": "field_service", "backend": "sqlite",
                                   "live_schema": schema, "user_request": request, "clarifications": [],
                                   "interp_a": copy.deepcopy(a), "interp_b": copy.deepcopy(b)})

        self.assertFalse(run(typed, conditional).get("questions"), run(typed, conditional))
        wrong_column = copy.deepcopy(typed)
        wrong_column["measures"][1] = {"name": "x", "aggregate": "SUM",
                                       "column": {"table": "charges", "column": "job_id"}, "formula": ""}
        self.assertTrue(run(typed, wrong_column).get("questions"))
        pending = copy.deepcopy(conditional)
        pending["measures"][1]["formula"] = ("COALESCE(SUM(CASE WHEN charges.status = 'pending' "
                                             "THEN charges.amount_cents ELSE 0 END), 0)")
        self.assertTrue(run(typed, pending).get("questions"))
        count_a = copy.deepcopy(typed)
        count_a["measures"] = [{"name": "n", "aggregate": "COUNT",
                                "column": {"table": "visits", "column": "*"}, "formula": ""}]
        count_b = copy.deepcopy(count_a)
        count_b["measures"] = [{"name": "n", "aggregate": "COUNT",
                                "column": {"table": "visits", "column": "engineer_id"}, "formula": ""}]
        self.assertTrue(run(count_a, count_b).get("questions"))


    def test_single_winner_verified_agreement_and_guards(self):
        # Astra 02: only fully grounded ranks resolve a singular-choice
        # unknown; unverified links, explicit ties, secondaries, planning,
        # caps, and wrong direction all stay open.
        import copy
        from unittest.mock import patch as _patch

        import config
        from agent.nodes import reconcile as _r

        request = "Which single film has the highest average score among films with at least 4 reviews?"
        schema = {"films": {"kind": "table", "foreign_keys": [], "columns": [
            {"name": "filmId", "type": "INTEGER"}, {"name": "title", "type": "TEXT"}]},
            "reviews": {"kind": "table", "foreign_keys": [], "columns": [
                {"name": "filmId", "type": "INTEGER"}, {"name": "score", "type": "REAL"}]}}
        link = {"entity_table": "films", "entity_column": "filmId", "fact_table": "reviews",
                "fact_column": "filmId", "source": "verified_key", "coverage": "sampled"}
        count = {"aggregate": "COUNT", "column": {"table": "reviews", "column": "*"}}
        clean = {"entity": "films", "restated_request": request, "tables_needed": ["films", "reviews"],
                 "measures": [{"name": "mean_score", "aggregate": "AVG",
                               "column": {"table": "reviews", "column": "score"}}],
                 "group_by": [{"table": "films", "column": "filmId"}],
                 "having": [{**count, "operator": ">=", "threshold": 4}],
                 "limit": 1, "order_by": ["mean_score DESC"], "tie_policy": "exact_limit",
                 "confidence": "high", "filters": [], "unknowns": []}
        ask = {**copy.deepcopy(clean), "unknowns": [{"term": "single film",
                                                    "options": ["Exact limit 1", "Include all tied films"]}]}

        def resolve(a, b, suffix="", verified=True, text=None):
            links = [link] if verified else None
            with _patch.object(config, "NEW_FLOW", True), \
                    _patch.object(_r, "_resolve_joins", return_value=links), \
                    _patch("agent.spec_bridge._resolve_joins", return_value=links):
                return _r.reconcile_node({"intent": "data_question", "backend": "sqlite",
                                          "live_schema": schema, "user_request": (text or request) + suffix,
                                          "interp_a": copy.deepcopy(a), "interp_b": copy.deepcopy(b)})

        for a, b in ((ask, clean), (clean, ask)):
            out = resolve(a, b)
            self.assertFalse(out.get("questions"), out)
            self.assertEqual(out["spec"]["unknowns"], [])
            self.assertEqual(out["spec"]["order_by"], ["mean_score DESC", "films.filmId ASC"])
            sql = out["plan"][0]["verified_read_sql"]
            self.assertIn("HAVING COUNT(*) >= 4", sql)
            self.assertIn('"filmId" ASC LIMIT 1', sql)
        for result in (resolve(ask, clean, verified=False),
                       resolve(ask, clean, " Include all ties."),
                       resolve(ask, clean, " Then by title."),
                       resolve(ask, {**clean, "requires_planning": True}),
                       resolve(ask, {**clean, "limit": 2}),
                       resolve(ask, {**clean, "order_by": ["mean_score ASC"]})):
            self.assertTrue(result.get("questions"), result)
        lowest = request.replace("highest", "lowest")
        self.assertTrue(resolve(ask, clean, text=lowest).get("questions"))
        with _patch("agent.spec_bridge._compile_verified_ranking", return_value=None):
            self.assertTrue(resolve(ask, clean).get("questions"))

    def test_original_tie_split_and_metric_ambiguity_survive(self):
        # Astra 02 negatives/positives around the original tie envelope:
        # ties-at-the-top unknown still resolves; metric ambiguity clarifies;
        # eligibility secondary retains the sampled complete key.
        import copy
        from unittest.mock import patch as _patch

        import config
        from agent.nodes import reconcile as _r

        request = "Which single film has the highest average score among films with at least 4 reviews?"
        schema = {"films": {"kind": "table", "foreign_keys": [], "columns": [
            {"name": "filmId", "type": "INTEGER"}, {"name": "title", "type": "TEXT"}]},
            "reviews": {"kind": "table", "foreign_keys": [], "columns": [
                {"name": "filmId", "type": "INTEGER"}, {"name": "score", "type": "REAL"}]}}
        link = {"entity_table": "films", "entity_column": "filmId", "fact_table": "reviews",
                "fact_column": "filmId", "source": "verified_key", "coverage": "sampled"}
        count = {"aggregate": "COUNT", "column": {"table": "reviews", "column": "*"}}
        clean = {"entity": "films", "restated_request": request, "tables_needed": ["films", "reviews"],
                 "measures": [{"name": "mean_score", "aggregate": "AVG",
                               "column": {"table": "reviews", "column": "score"}}],
                 "group_by": [{"table": "films", "column": "filmId"}],
                 "having": [{**count, "operator": ">=", "threshold": 4}],
                 "limit": 1, "order_by": ["mean_score DESC"], "tie_policy": "exact_limit",
                 "confidence": "high", "filters": [], "unknowns": []}
        ask = {**copy.deepcopy(clean), "unknowns": [{"term": "single film",
                                                    "options": ["Exact limit 1", "Include all tied films"]}]}

        def resolve(a, b, suffix=""):
            with _patch.object(config, "NEW_FLOW", True), \
                    _patch.object(_r, "_resolve_joins", return_value=[link]), \
                    _patch("agent.spec_bridge._resolve_joins", return_value=[link]):
                return _r.reconcile_node({"intent": "data_question", "backend": "sqlite",
                                          "live_schema": schema, "user_request": request + suffix,
                                          "interp_a": copy.deepcopy(a), "interp_b": copy.deepcopy(b)})

        tie_ask = {**ask, "unknowns": [{"term": "ties at the top",
                                        "options": ["exact one winner", "all tied winners"]}]}
        out = resolve(tie_ask, {**clean, "tie_policy": "all_ties"})
        self.assertFalse(out.get("questions"), out)
        self.assertEqual(out["spec"]["tie_policy"], "exact_limit")
        for mode in ("exact_limit", "all_ties"):
            for term in ("score", "single film"):
                ambiguous = {**ask, "unknowns": [{"term": term, "options": ["average", "maximum"]}]}
                self.assertTrue(resolve(ambiguous, {**clean, "tie_policy": mode}).get("questions"))
        ranked = {**clean, "measures": [*clean["measures"], {**count, "name": "volume"}],
                  "order_by": ["mean_score DESC", "volume DESC"]}
        tied = {**clean, "tie_policy": "all_ties"}
        self.assertTrue(resolve(ranked, tied, " Then by review volume.").get("questions"))
        for unknowns in ([], ask["unknowns"]):
            out = resolve({**ranked, "unknowns": unknowns}, tied)
            self.assertEqual(out["spec"]["order_by"], ["mean_score DESC", "films.filmId ASC"])
            self.assertEqual(out["spec"]["having"], clean["having"])
            self.assertEqual(len(out["spec"]["measures"]), 1)


def test_paraphrased_requirement_quote_dropped_not_abstained(school, scripted_model):
    # S1: an untraceable read-requirement quote is dropped (steps proceed);
    # a traceable quote with an unbound column still abstains/fails closed.
    from agent.schemas import PlanResult, ReadColumn, ReadRequirement, SqlResult, Step
    from tests.conftest import v2_interp
    from tests.test_conversation_approvals import _turn
    from tests.test_web_api import client_for, open_workspace

    request = 'Show enrollment by roll number and count every student in each group.'
    sql = 'SELECT roll_number, COUNT(*) FROM students GROUP BY roll_number ORDER BY roll_number'
    step = Step(id=1, kind='sql', description=request, target_entity='students')
    rule = ReadRequirement(quote='count all pupils per roll-number group',
                           rule='Count all rows in each roll-number group.',
                           columns=[ReadColumn(table='students', column='*')])
    model = scripted_model([*v2_interp(request), PlanResult(steps=[step], read_requirements=[rule]),
                            SqlResult(statements=[sql])])
    with client_for(model) as client:
        view = _turn(client, open_workspace(client), text='Use school. ' + request)
    run = view['run_history'][-1]
    assert run['execution_status'] == 'done', run['error']
    assert run['result_sets'][0]['rows'] == [[50, 1], [125, 1], [250, 1]]

    bad_rule = ReadRequirement(quote='count every student in each group',
                               rule='Count all rows in each roll-number group.',
                               columns=[ReadColumn(table='students', column='invented_xyz')])
    model = scripted_model([*v2_interp(request), PlanResult(steps=[step], read_requirements=[bad_rule]),
                            SqlResult(statements=[sql])])
    with client_for(model) as client:
        view = _turn(client, open_workspace(client), text='Use school. ' + request)
    run = view['run_history'][-1]
    assert run['execution_status'] != 'done', run


def test_masterfix_a13_calendar_grain_plural_and_per_stay_unbounded():
    # Candidate-23 master-fixes 03 (A13): singular highest/lowest normalizes
    # to LIMIT 1, while plural / per-group wordings stay unbounded.
    from agent.nodes.reconcile import _ground_calendar_grain

    schema = {
        "movies": {"kind": "table", "columns": [
            {"name": "movieId", "type": "INTEGER", "pk": 1, "not_null": True},
            {"name": "title", "type": "TEXT", "pk": 0, "not_null": False}], "foreign_keys": []},
        "ratings": {"kind": "table", "columns": [
            {"name": "movieId", "type": "INTEGER", "pk": 0, "not_null": False},
            {"name": "rating", "type": "REAL", "pk": 0, "not_null": False}],
            "foreign_keys": [{"table": "movies", "from": "movieId", "to": "movieId"}]},
    }
    base = {"entity": "movies", "tie_policy": "all_ties", "limit": None,
            "measures": [{"name": "avg_rating", "aggregate": "AVG",
                          "column": {"table": "ratings", "column": "rating"}, "formula": ""}],
            "filters": [], "group_by": [{"table": "movies", "column": "movieId"}],
            "having": [{"aggregate": "COUNT", "column": {"table": "ratings", "column": "*"},
                        "operator": ">=", "threshold": 200}],
            "time_range": None, "order_by": ["avg_rating DESC"],
            "inclusion_policy": "matched_only", "tables_needed": ["movies", "ratings"],
            "assumptions": [], "unknowns": [], "missing_facts": [], "confidence": "high"}
    singular = "Which movie has the highest average rating among movies with at least 200 ratings?"
    normalized = _ground_calendar_grain(dict(base), singular, schema)
    assert (normalized["tie_policy"], normalized["limit"]) == ("exact_limit", 1)
    # Patch03's new singular/plural guards live in the exact_limit branch:
    # singular which/who normalizes, plural/per/each/all wordings do not.
    exact_base = {**base, "tie_policy": "exact_limit"}
    assert _ground_calendar_grain(dict(exact_base), singular, schema)["limit"] == 1
    assert _ground_calendar_grain(dict(exact_base), "Who has the highest average rating among movies?", schema)["limit"] == 1
    for text in ("Which movies have the highest average rating?",
                 "Which movies has the highest average rating?",
                 "For each genre, which movie has the highest average rating?",
                 "Which movie has the highest average rating for each genre?",
                 "Which movie has the highest average rating among all movies?"):
        kept = _ground_calendar_grain(dict(exact_base), text, schema)
        assert kept["limit"] is None, text


if __name__ == "__main__":
    unittest.main()
