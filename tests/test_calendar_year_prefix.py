"""A redundant date prefix must not become a second interpretation."""
from unittest import TestCase
from unittest.mock import patch

import config
from agent.nodes.reconcile import reconcile_node


class TestCalendarYearPrefix(TestCase):
    def setUp(self):
        self.request = "What was the total charge of shipments in 2024?"
        self.date = {"table": "shipments", "column": "sent_at"}
        self.schema = {"shipments": {"kind": "table", "foreign_keys": [], "columns": [
            {"name": "sent_at", "type": "DATE"}, {"name": "code", "type": "TEXT"},
            {"name": "charge", "type": "REAL"}]}}
        self.period = {"column": self.date, "meaning": "2024", "start": "2024-01-01", "end": "2025-01-01"}
        self.spec = {"entity": "shipments", "tables_needed": ["shipments"], "restated_request": self.request,
                     "confidence": "high", "time_range": self.period, "filters": [],
                     "measures": [{"name": "cost", "aggregate": "SUM",
                                   "column": {"table": "shipments", "column": "charge"}}]}
        self.prefix = {"column": self.date, "operator": "like", "value": "2024%",
                       "origin": "user_words", "evidence_type": "schema_fact"}

    def reconcile(self, a, b):
        return reconcile_node({"user_request": self.request, "live_schema": self.schema,
                               "intent": "data_question", "backend": "sqlite", "interp_a": a, "interp_b": b})

    @patch.object(config, "NEW_FLOW", True)
    def test_duplicate_keeps_both_bounds_in_either_reader_order(self):
        rich = {**self.spec, "filters": [self.prefix]}
        for a, b in ((self.spec, rich), (rich, self.spec)):
            out = self.reconcile(a, b)
            self.assertEqual(out["spec"]["time_range"], self.period)
            self.assertEqual(out["spec"]["filters"], [])
            self.assertEqual(out["plan"][0]["step_source"], "spec_bridge")
            self.assertCountEqual([(p["column"], p["operator"], p["value"]) for p in out["plan"][0]["predicates"]],
                                  [("sent_at", ">=", "2024-01-01"), ("sent_at", "<", "2025-01-01")])

    def test_mixed_filters_still_ask(self):
        extra = {**self.prefix, "column": {"table": "shipments", "column": "code"}, "value": "A%"}
        plain = {**self.spec, "filters": [extra]}
        rich = {**self.spec, "filters": [extra, self.prefix]}
        self.assertTrue(self.reconcile(plain, rich).get("questions"))

    def test_material_filter_differences_still_ask(self):
        for change in ({"value": "2023%"}, {"value": "2024-05%"}, {"value": "%2024%"},
                       {"operator": "="}, {"column": {"table": "shipments", "column": "code"}},
                       {"origin": "prior_turn"}, {"evidence_type": "catalog_definition"}):
            with self.subTest(change=change):
                rich = {**self.spec, "filters": [{**self.prefix, **change}]}
                self.assertTrue(self.reconcile(self.spec, rich).get("questions"))

    def test_no_inferred_equivalence_without_matching_range(self):
        for period in (None, {**self.period, "end": "2024-11-01"}, {**self.period, "start": "2024-02-01"}):
            with self.subTest(period=period):
                rich = {**self.spec, "time_range": period, "filters": [self.prefix]}
                self.assertTrue(self.reconcile(self.spec, rich).get("questions"))

    def test_explicit_patterns_and_ambiguous_dates_still_ask(self):
        rich = {**self.spec, "filters": [self.prefix]}
        for suffix in (" Also require a prefix match.", " Use LIKE.", " Match 2024%."):
            self.request = self.spec["restated_request"] + suffix
            self.assertTrue(self.reconcile(self.spec, rich).get("questions"))
        self.request = self.spec["restated_request"]
        self.schema["shipments"]["columns"].append({"name": "received_at", "type": "DATE"})
        self.assertTrue(self.reconcile(self.spec, rich).get("questions"))
