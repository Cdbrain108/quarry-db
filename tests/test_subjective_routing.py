"""Regression tests for P1-3: subjective superlatives clarify vs. genuinely missing facts abstain."""

from __future__ import annotations

import unittest

from agent.nodes.reconcile import reconcile_deterministic

RETAIL_SCHEMA = {
    "products": {
        "kind": "table",
        "columns": [
            {"name": "id", "type": "INTEGER", "pk": 1},
            {"name": "name", "type": "TEXT", "pk": 0},
            {"name": "category", "type": "TEXT", "pk": 0},
            {"name": "price", "type": "REAL", "pk": 0},
        ],
        "foreign_keys": [],
    },
    "orders": {
        "kind": "table",
        "columns": [
            {"name": "id", "type": "INTEGER", "pk": 1},
            {"name": "product_id", "type": "INTEGER", "pk": 0},
            {"name": "customer_id", "type": "INTEGER", "pk": 0},
            {"name": "quantity", "type": "INTEGER", "pk": 0},
        ],
        "foreign_keys": [
            {"from": "product_id", "table": "products", "to": "id"},
            {"from": "customer_id", "table": "customers", "to": "id"},
        ],
    },
    "customers": {
        "kind": "table",
        "columns": [
            {"name": "id", "type": "INTEGER", "pk": 1},
            {"name": "name", "type": "TEXT", "pk": 0},
        ],
        "foreign_keys": [],
    },
}

RIDES_SCHEMA = {
    "rides": {
        "kind": "table",
        "columns": [
            {"name": "ride_id", "type": "INTEGER", "pk": 1},
            {"name": "rider_id", "type": "INTEGER", "pk": 0},
            {"name": "distance_km", "type": "REAL", "pk": 0},
            {"name": "fare", "type": "REAL", "pk": 0},
        ],
        "foreign_keys": [],
    }
}


class TestSubjectiveVsMissingFactRouting(unittest.TestCase):
    def test_subjective_best_product_clarifies_when_readers_propose_different_measures(self):
        interp_a = {
            "restated_request": "Top product by total revenue (SUM(orders.quantity * products.price))",
            "entity": "products",
            "tables_needed": ["products", "orders"],
            "measures": [{"name": "revenue", "aggregate": "SUM", "formula": "orders.quantity * products.price"}],
            "group_by": [{"table": "products", "column": "name"}],
            "order_by": ["revenue DESC"],
            "limit": 1,
            "missing_facts": ["definition of best"],
            "unknowns": [],
        }
        interp_b = {
            "restated_request": "Top product by total units sold (SUM(orders.quantity))",
            "entity": "products",
            "tables_needed": ["products", "orders"],
            "measures": [{"name": "units", "aggregate": "SUM", "column": {"table": "orders", "column": "quantity"}}],
            "group_by": [{"table": "products", "column": "name"}],
            "order_by": ["units DESC"],
            "limit": 1,
            "missing_facts": ["definition of best"],
            "unknowns": [],
        }
        rec = reconcile_deterministic(interp_a, interp_b, RETAIL_SCHEMA)
        self.assertEqual(rec.decision, "ask_user")
        self.assertGreaterEqual(len(rec.options), 2)

    def test_subjective_best_product_clarifies_via_unknowns_even_if_both_flag_missing_facts(self):
        spec = {
            "restated_request": "Best product",
            "entity": "products",
            "tables_needed": ["products", "orders"],
            "measures": [],
            "missing_facts": ["definition of best"],
            "unknowns": [
                {
                    "term": "best product",
                    "options": ["highest total revenue", "most units sold", "highest unit price"],
                }
            ],
        }
        rec = reconcile_deterministic(spec, dict(spec), RETAIL_SCHEMA)
        self.assertEqual(rec.decision, "ask_user")
        self.assertIn("highest total revenue", rec.options)
        self.assertIn("most units sold", rec.options)

    def test_subjective_top_customer_clarifies_with_unknowns(self):
        interp_a = {
            "restated_request": "Top customer",
            "entity": "customers",
            "tables_needed": ["customers", "orders"],
            "measures": [{"name": "order_count", "aggregate": "COUNT", "column": {"table": "orders", "column": "id"}}],
            "group_by": [{"table": "customers", "column": "name"}],
            "unknowns": [{"term": "top customer", "options": ["most orders placed", "highest total spend"]}],
            "missing_facts": [],
        }
        interp_b = dict(interp_a)
        rec = reconcile_deterministic(interp_a, interp_b, RETAIL_SCHEMA)
        self.assertEqual(rec.decision, "ask_user")
        self.assertEqual(rec.options, ["most orders placed", "highest total spend"])

    def test_subjective_grouped_best_product_per_category_clarifies(self):
        interp_a = {
            "restated_request": "Best product per category by unit price",
            "entity": "products",
            "tables_needed": ["products"],
            "measures": [{"name": "max_price", "aggregate": "MAX", "column": {"table": "products", "column": "price"}}],
            "group_by": [{"table": "products", "column": "category"}],
            "missing_facts": [],
            "unknowns": [],
        }
        interp_b = {
            "restated_request": "Best product per category by quantity sold",
            "entity": "products",
            "tables_needed": ["products", "orders"],
            "measures": [{"name": "units", "aggregate": "SUM", "column": {"table": "orders", "column": "quantity"}}],
            "group_by": [{"table": "products", "column": "category"}],
            "missing_facts": [],
            "unknowns": [],
        }
        rec = reconcile_deterministic(interp_a, interp_b, RETAIL_SCHEMA)
        self.assertEqual(rec.decision, "ask_user")
        self.assertGreaterEqual(len(rec.options), 2)

    def test_missing_fact_helmets_in_rides_db_abstains(self):
        spec = {
            "restated_request": "Count rides where rider wore a helmet",
            "entity": "rides",
            "tables_needed": ["rides"],
            "measures": [],
            "missing_facts": ["No helmet usage column exists in rides table."],
            "unknowns": [],
        }
        rec = reconcile_deterministic(spec, dict(spec), RIDES_SCHEMA)
        self.assertEqual(rec.decision, "cannot_answer")
        self.assertTrue(rec.missing_facts)

    def test_missing_fact_customer_phone_abstains(self):
        spec = {
            "restated_request": "List customer phone numbers",
            "entity": "customers",
            "tables_needed": ["customers"],
            "measures": [],
            "missing_facts": ["customers table has no phone column."],
            "unknowns": [],
        }
        rec = reconcile_deterministic(spec, dict(spec), RETAIL_SCHEMA)
        self.assertEqual(rec.decision, "cannot_answer")

    def test_missing_fact_with_identical_measures_and_no_unknowns_abstains(self):
        spec = {
            "restated_request": "Total profit margin per product",
            "entity": "products",
            "tables_needed": ["products"],
            "measures": [{"name": "price", "aggregate": "SUM", "column": {"table": "products", "column": "price"}}],
            "missing_facts": ["unit cost is not stored in the database, so profit margin cannot be computed."],
            "unknowns": [],
        }
        rec = reconcile_deterministic(spec, dict(spec), RETAIL_SCHEMA)
        self.assertEqual(rec.decision, "cannot_answer")


if __name__ == "__main__":
    unittest.main()
