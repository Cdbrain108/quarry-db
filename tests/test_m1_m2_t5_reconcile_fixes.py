"""Unseen-schema regression tests for tie-policy unknown resolution, numeric qualifiers, and spurious all_ties."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from agent.nodes import reconcile as _r
from agent.spec_bridge import spec_to_step
from agent.spec_schemas import ColumnRef, Filter, Measure, TaskSpec, Unknown


def _hotels_schema(*, with_pk: bool = True) -> dict:
    return {
        "hotels": {
            "kind": "table",
            "columns": [
                {"name": "hotel_id", "type": "INTEGER", "pk": 1 if with_pk else 0},
                {"name": "hotel_name", "type": "TEXT"},
            ],
            "foreign_keys": [],
        },
        "reviews": {
            "kind": "table",
            "columns": [
                {"name": "review_id", "type": "INTEGER", "pk": 1},
                {"name": "hotel_id", "type": "INTEGER"},
                {"name": "stars", "type": "INTEGER"},
                {"name": "score", "type": "REAL"},
            ],
            "foreign_keys": [{"table": "hotels", "from": "hotel_id", "to": "hotel_id"}],
        },
    }


def _shipments_schema() -> dict:
    return {
        "shipments": {
            "kind": "table",
            "columns": [
                {"name": "batch_id", "type": "INTEGER", "pk": 1},
                {"name": "lane_no", "type": "INTEGER", "pk": 2},
                {"name": "carrier_mode", "type": "TEXT"},
                {"name": "freight_charge", "type": "REAL"},
            ],
            "foreign_keys": [],
        },
    }


class TestReconcileFixesUnseenSchemas(unittest.TestCase):
    def test_agreed_single_winner_with_tie_breaking_unknown_resolves_when_pk_present(self):
        schema = _hotels_schema(with_pk=True)
        request = "Among hotels with at least 10 reviews, which has the highest average score?"
        unk = Unknown(
            term="tie-breaking for highest average score",
            options=[
                "Return all tied hotels with the same highest average score",
                "Return one arbitrarily chosen tied hotel",
            ],
        )
        base = TaskSpec(
            restated_request=request,
            entity="hotels",
            tables_needed=["hotels", "reviews"],
            measures=[Measure(name="avg_score", aggregate="AVG", column=ColumnRef(table="reviews", column="score"))],
            group_by=[ColumnRef(table="hotels", column="hotel_id"), ColumnRef(table="hotels", column="hotel_name")],
            having=[{"aggregate": "COUNT", "column": {"table": "reviews", "column": "*"}, "operator": ">=", "threshold": 10}],
            order_by=["avg_score DESC", "hotels.hotel_id ASC"],
            limit=1,
            tie_policy="exact_limit",
            confidence="high",
            unknowns=[unk],
        )
        b = base.model_copy(update={"unknowns": []})
        link = {
            "entity_table": "hotels",
            "entity_column": "hotel_id",
            "fact_table": "reviews",
            "fact_column": "hotel_id",
            "source": "verified_key",
            "coverage": "sampled",
        }
        state = {
            "intent": "data_question",
            "backend": "sqlite",
            "user_request": request,
            "live_schema": schema,
            "interp_a": base.model_dump(),
            "interp_b": b.model_dump(),
        }
        with patch("config.NEW_FLOW", True), \
                patch.object(_r, "_resolve_joins", return_value=[link]), \
                patch("agent.spec_bridge._resolve_joins", return_value=[link]):
            out = _r.reconcile_node(state)
        self.assertFalse(out.get("questions"), out)
        self.assertEqual(out["spec"]["tie_policy"], "exact_limit")
        self.assertEqual(out["spec"]["limit"], 1)
        self.assertEqual(out["spec"]["unknowns"], [])

    def test_agreed_single_winner_tie_unknown_still_clarifies_without_pk(self):
        schema = _hotels_schema(with_pk=False)
        request = "Among hotels with at least 10 reviews, which has the highest average score?"
        unk = Unknown(
            term="tie-breaking for highest average score",
            options=[
                "Return all tied hotels with the same highest average score",
                "Return one arbitrarily chosen tied hotel",
            ],
        )
        a = TaskSpec(
            restated_request=request,
            entity="hotels",
            tables_needed=["hotels", "reviews"],
            measures=[Measure(name="avg_score", aggregate="AVG", column=ColumnRef(table="reviews", column="score"))],
            group_by=[ColumnRef(table="hotels", column="hotel_id"), ColumnRef(table="hotels", column="hotel_name")],
            having=[{"aggregate": "COUNT", "column": {"table": "reviews", "column": "*"}, "operator": ">=", "threshold": 10}],
            order_by=["avg_score DESC"],
            limit=1,
            tie_policy="exact_limit",
            confidence="high",
            unknowns=[unk],
        )
        b = a.model_copy(update={"unknowns": []})
        state = {
            "intent": "data_question",
            "backend": "sqlite",
            "user_request": request,
            "live_schema": schema,
            "interp_a": a.model_dump(),
            "interp_b": b.model_dump(),
        }
        with patch("config.NEW_FLOW", True):
            out = _r.reconcile_node(state)
        self.assertTrue(out.get("questions"))

    def test_numeric_hyphenated_qualifier_filter_rescue_and_negative_controls(self):
        schema = _hotels_schema(with_pk=True)
        request = "Show the top 5 hotels by number of four-star reviews."
        a = TaskSpec(
            restated_request="Show top 5 hotels by count of 4-star reviews (stars = 4).",
            entity="hotels",
            tables_needed=["hotels", "reviews"],
            measures=[Measure(name="review_count", aggregate="COUNT", column=ColumnRef(table="reviews", column="*"))],
            filters=[Filter(column=ColumnRef(table="reviews", column="stars"), operator="=", value="4", origin="user_words")],
            group_by=[ColumnRef(table="hotels", column="hotel_id"), ColumnRef(table="hotels", column="hotel_name")],
            order_by=["review_count DESC"],
            limit=5,
            tie_policy="exact_limit",
            confidence="high",
        )
        b = a.model_copy(
            update={
                "restated_request": "Find top 5 hotels ordered by count of 4-star reviews descending.",
                "filters": [],
            }
        )
        with patch("config.NEW_FLOW", True):
            out = _r.reconcile_node({
                "intent": "data_question",
                "backend": "sqlite",
                "user_request": request,
                "live_schema": schema,
                "interp_a": a.model_dump(),
                "interp_b": b.model_dump(),
            })
        self.assertFalse(out.get("questions"), out)
        self.assertEqual(len(out["spec"]["filters"]), 1)
        self.assertEqual(out["spec"]["filters"][0]["value"], "4")

        # Negative control: bare '5 reviews' or range '4- or 5-star' must still clarify.
        for neg_req in (
            "Show top 5 hotels with at least 4 reviews.",
            "Show hotels by count of 4- or 5-star reviews.",
        ):
            with patch("config.NEW_FLOW", True):
                neg_out = _r.reconcile_node({
                    "intent": "data_question",
                    "backend": "sqlite",
                    "user_request": neg_req,
                    "live_schema": schema,
                    "interp_a": a.model_dump(),
                    "interp_b": b.model_dump(),
                })
            self.assertTrue(neg_out.get("questions"), neg_req)

    def test_unranked_spurious_all_ties_normalized_without_breaking_ranked_all_ties(self):
        schema = _shipments_schema()
        req_unranked = "Show total freight_charge by carrier mode."
        reader = TaskSpec(
            restated_request="Calculate sum of freight_charge grouped by carrier_mode.",
            entity="shipments",
            tables_needed=["shipments"],
            measures=[Measure(name="total_freight", aggregate="SUM", column=ColumnRef(table="shipments", column="freight_charge"))],
            group_by=[ColumnRef(table="shipments", column="carrier_mode")],
            order_by=[],
            limit=None,
            tie_policy="all_ties",
            confidence="high",
        ).model_dump()
        state = {
            "intent": "data_question",
            "backend": "sqlite",
            "user_request": req_unranked,
            "live_schema": schema,
            "interp_a": reader,
        }
        with patch("config.NEW_FLOW", True):
            out = _r.reconcile_node(state)
            self.assertEqual(out["spec"]["tie_policy"], "exact_limit")
            step = spec_to_step(
                {**reader, "tie_policy": "all_ties"},
                schema,
                {"intent": "data_question", "user_request": req_unranked, "live_schema": schema, "backend": "sqlite", "target_db": None},
            )
            self.assertIsNotNone(step)
            self.assertEqual(step["tie_policy"], "exact_limit")
            self.assertNotIn("DENSE_RANK", (step.get("description") or "") + (step.get("notes") or ""))

            # Positive preservation: ranked/superlative request keeps all_ties.
            req_ranked = "Which carrier mode has the highest total freight_charge?"
            ranked_spec = {**reader, "order_by": ["total_freight DESC"], "tie_policy": "all_ties"}
            ranked_step = spec_to_step(
                ranked_spec,
                schema,
                {"intent": "data_question", "user_request": req_ranked, "live_schema": schema, "backend": "sqlite", "target_db": None},
            )
            self.assertEqual(ranked_step["tie_policy"], "all_ties")
            self.assertIn("DENSE_RANK", (ranked_step.get("description") or "") + (ranked_step.get("notes") or ""))

    def test_superlative_order_by_and_formula_spacing_rescue(self):
        schema = _hotels_schema(with_pk=True)
        request = "Which hotel earned the highest average score?"
        a = TaskSpec(
            restated_request="Find hotel with highest SUM(stars * score).",
            entity="hotels",
            tables_needed=["hotels", "reviews"],
            measures=[Measure(name="total_val", aggregate="SUM", column=None, formula="SUM(reviews.stars*reviews.score)")],
            group_by=[ColumnRef(table="hotels", column="hotel_id"), ColumnRef(table="hotels", column="hotel_name")],
            order_by=["total_val DESC"],
            limit=1,
            tie_policy="exact_limit",
            confidence="high",
        ).model_dump()
        # Variant 1: whitespace diff around '*' in formula + order_by
        b_space = {**a, "measures": [{**a["measures"][0], "name": "score_sum", "formula": "SUM(reviews.stars * reviews.score)"}], "order_by": ["SUM(reviews.stars * reviews.score) DESC"]}
        with patch("config.NEW_FLOW", True):
            out_space = _r.reconcile_node({"intent": "data_question", "backend": "sqlite", "user_request": request, "live_schema": schema, "interp_a": a, "interp_b": b_space})
        self.assertFalse(out_space.get("questions"), out_space)

        # Variant 2: one reader omitted order_by completely on superlative limit=1
        b_empty = {**a, "order_by": []}
        with patch("config.NEW_FLOW", True):
            out_empty = _r.reconcile_node({"intent": "data_question", "backend": "sqlite", "user_request": request, "live_schema": schema, "interp_a": a, "interp_b": b_empty})
        self.assertFalse(out_empty.get("questions"), out_empty)

        # Negative control: opposite direction must still clarify
        b_asc = {**a, "order_by": ["total_val ASC"]}
        with patch("config.NEW_FLOW", True):
            out_asc = _r.reconcile_node({"intent": "data_question", "backend": "sqlite", "user_request": request, "live_schema": schema, "interp_a": a, "interp_b": b_asc})
        self.assertTrue(out_asc.get("questions"), out_asc)

    def test_numeric_float_literal_diff_and_entity_set_all_and_having_cross_prior_limit(self):
        schema = _hotels_schema(with_pk=True)
        # 1. Float '4.0' vs '4' in filters must reconcile cleanly
        req = "Show top 5 hotels by four-star reviews."
        a = TaskSpec(
            restated_request=req, entity="hotels", tables_needed=["hotels", "reviews"],
            measures=[Measure(name="rc", aggregate="COUNT", column=ColumnRef(table="reviews", column="*"))],
            filters=[Filter(column=ColumnRef(table="reviews", column="stars"), operator="=", value="4", origin="user_words")],
            group_by=[ColumnRef(table="hotels", column="hotel_id"), ColumnRef(table="hotels", column="hotel_name")],
            order_by=["rc DESC"], limit=5, tie_policy="exact_limit", confidence="high",
        ).model_dump()
        b = {**a, "filters": [Filter(column=ColumnRef(table="reviews", column="stars"), operator="=", value="4.0", origin="user_words").model_dump()]}
        with patch("config.NEW_FLOW", True):
            out = _r.reconcile_node({"intent": "data_question", "backend": "sqlite", "user_request": req, "live_schema": schema, "interp_a": a, "interp_b": b})
        self.assertFalse(out.get("questions"), out)

        # 2. _entity_set '' vs 'all' collapses cleanly while 'distinct' vs 'all' still clarifies
        ent_none = TaskSpec(restated_request="List hotels", entity="hotels", tables_needed=["hotels"], result_distinct=None, confidence="high").model_dump()
        ent_all = {**ent_none, "result_distinct": "all"}
        with patch("config.NEW_FLOW", True):
            out_ent = _r.reconcile_node({"intent": "data_question", "backend": "sqlite", "user_request": "List hotels sorted by name.", "live_schema": schema, "interp_a": ent_none, "interp_b": ent_all})
        self.assertFalse(out_ent.get("questions"), out_ent)

        # 3. Redundant HAVING COUNT(reviews.*) >= 1 on matched_only collapses
        hav_base = {
            **a,
            "restated_request": "For each hotel with reviews, show hotel name and average score.",
            "measures": [Measure(name="avg_score", aggregate="AVG", column=ColumnRef(table="reviews", column="score")).model_dump()],
            "filters": [], "order_by": [], "limit": None,
        }
        hav_0 = {**hav_base, "having": []}
        hav_1 = {**hav_base, "having": [{"aggregate": "COUNT", "column": {"table": "reviews", "column": "*"}, "operator": ">=", "threshold": 1}]}
        with patch("config.NEW_FLOW", True):
            out_hav = _r.reconcile_node({"intent": "data_question", "backend": "sqlite", "user_request": "For each hotel with reviews, show hotel name and average score.", "live_schema": schema, "interp_a": hav_0, "interp_b": hav_1})
        self.assertFalse(out_hav.get("questions"), out_hav)

        # 4. CROSS JOIN unaggregated group_by=[] collapses
        cj_req = "Return the Cartesian product (CROSS JOIN) of every hotel_name and stars."
        cj0 = TaskSpec(restated_request=cj_req, entity="hotels", tables_needed=["hotels", "reviews"], group_by=[], confidence="high").model_dump()
        cj1 = {**cj0, "group_by": [ColumnRef(table="hotels", column="hotel_name").model_dump(), ColumnRef(table="reviews", column="stars").model_dump()]}
        with patch("config.NEW_FLOW", True):
            out_cj = _r.reconcile_node({"intent": "data_question", "backend": "sqlite", "user_request": cj_req, "live_schema": schema, "interp_a": cj0, "interp_b": cj1})
        self.assertFalse(out_cj.get("questions"), out_cj)

        # 5. _carry_prior_refinement does NOT carry limit=1 into "List all ..." non-filter follow-up
        prior = TaskSpec(restated_request="Top hotel", entity="hotels", tables_needed=["hotels"], limit=1, tie_policy="exact_limit", order_by=["hotel_id DESC"], confidence="high").model_dump()
        follow = TaskSpec(restated_request="List all hotels with stars = 4", entity="hotels", tables_needed=["hotels", "reviews"], filters=[Filter(column=ColumnRef(table="reviews", column="stars"), operator="=", value="4", origin="user_words")], limit=None, confidence="high").model_dump()
        carried = _r._carry_prior_refinement(follow, prior, filter_only=False, request="List all hotels in that group.")
        self.assertIsNone(carried.get("limit"))

    def test_empty_result_ref_and_two_hop_fkless_and_split_and_parent_pk_hide(self):
        import sqlite3, tempfile
        from pathlib import Path
        from sqlglot import parse_one
        from sqlglot.optimizer.scope import traverse_scope
        from agent.evidence import split_subrequests
        from agent.planning.dependencies import validate_runtime_stage_binding, validate_stage_dependencies
        from agent.sql_constraints import check_read_requirements
        from db.relationships import resolve_contribution_plan

        # 1. Empty ResultRef on Step 1 normalizes to None cleanly
        step1 = {"id": 1, "kind": "sql", "result_ref": {"source_step_id": None, "source_name": "", "source_run_id": "", "column": "", "role": "", "value_type": ""}}
        _, dep_err = validate_stage_dependencies([step1])
        self.assertIsNone(dep_err)
        self.assertIsNone(step1["result_ref"])
        self.assertEqual(validate_runtime_stage_binding({"result_ref": {}}, {}), (True, None))

        # 2. split_subrequests keeps projection after 'Title: for every X show a, b, and c (filter; zero)' intact
        q = "Finance audit: for every hub show hub_name, budget_cents, and total cleared fee cents (state = 'posted'; 0 if none)."
        self.assertEqual(split_subrequests(q), [q])

        # 3. 2-hop verified M:1 chain without declared FKs (parcels -> depots -> zones)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "no_fks.db"
            c = sqlite3.connect(p)
            c.executescript("""
                CREATE TABLE zones (zone_id INTEGER PRIMARY KEY, zone_name TEXT);
                CREATE TABLE depots (depot_id INTEGER PRIMARY KEY, zone_id INTEGER, depot_name TEXT);
                CREATE TABLE parcels (parcel_id INTEGER PRIMARY KEY, depot_id INTEGER, weight REAL);
                INSERT INTO zones VALUES (1, 'North'), (2, 'South');
                INSERT INTO depots VALUES (10, 1, 'D1'), (20, 2, 'D2');
                INSERT INTO parcels VALUES (100, 10, 5.0), (101, 20, 7.5);
            """)
            c.close()
            from db.inspector import get_schema
            sch = get_schema(p)
            plan_2hop = resolve_contribution_plan(sch, "zones", "parcels", db_path=p)
            self.assertEqual(plan_2hop["outcome"], "ok")
            self.assertEqual(plan_2hop["kind"], "direct_many_to_one")
            self.assertEqual(len(plan_2hop["links"]), 2)

        # 4. Joined parent PK grouped internally when explicit Columns omits PK
        hotels_fkless = _hotels_schema(with_pk=True)
        sql = "SELECT h.hotel_name, AVG(r.score) AS avg_score FROM hotels h JOIN reviews r ON r.hotel_id = h.hotel_id GROUP BY h.hotel_id, h.hotel_name HAVING COUNT(*) >= 5 ORDER BY avg_score DESC, h.hotel_id ASC LIMIT 3"
        step = {"id": 1, "kind": "sql", "target_entity": "reviews", "expected_grain": "per_entity", "group_by": [{"table": "reviews", "column": "hotel_id"}], "aggregates": [{"table": "reviews", "column": "score", "function": "AVG"}], "having": [{"aggregate": "COUNT", "column": {"table": "reviews", "column": "*"}, "operator": ">=", "threshold": 5}], "limit": 3}
        req = "Among hotels with at least 5 reviews, show top 3. Columns: hotel_name, avg_score."
        scopes = traverse_scope(parse_one(sql, read="sqlite"))
        self.assertIsNone(check_read_requirements(scopes, hotels_fkless, {"plan": [step], "user_request": req}, step, "reviews", {"reviews", "review"}))

        # 5. Equijoined FK in plan group_by (orders.o_custkey + customer.c_name) accepts GROUP BY c.c_custkey, c.c_name on FK-less schema
        cust_fkless = {
            "customers": {"kind": "table", "columns": [{"name": "c_custkey", "type": "INTEGER", "pk": 1}, {"name": "c_name", "type": "TEXT"}], "foreign_keys": []},
            "orders": {"kind": "table", "columns": [{"name": "o_orderkey", "type": "INTEGER", "pk": 1}, {"name": "o_custkey", "type": "INTEGER"}, {"name": "o_totalprice", "type": "REAL"}], "foreign_keys": []},
        }
        sql_c = "SELECT c.c_custkey, c.c_name, SUM(o.o_totalprice) AS total FROM orders o JOIN customers c ON o.o_custkey = c.c_custkey GROUP BY c.c_custkey, c.c_name ORDER BY total DESC, c.c_custkey ASC LIMIT 3"
        step_c = {"id": 1, "kind": "sql", "target_entity": "customers", "group_by": [{"table": "customers", "column": "c_name"}, {"table": "orders", "column": "o_custkey"}], "aggregates": [{"table": "orders", "column": "o_totalprice", "function": "SUM"}], "limit": 3}
        req_c = "Top 3 customers by total order value."
        self.assertIsNone(check_read_requirements(traverse_scope(parse_one(sql_c, read="sqlite")), cust_fkless, {"plan": [step_c], "user_request": req_c}, step_c, "customers", {"customers", "customer"}))
        sql_bad_c = "SELECT c.c_name, SUM(o.o_totalprice) AS total FROM orders o JOIN customers c ON o.o_custkey = c.c_custkey GROUP BY c.c_name ORDER BY total DESC LIMIT 3"
        self.assertIsNotNone(check_read_requirements(traverse_scope(parse_one(sql_bad_c, read="sqlite")), cust_fkless, {"plan": [step_c], "user_request": req_c}, step_c, "customers", {"customers", "customer"}))

    def test_month_bounds_unmatched_conditional_pk_groupby_and_count_distinct_pk(self):
        schema = {
            "programs": {"kind": "table", "columns": [{"name": "program_id", "type": "INTEGER", "pk": 1}, {"name": "program_name", "type": "TEXT"}, {"name": "allocated_cents", "type": "INTEGER"}], "foreign_keys": []},
            "expenses": {"kind": "table", "columns": [{"name": "expense_id", "type": "INTEGER", "pk": 1}, {"name": "program_id", "type": "INTEGER"}, {"name": "state", "type": "TEXT"}, {"name": "amount_cents", "type": "INTEGER"}, {"name": "spent_on", "type": "TEXT"}], "foreign_keys": [{"table": "programs", "from": "program_id", "to": "program_id"}]},
        }
        # 1. Month bounds normalization (April 2026) across <= EOD, between EOD, and half-open time_range
        s_half = {"filters": [{"column": {"table": "expenses", "column": "spent_on"}, "operator": ">=", "value": "2026-04-01"}, {"column": {"table": "expenses", "column": "spent_on"}, "operator": "<", "value": "2026-05-01"}]}
        s_le = {"filters": [{"column": {"table": "expenses", "column": "spent_on"}, "operator": ">=", "value": "2026-04-01 00:00:00"}, {"column": {"table": "expenses", "column": "spent_on"}, "operator": "<=", "value": "2026-04-30 23:59:59"}]}
        s_bet = {"filters": [{"column": {"table": "expenses", "column": "spent_on"}, "operator": "between", "value": "2026-04-01 00:00:00|2026-04-30 23:59:59"}]}
        s_tr = {"time_range": {"column": {"table": "expenses", "column": "spent_on"}, "start": "2026-04-01", "end": "2026-04-30"}}
        self.assertEqual(_r._effective_filters(s_half), _r._effective_filters(s_le))
        self.assertEqual(_r._effective_filters(s_half), _r._effective_filters(s_bet))
        self.assertEqual(_r._effective_filters(s_half), _r._effective_filters(s_tr))

        # 2. include_unmatched conditional SUM(CASE WHEN state = 'posted' ...) vs flat SUM + child filter
        base_unmatched = TaskSpec(
            restated_request="Show every program with posted expense total.",
            entity="programs",
            tables_needed=["programs", "expenses"],
            group_by=[ColumnRef(table="programs", column="program_id"), ColumnRef(table="programs", column="program_name")],
            inclusion_policy="include_unmatched",
            confidence="high",
        ).model_dump()
        cond_a = {**base_unmatched, "filters": [], "measures": [Measure(name="posted_total", aggregate="SUM", formula="SUM(CASE WHEN expenses.state = 'posted' THEN expenses.amount_cents ELSE 0 END)").model_dump()]}
        flat_b = {**base_unmatched, "filters": [Filter(column=ColumnRef(table="expenses", column="state"), operator="=", value="posted", origin="user_words").model_dump()], "measures": [Measure(name="posted_total", aggregate="SUM", column=ColumnRef(table="expenses", column="amount_cents")).model_dump()]}
        with patch("config.NEW_FLOW", True):
            out_um = _r.reconcile_node({"intent": "data_question", "backend": "sqlite", "user_request": "For every program show program name and total posted expenses (0 if none).", "live_schema": schema, "interp_a": cond_a, "interp_b": flat_b})
        self.assertFalse(out_um.get("questions"), out_um)

        # 3. PK-complete group_by sets with extra functional entity columns collapse
        gb_a = {**cond_a, "group_by": [ColumnRef(table="programs", column="program_id").model_dump(), ColumnRef(table="programs", column="program_name").model_dump()]}
        gb_b = {**cond_a, "group_by": [*gb_a["group_by"], ColumnRef(table="programs", column="allocated_cents").model_dump()]}
        with patch("config.NEW_FLOW", True):
            out_gb = _r.reconcile_node({"intent": "data_question", "backend": "sqlite", "user_request": "For every program show program name, allocated_cents, and total posted expenses.", "live_schema": schema, "interp_a": gb_a, "interp_b": gb_b})
        self.assertFalse(out_gb.get("questions"), out_gb)

        # 4. COUNT_DISTINCT(entity.pk) vs COUNT(*) on sole entity collapses
        cd_a = TaskSpec(restated_request="How many programs?", entity="programs", tables_needed=["programs"], measures=[Measure(name="n", aggregate="COUNT_DISTINCT", column=ColumnRef(table="programs", column="program_id"))], confidence="high").model_dump()
        cd_b = {**cd_a, "measures": [Measure(name="n", aggregate="COUNT", column=ColumnRef(table="programs", column="*")).model_dump()]}
        with patch("config.NEW_FLOW", True):
            out_cd = _r.reconcile_node({"intent": "data_question", "backend": "sqlite", "user_request": "How many programs exist?", "live_schema": schema, "interp_a": cd_a, "interp_b": cd_b})
        self.assertFalse(out_cd.get("questions"), out_cd)

    def test_ground_metric_entities_two_hop_and_mentioned_disambiguation(self):
        from agent.nodes.planner import _ground_metric_entities
        from agent.schemas import PlanResult, Step

        multi_schema = {
            "regions": {"kind": "table", "columns": [{"name": "r_id", "type": "INTEGER", "pk": 1}, {"name": "r_name", "type": "TEXT"}], "foreign_keys": []},
            "hubs": {"kind": "table", "columns": [{"name": "h_id", "type": "INTEGER", "pk": 1}, {"name": "r_id", "type": "INTEGER"}], "foreign_keys": [{"table": "regions", "from": "r_id", "to": "r_id"}]},
            "clients": {"kind": "table", "columns": [{"name": "c_id", "type": "INTEGER", "pk": 1}, {"name": "r_id", "type": "INTEGER"}], "foreign_keys": [{"table": "regions", "from": "r_id", "to": "r_id"}]},
            "bookings": {"kind": "table", "columns": [{"name": "b_id", "type": "INTEGER", "pk": 1}, {"name": "c_id", "type": "INTEGER"}], "foreign_keys": [{"table": "clients", "from": "c_id", "to": "c_id"}]},
            "items": {
                "kind": "table",
                "columns": [{"name": "i_id", "type": "INTEGER", "pk": 1}, {"name": "h_id", "type": "INTEGER"}, {"name": "b_id", "type": "INTEGER"}, {"name": "val", "type": "REAL"}],
                "foreign_keys": [{"table": "hubs", "from": "h_id", "to": "h_id"}, {"table": "bookings", "from": "b_id", "to": "b_id"}],
            },
        }
        base_step = Step(id=1, kind="sql", target_entity="regions", description="Sum val by region", aggregates=[{"table": "items", "column": "val", "function": "SUM"}])
        # 1. Single 2-hop declared M:1 chain (bookings -> clients -> regions)
        book_step = Step(id=1, kind="sql", target_entity="regions", description="Bookings by region", aggregates=[{"table": "bookings", "column": "b_id", "function": "COUNT"}])
        plan_b = [book_step.model_dump()]
        res_b, err_b = _ground_metric_entities(PlanResult(requested_entity="regions", steps=[book_step]), plan_b, {"user_request": "Count bookings per region"}, multi_schema, [], lambda e, f: None)
        self.assertIsNone(err_b)
        self.assertTrue(plan_b[0].get("contribution_proof", {}).get("kind") == "direct_many_to_one")

        # 2. Ambiguous multi-path FK (items->hubs->regions vs items->bookings->clients->regions) resolves iff hub mentioned
        plan_m = [base_step.model_dump()]
        _, err_amb = _ground_metric_entities(PlanResult(requested_entity="regions", steps=[base_step]), plan_m, {"user_request": "Total item val by region"}, multi_schema, [], lambda e, f: None)
        self.assertIsNotNone(err_amb)
        plan_ok = [base_step.model_dump()]
        _, err_ok = _ground_metric_entities(PlanResult(requested_entity="regions", steps=[base_step]), plan_ok, {"user_request": "Total item val by hub region"}, multi_schema, [], lambda e, f: None)
        self.assertIsNone(err_ok)
        self.assertEqual(len(plan_ok[0].get("metric_relationships", [])) + len(plan_ok[0].get("required_joins", [])), 2)

    def test_db_prefix_impl_gap_empty_reqs_arith_unwrap_and_formula_order(self):
        from sqlglot import parse_one
        from sqlglot.optimizer.scope import traverse_scope
        from agent.contracts.gaps import is_spurious_gap_complaint
        from agent.evidence import resolve_table_name
        from agent.planning.dependencies import assign_read_requirements_to_steps
        from agent.sql_constraints import check_read_requirements

        sch = {
            "bookings": {"kind": "table", "columns": [{"name": "id", "type": "INTEGER", "pk": 1}, {"name": "begins", "type": "INTEGER"}, {"name": "ends", "type": "INTEGER"}], "foreign_keys": []},
            "rooms": {"kind": "table", "columns": [{"name": "room_code", "type": "TEXT", "pk": 1}, {"name": "capacity", "type": "INTEGER"}], "foreign_keys": []},
        }
        # 1. Single-DB db.table prefix resolution without stripping column qualifiers
        self.assertEqual(resolve_table_name("kiln_ops.rooms", sch), "rooms")
        self.assertIsNone(resolve_table_name("rooms.room_code", sch))

        # 2. Planning-capability note in missing_facts treated as spurious when schema has columns
        self.assertTrue(is_spurious_gap_complaint(
            ["We cannot express the combined existence-in-two-months plus absence-in-April as a flat filter set; this requires planning."],
            sch,
            "Show editions released in May and June with none in April.",
        ))

        # 3. Empty/ungrounded requirements allow multi-step plans while grounded multi-step still requires result_ref
        multi = [{"id": 1, "kind": "sql"}, {"id": 2, "kind": "sql"}]
        self.assertEqual(assign_read_requirements_to_steps(multi, [], sch, ["q"], lambda c, s, **kw: c), (True, None))
        ok_req, err_req = assign_read_requirements_to_steps(
            multi,
            [{"quote": "q", "columns": [{"table": "rooms", "column": "room_code"}]}],
            sch,
            ["q"],
            lambda c, s, **kw: c,
        )
        self.assertFalse(ok_req)
        self.assertIn("dependency edge", err_req or "")

        # 4. COALESCE(SUM(ends - begins), 0) under include_unmatched matches SUM(ends - begins)
        spec_a = {"tables_needed": ["bookings", "rooms"], "inclusion_policy": "include_unmatched"}
        self.assertEqual(
            _r._measure_key({"aggregate": "SUM", "formula": "COALESCE(SUM(bookings.ends - bookings.begins), 0)"}, spec_a, sch),
            _r._measure_key({"aggregate": "SUM", "formula": "ends - begins"}, spec_a, sch),
        )

        # 5. formula_order_by validates direction & computed alias vs wrong column; unrequested sort key 2 ignored when spec has 1
        step_f = {
            "id": 1, "kind": "sql", "target_entity": "rooms",
            "group_by": [{"table": "rooms", "column": "room_code"}],
            "formula_order_by": [{"alias": "net_val", "formula": "SUM(bookings.ends - bookings.begins)", "direction": "DESC"}],
            "order_by": [
                {"table": "bookings", "column": "ends", "function": "SUM", "direction": "DESC"},
                {"table": "rooms", "column": "room_code", "direction": "DESC"},
            ],
        }
        spec_single = {"order_by": ["total DESC"]}
        sql_ok = "SELECT r.room_code, SUM(b.ends - b.begins) AS net_val FROM rooms r JOIN bookings b ON r.room_code = b.id GROUP BY r.room_code ORDER BY net_val DESC"
        sql_bad = "SELECT r.room_code, SUM(b.ends - b.begins) AS net_val FROM rooms r JOIN bookings b ON r.room_code = b.id GROUP BY r.room_code ORDER BY r.room_code ASC"
        self.assertIsNone(check_read_requirements(traverse_scope(parse_one(sql_ok, read="sqlite")), sch, {"plan": [step_f], "spec": spec_single, "user_request": "Show rooms ordered by highest net_val"}, {**step_f, "order_by": []}, "rooms", {"rooms"}))
        self.assertIsNotNone(check_read_requirements(traverse_scope(parse_one(sql_bad, read="sqlite")), sch, {"plan": [step_f], "spec": spec_single, "user_request": "Show rooms ordered by highest net_val"}, {**step_f, "order_by": []}, "rooms", {"rooms"}))

    def test_between_comma_inner_coalesce_gaps_ties_division_and_constraints(self):
        from sqlglot import parse_one
        from sqlglot.optimizer.scope import traverse_scope
        from agent.contracts.equivalence import resolve_secondary_order_and_ties
        from agent.contracts.gaps import is_spurious_gap_complaint
        from agent.sql_constraints import check_read_requirements, requested_group_minimums

        sch = {
            "programs": {
                "kind": "table",
                "columns": [
                    {"name": "id", "type": "INTEGER", "pk": 1},
                    {"name": "name", "type": "TEXT"},
                    {"name": "allocated_cents", "type": "INTEGER"},
                ],
                "foreign_keys": [],
            },
            "expenses": {
                "kind": "table",
                "columns": [
                    {"name": "id", "type": "INTEGER", "pk": 1},
                    {"name": "program_id", "type": "INTEGER"},
                    {"name": "state", "type": "TEXT"},
                    {"name": "amount_cents", "type": "INTEGER"},
                    {"name": "posted_on", "type": "TEXT"},
                ],
                "foreign_keys": [{"from": "program_id", "table": "programs", "to": "id"}],
            },
        }
        # 1. BETWEEN with comma, brackets, and '..' normalizes identically to >= and <
        f_comma = _r._effective_filters({"filters": [{"column": {"table": "expenses", "column": "posted_on"}, "operator": "between", "value": "2026-09-01, 2026-10-01"}]})
        f_brack = _r._effective_filters({"filters": [{"column": {"table": "expenses", "column": "posted_on"}, "operator": "between", "value": "[2026-09-01, 2026-10-01)"}]})
        f_pair = _r._effective_filters({"filters": [{"column": {"table": "expenses", "column": "posted_on"}, "operator": ">=", "value": "2026-09-01"}, {"column": {"table": "expenses", "column": "posted_on"}, "operator": "<", "value": "2026-10-01"}]})
        self.assertEqual(f_comma, f_pair)
        self.assertEqual(f_brack, f_pair)

        # 2. SUM(COALESCE(x - y, 0)) under include_unmatched matches SUM(x - y)
        sp_um = {"tables_needed": ["expenses"], "inclusion_policy": "include_unmatched"}
        self.assertEqual(
            _r._measure_key({"aggregate": "SUM", "formula": "SUM(COALESCE(amount_cents - id, 0))"}, sp_um, sch),
            _r._measure_key({"aggregate": "SUM", "formula": "SUM(expenses.amount_cents - expenses.id)"}, sp_um, sch),
        )

        # 3. Two-step CTE/subquery gap notes & prior sample notes are spurious when columns exist
        self.assertTrue(is_spurious_gap_complaint(
            ["This spec requires a two-step calculation and cannot be expressed as a flat GROUP BY without a subquery or CTE."],
            sch,
            "Which programs are above average?",
        ))
        self.assertTrue(is_spurious_gap_complaint(
            ["The exact average value is not provided in the prior_run result (only top 10 sample rows are shown)."],
            sch,
            "Which programs are above average?",
        ))

        # 4. R1 grouped entity label tie-breakers converge; ungrouped entity attributes stay rejected
        a = {"entity": "programs", "limit": 1, "group_by": [{"table": "programs", "column": "id"}, {"table": "programs", "column": "name"}], "order_by": ["total DESC"]}
        b = {"entity": "programs", "limit": 1, "group_by": [{"table": "programs", "column": "id"}, {"table": "programs", "column": "name"}], "order_by": ["total DESC", "programs.name ASC"]}
        b_ungrouped = {"entity": "programs", "limit": 1, "group_by": [{"table": "programs", "column": "id"}, {"table": "programs", "column": "name"}], "order_by": ["total DESC", "programs.allocated_cents ASC"]}
        from agent.spec_schemas import Difference
        resc = resolve_secondary_order_and_ties(
            a, b, [Difference(field="order_by", reader_a="a", reader_b="b", changes_rows=True)],
            "Which program has the highest total?", sch,
            norm_order_fn=_r._norm_order_item, grounded_order_fn=_r.grounded_order_by,
            norm_tie_fn=_r._norm_tie_policy, identity_pairs_fn=_r._identity_pairs,
            resolve_table_fn=_r.resolve_table_name,
        )
        self.assertIsNotNone(resc)
        self.assertIsNone(resolve_secondary_order_and_ties(
            a, b_ungrouped, [Difference(field="order_by", reader_a="a", reader_b="b", changes_rows=True)],
            "Which program has the highest total?", sch,
            norm_order_fn=_r._norm_order_item, grounded_order_fn=_r.grounded_order_by,
            norm_tie_fn=_r._norm_tie_policy, identity_pairs_fn=_r._identity_pairs,
            resolve_table_fn=_r.resolve_table_name,
        ))

        # 4b. Anaphoric prior_turn filter rescue & omitted COUNT rescue on 'highest number of'
        st_anaphor = {
            "intent": "data_question", "target_db": "grants", "backend": "sqlite",
            "live_schema": sch, "user_request": "name top 5 expenses of their by amount_cents",
            "clarifications": [],
            "prior_run": {"result_bindings": {"sample_rows": [{"id": 7, "name": "Solar"}]}},
            "interp_a": {
                "restated_request": "Top 5 expenses by amount", "entity": "expenses",
                "measures": [], "filters": [], "group_by": [], "having": [], "time_range": None,
                "order_by": ["amount_cents DESC"], "limit": 5, "inclusion_policy": "matched_only",
                "tie_policy": "exact_limit", "tables_needed": ["expenses"],
                "assumptions": [], "unknowns": [], "missing_facts": [], "requires_planning": False, "confidence": "high",
            },
            "interp_b": {
                "restated_request": "Top 5 expenses for Solar", "entity": "expenses",
                "measures": [],
                "filters": [{"column": {"table": "programs", "column": "name"}, "operator": "=", "value": "Solar", "origin": "prior_turn", "evidence_type": "observed_value", "why": ""}],
                "group_by": [], "having": [], "time_range": None,
                "order_by": ["amount_cents DESC"], "limit": 5, "inclusion_policy": "matched_only",
                "tie_policy": "exact_limit", "tables_needed": ["expenses", "programs"],
                "assumptions": [], "unknowns": [], "missing_facts": [], "requires_planning": False, "confidence": "high",
            },
        }
        out_an = _r.reconcile_node(st_anaphor)
        self.assertFalse(out_an.get("questions"), out_an)
        self.assertEqual(out_an["spec"]["filters"][0]["value"], "Solar")
        # Hallucinated prior_turn value must NOT be auto-accepted
        st_bad_an = {**st_anaphor, "interp_b": {**st_anaphor["interp_b"], "filters": [{"column": {"table": "programs", "column": "name"}, "operator": "=", "value": "Hallucinated", "origin": "prior_turn", "evidence_type": "observed_value", "why": ""}]}}
        self.assertTrue(_r.reconcile_node(st_bad_an).get("questions"))

        st_most = {
            "intent": "data_question", "target_db": "grants", "backend": "sqlite",
            "live_schema": sch, "user_request": "Which program has the highest number of expenses?",
            "clarifications": [],
            "interp_a": {
                "restated_request": "Program with highest expense count", "entity": "programs",
                "measures": [{"name": "cnt", "aggregate": "COUNT", "column": {"table": "expenses", "column": "id"}, "formula": ""}],
                "filters": [], "group_by": [{"table": "programs", "column": "id"}], "having": [], "time_range": None,
                "order_by": ["cnt DESC"], "limit": 1, "inclusion_policy": "matched_only",
                "tie_policy": "exact_limit", "tables_needed": ["programs", "expenses"],
                "assumptions": [], "unknowns": [], "missing_facts": [], "requires_planning": False, "confidence": "high",
            },
            "interp_b": {
                "restated_request": "Program with most expenses", "entity": "programs",
                "measures": [],
                "filters": [], "group_by": [{"table": "programs", "column": "id"}], "having": [], "time_range": None,
                "order_by": [], "limit": 1, "inclusion_policy": "matched_only",
                "tie_policy": "exact_limit", "tables_needed": ["programs", "expenses"],
                "assumptions": [], "unknowns": [], "missing_facts": [], "requires_planning": False, "confidence": "high",
            },
        }
        out_most = _r.reconcile_node(st_most)
        self.assertFalse(out_most.get("questions"), out_most)
        self.assertEqual(len(out_most["spec"]["measures"]), 1)

        # 4c. NONE-aggregate alias maps in _norm_order_item; silent filter-drop on anaphoric subrequest bounces to planner
        sp_alias_a = {"measures": [{"name": "score_val", "aggregate": "NONE", "column": {"table": "expenses", "column": "amount_cents"}}]}
        sp_alias_b = {"measures": [{"name": "val", "aggregate": "NONE", "column": {"table": "expenses", "column": "amount_cents"}}]}
        self.assertEqual(_r._norm_order_item("score_val DESC", sp_alias_a, sch), _r._norm_order_item("val DESC", sp_alias_b, sch))
        st_drop = {
            "intent": "data_question", "target_db": "grants", "backend": "sqlite",
            "live_schema": sch, "user_request": "name top 5 expenses of their by amount_cents",
            "clarifications": [],
            "subrequest_results": [{"run_id": "sub-0", "status": "done"}],
            "prior_run": {"result_bindings": {"sample_rows": [{"id": 7, "name": "Solar"}]}},
            "interp_a": {
                "restated_request": "Top 5 expenses overall", "entity": "expenses",
                "measures": [], "filters": [], "group_by": [], "having": [], "time_range": None,
                "order_by": ["amount_cents DESC"], "limit": 5, "inclusion_policy": "matched_only",
                "tie_policy": "exact_limit", "tables_needed": ["expenses"],
                "assumptions": [], "unknowns": [], "missing_facts": [], "requires_planning": False, "confidence": "high",
            },
            "interp_b": None,
        }
        self.assertEqual(_r.reconcile_node(st_drop), {"spec": None})

        # 4d. Singular superlative {None, all_ties} vs {1, exact_limit} resolves cleanly; numeric string FK filter matches int SQL
        st_lim = {
            "intent": "data_question", "target_db": "grants", "backend": "sqlite",
            "live_schema": sch, "user_request": "Which program has the highest total?",
            "clarifications": [],
            "interp_a": {
                "restated_request": "Program with highest total", "entity": "programs",
                "measures": [{"name": "total", "aggregate": "SUM", "column": {"table": "expenses", "column": "amount_cents"}, "formula": ""}],
                "filters": [], "group_by": [{"table": "programs", "column": "id"}], "having": [], "time_range": None,
                "order_by": ["total DESC"], "limit": None, "inclusion_policy": "matched_only",
                "tie_policy": "all_ties", "tables_needed": ["programs", "expenses"],
                "assumptions": [], "unknowns": [], "missing_facts": [], "requires_planning": False, "confidence": "high",
            },
            "interp_b": {
                "restated_request": "Top program by total", "entity": "programs",
                "measures": [{"name": "total", "aggregate": "SUM", "column": {"table": "expenses", "column": "amount_cents"}, "formula": ""}],
                "filters": [], "group_by": [{"table": "programs", "column": "id"}], "having": [], "time_range": None,
                "order_by": ["total DESC"], "limit": 1, "inclusion_policy": "matched_only",
                "tie_policy": "exact_limit", "tables_needed": ["programs", "expenses"],
                "assumptions": [], "unknowns": [], "missing_facts": [], "requires_planning": False, "confidence": "high",
            },
        }
        out_lim = _r.reconcile_node(st_lim)
        self.assertFalse(out_lim.get("questions"), out_lim)
        self.assertEqual(out_lim["spec"]["limit"], 1)
        sql_fk_num = "SELECT e.amount_cents FROM expenses e JOIN programs p ON p.id = e.program_id WHERE p.id = 7"
        step_fk_str = {
            "id": 1, "kind": "sql", "target_entity": "expenses",
            "predicates": [{"table": "expenses", "column": "program_id", "operator": "=", "value": "7"}],
        }
        self.assertIsNone(check_read_requirements(
            traverse_scope(parse_one(sql_fk_num, read="sqlite")), sch,
            {"plan": [step_fk_str], "user_request": "Show expenses for program 7"},
            step_fk_str, "expenses", {"expenses"},
        ))

        # 5. Relational division "at least one expense in every ..." is not a flat HAVING COUNT(*) >= 1
        self.assertEqual(list(requested_group_minimums("Find programs with at least one expense in every state.", sch)), [])
        self.assertEqual(list(requested_group_minimums("Find programs with at least 2 expenses.", sch)), [("expenses", 2)])

        # 6. GROUP BY covering all projected columns satisfies result_distinct='distinct'
        sql_grp = "SELECT p.name FROM programs p GROUP BY p.name"
        self.assertIsNone(check_read_requirements(
            traverse_scope(parse_one(sql_grp, read="sqlite")), sch,
            {"plan": [{"id": 1, "kind": "sql", "target_entity": "programs", "result_distinct": "distinct"}], "user_request": "List distinct program names"},
            {"id": 1, "kind": "sql", "target_entity": "programs", "result_distinct": "distinct"}, "programs", {"programs"},
        ))

        # 7. LEFT JOIN ... ON filter scoped to summed alias satisfies ranked_sum input filter, and missing filter still fails
        sql_lj = (
            "SELECT p.name, COALESCE(SUM(e.amount_cents), 0) - p.allocated_cents AS overspent "
            "FROM programs p LEFT JOIN expenses e ON e.program_id = p.id AND e.state = 'posted' "
            "GROUP BY p.id, p.name, p.allocated_cents "
            "HAVING COALESCE(SUM(e.amount_cents), 0) > p.allocated_cents ORDER BY SUM(e.amount_cents) DESC"
        )
        sql_lj_bad = (
            "SELECT p.name, COALESCE(SUM(e.amount_cents), 0) - p.allocated_cents AS overspent "
            "FROM programs p LEFT JOIN expenses e ON e.program_id = p.id "
            "GROUP BY p.id, p.name, p.allocated_cents "
            "HAVING COALESCE(SUM(e.amount_cents), 0) > p.allocated_cents ORDER BY SUM(e.amount_cents) DESC"
        )
        step_lj = {
            "id": 1, "kind": "sql", "target_entity": "programs",
            "predicates": [{"table": "expenses", "column": "state", "operator": "=", "value": "posted"}],
            "aggregates": [{"table": "expenses", "column": "amount_cents", "function": "SUM"}],
            "group_by": [{"table": "programs", "column": "id"}, {"table": "programs", "column": "name"}],
            "having": [{"aggregate": "SUM", "column": {"table": "expenses", "column": "amount_cents"}, "operator": ">", "threshold": 0}],
            "order_by": [{"table": "expenses", "column": "amount_cents", "function": "SUM", "direction": "DESC"}],
        }
        self.assertIsNone(check_read_requirements(
            traverse_scope(parse_one(sql_lj, read="sqlite")), sch,
            {"plan": [step_lj], "user_request": "Programs whose posted expense sum exceeds allocated amount, ordered descending"},
            {**step_lj, "having": []}, "programs", {"programs"},
        ))
        self.assertIsNotNone(check_read_requirements(
            traverse_scope(parse_one(sql_lj_bad, read="sqlite")), sch,
            {"plan": [step_lj], "user_request": "Programs whose posted expense sum exceeds allocated amount, ordered descending"},
            {**step_lj, "having": []}, "programs", {"programs"},
        ))

        sql_csum = (
            "SELECT p.name, "
            "SUM(CASE WHEN e.state = 'posted' THEN e.amount_cents ELSE 0 END) AS posted_total, "
            "SUM(CASE WHEN e.state = 'draft' THEN e.amount_cents ELSE 0 END) AS draft_total "
            "FROM programs p JOIN expenses e ON e.program_id = p.id GROUP BY p.name"
        )
        step_csum = {
            "id": 1, "kind": "sql", "target_entity": "programs",
            "aggregates": [{"table": "expenses", "column": "amount_cents", "function": "SUM"}],
            "group_by": [{"table": "programs", "column": "name"}],
        }
        self.assertIsNone(check_read_requirements(
            traverse_scope(parse_one(sql_csum, read="sqlite")), sch,
            {"plan": [step_csum], "user_request": "Compare posted vs draft total amount_cents per program"},
            step_csum, "programs", {"programs"},
        ))

    def test_substitute_proxy_gap_semi_join_cohort_and_payload_token_gating(self):
        import sqlite3
        import tempfile
        from contextlib import closing
        from pathlib import Path
        from agent.contracts.gaps import is_explicit_schema_absence, is_spurious_gap_complaint
        from sqlglot import parse_one
        from agent.evidence import verify_sql_evidence
        from agent.key_pool import (
            record_payload_too_large,
            record_route_outcome,
            clear_cooldowns,
            route_ewma_ms,
            route_fits_payload,
        )
        from agent.verification.contributions import resolve_semi_join_cohort

        # 1. Substitute-column proxy notes are spurious; real absent attributes stay blocked
        movie_sch = {
            "films": {
                "kind": "table",
                "columns": [{"name": "id", "type": "INTEGER", "pk": 1}, {"name": "score", "type": "REAL"}],
                "foreign_keys": [],
            }
        }
        proxy_note = ["No dedicated rating column other than score is documented; score is used as the rating proxy."]
        self.assertTrue(is_spurious_gap_complaint(proxy_note, movie_sch, "Top 5 films by rating"))
        self.assertFalse(is_explicit_schema_absence(proxy_note, movie_sch))
        real_missing = ["No box_office_revenue column exists in the schema."]
        self.assertFalse(is_spurious_gap_complaint(real_missing, movie_sch, "What was the box office revenue?"))
        self.assertTrue(is_explicit_schema_absence(real_missing, movie_sch))

        # 2. semi_join_cohort proves undeclared composite-key cohort joins with live overlap, and blocks SUM/AVG fanout
        cohort_sch = {
            "devices": {
                "kind": "table",
                "columns": [{"name": "device_id", "type": "INTEGER", "pk": 1}, {"name": "family", "type": "TEXT"}],
                "foreign_keys": [],
            },
            "checklists": {
                "kind": "table",
                "columns": [{"name": "family", "type": "TEXT", "pk": 1}, {"name": "phase", "type": "TEXT", "pk": 2}],
                "foreign_keys": [],
            },
            "checks": {
                "kind": "table",
                "columns": [
                    {"name": "check_id", "type": "INTEGER", "pk": 1},
                    {"name": "device_id", "type": "INTEGER"},
                    {"name": "phase", "type": "TEXT"},
                    {"name": "val", "type": "REAL"},
                ],
                "foreign_keys": [{"from": "device_id", "table": "devices", "to": "device_id"}],
            },
        }
        with tempfile.TemporaryDirectory() as td:
            dbp = Path(td) / "cohort.db"
            with closing(sqlite3.connect(dbp)) as conn, conn:
                conn.executescript(
                    """
                    CREATE TABLE devices (device_id INTEGER PRIMARY KEY, family TEXT NOT NULL);
                    CREATE TABLE checklists (family TEXT NOT NULL, phase TEXT NOT NULL, PRIMARY KEY (family, phase));
                    CREATE TABLE checks (check_id INTEGER PRIMARY KEY, device_id INTEGER, phase TEXT, val REAL);
                    INSERT INTO devices VALUES (1, 'alpha');
                    INSERT INTO checklists VALUES ('alpha', 'init');
                    INSERT INTO checks VALUES (10, 1, 'init', 5.0);
                    """
                )
            proof = resolve_semi_join_cohort(cohort_sch, "devices", "checklists", db_path=dbp)
            self.assertIsNotNone(proof)
            self.assertEqual(proof["kind"], "semi_join_cohort")
            self.assertEqual(proof["entity_column"], "family")
            self.assertEqual(proof["coverage"], "sampled_overlap")
            # No unrelated plain-column cohort match when composite key is absent
            self.assertIsNone(resolve_semi_join_cohort(cohort_sch, "devices", "checks", db_path=dbp))

            # Evidence guard accepts semi-join EXCEPT/EXISTS, rejects additive SUM over undeclared cohort table
            step_cohort = {
                "id": 1, "kind": "sql", "target_entity": "devices",
                "contribution_proof": proof,
            }
            st_c = {
                "intent": "data_question",
                "plan": [step_cohort],
                "user_request": "Devices that completed every required checklist phase",
            }
            sql_ok = (
                "SELECT d.device_id FROM devices d WHERE NOT EXISTS ("
                "SELECT c.phase FROM checklists c WHERE c.family = d.family "
                "EXCEPT SELECT k.phase FROM checks k WHERE k.device_id = d.device_id)"
            )
            ok_c, err_c = verify_sql_evidence([parse_one(sql_ok, read="sqlite")], cohort_sch, st_c)
            self.assertTrue(ok_c, err_c)
            sql_fanout = (
                "SELECT d.device_id, SUM(c.phase) FROM devices d JOIN checklists c ON c.family = d.family GROUP BY d.device_id"
            )
            ok_bad, err_bad = verify_sql_evidence([parse_one(sql_fanout, read="sqlite")], cohort_sch, st_c)
            self.assertFalse(ok_bad)
            self.assertIn("SUM/AVG", err_bad or "")

        # 3. Payload-size 413 gating and EWMA tracking reset cleanly
        clear_cooldowns()
        try:
            self.assertTrue(route_fits_payload("r_fast", 5000))
            record_payload_too_large("r_fast", 4000, ttl_sec=60.0)
            self.assertFalse(route_fits_payload("r_fast", 4000))
            self.assertFalse(route_fits_payload("r_fast", 6000))
            self.assertTrue(route_fits_payload("r_fast", 3000))
            record_route_outcome("r_fast", ok=True, elapsed_ms=300.0)
            self.assertLess(route_ewma_ms("r_fast"), 1500.0)
        finally:
            clear_cooldowns()


if __name__ == "__main__":
    unittest.main()
