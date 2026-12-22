"""Regression tests for multi-question anaphora, multi-hop FK reachability, and single-round HITL resolution."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from sqlglot import parse_one

from agent import routing
from agent.evidence import resolve_references, split_subrequests, verify_plan_evidence, verify_sql_evidence
from agent.nodes.clarify import _validate_candidate, clarify
from agent.nodes.planner import _has_unbound_intermediate_dependency
from agent.nodes.reconcile import _computable_options, diff_specs, reconcile_node
from agent.nodes.respond import subrequest_outcome
from agent.state import new_turn_state


class TestMultiPartAndHitlFixes(TestCase):
    def setUp(self):
        self.schema = {
            "directors": {
                "kind": "table",
                "columns": [
                    {"name": "id", "type": "INTEGER", "pk": True},
                    {"name": "first_name", "type": "VARCHAR(100)"},
                    {"name": "last_name", "type": "VARCHAR(100)"},
                ],
                "foreign_keys": [],
            },
            "movies": {
                "kind": "table",
                "columns": [
                    {"name": "id", "type": "INTEGER", "pk": True},
                    {"name": "name", "type": "VARCHAR(100)"},
                    {"name": "rankscore", "type": "DOUBLE"},
                ],
                "foreign_keys": [],
            },
            "movies_directors": {
                "kind": "table",
                "columns": [
                    {"name": "director_id", "type": "INTEGER", "pk": True},
                    {"name": "movie_id", "type": "INTEGER", "pk": True},
                ],
                "foreign_keys": [
                    {"from": "director_id", "table": "directors", "to": "id"},
                    {"from": "movie_id", "table": "movies", "to": "id"},
                ],
            },
            "standalone": {
                "kind": "table",
                "columns": [{"name": "id", "type": "INTEGER", "pk": True}],
                "foreign_keys": [],
            },
        }

    def test_split_subrequests_recognizes_name_verb(self):
        parts = split_subrequests(
            "which director has directed highest number of movies? can you name top 5 movies of that director?"
        )
        self.assertEqual(
            parts,
            [
                "which director has directed highest number of movies?",
                "can you name top 5 movies of that director?",
            ],
        )

    def test_subrequest_anaphor_resolves_prior_subrequest_context(self):
        prior_state = new_turn_state("Which director has directed the most movies?", "imdb")
        prior_state.update(
            target_db="imdb",
            step_sql=["SELECT id, first_name, last_name FROM directors ORDER BY id LIMIT 1"],
            actual_engine_sql=["SELECT id, first_name, last_name FROM directors ORDER BY id LIMIT 1"],
            spec={"entity": "directors", "tables_needed": ["directors", "movies_directors"]},
        )
        outcome = subrequest_outcome(
            prior_state,
            "Dave Fleischer (616)",
            "done",
            "completed",
            {"columns": ["id", "first_name", "last_name"], "rows": [[1, "Dave", "Fleischer"]]},
            "imdb",
        )
        state = {
            **new_turn_state("Show the top 5 movies by rankscore of that director.", "imdb"),
            "subrequest_results": [outcome],
        }
        ref = resolve_references("Show the top 5 movies by rankscore of that director.", state)
        self.assertTrue(ref["references_prior"])
        self.assertIsNotNone(ref["prior_context"])
        self.assertEqual(ref["prior_context"]["spec"]["entity"], "directors")
        self.assertEqual(ref["prior_context"]["validated_sql"], prior_state["step_sql"])

    def test_tier0_entity_gate_allows_two_hop_fk_and_rejects_disconnected(self):
        plan_connected = SimpleNamespace(
            requested_entity="directors",
            requested_fact="movies",
            entity_rationale="Join directors through movies_directors to movies to rank top movies.",
            is_proxy_only=False,
            cannot_do_reason=None,
            questions=[],
            steps=[
                SimpleNamespace(
                    id=1,
                    kind="sql",
                    target_entity="movies",
                    description="Join directors through movies_directors to movies to rank top movies.",
                    columns_used=[],
                    filters=[],
                )
            ],
        )
        res_ok = verify_plan_evidence(
            plan_connected,
            self.schema,
            [],
            {"user_request": "Show top movies for that director", "clarifications": []},
        )
        self.assertEqual(res_ok["verdict"], "execute")

        plan_disconnected = SimpleNamespace(
            requested_entity="directors",
            requested_fact="standalone",
            entity_rationale="Read standalone table.",
            is_proxy_only=False,
            cannot_do_reason=None,
            questions=[],
            steps=[
                SimpleNamespace(
                    id=1,
                    kind="sql",
                    target_entity="standalone",
                    description="Read standalone table.",
                    columns_used=[],
                    filters=[],
                )
            ],
        )
        res_bad = verify_plan_evidence(
            plan_disconnected,
            self.schema,
            [],
            {"user_request": "Show standalone rows", "clarifications": []},
        )
        self.assertEqual(res_bad["verdict"], "abstain")
        self.assertEqual(res_bad["stop_reason"], "insufficient_evidence")

    def test_reconcile_choice_commits_spec_without_reground_loop(self):
        base = {
            "restated_request": "Find top 5 directors by movie count",
            "entity": "directors",
            "tables_needed": ["directors", "movies_directors"],
            "measures": [
                {"name": "movie_count", "aggregate": "COUNT", "column": {"table": "movies_directors", "column": "movie_id"}}
            ],
            "group_by": [{"table": "directors", "column": "id"}],
            "order_by": ["COUNT(movies_directors.movie_id) DESC"],
            "limit": 5,
            "tie_policy": "exact_limit",
            "inclusion_policy": "matched_only",
        }
        spec_b = {
            **base,
            "order_by": ["COUNT(movies_directors.movie_id) DESC", "movies.rankscore DESC"],
            "tables_needed": ["directors", "movies_directors", "movies"],
        }
        rec_out = reconcile_node(
            {
                "user_request": "Top 5 directors by movie count and top movie",
                "live_schema": self.schema,
                "intent": "data_question",
                "backend": "sqlite",
                "target_db": "imdb",
                "interp_a": base,
                "interp_b": spec_b,
            }
        )
        self.assertEqual(rec_out["decision_verdict"], "clarify")
        self.assertEqual(len(rec_out["reconcile_candidates"]), 2)
        self.assertIn("[order_by:", rec_out["questions"][0])

        clarify_state = {
            **new_turn_state("Top 5 directors by movie count and top movie", "imdb"),
            "target_db": "imdb",
            "live_schema": self.schema,
            "questions": rec_out["questions"],
            "reconcile_candidates": rec_out["reconcile_candidates"],
            "reground": True,
        }
        with patch("agent.nodes.clarify.interrupt", return_value="1"):
            out = clarify(clarify_state)
        self.assertFalse(out["reground"])
        self.assertIsNone(out["reconcile_candidates"])
        self.assertEqual(out["spec"]["order_by"][0], base["order_by"][0])
        self.assertEqual(out["spec"]["tables_needed"], base["tables_needed"])
        next_node = routing.after_clarify({**clarify_state, **out})
        self.assertIn(next_node, ("prepare_sandbox", "planner"))

        with patch("agent.nodes.clarify.interrupt", return_value="sort by name instead"):
            out_custom = clarify(clarify_state)
        merged_custom = {**clarify_state, **out_custom}
        self.assertTrue(merged_custom["reground"])
        self.assertIsNone(merged_custom["spec"])
        self.assertEqual(routing.after_clarify(merged_custom), "inspect_env")

    def test_noncomputable_not_found_in_schema_is_filtered(self):
        opts = _computable_options([
            "rankscore from movies table",
            "Other rating source (not found in schema)",
            "No other rating source available",
        ])
        self.assertEqual(opts, ["rankscore from movies table"])

    def test_scalar_aggregate_ignores_result_distinct_diff(self):
        base = {
            "restated_request": "Count movies in genre",
            "entity": "movies",
            "tables_needed": ["movies", "movies_genres"],
            "measures": [{"name": "cnt", "aggregate": "COUNT", "column": {"table": "movies", "column": "*"}}],
            "group_by": [],
            "result_distinct": None,
        }
        other = {**base, "result_distinct": "distinct"}
        self.assertEqual(diff_specs(base, other, self.schema), [])

    def test_unique_child_slice_groupby_allows_parent_avg_without_fanout_stop(self):
        genre_schema = {
            "movies": self.schema["movies"],
            "movies_genres": {
                "kind": "table",
                "columns": [
                    {"name": "movie_id", "type": "INTEGER", "pk": True},
                    {"name": "genre", "type": "VARCHAR(100)", "pk": True},
                ],
                "foreign_keys": [{"from": "movie_id", "table": "movies", "to": "id"}],
            },
        }
        st = {"intent": "data_question", "plan": [], "step_index": 0}
        sql_safe = (
            "SELECT mg.genre, AVG(m.rankscore) AS avg_rating "
            "FROM movies m JOIN movies_genres mg ON mg.movie_id = m.id "
            "GROUP BY mg.genre ORDER BY avg_rating DESC LIMIT 1"
        )
        ok, err = verify_sql_evidence([parse_one(sql_safe, read="sqlite")], genre_schema, st)
        self.assertTrue(ok, err)

        sql_unsafe = (
            "SELECT AVG(m.rankscore) AS avg_rating "
            "FROM movies m JOIN movies_genres mg ON mg.movie_id = m.id"
        )
        ok_bad, err_bad = verify_sql_evidence([parse_one(sql_unsafe, read="sqlite")], genre_schema, st)
        self.assertFalse(ok_bad)
        self.assertIn("Join fanout risk", err_bad)

        # Negative controls: inequality join, disjunctive OR join, and extra derived source must still trigger FanoutStop
        for bad_sql in (
            "SELECT mg.genre, AVG(m.rankscore) FROM movies m JOIN movies_genres mg ON mg.movie_id < m.id GROUP BY mg.genre",
            "SELECT mg.genre, AVG(m.rankscore) FROM movies m JOIN movies_genres mg ON mg.movie_id = m.id OR mg.genre = 'Drama' GROUP BY mg.genre",
            "SELECT mg.genre, AVG(m.rankscore) FROM movies m JOIN movies_genres mg ON mg.movie_id = m.id JOIN (SELECT id FROM movies) x ON x.id = m.id GROUP BY mg.genre",
        ):
            ok_neg, err_neg = verify_sql_evidence([parse_one(bad_sql, read="sqlite")], genre_schema, st)
            self.assertFalse(ok_neg, bad_sql)
            self.assertIn("Join fanout risk", err_neg)

    def test_phase0_regressions_and_safety_guards(self):
        # 1. Output formatting 'Return ...' must not split away from the main question
        pct_q = "What percentage of orders were paid? Return one percentage rounded to one decimal place."
        self.assertEqual(split_subrequests(pct_q), [pct_q])

        # 2. Missing facts on either reader must NEVER produce committable reconcile_candidates
        base = {
            "restated_request": "Count directors",
            "entity": "directors",
            "tables_needed": ["directors"],
            "measures": [{"name": "cnt", "aggregate": "COUNT", "column": {"table": "directors", "column": "*"}}],
            "missing_facts": ["Awards data is missing."],
        }
        other = {
            **base,
            "restated_request": "Count directors with non-null last_name",
            "filters": [{"column": {"table": "directors", "column": "last_name"}, "operator": "not_null", "value": True, "origin": "user_words"}],
        }
        rec_miss = reconcile_node({
            "user_request": "Which director won most awards?",
            "live_schema": self.schema,
            "intent": "data_question",
            "backend": "sqlite",
            "target_db": "imdb",
            "interp_a": base,
            "interp_b": other,
        })
        self.assertIsNone(rec_miss.get("reconcile_candidates"))
        self.assertIsNone(_validate_candidate(base, {"live_schema": self.schema}))

        # 3. Unbound dependent multi-step read refused, independent multi-step read preserved
        self.assertTrue(_has_unbound_intermediate_dependency([
            {"kind": "sql", "description": "Find top genre"},
            {"kind": "sql", "description": "Count movies in the winning genre"},
        ]))
        self.assertFalse(_has_unbound_intermediate_dependency([
            {"kind": "sql", "description": "List director names"},
            {"kind": "sql", "description": "Show total movies"},
        ]))

    def test_phase1_lossless_read_contract(self):
        from agent.intent_ir import (
            ColRef, IntentIR, LiteralValue, RankSpec, ValuePredicate,
            bind_read_contract, equivalent_ir, validate_plan_against_contract,
        )

        # 1. limit=0 vs limit=None must diff in diff_specs
        base = {
            "restated_request": "List directors",
            "entity": "directors",
            "tables_needed": ["directors"],
            "measures": [],
            "limit": None,
        }
        self.assertIn("limit", [d.field for d in diff_specs(base, {**base, "limit": 0}, self.schema)])

        # 2. IntentIR signature preserves ranked alias, literal case, and ordered BETWEEN endpoints
        ir_a = IntentIR(entity_table="movies", rank=RankSpec(by_alias="rankscore", limit=5))
        ir_b = IntentIR(entity_table="movies", rank=RankSpec(by_alias="movie_count", limit=5))
        eq_rank, diffs_rank = equivalent_ir(ir_a, ir_b)
        self.assertFalse(eq_rank)
        self.assertIn("rank", diffs_rank)

        ir_case_a = IntentIR(
            entity_table="movies",
            filters=(ValuePredicate(column=ColRef(table="movies", column="name"), op="=", values=(LiteralValue(value="Alpha", source="user_span"),)),),
        )
        ir_case_b = IntentIR(
            entity_table="movies",
            filters=(ValuePredicate(column=ColRef(table="movies", column="name"), op="=", values=(LiteralValue(value="alpha", source="user_span"),)),),
        )
        self.assertFalse(equivalent_ir(ir_case_a, ir_case_b)[0])

        # 3. Contract detects dropped obligations
        contract = bind_read_contract({**base, "limit": 0, "offset": 2, "result_distinct": "distinct"})
        errs = validate_plan_against_contract(contract, [{"kind": "sql", "limit": None, "offset": None, "result_distinct": None}])
        self.assertEqual(len(errs), 3)

    def test_phase2_contribution_proof_and_mn_fanout(self):
        from agent.analytical_dag import AggregateToGrain, DagMeasure, DagSchema, DeduplicateByKey, ForeignKeyProof, KeyPreservingJoin, TableMeta, compile_dag_sql
        from db.relationships import resolve_contribution_plan

        full_schema = {
            **self.schema,
            "movies_genres": {
                "kind": "table",
                "columns": [
                    {"name": "movie_id", "type": "INTEGER", "pk": True},
                    {"name": "genre", "type": "VARCHAR(100)", "pk": True},
                ],
                "foreign_keys": [{"from": "movie_id", "table": "movies", "to": "id"}],
            },
            "actors": {
                "kind": "table",
                "columns": [{"name": "id", "type": "INTEGER", "pk": True}],
                "foreign_keys": [],
            },
            "roles": {
                "kind": "table",
                "columns": [
                    {"name": "actor_id", "type": "INTEGER", "pk": True},
                    {"name": "movie_id", "type": "INTEGER", "pk": True},
                    {"name": "role", "type": "VARCHAR(100)", "pk": True},
                ],
                "foreign_keys": [
                    {"from": "actor_id", "table": "actors", "to": "id"},
                    {"from": "movie_id", "table": "movies", "to": "id"},
                ],
            },
        }
        # H6: directors <- movies_directors -> movies has unique pair key -> needs_dedup=False
        p_h6 = resolve_contribution_plan(full_schema, "directors", "movies")
        self.assertEqual(p_h6["outcome"], "ok")
        self.assertEqual(p_h6["bridge_table"], "movies_directors")
        self.assertFalse(p_h6["needs_dedup"])

        # H4: directors <- movies_directors -> movies <- movies_genres
        p_h4 = resolve_contribution_plan(full_schema, "directors", "movies_genres")
        self.assertEqual(p_h4["outcome"], "ok")
        self.assertEqual(p_h4["bridge_table"], "movies_directors")
        self.assertEqual(p_h4["hub_table"], "movies")
        self.assertFalse(p_h4["needs_dedup"])

        # Multi-role association: actors <- roles -> movies MUST flag needs_dedup=True
        p_roles = resolve_contribution_plan(full_schema, "actors", "movies")
        self.assertEqual(p_roles["outcome"], "ok")
        self.assertEqual(p_roles["bridge_table"], "roles")
        self.assertTrue(p_roles["needs_dedup"])

        # Bridge AVG SQL passes when GROUP BY fixes director_id, and fails when ungrouped or roles omits role
        st = {"intent": "data_question", "plan": [], "step_index": 0}
        sql_h6_ok = (
            "SELECT d.id, d.first_name, AVG(m.rankscore) "
            "FROM directors d JOIN movies_directors md ON md.director_id = d.id "
            "JOIN movies m ON m.id = md.movie_id GROUP BY d.id, d.first_name"
        )
        ok_h6, err_h6 = verify_sql_evidence([parse_one(sql_h6_ok, read="sqlite")], full_schema, st)
        self.assertTrue(ok_h6, err_h6)

        sql_roles_unsafe = (
            "SELECT a.id, AVG(m.rankscore) "
            "FROM actors a JOIN roles r ON r.actor_id = a.id "
            "JOIN movies m ON m.id = r.movie_id GROUP BY a.id"
        )
        ok_roles, err_roles = verify_sql_evidence([parse_one(sql_roles_unsafe, read="sqlite")], full_schema, st)
        self.assertFalse(ok_roles)
        self.assertIn("Join fanout risk", err_roles)

        # H4 pre-aggregated CTE over movies_genres passes branch_diagnosis and verify_sql_evidence
        from sqlglot.optimizer.scope import traverse_scope
        from agent.sql_constraints import branch_diagnosis

        step_h4 = {
            "kind": "sql",
            "target_entity": "directors",
            "aggregates": [
                {"table": "movies_directors", "column": "movie_id", "function": "COUNT", "distinct": True},
                {"table": "movies_genres", "column": "genre", "function": "COUNT", "distinct": False},
            ],
        }
        sql_h4_ok = (
            "WITH gf AS ("
            "SELECT movie_id, MAX(CASE WHEN genre = 'Action' THEN 1 ELSE 0 END) AS is_action, "
            "MAX(CASE WHEN genre = 'Comedy' THEN 1 ELSE 0 END) AS is_comedy "
            "FROM movies_genres WHERE genre IN ('Action', 'Comedy') GROUP BY movie_id"
            ") SELECT d.id, SUM(gf.is_action), SUM(gf.is_comedy), COUNT(DISTINCT md.movie_id) "
            "FROM directors d JOIN movies_directors md ON md.director_id = d.id "
            "JOIN gf ON gf.movie_id = md.movie_id GROUP BY d.id HAVING SUM(gf.is_action) >= 5 AND SUM(gf.is_comedy) >= 5"
        )
        diag_err = branch_diagnosis(traverse_scope(parse_one(sql_h4_ok, read="sqlite"))[-1], full_schema, step_h4, "directors", {})
        self.assertIsNone(diag_err)
        step_h4_exec = {
            "kind": "sql",
            "target_entity": "directors",
            "aggregates": [{"table": "movies_directors", "column": "movie_id", "function": "COUNT", "distinct": True}],
        }
        ok_h4, err_h4 = verify_sql_evidence([parse_one(sql_h4_ok, read="sqlite")], full_schema, {"intent": "data_question", "plan": [step_h4_exec], "step_index": 0})
        self.assertTrue(ok_h4, err_h4)

        # Unreduced flat H4 join with non-distinct COUNT must be rejected by branch_diagnosis
        sql_h4_flat = (
            "SELECT d.id, COUNT(md.movie_id) FROM directors d "
            "JOIN movies_directors md ON md.director_id = d.id "
            "JOIN movies_genres mg ON mg.movie_id = md.movie_id "
            "WHERE mg.genre IN ('Action', 'Comedy') GROUP BY d.id"
        )
        step_h4_flat = {
            "kind": "sql",
            "target_entity": "directors",
            "aggregates": [{"table": "movies_directors", "column": "movie_id", "function": "COUNT", "distinct": False}],
            "having": [{"aggregate": "COUNT", "column": {"table": "movies_genres", "column": "genre"}, "operator": ">=", "threshold": 5}],
        }
        diag_flat = branch_diagnosis(traverse_scope(parse_one(sql_h4_flat, read="sqlite"))[-1], full_schema, step_h4_flat, "directors", {})
        self.assertIsNotNone(diag_flat)
        self.assertIn("Join fanout", diag_flat)

        # Non-schema table names (e.g., hallucinated `director_movies`) must never raise KeyError
        from db.relationships import declared_metric_paths
        self.assertEqual(declared_metric_paths(full_schema, "director_movies", "directors"), [])
        step_ghost_tbl = {
            "kind": "sql",
            "target_entity": "directors",
            "aggregates": [{"table": "movies", "column": "rankscore", "function": "AVG", "distinct": False}],
            "having": [{"aggregate": "COUNT", "column": {"table": "director_movies", "column": "movie_id"}, "operator": ">=", "threshold": 20}],
        }
        sql_ghost_tbl = (
            "SELECT d.id, AVG(m.rankscore) FROM directors d "
            "JOIN director_movies dm ON dm.director_id = d.id "
            "JOIN movies m ON m.id = dm.movie_id GROUP BY d.id HAVING COUNT(dm.movie_id) >= 20"
        )
        diag_ghost = branch_diagnosis(traverse_scope(parse_one(sql_ghost_tbl, read="sqlite"))[-1], full_schema, step_ghost_tbl, "directors", {})
        self.assertIsNone(diag_ghost)
        ok_ghost, err_ghost = verify_sql_evidence([parse_one(sql_ghost_tbl, read="sqlite")], full_schema, {"intent": "data_question", "plan": [step_ghost_tbl], "step_index": 0})
        self.assertFalse(ok_ghost)
        self.assertIsInstance(err_ghost, str)

        # Cohort Oxford-comma/each metrics stay in 1 query; genuine multi-grain still splits
        q_cohort = "Compare Drama and Comedy genres side by side: for each of those two genres, how many movies belong to it, how many total ratings did those movies receive, and what is their average rating?"
        self.assertEqual(split_subrequests(q_cohort), [q_cohort])
        q_each = "Which 5 users have applied tags to the largest number of distinct movies, and how many total tag entries did each create?"
        self.assertEqual(split_subrequests(q_each), [q_each])
        q_split = "Which user has handed out the most ratings overall, and what are the top 5 movies they gave a 5.0 rating to?"
        self.assertEqual(len(split_subrequests(q_split)), 2)

        # STDDEV measure + order compilation, discrete vs-years range guard, COUNT(*) via verified_key, and 1-hop fanout retry
        ml_schema = {
            "movies": {"kind": "table", "columns": [{"name": "id", "type": "INTEGER", "pk": 0}, {"name": "title", "type": "TEXT", "pk": 0}], "foreign_keys": []},
            "ratings": {"kind": "table", "columns": [{"name": "user_id", "type": "INTEGER", "pk": 0}, {"name": "movie_id", "type": "INTEGER", "pk": 0}, {"name": "rating", "type": "REAL", "pk": 0}, {"name": "rated_on", "type": "TEXT", "pk": 0}], "foreign_keys": []},
            "tags": {"kind": "table", "columns": [{"name": "user_id", "type": "INTEGER", "pk": 0}, {"name": "movie_id", "type": "INTEGER", "pk": 0}, {"name": "tag", "type": "TEXT", "pk": 0}], "foreign_keys": []},
        }
        from unittest.mock import patch
        import config
        from agent.spec_bridge import spec_to_step
        vs_spec = {
            "entity": "ratings",
            "confidence": "high",
            "measures": [{"name": "rating_count", "aggregate": "COUNT", "column": None}],
            "time_range": {"column": {"table": "ratings", "column": "rated_on"}, "meaning": "2015 vs 2020", "start": "2015-01-01", "end": "2021-01-01"},
        }
        with patch.object(config, "NEW_FLOW", True):
            vs_step = spec_to_step(vs_spec, ml_schema, {"user_request": "Compare rating activity in 2015 versus 2020 using rated_on: how many ratings?", "backend": "sqlite"})
        self.assertIsNotNone(vs_step)
        self.assertEqual(vs_step["predicates"], [])

        std_step = {
            "kind": "sql",
            "target_entity": "movies",
            "aggregates": [{"table": "ratings", "column": "rating", "function": "STDDEV", "distinct": False}],
            "order_by": [{"table": "ratings", "column": "rating", "function": "STDDEV", "distinct": False, "direction": "DESC"}],
            "limit": 5,
            "metric_relationships": [{"entity_table": "movies", "entity_column": "id", "fact_table": "ratings", "fact_column": "movie_id", "source": "verified_key"}],
        }
        sql_std = "SELECT m.id, m.title, STDDEV_SAMP(r.rating) AS sd FROM movies m JOIN ratings r ON r.movie_id = m.id GROUP BY m.id, m.title ORDER BY sd DESC LIMIT 5"
        ok_std, err_std = verify_sql_evidence([parse_one(sql_std, read="sqlite")], ml_schema, {"intent": "data_question", "plan": [std_step], "step_index": 0})
        self.assertTrue(ok_std, err_std)

        cnt_step = {
            "kind": "sql",
            "target_entity": "movies",
            "aggregates": [{"table": "movies", "column": "id", "function": "COUNT", "distinct": False}],
            "absence_relationships": [{"entity_table": "movies", "entity_column": "id", "fact_table": "ratings", "fact_column": "movie_id", "source": "verified_key"}],
        }
        sql_cnt = "SELECT COUNT(*) FROM movies m WHERE NOT EXISTS (SELECT 1 FROM ratings r WHERE r.movie_id = m.id)"
        ok_cnt, err_cnt = verify_sql_evidence([parse_one(sql_cnt, read="sqlite")], ml_schema, {"intent": "data_question", "user_request": "How many movies have never received a single rating?", "plan": [cnt_step], "step_index": 0})
        self.assertTrue(ok_cnt, err_cnt)

        # 1-hop sibling fanout with HAVING retries ONCE on attempt 0 instead of killing before CTE rewrite
        from agent.nodes.static_check import static_check
        from agent.routing import after_static_check
        from agent.state import new_turn_state
        fan_step = {
            "kind": "sql",
            "target_entity": "movies",
            "aggregates": [
                {"table": "ratings", "column": "rating", "function": "AVG", "distinct": False},
                {"table": "tags", "column": "*", "function": "COUNT", "distinct": False},
            ],
            "having": [{"aggregate": "COUNT", "column": {"table": "ratings", "column": "*"}, "operator": ">=", "threshold": 10}],
            "metric_relationships": [
                {"entity_table": "movies", "entity_column": "id", "fact_table": "ratings", "fact_column": "movie_id", "source": "verified_key"},
                {"entity_table": "movies", "entity_column": "id", "fact_table": "tags", "fact_column": "movie_id", "source": "verified_key"},
            ],
        }
        st_fan = new_turn_state("Movies with >= 10 ratings and tags", "catalog")
        st_fan.update(
            intent="data_question", schema=ml_schema, live_schema=ml_schema, plan=[fan_step],
            current_sql=["SELECT m.id, AVG(r.rating), COUNT(t.tag) FROM movies m JOIN ratings r ON r.movie_id=m.id JOIN tags t ON t.movie_id=m.id GROUP BY m.id HAVING COUNT(*) >= 10"],
        )
        res_fan = static_check(st_fan)
        self.assertEqual(res_fan.get("attempts"), 1)
        self.assertEqual(after_static_check({**st_fan, **res_fan}), "generate_sql")

        # DeduplicateByKey compiles cleanly in analytical_dag
        dag_schema = DagSchema(
            tables={
                "actors": TableMeta("actors", {"id": "identifier"}, pk=("id",)),
                "movies": TableMeta("movies", {"id": "identifier", "rankscore": "metric"}, pk=("id",)),
                "roles": TableMeta("roles", {"actor_id": "key", "movie_id": "key", "role": "dimension"}, pk=("actor_id", "movie_id", "role")),
            },
            fks=[
                ForeignKeyProof("roles", "actor_id", "actors", "id"),
                ForeignKeyProof("roles", "movie_id", "movies", "id"),
            ],
        )
        dedup = DeduplicateByKey(dag_schema, "roles", ("actor_id", "movie_id"))
        joined = KeyPreservingJoin(KeyPreservingJoin(dedup, "roles", "actors"), "roles", "movies")
        agg = AggregateToGrain(joined, (("actors", "id"),), (DagMeasure("avg_score", "avg", "movies", "rankscore"),))
        compiled = compile_dag_sql(agg, dialect="duckdb")
        self.assertIn("SELECT DISTINCT", compiled)

    def test_phase3_expression_families(self):
        from agent.nodes.reconcile import _norm_order_item, diff_specs, validate_spec_columns
        from agent.spec_bridge import spec_to_step

        expr_schema = {
            **self.schema,
            "movies": {
                "kind": "table",
                "columns": [
                    {"name": "id", "type": "INTEGER", "pk": True},
                    {"name": "name", "type": "VARCHAR(100)"},
                    {"name": "year", "type": "INTEGER"},
                    {"name": "rankscore", "type": "DOUBLE"},
                ],
                "foreign_keys": [],
            },
            "actors": {
                "kind": "table",
                "columns": [
                    {"name": "id", "type": "INTEGER", "pk": True},
                    {"name": "first_name", "type": "VARCHAR(100)"},
                    {"name": "last_name", "type": "VARCHAR(100)"},
                    {"name": "gender", "type": "CHAR(1)"},
                ],
                "foreign_keys": [],
            },
            "roles": {
                "kind": "table",
                "columns": [
                    {"name": "actor_id", "type": "INTEGER", "pk": True},
                    {"name": "movie_id", "type": "INTEGER", "pk": True},
                    {"name": "role", "type": "VARCHAR(100)", "pk": True},
                ],
                "foreign_keys": [
                    {"from": "actor_id", "table": "actors", "to": "id"},
                    {"from": "movie_id", "table": "movies", "to": "id"},
                ],
            },
        }

        # 1. Family 1: qualified alias.col self-join filter passes validation & converts to planning; bogus strings still fail
        self_join_spec = {
            "restated_request": "Find pairs of distinct actors sharing a last name",
            "entity": "actors",
            "tables_needed": ["actors"],
            "measures": [],
            "confidence": "high",
            "filters": [{"column": {"table": "actors", "column": "id"}, "operator": "!=", "value": "a2.id", "origin": "user_words"}],
        }
        self.assertEqual(validate_spec_columns(self_join_spec, expr_schema), [])
        with patch("config.NEW_FLOW", True):
            self.assertIsNone(spec_to_step(self_join_spec, expr_schema, {"user_request": "Actors with same last name", "intent": "data_question", "target_db": "imdb"}))
            # High-confidence conditional ratio spec with flat numerator filter also defers to planner
            ratio_spec = {
                "restated_request": "Percentage of actors who are female",
                "entity": "actors",
                "tables_needed": ["actors"],
                "measures": [{"name": "female_pct", "aggregate": "NONE", "formula": "100.0 * SUM(CASE WHEN gender='F' THEN 1 ELSE 0 END)/COUNT(*)"}],
                "filters": [{"column": {"table": "actors", "column": "gender"}, "operator": "=", "value": "F", "origin": "user_words"}],
                "confidence": "high",
            }
            self.assertIsNone(spec_to_step(ratio_spec, expr_schema, {"user_request": "What percentage of actors are female?", "intent": "data_question", "target_db": "imdb"}))
        rec_out = reconcile_node({
            "user_request": "Find distinct actor pairs with same last name",
            "live_schema": expr_schema,
            "intent": "data_question",
            "backend": "sqlite",
            "target_db": "imdb",
            "interp_a": self_join_spec,
            "interp_b": {**self_join_spec, "filters": [], "requires_planning": True},
        })
        self.assertIsNotNone(rec_out.get("spec"))
        self.assertTrue(rec_out["spec"].get("requires_planning"))
        self.assertEqual(rec_out["spec"].get("filters"), [])

        bad_spec = {**self_join_spec, "filters": [{"column": {"table": "actors", "column": "id"}, "operator": "!=", "value": "foo.bar", "origin": "user_words"}]}
        self.assertTrue(validate_spec_columns(bad_spec, expr_schema))
        bad_bare = {**self_join_spec, "filters": [{"column": {"table": "actors", "column": "id"}, "operator": "!=", "value": "id", "origin": "user_words"}]}
        self.assertTrue(validate_spec_columns(bad_bare, expr_schema))

        # 2. Family 2: H5 single-table conditional percentage ratio accepted, bad CASE/ELSE/non-ratio rejected
        step_pct = {
            "kind": "sql",
            "target_entity": "actors",
            "predicates": [{"table": "actors", "column": "gender", "operator": "=", "value": "F"}],
            "aggregates": [{"table": "actors", "column": "gender", "function": "COUNT"}],
        }
        st_pct = {
            "intent": "data_question",
            "user_request": "What percentage of actors in the database are female (gender = 'F')?",
            "plan": [step_pct],
            "step_index": 0,
        }
        ok_sum, err_sum = verify_sql_evidence([parse_one(
            "SELECT ROUND(100.0 * SUM(CASE WHEN gender = 'F' THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct FROM actors",
            read="sqlite",
        )], expr_schema, st_pct)
        self.assertTrue(ok_sum, err_sum)
        ok_avg, err_avg = verify_sql_evidence([parse_one(
            "SELECT ROUND(100.0 * AVG(CASE WHEN gender = 'F' THEN 1.0 ELSE 0.0 END), 2) AS pct FROM actors",
            read="sqlite",
        )], expr_schema, st_pct)
        self.assertTrue(ok_avg, err_avg)
        # Negative controls: wrong value, missing ELSE 0 inside AVG, and non-percentage plain count
        bad_avg, _ = verify_sql_evidence([parse_one(
            "SELECT ROUND(100.0 * AVG(CASE WHEN gender = 'F' THEN 1.0 END), 2) FROM actors",
            read="sqlite",
        )], expr_schema, st_pct)
        self.assertFalse(bad_avg)
        bad_else, _ = verify_sql_evidence([parse_one(
            "SELECT ROUND(100.0 * COUNT(CASE WHEN gender = 'F' THEN 1 ELSE 0 END) / COUNT(*), 2) FROM actors",
            read="sqlite",
        )], expr_schema, st_pct)
        self.assertFalse(bad_else)
        bad_non_pct, _ = verify_sql_evidence([parse_one(
            "SELECT SUM(CASE WHEN gender = 'F' THEN 1 ELSE 0 END) FROM actors",
            read="sqlite",
        )], expr_schema, {**st_pct, "user_request": "Count female actors"})
        self.assertFalse(bad_non_pct)

        # 3. Family 3: H7 COUNT(DISTINCT ...) canonicalization and spec_bridge ordering
        spec_distinct_a = {
            "restated_request": "Top actors by distinct roles",
            "entity": "actors",
            "tables_needed": ["actors", "roles"],
            "measures": [{"name": "distinct_roles", "aggregate": "COUNT_DISTINCT", "column": {"table": "roles", "column": "role"}}],
            "group_by": [{"table": "actors", "column": "id"}],
            "order_by": ["COUNT(DISTINCT roles.role) DESC"],
            "limit": 10,
            "confidence": "high",
        }
        spec_distinct_b = {**spec_distinct_a, "order_by": ["COUNT_DISTINCT(roles.role) DESC"]}
        spec_distinct_c = {**spec_distinct_a, "order_by": ["distinct_roles DESC"]}
        self.assertEqual(_norm_order_item("COUNT(DISTINCT roles.role) DESC", spec_distinct_a, expr_schema), "count_distinct(role) desc")
        self.assertEqual(_norm_order_item("COUNT_DISTINCT(roles.role) DESC", spec_distinct_b, expr_schema), "count_distinct(role) desc")
        self.assertEqual(_norm_order_item("distinct_roles DESC", spec_distinct_c, expr_schema), "count_distinct(role) desc")
        self.assertEqual(diff_specs(spec_distinct_a, spec_distinct_b, expr_schema), [])
        with patch("config.NEW_FLOW", True):
            bridged = spec_to_step(spec_distinct_a, expr_schema, {"user_request": "Top 10 actors by distinct roles", "intent": "data_question", "target_db": "imdb"})
        self.assertIsNotNone(bridged)
        self.assertEqual(bridged["order_by"][0]["function"], "COUNT")
        self.assertTrue(bridged["order_by"][0]["distinct"])

        # 4. Family 4: H8 derived bucket GROUP BY passes when decade/bucket requested, fails on plain year request
        step_decade = {
            "kind": "sql",
            "target_entity": "movies",
            "group_by": [{"table": "movies", "column": "year"}],
            "aggregates": [{"table": "movies", "column": "rankscore", "function": "AVG"}],
        }
        st_decade = {
            "intent": "data_question",
            "user_request": "Show average rankscore by decade",
            "plan": [step_decade],
            "step_index": 0,
        }
        sql_decade = (
            "SELECT (m.year / 10) * 10 AS decade, COUNT(*) AS movie_count, AVG(m.rankscore) AS avg_score "
            "FROM movies m WHERE m.year IS NOT NULL GROUP BY (m.year / 10) * 10 ORDER BY decade"
        )
        ok_dec, err_dec = verify_sql_evidence([parse_one(sql_decade, read="sqlite")], expr_schema, st_decade)
        self.assertTrue(ok_dec, err_dec)
        ok_dec_cte, err_cte = verify_sql_evidence([parse_one(
            "WITH b AS (SELECT (year / 10) * 10 AS decade, rankscore FROM movies WHERE year IS NOT NULL) "
            "SELECT decade, AVG(rankscore) FROM b GROUP BY decade ORDER BY decade",
            read="sqlite",
        )], expr_schema, st_decade)
        self.assertTrue(ok_dec_cte, err_cte)
        # Negative control: plain "by year" rejects bucketed GROUP BY
        bad_year, _ = verify_sql_evidence([parse_one(sql_decade, read="sqlite")], expr_schema, {
            **st_decade,
            "user_request": "Show average rankscore by year",
        })
        self.assertFalse(bad_year)

    def test_phase4_olap_division_and_grouped_dimension_parity(self):
        import sqlite3
        from contextlib import closing
        import tempfile
        from pathlib import Path
        import config
        from db import olap_cache, sandbox
        from agent.nodes.sandbox_run import sandbox_run

        orig_min = config.OLAP_CACHE_MIN_BYTES
        try:
            config.OLAP_CACHE_MIN_BYTES = 1
            with tempfile.TemporaryDirectory() as tmp:
                db_path = Path(tmp) / "imdb_olap.db"
                with closing(sqlite3.connect(db_path)) as conn, conn:
                    conn.executescript(
                        """
                        CREATE TABLE directors (id INTEGER PRIMARY KEY, first_name TEXT, last_name TEXT);
                        CREATE TABLE movies (id INTEGER PRIMARY KEY, name TEXT, year INTEGER, rankscore REAL);
                        CREATE TABLE movies_directors (director_id INTEGER, movie_id INTEGER, PRIMARY KEY (director_id, movie_id));
                        CREATE TABLE actors (id INTEGER PRIMARY KEY, gender TEXT);
                        CREATE TABLE mixed_num (id INTEGER PRIMARY KEY, qty NUMERIC);
                        INSERT INTO directors VALUES (1, 'A', 'One'), (2, 'B', 'Two');
                        INSERT INTO movies VALUES (10, 'M1', 1995, 8.0), (11, 'M2', 1998, 6.0), (12, 'M3', 2004, 9.0);
                        INSERT INTO movies_directors VALUES (1, 10), (1, 11), (2, 12);
                        INSERT INTO actors VALUES (1, 'F'), (2, 'M'), (3, 'F');
                        INSERT INTO mixed_num VALUES (1, 5), (2, 7.5);
                        """
                    )
                self.assertIsNotNone(olap_cache.ensure_duckdb_cache(db_path))

                # 1. Integer decade division matches SQLite integer truncation (1995 -> 1990, not 1995.0)
                sql_decade = "SELECT (m.year / 10) * 10 AS decade, COUNT(*) AS n, AVG(m.rankscore) FROM movies m GROUP BY (m.year / 10) * 10 ORDER BY decade"
                res_dec = sandbox.run_readonly_query(db_path, [sql_decade])
                self.assertTrue(res_dec.ok, res_dec.error)
                self.assertEqual(res_dec.read_engine, "duckdb")
                with closing(sqlite3.connect(db_path)) as conn:
                    expected_dec = [list(r) for r in conn.execute(sql_decade).fetchall()]
                self.assertEqual(res_dec.rows, expected_dec)

                # 2. Safe float percentage division + empty denom returns NULL cleanly on DuckDB
                sql_pct = "SELECT ROUND(100.0 * SUM(CASE WHEN gender = 'F' THEN 1 ELSE 0 END) / COUNT(*), 2) FROM actors"
                res_pct = sandbox.run_readonly_query(db_path, [sql_pct])
                self.assertTrue(res_pct.ok, res_pct.error)
                self.assertEqual(res_pct.read_engine, "duckdb")
                with closing(sqlite3.connect(db_path)) as conn:
                    expected_pct = [list(r) for r in conn.execute(sql_pct).fetchall()]
                self.assertEqual(res_pct.rows, expected_pct)

                sql_empty = "SELECT ROUND(100.0 * SUM(CASE WHEN gender = 'F' THEN 1 ELSE 0 END) / COUNT(*), 2) FROM actors WHERE id < 0"
                res_empty = sandbox.run_readonly_query(db_path, [sql_empty])
                self.assertTrue(res_empty.ok, res_empty.error)
                self.assertEqual(res_empty.rows, [[None]])

                # 3. Unknown NUMERIC affinity division safely blocks OLAP instead of guessing semantics
                ok_unk, reason_unk = olap_cache._evaluate_olap_eligibility(db_path, ["SELECT qty / 2 FROM mixed_num"])
                self.assertFalse(ok_unk)
                self.assertEqual(reason_unk, "olap_division_unknown_affinity")

                # 4. Multi-join + CTE _grouped_dimension_sql runs on DuckDB OLAP matching SQLite
                sql_multijoin = (
                    "WITH rated AS (SELECT id, rankscore FROM movies WHERE rankscore IS NOT NULL) "
                    "SELECT d.id, d.first_name, d.last_name, AVG(r.rankscore) AS avg_r "
                    "FROM directors d JOIN movies_directors md ON md.director_id = d.id "
                    "JOIN rated r ON r.id = md.movie_id GROUP BY d.id ORDER BY d.id"
                )
                res_mj = sandbox.run_readonly_query(db_path, [sql_multijoin])
                self.assertTrue(res_mj.ok, res_mj.error)
                self.assertEqual(res_mj.read_engine, "duckdb")
                with closing(sqlite3.connect(db_path)) as conn:
                    expected_mj = [list(r) for r in conn.execute(sql_multijoin).fetchall()]
                self.assertEqual(res_mj.rows, expected_mj)
        finally:
            config.OLAP_CACHE_MIN_BYTES = orig_min

        # 5. sandbox_run triggers retry_sql on SQL-level OLAP route failures, but stops immediately on snapshot_warming
        base_st = {
            **new_turn_state("Test query", "imdb"),
            "backend": "sqlite",
            "read_only_direct": True,
            "plan": [{"id": 1, "kind": "sql", "description": "Count rows"}],
            "step_index": 0,
            "current_sql": ["SELECT * FROM t"],
            "attempts": 0,
            "schema": {},
            "sandbox_path": "",
            "source_fingerprint": "",
        }
        with patch("agent.nodes.sandbox_run.read_query", return_value=(SimpleNamespace(
            ok=False, error="bind failed", route_reason="olap_bind_failed",
        ), {})):
            out_retry = sandbox_run(base_st)
        self.assertEqual(out_retry.get("attempts"), 1)
        self.assertNotIn("status", out_retry)

        with patch("agent.nodes.sandbox_run.read_query", return_value=(SimpleNamespace(
            ok=False, error="warming", route_reason="snapshot_warming",
        ), {})):
            out_stop = sandbox_run(base_st)
        self.assertEqual(out_stop.get("status"), "failed")
        self.assertEqual(out_stop.get("stop_reason"), "snapshot_warming")

    def test_phase5_dependent_stages_and_role_bindings(self):
        from agent.evidence import extract_result_bindings, prior_run_context, resolve_references
        from agent.nodes.review_result import rollback_sandbox_step
        from agent.nodes.sandbox_run import sandbox_run
        from agent.schemas import Step

        role_schema = {
            **self.schema,
            "actors": {
                "kind": "table",
                "columns": [
                    {"name": "id", "type": "INTEGER", "pk": True},
                    {"name": "first_name", "type": "VARCHAR(100)"},
                ],
                "foreign_keys": [],
            },
            "roles": {
                "kind": "table",
                "columns": [
                    {"name": "actor_id", "type": "INTEGER", "pk": True},
                    {"name": "movie_id", "type": "INTEGER", "pk": True},
                    {"name": "role", "type": "VARCHAR(100)", "pk": True},
                ],
                "foreign_keys": [
                    {"from": "actor_id", "table": "actors", "to": "id"},
                    {"from": "movie_id", "table": "movies", "to": "id"},
                ],
            },
        }

        # 1. Dual-role subrequest_outcome stamps provenance and extract_result_bindings separates roles (Q2/H10)
        q2_sql = (
            "SELECT d.id AS director_id, d.first_name AS director_name, "
            "a.id AS actor_id, a.first_name AS actor_name "
            "FROM movies m "
            "JOIN movies_directors md ON md.movie_id = m.id "
            "JOIN directors d ON d.id = md.director_id "
            "JOIN roles r ON r.movie_id = m.id "
            "JOIN actors a ON a.id = r.actor_id LIMIT 1"
        )
        sub1 = subrequest_outcome(
            {
                **new_turn_state("Who directed and starred in Matrix?", "imdb"),
                "risk": "read",
                "backend": "sqlite",
                "step_sql": [q2_sql],
                "spec": {"entity": "movies"},
                "db_fingerprint": "fp1",
            },
            "Director Dave, Actor Keanu",
            "done",
            "succeeded",
            {
                "columns": ["director_id", "director_name", "actor_id", "actor_name"],
                "rows": [[10, "Dave", 20, "Keanu"]],
                "truncated": False,
                "result_sets": [{
                    "name": "result_1",
                    "sql": q2_sql,
                    "columns": ["director_id", "director_name", "actor_id", "actor_name"],
                    "rows": [[10, "Dave", 20, "Keanu"]],
                    "truncated": False,
                }],
            },
            "imdb",
        )
        self.assertEqual(sub1["risk"], "read")
        self.assertEqual(sub1["backend"], "sqlite")
        bindings = extract_result_bindings(sub1)
        self.assertIn("director", bindings["roles"])
        self.assertIn("actor", bindings["roles"])
        self.assertEqual(bindings["roles"]["director"]["values"]["director_id"], [10])
        self.assertEqual(bindings["roles"]["actor"]["values"]["actor_id"], [20])

        # Follow-up resolves distinct role referent without losing read_result provenance
        ref_actor = resolve_references(
            "What other movies did that actor appear in?",
            {**new_turn_state("", "imdb"), "subrequest_results": [sub1]},
        )
        self.assertTrue(ref_actor["references_prior"])
        self.assertTrue(ref_actor["prior_context"]["read_result"])
        self.assertEqual(ref_actor["prior_context"]["result_bindings"]["roles"]["actor"]["values"]["actor_name"], ["Keanu"])

        # 2. _invented_id_filter allows verified prior role ID (20) under references_prior, rejects unreturned ID (999)
        ok_ref, err_ref = verify_sql_evidence(
            [parse_one("SELECT m.id, m.name FROM movies m JOIN roles r ON r.movie_id = m.id WHERE r.actor_id = 20", read="sqlite")],
            role_schema,
            {
                "intent": "data_question",
                "user_request": "What other movies did that actor appear in?",
                "references_prior": True,
                "prior_run": ref_actor["prior_context"],
                "plan": [{"kind": "sql", "target_entity": "movies", "predicates": []}],
                "step_index": 0,
            },
        )
        self.assertTrue(ok_ref, err_ref)
        bad_ref, _ = verify_sql_evidence(
            [parse_one("SELECT m.id, m.name FROM movies m JOIN roles r ON r.movie_id = m.id WHERE r.actor_id = 999", read="sqlite")],
            role_schema,
            {
                "intent": "data_question",
                "user_request": "What other movies did that actor appear in?",
                "references_prior": True,
                "prior_run": ref_actor["prior_context"],
                "plan": [{"kind": "sql", "target_entity": "movies", "predicates": []}],
                "step_index": 0,
            },
        )
        self.assertFalse(bad_ref)

        # 3. ResultRef schema & validation + sandbox_run stage_bindings + rollback cascade invalidation
        step_consumer = Step.model_validate({
            "id": 2,
            "kind": "sql",
            "description": "Count movies for the winning director",
            "result_ref": {"source_step_id": 1, "column": "id", "role": "director", "value_type": "entity_id"},
        }).model_dump()
        self.assertFalse(_has_unbound_intermediate_dependency([
            {"id": 1, "kind": "sql", "description": "Find top director"},
            step_consumer,
        ]))
        self.assertTrue(_has_unbound_intermediate_dependency([
            {"id": 1, "kind": "sql", "description": "Find top director"},
            {**step_consumer, "result_ref": {"source_step_id": 99, "column": "id", "role": "director", "value_type": "entity_id"}},
        ]))

        read_st = {
            **new_turn_state("Find top director and count genres", "imdb"),
            "backend": "sqlite",
            "read_only_direct": True,
            "plan": [{"id": 1, "kind": "sql", "description": "Top director", "target_entity": "directors", "result_name": "top_dir"}, step_consumer],
            "step_index": 0,
            "current_sql": ["SELECT id, first_name FROM directors ORDER BY id LIMIT 1"],
            "schema": role_schema,
            "sandbox_path": "",
            "source_fingerprint": "",
        }
        with patch("agent.nodes.sandbox_run.read_query", return_value=(SimpleNamespace(
            ok=True, risk="read", columns=["id", "first_name"], rows=[[10, "Dave"]], truncated=False,
            all_previews=[], result_sets=[{"name": "top_dir", "sql": read_st["current_sql"][0], "columns": ["id", "first_name"], "rows": [[10, "Dave"]], "truncated": False}],
            actual_engine_sql=read_st["current_sql"], inserted=0, effects=["SELECT: 1 row"], warnings=[],
        ), role_schema)):
            after_s1 = sandbox_run(read_st)
        self.assertEqual(len(after_s1["stage_bindings"]), 1)
        self.assertEqual(after_s1["stage_bindings"][0]["step_index"], 0)
        self.assertEqual(after_s1["stage_bindings"][0]["bindings"]["roles"]["director"]["values"]["id"], [10])

        # Rollback step 1 (step_index 1 -> 0) MUST clear step 0's stage binding cleanly
        rolled = rollback_sandbox_step({**read_st, **after_s1}, "retry producer")
        self.assertEqual(rolled["step_index"], 0)
        self.assertEqual(rolled["stage_bindings"], [])

    def test_phase6_gap_classification_and_abstention(self):
        from agent.nodes.reconcile import reconcile_deterministic

        # 1. H12 absent-fact trap ("Academy Awards") abstains upfront with 0 HITL even if readers propose fallback measures or unknowns
        h12_a = {
            "restated_request": "Directors ranked by average movie rating",
            "entity": "directors",
            "tables_needed": ["directors", "movies_directors", "movies"],
            "measures": [{"name": "avg_score", "aggregate": "AVG", "column": {"table": "movies", "column": "rankscore"}}],
            "missing_facts": ["No Academy Award or Oscar column or table exists in the schema."],
            "unknowns": [{"term": "Academy Award", "options": ["highest average rankscore", "most movies"]}],
        }
        h12_b = {
            "restated_request": "Count directors",
            "entity": "directors",
            "tables_needed": ["directors"],
            "measures": [{"name": "n", "aggregate": "COUNT", "column": {"table": "directors", "column": "id"}}],
            "missing_facts": ["The database does not store Academy Award records."],
            "unknowns": [],
        }
        rec_both = reconcile_deterministic(h12_a, h12_b, self.schema)
        self.assertEqual(rec_both.decision, "cannot_answer")
        self.assertTrue(rec_both.missing_facts)

        # 2. One-sided schema absence + other reader only offering unknowns or unfiltered proxy count also abstains cleanly
        h12_proxy = {
            "restated_request": "Directors winning an Academy Award",
            "entity": "directors",
            "tables_needed": ["directors"],
            "measures": [{"name": "director_count", "aggregate": "COUNT", "column": {"table": "directors", "column": "id"}}],
            "unknowns": [{"term": "Academy Award", "options": ["directors with rankscore > 8", "directors with most films"]}],
            "missing_facts": [],
        }
        rec_split = reconcile_deterministic(h12_proxy, h12_b, self.schema)
        self.assertEqual(rec_split.decision, "cannot_answer")

        # 3. Genuine subjective metric ambiguity without schema absence still clarifies
        subj_a = {
            "restated_request": "Top movies by rankscore",
            "entity": "movies",
            "tables_needed": ["movies"],
            "measures": [{"name": "score", "aggregate": "MAX", "column": {"table": "movies", "column": "rankscore"}}],
            "missing_facts": ["definition of best movie"],
            "unknowns": [],
        }
        subj_b = {
            "restated_request": "Top movies by director count",
            "entity": "movies",
            "tables_needed": ["movies", "movies_directors"],
            "measures": [{"name": "dir_count", "aggregate": "COUNT", "column": {"table": "movies_directors", "column": "director_id"}}],
            "missing_facts": ["definition of best movie"],
            "unknowns": [],
        }
        rec_subj = reconcile_deterministic(subj_a, subj_b, self.schema)
        self.assertEqual(rec_subj.decision, "ask_user")
        self.assertGreaterEqual(len(rec_subj.options), 2)

    def test_benchmark_regression_shapes_h4_h6_h7_h10(self):
        bench_schema = {
            **self.schema,
            "movies_genres": {
                "kind": "table",
                "columns": [
                    {"name": "movie_id", "type": "INTEGER", "pk": True},
                    {"name": "genre", "type": "VARCHAR(100)", "pk": True},
                ],
                "foreign_keys": [{"from": "movie_id", "table": "movies", "to": "id"}],
            },
            "actors": {
                "kind": "table",
                "columns": [{"name": "id", "type": "INTEGER", "pk": True}],
                "foreign_keys": [],
            },
            "roles": {
                "kind": "table",
                "columns": [
                    {"name": "actor_id", "type": "INTEGER", "pk": True},
                    {"name": "movie_id", "type": "INTEGER", "pk": True},
                    {"name": "role", "type": "VARCHAR(100)", "pk": True},
                ],
                "foreign_keys": [
                    {"from": "actor_id", "table": "actors", "to": "id"},
                    {"from": "movie_id", "table": "movies", "to": "id"},
                ],
            },
        }
        # 1. H6: directors <- movies_directors -> movies (M:1 PK-unique) passes branch_diagnosis without unnecessary movies CTE
        step_h6 = {
            "kind": "sql",
            "target_entity": "directors",
            "aggregates": [
                {"table": "movies", "column": "rankscore", "function": "AVG"},
                {"table": "movies_directors", "column": "movie_id", "function": "COUNT"},
            ],
            "group_by": [{"table": "directors", "column": "id"}, {"table": "directors", "column": "first_name"}, {"table": "directors", "column": "last_name"}],
            "having": [{"aggregate": "COUNT", "column": {"table": "movies_directors", "column": "movie_id"}, "operator": ">=", "threshold": 10}],
            "order_by": [{"table": "movies", "column": "rankscore", "direction": "DESC", "function": "AVG"}],
            "limit": 5,
            "metric_relationships": [{"entity_table": "directors", "entity_column": "id", "fact_table": "movies_directors", "fact_column": "director_id", "source": "declared_fk"}],
            "required_joins": [{"entity_table": "movies", "entity_column": "id", "fact_table": "movies_directors", "fact_column": "movie_id", "source": "declared_fk"}],
        }
        sql_h6 = (
            "WITH eligible_directors AS ("
            "SELECT d.id, d.first_name, d.last_name, AVG(m.rankscore) AS avg_rankscore "
            "FROM directors d JOIN movies_directors md ON d.id = md.director_id "
            "JOIN movies m ON md.movie_id = m.id WHERE m.rankscore IS NOT NULL "
            "GROUP BY d.id, d.first_name, d.last_name HAVING COUNT(md.movie_id) >= 10"
            ") SELECT id, first_name, last_name, avg_rankscore FROM eligible_directors ORDER BY avg_rankscore DESC LIMIT 5"
        )
        ok_h6, err_h6 = verify_sql_evidence([parse_one(sql_h6, read="sqlite")], bench_schema, {
            "intent": "data_question",
            "user_request": "Among directors who directed at least 10 movies with a non-null rankscore, who are the top 5 by average movie rankscore?",
            "plan": [step_h6],
            "step_index": 0,
        })
        self.assertTrue(ok_h6, err_h6)

        # 2. H7: "by role count" preserves COUNT(*) ordering on compound-PK table roles
        step_h7 = {
            "kind": "sql",
            "target_entity": "roles",
            "aggregates": [{"table": "roles", "column": "*", "function": "COUNT"}],
            "group_by": [{"table": "roles", "column": "actor_id"}, {"table": "roles", "column": "movie_id"}],
            "having": [{"aggregate": "COUNT", "column": {"table": "roles", "column": "*"}, "operator": ">", "threshold": 3}],
            "order_by": [{"table": "roles", "column": "*", "direction": "DESC", "function": "COUNT"}],
            "limit": 5,
        }
        sql_h7 = "SELECT r.actor_id, r.movie_id, COUNT(*) AS role_count FROM roles r GROUP BY r.actor_id, r.movie_id HAVING COUNT(*) > 3 ORDER BY role_count DESC LIMIT 5"
        ok_h7, err_h7 = verify_sql_evidence([parse_one(sql_h7, read="sqlite")], bench_schema, {
            "intent": "data_question",
            "user_request": "Which actors played more than 3 distinct roles in a single movie? Return top 5 actor-movie pairs by role count.",
            "plan": [step_h7],
            "step_index": 0,
        })
        self.assertTrue(ok_h7, err_h7)

        # 3. H10: declared FK filter r.actor_id = 372839 satisfies parent PK predicate actors.id = 372839, and bare-literal like accepts =
        ok_h10, err_h10 = verify_sql_evidence([parse_one(
            "SELECT m.id, m.name, m.rankscore FROM movies m "
            "JOIN roles r ON r.movie_id = m.id AND r.actor_id = 372839 "
            "JOIN movies_genres mg ON mg.movie_id = m.id AND mg.genre = 'Drama' "
            "ORDER BY m.rankscore DESC LIMIT 5",
            read="sqlite",
        )], bench_schema, {
            "intent": "data_question",
            "user_request": "Show top 5 Drama movies that actor acted in",
            "references_prior": True,
            "prior_run": {"result_bindings": {"roles": {"actor": {"table": "actors", "columns": ["id"], "values": {"id": [372839]}}}}},
            "plan": [{
                "kind": "sql",
                "target_entity": "movies",
                "predicates": [
                    {"table": "actors", "column": "id", "operator": "=", "value": 372839},
                    {"table": "movies_genres", "column": "genre", "operator": "like", "value": "Drama"},
                ],
                "order_by": [{"table": "movies", "column": "rankscore", "direction": "DESC"}],
                "limit": 5,
            }],
            "step_index": 0,
        })
        self.assertTrue(ok_h10, err_h10)

        # 4. H6 planner grounding: eligibility HAVING COUNT on bridge table is pruned when user didn't ask for count
        from copy import deepcopy
        from agent.nodes.planner import _ground_read_step

        grounded_h6 = {**deepcopy(step_h6), "predicates": []}
        _ground_read_step(
            grounded_h6,
            bench_schema,
            "Among directors who directed at least 10 movies with a non-null rankscore, who are the top 5 by average movie rankscore?",
        )
        self.assertEqual(
            [(a["function"], a["table"], a["column"]) for a in grounded_h6["aggregates"]],
            [("AVG", "movies", "rankscore")],
        )

    def test_conditional_having_branch_and_fact_dimension_group_and_m7_m10(self):
        bench_schema = {
            **self.schema,
            "movies_genres": {
                "kind": "table",
                "columns": [
                    {"name": "movie_id", "type": "INTEGER", "pk": True},
                    {"name": "genre", "type": "VARCHAR(100)", "pk": True},
                ],
                "foreign_keys": [{"from": "movie_id", "table": "movies", "to": "id"}],
            },
            "actors": {
                "kind": "table",
                "columns": [
                    {"name": "id", "type": "INTEGER", "pk": True},
                    {"name": "first_name", "type": "VARCHAR(100)"},
                ],
                "foreign_keys": [],
            },
            "roles": {
                "kind": "table",
                "columns": [
                    {"name": "actor_id", "type": "INTEGER", "pk": True},
                    {"name": "movie_id", "type": "INTEGER", "pk": True},
                    {"name": "role", "type": "VARCHAR(100)", "pk": True},
                ],
                "foreign_keys": [
                    {"from": "actor_id", "table": "actors", "to": "id"},
                    {"from": "movie_id", "table": "movies", "to": "id"},
                ],
            },
        }
        # 1. H4 conditional COUNT(DISTINCT CASE WHEN ...) in HAVING satisfies branch COUNT >= 5
        step_h4 = {
            "kind": "sql",
            "target_entity": "directors",
            "aggregates": [{"table": "movies_directors", "column": "movie_id", "function": "COUNT", "distinct": True}],
            "having": [
                {"aggregate": "COUNT", "column": {"table": "movies_genres", "column": "genre"}, "operator": ">=", "threshold": 5},
            ],
            "order_by": [
                {"table": "movies_directors", "column": "movie_id", "direction": "DESC", "function": "COUNT", "distinct": True},
                {"table": "directors", "column": "id", "direction": "ASC"},
            ],
            "limit": 5,
            "metric_relationships": [{"entity_table": "directors", "entity_column": "id", "fact_table": "movies_directors", "fact_column": "director_id"}],
        }
        sql_h4 = (
            "SELECT d.id, d.first_name, d.last_name, "
            "COUNT(DISTINCT md.movie_id) AS total_movies "
            "FROM directors d JOIN movies_directors md ON d.id = md.director_id "
            "JOIN movies_genres mg ON md.movie_id = mg.movie_id "
            "WHERE LOWER(mg.genre) IN (LOWER('Action'), LOWER('Comedy')) "
            "GROUP BY d.id, d.first_name, d.last_name "
            "HAVING COUNT(DISTINCT CASE WHEN LOWER(mg.genre) = LOWER('Action') THEN md.movie_id END) >= 5 "
            "AND COUNT(DISTINCT CASE WHEN LOWER(mg.genre) = LOWER('Comedy') THEN md.movie_id END) >= 5 "
            "ORDER BY COUNT(DISTINCT md.movie_id) DESC, d.id ASC LIMIT 5"
        )
        ok_h4, err_h4 = verify_sql_evidence([parse_one(sql_h4, read="sqlite")], bench_schema, {
            "intent": "data_question",
            "user_request": "Find directors who have directed both Action and Comedy movies (at least 5 of each). List top 5 by total movies across those two genres.",
            "plan": [step_h4],
            "step_index": 0,
        })
        self.assertTrue(ok_h4, err_h4)

        # 2. H9 GROUP BY fact_table dimension (movies_genres.genre) without entity_table in GROUP BY
        step_h9 = {
            "kind": "sql",
            "target_entity": "movies",
            "aggregates": [{"table": "movies", "column": "id", "function": "COUNT", "distinct": True}],
            "order_by": [
                {"table": "movies", "column": "id", "direction": "DESC", "function": "COUNT", "distinct": True},
                {"table": "movies_genres", "column": "genre", "direction": "ASC"},
            ],
            "limit": 5,
            "metric_relationships": [{"entity_table": "movies", "entity_column": "id", "fact_table": "movies_genres", "fact_column": "movie_id"}],
        }
        sql_h9 = (
            "SELECT mg.genre, COUNT(DISTINCT m.id) AS movie_count "
            "FROM movies m JOIN movies_genres mg ON m.id = mg.movie_id "
            "WHERE m.rankscore >= 8.0 GROUP BY mg.genre ORDER BY movie_count DESC, mg.genre ASC LIMIT 5"
        )
        ok_h9, err_h9 = verify_sql_evidence([parse_one(sql_h9, read="sqlite")], bench_schema, {
            "intent": "data_question",
            "user_request": "List the top 5 genres by count of movies rated 8.0 or higher.",
            "plan": [step_h9],
            "step_index": 0,
        })
        self.assertTrue(ok_h9, err_h9)

        # 3. M7 split_subrequests keeps comma-separated trailing metrics in one query
        m7_q = "Compare Action and Drama movies: for each genre, show total movies, movies with rankscore >= 8.0, and average rankscore."
        self.assertEqual(split_subrequests(m7_q), [m7_q])

        # 4. M10 reconcile abstains on explicit schema_absence even when the other reader keeps a date filter + proxy count
        from agent.nodes.reconcile import reconcile_deterministic
        interp_a = {
            "restated_request": "Find actor who appeared in most roles in 1990s.",
            "entity": "actors",
            "measures": [{"name": "wins", "aggregate": "COUNT", "column": {"table": "roles", "column": "*"}}],
            "filters": [{"column": {"table": "movies", "column": "year"}, "operator": ">=", "value": "1990", "origin": "user_words"}],
            "tables_needed": ["actors", "roles", "movies"],
        }
        interp_b = {
            "restated_request": "Which actor won the most Oscars in the 1990s",
            "entity": "actors",
            "missing_facts": ["No awards or Oscars table/column exists in the schema."],
            "tables_needed": ["actors"],
        }
        rec = reconcile_deterministic(interp_a, interp_b, bench_schema)
        self.assertEqual(rec.decision, "cannot_answer")

    def test_shared_hub_calendar_extraction_olap_like_and_entity_group_key(self):
        import sqlite3
        import tempfile
        from contextlib import closing
        from pathlib import Path
        from sqlglot import parse_one

        import config
        from agent.evidence import verify_sql_evidence
        from db import olap_cache
        from db.inspector import schema_from_connection
        from db.relationships import resolve_contribution_plan

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "hub_synth.db"
            with closing(sqlite3.connect(db_path)) as conn:
                conn.executescript(
                    """
                    CREATE TABLE items (item_id INTEGER, title TEXT);
                    CREATE UNIQUE INDEX pk_items ON items(item_id);
                    CREATE TABLE item_labels (item_id INTEGER, label TEXT);
                    CREATE UNIQUE INDEX pk_labels ON item_labels(item_id, label);
                    CREATE TABLE events (actor_id INTEGER, item_id INTEGER, score REAL, event_on TEXT, created_at INTEGER, yr INTEGER);
                    CREATE UNIQUE INDEX pk_events ON events(actor_id, item_id);
                    CREATE TABLE event_tags (actor_id INTEGER, item_id INTEGER, tag TEXT);

                    INSERT INTO items VALUES (1, 'Alpha'), (2, 'Alpha'), (3, 'Beta');
                    INSERT INTO item_labels VALUES (1, 'Core'), (2, 'Core'), (3, 'Edge');
                    INSERT INTO events VALUES
                        (10, 1, 5.0, '2015-03-01', 100, 2015),
                        (10, 2, 5.0, '2020-07-15', 200, 2020),
                        (11, 3, 4.0, '2020-08-01', 150, 2020);
                    INSERT INTO event_tags VALUES (10, 1, 'Ambient'), (10, 2, 'AMBIENT ');
                    """
                )
                conn.execute("INSERT INTO event_tags VALUES (11, 3, ?)", ("chill\x00ambient",))
                conn.commit()
                hub_schema = schema_from_connection(conn)

            # 1. Shared unique-key hub without declared FKs resolves cleanly and verifies both direct & via-hub SQL
            contrib = resolve_contribution_plan(hub_schema, "item_labels", "events", db_path=db_path)
            self.assertEqual(contrib["outcome"], "ok")
            self.assertEqual(contrib["kind"], "shared_hub")
            self.assertEqual(contrib["hub_table"], "items")
            self.assertTrue(contrib["needs_dedup"])

            step_hub = {
                "kind": "sql",
                "target_entity": "item_labels",
                "group_by": [{"table": "item_labels", "column": "label"}],
                "aggregates": [{"table": "events", "column": "score", "function": "AVG", "distinct": False}],
                "contribution_proof": contrib,
            }
            st_hub = {"intent": "data_question", "user_request": "For each label show average score", "plan": [step_hub], "step_index": 0}
            ok_dir, err_dir = verify_sql_evidence(
                [parse_one("SELECT il.label, COUNT(DISTINCT il.item_id), COUNT(e.score), AVG(e.score) FROM item_labels il LEFT JOIN events e ON e.item_id = il.item_id GROUP BY il.label", read="sqlite")],
                hub_schema, st_hub,
            )
            self.assertTrue(ok_dir, err_dir)
            ok_via, err_via = verify_sql_evidence(
                [parse_one("SELECT il.label, COUNT(DISTINCT il.item_id), AVG(e.score) FROM item_labels il JOIN items ci ON ci.item_id = il.item_id LEFT JOIN events e ON e.item_id = ci.item_id GROUP BY il.label", read="sqlite")],
                hub_schema, st_hub,
            )
            self.assertTrue(ok_via, err_via)

            # 2. Calendar extraction on TEXT date column works; numeric bucket on integer yr without decade still blocked
            step_cal = {
                "kind": "sql",
                "target_entity": "events",
                "group_by": [{"table": "events", "column": "event_on"}],
                "aggregates": [{"table": "events", "column": "*", "function": "COUNT", "distinct": False}],
                "order_by": [{"table": "events", "column": "event_on", "direction": "ASC"}],
            }
            st_cal = {
                "intent": "data_question",
                "user_request": "Compare activity in 2015 versus 2020 using event_on: count events in each of those two years.",
                "plan": [step_cal, {"kind": "sql", "target_entity": "events"}],
                "step_index": 0,
            }
            for sql_cal in (
                "SELECT SUBSTR(event_on, 1, 4) AS yr_lbl, COUNT(*) FROM events WHERE (event_on >= '2015-01-01' AND event_on < '2016-01-01') OR (event_on >= '2020-01-01' AND event_on < '2021-01-01') GROUP BY SUBSTR(event_on, 1, 4) ORDER BY yr_lbl ASC",
                "SELECT strftime('%Y', event_on) AS yr_lbl, COUNT(*) FROM events WHERE event_on >= '2015-01-01' GROUP BY strftime('%Y', event_on) ORDER BY yr_lbl ASC",
            ):
                ok_cal, err_cal = verify_sql_evidence([parse_one(sql_cal, read="sqlite")], hub_schema, st_cal)
                self.assertTrue(ok_cal, err_cal)

            step_num = {
                "kind": "sql",
                "target_entity": "events",
                "group_by": [{"table": "events", "column": "yr"}],
                "aggregates": [{"table": "events", "column": "*", "function": "COUNT", "distinct": False}],
            }
            ok_bad_num, _ = verify_sql_evidence(
                [parse_one("SELECT FLOOR(yr / 10) * 10 AS b, COUNT(*) FROM events GROUP BY FLOOR(yr / 10) * 10", read="sqlite")],
                hub_schema,
                {"intent": "data_question", "user_request": "Count events per year.", "plan": [step_num], "step_index": 0},
            )
            self.assertFalse(ok_bad_num)

            # 3. Case-explicit LOWER(col) LIKE '%sub%' is OLAP-eligible and parity-safe (including NUL bytes)
            sql_like_low = "SELECT DISTINCT item_id FROM event_tags WHERE LOWER(tag) LIKE '%ambient%' ORDER BY item_id"
            ok_olap, reason_olap = olap_cache._evaluate_olap_eligibility(db_path, [sql_like_low])
            self.assertTrue(ok_olap, reason_olap)
            ok_raw_like, reason_raw = olap_cache._evaluate_olap_eligibility(
                db_path, ["SELECT item_id FROM event_tags WHERE tag LIKE '%Ambient%'"],
            )
            self.assertFalse(ok_raw_like)
            self.assertEqual(reason_raw, "sqlite_collation_or_glob")

            orig_min = config.OLAP_CACHE_MIN_BYTES
            config.OLAP_CACHE_MIN_BYTES = 1
            try:
                self.assertIsNotNone(olap_cache.ensure_duckdb_cache(db_path))
                olap_res = olap_cache.run_olap_readonly(db_path, [sql_like_low])
                self.assertIsNotNone(olap_res)
                self.assertTrue(olap_res.ok, olap_res.error)
                self.assertEqual(olap_res.rows, [[1], [2]])
            finally:
                config.OLAP_CACHE_MIN_BYTES = orig_min

            # 4. Cross-entity GROUP BY item key allowed when phrasing asks for top N items; flat unprojected filter-join gives EXISTS hint
            step_top = {
                "kind": "sql",
                "target_entity": "events",
                "group_by": [{"table": "items", "column": "title"}],
                "aggregates": [{"table": "events", "column": "created_at", "function": "MAX", "distinct": False}],
                "order_by": [{"table": "events", "column": "created_at", "function": "MAX", "direction": "DESC"}],
                "limit": 5,
                "metric_relationships": [
                    {"entity_table": "items", "entity_column": "item_id", "fact_table": "events", "fact_column": "item_id", "source": "verified_key"}
                ],
            }
            ok_top, err_top = verify_sql_evidence(
                [parse_one("SELECT c.title, MAX(e.created_at) AS latest_at FROM events e JOIN items c ON e.item_id = c.item_id WHERE e.actor_id = 10 GROUP BY c.item_id, c.title ORDER BY MAX(e.created_at) DESC LIMIT 5", read="sqlite")],
                hub_schema,
                {"intent": "data_question", "user_request": "What are the top 5 items actor 10 scored 5.0?", "plan": [step_top], "step_index": 0},
            )
            self.assertTrue(ok_top, err_top)

            step_filt = {
                "kind": "sql",
                "target_entity": "items",
                "group_by": [{"table": "items", "column": "item_id"}, {"table": "items", "column": "title"}],
                "aggregates": [{"table": "events", "column": "score", "function": "AVG", "distinct": False}],
                "having": [{"aggregate": "COUNT", "column": {"table": "events", "column": "*"}, "operator": ">=", "threshold": 1}],
                "order_by": [{"table": "events", "column": "score", "function": "AVG", "direction": "DESC"}],
                "limit": 3,
                "metric_relationships": [
                    {"entity_table": "items", "entity_column": "item_id", "fact_table": "events", "fact_column": "item_id", "source": "verified_key"}
                ],
            }
            st_filt = {"intent": "data_question", "user_request": "Top 3 Core items with >= 1 event", "plan": [step_filt], "step_index": 0}
            ok_flat, err_flat = verify_sql_evidence(
                [parse_one("SELECT c.item_id, c.title, agg.avg_s FROM (SELECT item_id, AVG(score) AS avg_s, COUNT(*) AS cnt FROM events GROUP BY item_id) agg JOIN items c ON c.item_id = agg.item_id JOIN item_labels il ON il.item_id = c.item_id WHERE il.label = 'Core' AND agg.cnt >= 1 ORDER BY agg.avg_s DESC LIMIT 3", read="sqlite")],
                hub_schema, st_filt,
            )
            self.assertFalse(ok_flat)
            self.assertIn("EXISTS", err_flat)
            ok_exists, err_exists = verify_sql_evidence(
                [parse_one("SELECT c.item_id, c.title, agg.avg_s FROM (SELECT item_id, AVG(score) AS avg_s, COUNT(*) AS cnt FROM events GROUP BY item_id) agg JOIN items c ON c.item_id = agg.item_id WHERE EXISTS (SELECT 1 FROM item_labels il WHERE il.item_id = c.item_id AND il.label = 'Core') AND agg.cnt >= 1 ORDER BY agg.avg_s DESC LIMIT 3", read="sqlite")],
                hub_schema, st_filt,
            )
            self.assertTrue(ok_exists, err_exists)

            # 5. Comparison IN/OR same-col predicate sets + weighted CTE SUM/COUNT + unique-index non-sensitive child branch
            step_cmp = {
                "kind": "sql",
                "target_entity": "item_labels",
                "group_by": [{"table": "item_labels", "column": "label"}],
                "predicates": [
                    {"table": "item_labels", "column": "label", "operator": "like", "value": "Core"},
                    {"table": "item_labels", "column": "label", "operator": "like", "value": "Edge"},
                ],
                "aggregates": [
                    {"table": "item_labels", "column": "item_id", "function": "COUNT", "distinct": True},
                    {"table": "events", "column": "*", "function": "COUNT", "distinct": False},
                    {"table": "events", "column": "score", "function": "AVG", "distinct": False},
                ],
                "order_by": [{"table": "item_labels", "column": "label", "direction": "ASC"}],
                "contribution_proof": contrib,
            }
            st_cmp = {
                "intent": "data_question",
                "user_request": "Compare Core and Edge labels: count items, total events, average score.",
                "plan": [step_cmp],
                "step_index": 0,
            }
            for sql_cmp in (
                "WITH e_agg AS (SELECT item_id, COUNT(*) AS cnt, SUM(score) AS sum_s FROM events GROUP BY item_id) SELECT il.label, COUNT(DISTINCT il.item_id), COALESCE(SUM(e.cnt), 0), SUM(e.sum_s) / NULLIF(SUM(e.cnt), 0) FROM item_labels il LEFT JOIN e_agg e ON e.item_id = il.item_id WHERE il.label IN ('Core', 'Edge') GROUP BY il.label ORDER BY il.label ASC",
                "SELECT il.label, COUNT(DISTINCT il.item_id), COUNT(e.item_id), AVG(e.score) FROM item_labels il LEFT JOIN events e ON e.item_id = il.item_id WHERE (LOWER(il.label) = 'core' OR LOWER(il.label) = 'edge') GROUP BY il.label ORDER BY il.label ASC",
            ):
                ok_cmp, err_cmp = verify_sql_evidence([parse_one(sql_cmp, read="sqlite")], hub_schema, st_cmp)
                self.assertTrue(ok_cmp, err_cmp)

            # Negative check: omitting one of the comparison values ('Edge') must still fail
            ok_miss_cmp, _ = verify_sql_evidence(
                [parse_one("SELECT il.label, COUNT(DISTINCT il.item_id), COUNT(e.item_id), AVG(e.score) FROM item_labels il LEFT JOIN events e ON e.item_id = il.item_id WHERE il.label IN ('Core') GROUP BY il.label ORDER BY il.label ASC", read="sqlite")],
                hub_schema, st_cmp,
            )
            self.assertFalse(ok_miss_cmp)

            # Variant where target_entity is parent hub ('items') and item_labels has unique index (item_id, label)
            step_hub_parent = {
                "kind": "sql",
                "target_entity": "items",
                "group_by": [{"table": "item_labels", "column": "label"}],
                "predicates": step_cmp["predicates"],
                "aggregates": step_cmp["aggregates"],
                "order_by": step_cmp["order_by"],
                "metric_relationships": [
                    {"entity_table": "items", "entity_column": "item_id", "fact_table": "item_labels", "fact_column": "item_id", "source": "verified_key"},
                    {"entity_table": "items", "entity_column": "item_id", "fact_table": "events", "fact_column": "item_id", "source": "verified_key"},
                ],
            }
            ok_hp, err_hp = verify_sql_evidence(
                [parse_one("SELECT il.label, COUNT(DISTINCT il.item_id), COUNT(e.item_id), AVG(e.score) FROM item_labels il JOIN items i ON i.item_id = il.item_id LEFT JOIN events e ON e.item_id = i.item_id WHERE il.label IN ('Core', 'Edge') GROUP BY il.label ORDER BY il.label ASC", read="sqlite")],
                hub_schema,
                {"intent": "data_question", "user_request": "Compare Core and Edge labels: count items, total events, average score.", "plan": [step_hub_parent], "step_index": 0},
            )
            self.assertTrue(ok_hp, err_hp)

            # Negative check: child table WITHOUT unique index (event_tags) still triggers Join fanout when combined with events
            step_no_uniq = {
                "kind": "sql",
                "target_entity": "items",
                "group_by": [{"table": "event_tags", "column": "tag"}],
                "aggregates": [
                    {"table": "event_tags", "column": "item_id", "function": "COUNT", "distinct": True},
                    {"table": "events", "column": "score", "function": "AVG", "distinct": False},
                ],
                "metric_relationships": [
                    {"entity_table": "items", "entity_column": "item_id", "fact_table": "event_tags", "fact_column": "item_id", "source": "verified_key"},
                    {"entity_table": "items", "entity_column": "item_id", "fact_table": "events", "fact_column": "item_id", "source": "verified_key"},
                ],
            }
            ok_nu, err_nu = verify_sql_evidence(
                [parse_one("SELECT et.tag, COUNT(DISTINCT et.item_id), AVG(e.score) FROM event_tags et JOIN items i ON i.item_id = et.item_id LEFT JOIN events e ON e.item_id = i.item_id GROUP BY et.tag", read="sqlite")],
                hub_schema,
                {"intent": "data_question", "user_request": "Per tag show item count and avg score.", "plan": [step_no_uniq], "step_index": 0},
            )
            self.assertFalse(ok_nu)
            self.assertIn("Join fanout", err_nu)
