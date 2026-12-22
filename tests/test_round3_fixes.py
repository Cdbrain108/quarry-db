"""Regression tests for Round 3 architectural fixes across constraints, evidence, planner, reconcile, and dependencies."""
from unittest import TestCase
from unittest.mock import patch

from sqlglot import parse_one

import config
from agent.contracts.read import verify_sql_against_contract
from agent.evidence import verify_sql_evidence
from agent.grounding import parse_in_values
from agent.nodes.intent import intent_check
from agent.nodes.planner import _ground_metric_entities
from agent.nodes.reconcile import diff_specs, reconcile_deterministic
from agent.planning.dependencies import _check_binding_compatibility
from agent.schemas import PlanResult, Step
from agent.spec_bridge import spec_to_step
from agent.sql_constraints import _conditions, _guarded_count_owner
from agent.state import new_turn_state
from db.relationships import resolve_metric_relationship
from sqlglot.optimizer.scope import traverse_scope


class TestRound3Fixes(TestCase):
    def setUp(self):
        self.imdb_like_schema = {
            "directors": {
                "kind": "table",
                "columns": [
                    {"name": "id", "type": "INTEGER", "pk": True, "not_null": True},
                    {"name": "first_name", "type": "VARCHAR(100)"},
                    {"name": "last_name", "type": "VARCHAR(100)"},
                ],
                "foreign_keys": [],
            },
            "movies": {
                "kind": "table",
                "columns": [
                    {"name": "id", "type": "INTEGER", "pk": True, "not_null": True},
                    {"name": "name", "type": "VARCHAR(100)"},
                    {"name": "year", "type": "INTEGER"},
                    {"name": "rankscore", "type": "DOUBLE"},
                ],
                "foreign_keys": [],
            },
            "movies_directors": {
                "kind": "table",
                "columns": [
                    {"name": "director_id", "type": "INTEGER", "pk": 1, "not_null": True},
                    {"name": "movie_id", "type": "INTEGER", "pk": 2, "not_null": True},
                ],
                "unique_indexes": [["director_id", "movie_id"]],
                "foreign_keys": [
                    {"from": "director_id", "table": "directors", "to": "id"},
                    {"from": "movie_id", "table": "movies", "to": "id"},
                ],
            },
            "movies_genres": {
                "kind": "table",
                "columns": [
                    {"name": "movie_id", "type": "INTEGER", "pk": 1, "not_null": True},
                    {"name": "genre", "type": "VARCHAR(100)", "pk": 2, "not_null": True},
                ],
                "unique_indexes": [["movie_id", "genre"]],
                "foreign_keys": [
                    {"from": "movie_id", "table": "movies", "to": "id"},
                ],
            },
            "actors": {
                "kind": "table",
                "columns": [
                    {"name": "id", "type": "INTEGER", "pk": True, "not_null": True},
                    {"name": "first_name", "type": "VARCHAR(100)"},
                    {"name": "last_name", "type": "VARCHAR(100)"},
                ],
                "foreign_keys": [],
            },
            "roles": {
                "kind": "table",
                "columns": [
                    {"name": "actor_id", "type": "INTEGER", "pk": 1, "not_null": True},
                    {"name": "movie_id", "type": "INTEGER", "pk": 2, "not_null": True},
                    {"name": "role", "type": "VARCHAR(100)", "pk": 3, "not_null": True},
                ],
                "foreign_keys": [
                    {"from": "actor_id", "table": "actors", "to": "id"},
                    {"from": "movie_id", "table": "movies", "to": "id"},
                ],
            },
        }
        self.ml_like_schema = {
            "movies": {
                "kind": "table",
                "columns": [
                    {"name": "movieId", "type": "INTEGER"},
                    {"name": "title", "type": "TEXT"},
                ],
                "foreign_keys": [],
            },
            "movie_genres": {
                "kind": "table",
                "columns": [
                    {"name": "movieId", "type": "INTEGER"},
                    {"name": "genre", "type": "TEXT"},
                ],
                "foreign_keys": [],
            },
            "ratings": {
                "kind": "table",
                "columns": [
                    {"name": "userId", "type": "INTEGER"},
                    {"name": "movieId", "type": "INTEGER"},
                    {"name": "rating", "type": "REAL"},
                    {"name": "timestamp", "type": "INTEGER"},
                ],
                "foreign_keys": [],
            },
        }

    def test_is_not_null_and_sentinel_predicates(self):
        sc_not_null = traverse_scope(parse_one("SELECT m.id FROM movies m WHERE m.rankscore IS NOT NULL", read="sqlite"))[-1]
        self.assertIn(
            ("movies", "rankscore", "not_null", ""),
            _conditions(sc_not_null.expression.args["where"].this, sc_not_null, self.imdb_like_schema, {}, frozenset()),
        )
        self.assertEqual(
            _guarded_count_owner(sc_not_null, sc_not_null.expression.args["where"].this, self.imdb_like_schema),
            "movies",
        )
        sc_is_null = traverse_scope(parse_one("SELECT m.id FROM movies m WHERE m.rankscore IS NULL", read="sqlite"))[-1]
        self.assertIn(
            ("movies", "rankscore", "is_null", ""),
            _conditions(sc_is_null.expression.args["where"].this, sc_is_null, self.imdb_like_schema, {}, frozenset()),
        )
        self.assertIsNone(
            _guarded_count_owner(sc_is_null, sc_is_null.expression.args["where"].this, self.imdb_like_schema),
        )

        for sentinel in ("NULL", ""):
            st = {
                "intent": "data_question",
                "user_request": "Directors with >= 10 rated movies and highest average rankscore",
                "plan": [{
                    "kind": "sql",
                    "target_entity": "directors",
                    "predicates": [{"table": "movies", "column": "rankscore", "operator": "!=", "value": sentinel}],
                    "aggregates": [{"table": "movies", "column": "rankscore", "function": "AVG"}],
                    "group_by": [
                        {"table": "directors", "column": "id"},
                        {"table": "directors", "column": "first_name"},
                        {"table": "directors", "column": "last_name"},
                    ],
                    "having": [{"aggregate": "COUNT", "column": {"table": "movies", "column": "id"}, "operator": ">=", "threshold": 10}],
                    "order_by": [{"table": "movies", "column": "rankscore", "direction": "DESC", "function": "AVG"}],
                    "limit": 5,
                    "metric_relationships": [{"entity_table": "directors", "entity_column": "id", "fact_table": "movies_directors", "fact_column": "director_id", "source": "declared_fk", "coverage": "declared"}],
                    "required_joins": [{"entity_table": "movies", "entity_column": "id", "fact_table": "movies_directors", "fact_column": "movie_id", "source": "declared_fk", "coverage": "declared"}],
                }],
                "step_index": 0,
            }
            good_sql = (
                "SELECT d.first_name, d.last_name, AVG(m.rankscore) AS avg_rankscore "
                "FROM directors d JOIN movies_directors md ON md.director_id = d.id "
                "JOIN movies m ON m.id = md.movie_id WHERE m.rankscore IS NOT NULL "
                "GROUP BY d.id, d.first_name, d.last_name HAVING COUNT(m.id) >= 10 "
                "ORDER BY AVG(m.rankscore) DESC LIMIT 5"
            )
            ok, err = verify_sql_evidence([parse_one(good_sql, read="sqlite")], self.imdb_like_schema, st)
            self.assertTrue(ok, err)

            missing_sql = good_sql.replace(" WHERE m.rankscore IS NOT NULL", "")
            bad_ok, bad_err = verify_sql_evidence([parse_one(missing_sql, read="sqlite")], self.imdb_like_schema, st)
            self.assertFalse(bad_ok)
            self.assertIn("IS NOT NULL", bad_err)

        # Planner sanitizes numeric != '' predicate to != 'NULL' before SQL generation
        pr = PlanResult(
            requested_entity="directors",
            steps=[Step(
                id=1, kind="sql", target_entity="directors", description="Top directors",
                predicates=[{"table": "movies", "column": "rankscore", "operator": "!=", "value": ""}],
                aggregates=[{"table": "movies", "column": "rankscore", "function": "AVG"}],
            )],
        )
        plan = [pr.steps[0].model_dump()]
        _ground_metric_entities(
            pr, plan, {"user_request": "Directors by average rankscore"}, self.imdb_like_schema, [],
            lambda a, b: resolve_metric_relationship(self.imdb_like_schema, a, b),
        )
        self.assertEqual(plan[0]["predicates"][0]["value"], "NULL")

    def test_window_row_number_cte_preserves_entity_grain(self):
        step = {
            "kind": "sql",
            "target_entity": "directors",
            "predicates": [{"table": "movies", "column": "rankscore", "operator": "!=", "value": ""}],
            "aggregates": [{"table": "movies", "column": "rankscore", "function": "AVG"}],
            "group_by": [
                {"table": "directors", "column": "id"},
                {"table": "directors", "column": "first_name"},
                {"table": "directors", "column": "last_name"},
            ],
            "having": [{"aggregate": "COUNT", "column": {"table": "movies", "column": "*"}, "operator": ">=", "threshold": 20}],
            "order_by": [{"table": "movies", "column": "rankscore", "direction": "DESC", "function": "AVG"}],
            "limit": 1,
            "metric_relationships": [{"entity_table": "directors", "entity_column": "id", "fact_table": "movies_directors", "fact_column": "director_id", "source": "declared_fk", "coverage": "declared"}],
            "required_joins": [{"entity_table": "movies", "entity_column": "id", "fact_table": "movies_directors", "fact_column": "movie_id", "source": "declared_fk", "coverage": "declared"}],
        }
        st = {
            "intent": "data_question",
            "user_request": "Among directors with at least 20 rated movies, who has the highest average rankscore? Show their lowest-rated movie.",
            "plan": [step],
            "step_index": 0,
        }
        sql_outer = (
            "WITH director_stats AS ("
            "  SELECT d.id AS director_id, d.first_name, d.last_name, AVG(m.rankscore) AS avg_rankscore, COUNT(m.id) AS rated_count "
            "  FROM directors d JOIN movies_directors md ON md.director_id = d.id JOIN movies m ON m.id = md.movie_id "
            "  WHERE m.rankscore IS NOT NULL GROUP BY d.id, d.first_name, d.last_name HAVING COUNT(m.id) >= 20"
            "), top_director AS ("
            "  SELECT director_id, first_name, last_name, avg_rankscore FROM director_stats ORDER BY avg_rankscore DESC LIMIT 1"
            "), lowest_movie AS ("
            "  SELECT md.director_id, m.name AS movie_name, ROW_NUMBER() OVER (PARTITION BY md.director_id ORDER BY m.rankscore ASC, m.id ASC) AS rn "
            "  FROM movies_directors md JOIN movies m ON m.id = md.movie_id WHERE m.rankscore IS NOT NULL"
            ") "
            "SELECT td.first_name, td.last_name, td.avg_rankscore, lm.movie_name "
            "FROM top_director td JOIN lowest_movie lm ON lm.director_id = td.director_id "
            "WHERE lm.rn = 1 ORDER BY td.avg_rankscore DESC LIMIT 1"
        )
        ok, err = verify_sql_evidence([parse_one(sql_outer, read="sqlite")], self.imdb_like_schema, st)
        self.assertTrue(ok, err)

        # Negative control: omitting rn = 1 breaks 1-row-per-entity guarantee
        no_rn_sql = sql_outer.replace("WHERE lm.rn = 1 ", "")
        bad_ok, _ = verify_sql_evidence([parse_one(no_rn_sql, read="sqlite")], self.imdb_like_schema, st)
        self.assertFalse(bad_ok)

    def test_unique_per_group_count_and_distinct_error_wording(self):
        step = {
            "kind": "sql",
            "target_entity": "movies_genres",
            "predicates": [
                {"table": "movies_genres", "column": "genre", "operator": "=", "value": "Action"},
                {"table": "movies_genres", "column": "genre", "operator": "=", "value": "Drama"},
            ],
            "aggregates": [
                {"table": "movies_genres", "column": "movie_id", "function": "COUNT", "distinct": None},
                {"table": "movies_genres", "column": "movie_id", "function": "COUNT", "distinct": True},
                {"table": "movies", "column": "rankscore", "function": "AVG", "distinct": None},
            ],
            "group_by": [{"table": "movies_genres", "column": "genre"}],
            "order_by": [{"table": "movies_genres", "column": "genre", "direction": "ASC"}],
        }
        sql = (
            "SELECT mg.genre, COUNT(mg.movie_id) AS total_movies, "
            "COUNT(CASE WHEN m.rankscore >= 8.0 THEN m.id END) AS hi_movies, "
            "AVG(m.rankscore) AS avg_score "
            "FROM movies_genres mg JOIN movies m ON m.id = mg.movie_id "
            "WHERE LOWER(mg.genre) IN (LOWER('Action'), LOWER('Drama')) "
            "GROUP BY mg.genre ORDER BY mg.genre ASC"
        )
        ok, err = verify_sql_evidence([parse_one(sql, read="sqlite")], self.imdb_like_schema, {
            "intent": "data_question",
            "user_request": "Compare Action and Drama movies: show total movies, movies with rankscore >= 8.0, and average rankscore.",
            "plan": [step],
            "step_index": 0,
        })
        self.assertTrue(ok, err)

        contract = {
            "version": "v3",
            "entity": "movies_genres",
            "requires_planning": False,
            "measures": [{"aggregate": "COUNT", "table": "movies_genres", "column": "movie_id"}],
        }
        self.assertEqual(
            verify_sql_against_contract(contract, [parse_one(sql, read="sqlite")], self.imdb_like_schema, step, {"user_request": "Compare Action and Drama movies"}),
            [],
        )

        # When user explicitly asks "distinct", non-distinct COUNT still fails with explicit COUNT(DISTINCT ...) message
        distinct_ok, distinct_err = verify_sql_evidence([parse_one(sql, read="sqlite")], self.imdb_like_schema, {
            "intent": "data_question",
            "user_request": "Compare Action and Drama movies: show distinct movie count and average rankscore.",
            "plan": [step],
            "step_index": 0,
        })
        self.assertFalse(distinct_ok)
        self.assertIn("COUNT(DISTINCT movies_genres.movie_id)", distinct_err)

    def test_camel_case_id_verified_ids_from_stage_bindings(self):
        step = {
            "kind": "sql",
            "target_entity": "ratings",
            "predicates": [
                {"table": "ratings", "column": "userId", "operator": "=", "value": 175325},
                {"table": "ratings", "column": "rating", "operator": "=", "value": 5.0},
            ],
            "aggregates": [{"table": "ratings", "column": "timestamp", "function": "MAX"}],
            "group_by": [{"table": "ratings", "column": "movieId"}],
            "order_by": [{"table": "ratings", "column": "timestamp", "direction": "DESC", "function": "MAX"}],
            "limit": 5,
            "result_ref": {"source_name": "top_rater", "source_step_id": 0, "role": "ratings", "column": "userId"},
        }
        st = {
            "intent": "data_question",
            "user_request": "Retrieve top 5 movies rated 5.0 by user 175325",
            "plan": [step],
            "step_index": 0,
            "stage_bindings": [{
                "stage_id": 0,
                "result_name": "top_rater",
                "bindings": {
                    "rows": [[175325, 33332]],
                    "columns": ["userId", "rating_count"],
                    "roles": {"ratings": {"table": "ratings", "columns": ["userId"], "values": {"userId": [175325]}}},
                },
            }],
        }
        good = "SELECT r.movieId, MAX(r.timestamp) AS max_ts FROM ratings r WHERE r.userId = 175325 AND r.rating = 5.0 GROUP BY r.movieId ORDER BY max_ts DESC LIMIT 5"
        ok, err = verify_sql_evidence([parse_one(good, read="sqlite")], self.ml_like_schema, st)
        self.assertTrue(ok, err)

        # Negative control: unverified ID value is still rejected
        bad = good.replace("175325", "999999")
        bad_st = {**st, "user_request": "Retrieve top 5 movies rated 5.0 by that user"}
        bad_ok, _ = verify_sql_evidence([parse_one(bad, read="sqlite")], self.ml_like_schema, bad_st)
        self.assertFalse(bad_ok)

    def test_entity_id_role_alias_and_read_boundary_top_n_split(self):
        binding = {
            "columns": ["id", "first_name", "last_name"],
            "roles": {
                "actors": {"table": "actors", "columns": ["id"], "value_type": "entity_id", "values": {"id": [1]}},
            },
        }
        self.assertIsNone(_check_binding_compatibility({"role": "entity_id", "column": "id"}, binding, label="stage 1"))
        self.assertIsNotNone(_check_binding_compatibility({"role": "directors", "column": "id"}, binding, label="stage 1"))

        seen_schemas = []

        def _fake_invoke(llm, schema_cls, *args, **kwargs):
            seen_schemas.append(getattr(schema_cls, "__name__", str(schema_cls)))
            if getattr(schema_cls, "__name__", "") == "ReadBoundary":
                raise AssertionError("ReadBoundary must not merge distinct top-N subset")
            from agent.schemas import IntentResult
            return IntentResult(intent="data_question"), 1, None, None

        st = new_turn_state(
            "Which actor appeared in the most movies? Show their name, total movie count, and their top 5 movies by rankscore.",
            "imdb",
        )
        with patch("agent.nodes.intent.invoke_structured", side_effect=_fake_invoke), \
             patch("agent.nodes.intent.manager.list_databases", return_value=["imdb"]):
            out = intent_check(st, object())
        self.assertNotIn("ReadBoundary", seen_schemas)
        self.assertEqual(len(out["subrequests"]), 2)
        self.assertEqual(out["user_request"], "Which actor appeared in the most movies?")

    def test_ground_metric_entities_preserves_contract_entity_and_upgrades_fanout_bridge_order(self):
        pr = PlanResult(
            requested_entity="movie_genres",
            steps=[Step(
                id=1, kind="sql", target_entity="movie_genres",
                description="Top movies belonging to Action and Sci-Fi",
                aggregates=[{"table": "ratings", "column": "rating", "function": "AVG"}],
            )],
        )
        plan = [pr.steps[0].model_dump()]
        st = {
            "user_request": "Which movies belong to both Action and Sci-Fi genres?",
            "read_contract": {"entity": "movie_genres"},
        }
        res, _ = _ground_metric_entities(pr, plan, st, self.ml_like_schema, [], lambda a, b: None)
        self.assertEqual(plan[0]["target_entity"], "movie_genres")
        self.assertEqual(res.requested_entity, "movie_genres")

        # H4 bridge fanout order_by upgrade: COUNT(movies_directors.*) -> COUNT(DISTINCT movies_directors.movie_id)
        pr_h4 = PlanResult(
            requested_entity="directors",
            steps=[Step(
                id=1, kind="sql", target_entity="directors",
                description="Directors with >=5 Action and >=5 Comedy movies",
                predicates=[
                    {"table": "movies_genres", "column": "genre", "operator": "=", "value": "Action"},
                    {"table": "movies_genres", "column": "genre", "operator": "=", "value": "Comedy"},
                ],
                aggregates=[{"table": "movies_directors", "column": "*", "function": "COUNT"}],
                order_by=[{"table": "movies_directors", "column": "*", "function": "COUNT", "direction": "DESC"}],
            )],
        )
        plan_h4 = [pr_h4.steps[0].model_dump()]
        _ground_metric_entities(
            pr_h4, plan_h4, {"user_request": "Which directors directed Action and Comedy movies?"},
            self.imdb_like_schema, [], lambda a, b: resolve_metric_relationship(self.imdb_like_schema, a, b),
        )
        self.assertEqual(plan_h4[0]["order_by"][0]["column"], "movie_id")
        self.assertTrue(plan_h4[0]["order_by"][0]["distinct"])

    def test_parse_in_values_reconcile_spec_bridge_and_hesitant_unknowns(self):
        self.assertEqual(parse_in_values("\"Drama', 'Comedy'"), ["Drama", "Comedy"])
        self.assertEqual(parse_in_values("['Comedy', 'Drama']"), ["Comedy", "Drama"])
        spec_a = {
            "restated_request": "Compare Drama and Comedy",
            "entity": "movie_genres",
            "tables_needed": ["movie_genres"],
            "group_by": [{"table": "movie_genres", "column": "genre"}],
            "measures": [{"name": "cnt", "aggregate": "COUNT", "column": {"table": "movie_genres", "column": "*"}}],
            "filters": [{"column": {"table": "movie_genres", "column": "genre"}, "operator": "in", "value": "\"Drama', 'Comedy'", "origin": "user_words"}],
            "confidence": "high",
        }
        spec_b = {
            **spec_a,
            "filters": [{"column": {"table": "movie_genres", "column": "genre"}, "operator": "in", "value": "['Comedy', 'Drama']", "origin": "user_words"}],
        }
        self.assertEqual(diff_specs(spec_a, spec_b, self.ml_like_schema), [])

        with patch.object(config, "NEW_FLOW", True):
            step = spec_to_step(spec_a, self.ml_like_schema, {"user_request": "Compare Drama and Comedy", "intent": "data_question"})
        self.assertIsNotNone(step)
        self.assertEqual(
            step["predicates"],
            [
                {"table": "movie_genres", "column": "genre", "operator": "=", "value": "Drama"},
                {"table": "movie_genres", "column": "genre", "operator": "=", "value": "Comedy"},
            ],
        )
        ok, err = verify_sql_evidence(
            [parse_one("SELECT genre, COUNT(*) FROM movie_genres WHERE genre IN ('Drama', 'Comedy') GROUP BY genre", read="sqlite")],
            self.ml_like_schema,
            {"intent": "data_question", "user_request": "Compare Drama and Comedy", "plan": [step], "step_index": 0},
        )
        self.assertTrue(ok, err)

        # Single-reader hesitation discharged when both readers agree on rankscore (diffs == [])
        chosen = {
            "restated_request": "Top 5 movies by rankscore",
            "entity": "movies",
            "tables_needed": ["movies"],
            "measures": [],
            "order_by": ["movies.rankscore DESC"],
            "limit": 5,
            "confidence": "high",
        }
        hesitant = {
            **chosen,
            "unknowns": [{"term": "rating", "options": ["rank score", "movie year"]}],
        }
        rec_ok = reconcile_deterministic(chosen, hesitant, self.imdb_like_schema, state={"user_request": "Top 5 highest-rated movies"})
        self.assertEqual(rec_ok.decision, "continue")

        # Negative control: when readers disagree on ordering, still ask user
        disagree = {**hesitant, "order_by": ["movies.year DESC"]}
        rec_ask = reconcile_deterministic(chosen, disagree, self.imdb_like_schema, state={"user_request": "Top 5 highest-rated movies"})
        self.assertEqual(rec_ask.decision, "ask_user")

    def test_child_fk_distinct_count_and_missing_outer_entity_message(self):
        step_m9 = {
            "kind": "sql",
            "target_entity": "movies",
            "aggregates": [{"table": "actors", "column": "id", "function": "COUNT", "distinct": True}],
            "group_by": [{"table": "movies", "column": "id"}, {"table": "movies", "column": "name"}],
            "order_by": [{"table": "actors", "column": "id", "direction": "DESC", "function": "COUNT", "distinct": True}],
            "limit": 5,
            "required_joins": [
                {"entity_table": "movies", "entity_column": "id", "fact_table": "roles", "fact_column": "movie_id", "source": "declared_fk", "coverage": "declared"},
                {"entity_table": "actors", "entity_column": "id", "fact_table": "roles", "fact_column": "actor_id", "source": "declared_fk", "coverage": "declared"},
            ],
        }
        sql_m9 = (
            "SELECT m.name, COUNT(DISTINCT r.actor_id) AS actor_count "
            "FROM movies m JOIN roles r ON r.movie_id = m.id "
            "GROUP BY m.id, m.name ORDER BY actor_count DESC LIMIT 5"
        )
        ok_m9, err_m9 = verify_sql_evidence([parse_one(sql_m9, read="sqlite")], self.imdb_like_schema, {
            "intent": "data_question",
            "user_request": "Which 5 movies have the most distinct actors? Show movie name and actor count.",
            "plan": [step_m9],
            "step_index": 0,
        })
        self.assertTrue(ok_m9, err_m9)

        # Missing outer entity gives explicit JOIN instruction instead of dead-end wording
        step_m8 = {"kind": "sql", "target_entity": "directors", "aggregates": [{"table": "roles", "column": "movie_id", "function": "COUNT", "distinct": True}]}
        bad_m8, err_m8 = verify_sql_evidence(
            [parse_one("SELECT md.director_id AS id FROM movies_directors md GROUP BY md.director_id", read="sqlite")],
            self.imdb_like_schema,
            {"intent": "data_question", "user_request": "Top director", "plan": [step_m8], "step_index": 0},
        )
        self.assertFalse(bad_m8)
        self.assertIn("Join `directors` directly in the outer query", err_m8)
