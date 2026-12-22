"""A filter-only child can qualify a parent once, regardless of duplicate tags."""
import sqlite3
from contextlib import closing
from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

from sqlglot import parse_one

import config
from agent.evidence import verify_sql_evidence
from agent.nodes.generate_sql import generate_sql
from agent.nodes.planner import _bind_membership_rank, planner
from agent.schemas import PlanResult, Step
from agent.state import new_turn_state
from db.relationships import resolve_metric_relationship


def table(**columns):
    return {"kind": "table", "foreign_keys": [],
            "columns": [{"name": k, "type": v, "pk": 0} for k, v in columns.items()]}


@patch.object(config, "NEW_FLOW", True)
class TestMembershipRank(TestCase):
    def setUp(self):
        self.schema = {"books": table(id="INTEGER", title="TEXT"),
                       "reviews": table(book_id="INTEGER", score="REAL"),
                       "tags": table(book_id="INTEGER", tag="TEXT")}
        self.schema["books"]["columns"][0]["pk"] = 1
        for name in ("reviews", "tags"):
            self.schema[name]["foreign_keys"] = [{"table": "books", "from": "book_id", "to": "id"}]
        question = "Which Mystery book with at least 2 reviews has the highest average score?"
        self.state = new_turn_state(question, "membership_control")
        self.state.update(intent="data_question", target_db="membership_control",
                          schema=self.schema, live_schema=self.schema, attempts=0, step_index=0)
        self.score = {"table": "reviews", "column": "score"}
        self.tag = {"table": "tags", "column": "tag"}
        self.key = {"table": "books", "column": "id"}
        having = [{"aggregate": "COUNT", "column": {"table": "reviews", "column": "*"},
                   "operator": ">=", "threshold": 2}]
        self.spec = {"entity": "books", "measures": [{"name": "mean_score", "aggregate": "AVG", "column": self.score}],
                     "filters": [{"column": self.tag, "operator": "=", "value": "Mystery", "origin": "user_words"}],
                     "group_by": [self.key], "having": having, "order_by": ["mean_score DESC"], "limit": 1,
                     "inclusion_policy": "matched_only", "tie_policy": "exact_limit", "confidence": "high",
                     "tables_needed": list(self.schema)}
        self.state["spec"] = self.spec
        self.step = Step(id=1, kind="sql", target_entity="books", description=question, limit=1,
                         aggregates=[{**self.score, "function": "AVG", "distinct": False}],
                         predicates=[{**self.tag, "operator": "=", "value": "Mystery"}],
                         having=having, group_by=[self.key],
                         order_by=[{**self.score, "function": "AVG", "direction": "DESC"}]).model_dump()
        self.reply = PlanResult(steps=[Step.model_validate(self.step)], requested_entity="books")
        self.step["metric_relationships"] = [self.link("books", "reviews")]

    def link(self, entity, child):
        return resolve_metric_relationship(self.schema, entity, child)

    def check_sql(self, step, sql):
        return verify_sql_evidence([parse_one(sql, read="sqlite")], self.schema, {**self.state, "plan": [step]})

    def test_planner_to_sql_no_draft_call_and_duplicates_do_not_qualify(self):
        with patch("agent.nodes.planner.invoke_structured", return_value=(self.reply, 1, None, None)):
            updates = planner(self.state, object())
        step = updates["plan"][0]
        with patch("agent.nodes.generate_sql.invoke_structured", side_effect=AssertionError("unexpected draft")):
            sql, = generate_sql({**self.state, **updates}, None)["current_sql"]
        self.assertIn("EXISTS(", sql)
        self.assertIn("HAVING COUNT(*) >= 2", sql)
        self.assertEqual(len(step["metric_relationships"]), 2)
        self.assertEqual(self.check_sql(step, sql), (True, None))
        self.assertFalse(self.check_sql(step, sql.replace("HAVING COUNT(*) >= 2", ""))[0])
        with closing(sqlite3.connect(":memory:")) as conn:
            conn.executescript("""
                CREATE TABLE books(id INTEGER PRIMARY KEY, title TEXT);
                CREATE TABLE reviews(book_id INTEGER, score REAL);
                CREATE TABLE tags(book_id INTEGER, tag TEXT);
                INSERT INTO books VALUES (1,'Short'),(2,'Eligible'),(3,'Other');
                INSERT INTO reviews VALUES (1,10),(2,6),(2,8),(3,9),(3,10);
                INSERT INTO tags VALUES (1,'Mystery'),(1,'Mystery'),(2,'Mystery'),(3,'Travel');
            """)
            self.assertEqual(conn.execute(sql).fetchall(), [(2, "Eligible", 7.0)])

    def test_flat_join_is_rejected(self):
        sql = """SELECT b.id, b.title, AVG(r.score) AS mean_score FROM books b
                 JOIN reviews r ON r.book_id=b.id JOIN tags t ON t.book_id=b.id
                 WHERE t.tag='Mystery' GROUP BY b.id,b.title HAVING COUNT(*)>=2
                 ORDER BY mean_score DESC,b.id ASC LIMIT 1"""
        ok, reason = self.check_sql(self.step, sql)
        self.assertFalse(ok)
        self.assertIn("fanout", reason.lower())

    def test_child_grain_rebased_only_on_verified_join(self):
        groups = [{"table": "reviews", "column": "book_id"}, {"table": "books", "column": "title"}]
        self.spec.update(entity="reviews", group_by=groups)
        self.step["group_by"] = deepcopy(groups)
        _bind_membership_rank(self.step, self.state, self.schema, self.link)
        self.assertEqual(self.step["group_by"], [self.key, groups[1]])
        self.assertEqual(self.spec["group_by"], groups)
        self.assertEqual(self.check_sql(self.step, self.step["verified_read_sql"]), (True, None))

    def test_normal_parent_join_and_two_measured_children_are_unchanged(self):
        for change in ({"predicates": []}, {"predicates": [{**self.score, "operator": ">", "value": 0}]},
                       {"include_unmatched": True},
                       {"aggregates": [*self.step["aggregates"], {**self.tag, "function": "COUNT"}]}):
            step = {**self.step, **change}
            original = deepcopy(step)
            _bind_membership_rank(step, self.state, self.schema, Mock(side_effect=AssertionError))
            self.assertEqual(step, original)
        self.state["user_request"] = "Which book with at least 2 reviews has the highest average score?"
        sql = """SELECT b.id,b.title,AVG(r.score) AS mean_score FROM reviews r
                 JOIN books b ON b.id=r.book_id GROUP BY b.id,b.title
                 HAVING COUNT(*)>=2 ORDER BY mean_score DESC,b.id ASC LIMIT 1"""
        self.assertEqual(self.check_sql({**self.step, "predicates": []}, sql), (True, None))

    def test_missing_or_wrong_membership_proof_and_unique_lookup_decline(self):
        for link in (None, {**self.link("books", "tags"), "entity_column": "title"}):
            _bind_membership_rank(self.step, self.state, self.schema, Mock(return_value=link))
            self.assertNotIn("verified_read_sql", self.step)
        self.schema["tags"]["columns"][0]["pk"] = 1
        _bind_membership_rank(self.step, self.state, self.schema, self.link)
        self.assertNotIn("verified_read_sql", self.step)

    def test_disagreement_and_extended_requests_keep_original_plan(self):
        for change in ({"having": []}, {"offset": 1}, {"limit": 3}, {"read_requirements": ["extra"]},
                       {"group_by": [{"table": "books", "column": "title"}]},
                       {"predicates": [{**self.tag, "operator": "=", "value": "Travel"}]}):
            step = {**self.step, **change}
            _bind_membership_rank(step, self.state, self.schema, self.link)
            self.assertNotIn("verified_read_sql", step)
        for suffix in (" Include all ties.", " Show only title.", " Exclude archived titles."):
            state = {**self.state, "user_request": self.state["user_request"] + suffix}
            _bind_membership_rank(self.step, state, self.schema, self.link)
            self.assertNotIn("verified_read_sql", self.step)

    def test_wrong_direction_and_ambiguous_keys_decline(self):
        state = {**self.state, "user_request": self.state["user_request"].replace("highest", "lowest")}
        _bind_membership_rank(self.step, state, self.schema, self.link)
        self.assertNotIn("verified_read_sql", self.step)
        self.schema["books"]["columns"][1]["pk"] = 2
        _bind_membership_rank(self.step, self.state, self.schema, self.link)
        self.assertNotIn("verified_read_sql", self.step)

    def test_membership_timeout_stays_a_relationship_stop(self):
        def resolver(schema, entity, child, **kwargs):
            if child == "tags":
                raise TimeoutError("proof timed out")
            return self.link(entity, child)

        with patch("agent.nodes.planner.invoke_structured", return_value=(self.reply, 1, None, None)), \
                patch("agent.nodes.planner.resolve_metric_relationship", side_effect=resolver):
            updates = planner(self.state, object())
        self.assertEqual(updates.get("stop_reason"), "relationship_timeout")
        self.assertFalse(updates.get("plan"))
