"""Rank the projected product on a spec-only database. No model or glossary required."""
import sqlite3
from contextlib import closing
from copy import deepcopy
from unittest.mock import patch

import pytest
from sqlglot import parse_one

from agent.evidence import verify_sql_evidence
from agent.nodes.planner import planner
from agent.nodes.static_check import static_check
from agent.schemas import PlanResult, Step
from agent.state import new_turn_state
from db.inspector import schema_from_connection


QUESTION = "Which customer spent the most money in total? Include their name and total spent."
PRODUCT = "SUM(o.quantity * p.price)"
QUERY = """SELECT c.name, {value} AS total_spent
           FROM customers c JOIN orders o ON c.id=o.customer_id
           JOIN products p ON o.product_id=p.id GROUP BY c.id, c.name
           ORDER BY {rank} DESC LIMIT 1"""


@pytest.fixture
def sales():
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("""
            CREATE TABLE customers(id INTEGER PRIMARY KEY, name TEXT NOT NULL);
            CREATE TABLE products(id INTEGER PRIMARY KEY, price INTEGER NOT NULL);
            CREATE TABLE orders(id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id),
                                product_id INTEGER REFERENCES products(id), quantity INTEGER NOT NULL);
            INSERT INTO customers VALUES (1,'Small'),(2,'Large'),(3,'Mid');
            INSERT INTO products VALUES (1,2),(2,50),(3,80);
            INSERT INTO orders VALUES (1,1,1,20),(2,2,2,2),(3,2,1,3),(4,3,3,1);
        """)
        yield db


def build(db, key=("customers", "name"), changes=None, question=QUESTION, *, expect_stop=False,
          steps_n=1, spec_present=True, aggregates=None, order_fn="SUM"):
    schema = schema_from_connection(db)
    groups = [dict(table="customers", column=c) for c in ("id", "name")]
    label = dict(name="name", aggregate="NONE", column=groups[1], formula="")
    amount = dict(name="total_spent", aggregate="SUM", column=None,
                  formula="SUM(orders.quantity * products.price)")
    spec = dict(entity="customers", confidence="high", tables_needed=list(schema),
                measures=[label, amount], group_by=groups, order_by=["total_spent DESC"],
                limit=1, tie_policy="exact_limit", filters=[], having=[], inclusion_policy="matched_only")
    spec.update(changes or {})
    state = new_turn_state(question, "rank_case")
    state.update(intent="data_question", target_db="rank_case", schema=schema, live_schema=schema)
    if spec_present:
        state["spec"] = spec
    order = [dict(table=key[0], column=key[1], function=order_fn, direction="DESC")] if key else []
    reply = PlanResult(requested_entity="customers", steps=[Step(
        id=i + 1, kind="sql", target_entity="customers", description=question, group_by=groups,
        aggregates=list(aggregates or []), order_by=order, limit=spec["limit"])
        for i in range(steps_n)])
    original = deepcopy(spec)
    with patch("agent.nodes.planner.invoke_structured", return_value=(reply, 1, None, None)) as stub:
        updates = planner(state, object())
    stub.assert_called_once()
    assert spec == original
    if expect_stop:
        assert not updates.get("plan")
        assert updates.get("decision_verdict") == "abstain" and updates["status"] == "failed"
        assert updates["execution_status"] == "cannot_answer" and "product ranking" in updates["cannot_do_reason"]
        return
    assert updates.get("plan"), updates
    return {**state, **updates}


def accepted(state, sql):
    return verify_sql_evidence([parse_one(sql, read="sqlite")], state["schema"], state)[0]


@pytest.mark.parametrize("key", [("customers", "name"), ("orders", "quantity"), ("products", "price"), None])
def test_rank_uses_product_instead_of_placeholder(sales, key):
    state = build(sales, key)
    step = state["plan"][0]
    assert step.get("rank_amount_product") is True and not step["order_by"]
    good = QUERY.format(value=PRODUCT, rank="total_spent")
    assert not static_check({**state, "current_sql": [good]}).get("last_error")
    assert sales.execute(good).fetchall() == [("Large", 106)]
    wrong = QUERY.format(value=PRODUCT, rank="SUM(o.quantity)")
    assert sales.execute(wrong).fetchall() == [("Small", 40)]
    assert not accepted(state, wrong)


@pytest.mark.parametrize("value,rank", [
    ("SUM((p.price) * (o.quantity))", "total_spent"),
    ("SUM(quantity * price)", "2"),
    (PRODUCT, "SUM((price * quantity))"),
])
def test_equivalent_rank(sales, value, rank):
    state = build(sales)
    sql = QUERY.format(value=value, rank=rank)
    assert accepted(state, sql)
    assert sales.execute(sql).fetchall() == [("Large", 106)]


@pytest.mark.parametrize("value,rank", [
    ("SUM(o.quantity)", "total_spent"),
    ("SUM(p.price * p.price)", "total_spent"),
    (PRODUCT, "SUM(p.price)"),
    (PRODUCT, "SUM(o.quantity * o.id)"),
    (PRODUCT + " AS actual, SUM(o.quantity)", "total_spent"),
])
def test_operand_or_misleading_alias_fails(sales, value, rank):
    assert not accepted(build(sales, ("orders", "quantity")), QUERY.format(value=value, rank=rank))


@pytest.mark.parametrize("key", [None, ("customers", "name"), ("orders", "quantity")])
@pytest.mark.parametrize("change", [
    {"order_by": ["total_spent ASC"]}, {"limit": 2}, {"tie_policy": "all_ties"},
    {"order_by": ["total_spent DESC", "customers.name ASC"]}, {"offset": 1},
    {"result_distinct": "distinct"}, {"result_distinct": "all"},
    # Hardened recognition (verification §5): comma-joined, qualified and
    # direction-synonym spellings of the same product order must not bypass.
    {"order_by": ["total_spent DESC, customers.name ASC"]},
    {"order_by": ["customers.total_spent DESC"]},
    {"order_by": ["total_spent descending"]},
    {"order_by": ["total_spent descending DESC"]},
    {"order_by": ["total_spent DESC, quantity ASC"]},
])
def test_unproved_product_rank_stops_before_sql(sales, key, change):
    build(sales, key, change, expect_stop=True)


def test_two_product_ranks_cannot_use_one_binding(sales):
    measures = [dict(name=name, aggregate="SUM", column=None, formula=formula)
                for name, formula in [("total_spent", "SUM(orders.quantity * products.price)"),
                                      ("weighted", "SUM(orders.quantity * orders.product_id)")]]
    build(sales, None, {"measures": measures}, expect_stop=True)


def test_lowercase_sum_aggregate_is_recognized(sales):
    label = dict(name="name", aggregate="NONE", column=dict(table="customers", column="name"), formula="")
    amount = dict(name="total_spent", aggregate="sum", column=None,
                  formula="SUM(orders.quantity * products.price)")
    build(sales, None, {"measures": [label, amount], "order_by": ["total_spent ASC"]}, expect_stop=True)


def test_unrelated_label_order_is_not_promoted(sales):
    step = build(sales, changes={"order_by": ["name DESC"]}, order_fn=None)["plan"][0]
    assert not step.get("rank_amount_product") and step["order_by"]


def test_plain_sum_keeps_its_order(sales):
    measure = dict(name="total_spent", aggregate="SUM", column=dict(table="orders", column="quantity"))
    state = build(sales, ("orders", "quantity"), {"measures": [measure], "tables_needed": ["customers", "orders"]},
                  "Which customer has the highest total quantity? Include their name and total quantity.")
    step = state["plan"][0]
    assert not step.get("amount_product") and not step.get("rank_amount_product")
    assert step["order_by"][0]["column"] == "quantity"
    sql = QUERY.format(value="SUM(o.quantity)", rank="total_spent")
    sql = sql.replace("JOIN products p ON o.product_id=p.id ", "")
    ok, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], state["schema"], state)
    assert ok, reason
    assert sales.execute(sql).fetchall() == [("Small", 20)]


# --- Residual item 1 (verification-perfectfix §4): multi-step / absent-spec ---

@pytest.mark.parametrize("changes", [None, {"offset": 1}, {"order_by": ["total_spent ASC"]},
                                     {"limit": 2}])
def test_multistep_unproved_product_rank_stops_before_sql(sales, changes):
    build(sales, ("orders", "quantity"), changes, steps_n=2, expect_stop=True)


def test_absent_spec_unproved_product_placeholder_stops_before_sql(sales):
    build(sales, ("orders", "quantity"), spec_present=False, expect_stop=True)


def test_absent_spec_plain_quantity_ranking_is_untouched(sales):
    state = build(sales, ("orders", "quantity"), spec_present=False,
                  question="Which customer has the highest total quantity? "
                           "Include their name and total quantity.")
    step = state["plan"][0]
    assert not step.get("amount_product") and step["order_by"]


def test_absent_spec_label_order_is_untouched(sales):
    state = build(sales, ("customers", "name"), spec_present=False)
    assert state["plan"][0]["order_by"]


def _ranked_sql(extra=""):
    return (f"SELECT c.name, {PRODUCT} AS total_spent{extra} FROM customers c "
            "JOIN orders o ON c.id=o.customer_id JOIN products p ON o.product_id=p.id "
            "GROUP BY c.id, c.name ORDER BY total_spent DESC LIMIT 1")


@pytest.mark.parametrize("extra,guarded", [(", SUM(o.quantity) AS total_quantity", True),
                                            (", SUM(p.price) AS total_price", False),
                                            (", COUNT(o.id) AS n", True)])
def test_extra_projection_rejects_on_product_ranked_step(sales, extra, guarded):
    state = build(sales, ("orders", "quantity"))
    ok, reason = verify_sql_evidence([parse_one(_ranked_sql(extra), read="sqlite")],
                                     state["schema"], state)
    assert not ok, reason
    if guarded:  # Price SUM is already stopped earlier by the fanout proof.
        assert "product measure" in reason, reason


def test_separately_requested_quantity_projection_is_allowed(sales):
    question = ("Which customer spent the most money in total? Include their name, "
                "total spent as well as the total quantity.")
    qty = [dict(table="orders", column="quantity", function="SUM")]
    state = build(sales, None, question=question, aggregates=qty)
    sql = _ranked_sql(", SUM(o.quantity) AS total_quantity")
    ok, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], state["schema"], state)
    assert ok, reason
    assert sales.execute(sql).fetchall() == [("Large", 106, 5)]


def test_separately_requested_operand_sum_is_preserved(sales):
    question = ("Which customer spent the most money in total? Include their name, "
                "total spent as well as the total quantity.")
    qty = [dict(table="orders", column="quantity", function="SUM")]
    state = build(sales, None, question=question, aggregates=qty)
    step = state["plan"][0]
    assert step.get("rank_amount_product") is True
    assert any(a.get("column") == "quantity" for a in step["aggregates"])


def test_masterfix_a1_a3_unproved_rank_variants(sales):
    # Candidate-23 master-fixes 01 (A1/A3): proved DESC/LIMIT-1 steps pass both
    # entry points; nulls/leading/mixed/quoted/formula/duplicate direction
    # spellings, unnamed second product, offset/all_ties, and top-N/bottom/
    # worst wordings must abstain.
    from agent.nodes.planner import _unproved_product_rank_any

    schema = schema_from_connection(sales)
    groups = [dict(table="customers", column="id"), dict(table="customers", column="name")]
    label = dict(name="name", aggregate="NONE", column=groups[1], formula="")
    amount = dict(name="total_spent", aggregate="SUM", column=None,
                  formula="SUM(orders.quantity * products.price)")
    base_spec = dict(entity="customers", confidence="high", tables_needed=list(schema),
                     measures=[label, amount], group_by=groups, order_by=["total_spent DESC"],
                     limit=1, tie_policy="exact_limit", filters=[], having=[],
                     inclusion_policy="matched_only")
    proved_step = dict(kind="sql", target_entity="customers",
                       amount_product=[["orders", "quantity"], ["products", "price"]],
                       rank_amount_product=True, limit=1, offset=0,
                       order_by=[dict(table="orders", column="quantity", function="SUM", direction="DESC")])
    q_winner = "Which customer spent the most money in total? Include their name and total spent."
    assert not _unproved_product_rank_any(proved_step, base_spec, q_winner)
    assert not _unproved_product_rank_any(
        proved_step, base_spec, "Which customer spent the most in the last 3 years?")
    for st_over, sp_over, req in [
        (proved_step, {**base_spec, "order_by": ["total_spent DESC NULLS LAST"]}, q_winner),
        (proved_step, {**base_spec, "order_by": ["total_spent NULLS FIRST"]}, q_winner),
        (proved_step, {**base_spec, "order_by": ["ASC total_spent"]}, q_winner),
        (proved_step, {**base_spec, "order_by": ["ASC total_spent DESC"]}, q_winner),
        (proved_step, {**base_spec, "order_by": ['"total_spent" ASC']}, q_winner),
        (proved_step, {**base_spec, "order_by": ["SUM(orders.quantity * products.price) ASC"]}, q_winner),
        (dict(kind="sql"), {**base_spec, "order_by": ["total_spent descending DESC"]}, q_winner),
        (proved_step, {**base_spec, "measures": [label, amount,
         dict(name="", aggregate="SUM", formula="orders.quantity * products.price")]}, q_winner),
        ({**proved_step, "offset": 1}, {}, q_winner),
        ({**proved_step, "tie_policy": "all_ties"}, {}, q_winner),
        (proved_step, {}, "Who are the top 10 customers by spend?"),
        (proved_step, {}, "Show first twelve customers by revenue."),
        (proved_step, {}, "Which customer had bottom revenue?"),
        (proved_step, {}, "Which customer had the worst revenue?"),
    ]:
        assert _unproved_product_rank_any(st_over, sp_over, req), (st_over, sp_over, req)


def test_masterfix_a2_planner_prompt_preserves_carriers(sales):
    # Candidate-23 master-fixes 01 (A2): the planner preservation prompt must
    # carry limit/offset/result_distinct/entity/measures/filters tokens.
    schema = schema_from_connection(sales)
    groups = [dict(table="customers", column="id"), dict(table="customers", column="name")]
    specs = dict(entity="customers", confidence="high", tables_needed=list(schema),
                 measures=[dict(name="name", aggregate="NONE", column=groups[1], formula="")],
                 group_by=groups, order_by=["total_spent DESC"], limit=1,
                 tie_policy="exact_limit", filters=[], having=[], inclusion_policy="matched_only",
                 offset=0, result_distinct="all")
    captured = {}

    def fake_invoke(llm, schema_cls, sys_prompt, payload, *args, **kwargs):
        captured["prompt"] = sys_prompt
        reply = PlanResult(requested_entity="customers", steps=[Step(
            id=1, kind="sql", target_entity="customers", description=QUESTION,
            group_by=groups, order_by=[dict(table="customers", column="id", direction="ASC")], limit=1)])
        return reply, 1, None, None

    state = new_turn_state(QUESTION, "rank_case")
    state.update(intent="data_question", target_db="rank_case", schema=schema,
                 live_schema=schema, spec=specs)
    with patch("agent.nodes.planner.invoke_structured", side_effect=fake_invoke):
        planner(state, object())
    for tok in ("limit", "offset", "result_distinct", "entity", "measures", "filters"):
        assert tok in captured.get("prompt", ""), captured.get("prompt", "")


def test_b1_heading_contract_and_label_allowance(sales):
    # Candidate-23 B1: the spec-named product heading must not be decorated
    # (customer_total_spent), and a positively requested label (name) is
    # projectable even when it is not a group key or NONE measure; absent or
    # excluded label requests still reject.
    state = build(sales)
    good = QUERY.format(value=PRODUCT, rank="total_spent")
    assert accepted(state, good)
    decorated = good.replace("AS total_spent", "AS customer_total_spent")
    ok, err = verify_sql_evidence([parse_one(decorated, read="sqlite")], state["schema"], state)
    assert not ok and "Alias SUM(orders.quantity * products.price) as total_spent" in (err or ""), err

    labelled = deepcopy(state)
    labelled["plan"][0]["group_by"] = [dict(table="customers", column="id")]
    labelled["spec"]["group_by"] = [dict(table="customers", column="id")]
    labelled["spec"]["measures"] = [m for m in labelled["spec"]["measures"] if m.get("aggregate") == "SUM"]
    name_sql = good.replace("GROUP BY c.id, c.name", "GROUP BY c.id")
    assert accepted(labelled, name_sql)
    missing = deepcopy(labelled)
    missing["user_request"] = "Which customer spent the most money in total? Return total spent."
    missing["plan"][0]["description"] = missing["user_request"]
    ok, err = verify_sql_evidence([parse_one(name_sql, read="sqlite")], missing["schema"], missing)
    assert not ok and "Do not project customers.name unless requested" in (err or ""), err
    excluded = deepcopy(labelled)
    excluded["user_request"] = ("Which customer spent the most money in total? "
                                "Return total spent, but do not include their name.")
    excluded["plan"][0]["description"] = excluded["user_request"]
    ok, err = verify_sql_evidence([parse_one(name_sql, read="sqlite")], excluded["schema"], excluded)
    assert not ok, err
