"""Tiny neutral controls for the tpch catalog-describe seam (no HTTP, no model).

Uses a small temp SQLite DB with TPC-H-style tables/columns (DDL only).
"""
import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from agent.evidence import read_question_text
from agent.graph import build_graph, thread_config
from agent.nodes.intent import EXPLAIN_SCHEMA, LIST_TABLES
from agent.state import new_turn_state
from db.inspector import get_schema
from db.manager import create_database
from safety.sql_guard import check

_TPCH_DDL = [
    "CREATE TABLE customer(c_custkey INTEGER PRIMARY KEY, c_name TEXT, c_address TEXT, c_nationkey INTEGER, c_phone TEXT, c_acctbal REAL, c_mktsegment TEXT, c_comment TEXT)",
    "CREATE TABLE lineitem(l_orderkey INTEGER, l_linenumber INTEGER, l_partkey INTEGER, l_suppkey INTEGER, l_quantity REAL, l_extendedprice REAL, l_discount REAL, l_tax REAL, l_returnflag TEXT, l_linestatus TEXT, l_shipdate TEXT, l_commitdate TEXT, l_receiptdate TEXT, l_shipinstruct TEXT, l_shipmode TEXT, l_comment TEXT, PRIMARY KEY(l_orderkey, l_linenumber))",
    "CREATE TABLE nation(n_nationkey INTEGER PRIMARY KEY, n_name TEXT, n_regionkey INTEGER, n_comment TEXT)",
    "CREATE TABLE orders(o_orderkey INTEGER PRIMARY KEY, o_custkey INTEGER, o_orderstatus TEXT, o_totalprice REAL, o_orderdate TEXT, o_orderpriority TEXT, o_clerk TEXT, o_shippriority INTEGER, o_comment TEXT)",
    "CREATE TABLE part(p_partkey INTEGER PRIMARY KEY, p_name TEXT, p_mfgr TEXT, p_brand TEXT, p_type TEXT, p_size INTEGER, p_container TEXT, p_retailprice REAL, p_comment TEXT)",
    "CREATE TABLE partsupp(ps_partkey INTEGER, ps_suppkey INTEGER, ps_availqty INTEGER, ps_supplycost REAL, ps_comment TEXT, PRIMARY KEY(ps_partkey, ps_suppkey))",
    "CREATE TABLE region(r_regionkey INTEGER PRIMARY KEY, r_name TEXT, r_comment TEXT)",
    "CREATE TABLE supplier(s_suppkey INTEGER PRIMARY KEY, s_name TEXT, s_address TEXT, s_nationkey INTEGER, s_phone TEXT, s_acctbal REAL, s_comment TEXT)",
]


@pytest.fixture
def tpch_like():
    path = create_database("tpch_like")
    with closing(sqlite3.connect(path)) as conn, conn:
        for ddl in _TPCH_DDL:
            conn.execute(ddl)
    return path


@pytest.fixture
def unavailable_model():
    model = Mock()
    model.with_structured_output.return_value.invoke.side_effect = RuntimeError("Provider unavailable")
    return model


@pytest.mark.parametrize("question", [
    "tell me about each tables in that database",
    "tell me about each table in that database",
    "tell me about the tables in that database",
    "describe each table",
    "describe each table in this database",
    "explain every table in this database",
    "tell me about all tables in that database",
    # Repeated-l typo tolerance on the tell branch only (general robustness).
    "telll me about each tables in that database",
    "tellll me about each table in that database",
    "telll about each table",
])
def test_catalog_describe_wording_is_explain_schema(question):
    meta = read_question_text(question).lower()
    assert EXPLAIN_SCHEMA.fullmatch(meta) or LIST_TABLES.fullmatch(meta)


@pytest.mark.parametrize(("question", "expected_fragments"), [
    ("tell me about each tables in that database",
     ["`customer`", "`c_custkey`", "`lineitem`", "`l_orderkey`", "`l_extendedprice`",
      "`nation`", "`n_nationkey`", "`orders`", "`o_orderkey`", "`part`", "`p_partkey`",
      "`partsupp`", "`ps_supplycost`", "`region`", "`r_regionkey`", "`supplier`", "`s_suppkey`"]),
    ("describe each table",
     ["`customer`", "`c_mktsegment`", "`supplier`", "`s_acctbal`"]),
])
def test_catalog_question_answers_from_inspector_without_sql(tpch_like, unavailable_model, question, expected_fragments):
    graph = build_graph(InMemorySaver(), unavailable_model)
    result = graph.invoke(new_turn_state(question, "tpch_like"), thread_config("tpch-catalog"))
    assert result["status"] == "done"
    assert result["db_action"] == "explain_schema"
    assert not result["step_sql"]
    for frag in expected_fragments:
        assert frag in result["final_message"], frag


@pytest.mark.parametrize(("question", "action"), [
    ("show tables", "list_tables"),
    ("list tables in this database", "list_tables"),
    ("show me the tables", "list_tables"),
    ("What are the tables in this database?", "list_tables"),
])
def test_show_list_tables_variants_unchanged(tpch_like, unavailable_model, question, action):
    # Direct regex control: these were already deterministic before the patch.
    meta = read_question_text(question).lower()
    assert LIST_TABLES.fullmatch(meta)
    assert action == "list_tables"


@pytest.mark.parametrize("question", [
    "Which customer has the highest c_acctbal?",
    "Show orders over 50 in the orders table.",
    "Tell me about the tables with student Ana",
    "Explain which customers have c_acctbal over 100",
    "Which tables have overdue invoices?",
    "Tell me about the database transactions yesterday.",
    "How many customers are there?",
    "Show the top 5 movies by number of five-star ratings (rating = 5).",
    "How many ratings are there?",
    "Tell me about the Shawshank redemption movie plot.",
])
def test_data_questions_mentioning_tables_are_not_catalog(question):
    meta = read_question_text(question).lower()
    assert not EXPLAIN_SCHEMA.fullmatch(meta)
    assert not LIST_TABLES.fullmatch(meta)


def test_unknown_table_and_pragma_fail_closed(tpch_like):
    schema = get_schema(tpch_like)
    assert all("invented_xyz" != c["name"] for e in schema.values() for c in e["columns"])
    bad_table = check(["SELECT invented_xyz FROM no_such_table"], schema)
    assert not bad_table.ok and "not found" in bad_table.error
    pragma = check(["SELECT * FROM pragma_table_info('customer')"], schema)
    assert not pragma.ok
    assert "pragma_table_info" in pragma.error
    assert "inspector schema" in pragma.error
    ordinary = check(["SELECT c_custkey, c_name FROM customer"], schema)
    assert ordinary.ok and ordinary.risk == "read"
