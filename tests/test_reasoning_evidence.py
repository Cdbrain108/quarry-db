import json
import sqlite3
from collections import deque
from contextlib import closing
from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from agent.evidence import validate_narration, verify_plan_evidence, verify_sql_evidence
from agent.graph import build_graph, pending_interrupt, thread_config
from agent.schemas import (
    ColumnInspection,
    IntentResult,
    PlanResult,
    ReadPredicate,
    SqlResult,
    Step,
    WriteAction,
)
from agent.state import new_turn_state
from db.backends.postgres_backend import PostgresBackend
from db.inspector import get_schema, inspect_column_values
from db.manager import create_database
from safety.sql_guard import check
from tests.conftest import v2_interp


class _Model:
    def __init__(self, responses):
        self.responses = deque(responses)
        self.calls = []

    def with_structured_output(self, schema, **kwargs):
        model = self

        class _Call:
            def invoke(self, messages):
                model.calls.append((schema, json.loads(messages[-1][1])))
                item = model.responses.popleft()
                if isinstance(item, BaseException):
                    raise item
                assert isinstance(item, schema), f"Expected {schema.__name__}, got {type(item).__name__}"
                return item

        return _Call()


def _build_opaque_schema_a():
    path = create_database("opaque_alpha")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE rel_a (pk_a INTEGER PRIMARY KEY, attr_1 TEXT, attr_2 TEXT)")
        conn.execute(
            "CREATE TABLE rel_b (pk_b INTEGER PRIMARY KEY, ref_a INTEGER REFERENCES rel_a(pk_a), attr_2 TEXT)"
        )
        conn.executemany(
            "INSERT INTO rel_a VALUES (?, ?, ?)",
            [(1, "item-10", "K-9"), (2, "item-11", "M-2"), (3, "item-12", "K-9")],
        )
        conn.executemany(
            "INSERT INTO rel_b VALUES (?, ?, ?)",
            [(1, 1, "decoy_a"), (2, 2, "decoy_b")],
        )
    return path


def _build_opaque_schema_b():
    path = create_database("opaque_beta")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE catalog_x (id_x INTEGER PRIMARY KEY, code_val TEXT, label_val TEXT)")
        conn.execute(
            "CREATE TABLE record_y (id_y INTEGER PRIMARY KEY, x_ref INTEGER REFERENCES catalog_x(id_x), label_val TEXT)"
        )
        conn.executemany(
            "INSERT INTO catalog_x VALUES (?, ?, ?)",
            [(10, "K-9", "alpha"), (20, "M-2", "beta"), (30, "K-9", "gamma")],
        )
        conn.executemany(
            "INSERT INTO record_y VALUES (?, ?, ?)",
            [(1, 10, "decoy_x"), (2, 20, "decoy_y")],
        )
    return path


@pytest.mark.parametrize(
    ("db_builder", "db_name", "table", "col", "pk_col"),
    [
        (_build_opaque_schema_a, "opaque_alpha", "rel_a", "attr_2", "pk_a"),
        (_build_opaque_schema_b, "opaque_beta", "catalog_x", "code_val", "id_x"),
    ],
)
def test_unfamiliar_opaque_schemas_resolve_same_question_via_value_inspection(
    workspace, db_builder, db_name, table, col, pk_col
):
    db_builder()
    question = "How many primary records carry code K-9?"
    model = _Model([
        IntentResult(intent="data_question"),
        *v2_interp(question),
        PlanResult(
            requested_entity=table,
            requested_fact="count of K-9 records",
            inspect_columns=[ColumnInspection(table=table, column=col, match_values=["k-9", "K9"])],
            cannot_do_reason="I need to check how the requested code is stored first.",
        ),
        PlanResult(
            requested_entity=table,
            requested_fact="count of K-9 records",
            steps=[Step(id=1, kind="sql", target_entity=table, description=f"Count {table} with observed code")],
        ),
        SqlResult(statements=[f"SELECT COUNT({pk_col}) AS total FROM {table} WHERE {col} = 'K-9'"]),
    ])
    graph = build_graph(InMemorySaver(), model)
    state = graph.invoke(new_turn_state(question, db_name), thread_config(f"opaque-{db_name}"))
    assert state["status"] == "done"
    assert state["results"]["rows"] == [[2]]
    assert state["column_observations"][0]["status"] == "observed"
    assert state["column_observations"][0]["values"] == ["K-9"]
    assert state["telemetry"]["counters"]["value_inspections"] == 1


def test_misleading_decoy_column_rejected_after_observation_and_replan(workspace):
    path = create_database("misleading_db")
    with closing(sqlite3.connect(path)) as conn, conn:
        # Column `priority_flag` looks plausible by name, but holds legacy status codes, not requested value.
        conn.execute("CREATE TABLE tickets (id INTEGER PRIMARY KEY, priority_flag TEXT, region_code TEXT)")
        conn.executemany(
            "INSERT INTO tickets VALUES (?, ?, ?)",
            [(1, "archive", "apac"), (2, "legacy", "emea")],
        )

    model = _Model([
        IntentResult(intent="data_question"),
        *v2_interp("How many VIP tickets are open?"),
        PlanResult(
            requested_entity="tickets",
            requested_fact="VIP tier tickets",
            inspect_columns=[ColumnInspection(table="tickets", column="priority_flag", match_values=["VIP", "vip"])],
        ),
        PlanResult(
            requested_entity="tickets",
            requested_fact="VIP tier tickets",
            cannot_do_reason="Observed `tickets.priority_flag` values are legacy/archive flags; no VIP tier attribute exists.",
        ),
    ])
    graph = build_graph(InMemorySaver(), model)
    state = graph.invoke(new_turn_state("How many VIP tickets are open?", "misleading_db"), thread_config("decoy"))
    assert state["status"] == "failed"
    assert state["decision_verdict"] == "abstain"
    assert state["execution_status"] == "cannot_answer"
    assert any(entry.get("contradicts") for entry in state["evidence_ledger"])


def test_indistinguishable_candidates_trigger_clarify(workspace):
    _build_opaque_schema_a()
    model = _Model([
        IntentResult(intent="data_question"),
        *v2_interp("Count records matching attr_2"),
        PlanResult(
            requested_entity="rel_a",
            requested_fact="matching code",
            candidate_interpretations=[
                "Filter rel_a.attr_2 for primary entities",
                "Filter rel_b.attr_2 for child entries",
            ],
        ),
    ])
    graph = build_graph(InMemorySaver(), model)
    options = thread_config("indistinguishable")
    graph.invoke(new_turn_state("Count records matching attr_2", "opaque_alpha"), options)
    snap = graph.get_state(options)
    pending = pending_interrupt(snap)
    assert pending is not None
    assert pending["type"] == "clarify"
    assert "rel_a.attr_2" in pending["questions"][0] and "rel_b.attr_2" in pending["questions"][0]


def test_wrong_entity_same_value_rejected_by_plan_and_sql_gates(workspace):
    path = create_database("entities")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE accounts (id INTEGER PRIMARY KEY, status TEXT, label TEXT)")
        conn.execute(
            "CREATE TABLE invoices (id INTEGER PRIMARY KEY, account_id INTEGER REFERENCES accounts(id), status TEXT)"
        )
        conn.execute("INSERT INTO accounts VALUES (1, 'flagged', 'Acme'), (2, 'active', 'Beta')")
        conn.execute("INSERT INTO invoices VALUES (10, 2, 'flagged')")

    schema = get_schema(path)

    # 1. verify_plan_evidence rejects plan targeting E2 (`invoices`) when requested_entity == E1 (`accounts`) without rationale
    bad_plan = PlanResult(
        requested_entity="accounts",
        requested_fact="flagged accounts",
        steps=[Step(id=1, kind="sql", target_entity="invoices", description="Filter invoices status")],
    )
    plan_gate = verify_plan_evidence(bad_plan, schema, [], {})
    assert plan_gate["verdict"] == "abstain"
    assert plan_gate["stop_reason"] == "insufficient_evidence"

    # 2. verify_sql_evidence Case A: SQL only touches E2 (`invoices`) when requested_entity == `accounts`
    checked_a = check(["SELECT COUNT(*) FROM invoices WHERE status = 'flagged'"], schema)
    assert checked_a.ok
    ok_a, err_a = verify_sql_evidence(
        checked_a.expressions,
        schema,
        {"intent": "data_question", "requested_entity": "accounts"},
    )
    assert not ok_a and "accounts" in err_a

    # 3. verify_sql_evidence Case B: SQL joins E1 & E2, but filters E2.status instead of E1.status
    checked_b = check(
        ["SELECT a.id FROM accounts a JOIN invoices i ON i.account_id = a.id WHERE i.status = 'flagged'"],
        schema,
    )
    assert checked_b.ok
    ok_b, err_b = verify_sql_evidence(
        checked_b.expressions,
        schema,
        {"intent": "data_question", "requested_entity": "accounts"},
    )
    assert not ok_b and "invoices.status" in err_b


@pytest.mark.parametrize(("table", "title", "attribute"), [
    ("tickets", "title", "status"),
    ("work_items", "display_text", "stage_code"),
])
def test_wrong_category_is_repaired_before_rows_are_returned(table, title, attribute):
    path = create_database("support")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, {title} TEXT, {attribute} TEXT)")
        conn.executemany(f"INSERT INTO {table} VALUES (?, ?, ?)", [(1, "Actual match", "open"), (2, "Other item", "closed")])

    reasoned_filters = [ReadPredicate(table=table, column=attribute, operator="=", value="open")] if table == "work_items" else []
    correct_sql = f"SELECT {title} FROM {table} WHERE {attribute} = 'open'"
    model = _Model([
        IntentResult(intent="data_question"),
        *v2_interp("List the titles of the open tickets"),
        PlanResult(steps=[Step(id=1, kind="sql", description="List open ticket titles", target_entity=table,
                               predicates=reasoned_filters)]),
        SqlResult(statements=[f"SELECT {title} FROM {table} WHERE {attribute} = 'closed'"]),
        SqlResult(statements=[correct_sql]),
    ])
    graph = build_graph(InMemorySaver(), model)
    result = graph.invoke(new_turn_state("List the titles of the open tickets", "support"), thread_config("category"))
    assert result["results"]["rows"] == [["Actual match"]]
    assert result["step_sql"] == [correct_sql]
    assert result["telemetry"]["counters"]["data_statements"] == 1
    assert attribute in model.calls[-1][1]["error"]


def test_correlated_exists_and_cte_alias_preserve_the_requested_row_and_metric():
    path = create_database("review_board")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE tasks (id INTEGER PRIMARY KEY, label TEXT, score INTEGER);
            CREATE TABLE reviews (task_id INTEGER REFERENCES tasks(id), stage TEXT);
            INSERT INTO tasks VALUES (1, 'One', 0), (2, 'Two', 3), (3, 'Three', 8), (4, 'Four', 12);
            INSERT INTO reviews VALUES (1, 'ready'), (2, 'ready'), (3, 'ready'), (4, 'waiting');
        """)
    request = "Show average score for tasks where score > 3 with a ready review"
    valid = """WITH matched AS (
        SELECT t.score AS points FROM tasks t
        WHERE t.score > 3
            AND EXISTS (SELECT 1 FROM reviews r WHERE r.task_id = t.id AND r.stage = 'ready')
    ) SELECT AVG(points) FROM matched"""
    model = _Model([
        IntentResult(intent="data_question"),
        *v2_interp(request),
        PlanResult(steps=[Step(id=1, kind="sql", description=request, target_entity="tasks",
                               predicates=[ReadPredicate(table="reviews", column="stage", operator="=", value="ready")])]),
        SqlResult(statements=[valid.replace("t.score > 3", "t.score >= 3")]),
        SqlResult(statements=[valid]),
    ])
    graph = build_graph(InMemorySaver(), model)
    result = graph.invoke(new_turn_state(request, "review_board"), thread_config("review-board"))
    # Validate all rejected variants directly so the graph's retry budget remains independent of this test.
    schema = get_schema(path)
    for wrong in (valid.replace(" AND EXISTS", " OR EXISTS"), valid.replace("AVG(points)", "SUM(points)")):
        checked = check([wrong], schema)
        assert checked.ok
        assert not verify_sql_evidence(checked.expressions, schema, {
            "intent": "data_question", "requested_entity": "tasks", "user_request": request,
        })[0]
    assert result["step_sql"] == [valid]
    assert result["results"]["rows"] == [[8.0]]


def test_text_proxy_and_free_text_observation_not_promoted_to_verified_attribute(workspace):
    path = create_database("proxy_db")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, title TEXT, notes TEXT)")
        conn.execute(
            "INSERT INTO items VALUES (1, 'Widget', 'Customer wrote a long free-form review mentioning lightweight titanium frame and travel use.')"
        )
    schema = get_schema(path)

    # 1. Explicit is_proxy_only=True abstains
    proxy_plan = PlanResult(
        requested_entity="items",
        requested_fact="verified titanium material",
        is_proxy_only=True,
        steps=[Step(id=1, kind="sql", target_entity="items", description="Search notes text")],
    )
    gate = verify_plan_evidence(
        proxy_plan,
        schema,
        [{"table": "items", "column": "notes", "status": "observed", "matching": ["titanium"], "values": ["Customer wrote a long free-form review mentioning lightweight titanium frame and travel use."]}],
        {},
    )
    assert gate["verdict"] == "abstain"
    assert gate["stop_reason"] == "insufficient_evidence"

    # 2. Free-text observation without is_proxy_only marks ledger proxy_only=True, and validate_narration blocks proxy promotion
    non_flagged_plan = PlanResult(
        requested_entity="items",
        requested_fact="titanium items",
        steps=[Step(id=1, kind="sql", target_entity="items", description="Search notes")],
    )
    obs = [{
        "table": "items",
        "column": "notes",
        "status": "observed",
        "matching": ["titanium"],
        "values": [
            "Customer wrote a very detailed free-form review mentioning lightweight titanium frame and travel use in winter."
        ],
    }]
    gate2 = verify_plan_evidence(non_flagged_plan, schema, obs, {})
    assert any(entry.get("proxy_only") for entry in gate2["evidence_ledger"])
    ok_narr, err_narr = validate_narration(
        "Item 1 is verified as titanium.",
        {"columns": ["id"], "rows": [[1]], "truncated": False},
        gate2["evidence_ledger"],
    )
    assert not ok_narr and err_narr == "proxy_promotion"


def test_validate_narration_rejects_zero_row_contradictions_invented_numbers_and_truncation():
    # Zero-row contradiction
    ok_zero, err_zero = validate_narration(
        "Found 12 matching rows in the table.",
        {"columns": ["id", "name"], "rows": [], "truncated": False},
    )
    assert not ok_zero and err_zero == "zero_row_contradiction"

    # Invented numbers
    ok_inv, err_inv = validate_narration(
        "The total count is 3 and average score is 88.5.",
        {"columns": ["total"], "rows": [[3]], "truncated": False},
    )
    assert not ok_inv and err_inv == "invented_numbers:88.5"

    # Completeness claim on truncated preview
    ok_trunc, err_trunc = validate_narration(
        "Here is the complete list of all rows in the table (1, 2).",
        {"columns": ["id"], "rows": [[1], [2]], "truncated": True},
    )
    assert not ok_trunc and err_trunc == "truncation_completeness_claim"


def test_adapter_capability_matrix_sqlite_postgres_and_federation(school, monkeypatch):
    # 1. SQLite supports inspect_column_values
    obs = inspect_column_values(school, "students", "name", ["ana"], deadline=1e18)
    assert obs["status"] == "observed" and obs["values"] == ["Ana"]

    # 2. PostgreSQL rejects inspect_columns with explicit cannot_answer abstention
    monkeypatch.setattr(PostgresBackend, "list_databases", lambda self: ["supabase:agent_data"])
    monkeypatch.setattr(
        PostgresBackend,
        "get_schema",
        lambda self, target: {"items": {"kind": "table", "columns": [{"name": "id", "type": "bigint", "pk": 1}, {"name": "label", "type": "text", "pk": 0}], "foreign_keys": []}},
    )
    pg_model = _Model([
        IntentResult(intent="data_question"),
        *v2_interp("Check alpha items"),
        PlanResult(inspect_columns=[ColumnInspection(table="items", column="label", match_values=["alpha"])]),
    ])
    pg_graph = build_graph(InMemorySaver(), pg_model)
    pg_state = pg_graph.invoke(
        new_turn_state("Check alpha items", "supabase:agent_data", backend="postgres"),
        thread_config("matrix-pg"),
    )
    assert pg_state["status"] == "failed"
    assert pg_state["decision_verdict"] == "abstain"
    assert pg_state["execution_status"] == "cannot_answer"
    assert pg_state["stop_reason"] == "unsupported_inspection"

    # 3. DuckDB Federation rejects inspect_columns AND writes with explicit cannot_answer abstention
    shop = create_database("shop")
    with closing(sqlite3.connect(shop)) as conn, conn:
        conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, student_id INTEGER, note TEXT)")
        conn.execute("INSERT INTO orders VALUES (1, 1, 'urgent')")

    fed_inspect_model = _Model([
        IntentResult(intent="data_question"),
        PlanResult(inspect_columns=[ColumnInspection(table="shop.orders", column="note", match_values=["urgent"])]),
    ])
    fed_graph = build_graph(InMemorySaver(), fed_inspect_model)
    fed_state = fed_graph.invoke(
        new_turn_state(
            "Compare school students and shop orders",
            "school",
            selected_context={"school": ["students"], "shop": ["orders"]},
        ),
        thread_config("matrix-fed-inspect"),
    )
    assert fed_state["status"] == "failed"
    assert fed_state["decision_verdict"] == "abstain"
    assert fed_state["execution_status"] == "cannot_answer"
    assert fed_state["stop_reason"] == "unsupported_inspection"

    fed_write_model = _Model([
        IntentResult(intent="data_question"),
        PlanResult(steps=[Step(
            id=1,
            kind="sql",
            description="Delete order",
            write_actions=[WriteAction(operation="DELETE", object_name="orders")],
        )]),
    ])
    fed_write_graph = build_graph(InMemorySaver(), fed_write_model)
    fed_write_state = fed_write_graph.invoke(
        new_turn_state(
            "Delete orders matching school students",
            "school",
            selected_context={"school": ["students"], "shop": ["orders"]},
        ),
        thread_config("matrix-fed-write"),
    )
    assert fed_write_state["status"] == "failed"
    assert fed_write_state["decision_verdict"] == "abstain"
    assert fed_write_state["execution_status"] == "cannot_answer"
    assert fed_write_state["stop_reason"] == "unsupported_write"


def test_autonomous_discovery_expands_declared_fk_lookup_tables():
    from db.discovery import discover_context

    catalog = {
        "tpch_demo": {
            "schema": {
                "orders": {
                    "kind": "table",
                    "columns": [{"name": "o_orderkey", "type": "INTEGER"}, {"name": "o_custkey", "type": "INTEGER"}],
                    "foreign_keys": [{"table": "customer", "from": "o_custkey", "to": "c_custkey"}],
                },
                "customer": {
                    "kind": "table",
                    "columns": [{"name": "c_custkey", "type": "INTEGER"}, {"name": "c_nationkey", "type": "INTEGER"}],
                    "foreign_keys": [{"table": "nation", "from": "c_nationkey", "to": "n_nationkey"}],
                },
                "nation": {
                    "kind": "table",
                    "columns": [{"name": "n_nationkey", "type": "INTEGER"}, {"name": "n_name", "type": "TEXT"}],
                    "foreign_keys": [],
                },
            },
            "counts": {"orders": 500, "customer": 100, "nation": 25},
        },
        "retail_demo": {
            "schema": {
                "customers": {
                    "kind": "table",
                    "columns": [{"name": "id", "type": "INTEGER"}, {"name": "name", "type": "TEXT"}],
                    "foreign_keys": [],
                },
            },
            "counts": {"customers": 5},
        },
    }
    res = discover_context("Are there Indian or Pakistani customer details?", catalog)
    assert "tpch_demo" in res["tables_by_db"]
    assert "customer" in res["tables_by_db"]["tpch_demo"]
    assert "nation" in res["tables_by_db"]["tpch_demo"]

    multi_hop = discover_context("Show order totals", catalog)
    assert "orders" in multi_hop["tables_by_db"]["tpch_demo"]
    assert "customer" in multi_hop["tables_by_db"]["tpch_demo"]
    assert "nation" in multi_hop["tables_by_db"]["tpch_demo"]


def test_sql_guard_blocks_semicolon_multistatement_injection_and_attach(workspace):
    schema = {
        "students": {
            "kind": "table",
            "columns": [{"name": "id", "type": "INTEGER"}, {"name": "name", "type": "TEXT"}],
            "foreign_keys": [],
        }
    }
    injected = check(["SELECT id FROM students; DROP TABLE students"], schema)
    assert not injected.ok

    attached = check(["ATTACH DATABASE '/tmp/evil.db' AS evil"], schema)
    assert not attached.ok
