import json
import sqlite3
from collections import deque
from contextlib import closing
from threading import Event
from time import monotonic, sleep

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.exceptions import OutputParserException
from langgraph.checkpoint.memory import InMemorySaver
from openai import APITimeoutError

import config
from agent.evidence import verify_sql_evidence
from agent.graph import build_graph, thread_config
from agent.nodes.inspect_env import inspect_env
from agent.schemas import ColumnInspection, IntentResult, PlanResult, SqlResult, Step
from agent.state import new_turn_state
from db.backends.sqlite_backend import SQLiteBackend
from db.inspector import cached_catalog_metadata, cached_schema_and_counts, get_schema
from db.manager import create_database
from db.sandbox import run_readonly_query
from safety.sql_guard import check
from web.api import create_app
from tests.conftest import v2_interp


class _QueueModel:
    def __init__(self, responses, *, on_call=None):
        self.responses = deque(responses)
        self.calls = []
        self.on_call = on_call

    def with_structured_output(self, schema, **kwargs):
        model = self

        class _Call:
            def invoke(self, messages):
                payload = json.loads(messages[-1][1])
                model.calls.append((schema, payload))
                if model.on_call:
                    model.on_call(schema, payload)
                item = model.responses.popleft()
                if isinstance(item, BaseException):
                    raise item
                assert isinstance(item, schema), f"Expected {schema.__name__}, got {type(item).__name__}"
                return item

        return _Call()


def _create_orders_customers_db():
    path = create_database("retail_mini")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, tier TEXT, credit_limit REAL)")
        conn.execute(
            "CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id), amount REAL)"
        )
        conn.executemany(
            "INSERT INTO customers VALUES (?, ?, ?, ?)",
            [(1, "Alice", "Gold-VIP", 1000.0), (2, "Bob", "Standard", 500.0)],
        )
        conn.executemany(
            "INSERT INTO orders VALUES (?, ?, ?)",
            [(10, 1, 100.0), (11, 1, 200.0), (12, 2, 50.0)],
        )
    return path


def test_fast_path_count_counters_block_inspection_even_if_plan_requests_it(school, monkeypatch):
    create_database("irrelevant_a")
    create_database("irrelevant_b")
    schema_calls = []
    load_schema = SQLiteBackend.get_schema

    def counted(self, target, **options):
        schema_calls.append(target)
        return load_schema(self, target, **options)

    monkeypatch.setattr(SQLiteBackend, "get_schema", counted)
    # Even if PlanResult would request inspect_columns, unambiguous count bypasses LLM & blocks inspection.
    model = _QueueModel([
        PlanResult(
            inspect_columns=[ColumnInspection(table="students", column="name")],
            steps=[Step(id=1, kind="sql", description="Count students")],
        ),
    ])
    graph = build_graph(InMemorySaver(), model)
    state = graph.invoke(new_turn_state("How many students are there?", "school", auto_discover=True), thread_config("fast-count"))
    assert state["status"] == "done"
    assert state["decision_verdict"] == "fast_path_execute"
    assert state["results"]["rows"] == [[3]]
    assert state["step_sql"] == ['SELECT COUNT(*) AS total FROM "students"']
    assert "JOIN" not in state["step_sql"][0].upper()
    counters = state["telemetry"]["counters"]
    assert counters["value_inspections"] == 0
    assert counters["data_statements"] == 1
    assert counters["actual_model_requests"] <= 1
    assert counters["schema_introspections"] == 1 and schema_calls == ["school"]
    assert len(model.calls) == 0


def test_metadata_open_cannot_block_turn_past_the_deadline(school, monkeypatch):
    entered, release, stopped = Event(), Event(), Event()

    def blocking_schema(self, target, *, cancel_event=None, deadline_mono=None):
        assert deadline_mono is not None
        entered.set()
        release.wait(1)
        if cancel_event.is_set():
            stopped.set()
        return {}

    monkeypatch.setattr(SQLiteBackend, "get_schema", blocking_schema)
    state = new_turn_state("Show tables", "school", turn_deadline_sec=0.12)
    state.update(intent="data_question", db_action="list_tables")
    try:
        start = monotonic()
        result = inspect_env(state)
        assert monotonic() - start < 0.6
        assert entered.is_set()
        assert result["status"] == "failed" and result["stop_reason"] == "budget_deadline"
    finally:
        release.set()
    assert stopped.wait(1)


def test_numeric_range_fast_path_skips_value_inspection(school):
    model = _QueueModel([
        IntentResult(intent="data_question"),
        *v2_interp("Show students with roll_number > 100"),
        PlanResult(
            requested_entity="students",
            inspect_columns=[ColumnInspection(table="students", column="roll_number", match_values=["100"])],
            steps=[Step(id=1, kind="sql", target_entity="students", description="Students with roll_number > 100")],
        ),
        SqlResult(statements=["SELECT name, roll_number FROM students WHERE roll_number > 100 ORDER BY id"]),
    ])
    graph = build_graph(InMemorySaver(), model)
    state = graph.invoke(
        new_turn_state("Show students with roll_number > 100", "school"),
        thread_config("numeric-range"),
    )
    assert state["status"] == "done"
    assert state["results"]["rows"] == [["Ben", 125], ["Cleo", 250]]
    assert state["telemetry"]["counters"]["value_inspections"] == 0
    assert len([s for s, _ in model.calls if s is PlanResult]) == 1


def test_category_spelling_resolved_and_join_fanout_and_redundancy_rules(workspace):
    path = _create_orders_customers_db()
    schema = get_schema(path)

    # 1. Unexpected category spelling resolved in 1 bounded inspection round + required join allowed
    model = _QueueModel([
        IntentResult(intent="data_question"),
        *v2_interp("Total order amount for gold tier customers"),
        PlanResult(
            requested_entity="orders",
            inspect_columns=[ColumnInspection(table="customers", column="tier", match_values=["gold", "vip"])],
        ),
        PlanResult(
            requested_entity="orders",
            entity_rationale="orders.customer_id references customers.id to filter by observed tier",
            steps=[Step(id=1, kind="sql", target_entity="orders", description="Sum orders for Gold-VIP customers")],
        ),
        SqlResult(statements=[
            "SELECT SUM(o.amount) AS total FROM orders o JOIN customers c ON c.id = o.customer_id WHERE c.tier = 'Gold-VIP'"
        ]),
    ])
    graph = build_graph(InMemorySaver(), model)
    state = graph.invoke(
        new_turn_state("Total order amount for gold tier customers", "retail_mini"),
        thread_config("cat-join"),
    )
    assert state["status"] == "done"
    assert state["results"]["rows"] == [[300.0]]
    assert state["telemetry"]["counters"]["value_inspections"] == 1

    # 2. Redundant join rejected
    red = check(
        ["SELECT COUNT(*) FROM orders o LEFT JOIN customers c ON c.id = o.customer_id"],
        schema,
    )
    ok_red, err_red = verify_sql_evidence(red.expressions, schema, {"intent": "data_question", "requested_entity": "orders"})
    assert not ok_red and "Redundant join" in err_red

    # 3. 1-to-many join inflating parent COUNT(*) and SUM(parent.col) rejected; COUNT(DISTINCT parent.pk) allowed
    fan_count = check(
        ["SELECT COUNT(*) FROM customers c JOIN orders o ON o.customer_id = c.id"],
        schema,
    )
    ok_fc, err_fc = verify_sql_evidence(
        fan_count.expressions, schema, {"intent": "data_question", "requested_entity": "customers"}
    )
    assert not ok_fc and "fanout" in err_fc.lower()

    fan_sum = check(
        ["SELECT SUM(c.credit_limit) FROM customers c JOIN orders o ON o.customer_id = c.id"],
        schema,
    )
    ok_fs, err_fs = verify_sql_evidence(
        fan_sum.expressions, schema, {"intent": "data_question", "requested_entity": "customers"}
    )
    assert not ok_fs and "fanout" in err_fs.lower()

    distinct_pk = check(
        ["SELECT COUNT(DISTINCT c.id) FROM customers c JOIN orders o ON o.customer_id = c.id"],
        schema,
    )
    ok_dp, err_dp = verify_sql_evidence(
        distinct_pk.expressions, schema, {"intent": "data_question", "requested_entity": "customers"}
    )
    assert ok_dp and err_dp is None


def test_wide_table_and_simulated_multi_million_row_stat1_bounds(workspace):
    path = create_database("wide_big")
    col_defs = ", ".join(["id INTEGER PRIMARY KEY", "metric_val INTEGER"] + [f"col_{i:02d} TEXT" for i in range(1, 49)])
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(f"CREATE TABLE wide_events ({col_defs})")
        conn.execute("CREATE INDEX idx_wide_metric ON wide_events(metric_val)")
        conn.execute("INSERT INTO wide_events (id, metric_val, col_01) VALUES (1, 10, 'x'), (2, 200, 'y')")
        conn.execute("ANALYZE")
        conn.execute("UPDATE sqlite_stat1 SET stat = '5000000 1' WHERE tbl = 'wide_events'")
        conn.execute("CREATE TABLE rowid_events (id INTEGER PRIMARY KEY, val INTEGER)")
        conn.execute("INSERT INTO rowid_events VALUES (3000000, 42)")

    schema, counts = cached_schema_and_counts(path)
    assert len(schema["wide_events"]["columns"]) == 50
    assert counts["wide_events"] == 5_000_000
    assert counts["rowid_events"] == 3_000_000
    assert cached_catalog_metadata(path).estimated_counts == {"wide_events", "rowid_events"}


    # Numeric range query on wide/large-row fixture skips value profiling and terminates within TurnBudget
    model = _QueueModel([
        IntentResult(intent="data_question"),
        *v2_interp("Show wide_events with metric_val > 50"),
        PlanResult(
            requested_entity="wide_events",
            inspect_columns=[ColumnInspection(table="wide_events", column="col_01")],
            steps=[Step(id=1, kind="sql", target_entity="wide_events", description="Read rows with metric_val > 50")],
        ),
        SqlResult(statements=["SELECT id, metric_val FROM wide_events WHERE metric_val > 50"]),
    ])
    graph = build_graph(InMemorySaver(), model)
    state = graph.invoke(
        new_turn_state("Show wide_events with metric_val > 50", "wide_big", turn_deadline_sec=10.0),
        thread_config("wide-big"),
    )
    assert state["status"] == "done"
    assert state["results"]["rows"] == [[2, 200]]
    assert state["telemetry"]["counters"]["value_inspections"] == 0
    assert state["telemetry"]["timings_ms"]["total_active_ms"] < 10_000.0


def test_catalog_reads_wal_changes_before_checkpoint(workspace):
    path = create_database("live_catalog")
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA wal_autocheckpoint = 0")
        conn.execute("CREATE TABLE events (id INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO events VALUES (1)")
        conn.commit()
        assert cached_catalog_metadata(path).counts == {"events": 1}

        main_version = path.stat().st_mtime_ns
        conn.execute("ALTER TABLE events ADD COLUMN note TEXT")
        conn.execute("INSERT INTO events VALUES (2, 'next')")
        conn.commit()
        assert path.stat().st_mtime_ns == main_version

        metadata = cached_catalog_metadata(path)
        assert metadata.counts == {"events": 2}
        assert [column["name"] for column in metadata.schema["events"]["columns"]] == ["id", "note"]
        assert not metadata.estimated_counts


def test_malformed_post_inspection_replan_uses_single_attempt_and_preserves_last_run(school):
    # Turn 1 succeeds, Turn 2 hits OutputParserException on post-inspection replan -> max_attempts=1 & last_run intact
    v2_extra = 2 if config.NEW_FLOW else 0
    model = _QueueModel([
        IntentResult(intent="data_question", requested_db="school"),
        *v2_interp("Show student names from school"),
        PlanResult(steps=[Step(id=1, kind="sql", target_entity="students", description="List names")]),
        SqlResult(statements=["SELECT name FROM students ORDER BY id"]),
        IntentResult(intent="data_question", requested_db="school"),
        *v2_interp("Find students named Ana"),
        PlanResult(inspect_columns=[ColumnInspection(table="students", column="name", match_values=["Ana"])]),
        OutputParserException("Malformed structured output"),
    ])
    with TestClient(create_app(model), base_url="http://localhost") as client:
        headers = {"X-Workspace-Session": client.post("/api/session").json()["id"]}

        def run_turn(text):
            start = client.post("/api/session/turns", headers=headers, json={"text": text, "auto_discover": False})
            assert start.status_code == 202
            deadline = monotonic() + 10
            while monotonic() < deadline:
                if not client.get("/api/session/activity", headers=headers).json()["busy"]:
                    return client.get("/api/session", headers=headers).json()
                sleep(0.01)
            pytest.fail("Turn timeout")

        r1 = run_turn("Show student names from school")
        run1_id = r1["last_run"]["run_id"]
        assert r1["last_run"]["result"]["rows"] == [["Ana"], ["Ben"], ["Cleo"]]

        r2 = run_turn("Find students named Ana")
        assert r2["last_run"]["run_id"] == run1_id
        assert r2["last_failed_run"]["status"] == "failed"
        assert r2["last_failed_run"]["stop_reason"] == "model_error"
        # Turn 1 used 3 calls; Turn 2 used 1 Intent + 1 initial Plan + exact 1 replan attempt (no format retry) = 3 (+2 in V2)
        assert r2["last_failed_run"]["counters"]["actual_model_requests"] == 3 + v2_extra
        assert r2["last_failed_run"]["counters"]["model_retries"] == 0


def test_verified_percentage_recovers_from_malformed_post_inspection_plan():
    path = create_database("sampling")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE sites(site_code TEXT PRIMARY KEY NOT NULL);
            CREATE TABLE readings(read_id INTEGER PRIMARY KEY, site_ref TEXT NOT NULL REFERENCES sites(site_code),
                sampled_at TEXT NOT NULL, status TEXT NOT NULL);
            CREATE TABLE reviews(read_ref INTEGER NOT NULL REFERENCES readings(read_id), outcome TEXT NOT NULL);
            INSERT INTO sites VALUES ('A'), ('B'), ('C');
            INSERT INTO readings VALUES
                (1,'A','2026-05-01','verified'), (2,'A','2026-05-02','verified'),
                (3,'B','2026-05-01','verified'), (4,'B','2026-05-03','verified'),
                (5,'B','2026-05-03','practice'), (6,'C','2026-05-01','verified');
            INSERT INTO reviews VALUES (2,'approved'), (5,'approved');
        """)
    sql = """
        WITH events AS (SELECT * FROM readings WHERE status='verified'
                        AND sampled_at >= '2026-05-01' AND sampled_at < '2026-06-01'),
             eligible AS (SELECT site_ref FROM events GROUP BY site_ref HAVING COUNT(DISTINCT DATE(sampled_at)) >= 2)
        SELECT COALESCE(ROUND(100.0 * SUM(CASE WHEN NOT EXISTS (
            SELECT 1 FROM events e JOIN reviews r ON r.read_ref=e.read_id
            WHERE e.site_ref=eligible.site_ref AND r.outcome='approved'
        ) THEN 1 ELSE 0 END)/COUNT(*),1),0) AS percentage FROM eligible
    """
    model = _QueueModel([
        IntentResult(intent="data_question", requested_db="sampling"),
        *v2_interp("Look at sites with verified readings"),
        PlanResult(inspect_columns=[ColumnInspection(table="reviews", column="outcome", match_values=["approved"])]),
        OutputParserException("Malformed structured output"),
        SqlResult(statements=[sql]),
    ])
    request = ("Look at sites with verified readings on at least two different calendar dates in May 2026. "
               "What percentage of those sites had no approved review on any of those readings? "
               "A review on a practice reading or a reading from another month doesn't count. Count sites. "
               "Give one column named percentage rounded to one decimal place, or zero if nobody qualified.")
    graph = build_graph(InMemorySaver(), model)
    state = graph.invoke(new_turn_state(request, "sampling"), thread_config("sampling-percentage"))
    assert state["status"] == "done", state.get("last_error")
    assert state["results"]["columns"] == ["percentage"]
    assert state["results"]["rows"] == [[50.0]]
    attempts = state["telemetry"]["model_attempts"]
    assert [a["outcome"] for a in attempts if a["stage"] == "PlanResult"] == ["ok", "OutputParserException"]


def test_slow_sqlite_cancelled_via_api_and_tight_deadline_and_provider_timeout(school):
    # 1. Slow SQLite query cancelled via POST /api/session/cancel -> interrupted & sandboxes clean
    started_exec = Event()
    release_sql_call = Event()
    heavy_sql = (
        "WITH RECURSIVE cnt(x) AS (SELECT id FROM students WHERE id = 1 "
        "UNION ALL SELECT x + 1 FROM cnt WHERE x < 100000000) "
        "SELECT COUNT(*) FROM cnt"
    )

    def on_call(schema, payload):
        if schema is SqlResult:
            started_exec.set()

    model = _QueueModel([
        IntentResult(intent="data_question", requested_db="school"),
        *v2_interp("Run heavy recursive scan on school"),
        PlanResult(steps=[Step(id=1, kind="sql", target_entity="students", description="Heavy recursive count")]),
        SqlResult(statements=[heavy_sql]),
    ], on_call=on_call)

    with TestClient(create_app(model), base_url="http://localhost") as client:
        headers = {"X-Workspace-Session": client.post("/api/session").json()["id"]}
        start = client.post("/api/session/turns", headers=headers, json={"text": "Run heavy recursive scan on school", "auto_discover": False})
        assert start.status_code == 202
        assert started_exec.wait(5)
        sleep(0.05)
        cancelled = client.post("/api/session/cancel", headers=headers)
        assert cancelled.is_success

        deadline = monotonic() + 8
        while monotonic() < deadline:
            act = client.get("/api/session/activity", headers=headers).json()
            if not act["busy"]:
                break
            sleep(0.02)
        sess = client.get("/api/session", headers=headers).json()
        assert not sess["busy"]
        assert sess["stop_reason"] == "cancelled"
        assert sess["last_failed_run"]["execution_status"] == "cancelled"
        assert not list(config.SANDBOX_DIR.glob("*.db")) if config.SANDBOX_DIR.exists() else True

    # 2. Tight deadline_mono interrupts slow SQLite query
    tight = run_readonly_query(school, [heavy_sql], deadline_mono=monotonic() + 0.05)
    assert not tight.ok
    assert "time limit" in tight.error.lower() or "exceeded" in tight.error.lower()

    # 3. Provider APITimeoutError -> bounded & accurate stop_reason + telemetry
    timeout_err = APITimeoutError(request=httpx.Request("POST", "https://api.example.com/v1/chat/completions"))
    timeout_model = _QueueModel([timeout_err])
    graph = build_graph(InMemorySaver(), timeout_model)
    out = graph.invoke(new_turn_state("Show student names", "school"), thread_config("provider-timeout"))
    assert out["status"] == "failed"
    assert out["stop_reason"] == "model_error"
    assert out["execution_status"] == "execution_failed"
    assert out["telemetry"]["counters"]["actual_model_requests"] == 1
    assert out["telemetry"]["timings_ms"]["provider_wait_ms"] >= 0.0
