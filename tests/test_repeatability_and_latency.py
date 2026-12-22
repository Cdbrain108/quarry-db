import json
import sqlite3
from collections import deque
from contextlib import closing

from langgraph.checkpoint.memory import InMemorySaver

from agent.evidence import validate_narration, verify_plan_evidence, verify_sql_evidence
from agent.graph import build_graph, thread_config
from agent.schemas import ColumnInspection, IntentResult, PlanResult, SqlResult, Step
from agent.state import new_turn_state
from db.inspector import get_schema
from db.manager import create_database
from safety.sql_guard import check
import config
from tests.conftest import v2_interp


class _QueueModel:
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
                assert isinstance(item, schema)
                return item

        return _Call()


def test_5x_replay_yields_identical_verdicts_sql_results_and_action_trace(workspace):
    path = create_database("replay_db")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE shipments (id INTEGER PRIMARY KEY, mode TEXT, amount REAL)")
        conn.executemany(
            "INSERT INTO shipments VALUES (?, ?, ?)",
            [(1, "Next Day", 15.0), (2, "Standard", 5.0), (3, "Next Day", 25.0)],
        )

    snapshots = []
    for run_idx in range(5):
        model = _QueueModel([
            IntentResult(intent="data_question"),
            *v2_interp("What is the total amount of next day shipments?"),
            PlanResult(
                requested_entity="shipments",
                requested_fact="next day shipment total",
                inspect_columns=[ColumnInspection(table="shipments", column="mode", match_values=["next day"])],
            ),
            PlanResult(
                requested_entity="shipments",
                requested_fact="next day shipment total",
                steps=[Step(id=1, kind="sql", target_entity="shipments", description="Sum Next Day shipments")],
            ),
            SqlResult(statements=["SELECT SUM(amount) AS total FROM shipments WHERE mode = 'Next Day'"]),
        ])
        graph = build_graph(InMemorySaver(), model)
        options = thread_config(f"replay-{run_idx}")
        trace = []
        for task in graph.stream(
            new_turn_state("What is the total amount of next day shipments?", "replay_db"),
            options,
            stream_mode="tasks",
        ):
            if "input" in task:
                trace.append(task["name"])
        final_state = graph.get_state(options).values
        snapshots.append((
            final_state["decision_verdict"],
            final_state["stop_reason"],
            final_state["execution_status"],
            final_state["step_sql"],
            final_state["results"]["result_sets"],
            trace,
        ))

    baseline = snapshots[0]
    for idx, snap in enumerate(snapshots[1:], 1):
        assert snap == baseline, f"Replay {idx} diverged from run 0"


def test_neutralized_opaque_identifiers_pass_evidence_and_sql_gates(workspace):
    path = create_database("neutral_db")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE tbl_1 (id INTEGER PRIMARY KEY, col_1 TEXT, metric REAL)")
        conn.execute("CREATE TABLE tbl_2 (id INTEGER PRIMARY KEY, tbl_1_id INTEGER REFERENCES tbl_1(id), col_1 TEXT)")
        conn.executemany("INSERT INTO tbl_1 VALUES (?, ?, ?)", [(1, "val_a", 10.0), (2, "val_b", 20.0)])
        conn.executemany("INSERT INTO tbl_2 VALUES (?, ?, ?)", [(1, 1, "val_a")])
    schema = get_schema(path)

    # 1. Direct gate verification with neutralized identifiers
    plan_ok = PlanResult(
        requested_entity="tbl_1",
        requested_fact="col_1 == val_a",
        steps=[Step(id=1, kind="sql", target_entity="tbl_1", description="Filter tbl_1 on col_1 = val_a")],
    )
    obs = [{"table": "tbl_1", "column": "col_1", "status": "observed", "matching": ["val_a"], "values": ["val_a"]}]
    gate_ok = verify_plan_evidence(plan_ok, schema, obs, {})
    assert gate_ok["verdict"] == "execute"

    sql_ok = check(["SELECT id, metric FROM tbl_1 WHERE col_1 = 'val_a'"], schema)
    assert sql_ok.ok
    ok_ev, err_ev = verify_sql_evidence(sql_ok.expressions, schema, {"intent": "data_question", "requested_entity": "tbl_1"})
    assert ok_ev and err_ev is None

    ok_narr, err_narr = validate_narration(
        "Found 1 row in tbl_1 with col_1 = val_a (id 1, metric 10).",
        {"columns": ["id", "metric"], "rows": [[1, 10.0]], "truncated": False},
        gate_ok["evidence_ledger"],
    )
    assert ok_narr and err_narr is None

    # 2. Wrong entity with neutralized identifiers is still rejected
    sql_wrong = check(["SELECT id FROM tbl_2 WHERE col_1 = 'val_a'"], schema)
    ok_w, err_w = verify_sql_evidence(sql_wrong.expressions, schema, {"intent": "data_question", "requested_entity": "tbl_1"})
    assert not ok_w and "tbl_1" in err_w


def test_telemetry_captures_timings_and_counters_across_workloads(school):
    # 1. Fast count
    g_count = build_graph(InMemorySaver(), _QueueModel([]))
    s_count = g_count.invoke(new_turn_state("How many students are there?", "school"), thread_config("lat-count"))
    assert s_count["status"] == "done"
    assert s_count["telemetry"]["timings_ms"]["total_active_ms"] >= 0.0
    assert s_count["telemetry"]["timings_ms"]["sql_exec_ms"] >= 0.0
    assert s_count["telemetry"]["counters"]["actual_model_requests"] == 0
    assert s_count["telemetry"]["counters"]["data_statements"] == 1
    assert s_count["telemetry"]["counters"]["value_inspections"] == 0
    assert s_count["telemetry"]["counters"]["schema_introspections"] >= 1

    # 2. Simple lookup
    v2_extra = 2 if config.NEW_FLOW else 0
    m_lookup = _QueueModel([
        IntentResult(intent="data_question"),
        *v2_interp("What is Ana's roll number?"),
        PlanResult(requested_entity="students", steps=[Step(id=1, kind="sql", target_entity="students", description="Ana roll")]),
        SqlResult(statements=["SELECT roll_number FROM students WHERE name = 'Ana'"]),
    ])
    s_lookup = build_graph(InMemorySaver(), m_lookup).invoke(
        new_turn_state("What is Ana's roll number?", "school"), thread_config("lat-lookup")
    )
    assert s_lookup["status"] == "done"
    assert s_lookup["telemetry"]["timings_ms"]["total_active_ms"] >= 0.0
    assert s_lookup["telemetry"]["timings_ms"]["answer_prep_ms"] >= 0.0
    assert s_lookup["telemetry"]["counters"]["actual_model_requests"] == 3 + v2_extra
    assert s_lookup["telemetry"]["counters"]["data_statements"] == 1
    assert s_lookup["telemetry"]["counters"]["value_inspections"] == 0

    # 3. Evidence resolution
    m_ev = _QueueModel([
        IntentResult(intent="data_question"),
        *v2_interp("Find Ana's roll number"),
        PlanResult(
            requested_entity="students",
            inspect_columns=[ColumnInspection(table="students", column="name", match_values=["ana"])],
        ),
        PlanResult(requested_entity="students", steps=[Step(id=1, kind="sql", target_entity="students", description="Ana roll")]),
        SqlResult(statements=["SELECT roll_number FROM students WHERE name = 'Ana'"]),
    ])
    s_ev = build_graph(InMemorySaver(), m_ev).invoke(
        new_turn_state("Find Ana's roll number", "school"), thread_config("lat-evidence")
    )
    assert s_ev["status"] == "done"
    assert s_ev["telemetry"]["timings_ms"]["value_inspect_ms"] >= 0.0
    assert s_ev["telemetry"]["counters"]["value_inspections"] == 1
    assert s_ev["telemetry"]["counters"]["actual_model_requests"] == 4 + v2_extra

    # 4. Abstention
    m_abs = _QueueModel([
        IntentResult(intent="data_question"),
        *v2_interp("Do we have students from India?"),
        PlanResult(cannot_do_reason="No country column exists in students."),
    ])
    s_abs = build_graph(InMemorySaver(), m_abs).invoke(
        new_turn_state("Do we have students from India?", "school"), thread_config("lat-abstain")
    )
    assert s_abs["status"] == "failed"
    assert s_abs["execution_status"] == "cannot_answer"
    assert s_abs["telemetry"]["timings_ms"]["total_active_ms"] >= 0.0
    assert s_abs["telemetry"]["counters"]["actual_model_requests"] == 2 + v2_extra
    assert s_abs["telemetry"]["counters"]["data_statements"] == 0
