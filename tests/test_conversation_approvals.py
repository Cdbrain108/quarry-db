import json
import sqlite3
from collections import deque
from contextlib import closing
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from agent.schemas import DefinitionOption, DefinitionQuestion, IntentResult, PlanResult, ReadAggregate, ReadPredicate, SqlResult, Step, WriteAction
from db.inspector import row_count
from db.manager import create_database
from web.api import create_app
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
                if isinstance(item, dict):
                    return schema.model_validate(item)
                assert isinstance(item, schema), f"Expected {schema.__name__}, got {type(item).__name__}"
                return item

        return _Call()


def _client_for(model):
    return TestClient(create_app(model), base_url="http://localhost")


def _open_workspace(client):
    resp = client.post("/api/session")
    assert resp.status_code == 201, resp.text
    return {"X-Workspace-Session": resp.json()["id"]}


def _turn(client, headers, **payload):
    started = client.post("/api/session/turns", headers=headers, json=payload)
    assert started.is_success, started.text
    body = started.json()
    if not body["busy"]:
        return body
    deadline = monotonic() + 12
    while monotonic() < deadline:
        act = client.get("/api/session/activity", headers=headers)
        assert act.is_success, act.text
        if not act.json()["busy"]:
            sess = client.get("/api/session", headers=headers)
            assert sess.is_success, sess.text
            return sess.json()
        sleep(0.01)
    pytest.fail("Workspace turn did not finish within 12s")


def _create_shop_db():
    path = create_database("shop")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT NOT NULL, price REAL)")
        conn.executemany(
            "INSERT INTO products VALUES (?, ?, ?)",
            [(1, "Lamp", 45.0), (2, "Desk", 120.0)],
        )
    return path


def _create_ledger(name="billing"):
    path = create_database(name)
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE invoices (id INTEGER PRIMARY KEY, gross_amount INTEGER, net_amount INTEGER);
            INSERT INTO invoices VALUES (1, 120, 100), (2, 80, 65);
        """)
    return path


def _revenue_question():
    return DefinitionQuestion(term="revenue", options=[
        DefinitionOption(label="Gross revenue", aggregates=[ReadAggregate(table="invoices", column="gross_amount", function="SUM")]),
        DefinitionOption(label="Net revenue", aggregates=[ReadAggregate(table="invoices", column="net_amount", function="SUM")]),
    ])


def test_ambiguous_metric_pauses_then_checks_sql_and_remembers_scoped_choice():
    ledger = _create_ledger()
    _create_ledger("other_billing")
    definition = _revenue_question()
    gross = "SELECT SUM(gross_amount) AS total FROM invoices"
    net = "SELECT SUM(net_amount) AS total FROM invoices"
    mixed = "SELECT SUM(gross_amount), SUM(net_amount) FROM invoices"
    # Deliberately include runnable steps while the first definition is unresolved.
    proposed = PlanResult(definition_question=definition, steps=[Step(
        id=1, kind="sql", description="Calculate revenue", target_entity="invoices",
        aggregates=definition.options[0].aggregates, fast_count=True,
    )])
    off = 2 if config.NEW_FLOW else 0
    model = _QueueModel([
        IntentResult(intent="data_question", requested_db="billing"), *v2_interp("Show revenue"), proposed,
        proposed, SqlResult(statements=[mixed]), SqlResult(statements=[net]),
        IntentResult(intent="data_question", requested_db="billing"), *v2_interp("Show revenue again"), proposed, SqlResult(statements=[net]),
        IntentResult(intent="data_question", requested_db="billing"), *v2_interp("Show gross revenue"), proposed, SqlResult(statements=[gross]),
        IntentResult(intent="data_question", requested_db="other_billing"), *v2_interp("Show revenue in other_billing"), proposed,
        IntentResult(intent="data_question", requested_db="billing"), *v2_interp("Show revenue in billing"), proposed,
    ])
    with _client_for(model) as client:
        headers = _open_workspace(client)
        paused = _turn(client, headers, text="Show revenue", auto_discover=False)
        question = paused["pending"]
        assert [choice["label"] for choice in question["choices"]] == ["Gross revenue", "Net revenue"]
        assert "SUM(invoices.gross_amount)" in question["questions"][0]
        assert "SUM(invoices.net_amount)" in question["questions"][0]
        assert paused["last_run"] is None and len(model.calls) == 2 + off

        retry = _turn(client, headers, text="sure", interrupt_id=question["id"])
        assert retry["pending"]["type"] == "clarify"
        assert "Please choose one option" in retry["pending"]["questions"][0]
        assert retry["last_run"] is None and len(model.calls) == 2 + off

        answered = _turn(client, headers, text="2", interrupt_id=retry["pending"]["id"])
        assert answered["pending"] is None
        assert answered["last_run"]["result"]["rows"] == [[165]]
        assert answered["last_run"]["validated_sql"] == [net]
        assert answered["counters"]["data_statements"] == 1
        assert answered["last_run"]["business_definitions"][0]["label"] == "Net revenue"
        assert "competing SUM" in model.calls[4 + off][1]["error"]

        reused = _turn(client, headers, text="Show revenue again", auto_discover=False)
        assert reused["pending"] is None and reused["last_run"]["result"]["rows"] == [[165]]
        assert reused["counters"]["actual_model_requests"] == 3 + off
        assert model.calls[6 + 2 * off][1]["business_definitions"][0]["source"] == "confirmed"

        explicit = _turn(client, headers, text="Show gross revenue", auto_discover=False)
        assert explicit["pending"] is None and explicit["last_run"]["result"]["rows"] == [[200]]
        assert explicit["last_run"]["business_definitions"][0]["source"] == "request"

        other = _turn(client, headers, text="Show revenue in other_billing", auto_discover=False)
        assert other["pending"]["type"] == "clarify"
        assert "business_definitions" not in model.calls[-1][1]
        _turn(client, headers, decision="cancel", interrupt_id=other["pending"]["id"])

        with closing(sqlite3.connect(ledger)) as conn, conn:
            conn.execute("ALTER TABLE invoices ADD COLUMN tax_amount INTEGER")
        stale = _turn(client, headers, text="Show revenue in billing", auto_discover=False)
        assert stale["pending"]["type"] == "clarify"
        assert "business_definitions" not in model.calls[-1][1]


@pytest.mark.parametrize("unresolved", [
    {"option": 0, "quote": ""},
    {"option": 3, "quote": "discounts"},  # The menu has only two entries.
    {"option": 2, "quote": "take out the discounts"},  # These words aren't in the reply.
    RuntimeError("Provider unavailable"),
])
def test_clarification_paraphrase_selects_only_an_offered_definition(unresolved):
    _create_ledger()
    definition = _revenue_question()
    proposed = PlanResult(definition_question=definition, steps=[Step(
        id=1, kind="sql", description="Calculate revenue", target_entity="invoices",
        aggregates=definition.options[0].aggregates,
    )])
    off = 2 if config.NEW_FLOW else 0
    model = _QueueModel([
        IntentResult(intent="data_question", requested_db="billing"), *v2_interp("Show revenue"), proposed, unresolved,
        {"option": 2, "quote": "after deductions"}, proposed,
        SqlResult(statements=["SELECT SUM(net_amount) FROM invoices"]),
    ])
    with _client_for(model) as client:
        headers = _open_workspace(client)
        paused = _turn(client, headers, text="Show revenue", auto_discover=False)
        retry = _turn(client, headers, text="What about discounts?", interrupt_id=paused["pending"]["id"])
        assert retry["pending"] and not retry["last_run"]
        answered = _turn(client, headers, text="I mean the amount after deductions.", interrupt_id=retry["pending"]["id"])
    assert answered["pending"] is None and answered["last_run"]["result"]["rows"] == [[165]]
    assert answered["last_run"]["business_definitions"][0]["label"] == "Net revenue"
    assert [body["reply"] for _, body in model.calls if "reply" in body] == [
        "What about discounts?", "I mean the amount after deductions.",
    ]
    assert answered["last_run"]["counters"]["actual_model_requests"] == len(model.calls) == 6 + off


@pytest.mark.parametrize("bad_output,feedback", [
    ("sort by count", "depots.name ASC"),
    ("show extra ID", "depots.name"),
    ("replace name with ID", "depots.name"),
])
def test_grouped_count_uses_the_selected_foreign_key_and_output_instructions(bad_output, feedback):
    path = create_database("freight")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE depots(id INTEGER PRIMARY KEY, name TEXT NOT NULL);
            CREATE TABLE parcels(id INTEGER PRIMARY KEY, dispatch_depot INTEGER REFERENCES depots,
                                 arrival_depot INTEGER REFERENCES depots);
            INSERT INTO depots VALUES(1, 'West'), (2, 'East'), (3, 'North'), (4, 'North');
            INSERT INTO parcels VALUES(1, 1, 2), (2, 1, 2), (3, 2, 3);
        """)
    request = "How many parcels per depot? List their names and counts alphabetically, including depots with none."
    good_sql = ("SELECT d.name, COUNT(p.arrival_depot) AS parcel_count FROM depots d LEFT JOIN parcels p "
                "ON p.arrival_depot = d.id GROUP BY d.id, d.name ORDER BY d.name")
    wrong_output = {
        "sort by count": good_sql.replace("ORDER BY d.name", "ORDER BY parcel_count DESC"),
        "show extra ID": good_sql.replace("SELECT d.name", "SELECT d.id, d.name"),
        "replace name with ID": good_sql.replace("SELECT d.name", "SELECT d.id AS name"),
    }[bad_output]
    model = _QueueModel([
        IntentResult(intent="data_question", requested_db="freight"),
        PlanResult(requested_entity="depots", steps=[Step(
            id=1, kind="sql", target_entity="depots", description="Count parcels grouped by depot",
            aggregates=[ReadAggregate(table="parcels", column="id", function="COUNT")],
        )]),
        SqlResult(statements=[good_sql.replace("p.arrival_depot", "p.dispatch_depot")]),
        SqlResult(statements=[wrong_output]),
        SqlResult(statements=[good_sql]),
    ])
    with _client_for(model) as client:
        headers = _open_workspace(client)
        paused = _turn(client, headers, text=request, auto_discover=False)
        assert paused["pending"] and {c["label"] for c in paused["pending"]["choices"]} == {"arrival depot", "dispatch depot"}
        answered = _turn(client, headers, text="arrival depot", interrupt_id=paused["pending"]["id"])
    run = answered["last_run"]
    assert run and run["execution_status"] == "done", answered["messages"][-1]["text"]
    assert run["validated_sql"] == [good_sql] and len(run["result_sets"]) == 1
    assert run["actual_engine_sql"][0].startswith(good_sql)  # The engine can append stable tie-breakers.
    assert run["result"]["rows"] == [["East", 2], ["North", 0], ["North", 1], ["West", 0]]
    assert [payload["request"] for schema, payload in model.calls if schema is PlanResult] == [request]
    assert "arrival_depot" in model.calls[-2][1]["error"]
    assert feedback in model.calls[-1][1]["error"]


def test_curated_metric_binds_live_predicate_and_keeps_explicit_row_count_fast(workspace):
    path = create_database("membership")
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript("""
            CREATE TABLE members (id INTEGER PRIMARY KEY, enrolled INTEGER);
            INSERT INTO members VALUES (1, 1), (2, 0), (3, 0);
        """)
    definition = DefinitionOption(
        label="Enrolled members",
        aggregates=[ReadAggregate(table="members", column="*", function="COUNT")],
        predicates=[ReadPredicate(table="members", column="enrolled", operator="=", value=1)],
    )
    (workspace / "trusted_metrics.json").write_text(json.dumps([{
        "database": "membership", "name": "members", **definition.model_dump(),
    }]), encoding="utf8")
    direct = "SELECT COUNT(*) FROM members WHERE enrolled = 1"
    off = 2 if config.NEW_FLOW else 0
    model = _QueueModel([
        IntentResult(intent="data_question", requested_db="membership"),
        *v2_interp("Give me the number of members in membership"),
        PlanResult(steps=[Step(id=1, kind="sql", description="Count members", target_entity="members")]),
        SqlResult(statements=["SELECT COUNT(*) FROM members WHERE enrolled = 0"]),
        SqlResult(statements=[direct]),
        PlanResult(steps=[Step(id=1, kind="sql", description="Count members", target_entity="members")]),
        SqlResult(statements=[direct]),
    ])
    with _client_for(model) as client:
        headers = _open_workspace(client)
        result = _turn(client, headers, text="Give me the number of members in membership", auto_discover=False)
        assert result["pending"] is None and result["last_run"]["result"]["rows"] == [[1]]
        assert result["last_run"]["business_definitions"][0]["source"] == "catalog"
        assert "required filter" in model.calls[3 + off][1]["error"]
        count = _turn(client, headers, text="How many members are there?", auto_discover=False)
        assert count["last_run"]["result"]["rows"] == [[1]]
        assert count["counters"]["actual_model_requests"] == 2  # intent resolves as a read without a model
        physical = _turn(client, headers, text="How many rows are in members?", auto_discover=False)
        assert physical["last_run"]["result"]["rows"] == [[3]]
        assert physical["counters"]["actual_model_requests"] == 0


def test_conflicting_catalog_definitions_pause_before_the_planner(workspace):
    _create_ledger()
    (workspace / "trusted_metrics.json").write_text(json.dumps([
        {"database": "billing", "name": "revenue", **option.model_dump()}
        for option in _revenue_question().options
    ]), encoding="utf8")
    model = _QueueModel([IntentResult(intent="data_question", requested_db="billing")])
    with _client_for(model) as client:
        pending = _turn(client, _open_workspace(client), text="Show revenue", auto_discover=False)
        assert pending["pending"]["type"] == "clarify"
        assert [choice["value"] for choice in pending["pending"]["choices"]] == ["1", "2"]
        assert pending["last_run"] is None
        assert [schema for schema, _ in model.calls] == [IntentResult]


def test_filtered_followup_after_failed_turn_and_correction_supersedes_filter(school):
    _create_shop_db()
    model = _QueueModel([
        # Turn 1: filtered query on school
        IntentResult(intent="data_question", requested_db="school"),
        *v2_interp("Show students in school with roll_number > 100"),
        PlanResult(steps=[Step(id=1, kind="sql", target_entity="students", description="Students roll > 100")]),
        SqlResult(statements=["SELECT name, roll_number FROM students WHERE roll_number > 100 ORDER BY id"]),
        # Turn 2: failed query (3 attempts)
        IntentResult(intent="data_question", requested_db="school"),
        *v2_interp("Show bad_a from school"),
        PlanResult(steps=[Step(id=1, kind="sql", target_entity="students", description="Bad query")]),
        SqlResult(statements=["SELECT bad_a FROM students"]),
        SqlResult(statements=["SELECT bad_b FROM students"]),
        SqlResult(statements=["SELECT bad_c FROM students"]),
        # Turn 3: follow-up referencing prior run (requested_db=None -> resolved from last_run!)
        IntentResult(intent="data_question", requested_db=None, references_prior=True),
        *v2_interp("Include id for that query"),
        PlanResult(steps=[Step(id=1, kind="sql", target_entity="students", description="Include id for those students")]),
        SqlResult(statements=["SELECT id, name, roll_number FROM students WHERE roll_number > 100 ORDER BY id"]),
        # Turn 4: explicit correction ("Actually make that roll_number > 200")
        IntentResult(intent="data_question", requested_db=None, references_prior=True, is_correction=True),
        *v2_interp("Actually make that roll_number > 200"),
        PlanResult(steps=[Step(id=1, kind="sql", target_entity="students", description="Students roll > 200")]),
        SqlResult(statements=["SELECT id, name, roll_number FROM students WHERE roll_number > 200 ORDER BY id"]),
    ])
    with _client_for(model) as client:
        headers = _open_workspace(client)
        r1 = _turn(client, headers, text="Show students in school with roll_number > 100", auto_discover=False)
        run1_id = r1["last_run"]["run_id"]
        assert r1["last_run"]["result"]["rows"] == [["Ben", 125], ["Cleo", 250]]

        r2 = _turn(client, headers, text="Show bad_a from school", auto_discover=False)
        assert r2["last_run"]["run_id"] == run1_id
        assert r2["last_failed_run"]["status"] == "failed"

        r3 = _turn(client, headers, text="Include id for that query", auto_discover=False)
        assert r3["last_run"]["database"] == "school"
        assert run1_id in r3["last_run"]["referenced_run_ids"]
        assert r3["last_run"]["result"]["rows"] == [[2, "Ben", 125], [3, "Cleo", 250]]

        r4 = _turn(client, headers, text="Actually make that roll_number > 200", auto_discover=False)
        assert r4["last_run"]["result"]["rows"] == [[3, "Cleo", 250]]
        assert any("200" in f for f in r4["last_run"]["resolved_filters"])
        # Verify IntentResult received resolved_filters without old > 100 filter overriding it
        intent_calls = [p for s, p in model.calls if s is IntentResult]
        assert "prior_run" in intent_calls[-1]
        assert any("200" in f for f in intent_calls[-1]["prior_run"]["resolved_filters"])


def test_ambiguous_reference_across_two_prior_runs_triggers_clarification(school):
    _create_shop_db()
    model = _QueueModel([
        # Run 1 on school
        IntentResult(intent="data_question", requested_db="school"),
        *v2_interp("Show student names in school"),
        PlanResult(steps=[Step(id=1, kind="sql", target_entity="students", description="List students")]),
        SqlResult(statements=["SELECT name FROM students ORDER BY id"]),
        # Run 2 on shop
        IntentResult(intent="data_question", requested_db="shop"),
        *v2_interp("Show product names in shop"),
        PlanResult(steps=[Step(id=1, kind="sql", target_entity="products", description="List products")]),
        SqlResult(statements=["SELECT name FROM products ORDER BY id"]),
        # Run 3 ("Re-run the previous one") -> clarifies before IntentResult, then after answer ("1") proceeds
        IntentResult(intent="data_question"),
        *v2_interp("Re-run the previous one"),
        PlanResult(steps=[Step(id=1, kind="sql", target_entity="products", description="Re-run shop products")]),
        SqlResult(statements=["SELECT name FROM products ORDER BY id"]),
    ])
    with _client_for(model) as client:
        headers = _open_workspace(client)
        r1 = _turn(client, headers, text="Show student names in school", auto_discover=False)
        assert r1["last_run"]["database"] == "school"
        r2 = _turn(client, headers, text="Show product names in shop", auto_discover=False)
        assert r2["last_run"]["database"] == "shop"

        paused = _turn(client, headers, text="Re-run the previous one", auto_discover=False)
        pending = paused["pending"]
        assert pending is not None and pending["type"] == "clarify"
        assert "Which earlier query are you referring to?" in pending["questions"][0]

        resumed = _turn(client, headers, text="1", interrupt_id=pending["id"], auto_discover=False)
        assert resumed["pending"] is None
        assert resumed["last_run"]["status"] == "done"
        assert resumed["last_run"]["database"] == "shop"


def test_compound_and_multistep_carry_multiple_visible_result_sets(school):
    model = _QueueModel([
        # Turn 1: two-step read returning 2 visible result_sets (including big int for web_cell check)
        IntentResult(intent="data_question", requested_db="school"),
        *v2_interp("List student names and roll stats from school"),
        PlanResult(steps=[
            Step(id=1, kind="sql", target_entity="students", description="List student names", result_name="names"),
            Step(id=2, kind="sql", target_entity="students", description="Show roll stats", result_name="stats"),
        ]),
        SqlResult(statements=["SELECT name FROM students ORDER BY id"]),
        SqlResult(statements=["SELECT 9007199254740995 AS big_id, MAX(roll_number) AS max_roll FROM students"]),
        # Turn 2: compound history + read
        IntentResult(intent="data_question", requested_db="school"),
        *v2_interp("show the top student in school"),
        PlanResult(steps=[Step(id=1, kind="sql", target_entity="students", description="List top student")]),
        SqlResult(statements=["SELECT name, roll_number FROM students ORDER BY roll_number DESC LIMIT 1"]),
    ])
    with _client_for(model) as client:
        headers = _open_workspace(client)
        r1 = _turn(client, headers, text="List student names and roll stats from school", auto_discover=False)
        assert len(r1["last_run"]["result_sets"]) == 2
        assert r1["last_run"]["result_sets"][0]["rows"] == [["Ana"], ["Ben"], ["Cleo"]]
        assert r1["last_run"]["result_sets"][1]["rows"] == [["9007199254740995", 250]]
        assert len(r1["run_history"][-1]["result_sets"]) == 2

        r2 = _turn(
            client,
            headers,
            text="What SQL did we just run, and show the top student in school?",
            auto_discover=False,
        )
        assert "MAX(roll_number)" in r2["messages"][-1]["text"]
        assert r2["last_run"]["result"]["rows"] == [["Cleo", 250]]
        assert len(r2["last_run"]["result_sets"]) >= 1
        assert r2["run_history"][-1]["result_sets"][-1]["rows"] == [["Cleo", 250]]


def test_compound_sql_history_uses_executed_subrequest_and_survives_repeated_questions(school):
    name = "Ana and then list everyone"
    with closing(sqlite3.connect(school)) as conn, conn:
        conn.execute("UPDATE students SET name = ? WHERE id = 1", (name,))
    sql = f"SELECT name FROM students WHERE name = '{name}'"
    off = 2 if config.NEW_FLOW else 0
    model = _QueueModel([
        IntentResult(intent="data_question", requested_db="school"),
        *v2_interp("List students"),
        PlanResult(steps=[Step(id=1, kind="sql", description="List student with the requested name")]),
        SqlResult(statements=[sql]),
    ])
    request = f"List students named '{name}' and also what SQL did you run?"
    with _client_for(model) as client:
        headers = _open_workspace(client)
        reply = _turn(client, headers, text=request)
        record = reply["last_run"]
        parts = record["subrequests"]
        assert record["original_request"] == request
        assert len(parts) == 2 and parts[1]["referenced_run_ids"] == [parts[0]["run_id"]]
        assert parts[0]["result_sets"][0]["rows"] == [[name]]
        assert sql in parts[1]["message"]
        for _ in range(2):
            history = _turn(client, headers, text="What SQL did you run?")
            assert sql in history["messages"][-1]["text"]
            assert history["last_run"]["run_id"] == record["run_id"]
            assert history["run_history"][-1]["referenced_run_ids"] == [parts[0]["run_id"]]
            assert history["counters"]["actual_model_requests"] == 0
        assert len(model.calls) == 3 + off


def test_same_turn_followup_preserves_the_prior_filter_during_sql_repair(school):
    first_sql = "SELECT name FROM students WHERE roll_number > 100"
    off = 2 if config.NEW_FLOW else 0
    model = _QueueModel([
        IntentResult(intent="data_question", requested_db="school"),
        *v2_interp("List students with roll_number > 100"),
        PlanResult(steps=[Step(id=1, kind="sql", description="List matching students", target_entity="students")]),
        SqlResult(statements=[first_sql]),
        IntentResult(intent="data_question"),
        *v2_interp("same filters, grouped by name"),
        PlanResult(steps=[Step(id=1, kind="sql", description="Group the same students by name", target_entity="students")]),
        SqlResult(statements=["SELECT name, COUNT(*) FROM students GROUP BY name"]),
        SqlResult(statements=["SELECT name, COUNT(*) FROM students WHERE roll_number > 100 GROUP BY name ORDER BY name"]),
    ])
    with _client_for(model) as client:
        headers = _open_workspace(client)
        result = _turn(client, headers, text="List students with roll_number > 100, then same filters, grouped by name")
        parts = result["last_run"]["subrequests"]
        assert parts[1]["referenced_run_ids"] == [parts[0]["run_id"]]
        assert result["last_run"]["result_sets"][-1]["rows"] == [["Ben", 1], ["Cleo", 1]]
        assert model.calls[4 + 2 * off][1]["prior_run"]["validated_sql"] == [first_sql]
        assert "required filter" in model.calls[-1][1]["error"]


@pytest.mark.parametrize("failure_first", [True, False])
def test_compound_reports_partial_success_in_either_order(school, failure_first):
    success = [
        IntentResult(intent="data_question", requested_db="school"),
        *v2_interp("List student names"),
        PlanResult(steps=[Step(id=1, kind="sql", description="List names")]),
        SqlResult(statements=["SELECT name FROM students ORDER BY id"]),
    ]
    failure = [
        IntentResult(intent="data_question", requested_db="school"),
        *v2_interp("Show missing metrics"),
        PlanResult(cannot_do_reason="The requested field is absent."),
    ]
    requests = ["List student names", "Show missing metrics"]
    if failure_first:
        requests.reverse()
    model = _QueueModel(failure + success if failure_first else success + failure)
    with _client_for(model) as client:
        headers = _open_workspace(client)
        result = _turn(client, headers, text=" and also ".join(requests))
        run = result["last_run"]
        assert run["execution_status"] == "partial_success"
        assert run["result"]["rows"] == [["Ana"], ["Ben"], ["Cleo"]]
        expected_statuses = ["failed", "done"] if failure_first else ["done", "failed"]
        assert [part["status"] for part in run["subrequests"]] == expected_statuses


def test_pending_write_discussion_revision_and_409_approval_safeguards(school):
    _create_shop_db()
    model = _QueueModel([
        IntentResult(intent="db_task", requested_db="school"),
        PlanResult(steps=[Step(
            id=1,
            kind="sql",
            target_entity="students",
            description="Delete student 1",
            write_actions=[WriteAction(operation="DELETE", object_name="students")],
        )]),
        SqlResult(statements=["DELETE FROM students WHERE id = 1"]),
        # Revision plan
        PlanResult(steps=[Step(
            id=1,
            kind="sql",
            target_entity="students",
            description="Delete student 2",
            write_actions=[WriteAction(operation="DELETE", object_name="students")],
        )]),
        SqlResult(statements=["DELETE FROM students WHERE id = 2"]),
    ])
    with _client_for(model) as client:
        headers = _open_workspace(client)
        paused = _turn(client, headers, text="Delete student 1 from school", auto_discover=False)
        p0 = paused["pending"]
        assert p0 and p0["type"] == "confirm"
        assert p0["revision"] == 0
        assert p0["plan_hash"]

        # Discussion & casual acks leave pending intact
        for msg, dec in [("how many rows will this delete?", "discuss"), ("ok", None), ("sure", "discuss")]:
            resp = client.post(
                "/api/session/turns",
                headers=headers,
                json={"text": msg, "decision": dec, "interrupt_id": p0["id"]},
            )
            assert resp.status_code == 202
            body = resp.json()
            assert body["busy"] is False
            assert body["pending"]["id"] == p0["id"]
            assert body["pending"]["plan_hash"] == p0["plan_hash"]
            assert body["pending"]["revision"] == 0
            if "how many" in msg:
                assert "DELETE on students: 1 row" in body["messages"][-1]["text"]
            assert row_count(school, "students") == 3

        # Revision creates fresh plan_hash & revision + 1
        revised = _turn(
            client,
            headers,
            text="Delete student 2 instead",
            decision="revise",
            interrupt_id=p0["id"],
            auto_discover=False,
        )
        p1 = revised["pending"]
        assert p1 and p1["type"] == "confirm"
        assert p1["revision"] == 1
        assert p1["plan_hash"] != p0["plan_hash"]
        assert p1["statements"] == ["DELETE FROM students WHERE id = 2"]

        # Stale interrupt_id -> 409
        r_stale_id = client.post(
            "/api/session/turns",
            headers=headers,
            json={"decision": "approve", "interrupt_id": p0["id"], "plan_hash": p1["plan_hash"], "revision": 1, "database": "school"},
        )
        assert r_stale_id.status_code == 409

        # Stale plan_hash -> 409
        r_stale_hash = client.post(
            "/api/session/turns",
            headers=headers,
            json={"decision": "approve", "interrupt_id": p1["id"], "plan_hash": p0["plan_hash"], "revision": 1, "database": "school"},
        )
        assert r_stale_hash.status_code == 409

        # Wrong revision -> 409
        r_wrong_rev = client.post(
            "/api/session/turns",
            headers=headers,
            json={"decision": "approve", "interrupt_id": p1["id"], "plan_hash": p1["plan_hash"], "revision": 0, "database": "school"},
        )
        assert r_wrong_rev.status_code == 409

        # Wrong database -> 409
        r_wrong_db = client.post(
            "/api/session/turns",
            headers=headers,
            json={"decision": "approve", "interrupt_id": p1["id"], "plan_hash": p1["plan_hash"], "revision": 1, "database": "shop"},
        )
        assert r_wrong_db.status_code == 409
        assert row_count(school, "students") == 3

        # Valid approval commits once
        approved = _turn(
            client,
            headers,
            decision="approve",
            interrupt_id=p1["id"],
            plan_hash=p1["plan_hash"],
            revision=1,
            database="school",
            request_id="approve-rev-1",
        )
        assert approved["pending"] is None
        assert approved["last_run"]["status"] == "done"
        assert row_count(school, "students") == 2

        # Duplicate approval with different request_id -> 409 without committing another change
        dup = client.post(
            "/api/session/turns",
            headers=headers,
            json={
                "decision": "approve",
                "interrupt_id": p1["id"],
                "plan_hash": p1["plan_hash"],
                "revision": 1,
                "database": "school",
                "request_id": "approve-rev-1-dup",
            },
        )
        assert dup.status_code == 409
        assert row_count(school, "students") == 2
