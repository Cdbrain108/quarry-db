from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import config
from agent.graph import build_graph, pending_interrupt, thread_config
from agent.hitl import approval_from_card
from agent.schemas import IntentResult, PlanResult, SqlResult, Step, WriteAction
from agent.spec_schemas import Interpretation
from agent.state import new_turn_state
from db.inspector import get_schema, row_count
from db.manager import create_database, list_databases
from tests.conftest import v2_interp


def plan(*specs):
    steps = []
    for index, spec in enumerate(specs, 1):
        description, *writes = (spec,) if isinstance(spec, str) else spec
        steps.append(Step(id=index, kind="sql", description=description, write_actions=[
            WriteAction(operation=operation, object_name=name) for operation, name in writes
        ]))
    return PlanResult(steps=steps)


def sql(*statements):
    return SqlResult(statements=list(statements))


def apply_review(run, card):
    assert card and card['type'] == 'confirm'
    return run(Command(resume=approval_from_card(card)))


def test_after_static_check_routes_by_step_index():
    # Candidate-21 01: requirements route to review only at the sql step.
    from agent.routing import after_static_check

    req = {"quote": "q", "rule": "r", "columns": []}
    switched = {"status": "running", "last_error": None, "step_index": 1,
                "plan": [{"kind": "select_database"}, {"kind": "sql", "read_requirements": [req]}]}
    assert after_static_check(switched) == "review_read"
    assert after_static_check({**switched, "step_index": 0}) == "sandbox_run"
    single = {"status": "running", "last_error": None, "step_index": 0,
              "plan": [{"kind": "sql", "read_requirements": [req]}]}
    assert after_static_check(single) == "review_read"
    assert after_static_check({**switched, "step_index": 9}) == "sandbox_run"


@pytest.fixture
def run_graph(scripted_model):
    def start(responses, request="Do the database task", active="school"):
        fake = scripted_model(responses)
        graph = build_graph(InMemorySaver(), fake)
        options = thread_config("test-thread")

        def run(payload):
            graph.invoke(payload, options)
            snapshot = graph.get_state(options)
            return snapshot.values, pending_interrupt(snapshot)

        state, pending = run(new_turn_state(request, active))
        return run, state, pending, fake
    return start


def test_review_findings_persist_and_bound_repairs(monkeypatch):
    # Candidate-21 02: supported findings are ledgered before any exit, index
    # mismatches repair with a persisted trace, and loops bound at attempts=3.
    import agent.nodes.review_read as rr
    from agent.schemas import ReadReview, RequirementFinding

    schema = {
        "editions": {"kind": "table", "columns": [
            {"name": "edition_code", "type": "TEXT", "pk": 1}, {"name": "imprint", "type": "TEXT"}],
            "foreign_keys": []},
        "press_runs": {"kind": "table", "columns": [
            {"name": "batch_no", "type": "INTEGER", "pk": 1}, {"name": "volume_ref", "type": "TEXT"},
            {"name": "copies", "type": "INTEGER"}], "foreign_keys": []},
    }
    reqs = [{"quote": "second-largest distinct copies per imprint", "rule": "rank",
             "columns": [{"table": "editions", "column": "imprint"}, {"table": "press_runs", "column": "copies"}]},
            {"quote": "sorted by imprint, batch_no", "rule": "sort",
             "columns": [{"table": "editions", "column": "imprint"}, {"table": "press_runs", "column": "batch_no"}]}]
    sql = ("WITH ranked AS (SELECT e.imprint, p.batch_no, DENSE_RANK() OVER "
           "(PARTITION BY e.imprint ORDER BY p.copies DESC) AS rk FROM editions e "
           "JOIN press_runs p ON p.volume_ref=e.edition_code WHERE p.disposition='released') "
           "SELECT imprint, batch_no FROM ranked WHERE rk=2 ORDER BY imprint, batch_no")
    # disposition column exists on the staged schema shape used by physical_columns resolution
    schema["press_runs"]["columns"].append({"name": "disposition", "type": "TEXT"})

    def mkstate(**over):
        st = {"plan": [{"description": "p6", "read_requirements": reqs}], "step_index": 0,
              "user_request": "second largest copies per imprint sorted by imprint, batch_no",
              "current_sql": [sql], "schema": schema, "model_calls": 0, "model_route": None,
              "evidence_ledger": [], "clarification_qa": [], "clarify_rounds": 0, "attempts": 0, "telemetry": {}}
        st.update(over)
        return st

    def finding(index, outcome, detail, frag):
        return RequirementFinding(index=index, outcome=outcome, detail=detail, sql_fragment=frag)

    queue = []

    def fake_invoke(llm, _schema, _prompt, _payload, calls, route, **_kw):
        return queue.pop(0), calls + 1, None, route

    monkeypatch.setattr(rr, "invoke_structured", fake_invoke)
    queue.append(ReadReview(findings=[finding(1, "supported", "rank ok", "DENSE_RANK() OVER"),
                                      finding(2, "supported", "sort ok", "ORDER BY imprint"),
                                      finding(3, "supported", "ghost", "ORDER BY")]))
    out = rr.review_read(mkstate(), None)
    trace = out.get("review_findings") or {}
    assert out.get("last_error") and trace.get("extra") == [3] and trace.get("supported") == [1, 2]
    assert trace.get("missing") == [] and len(out.get("evidence_ledger") or []) == 3 and out.get("attempts") == 1

    st = mkstate()
    outs = []
    for _ in range(3):
        queue.append(ReadReview(findings=[finding(1, "supported", "ok", "DENSE_RANK() OVER")]))
        o = rr.review_read(st, None)
        outs.append(o)
        st = {**st, **o}
    assert (outs[0].get("review_findings") or {}).get("missing") == [2]
    assert outs[0].get("attempts") == 1 and outs[0].get("status") != "failed"
    assert outs[2].get("attempts") == 3 and outs[2].get("status") == "failed"
    assert outs[2].get("execution_status") == "execution_failed"
    assert len(st.get("review_findings_history") or []) == 3

    queue.append(ReadReview(findings=[finding(1, "supported", "ok", "DENSE_RANK() OVER"),
                                      finding(2, "supported", "ok", "ORDER BY imprint")]))
    out = rr.review_read(mkstate(), None)
    assert out.get("last_error") is None
    trace = out.get("review_findings") or {}
    assert trace.get("supported") == [1, 2] and trace.get("expected") == [1, 2]


def test_create_insert_read(school, run_graph):
    run, state, pending, fake = run_graph([
        IntentResult(intent="db_task"),
        plan(("Create courses", ("CREATE TABLE", "courses")), ("Insert data", ("INSERT", "courses")), "Read courses"),
        sql("CREATE TABLE courses (id INTEGER PRIMARY KEY, title TEXT)"),
        sql("INSERT INTO courses VALUES (1, 'Biology'), (2, 'Algebra')"),
        sql("SELECT title FROM courses ORDER BY id"),
    ])
    assert 'courses' not in get_schema(school)
    state, pending = apply_review(run, pending)
    assert pending is None and state["status"] == "done"
    assert state["results"]["rows"] == [["Biology"], ["Algebra"]]
    assert state["changed_tables"] == {"courses": "new"} and row_count(school, "courses") == 2
    create, insert, read = [body for schema, body in fake.calls if schema is SqlResult]
    assert create["step"]["description"] == "Create courses" and create["completed_steps"] == []
    assert create["remaining_steps"] == ["Insert data", "Read courses"]
    assert insert["completed_steps"] == ["Create courses"] and "courses" in insert["schema"]
    assert insert["remaining_steps"] == ["Read courses"]
    assert read["completed_steps"] == ["Create courses", "Insert data"] and read["remaining_steps"] == []
    assert not list(config.SANDBOX_DIR.glob("*.db"))


def test_repairs_typo_with_schema_error(school, run_graph):
    _, state, pending, fake = run_graph([
        IntentResult(intent="data_question"), *v2_interp(), plan("Read roll numbers"),
        sql("SELECT roll_nuber FROM students"), sql("SELECT roll_number FROM students ORDER BY id"),
    ])
    assert pending is None and state["results"]["rows"] == [[50], [125], [250]]
    attempts = [body for schema, body in fake.calls if schema is SqlResult]
    assert attempts[1]["attempt"] == 2 and "students(id, name, roll_number)" in attempts[1]["error"]


@pytest.mark.parametrize("extra_sql", ["INSERT INTO courses VALUES (1)", "CREATE TABLE grades (id INTEGER)"])
def test_create_table_retries_sql_with_extra_writes(school, run_graph, extra_sql):
    create = "CREATE TABLE courses (id INTEGER PRIMARY KEY)"
    run, state, pending, model = run_graph([
        IntentResult(intent="db_task"), plan(("Create courses", ("CREATE TABLE", "courses"))),
        sql(create, extra_sql), sql(create),
    ], request="Create an empty courses table with an integer ID")

    state, pending = apply_review(run, pending)
    assert pending is None and state["status"] == "done" and state["step_sql"] == [create]
    assert "CREATE TABLE on courses" in model.calls[-2][1]["error"]
    assert row_count(school, "courses") == 0 and "grades" not in get_schema(school)


def test_data_question_with_no_database_never_plans_a_create(run_graph):
    _, state, pending, model = run_graph([IntentResult(intent="data_question")],
                                         request="How many students are there?", active=None)

    assert pending is None and state["status"] == "failed" and list_databases() == []
    assert "existing database" in state["final_message"] and len(model.calls) == 1


def test_three_failures_leave_prior_verified_step_unapplied(school, run_graph):
    first = sql("CREATE TABLE courses (id INTEGER PRIMARY KEY)")
    _, state, pending, _ = run_graph([
        IntentResult(intent="db_task"),
        plan(("Create courses", ("CREATE TABLE", "courses")), ("Insert data", ("INSERT", "courses"))), first,
        sql("INSERT INTO cours VALUES (1)"), sql("INSERT INTO courses (typo) VALUES (1)"), sql("SELECT FROM courses"),
    ])
    assert pending is None and state["status"] == "failed" and state["attempts"] == 3
    assert "Step 2 (Insert data)" in state["final_message"] and "courses" not in get_schema(school)


def test_cannot_do_stops_without_retry(school, run_graph):
    _, state, pending, fake = run_graph([
        IntentResult(intent="data_question"), *v2_interp(), plan("Total fees"), SqlResult(cannot_do_reason="No fee column exists."),
    ])
    assert pending is None and state["status"] == "failed" and "No fee column" in state["final_message"]
    assert len([schema for schema, _ in fake.calls if schema is SqlResult]) == 1


def test_empty_workspace_and_table_name_questions(run_graph):
    run, _, pending, _ = run_graph([
        IntentResult(intent="db_task"), PlanResult(questions=["What should I call the table?"]),
        plan(("Create students", ("CREATE TABLE", "students"))),
        sql("CREATE TABLE students (id INTEGER PRIMARY KEY, name TEXT, roll_number INTEGER)"),
    ], active=None)
    assert pending["type"] == "clarify" and "database" in pending["questions"][0]
    _, pending = run(Command(resume="School"))
    assert pending["questions"] == ["What should I call the table?"] and list_databases() == []
    state, pending = run(Command(resume="students"))
    state, pending = apply_review(run, pending)
    assert pending is None and state["active_db"] == "school" and state["clarify_rounds"] == 2
    assert "students" in get_schema(config.WORKSPACE_DIR / "school.db")


def test_explicit_new_database_with_active_database(school, run_graph):
    run, state, pending, _ = run_graph([
        IntentResult(intent="db_task", requested_db="hospital", db_action="create"),
        plan(("Create doctors", ("CREATE TABLE", "doctors"))), sql("CREATE TABLE doctors (id INTEGER PRIMARY KEY)"),
    ])
    state, pending = apply_review(run, pending)
    assert pending is None and state["active_db"] == "hospital"
    assert list_databases() == ["hospital", "school"] and "doctors" not in get_schema(school)


def test_create_database_can_replace_a_pending_read(school, run_graph):
    run, _, pending, fake = run_graph([
        IntentResult(intent="data_question"), *v2_interp("Fetch student details"), PlanResult(questions=["Which table stores the details?"]),
    ], request="Fetch student details")
    assert pending["type"] == "clarify"

    state, pending = run(Command(resume="create a new database as students"))
    state, pending = apply_review(run, pending)

    assert pending is None and state["status"] == "done"
    assert state["active_db"] == "students" and state["final_message"] == "Created database students."
    assert list_databases() == ["school", "students"] and row_count(school, "students") == 3
    expected_schemas = [IntentResult, Interpretation, Interpretation, PlanResult] if config.NEW_FLOW else [IntentResult, PlanResult]
    assert [schema for schema, _ in fake.calls] == expected_schemas


@pytest.mark.parametrize("request_text", [
    "create a database named School",
    'Can you create a database named "School"',
    'Could you please create an empty database called "School"?',
    "Just create an empty database called School",
    "create a db named School only",
    "create a database named School, no tables or rows",
])
def test_database_only_request_creates_an_empty_sqlite_file(run_graph, request_text):
    run, state, pending, model = run_graph([], request=request_text, active=None)
    assert list_databases() == []
    state, pending = apply_review(run, pending)

    assert pending is None and state["status"] == "done"
    assert state["final_message"] == "Created database school."
    assert list_databases() == ["school"] and get_schema(config.WORKSPACE_DIR / "school.db") == {}
    assert [step["kind"] for step in state["plan"]] == ["create_database"]
    assert not state["step_sql"] and not model.calls


def test_database_only_request_asks_for_a_missing_name(run_graph):
    run, _, pending, model = run_graph([], request="create a db only", active=None)
    assert pending["type"] == "clarify" and list_databases() == []

    state, pending = run(Command(resume="Call it School."))
    state, pending = apply_review(run, pending)

    assert pending is None and state["status"] == "done"
    assert list_databases() == ["school"] and get_schema(config.WORKSPACE_DIR / "school.db") == {}
    assert not state["step_sql"] and not model.calls


def test_database_only_request_can_select_an_existing_database(school, run_graph):
    run, _, pending, model = run_graph([], request="Create a database named School")
    assert pending["type"] == "clarify"

    state, pending = run(Command(resume="Use the existing database."))

    assert pending is None and state["status"] == "done"
    assert state["final_message"] == "Selected database school."
    assert row_count(school, "students") == 3 and not state["step_sql"] and not model.calls


def test_existing_database_asks_once_and_keeps_table_and_row_request(school, run_graph):
    request = "create new database school in which create students table with enrollment id, name and age and add 15 random rows"
    sample_rows = ", ".join(f"({number}, 'Student {number}', 21)" for number in range(1, 16))
    run, _, pending, fake = run_graph([
        sql("CREATE TABLE students (enrollment_id INTEGER PRIMARY KEY, name TEXT, age INTEGER)",
            "INSERT INTO students VALUES (1, 'Student 1', 21)"),
        sql("CREATE TABLE students (enrollment_id INTEGER PRIMARY KEY, name TEXT, age INTEGER)",
            f"INSERT INTO students VALUES {sample_rows}"),
    ], request=request)
    assert pending["type"] == "clarify" and "already exists" in pending["questions"][0]
    assert not fake.calls and row_count(school, "students") == 3

    _, pending = run(Command(resume="yes"))
    assert pending["type"] == "clarify" and list_databases() == ["school"]
    state, pending = run(Command(resume="create a new database as school_students"))
    state, pending = apply_review(run, pending)

    assert pending is None and state["status"] == "done" and state["active_db"] == "school_students"
    _, draft = fake.calls[0]
    assert draft["request"] == "create students table with enrollment id, name and age and add 15 random rows"
    assert draft["database"] == "school_students" and not draft["schema"]
    assert fake.calls[1][1]["error"] == "This step inserted 1 rows. Insert exactly 15 rows."
    assert row_count(config.WORKSPACE_DIR / "school_students.db", "students") == 15
    assert row_count(school, "students") == 3


def test_many_databases_and_named_selection(school, run_graph):
    create_database("office")
    run, _, pending, _ = run_graph([
        IntentResult(intent="data_question"), plan("Count students"), sql("SELECT count(*) FROM students"),
    ], active=None)
    assert "office, school" in pending["questions"][0]
    state, pending = run(Command(resume="use school"))
    assert pending is None and state["active_db"] == "school" and state["results"]["rows"] == [[3]]


@pytest.mark.parametrize("approve", [True, False])
def test_revised_plan_uses_pristine_sandbox_and_waits_for_approval(school, run_graph, approve):
    run, state, pending, fake = run_graph([
        IntentResult(intent="db_task"),
        plan(("Remove too-high roll numbers and add a note column", ("DELETE", "students"), ("ALTER TABLE", "students"))),
        sql("DELETE FROM students WHERE roll_number > 100", "ALTER TABLE students ADD COLUMN note TEXT"),
        plan(("Remove only above 200", ("DELETE", "students"))), sql("DELETE FROM students WHERE roll_number > 200"),
    ])
    assert pending["type"] == "confirm" and pending["effects"][0] == "DELETE on students: 2 rows"
    assert row_count(school, "students") == 3
    old_sandbox = Path(state["sandbox_path"])
    state, pending = run(Command(resume={"approved": False, "feedback": "Only above 200, no new column"}))
    assert not old_sandbox.exists() and row_count(school, "students") == 3
    assert pending["effects"] == ["DELETE on students: 1 row"]
    planning = [body for schema, body in fake.calls if schema is PlanResult]
    revised_sql = [body for schema, body in fake.calls if schema is SqlResult][-1]
    for payload in (planning[-1], revised_sql):
        assert payload['request'] == 'Only above 200, no new column'
        assert payload['revision_of']['request'] == 'Do the database task'
    assert [column["name"] for column in planning[-1]["schema"]["students"]["columns"]] == ["id", "name", "roll_number"]
    state, pending = apply_review(run, pending) if approve else run(Command(resume={'cancelled': True}))
    assert pending is None
    assert state["status"] == ("done" if approve else "cancelled")
    assert row_count(school, "students") == (2 if approve else 3)
    assert bool(state.get("last_backup_path")) == approve


def test_reject_without_feedback_and_cancel_at_clarification(school, run_graph):
    run, _, _, _ = run_graph([
        IntentResult(intent="db_task"), plan(("Remove rows", ("DELETE", "students"))), sql("DELETE FROM students"),
    ])
    _, pending = run(Command(resume="reject"))
    assert pending["type"] == "clarify" and "change" in pending["questions"][0]
    state, pending = run(Command(resume="cancel"))
    assert pending is None and state["status"] == "cancelled" and row_count(school, "students") == 3


def test_unclassified_review_reply_retires_write(school, run_graph):
    run, _, card, _ = run_graph([], request='Create an empty database named lab_archive')
    assert card['type'] == 'confirm'
    state, pending = run(Command(resume='I have another question about enrollment instead.'))
    assert pending is None and state['status'] == 'failed'
    assert state['stop_reason'] == 'model_error' and not state.get('review_id')
    assert 'lab_archive' not in list_databases()


def test_topic_pivot_uses_the_users_new_request_and_retires_write(school, run_graph):
    from agent.hitl import ReplyAct

    question = 'How many students are there?'
    run, _, old, _ = run_graph([ReplyAct(act='pivot', confidence=0.99, edit=question)],
                                request='Create an empty database named lab_archive')
    state, card = run(Command(resume=f'Leave that proposal aside. {question}'))
    assert state['user_request'] == question
    assert card and card['id'] != old['id'] and card['database'] == 'school'
    _, current = apply_review(run, old)
    assert current['id'] == card['id']
    state, pending = apply_review(run, current)
    assert pending is None and state['results']['rows'] == [[3]]
    assert 'lab_archive' not in list_databases()


def test_drop_database_requires_approval(school, run_graph):
    run, _, pending, _ = run_graph([
        IntentResult(intent="db_task", db_action="drop", requested_db="school"), PlanResult(),
    ])
    assert pending["actions"] == ["Move database to trash: school"] and school.exists()
    state, pending = run(Command(resume="yes"))
    assert pending and school.exists()
    state, pending = apply_review(run, pending)
    assert pending is None and state["active_db"] is None and not school.exists()
    assert len(list(config.TRASH_DIR.glob("school_*.db"))) == 1 and Path(state["last_backup_path"]).exists()


@pytest.mark.parametrize(("user_request", "responses"), [
    ("delete all databases", []),
    ("Could you remove school and office from the workspace?", [IntentResult(intent="db_task", db_action="drop_multiple")]),
    ("Move school and office to trash", [
        IntentResult(intent="db_task", requested_db="school", db_action="drop"),
        PlanResult(steps=[
            Step(id=1, kind="drop_database", target_db="school", description="Move school to trash"),
            Step(id=2, kind="drop_database", target_db="office", description="Move office to trash"),
        ]),
    ]),
])
def test_bulk_database_drop_clarifies_then_confirms_one_target(school, run_graph, user_request, responses):
    create_database("office")

    run, state, pending, fake = run_graph(responses, request=user_request)

    assert pending["type"] == "clarify" and "office, school" in pending["questions"][0]
    assert state["target_db"] is None
    assert len(fake.calls) == len(responses)
    assert list_databases() == ["office", "school"]
    assert not config.SANDBOX_DIR.exists()

    _, pending = run(Command(resume="office and school"))
    assert pending["type"] == "clarify" and "Choose one existing database" in pending["questions"][0]
    _, pending = run(Command(resume="drop database Office"))
    assert pending["type"] == "confirm" and pending["actions"] == ["Move database to trash: office"]
    assert list_databases() == ["office", "school"]
    assert not config.TRASH_DIR.exists() and not config.BACKUP_DIR.exists()

    state, pending = apply_review(run, pending)
    assert pending is None and state["status"] == "done" and state["active_db"] == "school"
    assert list_databases() == ["school"]
    assert len(list(config.TRASH_DIR.glob("office_*.db"))) == 1
    assert Path(state["last_backup_path"]).is_file()


@pytest.mark.parametrize("feedback", ["", "office"])
def test_bulk_database_drop_reject_allows_another_choice_and_fresh_approval(school, run_graph, feedback):
    create_database("office")
    run, _, _, _ = run_graph([], request="delete all databases")
    state, pending = run(Command(resume="school"))
    original_sandbox = Path(state["sandbox_path"])
    assert pending["database"] == "school"

    _, pending = run(Command(resume={"approved": False, "feedback": feedback}))
    if not feedback:
        assert pending["type"] == "clarify"
        _, pending = run(Command(resume="office"))
    assert pending["type"] == "confirm" and pending["database"] == "office"
    assert not original_sandbox.exists()
    assert list_databases() == ["office", "school"]

    state, pending = run(Command(resume="cancel"))
    assert pending is None and state["status"] == "cancelled"
    assert list_databases() == ["office", "school"]
    assert not config.TRASH_DIR.exists()


def test_drop_table_preview_counts_rows_and_cascade(school, run_graph):
    run, _, pending, _ = run_graph([
        IntentResult(intent="db_task"),
        plan(("Create and populate notes", ("CREATE TABLE", "notes"), ("INSERT", "notes")),
             ("Drop students", ("DROP TABLE", "students"))),
        sql("CREATE TABLE notes (student_id REFERENCES students(id) ON DELETE CASCADE)",
            "INSERT INTO notes VALUES (1), (1), (2), (3)"),
        sql("DROP TABLE students"),
    ])
    assert pending["type"] == "confirm"
    assert pending["effects"][-1] == "DROP TABLE students: 3 rows removed · 4 additional changes"
    assert row_count(school, "students") == 3 and "notes" not in get_schema(school)

    state, pending = apply_review(run, pending)

    assert pending is None and state["status"] == "done"
    assert "students" not in get_schema(school) and row_count(school, "notes") == 0


def test_turn_reset_on_same_thread(school, run_graph):
    run, _, pending, _ = run_graph([
        IntentResult(intent="db_task"), plan(("Delete one student", ("DELETE", "students"))),
        sql("DELETE FROM students WHERE id=3"),
        IntentResult(intent="data_question"), *v2_interp("Show everyone left"), plan("Read the remaining rows"), sql("SELECT id FROM students ORDER BY id"),
    ])
    assert pending["type"] == "confirm"
    _, pending = apply_review(run, pending)
    assert pending is None
    state, pending = run(new_turn_state("Show everyone left", "school"))
    assert pending is None and state["risk"] == "read" and state["approval"] == "pending"
    assert state["step_sql"] == ["SELECT id FROM students ORDER BY id"] and state["results"]["rows"] == [[1], [2]]


def test_out_of_scope_skips_database_inspection(run_graph, monkeypatch):
    def unexpected():
        raise AssertionError("Database inspection should not run")

    monkeypatch.setattr("agent.nodes.inspect_env.list_databases", unexpected)
    _, state, pending, fake = run_graph([IntentResult(intent="not_db")], request="What is the weather?")
    assert pending is None and state["status"] == "done" and state["results"] is None
    assert "Sorry, I can't help you with that" in state["final_message"]
    assert "databases" in state["final_message"] and not fake.responses


def test_identity_creator_and_schema_explanation(school, run_graph):
    _, id_state, id_pending, _ = run_graph([], request="who are you?")
    assert id_pending is None and id_state["status"] == "done"
    assert "Quarry DB" in id_state["final_message"] and "Wanna try me out?" in id_state["final_message"]

    _, cr_state, cr_pending, _ = run_graph([], request="who made you?")
    assert cr_pending is None and cr_state["status"] == "done"
    assert "Anuj Kesharwani" in cr_state["final_message"]

    _, sc_state, sc_pending, _ = run_graph(
        [],
        request="what is this database all about and how are they related?",
    )
    assert sc_pending is None and sc_state["status"] == "done"
    assert "Tables & Counts" in sc_state["final_message"]
    assert "students" in sc_state["final_message"]
    assert "rows" in sc_state["final_message"]


def test_clarification_and_model_limits(school, run_graph, monkeypatch):
    asking = [PlanResult(questions=["Which table?"])] * 4
    run, _, pending, _ = run_graph([IntentResult(intent="db_task"), *asking])
    for _ in range(3):
        assert pending["type"] == "clarify"
        state, pending = run(Command(resume="the table"))
    assert pending is None and state["clarify_rounds"] == 3 and state["status"] == "failed"
    monkeypatch.setattr(config, "MAX_MODEL_CALLS", 2)
    _, state, pending, _ = run_graph([IntentResult(intent="db_task"), plan("Remove rows")])
    assert pending is None and state["status"] == "failed" and "model call limit" in state["last_error"]


@pytest.mark.parametrize("step_count", [9, 10])
def test_long_retrying_plan_reaches_model_budget(school, run_graph, step_count):
    bad_sql = sql("SELECT missing_column FROM students")
    responses = [IntentResult(intent="db_task"),
                 plan(("Insert student", ("INSERT", "students")), *[f"Read {i}" for i in range(1, step_count)])]
    responses.extend([bad_sql, bad_sql, sql("INSERT INTO students VALUES (4, 'Dana', 300)")])
    for _ in range(step_count - 1):
        responses.extend([bad_sql, bad_sql, sql("SELECT roll_number FROM students")])

    run, state, pending, _ = run_graph(responses)

    # Compile failures now consume the per-turn statement budget (12), so both
    # plan lengths stop on budget_statements before the model-call cap; the
    # insert preview never reaches a confirm card in this sequence.
    assert pending is None
    assert state["status"] == "failed" and state["stop_reason"] == "budget_statements"
    assert state["model_calls"] == 17
    assert not list(config.SANDBOX_DIR.glob("*.db"))
    assert row_count(school, "students") == 3


def test_linked_tables_and_analytics_in_new_database(school, run_graph):
    run, state, pending, _ = run_graph([
        IntentResult(intent="db_task", requested_db="hospital", db_action="create"),
        plan(("Create doctors and patients", ("CREATE TABLE", "doctors"), ("CREATE TABLE", "patients")),
             ("Create appointments", ("CREATE TABLE", "appointments")),
             ("Add sample records", ("INSERT", "doctors"), ("INSERT", "patients"), ("INSERT", "appointments")),
             "Rank doctors by appointments"),
        sql("CREATE TABLE doctors (id INTEGER PRIMARY KEY, name TEXT)",
            "CREATE TABLE patients (id INTEGER PRIMARY KEY, name TEXT)"),
        sql("CREATE TABLE appointments (id INTEGER PRIMARY KEY, doctor_id REFERENCES doctors(id), "
            "patient_id REFERENCES patients(id))"),
        sql("INSERT INTO doctors VALUES (1, 'Ada'), (2, 'Theo')", "INSERT INTO patients VALUES (1, 'Grace')",
            "INSERT INTO appointments VALUES (1, 1, 1), (2, 2, 1), (3, 1, 1), (4, 1, 1)"),
        sql("WITH counts AS (SELECT doctor_id, count(*) AS visits FROM appointments GROUP BY doctor_id) "
            "SELECT d.name, c.visits, rank() OVER (ORDER BY c.visits DESC) AS place "
            "FROM counts c JOIN doctors d ON c.doctor_id = d.id WHERE c.visits > 2 ORDER BY place"),
    ])
    state, pending = apply_review(run, pending)
    assert pending is None and state["status"] == "done" and state["active_db"] == "hospital"
    assert state["results"]["rows"] == [["Ada", 3, 1]] and row_count(school, "students") == 3
