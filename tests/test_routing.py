import pytest

from agent import routing
from agent.state import new_turn_state

SQL_STEP = {"kind": "sql"}


@pytest.mark.parametrize(("route", "updates", "destination"), [
    (routing.after_intent, {"intent": "not_db"}, "respond"),
    (routing.after_intent, {"intent": "data_question"}, "inspect_env"),
    (routing.after_intent, {"status": "failed"}, "respond"),
    (routing.after_inspect, {"db_action": "list"}, "respond"),
    (routing.after_inspect, {"env_status": "db_missing"}, "clarify"),
    (routing.after_inspect, {}, "planner"),
    (routing.after_clarify, {"status": "cancelled"}, "respond"),
    (routing.after_clarify, {"env_status": "many_databases"}, "inspect_env"),
    (routing.after_clarify, {}, "planner"),
    (routing.after_planner, {"questions": ["Which table?"]}, "clarify"),
    (routing.after_planner, {"status": "failed", "clarify_rounds": 3}, "respond"),
    (routing.after_planner, {"plan": [SQL_STEP]}, "prepare_sandbox"),
    (routing.after_prepare_sandbox, {"plan": [SQL_STEP]}, "generate_sql"),
    (routing.after_prepare_sandbox, {"plan": [{"kind": "create_database"}]}, "sandbox_run"),
    (routing.after_prepare_sandbox, {"status": "failed"}, "respond"),
    (routing.after_generate_sql, {}, "static_check"),
    (routing.after_generate_sql, {"status": "failed", "model_calls": 30}, "respond"),
    (routing.after_static_check, {}, "sandbox_run"),
    (routing.after_static_check, {"last_error": "No such table", "attempts": 2}, "generate_sql"),
    (routing.after_static_check, {"status": "failed", "attempts": 3}, "respond"),
    (routing.after_sandbox, {"plan": [SQL_STEP], "step_index": 1}, "risk_gate"),
    (routing.after_sandbox, {"plan": [SQL_STEP]}, "generate_sql"),
    (routing.after_sandbox, {"last_error": "No such column", "attempts": 1}, "generate_sql"),
    (routing.after_sandbox, {"status": "failed"}, "respond"),
    (routing.after_risk_gate, {"risk": "read"}, "execute_real"),
    (routing.after_risk_gate, {"risk": "write"}, "execute_real"),
    (routing.after_risk_gate, {"risk": "destructive"}, "confirm"),
    (routing.after_risk_gate, {"revision_requires_approval": True}, "confirm"),
    (routing.after_confirm, {"approval": "approved"}, "execute_real"),
    (routing.after_confirm, {"approval": "rejected"}, "planner"),
    (routing.after_confirm, {"approval": "rejected", "questions": ["What should change?"]}, "clarify"),
    (routing.after_confirm, {"approval": "rejected", "status": "cancelled", "revision_rounds": 2}, "respond"),
])
def test_routes(route, updates, destination):
    assert route({**new_turn_state("request", None), **updates}) == destination
