"""Crash the actual application at delivery, queueing, and target commit boundaries."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time as clock
from contextlib import closing
from unittest.mock import patch

# Set the clocks before the child imports the app and its database adapters.
if __name__ == '__main__' and 'QUARRY_TEST_WALL_TIME' in os.environ:
    real_monotonic = clock.monotonic
    epoch_shift = float(os.environ['QUARRY_TEST_MONOTONIC_SHIFT'])
    wall_time = float(os.environ['QUARRY_TEST_WALL_TIME'])
    clock.monotonic = lambda: real_monotonic() + epoch_shift
    clock.time = lambda: wall_time

from time import monotonic, sleep, time

import pytest

import config
from agent.schemas import IntentResult, PlanResult, SqlResult, Step, WriteAction
from tests.conftest import ScriptedModel
from tests.test_web_api import client_for, get, turn
from web.session import Workspaces


def delete_plan():
    return [PlanResult(steps=[Step(id=1, kind='sql', description='Delete student 1',
                write_actions=[WriteAction(operation='DELETE', object_name='students')])]),
            SqlResult(statements=['DELETE FROM students WHERE id = 1'])]


def worker_env(root):
    return {**os.environ, 'WORKSPACE_DIR': str(root), 'QUARRY_PERSIST_SESSIONS': '1',
            'QUARRY_DURABLE_CHECKPOINTS': '1', 'PYTHON_DOTENV_DISABLED': '1', 'QUARRY_AUTH_MODE': 'local',
            'QUARRY_TURN_DEADLINE_SEC': '25', 'QUARRY_OLAP_PREWARM': '0', 'PYTHONUTF8': '1'}


def run_worker(phase, root):
    def saved(name):
        return json.loads((root / name).read_text(encoding='utf-8'))

    def save(name, data):
        (root / name).write_text(json.dumps(data), encoding='utf-8')

    if phase == 'cli':
        from agent import cli
        from agent.hitl import ReplyAct

        responses = [IntentResult(intent='db_task', requested_db='school'), *delete_plan(),
                     ReplyAct(act='approve', confidence=1)]
        with patch.object(cli, 'Workspaces', lambda **kw: Workspaces(ScriptedModel(responses), **kw)):
            cli.main(sys.argv[3:])
        return

    responses = []
    if phase == 'before-card':
        responses = [IntentResult(intent='db_task'), PlanResult(questions=['Which student?'])]
        persist = Workspaces._persist

        def crash_before_delivery(self, session, **kwargs):
            if session.pending and not session.busy:
                save('question.json', session.pending)
                os._exit(71)
            return persist(self, session, **kwargs)

        Workspaces._persist = crash_before_delivery
    if phase == 'after-card':
        from agent import graph

        responses = delete_plan()
        risk_gate = graph.risk_gate

        def spend_budget_before_review(state):
            now = monotonic()
            return {**risk_gate(state), 'telemetry': {**state['telemetry'], 'deadline_mono': now + 9,
                                                     'active_started_mono': now - 16}}

        spend_budget_before_review.__name__ = 'risk_gate'
        graph.risk_gate = spend_budget_before_review
    if phase in {'after-queue', 'after-commit'}:
        from db.backends import sqlite_backend
        execute = sqlite_backend.run_plan

        def crash_after_commit(*args, **kwargs):
            remaining = kwargs['deadline_mono'] - monotonic()
            maximum = 7 if phase == 'after-queue' else 5
            assert 0 < remaining <= maximum + .01, (phase, remaining)
            if phase == 'after-queue':
                save('pre-commit-remaining.json', remaining)
                os._exit(75)
            assert remaining < saved('pre-commit-remaining.json')
            result = execute(*args, **kwargs)
            assert kwargs['operation_id'] and result.ok, result.error
            # A second application process observes the accepted request while the first owns dispatch.
            observer = subprocess.run([sys.executable, '-m', 'tests.test_review_recovery', 'observer', str(root)],
                                      capture_output=True, text=True, encoding='utf-8', timeout=35)
            assert observer.returncode == 0, observer.stderr
            os._exit(74)

        sqlite_backend.run_plan = crash_after_commit

    with client_for(ScriptedModel(responses)) as client:
        headers = {'X-Workspace-Owner': 'alice'}
        if phase == 'before-card':
            sid = client.post('/api/session', headers=headers).json()['id']
            save('session.json', sid)
        else:
            sid = saved('session.json')
        headers['X-Workspace-Session'] = sid
        if phase == 'before-card':
            assert client.put('/api/session/database', headers=headers, json={'database': 'school'}).is_success
            turn(client, headers, text='Delete a student')
        initial = get(client, headers, 'session')
        if phase == 'after-card':
            question = initial['pending']
            undelivered = saved('question.json')
            assert {**question, 'budget_left_sec': undelivered['budget_left_sec']} == undelivered
            # The fake wall clock advanced two seconds since turn acceptance, not since interrupt creation.
            elapsed = initial['timings']['total_active_ms']
            assert elapsed >= 2000 and 0 < question['budget_left_sec'] <= undelivered['budget_left_sec']
            assert question['budget_left_sec'] == pytest.approx(25 - elapsed / 1000, abs=.00001)
            out = turn(client, headers, text='Student 1', interrupt_id=question['id'], request_id='choose-one')
            assert out['pending']['type'] == 'confirm'
            save('review.json', out['pending'])
            os._exit(72)
        card = saved('review.json')
        payload = dict(decision='approve', interrupt_id=card['id'], plan_hash=card['plan_hash'],
                       revision=card['revision'], database=card['database'], request_id='apply-once')

        def post(body, actor='alice'):
            return client.post('/api/session/turns', headers={**headers, 'X-Workspace-Owner': actor}, json=body)

        if phase == 'observer':
            assert initial['busy'] and post(payload).is_success
            assert post({**payload, 'request_id': 'other-worker'}).status_code == 409
            assert client.delete(f'/api/sessions/{sid}', headers=headers).status_code == 409
            return
        if phase == 'after-claim':
            assert initial['pending'] == card and 8.5 < card['budget_left_sec'] <= 9.0
            assert post(payload, 'bob').status_code == 403
            assert post({**payload, 'plan_hash': None}).status_code == 400
            assert post({**payload, 'text': 'sí, pero solo uno'}).status_code == 400
            assert post({**payload, 'interrupt_id': saved('question.json')['id']}).status_code == 409
            model = client.app.state.workspaces
            model.executor.submit = lambda *args, **kwargs: os._exit(73)
            post(payload)
        deadline = monotonic() + 8
        while get(client, headers, 'session/activity')['busy'] and monotonic() < deadline:
            sleep(.01)
        if phase == 'recover-result':
            out = get(client, headers, 'session')
            assert time() > card['expires']
            assert out['pending'] is None and out['last_run']['status'] == 'done', out['messages']
            assert len(out['run_history']) == 1
            assert out['last_run']['result']['effects'] == card['effects']
            assert post(payload).is_success
            assert post({**payload, 'request_id': 'second-click'}).status_code == 409
            assert post({**payload, 'decision': 'cancel'}).status_code == 409
            return
        raise AssertionError(f'Did not reach the {phase} crash boundary')


def test_api_recovers_review_and_committed_effect_across_process_exits(school):
    env = worker_env(school.parent)
    phases = [('before-card', 71, 3, 0, 0), ('after-card', 72, 3, 2, 1_000),
              ('after-claim', 73, 3, 60, 40_000), ('after-queue', 75, 3, 62, 20_000),
              ('after-commit', 74, 2, 64, 90_000), ('recover-result', 0, 2, 86_500, 100_000)]
    for phase, code, rows, wall_elapsed, epoch_shift in phases:
        child_env = {**env, 'QUARRY_TEST_WALL_TIME': str(2_000_000_000 + wall_elapsed),
                     'QUARRY_TEST_MONOTONIC_SHIFT': str(epoch_shift)}
        worker = subprocess.run([sys.executable, '-m', 'tests.test_review_recovery', phase, str(school.parent)],
                                capture_output=True, text=True, encoding='utf-8', env=child_env, cwd=config.ROOT, timeout=80)
        assert worker.returncode == code, (phase, worker.stderr, worker.stdout)
        with closing(sqlite3.connect(school)) as db:
            assert db.execute('SELECT count(*) FROM students').fetchone() == (rows,)
    with closing(sqlite3.connect(school)) as db:
        assert db.execute(f'SELECT count(*) FROM {config.RECEIPT_TABLE}').fetchone() == (1,)
    with closing(sqlite3.connect(school.parent / '.sessions.sqlite')) as db:
        assert db.execute('SELECT request_id, consumed FROM resume_inbox ORDER BY request_id').fetchall() == [
            ('apply-once', 1), ('choose-one', 1)]
    assert len(list(config.BACKUP_DIR.glob('*.db'))) == 1


def test_cli_approves_only_displayed_review_after_restart(school):
    env = worker_env(school.parent)
    cmd = [sys.executable, '-m', 'tests.test_review_recovery', 'cli', str(school.parent)]

    def launch(args, lines):
        result = subprocess.run([*cmd, *args], input=lines, env=env, cwd=config.ROOT, timeout=40,
                                capture_output=True, text=True, encoding='utf-8')
        assert result.returncode == 0, result.stderr
        return result.stdout

    first = launch(['--new'], 'Delete a student from school\nyes\nsí\n/quit\n')
    sid = first.split('session ', 1)[1].split('.')[0]
    assert first.count('Review school, revision 1') == 3
    with closing(sqlite3.connect(school)) as db:
        assert db.execute('SELECT count(*) FROM students').fetchone() == (3,)
    resumed = launch(['--session', sid], '/approve\n/quit\n')
    assert first.split('revision 1, #')[1].split(':')[0] == resumed.split('revision 1, #')[1].split(':')[0]
    with closing(sqlite3.connect(school)) as db:
        assert db.execute('SELECT count(*) FROM students').fetchone() == (2,)
        assert db.execute(f'SELECT count(*) FROM {config.RECEIPT_TABLE}').fetchone() == (1,)


@pytest.mark.parametrize('invalidated', ['expired', 'missing_sandbox', 'readonly', None])
def test_evicted_review_reopens_with_leased_sandbox(school, monkeypatch, invalidated):
    from agent.graph import thread_config
    from db.sandbox import cleanup_stale_sandboxes
    from tests.test_web_api import review_fields

    monkeypatch.setenv('QUARRY_MAX_HOT_SESSIONS', '1')
    monkeypatch.setenv('QUARRY_PERSIST_SESSIONS', '1')
    monkeypatch.setenv('QUARRY_DURABLE_CHECKPOINTS', '1')
    with client_for(ScriptedModel([IntentResult(intent='db_task', requested_db='school'), *delete_plan()])) as client:
        sid = client.post('/api/session').json()['id']
        headers = {'X-Workspace-Session': sid}
        paused = turn(client, headers, text='Delete a student from school')
        card = paused['pending']
        assert card['budget_left_sec'] == pytest.approx(config.TURN_DEADLINE_SEC - paused['timings']['total_active_ms'] / 1000,
                                                        abs=.00002)
        ws = client.app.state.workspaces
        checkpoint = ws.graph.get_state(thread_config(ws.sessions[sid].thread_id))
        sandbox = Path(checkpoint.values['sandbox_path'])
        cleanup_stale_sandboxes(max_age_sec=-1)
        assert sandbox.is_file()
        assert client.post('/api/session').is_success and sid not in ws.sessions
        assert get(client, headers, 'session')['pending'] == card
        payload = {'decision': 'approve', **review_fields(card)}
        if invalidated == 'expired':
            with patch('web.api.time', return_value=card['expires'] + 1):
                assert client.post('/api/session/turns', headers=headers, json=payload).status_code == 409
        else:
            if invalidated == 'missing_sandbox':
                sandbox.unlink()
            if invalidated == 'readonly':
                monkeypatch.setenv('DB_MODE', 'read')
            out = turn(client, headers, **payload)
            if invalidated == 'readonly':
                assert out['pending'] is None and 'read-only' in out['last_failed_run']['error']
            else:
                assert out['stop_reason'] == ('stale_approval' if invalidated else 'completed')
    with closing(sqlite3.connect(school)) as db:
        assert db.execute('SELECT count(*) FROM students').fetchone() == (3 if invalidated else 2,)


if __name__ == '__main__':
    run_worker(sys.argv[1], Path(sys.argv[2]))
