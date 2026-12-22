"""Seven live HTTP checks. Use a new, empty loopback PostgreSQL 16 database named quarry_parity_*.

Start the candidate API on loopback with the same DATABASE_URL, a disposable WORKSPACE_DIR,
QUARRY_DEPLOYMENT=local, QUARRY_AUTH_MODE=local, DB_SCHEMA=agent_data, DB_MODE=readwrite,
QUARRY_NEW_FLOW=1 and one worker. Build frontend/dist first. This runner seeds the fixture once.
"""
import argparse
import json
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import urlsplit
from urllib.request import urlopen

import psycopg

import config
from db.backends.postgres_backend import TARGET
from db.supabase import get_mode, get_url
from evals.classroom_lab import QUESTION, EXPECTED
from evals.hard_query_accuracy import _api, _turn


def seed(conn):
    fixture = Path(__file__).with_name('fixtures') / 'classroom_campus.sql'
    with conn.transaction():
        conn.execute('CREATE SCHEMA agent_data')  # An existing fixture or application schema is never reused.
        conn.execute('SET LOCAL search_path = agent_data')
        conn.execute(fixture.read_text().removeprefix('PRAGMA foreign_keys = ON;'))
        conn.execute("CREATE TABLE films(id integer PRIMARY KEY, title text NOT NULL); "
                     "INSERT INTO films VALUES (1,'Blue (1994)'),(2,'Red (1994)'),(3,'Gold (1995)')")
    glossary = config.WORKSPACE_DIR / 'trusted_metrics.json'
    with glossary.open('x', encoding='utf-8') as stream:
        json.dump([{'database': TARGET, 'term': 'release year', 'aliases': ['released in'],
                    'formula': "films.title LIKE '%(YYYY)'", 'notes': 'The final (YYYY) in films.title is the release year.'}], stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', required=True)
    base = parser.parse_args().base_url.rstrip('/')
    local = {'localhost', '127.0.0.1', '::1'}
    if (urlsplit(base).hostname not in local or urlsplit(get_url()).hostname not in local
            or get_mode() != 'readwrite' or not config.NEW_FLOW):
        parser.error('Use a local candidate and a disposable local readwrite parity database.')
    results = []
    with psycopg.connect(get_url(), autocommit=True) as conn:
        if (conn.info.server_version // 10000 != 16 or not conn.info.dbname.startswith('quarry_parity_')
                or conn.execute("SELECT EXISTS(SELECT FROM information_schema.tables WHERE table_schema='public')").fetchone()[0]):
            parser.error('Expected a new quarry_parity_* database on PostgreSQL 16.')
        seed(conn)

        def session():
            sid = _api(base, 'POST', '/api/session', body={})['id']
            selected = _api(base, 'PUT', '/api/session/source', sid, {'backend': 'postgres'})
            assert selected['active_db'] == TARGET
            return sid

        def check(name, exercise):
            try:
                details = exercise()
                ok = details.pop('ok')
            except Exception as exc:
                ok, details = False, {'error': str(exc)[:300]}
            record = {'check': name, 'pass': bool(ok), **details}
            results.append(record)
            print(json.dumps(record, default=str), flush=True)

        def ask(text, predicate):
            view = _turn(base, session(), text)
            run = (view.get('run_history') or [{}])[-1]
            pending = view.get('pending') or {}
            rows = [tuple(row) for row in (run.get('result') or {}).get('rows', [])]
            return {'ok': predicate(run, pending, rows), 'status': run.get('execution_status'),
                    'stop': run.get('stop_reason'), 'error': run.get('error'), 'questions': pending.get('questions'),
                    'sql': run.get('validated_sql'), 'rows': rows[:5]}

        def rows_equal(expected):
            return lambda run, pending, rows: (not pending and run.get('status') == 'done'
                                               and run.get('resolved_source') == TARGET and rows == expected)

        def frontend():
            with urlopen(base + '/', timeout=5) as response:
                return {'ok': response.status == 200 and 'id="root"' in response.read().decode()}

        def write():
            sid = session()
            view = _turn(base, sid, 'Delete the inspection with check_id 104 from inspections.')
            preview = view.get('pending') or {}
            def ids():
                return [row[0] for row in conn.execute('SELECT check_id FROM agent_data.inspections ORDER BY check_id')]
            if (preview.get('type') != 'confirm' or preview.get('database') != TARGET or ids() != [101, 102, 103, 104]
                    or 'DELETE on inspections: 1 row' not in (preview.get('effects') or [])):
                return {'ok': False, 'stage': 'preview', 'pending_type': preview.get('type'),
                        'questions': preview.get('questions'), 'sql': preview.get('statements'),
                        'stop': view.get('stop_reason'), 'ids': ids()}
            backups = set(config.BACKUP_DIR.glob('*'))
            _api(base, 'POST', '/api/session/turns', sid, {'decision': 'approve', 'interrupt_id': preview['id'],
                 'database': TARGET, 'plan_hash': preview['plan_hash'], 'revision': preview['revision']})
            deadline = monotonic() + 65
            while _api(base, 'GET', '/api/session/activity', sid)['busy']:
                if monotonic() >= deadline:
                    raise TimeoutError('Approval did not settle.')
                sleep(0.2)
            run = _api(base, 'GET', '/api/session', sid)['run_history'][-1]
            committed = run['status'] == 'done' and ids() == [101, 102, 103]
            backup = any(p.is_file() and p.stat().st_size for p in set(config.BACKUP_DIR.glob('*')) - backups)
            return {'ok': committed and backup, 'preview_rolled_back': True, 'committed': committed,
                    'backup_artifact': backup, 'sql': run.get('validated_sql'), 'ids': ids()}

        check('frontend', frontend)
        check('count', lambda: ask('How many rows are in bookings?', rows_equal([(3,)])))
        check('ambiguous ranking', lambda: ask('Which lab is the best?', lambda _, p, __:
              p.get('type') == 'clarify' and any(word in ' '.join(p.get('questions', [])).lower()
                                                 for word in ('best', 'metric', 'measure', 'rank', 'criterion'))))
        check('glossary release year', lambda: ask('How many films were released in 1994?', rows_equal([(2,)])))
        check('zero-fill independent branches', lambda: ask(QUESTION, rows_equal(EXPECTED)))
        check('missing fact abstention', lambda: ask('What is the measured air humidity in each lab?',
              lambda r, p, rows: not p and not rows and r.get('execution_status') == 'cannot_answer'))
        check('HITL delete and backup', write)
    passed = sum(record['pass'] for record in results)
    print(json.dumps({'total': len(results), 'passed': passed}), flush=True)
    return int(passed != 7)


if __name__ == '__main__':
    raise SystemExit(main())
