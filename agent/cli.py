import argparse
import getpass

import config
from agent.hitl import approval_from_card
from db.sandbox import cleanup_stale_sandboxes
from web.session import Workspaces, prepare_turn


def _print_grid(grid_data: dict, *, heading: str | None = None) -> None:
    cols = grid_data.get("columns") or []
    rows = grid_data.get("rows") or []
    if heading:
        print(f"\n[{heading}]")
    if not cols:
        return
    print(" | ".join(cols))
    if not rows:
        print("(0 rows)")
        return
    for row in rows[:20]:
        print(" | ".join("NULL" if value is None else str(value) for value in row))
    if len(rows) > 20 or grid_data.get("truncated"):
        print("Showing the first 20 rows.")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description='Quarry DB SQLite workspace')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--session', help='Resume this CLI session')
    selection.add_argument('--new', action='store_true', help='Start a separate investigation')
    args = parser.parse_args(argv)
    cleanup_stale_sandboxes()
    owner = 'cli:' + getpass.getuser()
    manager = Workspaces(store_path=config.WORKSPACE_DIR / '.cli-sessions.sqlite')
    try:
        sessions = manager.list_summaries(owner, strict=True)
        sid = args.session or (sessions[0]['id'] if sessions and not args.new else None)
        session = manager.find(sid, owner, strict=True) if sid else manager.create(owner_id=owner)
        if session is None:
            parser.error('Unknown CLI session.')
        print(f'Quarry DB · session {session.session_id}. Type /quit to leave and resume later.')
        while True:
            if session.worker:
                session.worker.result()
            elif session.busy:
                print('This session is running in another process.')
                return
            card = session.pending
            decision = approval = None
            if card and card['type'] == 'confirm':
                print(f"Review {card['database']}, revision {card['revision'] + 1}, #{card['plan_hash']}: {card['warning']}")
                for item in card['actions'] + card['statements'] + card['effects'] + card['warnings']:
                    print(' ', item)
                text = input('Type /approve, /cancel, or enter feedback › ').strip()
                if text == '/approve':
                    decision, approval, text = 'approve', approval_from_card(card, session.owner_id), ''
            elif card:
                print('\n'.join(card['questions']))
                text = input('Answer or /cancel › ').strip()
            else:
                if session.messages and session.messages[-1]['role'] == 'assistant':
                    print(session.messages[-1]['text'])
                    run = session.run_history[-1] if session.run_history else {}
                    for grid in run.get('result_sets') or [run.get('result') or {}]:
                        _print_grid(grid, heading=grid.get('name'))
                    for warning in run.get('warnings') or []:
                        print('Warning:', warning)
                    if run.get('stop_reason') not in (None, 'completed'):
                        print('Stopped:', run['stop_reason'])
                text = input(f"\n{session.active_db or 'workspace'} › ").strip()
            if text == '/quit':
                return
            if card and text == '/cancel':
                decision, text = 'cancel', ''
            if text or decision:
                with session.lock:
                    event, display = prepare_turn(session, decision, text, approval=approval)
                    manager.submit(session, event, display)
    except (EOFError, KeyboardInterrupt):
        print()
    finally:
        manager.close()


if __name__ == "__main__":
    main()
