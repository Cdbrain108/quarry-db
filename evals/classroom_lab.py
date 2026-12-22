"""Compare a human reference calculation with a real Quarry turn on a second schema."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langgraph.checkpoint.memory import InMemorySaver
from agent.graph import build_graph, thread_config, pending_interrupt
from agent.state import new_turn_state
from db.class_profile import prepare, describe, value_hits
import config

QUESTION = ("For every lab on the south campus, including those with no bookings, return lab name, "
            "total booked minutes and inspection count. Use zero for missing activity. Sort by lab name.")
EXPECTED = [("Maple", 0, 1), ("Orchid", 60, 3)]
BAD = """SELECT l.name, COALESCE(SUM(b.minutes),0), COUNT(i.check_id)
FROM labs l LEFT JOIN bookings b ON b.lab_id=l.lab_id
LEFT JOIN inspections i ON i.lab_id=l.lab_id
WHERE l.campus='South' GROUP BY l.lab_id, l.name ORDER BY l.name"""
REFERENCE = """WITH booked AS (
    SELECT lab_id, SUM(minutes) AS minutes FROM bookings GROUP BY lab_id
), checked AS (
    SELECT lab_id, COUNT(*) AS checks FROM inspections GROUP BY lab_id
)
SELECT l.name, COALESCE(b.minutes,0), COALESCE(i.checks,0)
FROM labs l LEFT JOIN booked b ON b.lab_id=l.lab_id
LEFT JOIN checked i ON i.lab_id=l.lab_id
WHERE l.campus='South' ORDER BY l.name"""


def seed(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb"):
        pass
    try:
        with closing(sqlite3.connect(path)) as conn:
            conn.executescript(Path(__file__).with_name("fixtures").joinpath("classroom_campus.sql").read_text())
    except Exception:
        path.unlink()
        raise


def ask(question):
    graph = build_graph(InMemorySaver())
    options = thread_config("classroom")
    graph.invoke(new_turn_state(question, "campus"), options)
    snap = graph.get_state(options)
    if pending := pending_interrupt(snap):
        raise RuntimeError(f"Unexpected clarification for explicit test question: {pending.get('questions')}")
    state = snap.values
    result = state.get("results") or {}
    rows = [tuple(row) for row in result.get("rows", [])]
    calls = state["telemetry"]["counters"]["actual_model_requests"]
    print("Agent status:", state["status"], "| Actual provider calls:", calls)
    print("Agent SQL:", state.get("step_sql"))
    print("Agent rows:", rows)
    if state["status"] != "done":
        raise RuntimeError(state.get("cannot_do_reason") or state.get("last_error") or state.get("final_message"))
    return rows, calls


def run(live=False):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        with patch.multiple(config, WORKSPACE_DIR=root, SANDBOX_DIR=root/".sandbox", BACKUP_DIR=root/".backups",
                            TRASH_DIR=root/".trash", OLAP_CACHE_DIR=root/".olap_cache"):
            path = root/"campus.db"
            seed(path)
            schema = prepare(path, [("labs","campus")])
            describe(schema)
            print("Stored value matches:", value_hits(path, schema, QUESTION))
            rows, calls = ask("How many rows are in bookings?")
            if rows != [(3,)] or calls:
                raise RuntimeError("The exact count fast path missed the expected result or used a provider.")
            print("Class question:", QUESTION)
            with closing(sqlite3.connect(path)) as conn:
                print("Naive SQL result:", conn.execute(BAD).fetchall())
                expected = conn.execute(REFERENCE).fetchall()
                if expected != EXPECTED:
                    raise RuntimeError("Hand-calculated answer disagrees with reference SQL.")
                print("Reference SQL result:", expected)
                if live:
                    rows, _ = ask(QUESTION)
                    if rows != expected:
                        raise RuntimeError("Live result differed from reference")
                conn.execute("INSERT INTO inspections VALUES (105,1)")
                conn.commit()
                after = conn.execute(REFERENCE).fetchall()
                if after != [("Maple",0,1),("Orchid",60,4)]:
                    raise RuntimeError("An extra inspection must leave booked minutes unchanged.")
                print("Reference after one extra inspection:", after)
                if live:
                    rows, _ = ask(QUESTION)
                    if rows != after:
                        raise RuntimeError("Live result failed the extra-inspection check")
            print("Passed:", "live agent on both fixture states" if live else "real count and independent reference checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--live", action="store_true", help="Also run two real model-backed analytical questions.")
    group.add_argument("--create-demo-db", type=Path, metavar="PATH", help="Create an unused SQLite file for the web UI.")
    args = parser.parse_args()
    if args.create_demo_db:
        seed(args.create_demo_db)
        print("Created", args.create_demo_db)
    else:
        run(args.live)
