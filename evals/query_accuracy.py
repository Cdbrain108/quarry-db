"""Score the live LangGraph against reference answers on an isolated SQLite database."""

import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import config
from agent.graph import build_graph, pending_interrupt, thread_config
from agent.state import new_turn_state
from db.manager import create_database


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    reference_sql: str | None = None
    ordered: bool = False
    clarification_reply: str | None = None


CASES = (
    Case(
        "heaviest", "List shipment_id and weight_kg for the two heaviest shipments, heaviest first.",
        "SELECT shipment_id, weight_kg FROM shipments ORDER BY weight_kg DESC LIMIT 2", ordered=True,
    ),
    Case(
        "lightest", "Give me the shipment_id and weight_kg of the two lightest shipments, lightest first.",
        "SELECT shipment_id, weight_kg FROM shipments ORDER BY weight_kg ASC LIMIT 2", ordered=True,
    ),
    Case(
        "by_depot", "For each depot, show its name followed by the total and average weight_kg of its shipments.",
        "SELECT depot, SUM(weight_kg), AVG(weight_kg) FROM shipments GROUP BY depot",
    ),
    Case(
        "leading_depot", "Return the depot and its total weight_kg for the one depot that shipped the most weight.",
        "SELECT depot, SUM(weight_kg) FROM shipments GROUP BY depot ORDER BY SUM(weight_kg) DESC LIMIT 1",
    ),
    Case(
        "filtered", "Show just the shipment_id of each shipment with weight_kg over 35 in the shipments table.",
        "SELECT shipment_id FROM shipments WHERE weight_kg > 35",
    ),
    Case("ambiguous_volume", "What was our shipment volume?"),
    Case("clarified_volume", "What was our shipment volume?", "SELECT SUM(weight_kg) FROM shipments",
         clarification_reply="Let's go with the second one, please."),
)

VOLUME_OPTIONS = (("Shipment count", "COUNT", "*"), ("Total weight", "SUM", "weight_kg"))


def seed_dispatch(directory: Path) -> Path:
    path = create_database("dispatch")
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("CREATE TABLE shipments(shipment_id INTEGER PRIMARY KEY, depot TEXT, weight_kg INTEGER)")
        # The heaviest single shipment and the highest combined weight belong to different depots.
        connection.executemany("INSERT INTO shipments VALUES (?, ?, ?)", [
            (31, "Oak", 6), (14, "Elm", 42), (27, "Oak", 19), (52, "Ash", 70), (42, "Elm", 38),
            (18, "Oak", 35),
        ])
    metrics = [
        {"database": "dispatch", "name": "shipment volume", "label": label,
         "aggregates": [{"table": "shipments", "column": column, "function": function}]}
        for label, function, column in VOLUME_OPTIONS
    ]
    (directory / "trusted_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    return path


def grade(case, reference, state, pending):
    if pending:
        labels = {option["label"] for option in pending.get("choices", [])}
        if (case.reference_sql is None and pending.get("type") == "clarify"
                and {label for label, _, _ in VOLUME_OPTIONS} <= labels and not state.get("step_sql")):
            return "correct_clarification"
        return "unexpected_interrupt"
    if state.get("status") != "done":
        return "failed"
    grids = (state.get("results") or {}).get("result_sets") or []
    if (reference is None or len(grids) != 1 or grids[0].get("truncated")
            or state.get("execution_status") not in {"done", "zero_row_success"}):
        return "wrong_done"
    width, expected = reference
    if len(grids[0]["columns"]) != width:
        return "wrong_done"
    actual = [tuple(row) for row in grids[0]["rows"]]
    matches = actual == expected if case.ordered else Counter(actual) == Counter(expected)
    return "correct_answer" if matches else "wrong_done"


def run_case(case: Case, directory: Path, llm=None) -> dict:
    with patch.multiple(config, WORKSPACE_DIR=directory, SANDBOX_DIR=directory / ".sandbox",
                        BACKUP_DIR=directory / ".backups", TRASH_DIR=directory / ".trash",
                        OLAP_CACHE_DIR=directory / ".olap_cache"):
        path = seed_dispatch(directory)
        reference = None
        if case.reference_sql:
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
                cursor = connection.execute(case.reference_sql)
                reference = len(cursor.description), cursor.fetchall()
        graph = build_graph(InMemorySaver(), llm)
        options = thread_config(case.name)
        graph.invoke(new_turn_state(case.question, "dispatch"), options)
        snapshot = graph.get_state(options)
        state, pending = snapshot.values, pending_interrupt(snapshot)
        missing_choice = False
        if case.clarification_reply:
            offered = [item["label"] for item in (pending or {}).get("choices", [])]
            if pending and pending.get("type") == "clarify" and offered == [label for label, _, _ in VOLUME_OPTIONS]:
                graph.invoke(Command(resume=case.clarification_reply), options)
                snapshot = graph.get_state(options)
                state, pending = snapshot.values, pending_interrupt(snapshot)
            else:
                missing_choice = True
        outcome = grade(case, reference, state, pending)
        if missing_choice and outcome == "correct_answer":
            outcome = "missed_clarification"
        report = {"case": case.name, "outcome": outcome, "model_calls": state["model_calls"],
                  "route": state.get("model_route"), "stop_reason": state.get("stop_reason")}
        if outcome == "wrong_done":
            report.update(expected=reference[1] if reference else "clarification",
                          returned=[grid["rows"] for grid in (state.get("results") or {}).get("result_sets", [])],
                          sql=state.get("step_sql", []))
        if pending:
            report["questions"] = pending.get("questions", [])
        return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=1, help="Number of independent trials per question")
    parser.add_argument("--case", choices=[case.name for case in CASES], action="append",
                        help="Run only this case (repeatable)")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    counts = Counter()
    for trial in range(1, args.runs + 1):
        for case in CASES:
            if args.case and case.name not in args.case:
                continue
            try:
                with TemporaryDirectory(prefix="quarry-query-eval-") as temporary:
                    report = run_case(case, Path(temporary).resolve())
            except Exception as error:
                report = {"case": case.name, "outcome": "failed", "error_type": type(error).__name__}
            print(json.dumps({"trial": trial, **report}), flush=True)
            counts[report["outcome"]] += 1
    total = sum(counts.values())
    correct = counts["correct_answer"] + counts["correct_clarification"]
    print(json.dumps({"total": total, "correct": correct, "wrong_done": counts["wrong_done"],
                      "accuracy": correct / total, "outcomes": dict(counts)}))
    return int(correct != total)


if __name__ == "__main__":
    raise SystemExit(main())
