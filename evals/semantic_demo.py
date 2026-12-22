"""Run the real Quarry graph on a synthetic SQLite fixture with replayed or live model replies."""
import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import config
from agent.graph import build_graph, pending_interrupt, thread_config
from agent.schemas import (IntentResult, PlanResult, ReadBoundary, ReadExplanation, ReadReview, ResponseResult,
                           SqlResult, Step)
from agent.state import new_turn_state
from db.manager import create_database

QUESTION = ("Which clients ordered more often in Q3 2026 than Q2 2026 but spent less? "
            "Show both quarters' order counts and spend in cents.")
CHOICES = ["Amount paid during each quarter", "Amount billed for orders placed during each quarter"]
EXPECTED = {"paid": ["Asha", 1, 2, 10000, 5000], "billed": ["Dev", 1, 2, 12000, 8000]}


def sql_for(meaning):
    cash = meaning == "paid"
    source = "receipts r JOIN orders o ON r.order_id = o.order_id" if cash else "orders o"
    clock = "r.paid_on" if cash else "o.ordered_on"
    value = "r.paid_cents" if cash else "o.billed_cents"

    def period_aggregates(date_column, amount, prefix):
        return ", ".join(
            f"SUM(CASE WHEN {date_column} >= '{start}' AND {date_column} < '{end}' "
            f"THEN {amount} ELSE 0 END) AS {prefix}{quarter}"
            for quarter, start, end in [(2, "2026-04-01", "2026-07-01"), (3, "2026-07-01", "2026-10-01")]
        )

    counts = period_aggregates("o.ordered_on", "1", "n")
    amounts = period_aggregates(clock, value, "v")
    return f"""WITH activity AS (SELECT o.client_id, {counts} FROM orders o GROUP BY o.client_id),
money AS (SELECT o.client_id, {amounts} FROM {source} GROUP BY o.client_id)
SELECT c.name, a.n2, a.n3, COALESCE(m.v2,0) AS spend_q2, COALESCE(m.v3,0) AS spend_q3
FROM clients c JOIN activity a ON c.client_id = a.client_id
LEFT JOIN money m ON m.client_id = c.client_id
WHERE a.n3 > a.n2 AND COALESCE(m.v3,0) < COALESCE(m.v2,0) ORDER BY c.client_id"""


class Replay:
    """Fixed model messages used solely for the repeatable trainer demonstration."""
    def __init__(self, meaning):
        self.meaning = meaning
        self.plans = self.queries = self.reviews = 0

    def with_structured_output(self, schema, **kwargs):
        owner = self

        class Call:
            def invoke(self, messages):
                return owner.reply(schema)
        return Call()

    def reply(self, schema):
        if schema is ReadBoundary:
            return ReadBoundary(same_result=True)
        if schema is IntentResult:
            return IntentResult(intent="needs_schema")
        if schema is PlanResult:
            self.plans += 1
            if self.plans == 1:
                return PlanResult(candidate_interpretations=CHOICES)
            cash = self.meaning == "paid"
            table, date, amount = ("receipts", "paid_on", "paid_cents") if cash else ("orders", "ordered_on", "billed_cents")
            return PlanResult(
                requested_entity="clients",
                steps=[Step(id=1, kind="sql", target_entity="clients", description="Compare order counts and confirmed spend per client for Q2 and Q3.")],
                read_requirements=[
                    {"quote": "ordered more often", "rule": "Q3 order count exceeds Q2 for the same client.",
                     "columns": [{"table": "orders", "column": "ordered_on"}]},
                    {"quote": "spent less", "rule": "The chosen measure falls during the same two quarters. Apply both conditions.",
                     "columns": [{"table": table, "column": date}, {"table": table, "column": amount}]}])
        if schema is SqlResult:
            self.queries += 1
            sql = sql_for(self.meaning)
            if self.queries == 1:
                sql = sql.replace("a.n3 > a.n2", "a.n3 < a.n2")
            return SqlResult(statements=[sql])
        if schema is ReadReview:
            self.reviews += 1
            wrong = self.reviews == 1
            return ReadReview(findings=[
                {"index": 1, "outcome": "repair" if wrong else "supported",
                 "detail": "Reverse the count comparison." if wrong else "Later order count is greater.",
                 "sql_fragment": "a.n3 < a.n2" if wrong else "a.n3 > a.n2"},
                {"index": 2, "outcome": "supported", "detail": "The selected amount falls.",
                 "sql_fragment": "COALESCE(m.v3,0) < COALESCE(m.v2,0)"}])
        if schema is ReadExplanation:
            return ReadExplanation()
        if schema is ResponseResult:
            return ResponseResult(message="Completed the comparison.")
        raise ValueError(f"Unexpected replay stage {schema.__name__}")


def run_case(meaning, live=False):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        with patch.multiple(config, WORKSPACE_DIR=root, SANDBOX_DIR=root / ".sandbox",
                            BACKUP_DIR=root / ".backups", TRASH_DIR=root / ".trash", OLAP_CACHE_DIR=root / ".olap_cache"):
            path = create_database("quarterly")
            with closing(sqlite3.connect(path)) as conn:
                conn.executescript(Path(__file__).with_name("fixtures").joinpath("semantic_spend.sql").read_text())
            replay = None if live else Replay(meaning)
            graph = build_graph(InMemorySaver(), replay)
            options = thread_config("trainer")
            graph.invoke(new_turn_state(QUESTION, "quarterly"), options)
            snapshot = graph.get_state(options)
            pending = pending_interrupt(snapshot)
            if not pending or pending.get("type") != "clarify":
                raise RuntimeError(f"Expected a clarification. Actual: {snapshot.values.get('final_message')}")
            print("Question:", *pending["questions"])
            # A live provider can reorder the options, so use a named response.
            choice = CHOICES[0 if meaning == "paid" else 1]
            graph.invoke(Command(resume=choice), options)
            state = graph.get_state(options).values
            rows = (state.get("results") or {}).get("rows", [])
            print(meaning, rows, "status:", state["status"])
            for event in state.get("evidence_ledger") or []:
                if event.get("source") == "semantic_review":
                    print("Review:", event["finding"])
            if state.get("subrequests") or state["status"] != "done" or rows != [EXPECTED[meaning]]:
                raise RuntimeError(str(state.get("last_error") or state.get("final_message") or rows))
            if replay and (replay.reviews != 2 or replay.queries != 2):
                raise RuntimeError("Expected one failed semantic check followed by a successful repair")
            return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--create-demo-db", type=Path, metavar="FILE", help="Create a new SQLite fixture for the UI")
    mode.add_argument("--live", action="store_true", help="Use your configured model and provider quota")
    args = parser.parse_args()
    if args.create_demo_db:
        path = args.create_demo_db
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb"):
            pass
        try:
            with closing(sqlite3.connect(path)) as conn:
                conn.executescript(Path(__file__).with_name("fixtures").joinpath("semantic_spend.sql").read_text())
        except Exception:
            path.unlink()
            raise
        print("Created", path)
        raise SystemExit(0)
    print("Live model" if args.live else "Offline replay of model replies; database and graph are real")
    for interpretation in EXPECTED:
        run_case(interpretation, args.live)
