from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent.graph import build_graph, discard_thread, pending_interrupt, thread_config
from agent.nodes.confirm import APPROVE_TEXT, REJECT_TEXT
from agent.state import new_turn_state
from db.sandbox import cleanup_stale_sandboxes


def main() -> None:
    cleanup_stale_sandboxes()
    graph = build_graph(InMemorySaver())
    options = thread_config(uuid4().hex)
    active = None
    print("Quarry DB · SQLite workspace. Type /quit to exit.")
    try:
        while True:
            request = input(f"\n{active or 'workspace'} › ").strip()
            if request == "/quit":
                break
            if not request:
                continue
            graph.invoke(new_turn_state(request, active), options)
            snapshot = graph.get_state(options)
            while pending := pending_interrupt(snapshot):
                if pending["type"] == "clarify":
                    for index, question in enumerate(pending["questions"], 1):
                        print(f"{index}. {question}")
                    answer = input("Answer (or cancel) › ").strip()
                else:
                    print(f"Review the verified plan for {pending['database']}: {pending['warning']}")
                    for item in pending["actions"] + pending["statements"] + pending["effects"] + pending["warnings"]:
                        print(" ", item)
                    while (answer := input("Approve / reject / cancel › ").strip().lower()) not in APPROVE_TEXT | REJECT_TEXT | {"cancel", "/quit"}:
                        print("Choose approve, reject, or cancel.")
                    if answer in REJECT_TEXT:
                        answer = {"approved": False, "feedback": input("Revision feedback (optional) › ").strip()}
                if answer == "/quit":
                    return
                graph.invoke(Command(resume=answer), options)
                snapshot = graph.get_state(options)
            state = snapshot.values
            print(state["final_message"])
            active = state["active_db"]
            result = state.get("results") or {}
            if result.get("columns"):
                print(" | ".join(result["columns"]))
                for row in result["rows"][:20]:
                    print(" | ".join("NULL" if value is None else str(value) for value in row))
                if len(result["rows"]) > 20 or result["truncated"]:
                    print("Showing the first 20 rows.")
            for warning in state.get("warnings", []):
                print("Warning:", warning)
            if state["status"] == "failed":
                for statement in state.get("current_sql", []):
                    print("Last SQL:", statement)
    except (EOFError, KeyboardInterrupt):
        print()
    finally:
        discard_thread(graph, options)


if __name__ == "__main__":
    main()
