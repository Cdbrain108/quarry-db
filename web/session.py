import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from time import monotonic, time
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent.graph import build_graph, discard_thread, pending_interrupt, thread_config
from agent.state import new_turn_state
from db.sandbox import drop_sandbox


STAGES = {
    "intent_check": "Understanding the request",
    "inspect_env": "Reading schemas & discovering tables",
    "planner": "Planning the steps",
    "prepare_sandbox": "Preparing safe execution",
    "generate_sql": "Drafting SQL",
    "static_check": "AST & Dialect Guardian check",
    "sandbox_run": "Running & measuring impact",
    "risk_gate": "Volume & Isolation Guardians check",
    "execute_real": "Executing verified plan",
    "respond": "Preparing the result",
}


@dataclass
class Workspace:
    session_id: str = field(default_factory=lambda: uuid4().hex)
    thread_id: str = field(default_factory=lambda: uuid4().hex)
    title: str = "New investigation"
    backend: str = "sqlite"
    active_db: str | None = None
    selected_context: dict[str, list[str]] = field(default_factory=dict)
    messages: list = field(default_factory=list)
    graph_messages: list = field(default_factory=list)
    pending: dict | None = None
    last_turn_id: str | None = None
    last_run: dict | None = None
    argus_report: dict | None = None
    activity: list[str] = field(default_factory=list)
    busy: bool = False
    touched: float = field(default_factory=monotonic)
    updated_at: float = field(default_factory=time)
    lock: Lock = field(default_factory=Lock)

    def view(self):
        return {
            "id": self.session_id,
            "title": self.title,
            "backend": self.backend,
            "active_db": self.active_db,
            "selected_context": {k: list(v) for k, v in self.selected_context.items()},
            "messages": self.messages[:],
            "pending": self.pending,
            "last_run": self.last_run,
            "argus_report": self.argus_report,
            "activity": self.activity[:],
            "busy": self.busy,
        }

    def summary(self):
        return {
            "id": self.session_id,
            "title": self.title,
            "backend": self.backend,
            "active_db": self.active_db,
            "selected_context": {k: list(v) for k, v in self.selected_context.items()},
            "message_count": len(self.messages),
            "has_result": bool(self.last_run),
            "has_argus": bool(self.argus_report),
            "busy": self.busy,
            "updated_at": self.updated_at,
        }

    def add_message(self, role, text, **extra):
        self.messages.append({"role": role, "text": text, **extra})
        del self.messages[:-40]
        self.updated_at = time()
        if role == "user" and self.title == "New investigation" and text.strip():
            clean = " ".join(text.strip().split())
            self.title = clean[:46] + ("…" if len(clean) > 46 else "")


class Workspaces:
    def __init__(self, llm=None):
        self.llm = llm
        self.graph = build_graph(InMemorySaver(), llm)
        self.executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="quarry")
        self.sessions: dict[str, Workspace] = {}
        self.lock = Lock()

    def create(self, *, title: str | None = None, backend: str = "sqlite", active_db: str | None = None):
        with self.lock:
            for key, session in list(self.sessions.items()):
                if session.lock.acquire(blocking=False):
                    try:
                        if not session.busy and monotonic() - session.touched > 7200 and len(self.sessions) > 32:
                            discard_thread(self.graph, thread_config(session.thread_id))
                            del self.sessions[key]
                    finally:
                        session.lock.release()
            if len(self.sessions) >= 96:
                return None
            session = Workspace(
                title=title or "New investigation",
                backend=backend,
                active_db=active_db,
            )
            self.sessions[session.session_id] = session
            return session

    def list_summaries(self):
        with self.lock:
            items = list(self.sessions.values())
        items.sort(key=lambda s: s.updated_at, reverse=True)
        return [s.summary() for s in items]

    def find(self, key):
        with self.lock:
            session = self.sessions.get(key)
            if session is not None:
                session.touched = monotonic()
            return session

    def delete(self, key):
        with self.lock:
            session = self.sessions.pop(key, None)
        if session is None:
            return False
        with session.lock:
            if not session.busy:
                discard_thread(self.graph, thread_config(session.thread_id))
        return True

    def clear(self, session):
        discard_thread(self.graph, thread_config(session.thread_id))
        session.thread_id = uuid4().hex
        session.title = "New investigation"
        session.messages.clear()
        session.graph_messages.clear()
        session.pending = session.last_run = session.argus_report = None
        session.last_turn_id = None
        session.activity.clear()
        session.updated_at = time()

    def submit(self, session, graph_input, display):
        session.busy = True
        session.activity = ["Reading your request"]
        if session.pending and session.pending["type"] == "clarify":
            session.add_message("assistant", "\n".join(session.pending["questions"]))
        session.pending = None
        session.add_message("user", display)
        self.executor.submit(self.run, session, graph_input)

    def run(self, session, graph_input):
        options = thread_config(session.thread_id)
        try:
            provider = None
            for update in self.graph.stream(graph_input, options, stream_mode="updates"):
                with session.lock:
                    for node, changes in update.items():
                        if node not in STAGES:
                            continue
                        route = (changes or {}).get("model_route")
                        if route and route != provider:
                            provider = route
                            session.activity.append(f"Model provider · {route}")
                        session.activity.append(STAGES[node])
            snapshot = self.graph.get_state(options)
            with session.lock:
                if pending := pending_interrupt(snapshot):
                    session.pending = {**pending, "id": uuid4().hex}
                else:
                    self.finish(session, snapshot.values)
                    discard_thread(self.graph, options)
        except Exception as exc:
            logging.getLogger(__name__).exception("Unexpected agent workflow error")
            snapshot = self.graph.get_state(options)
            with session.lock:
                if snapshot.values.get("status") == "done" and snapshot.values.get("results") is not None:
                    self.finish(session, snapshot.values)
                else:
                    detail = str(exc).strip() or type(exc).__name__
                    err_msg = (
                        f"I ran into an unexpected error ({type(exc).__name__}: {detail[:240]}). "
                        "No changes were made to your live database. You can retry the request or try `Show tables`."
                    )
                    user_msg = next((m["text"] for m in reversed(session.messages) if m.get("role") == "user"), "")
                    session.graph_messages = (
                        session.graph_messages
                        + [{"role": "user", "content": user_msg}, {"role": "assistant", "content": err_msg}]
                    )[-16:]
                    session.add_message(
                        "assistant",
                        err_msg,
                        status="failed",
                    )
                discard_thread(self.graph, options)
        finally:
            with session.lock:
                session.busy = False
                session.updated_at = time()

    @staticmethod
    def finish(session, state):
        success = state["status"] == "done"
        statements = state.get("step_sql", []) if success else state.get("current_sql") or state.get("step_sql", [])
        session.graph_messages = state.get("messages", [])
        session.active_db = state["active_db"]
        session.add_message(
            "assistant",
            state.get("final_message") or "Finished the request.",
            status=state["status"],
            sql=statements,
            warnings=state.get("warnings", []),
            guardian_report=state.get("guardian_report"),
        )
        result = state.get("results")
        if statements or result is not None:
            session.last_run = {
                "database": state.get("target_db"),
                "request": state["user_request"],
                "result": result,
                "sql": statements,
                "status": state["status"],
                "changed_tables": state.get("changed_tables", {}),
                "federated_dbs": state.get("federated_dbs", []),
                "auto_discovered": bool(state.get("auto_discovered")),
                "guardian_report": state.get("guardian_report"),
            }
            session.argus_report = None
        elif state.get("db_action") == "create":
            session.last_run = None
            session.argus_report = None

    def close(self):
        self.executor.shutdown(wait=True)
        for session in self.sessions.values():
            snapshot = self.graph.get_state(thread_config(session.thread_id))
            if path := snapshot.values.get("sandbox_path"):
                drop_sandbox(Path(path))


def prepare_turn(session, decision, text, *, selected_tables=None, selected_context=None, auto_discover=False):
    if not session.pending:
        state = new_turn_state(
            text,
            session.active_db,
            session.backend,
            selected_tables=selected_tables,
            selected_context=selected_context,
            auto_discover=auto_discover,
        )
        return {**state, "messages": session.graph_messages}, text
    if session.pending["type"] == "clarify":
        return Command(resume=decision or text), "Cancelled the request." if decision else text
    if decision == "approve":
        return Command(resume={"approved": True}), "Approved the plan."
    if decision == "cancel":
        return Command(resume={"approved": False, "cancelled": True}), "Cancelled the request."
    return Command(resume={"approved": False, "feedback": text}), text or "Requested a revision."
