import logging

import streamlit as st
from langgraph.types import Command

import config
from agent.graph import discard_thread, pending_interrupt, thread_config
from agent.nodes.confirm import APPROVE_TEXT, REJECT_TEXT
from agent.state import new_turn_state
from ui.cache import invalidate
from ui.styles import svg_image

PROGRESS = {
    "intent_check": "Interpreting your request", "inspect_env": "Reading the workspace schema",
    "planner": "Planning the database steps", "prepare_sandbox": "Preparing an isolated SQLite copy",
    "generate_sql": "Drafting SQLite SQL", "static_check": "Checking statement scope and risk",
    "sandbox_run": "Testing on the sandbox copy", "risk_gate": "Reviewing the verified impact",
    "execute_real": "Running the verified plan", "respond": "Preparing the result",
}
POSTGRES_PROGRESS = {
    **PROGRESS, "prepare_sandbox": "Reading the Supabase schema",
    "generate_sql": "Drafting PostgreSQL SQL", "sandbox_run": "Testing in a rollback transaction",
}
CHAT_ICON = """<svg xmlns="http://www.w3.org/2000/svg" width="21" height="21" viewBox="0 0 24 24" fill="none" aria-hidden="true">
<path d="M5 5h14a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-7l-5 4v-4H5a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2Z"
 stroke="currentColor" stroke-width="1.5"/><path d="m8 9 2 2-2 2m5 0h3" stroke="currentColor" stroke-width="1.5"
 stroke-linecap="round" stroke-linejoin="round"/></svg>"""


def sql_text(statements: list[str]) -> str:
    return "\n\n".join(sql.rstrip().rstrip(";") + ";" for sql in statements)


def show_message(entry: dict) -> None:
    with st.chat_message(entry["role"], avatar=":material/auto_awesome:" if entry["role"] == "assistant" else ":material/person:"):
        if entry.get("status") == "failed":
            st.error(entry["content"], icon=":material/error:")
        else:
            st.markdown(entry["content"] if entry["role"] == "assistant" else entry["content"].replace("\n", "  \n"))
        if entry.get("sql"):
            with st.expander("SQL used" if entry.get("status") == "done" else "Inspect SQL"):
                st.code(sql_text(entry["sql"]), language="sql")
        for warning in entry.get("warnings", []):
            st.warning(warning, icon=":material/info:")


def approval_card(pending: dict) -> None:
    with st.container(border=True):
        preview_label = "ROLLBACK PREVIEW" if pending.get("backend") == "postgres" else "SANDBOX VERIFIED"
        st.html(f'<div class="db-confirm"><span class="db-step-label">{preview_label}</span><br>'
                '<strong>Review before applying</strong></div>')
        st.caption(f"Target database · {pending['database']}")
        st.caption(pending["warning"])
        for action in pending["actions"]:
            st.text(action)
        if pending["statements"]:
            st.code(sql_text(pending["statements"]), language="sql")
        for effect in pending["effects"]:
            st.markdown(f"- {effect}")
        for warning in pending["warnings"]:
            st.warning(warning)
        feedback_key = f"feedback-{st.session_state.pending_number}"
        st.text_input("Revision feedback (optional)", key=feedback_key, max_chars=4000,
                      placeholder="Tell the agent what to change")

        def reject_plan():
            feedback = st.session_state[feedback_key]
            queue(feedback or "Rejected the plan.", {"approved": False, "feedback": feedback})

        approve, reject = st.columns(2)
        approve.button("Approve", type="primary", icon=":material/check:", width="stretch",
                       on_click=queue, args=("Approved the plan.", {"approved": True}))
        reject.button("Reject", icon=":material/close:", width="stretch", on_click=reject_plan)


def queue(text: str, decision=None) -> None:
    st.session_state.update(queued=(text, decision), studio_open=True, composer_hint=None)


def draw_chat():
    session = st.session_state
    busy = session.queued is not None
    pending = session.pending_interrupt
    with st.container(key="studio-transcript", border=False, autoscroll=True, height=320):
        if not session.messages and not busy:
            st.html(f'<div class="studio-chat-empty"><span class="studio-panel-icon">{svg_image(CHAT_ICON)}</span>'
                    '<h3>Start a conversation</h3>'
                    '<p>Ask a question about your data, or describe a change you’d like to make.</p></div>')
            draw_suggestions()
        for entry in session.messages:
            show_message(entry)
        if busy:
            show_message({"role": "user", "content": session.queued[0]})
        elif pending and pending["type"] == "clarify":
            show_message({"role": "assistant", "content": "\n".join(
                f"{index}. {question}" for index, question in enumerate(pending["questions"], 1))})
        elif pending and pending["type"] == "confirm":
            approval_card(pending)
        if session.trace and not busy:
            with st.expander("Last run activity", icon=":material/timeline:"):
                st.text("\n".join(session.trace))
        return st.container()


def submit_composer() -> None:
    session = st.session_state
    text = (session.get("studio-prompt") or "").strip()
    if not text or session.queued is not None:
        return
    decision = None
    pending = session.pending_interrupt
    if pending and pending["type"] == "confirm":
        decision = text.lower().rstrip(".!?")
        if decision not in APPROVE_TEXT | REJECT_TEXT | {"cancel"}:
            session.composer_hint = "Use Approve or Reject above. Add revision feedback in the review card."
            return
    queue(text, decision)


def draw_composer() -> None:
    session = st.session_state
    pending = session.pending_interrupt
    source = "Supabase" if session.backend == "postgres" else "SQLite"
    placeholder = ("Reply to the question…" if pending and pending["type"] == "clarify" else
                   "Approve, reject, or cancel…" if pending else f"Ask about {source}…")
    if hint := session.get("composer_hint"):
        st.info(hint)
    st.chat_input(placeholder, key="studio-prompt", disabled=session.queued is not None, max_chars=4000,
                  height="content" if session.studio_open else 112, on_submit=submit_composer)


def draw_suggestions() -> None:
    prompts = [("Show tables", ":material/table_view:")]
    if st.session_state.backend == "sqlite":
        prompts.append(("List my databases", ":material/dns:"))
    with st.container(key="suggestions", horizontal=True, horizontal_alignment="center", gap="xsmall"):
        for label, icon in prompts:
            st.button(label, icon=icon, on_click=queue, args=(label,))


def run_queued(graph) -> None:
    session = st.session_state
    backend = session.get("backend", "sqlite")
    progress_labels = POSTGRES_PROGRESS if backend == "postgres" else PROGRESS
    text, decision = session.queued
    previous_pause = session.pending_interrupt
    session.queued = None
    if previous_pause:
        if previous_pause["type"] == "clarify":
            session.messages.append({"role": "assistant", "content": "\n".join(
                f"{i}. {question}" for i, question in enumerate(previous_pause["questions"], 1))})
        session.messages.append({"role": "user", "content": text})
        graph_input = Command(resume=text if decision is None else decision)
    else:
        session.messages.append({"role": "user", "content": text})
        graph_input = new_turn_state(text, session.active_db, backend)
    options = thread_config(session.thread_id)
    trace = []
    step_index, step_count, attempts = 0, 0, 0
    model_route = None
    session.pending_interrupt = None
    with st.status("Reading your request…") as progress:
        try:
            for update in graph.stream(graph_input, options, stream_mode="updates"):
                for node, changes in update.items():
                    if node not in PROGRESS:
                        continue
                    changes = changes or {}
                    route = changes.get("model_route")
                    if route and route != model_route:
                        model_route = route
                        provider = {
                            "gemini": "Gemini",
                            "groq": "Groq",
                            "mistral": "Mistral",
                            "mistral-alternate": "Mistral (alternate key)",
                            "agentrouter": "AgentRouter",
                            "openai": "OpenAI",
                            "openai-compatible": "OpenAI-compatible",
                        }.get(route, route)
                        trace.append(f"Model provider · {provider}")
                    label = progress_labels[node]
                    if node == "planner":
                        step_count = len(changes.get("plan", []))
                    if node == "generate_sql" and step_count:
                        label += f" · step {step_index + 1} of {step_count}"
                        if attempts:
                            label += f" · attempt {attempts + 1} of {config.MAX_SQL_ATTEMPTS}"
                    step_index = changes.get("step_index", step_index)
                    attempts = changes.get("attempts", attempts)
                    if not trace or label != trace[-1]:
                        trace.append(label)
                        progress.update(label=label + "…")
            snapshot = graph.get_state(options)
            pending = pending_interrupt(snapshot)
            if pending:
                session.pending_interrupt = pending
                session.pending_number += 1
                progress.update(label="Waiting for your input", state="complete")
            else:
                finish_turn(snapshot.values)
                status = snapshot.values["status"]
                label = {"done": "Run complete", "cancelled": "Run cancelled", "failed": "Run failed"}[status]
                progress.update(label=label, state="error" if status == "failed" else "complete")
        except Exception:
            logging.getLogger(__name__).exception("Unexpected agent workflow error")
            snapshot = graph.get_state(options)
            if snapshot.values.get("status") == "done" and snapshot.values.get("results") is not None:
                finish_turn(snapshot.values)
            else:
                session.messages.append({"role": "assistant", "status": "failed",
                                         "content": "The workflow stopped unexpectedly. Check the database explorer before retrying."})
            discard_thread(graph, options)
            progress.update(label="Workflow stopped", state="error")
    session.messages = session.messages[-32:]
    session.trace = trace
    st.rerun()


def finish_turn(state: dict) -> None:
    session = st.session_state
    success = state["status"] == "done"
    sql = state.get("step_sql", []) if success else state.get("current_sql") or state.get("step_sql", [])
    session.messages.append({"role": "assistant", "content": state.get("final_message") or "Completed the verified plan.",
                             "sql": sql, "status": state["status"], "warnings": state.get("warnings", [])})
    session.active_db = state["active_db"]
    if success and state.get("risk") in {"write", "destructive"}:
        invalidate()
    if sql or state.get("results") is not None:
        session.last_run = {"database": state.get("target_db"), "request": state["user_request"],
                            "result": state.get("results"), "sql": sql, "status": state["status"],
                            "changed_tables": state.get("changed_tables", {})}
    elif state.get("db_action") == "create":
        session.last_run = None
    if success and state.get("risk") in {"write", "destructive"} and state.get("results"):
        session.notice = f"Changes applied to {state['target_db']}"
