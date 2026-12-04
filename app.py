from uuid import uuid4

import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver

from agent.graph import build_graph, discard_thread, thread_config
from db.sandbox import cleanup_stale_sandboxes
from db.supabase import get_url
from ui.chat import CHAT_ICON, draw_chat, draw_composer, draw_suggestions, run_queued
from ui.intro import play_intro
from ui.panel import draw_panel, sample_action
from ui.styles import MARK, apply_styles, brand, panel_heading, welcome

st.set_page_config(page_title="Quarry DB · SQL Workspace", page_icon=":material/database:", layout="wide")


@st.cache_resource(scope="session", show_spinner=False)
def load_graph():
    cleanup_stale_sandboxes()
    return build_graph(InMemorySaver())


def init_session() -> None:
    if "thread_id" not in st.session_state:
        st.session_state.update(thread_id=uuid4().hex, active_db=None, messages=[], pending_interrupt=None,
                                pending_number=0, last_run=None, queued=None, trace=[], notice=None, backend="sqlite",
                                studio_open=False)
    st.session_state.setdefault("backend", "sqlite")
    st.session_state.setdefault("studio_open", bool(st.session_state.messages))


def switch_source(graph, backend: str) -> None:
    session = st.session_state
    if session.backend == backend:
        return
    discard_thread(graph, thread_config(session.thread_id))
    session.update(backend=backend, thread_id=uuid4().hex, active_db=None, messages=[], pending_interrupt=None,
                   pending_number=0, last_run=None, trace=[], notice=None, composer_hint=None)


def pick_source(graph, *, locked: bool, supabase_ready: bool) -> None:
    session = st.session_state

    def apply_source():
        if not locked and supabase_ready:
            backend = session["source-picker"]
            switch_source(graph, backend)
            if backend == "postgres":
                session.studio_open = True

    key = "source-picker" if supabase_ready else "source-picker-unavailable"
    st.radio("Data source", ["sqlite", "postgres"], horizontal=True, key=key, label_visibility="collapsed",
             index=0 if session.backend == "sqlite" else 1, disabled=locked or not supabase_ready,
             format_func={"sqlite": "SQLite (local)", "postgres": "Supabase (cloud)"}.__getitem__,
             on_change=apply_source if supabase_ready else None)
    if not supabase_ready:
        with st.container(key="source-note"):
            st.caption("Configure DATABASE_URL in Streamlit Secrets or .env to enable Supabase.")


def start_new_chat(graph) -> None:
    session = st.session_state
    discard_thread(graph, thread_config(session.thread_id))
    session.update(thread_id=uuid4().hex, messages=[], pending_interrupt=None, pending_number=0,
                   last_run=None, trace=[], notice=None, composer_hint=None, studio_open=False)


def open_workspace() -> None:
    st.session_state.studio_open = True


def main() -> None:
    init_session()
    apply_styles()
    play_intro()
    graph = load_graph()
    session = st.session_state
    busy = session.queued is not None
    locked = busy or session.pending_interrupt is not None
    supabase_ready = bool(get_url())
    if not locked and not supabase_ready:
        switch_source(graph, "sqlite")
    postgres = session.backend == "postgres"
    with st.container(key="studio-header", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        brand()
        with st.container(key="studio-controls", horizontal=True, width="content", vertical_alignment="center"):
            pick_source(graph, locked=locked, supabase_ready=supabase_ready)
            if session.studio_open:
                st.button("New chat", key="new-chat", icon=":material/add:", disabled=busy,
                          on_click=start_new_chat, args=(graph,))
            else:
                st.button("Open workspace", key="open-workspace", icon=":material/table_view:",
                          on_click=open_workspace)

    # Separate slots let Streamlit remove the welcome screen before the agent starts.
    home = st.empty()
    if not session.studio_open:
        with home.container(key="studio-home"):
            welcome()
            with st.container(key="home-composer"):
                draw_composer()
            draw_suggestions()
            if not postgres:
                with st.container(key="home-demo", horizontal=True, horizontal_alignment="center"):
                    sample_action(False)
        return

    with st.container(key="studio-workspace", gap=None):
        left, right = st.columns([7, 13], gap="small")
        with left, st.container(key="agent-panel", gap=None):
            panel_heading("SQL assistant", "Conversation", CHAT_ICON)
            progress_slot = draw_chat()
            with st.container(key="studio-composer"):
                draw_composer()
                st.caption("Destructive changes require approval.")
        with right, st.container(key="explorer-panel", gap=None):
            panel_heading("Database explorer", "Supabase · PostgreSQL" if postgres else "SQLite · Local workspace", MARK)
            with st.container(key="explorer-body"):
                draw_panel(locked)
    if session.notice:
        st.toast(session.notice, icon=":material/check_circle:")
        session.notice = None
    if busy:
        with progress_slot:
            run_queued(graph)


main()
