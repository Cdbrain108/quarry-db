from pathlib import Path

from agent import prompts
from agent.llm import invoke_structured
from agent.schemas import ResponseResult
from db import manager
from db.inspector import cached_schema_and_counts
from db.sandbox import drop_sandbox


def table_overview(state):
    target = state["target_db"]
    if not target:
        return ("Choose an active database in the explorer, then ask me to show its tables."
                if state["available_dbs"] else "There are no databases yet. Load the sample database to explore its tables.")
    names = [name for name, relation in state["schema"].items() if relation["kind"] != "index"]
    if not names:
        return f"`{target}` has no tables or views yet."
    listed = ", ".join(f"`{name}`" for name in names[:12])
    more = f" (and {len(names) - 12:,} more in the explorer)" if len(names) > 12 else ""
    return f"Tables and views in `{target}`: {listed}{more}."


def schema_explanation(state, llm, calls, route):
    target = state.get("target_db")
    if not target:
        return ("Choose an active database in the explorer to inspect its schema and relationships."
                if state["available_dbs"] else "There are no databases yet."), calls, route
    schema = state.get("schema") or {}
    tables = [(name, meta) for name, meta in schema.items() if meta.get("kind") != "index"]
    if not tables:
        return f"`{target}` has no tables or views yet.", calls, route

    row_counts = {}
    sample_snippets = []
    if state.get("backend", "sqlite") == "sqlite":
        try:
            db_path = manager.database_path(target)
            _, row_counts = cached_schema_and_counts(db_path)
            from db.inspector import read_table
            for name, _ in tables[:12]:
                try:
                    cols, rows = read_table(db_path, name, limit=2)
                    if rows:
                        preview = ", ".join(f"{c}={v!r}" for c, v in zip(cols[:5], rows[0][:5]))
                        sample_snippets.append(f"- `{name}` sample: {preview}")
                except Exception:
                    pass
        except Exception:
            row_counts = {}

    table_lines = []
    rel_lines = []
    total_rows = 0
    for name, meta in tables:
        cols = [c["name"] for c in meta.get("columns", [])]
        pks = [c["name"] for c in meta.get("columns", []) if c.get("pk")]
        cnt = row_counts.get(name)
        if cnt is not None:
            total_rows += cnt
        cnt_note = f", ~{cnt:,} rows" if cnt is not None else ""
        pk_note = f", PK: {', '.join(pks)}" if pks else ""
        table_lines.append(f"- `{name}` ({len(cols)} cols{cnt_note}{pk_note}): {', '.join(f'`{c}`' for c in cols[:16])}{'…' if len(cols) > 16 else ''}")
        for fk in meta.get("foreign_keys", []):
            rel_lines.append(f"- `{name}.{fk['from']}` → `{fk['table']}.{fk.get('to') or 'pk'}`")

    facts = [
        f"Database: {target}",
        f"Total tables: {len(tables)}, Total rows: {total_rows:,}" if total_rows else f"Total tables: {len(tables)}",
        f"User question: {state['user_request']}",
        "Recent conversation:\n" + (
            "\n".join(f"{m['role']}: {m['content'][:300]}" for m in state.get("messages", [])[-6:])
            or "None"
        ),
        "Tables & counts:\n" + "\n".join(table_lines),
        "Sample values:\n" + ("\n".join(sample_snippets) if sample_snippets else "No sample rows available."),
        "Foreign-key relationships:\n" + ("\n".join(rel_lines) if rel_lines else "No explicit foreign keys declared."),
    ]
    headline = (
        f"`{target}` has **{len(tables)} tables**"
        + (f" totaling **{total_rows:,} rows**" if total_rows else "")
        + ": " + ", ".join(f"`{n}`" for n, _ in tables) + "."
    )
    summary, calls, _, route = invoke_structured(
        llm,
        ResponseResult,
        (
            "Answer the user's specific question about this database in natural, conversational English using ONLY "
            "the supplied ground-truth facts. Adapt your explanation and structure directly to what the user asked "
            "(e.g., overall purpose, full table schemas & columns, sample data values, or how tables relate), weaving "
            "in exact table names, column names, row counts, and foreign keys fluidly without using a rigid repeated template. "
            "Never invent tables, columns, counts, or values not present in the facts."
        ),
        {"facts": "\n\n".join(facts)},
        calls,
        route,
    )
    if summary and summary.message and summary.message != "Completed the verified plan.":
        return summary.message, calls, route

    sections = [headline, "**Tables & Counts:**\n" + "\n".join(table_lines)]
    if sample_snippets:
        sections.append("**Sample Data Values:**\n" + "\n".join(sample_snippets))
    if rel_lines:
        sections.append("**How They Are Related:**\n" + "\n".join(rel_lines))
    return "\n\n".join(sections), calls, route


def _summarize_results_fallback(database: str | None, results: dict, effects: list[str]) -> str:
    cols = results.get("columns") or []
    rows = results.get("rows") or []
    if cols and rows:
        preview_items = []
        for row in rows[:5]:
            pairs = ", ".join(f"{c}: {v}" for c, v in zip(cols[:6], row[:6]))
            preview_items.append(pairs)
        suffix = f" (showing top {len(preview_items)} of {len(rows)} returned)" if len(rows) > 5 else ""
        return f"Query complete on `{database or 'workspace'}`{suffix}: " + " | ".join(preview_items) + "."
    if cols and not rows:
        return f"The query ran cleanly on `{database or 'workspace'}`, but matched 0 rows. Try broadening the filter or checking exact values."
    if effects:
        return f"Completed on `{database or 'workspace'}`: " + "; ".join(effects[:4]) + "."
    return "Completed the verified plan."


def _failure_fallback(state: dict, raw_error: str) -> str:
    db = state.get("target_db") or state.get("active_db")
    dbs = state.get("available_dbs") or []
    tables = [name for name, meta in (state.get("schema") or state.get("live_schema") or {}).items() if meta.get("kind") != "index"]
    hints = []
    if db:
        hints.append(f"active database: `{db}`")
    elif dbs:
        hints.append("available databases: " + ", ".join(f"`{d}`" for d in dbs[:6]))
    if tables:
        hints.append("tables: " + ", ".join(f"`{t}`" for t in tables[:8]))
    hint_line = f"\n\nWorkspace context ({'; '.join(hints)}). You can try `Show tables` or `Explain this database`." if hints else ""
    return f"{raw_error}{hint_line}"


def conversation_answer(state, llm, calls, route):
    schema_map = state.get("schema") or state.get("live_schema") or {}
    schema_cols = {
        name: [c["name"] for c in meta.get("columns", [])[:20]]
        for name, meta in schema_map.items()
        if meta.get("kind") != "index"
    }
    reply, calls, _, route = invoke_structured(
        llm,
        ResponseResult,
        (
            "Answer the user's conversational follow-up question clearly and concisely in natural English using ONLY "
            "the recent_messages conversation history and workspace schema. Never invent table names, SQL, or numbers."
        ),
        {
            "question": state.get("user_request", ""),
            "database": state.get("target_db") or state.get("active_db") or "",
            "available_databases": state.get("available_dbs", []),
            "schema_columns": schema_cols,
            "recent_messages": state.get("messages", [])[-10:],
        },
        calls,
        route,
    )
    if reply and reply.message and reply.message != "Completed the verified plan.":
        return reply.message, calls, route
    recent = [m["content"] for m in state.get("messages", []) if m.get("role") == "assistant"]
    if recent:
        return f"From our last turn: {recent[-1][:500]}", calls, route
    return "I don't have an earlier query in this session yet. Ask a data question or `Show tables` to begin.", calls, route


def respond(state, llm):
    if state["sandbox_path"]:
        drop_sandbox(Path(state["sandbox_path"]))
    calls = state["model_calls"]
    route = state.get("model_route")
    status = state["status"]
    postgres = state.get("backend") == "postgres"
    active_db = state.get("active_db")
    if status == "cancelled":
        message = ("Plan cancelled before applying the Supabase changes." if postgres else
                   "Plan cancelled. The live database was not changed.")
    elif status == "failed":
        raw_error = state["last_error"] or "Could not complete the request."
        message = raw_error
        lowered_err = raw_error.lower()
        model_outage = any(k in lowered_err for k in ("model could not", "model provider", "rate or usage limit", "model call limit", "authentication failed", "no configured model route"))
        runtime_failure = (not model_outage) and any(
            k in lowered_err
            for k in ("timed out", "timeout", "could not", "exceeded", "error", "failed", "unable", "locked", "no such", "snapshot", "busy", "syntax", "disk", "ambiguous")
        )
        explained = None
        if runtime_failure:
            schema_map = state.get("schema") or state.get("live_schema") or {}
            schema_cols = {
                name: [c["name"] for c in meta.get("columns", [])[:20]]
                for name, meta in list(schema_map.items())[:25]
                if meta.get("kind") != "index"
            }
            explained, calls, _, route = invoke_structured(
                llm,
                ResponseResult,
                (
                    "Using ONLY the supplied error, workspace schema, and recent_messages: if the user's question can be "
                    "answered directly from recent_messages or the schema, answer it helpfully. Otherwise explain in "
                    "friendly plain English why the request could not run and suggest 2-3 specific ways to rephrase it "
                    "using the actual tables and columns. Never invent tables or claim any database changes happened."
                ),
                {
                    "question": state.get("user_request", ""),
                    "database": state.get("target_db") or state.get("active_db") or "",
                    "available_databases": state.get("available_dbs", []),
                    "schema_columns": schema_cols,
                    "recent_messages": state.get("messages", [])[-6:],
                    "error": raw_error,
                },
                calls,
                route,
            )
        if explained and explained.message and explained.message != "Completed the verified plan.":
            message = explained.message
        elif model_outage or (runtime_failure and not explained):
            message = _failure_fallback(state, raw_error)
        if not postgres:
            message += "\n\nThe live database was not changed."
    elif state["db_action"] == "greeting":
        message = (
            "Hi! I'm **Quarry DB**, your AI assistant for exploring and querying large databases in natural language. "
            "Ask me what your database is about, how its tables relate, or any data question!"
        )
    elif state["db_action"] == "creator":
        message = (
            "I was created by **Anuj Kesharwani**, who is the owner of this project. "
            "I'm one of his flagship AI & Data Science portfolio projects, designed to help organizations "
            "query, analyze, and safeguard large multi-table datasets in plain English."
        )
    elif state["db_action"] == "identity":
        message = (
            "I'm **Quarry DB**, an AI-powered data system built to help organizations handle messy, "
            "large-scale datasets and understand huge amounts of data in natural language. "
            "Wanna try me out? Ask me about your tables, how they relate, or run a query!"
        )
    elif state["intent"] == "not_db":
        message = (
            "Sorry, I can't help you with that — I'm an AI system built to help you with your databases "
            "and structured data. Try asking about your tables, relationships, or a data question!"
        )
    elif state["db_action"] == "list":
        names = ", ".join(f"`{name}`" for name in state["available_dbs"])
        message = f"Available databases: {names}." if names else "There are no databases in this workspace yet."
    elif state["db_action"] == "list_tables":
        message = table_overview(state)
        active_db = state["target_db"] or active_db
    elif state["db_action"] == "explain_schema":
        message, calls, route = schema_explanation(state, llm, calls, route)
        active_db = state["target_db"] or active_db
    elif state["db_action"] == "conversation_qa":
        message, calls, route = conversation_answer(state, llm, calls, route)
        active_db = state["target_db"] or active_db
    elif (not postgres and len(state["plan"]) == 1
          and state["plan"][0]["kind"] in {"create_database", "select_database"}):
        message = state["results"]["effects"][0]
    else:
        effects = state["results"]["effects"]
        if postgres:
            message = "Supabase query complete." if state["risk"] == "read" else "Supabase changes applied."
        else:
            results = state.get("results") or {}
            payload = {
                "question": state.get("user_request", ""),
                "recent_messages": state.get("messages", [])[-6:],
                "database": state["target_db"],
                "effects": effects,
            }
            if results.get("all_previews") and len(results["all_previews"]) > 1:
                payload["all_statement_results"] = results["all_previews"][:6]
            elif results.get("columns") and results.get("rows") is not None:
                payload["columns"] = results["columns"]
                payload["sample_rows"] = results["rows"][:15]
            summary, calls, _, route = invoke_structured(llm, ResponseResult, prompts.RESPOND, payload, calls, route)
            if summary and summary.message:
                if summary.message == "Completed the verified plan." and results.get("rows") is not None and not effects:
                    message = _summarize_results_fallback(state["target_db"], results, effects)
                else:
                    message = summary.message
            else:
                message = _summarize_results_fallback(state["target_db"], results, effects)
        if effects:
            message += "\n\n" + "\n".join(f"- {effect}" for effect in effects)
    if status == "running":
        status = "done"
    db_used = active_db or state.get("target_db")
    sql_used = "; ".join(state.get("step_sql") or [])[:320]
    context_tag = f"[db={db_used}] " if db_used else ""
    if sql_used:
        context_tag += f"[sql={sql_used}] "
    messages = state.get("messages", []) + [
        {"role": "user", "content": state["user_request"]},
        {"role": "assistant", "content": f"{context_tag}{message}"},
    ]
    return {"sandbox_path": None, "final_message": message, "status": status, "messages": messages[-16:], "active_db": active_db,
            "model_calls": calls, "model_route": route}
