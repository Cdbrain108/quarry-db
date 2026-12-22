import re
from sqlite3 import Error as SQLiteError
from time import monotonic

import config
from agent.evidence import is_unambiguous_single_table_count, prior_run_context, resolve_table_name
from agent.memory_store import compute_db_fingerprint
from agent.nodes.intent import _is_count_candidate, parse_create_database
from agent.telemetry import (
    add_counter,
    add_timing,
    deadline_exhausted,
    deadline_mono_of,
    ensure_telemetry,
    get_cancel_event,
    is_cancelled,
    read_metadata,
)
from db.backends import get_backend
from db.backends.base import BackendError
from db.backends.sqlite_backend import SQLiteBackend
from db.discovery import discover_context, infer_cross_db_links
from db.manager import clean_identifier


DROP_SELECTION = "choose_drop_database"
READ_ACTION_ERROR = "This data question needs an existing database to read from."
list_databases = SQLiteBackend().list_databases


def _sources_for_table(state, candidate, available, schema_for):
    """Repair a proposed database name only when the question and visible schema identify it as a table."""
    name = re.escape(candidate)
    question = state.get("original_request") or state["user_request"]
    if (not re.search(rf"\b{name}\b", question, re.I)
            or re.search(rf"\b(?:use|using|database|db)(?:\s+(?:the|named|called|database|db))*\s+[\x60\"']?{name}\b"
                         rf"|\b{name}[\x60\"']?\s+(?:database|db)\b", question, re.I)):
        return []
    selected = state.get("selected_context") or {}
    active = state.get("active_db")
    candidates = [db for db in available if db in selected] if selected else available
    if not selected and not state.get("auto_discover") and len(candidates) > 1:
        candidates = [active] if active in candidates else []
    matches = []
    for db in sorted(candidates, key=lambda db: db != active):
        scope = selected.get(db) or state.get("selected_tables") or []
        table = resolve_table_name(candidate, schema_for(db))
        if table and (not scope or table.casefold() in {t.casefold() for t in scope}):
            if db == active:
                return [db]
            matches.append(db)
    return matches


def load_schema(state, backend, target, telemetry):
    started = monotonic()
    add_counter(telemetry, "schema_introspections")
    try:
        return read_metadata(backend.get_schema, target, cancel_event=get_cancel_event(state),
                             deadline_mono=deadline_mono_of(telemetry))
    finally:
        add_timing(telemetry, "schema_introspect_ms", (monotonic() - started) * 1000.0)


def _metadata_failure(exc, telemetry):
    cancelled = isinstance(exc, InterruptedError)
    return {"status": "failed", "stop_reason": "cancelled" if cancelled else "budget_deadline",
            "execution_status": "cancelled" if cancelled else "execution_failed",
            "last_error": str(exc), "telemetry": telemetry}


def inspect_postgres(state, backend, telemetry):
    if state["db_action"] == "create":
        return {
            "status": "failed",
            "stop_reason": "unsupported_action",
            "execution_status": "cannot_answer",
            "telemetry": telemetry,
            "last_error": (
                "Supabase connects to a fixed database. To create a separate database, switch to **SQLite (local)** "
                "and repeat your request."
            ),
        }
    if state["db_action"] in {"drop", "drop_multiple"}:
        return {"status": "failed", "stop_reason": "unsupported_action", "execution_status": "cannot_answer",
                "telemetry": telemetry,
                "last_error": "Supabase connects to a fixed database. You can manage tables in agent_data."}
    try:
        available = backend.list_databases()
        if not available:
            raise BackendError("Connect a PostgreSQL tunnel in the workspace first.")
        if state["db_action"] == "list":
            return {"available_dbs": available, "telemetry": telemetry}
        target = available[0]
        requested = state["requested_db"]
        target_schema = target.split(":", 1)[-1].lower()
        if requested and requested.lower() not in {target.lower(), target_schema, "agent_data", "supabase", "postgres", "postgresql"}:
            raise BackendError(f"The connected PostgreSQL source is {target}. Switch data sources to query another database.")
        schema = load_schema(state, backend, target, telemetry)
    except (InterruptedError, TimeoutError) as exc:
        return _metadata_failure(exc, telemetry)
    except BackendError as exc:
        return {"status": "failed", "stop_reason": "execution_error", "execution_status": "execution_failed",
                "last_error": str(exc), "telemetry": telemetry}
    return {"available_dbs": available, "target_db": target, "schema": schema, "live_schema": schema,
            "env_status": "ok", "questions": [], "telemetry": telemetry}


def choose_drop_database(state, available, answer=""):
    updates = {"db_action": "drop_multiple", "available_dbs": available, "target_db": None,
               "requested_db": None, "env_status": DROP_SELECTION, "schema": {}, "live_schema": {}}
    if not available:
        return {**updates, "status": "failed", "last_error": "There are no databases to move to trash.", "questions": []}
    if answer:
        name = re.sub(r"^(?:(?:drop|delete|trash)\s+)?database\s+", "", answer.strip(), flags=re.I)
        name = name.strip().strip("`\"'").lower()
        if name in available:
            return {**updates, "target_db": name, "requested_db": name, "env_status": "ok", "questions": []}
    if state["clarify_rounds"] >= config.MAX_CLARIFY_ROUNDS:
        return {**updates, "status": "failed", "last_error": "I still need one existing database name.", "questions": []}
    names = ", ".join(available)
    question = (f"I can move one database to trash at a time. Which one should I move? "
                f"Available databases: {names}. Reply with one name or type cancel.")
    if answer:
        question = "Choose one existing database by name. " + question
    return {**updates, "questions": [question]}


def answer_target(state, available, requested, action):
    if state["env_status"] == "ok" or not state["clarifications"]:
        return requested, action
    answer = state["clarifications"][-1].strip().strip(".?!").strip()
    creation = parse_create_database(answer)
    if creation:
        name, _ = creation
        return clean_identifier(name) if name else requested, "create"
    if re.fullmatch(r"(?:yes|yeah|yep|sure|ok(?:ay)?)", answer, re.IGNORECASE):
        return requested, action
    answer = re.sub(r"^(?:yes|yeah|yep|sure)[,\s]+", "", answer, flags=re.IGNORECASE)
    if re.fullmatch(r"use(?: it|(?: the)? existing(?: database| one)?)?(?: as[ -]is)?", answer, re.I) and requested in available:
        return requested, "use"
    if re.fullmatch(r"(?:create|create it)", answer, re.I) and requested:
        return requested, "create"
    answer = re.sub(r"^use (?:the )?existing (?:database )?", "use ", answer, flags=re.IGNORECASE)
    match = re.fullmatch(r"(?:(create|use|drop|call it|name it)\s+)?(?:a\s+database\s+called\s+)?[`\"']?([^`\"']+)[`\"']?", answer, re.I)
    if not match:
        return requested, action
    verb, name = match.groups()
    candidate = clean_identifier(name)
    if verb in ("create", "use", "drop"):
        action = verb
    elif candidate in available and action != "drop":
        action = "use" if action == "create" else action
    elif state["env_status"] in {"no_database", "db_exists", "missing_new_db_name"} and action != "drop":
        action = "create"
    return candidate, action


def inspect_env(state):
    updates = _inspect_env(state)
    # Use fresh schema/target outputs only: a failed inspection or redirect must clear the old token.
    updates['db_fingerprint'] = compute_db_fingerprint({
        'backend': state.get('backend', 'sqlite'), 'subrequests': state.get('subrequests'), **updates,
    }) if updates.get('env_status') == 'ok' and updates.get('status') != 'failed' else None
    prior = updates.get('prior_run') or {}
    if prior.get('filter_refinement') and (prior.get('database') != updates.get('target_db') or (
        prior.get('db_fingerprint') and prior['db_fingerprint'] != updates['db_fingerprint']
    )) and updates.get('env_status') == 'ok' and not updates.get('status'):
        updates.update(status='failed', stop_reason='insufficient_evidence', execution_status='cannot_answer',
                       prior_run=None, referenced_run_ids=[], resolved_filters=[],
                       cannot_do_reason='The source of the previous result has changed. Run that question on the selected source first.')
    return updates


def _inspect_env(state):
    telemetry = ensure_telemetry(state)
    if is_cancelled(state):
        return {"status": "failed", "stop_reason": "cancelled", "execution_status": "cancelled",
                "last_error": "Turn cancelled by user.", "telemetry": telemetry}
    if deadline_exhausted(telemetry):
        return {"status": "failed", "stop_reason": "budget_deadline", "execution_status": "execution_failed",
                "last_error": "Turn deadline exceeded while inspecting the environment.", "telemetry": telemetry}

    if state.get("env_status") == "front_door_clarify" and state.get("questions"):
        return {
            "env_status": "front_door_clarify",
            "questions": list(state["questions"]),
            "stop_reason": "clarification_needed",
            "telemetry": telemetry,
        }
    if state.get("env_status") == "ambiguous_reference":
        if not state.get("clarifications"):
            return {"env_status": "ambiguous_reference", "questions": state.get("questions", []), "telemetry": telemetry}
        answer = state["clarifications"][-1].strip()
        options = list(state.get("ambiguous_reference_options") or [])
        chosen = None
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            chosen = options[int(answer) - 1]
        else:
            ans_low = answer.lower()
            for opt in options:
                db_name = (opt.get("database") or opt.get("resolved_source") or "").lower()
                req_txt = (opt.get("request") or "").lower()
                if (db_name and db_name in ans_low) or (req_txt and any(w in ans_low for w in req_txt.split() if len(w) > 3)):
                    chosen = opt
                    break
        ref_ids = [chosen["run_id"]] if chosen and chosen.get("run_id") else list(state.get("referenced_run_ids") or [])
        req_db = (chosen.get("resolved_source") or chosen.get("database")) if chosen else state.get("requested_db")
        res_filters = list(chosen.get("resolved_filters") or []) if chosen else list(state.get("resolved_filters") or [])
        # Continue into normal schema inspection with resolved reference
        state = {
            **state,
            "env_status": "ok",
            "db_action": None,
            "requested_db": req_db,
            "referenced_run_ids": ref_ids,
            "resolved_filters": res_filters,
            "prior_run": prior_run_context(chosen, state["user_request"], res_filters) if chosen else None,
            "questions": [],
        }

    read_only = state["intent"] == "data_question"
    if read_only and state["db_action"] in {"create", "drop", "drop_multiple"}:
        return {"status": "failed", "last_error": READ_ACTION_ERROR, "telemetry": telemetry}
    backend = get_backend(state.get("backend", "sqlite"))
    if backend.dialect == "postgres":
        return inspect_postgres(state, backend, telemetry)
    allowed = state.get("allowed_databases")
    available = [name for name in list_databases() if allowed is None or name in allowed]
    loaded_schemas = {}

    def schema_for(db):
        if db not in loaded_schemas:
            loaded_schemas[db] = load_schema(state, backend, db, telemetry)
        return loaded_schemas[db]

    action = state["db_action"]
    updates = {
        "available_dbs": available,
        "env_status": "ok",
        "questions": [],
        "schema": {},
        "telemetry": telemetry,
        "db_action": action,
        "referenced_run_ids": state.get("referenced_run_ids", []),
        "resolved_filters": state.get("resolved_filters", []),
        "prior_run": state.get("prior_run"),
    }
    if action == "list":
        return updates
    if action == "drop_multiple":
        answers = state["clarifications"]
        answer = answers[-1] if state["env_status"] == DROP_SELECTION and answers else ""
        return {**choose_drop_database(state, available, answer), "telemetry": telemetry}
    if action == "drop" and not available:
        return {**updates, "status": "failed", "last_error": "There are no databases to move to trash."}
    requested, target, problem, question = None, None, None, None
    try:
        raw = state["requested_db"]
        if raw and state["env_status"] != "invalid_name":
            requested = clean_identifier(raw)
        requested, action = answer_target(state, available, requested, action)
        if read_only and state["env_status"] == "ok" and requested and requested not in available and action in {None, "use"}:
            owners = _sources_for_table(state, requested, available, schema_for)
            if len(owners) == 1:
                requested, action = owners[0], None
            elif owners:
                return {**updates, "env_status": "many_databases", "db_action": None, "requested_db": None,
                        "questions": [f"Which database should I use for the {requested} table? {', '.join(owners)}."],
                        "stop_reason": "clarification_needed"}
        if read_only and (action in {"create", "drop"} or (action != "list_tables" and not available)):
            return {**updates, "status": "failed", "last_error": READ_ACTION_ERROR}
        target = requested or (state["active_db"] if state["active_db"] in available else None)
        selected_ctx = {
            db: tables for db, tables in (state.get("selected_context") or {}).items()
            if db in available
        }
        if not requested and selected_ctx:
            if len(selected_ctx) == 1:
                target = next(iter(selected_ctx))
            else:
                req_lower = state["user_request"].lower()
                def _tbl_matches(tbl_name: str) -> bool:
                    low = tbl_name.lower()
                    stems = {low, low.replace("_", " ")}
                    if low.endswith("ies") and len(low) > 4:
                        stems.add(low[:-3] + "y")
                    elif low.endswith("s") and len(low) > 3:
                        stems.add(low[:-1])
                    return any(re.search(rf"\b{re.escape(s)}\b", req_lower) for s in stems)

                matched_dbs = [
                    db for db, tables in selected_ctx.items()
                    if re.search(rf"\b{re.escape(db.lower())}\b", req_lower)
                    or any(_tbl_matches(t) for t in tables)
                ]
                if len(matched_dbs) == 1:
                    target = matched_dbs[0]
                elif read_only and action is None:
                    # Multiple databases matched or cross-DB merge requested -> activate DuckDB Federated Mode
                    fed_dbs = matched_dbs if len(matched_dbs) >= 2 else list(selected_ctx.keys())
                    catalog = {db: {"schema": schema_for(db)} for db in fed_dbs}
                    fed_schema = {}
                    for db_name in fed_dbs:
                        wanted = {t.lower() for t in selected_ctx.get(db_name, [])}
                        for tbl, meta in catalog[db_name]["schema"].items():
                            if meta.get("kind") == "index":
                                continue
                            if wanted and tbl.lower() not in wanted:
                                continue
                            fed_schema[f"{db_name}.{tbl}"] = meta
                    updates.update(
                        target_db=" + ".join(fed_dbs),
                        federated_dbs=fed_dbs,
                        federated_schema=fed_schema,
                        cross_db_links=infer_cross_db_links(catalog),
                        schema=fed_schema,
                        live_schema=fed_schema,
                    )
                    return updates
                elif target not in selected_ctx:
                    target = next(iter(selected_ctx))
        elif not requested and read_only and action in {None, "explain_schema", "inspect_relation", "plan_inspection"} and state.get("auto_discover") and available:
            count_source = target or (available[0] if len(available) == 1 else None)
            if count_source and _is_count_candidate(state["user_request"]):
                schema = schema_for(count_source)
                selected = {name.lower() for name in state.get("selected_tables") or []}
                visible = {name: meta for name, meta in schema.items() if name.lower() in selected} or schema
                is_count, _ = is_unambiguous_single_table_count(state["user_request"], visible)
                if is_count:
                    return {**updates, "target_db": count_source, "schema": schema, "live_schema": schema}

            catalog = {}
            for db in available:
                try:
                    catalog[db] = {"schema": schema_for(db)}
                except (InterruptedError, TimeoutError):
                    raise
                except (OSError, SQLiteError):
                    continue
            discovery = discover_context(state["user_request"], catalog, None, target)
            if discovery["mode"] == "federated" and len(discovery["databases"]) >= 2 and target and target in catalog:
                req_low = state["user_request"].lower()
                explicit_multi = bool(re.search(r"\b(?:across|combin\w*|federat\w*|both\s+databases?|join\s+with)\b", req_low))
                other_db_named = any(
                    db != target and re.search(rf"\b{re.escape(db.lower())}\b", req_low)
                    for db in available
                )
                if not explicit_multi and not other_db_named:
                    active_schema = catalog[target]["schema"]
                    active_tokens = {
                        t.lower() for t, m in active_schema.items() if m.get("kind") != "index"
                    } | {
                        str(c.get("name") or "").lower()
                        for t, m in active_schema.items()
                        if m.get("kind") != "index"
                        for c in (m.get("columns") or [])
                    }
                    other_only_tokens = {
                        tok
                        for db_name, tbls in discovery["tables_by_db"].items()
                        if db_name != target
                        for tbl in tbls
                        for tok in (
                            [tbl.lower()]
                            + [str(c.get("name") or "").lower() for c in (catalog[db_name]["schema"].get(tbl, {}).get("columns") or [])]
                        )
                        if tok and tok not in active_tokens and re.search(rf"\b{re.escape(tok)}\b", req_low)
                    }
                    if not other_only_tokens:
                        return {**updates, "target_db": target, "schema": active_schema, "live_schema": active_schema}
            if discovery["mode"] == "federated" and len(discovery["databases"]) >= 2:
                fed_dbs = discovery["databases"]
                fed_schema = {}
                for db_name in fed_dbs:
                    wanted = {t.lower() for t in discovery["tables_by_db"].get(db_name, [])}
                    for tbl, meta in catalog[db_name]["schema"].items():
                        if meta.get("kind") == "index":
                            continue
                        if wanted and tbl.lower() not in wanted:
                            continue
                        fed_schema[f"{db_name}.{tbl}"] = meta
                updates.update(
                    target_db=" + ".join(fed_dbs),
                    federated_dbs=fed_dbs,
                    federated_schema=fed_schema,
                    cross_db_links=discovery["links"],
                    schema=fed_schema,
                    live_schema=fed_schema,
                    auto_discovered=True,
                )
                return updates
            if discovery["databases"]:
                discovered_db = discovery["databases"][0]
                matched_tables = discovery["tables_by_db"].get(discovered_db)
                if matched_tables or (not target and action is None):
                    target = discovered_db
                    updates["auto_discovered"] = True
                    updates["discovered_tables"] = matched_tables or []
        if not target and len(available) == 1:
            target = available[0]
        if action in {"list_tables", "explain_schema"} and not target and not available:
            return updates
        if action == "create":
            target = requested
            if not requested:
                problem, question = "missing_new_db_name", "What would you like to name the new database?"
            elif requested in available:
                problem = "db_exists"
                question = f"Database `{requested}` already exists. Reply **use it** to continue there, or enter a new database name."
        elif not available and not requested:
            problem, question = "no_database", "There’s no database yet. What would you like to name the new one?"
        elif not target:
            problem, question = "many_databases", f"Which database should I use? Available: {', '.join(available)}."
        elif target not in available:
            options = f" Existing databases: {', '.join(available)}." if available else ""
            if read_only:
                return {**updates, "status": "failed", "last_error": f"`{target}` doesn't exist.{options}"}
            problem, question = "db_missing", f"`{target}` doesn't exist. Should I create it, or use a different one?{options}"
        elif action != "drop":
            updates["schema"] = schema_for(target)
    except (InterruptedError, TimeoutError) as exc:
        return {**updates, **_metadata_failure(exc, telemetry)}
    except BackendError as exc:
        return {**updates, "status": "failed", "stop_reason": "execution_error", "last_error": str(exc)}
    except ValueError as exc:
        problem, question = "invalid_name", str(exc) + " What database name should I use?"
    except (OSError, SQLiteError) as exc:
        return {**updates, "status": "failed", "last_error": f"Could not inspect the database: {exc}"}
    updates.update(target_db=target, requested_db=requested, db_action=action, live_schema=updates["schema"])
    if problem:
        updates.update(env_status=problem, questions=[question], stop_reason="clarification_needed")
        if state["clarify_rounds"] >= config.MAX_CLARIFY_ROUNDS:
            updates.update(status="failed", stop_reason="clarification_needed",
                           last_error=f"Database details are still missing. {question}")
    elif (state["env_status"] in {"missing_new_db_name", "db_exists", "invalid_name"}
          and state["clarifications"] and parse_create_database(state["user_request"])):
        # Forward table or row instructions from naming replies to the planner.
        updates["clarifications"] = [
            answer for answer in state["clarifications"]
            if (creation := parse_create_database(answer)) and creation[1]
        ]
    return updates
