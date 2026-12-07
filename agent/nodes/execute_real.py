from db.backends import get_backend


def execute_real(state):
    backend = get_backend(state.get("backend", "sqlite"))
    preview = state.get("read_preview")
    if (backend.dialect == "postgres" or state.get("read_only_direct") or state.get("federated_dbs")) and state["risk"] == "read" and preview is not None:
        # Read-only queries already captured verified rows in zero-copy / federated / rollback preview.
        effects = state["sandbox_effects"]
        if state["plan"][0]["kind"] == "select_database":
            effects = [f"Selected {state['target_db']}.", *effects]
        active = state["active_db"] if state.get("federated_dbs") else state["target_db"]
        return {"active_db": active, "status": "done", "read_preview": None,
                "changed_tables": {}, "results": {**preview, "effects": effects}}
    result = backend.execute(state["target_db"], state["plan"], state["sql_batches"], state["risk"],
                             source_fingerprint=state["source_fingerprint"], expected_effects=state["sandbox_effects"],
                             approved=state["approval"] == "approved")
    if not result.ok:
        return {"status": "failed", "last_error": result.error}
    active = result.active_db
    if active is None and state["active_db"] != state["target_db"]:
        active = state["active_db"]
    updates = {"active_db": active, "status": "done", "changed_tables": result.changed_tables,
               "results": {"columns": result.columns, "rows": result.rows, "truncated": result.truncated,
                           "effects": result.effects}}
    if result.backup_path:
        updates["last_backup_path"] = result.backup_path
    return updates
