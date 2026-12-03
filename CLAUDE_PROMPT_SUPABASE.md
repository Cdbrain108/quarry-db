# CLAUDE PROMPT — Connect DB Agent's agents to Supabase

Copy everything inside the box below and paste it into Claude.

---

```text
I have a working project called DB Agent at D:\DATA_SCIENCE2.0\Projects\Text_to_SQL.
It is a Streamlit chat app that turns natural language into verified SQL against SQLite.
The Supabase connection is already built, tested, and working. Now I want you to link
the agents to Supabase so the SAME chat agent can work against BOTH backends.

================================================================
WHAT ALREADY EXISTS
================================================================

LangGraph workflow in agent/ — nodes in order:
  intent_check -> inspect_env -> clarify -> planner -> prepare_sandbox -> generate_sql
  -> static_check -> sandbox_run -> risk_gate -> confirm -> execute_real -> respond
Routing lives in agent/routing.py, state in agent/state.py, prompts in agent/prompts.py.

SQLite layer (all working):
  db/manager.py     create/list/trash .db files in workspace/
  db/inspector.py   get_schema, read_table, row_count
  db/sandbox.py     copy the .db file, run SQL on the copy, measure effects
  db/executor.py    fingerprint, pre-write backup, single transaction, restore
  safety/sql_guard.py  parses SQL with sqlglot, allowlist, risk classification

Supabase layer (NEW, already working):
  db/supabase.py    connect(), check_connection(), get_url(), get_schema(), get_mode(),
                    mask_password(), validate_url()
  tests/test_supabase.py

Verified live result from `python -m db.supabase`:
  Connected as: postgres
  Database:      postgres
  PostgreSQL:    17.12
  SSL:           yes
  Schema:        agent_data
  Read access:   yes
  Write access:  yes
  Tables:        0 (schema is empty, expected)

Connection facts (already saved in SUPABASE_SETUP.md):
  host     = aws-0-ap-southeast-1.pooler.supabase.com
  port     = 5432  (Session pooler / Supavisor, IPv4, NOT transaction mode)
  database = postgres
  user     = postgres.rampmmsdcaszwdiwrzgu   (project ref suffix is MANDATORY)
  schema   = agent_data
  mode     = readwrite
  sslmode  = require

THE PASSWORD IS NOT IN THIS PROMPT AND MUST NEVER BE COMMITTED.
It lives only in .env (git-ignored) or Streamlit Cloud Secrets.
Read it at runtime with db.supabase.get_url(). Never hardcode it, never log it,
never echo it in an error message. db.supabase.mask_password() must be used in
any output that includes the URL.

================================================================
NON-NEGOTIABLE REQUIREMENTS
================================================================

1. BOTH BACKENDS ALWAYS EXIST. SQLite stays the DEFAULT. Supabase is an
   ADDITIONAL, optional backend. Neither may be removed, and the app must work
   with zero configuration (no DATABASE_URL) exactly as it does today.

2. THE USER PICKS THE BACKEND. There must be a visible selector, e.g.
       Data source: [ SQLite (local) | Supabase (cloud) ]
   Default = SQLite. If DATABASE_URL is absent, Supabase is either hidden or
   shown as disabled with a reason — never a crash.

3. DO NOT BREAK THE EXISTING 125 TESTS. Run:
       .\.venv\Scripts\python.exe -m pytest -q
   They assert exact Streamlit widget structure, so do not reorder or rename:
     page.selectbox[0]   -> the "Active database" picker must stay FIRST
     page.tabs           -> must stay exactly ["Tables", "Data", "Last SQL"]
     page.dataframe[0]   -> the latest result grid must stay FIRST
     buttons looked up by label: "Load sample database", "Run sample sales report",
       "Approve", "New chat"

4. ADD TESTS FOR EVERYTHING NEW. They must run with no API key and no live
   Supabase (fake/monkeypatched connections, same style as the existing suite).

5. SAFETY IS THE POINT OF THIS PROJECT. A public chatbot with a write-capable
   production role is a data-loss risk. Keep approval for destructive changes,
   keep the sandbox/preview step, keep backups. If you cannot truly sandbox
   Supabase, say so in the UI instead of pretending you did.

================================================================
THE ARCHITECTURE I WANT
================================================================

Introduce a backend interface so nothing else has to know which engine it is:

    db/backends/base.py           DatabaseBackend protocol
    db/backends/sqlite_backend.py wraps the existing manager/inspector/sandbox/executor
    db/backends/postgres_backend.py  new Supabase adapter

Minimum interface:
    dialect: str                       # "sqlite" | "postgres"
    label: str                         # shown in the UI
    list_databases() -> list[str]
    get_schema(target) -> dict
    read_table(target, table, limit) -> ...
    preview(statements, target) -> SandboxResult
    execute(statements, target, *, approved) -> ExecResult

Then route these call sites through it, they currently assume a .db path:
  - agent/nodes/inspect_env.py    list databases / resolve the target
  - agent/nodes/prepare_sandbox.py
  - agent/nodes/sandbox_run.py
  - agent/nodes/execute_real.py   db.executor.run_plan
  - ui/panel.py                   picker, tables tab, data tab
  - safety/sql_guard.py           must become dialect-aware

Add backend identity to agent/state.py, e.g. "backend": "sqlite" | "postgres"
and make target_db a label like "supabase:agent_data" for the cloud case.

================================================================
SQLITE VS SUPABASE — THE RULES DIFFER
================================================================

SQLite (unchanged):
  - sandbox = copy the .db file, run SQL on the copy, measure, then publish
  - backup = .db file in workspace/.backups/ (keep 20)
  - create/drop database = file operations

Supabase:
  - there is NO file to copy. Choose ONE of these and document which you used:
      (a) transaction + ROLLBACK preview on the same connection  -> recommended
          for v1, but warn that sequences/volatile functions are not fully
          rollback-safe and the preview can race with other writers
      (b) a separate staging database -> stronger, but requires a second
          Supabase project from the user
  - read preview = SET TRANSACTION READ ONLY + statement_timeout
  - write preview = run in a transaction, measure with cursor.rowcount /
    GET DIAGNOSTICS, then ROLLBACK
  - backups: DO NOT claim "backup saved" unless you actually made one.
    Supabase has its own backups/PITR per plan. Either use a real mechanism or
    say plainly in the UI that recovery relies on Supabase's backups.
  - "create database" and "drop database" are DISABLED for Supabase.
    Only schema-level DDL is allowed, and only inside agent_data.

SQL GUARD (safety/sql_guard.py) must gain a dialect mode.
For Postgres, additionally BLOCK:
  COPY, CALL, DO, SET, RESET, GRANT, REVOKE, CREATE EXTENSION,
  CREATE FUNCTION / PROCEDURE / TRIGGER, TRUNCATE, VACUUM, ANALYZE,
  REINDEX, CLUSTER, LISTEN, NOTIFY, dblink, lo_import, lo_export,
  any write to pg_catalog or information_schema,
  and classify SELECT ... FOR UPDATE / FOR SHARE as a locking WRITE.
Never reuse db/manager.clean_identifier() for Postgres — it follows SQLite
identifier rules. Quote every identifier with the psycopg.sql module.

All identifiers and the schema name must be validated. The schema must stay
agent_data; block pg_catalog, information_schema, pg_toast and anything the
user types that is not a plain identifier.

================================================================
CONNECTION HYGIENE
================================================================

- Open a SHORT-LIVED connection per operation. Never cache a raw psycopg
  connection across a LangGraph interrupt() pause or a Streamlit rerun.
- prepare_threshold=None is already set in db/supabase.connect() — keep it.
- Always SET LOCAL search_path = agent_data.
- Always set statement_timeout (5s) and lock_timeout (2s).
- Reconnect on every call; the session pooler drops idle connections.
- The existing db/supabase.connect() context manager already does most of this.
  Reuse it; do not write a second connection path.

================================================================
SUGGESTED ORDER OF WORK
================================================================

1. Create db/backends/base.py and move SQLite behind it. Prove all 125 tests
   still pass. No behavior change yet.
2. Add agent/state.py backend field + UI data-source selector, default SQLite.
3. Implement postgres_backend.py read-only: list tables, read schema, preview
   SELECTs, show results in the existing explorer grid.
4. Make safety/sql_guard.py dialect-aware and add Postgres blocklist tests.
5. Add Supabase write preview (transaction + rollback) and wire it into
   prepare_sandbox / sandbox_run / execute_real.
6. Route the UI explorer through the backend so Tables / Data / Last SQL work
   for Supabase too.
7. Disable create/drop database in Supabase mode; show a Read-only or
   Read-write badge in the UI based on db.supabase.check_connection().
8. Update README.md and SUPABASE_SETUP.md.
9. Run the full suite and the app.

================================================================
VERIFICATION / DEFINITION OF DONE
================================================================

  .\.venv\Scripts\python.exe -m pytest -q          # all pass, old + new
  .\.venv\Scripts\python.exe -m db.supabase        # still reports read+write yes
  .\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1

Manual checks in the browser:
  [ ] App loads with NO DATABASE_URL set and behaves exactly as before (SQLite)
  [ ] Data source selector shows SQLite + Supabase
  [ ] Supabase selected -> agent_data tables listed, rows previewed
  [ ] A read query returns rows in the explorer
  [ ] A destructive Supabase change shows the approval card with the EXACT SQL
      and the measured row impact, and Reject leaves data untouched
  [ ] SQLite flow still works: Load sample database -> Run sample sales report
  [ ] Password never appears anywhere in the UI, logs, or toast messages

Do not start any model-provider work. The LLM layer in agent/llm.py is separate
and unchanged by this task.

If some part of true sandboxing is not achievable for Supabase, implement the
honest version and tell me the limitation instead of hiding it.
```

---

## Reference notes (not part of the prompt)

### Files touched so far

| File | Change |
|---|---|
| `db/supabase.py` | Connection, masking, validation, privilege checks, CLI checker |
| `tests/test_supabase.py` | URL/mask/schema/mode tests |
| `.env` | Live `DATABASE_URL`, `DB_SCHEMA=agent_data`, `DB_MODE=readwrite` |
| `.env.example` | Documented placeholders |
| `.gitignore` | Added `.streamlit/secrets.toml` |
| `requirements.txt` | Added `psycopg[binary]>=3.2,<4` |
| `SUPABASE_SETUP.md` | Full connection reference and checklist |

### Known pitfalls to mention if Claude gets stuck

- The pooler username **must** keep `.<project-ref>`; plain `postgres` returns
  `FATAL: (ENOIDENTIFIER) no tenant identifier provided`.
- Password in the URI needs percent-encoding: `%` → `%25`, `@` → `%40`.
- `st.html` does **not** execute `<script>` tags — only CSS works there.
- `dict_row` collapses duplicate column names; alias every `current_setting()`.
- Session pooler is port **5432**; transaction pooler (6543) has no prepared
  statements, and the direct host is IPv6-only on the free plan.
