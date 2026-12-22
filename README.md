# Quarry DB

> **Live Demo:** [https://quarry-db.web.app](https://quarry-db.web.app) · **Architecture Deep-Dive:** [ARCHITECTURE.md](ARCHITECTURE.md)

Quarry DB is a natural-language SQL workspace and multi-layer agentic data assistant for large local SQLite databases (including multi-million-row datasets like **IMDb** and **MovieLens 32M**), cross-database federated queries, and PostgreSQL / Supabase tunnels. You ask questions or request changes in plain English, and an **18-node LangGraph** state machine fast-paths common metadata/lookup requests, compiles deterministic inspection probes when applicable, runs dual semantic interpretation + contract reconciliation for complex analytical questions, validates every query through **4 Guardians**, join-fanout checks, and **SQLGlot**, accelerates analytical reads via an automatic **DuckDB `.olap_cache`**, isolates writes in a disposable sandbox, and pauses for **Human-in-the-Loop (HITL)** approval before applying SQLite mutations or destructive/bulk changes.

- **Architecture & Workflow Guide:** [ARCHITECTURE.md](ARCHITECTURE.md)
- **Local Setup:** [docs/SETUP.md](docs/SETUP.md)
- **Supabase Guide:** [docs/SUPABASE_SETUP.md](docs/SUPABASE_SETUP.md)

---

## Live Architecture & Key Capabilities

- **Live Web App:** Hosted on Firebase Hosting ([https://quarry-db.web.app](https://quarry-db.web.app)) backed by a FastAPI + Uvicorn API serving workspace sessions, DuckDB OLAP acceleration, and PostgreSQL/Supabase tunnel connections.
- **DuckDB OLAP Cache (`.olap_cache`):** Any SQLite database `>= 50 MiB` (`OLAP_CACHE_MIN_BYTES`) automatically materializes a compressed columnar `.duckdb` snapshot in `workspace/.olap_cache/` keyed by source `size` and `mtime_ns`. Read-only `SELECT`s transpile via SQLGlot (`sqlite -> duckdb`) with adaptive host-RAM limits and disk spill, falling back transparently to SQLite if needed.
- **4-Guardian Safety & Sandbox Engine:** Every SQL query passes AST inspection (`safety/sql_guard.py`, `safety/postgres_guard.py`), Guardian checks (`safety/guardians.py`), SQLite `set_authorizer` enforcement, and pre-write snapshot fingerprinting + backups before live execution.
- **Human-in-the-Loop (HITL) in Chat & Cards:** Destructive operations pause at `confirm` via LangGraph `interrupt()`. You can approve, cancel, or type revision feedback directly inside the chat composer (`#workspace-prompt`) or via the Guardian review card.
- **Conversation Memory & Error Recovery:** Retains `[db=...] [sql=...]` context across turns (including failed turns), routes conversational meta-questions directly via `conversation_qa`, and provides schema-grounded LLM explanations + offline database fallbacks during outages.
- **File Imports, Schema Cards & Federation:** Upload CSV/TSV/Excel/JSON/Parquet files into SQLite, inspect auto-generated ER Schema Model Cards, or query across multiple SQLite databases via DuckDB federation (`db/federated.py`).

---

## System Architecture & Request Flow

The React app sends chat requests to a local FastAPI server. FastAPI runs the stateful LangGraph pipeline (`agent/graph.py`, `agent/routing.py`) and sends progress, review cards, and results back to the workspace. Model keys and the Supabase connection string are read by the backend. The graph separates **understanding and planning** from **static verification**, **sandbox preview**, and **live execution**.

```mermaid
flowchart TD
    START([User Request]) --> intent_check[intent_check]
    intent_check -->|not_db / failed| respond[respond]
    intent_check -->|db request| inspect_env[inspect_env]

    inspect_env -->|list / list_tables / explain_schema / conversation_qa / failed| respond
    inspect_env -->|needs clarification| clarify[clarify]
    inspect_env -->|interpret| dual_interpret[dual_interpret]
    inspect_env -->|inspection probe| plan_inspection[plan_inspection]
    inspect_env -->|env ok| planner[planner]

    plan_inspection -->|probe SQL ready| prepare_sandbox
    plan_inspection -->|failed / next part| respond

    dual_interpret --> reconcile_node[reconcile_node]
    reconcile_node -->|needs input| clarify
    reconcile_node -->|spec ready| prepare_sandbox
    reconcile_node -->|needs planning| planner

    clarify -->|cancelled| respond
    clarify -->|needs env check| inspect_env
    clarify -->|env ok| planner

    planner -->|needs user input| clarify
    planner -->|failed| respond
    planner -->|plan ready| prepare_sandbox[prepare_sandbox]

    prepare_sandbox -->|failed| respond
    prepare_sandbox -->|sql step| generate_sql[generate_sql]
    prepare_sandbox -->|db action step| sandbox_run[sandbox_run]

    generate_sql -->|failed| respond
    generate_sql --> static_check[static_check]

    static_check -->|retry on error| generate_sql
    static_check -->|failed| respond
    static_check -->|valid AST| sandbox_run
    static_check -->|requirements check| review_read[review_read]
    review_read -->|verified| sandbox_run
    review_read -->|retry| generate_sql

    sandbox_run -->|retry on runtime error| generate_sql
    sandbox_run -->|result check| review_result[review_result]
    review_result -->|retry| generate_sql
    review_result -->|all steps verified| risk_gate
    sandbox_run -->|next step| sandbox_run
    sandbox_run -->|failed| respond
    sandbox_run -->|all steps verified| risk_gate[risk_gate]

    risk_gate -->|sqlite non-read / destructive or revised| confirm[confirm - HITL Interrupt]
    risk_gate -->|postgres read or safe write| execute_real[execute_real]

    confirm -->|approved| execute_real
    confirm -->|rejected with feedback| planner
    confirm -->|drop selection feedback| inspect_env
    confirm -->|clarify| clarify
    confirm -->|cancelled / max revisions| respond

    execute_real -->|more subrequests| advance_subrequest[advance_subrequest]
    advance_subrequest --> intent_check
    execute_real --> respond
    respond --> END([Final Summary & Results])
```

### Step-by-step breakdown

1. **Intent & Environment (`intent_check`, `inspect_env`, `clarify`):**
   Determines whether the prompt is a database task, identifies the target database and action, inspects the live schema, and pauses for clarification if the request or target database is ambiguous.
2. **Planning (`planner`):**
   Breaks the request into ordered steps (`plan`), specifying whether each step is a database lifecycle action (`create_database`, `select_database`, `drop_database`) or a SQL step with explicit expected `write_actions`.
3. **Static Guardrails (`static_check`):**
   Parses every generated SQL statement with **SQLGlot** (`safety/sql_guard.py`, `safety/postgres_guard.py`) before any database sees it:
   - Enforces one statement per item (up to 100,000 characters).
   - Blocks dangerous SQLite functions (`load_extension`, `readfile`, `writefile`, `eval`, `fts3_tokenizer`).
   - Verifies that `data_question` requests only produce read-only SQL.
   - Checks that actual table operations match the current plan step's declared `write_actions`.
   - On failure, feeds the exact error back to `generate_sql` (up to `MAX_SQL_ATTEMPTS = 3`).
4. **DuckDB OLAP Cache & Sandbox Preview (`prepare_sandbox`, `sandbox_run`, `db/olap_cache.py`):**
   - **Zero-Copy Read-Only OLAP (`>= 50 MiB`):** Large SQLite files (e.g. `imdb.db`, `movielens_32m.db`) skip sandbox file copying for reads. SQLGlot transpiles queries to DuckDB and runs them against `workspace/.olap_cache/<db>.duckdb` (rebuilt automatically whenever source `size` or `mtime_ns` changes), with transparent fallback to read-only SQLite.
   - **Write Sandboxing:** For writes/DDL on large DBs (`>= 50 MiB`), `copy_database` uses OS-level `shutil.copyfile` with extended timeouts (`120s`) and stale-sandbox cleanup retry; SQLite online `.backup()` is used when WAL files or locks are present. Runtime errors loop back to `generate_sql` for up to 3 self-healing attempts.
   - **Supabase PostgreSQL:** Runs read queries in a read-only transaction (with a 5-second statement timeout, 2-second lock timeout, and `search_path` pinned to `DB_SCHEMA`). Write previews replay inside a rolled-back transaction to measure affected rows safely.
5. **Risk Gate & Human-in-the-Loop (`risk_gate`, `confirm`):**
   See the safety section below.
6. **Live Execution (`execute_real`, `respond`):**
   Applies the verified plan in a single transaction, checks for schema/source drift against the preview, saves a SQLite backup before modifying an existing database, and summarizes the outcome with returned rows and executed SQL.

---

## Human-in-the-Loop (HITL) & Safety Model

Quarry DB classifies every statement and database action into one of three risk levels (`CONFIRM_ON = {"destructive"}`):

| Risk Level | Operations | Execution Behavior |
| --- | --- | --- |
| `read` | `SELECT`, set operations, `VALUES`, `select_database` | Runs automatically after static + preview checks |
| `write` | `INSERT`, scoped `UPDATE` (with `WHERE`), `create_database` | Pauses at `confirm` on SQLite; runs on PostgreSQL unless `revision_requires_approval` or escalated `> 100` rows |
| `destructive` | `DELETE`, `DROP`, `ALTER`, unscoped `UPDATE`, `UPDATE` with CTE/`REPLACE`, `INSERT OR REPLACE`, `drop_database` | **Always pauses at `confirm` via LangGraph `interrupt()`** |

When a run hits `confirm`, the UI halts execution and surfaces:
- The target database and backend (`sqlite` or `postgres`)
- The exact SQL statements or database actions queued for execution
- Measured effects from the sandbox or rolled-back preview
- Backend-specific warnings (e.g. SQLite pre-write backup notice, or PostgreSQL transactional rollback notice)

From there, you have three choices:
- **Approve:** Resumes the graph at `execute_real` and commits the verified plan in one transaction.
- **Reject with feedback:** Increments `revision_rounds` (up to `MAX_REVISION_ROUNDS = 2`), marks `revision_requires_approval = True`, and routes back to `planner`, `inspect_env`, or `clarify` so the agent revises the plan based on your instructions.
- **Cancel:** Aborts the run cleanly and discards any temporary sandbox state.

For local SQLite databases, Quarry DB also keeps up to 20 pre-write backups in `workspace/.backups/` and moves dropped databases to `workspace/.trash/` instead of deleting them outright.

---

## LLM Providers & Fallback Routing

`agent/llm.py` and `agent/key_pool.py` provide multi-key pool rotation, stage-budgeted timeouts (`plan_stage_attempts`), and closed/open/half-open circuit routing across:

- `inception` (`mercury-3`)
- `groq` (`qwen/qwen3.8-27b`; reasoning `openai/gpt-oss-120b`)
- `gemini` (`gemini-3.5-flash-lite`; reasoning `gemini-3-flash-preview`)
- `nvidia` (`minimaxai/minimax-m3.1-flash`)
- `cloudflare` (`@cf/meta/llama-3.3-70b-instruct-fp8-fast`)
- `mistral` (`mistral-small-latest`, plus optional `MISTRAL_ALTERNATE_API_KEY`)
- `openrouter` (`nvidia/nemotron-3.5-lightning:free`)
- `agentrouter` (default when unset, `deepseek-v4.1-flash`)
- `openai` (`gpt-4o-mini`; reasoning `gpt-5-mini`)
- `openai-compatible` (custom `LLM_BASE_URL` and `LLM_MODEL`)

Set `LLM_FALLBACK_PROVIDERS` (for example, `groq,mistral`) to automatically fall back in order if the primary provider fails or hits rate limits. **Last run activity** in the UI shows which provider route succeeded.

---

## Repository Structure

```text
.
├── ARCHITECTURE.md         # Detailed 18-node LangGraph, 4-Guardian & OLAP cache guide
├── firebase.json           # Firebase Hosting config (quarry-db.web.app)
├── frontend/               # React + Vite landing page and workspace
├── web/                    # FastAPI routes and chat sessions
├── config.py               # Environment settings and limits
├── requirements-core.txt   # Shared agent and database dependencies
├── requirements-web.txt    # FastAPI runtime dependencies
├── requirements-dev.txt    # Test dependencies (pytest)
├── .env.example            # Example environment configuration
├── agent/
│   ├── cli.py              # Interactive terminal CLI
│   ├── failures.py         # Typed FailureCode / FailureOutcome taxonomy & classification
│   ├── graph.py            # LangGraph StateGraph wiring and thread helpers
│   ├── join_support.py     # Join connectivity proof, Cartesian guard, SQLite outer-join rewrites
│   ├── key_pool.py         # Multi-key pools, EWMA latency tracking, and stage-aware circuit breaker
│   ├── llm.py              # Provider configuration, structured output, fallbacks
│   ├── meta_fastpath.py    # Zero-LLM schema, relationship, sample, distinct-values, and top-N fast paths
│   ├── prompts.py          # System prompts for intent, planning, SQL gen, response
│   ├── routing.py          # Conditional edge routing between nodes
│   ├── schemas.py          # Pydantic schemas for structured LLM outputs
│   ├── state.py            # AgentState TypedDict and turn initializer
│   └── nodes/              # 17 node modules (+ advance_subrequest in graph.py = 18 nodes)
├── db/
│   ├── demo.py             # Built-in retail_demo SQLite generator
│   ├── discovery.py        # Autonomous cross-database join & entity discovery
│   ├── executor.py         # Transactional SQLite execution & drift checks
│   ├── federated.py        # Multi-DB federated DuckDB query runner
│   ├── inspector.py        # Schema inspection & cached table row counts
│   ├── import_files.py     # File-to-SQLite imports
│   ├── manager.py          # Workspace, backup, and trash management
│   ├── olap_cache.py       # Native DuckDB columnar cache (.olap_cache)
│   ├── sandbox.py          # Disposable SQLite sandbox & authorizer lifecycle
│   ├── supabase.py         # Supabase connection validator & CLI check
│   └── backends/           # Backend abstraction (sqlite_backend, postgres_backend)
├── safety/
│   ├── guardians.py        # 4-Guardian verification & federated SQL checks
│   ├── sql_guard.py        # SQLGlot AST parser, risk classifier, SQLite rules
│   └── postgres_guard.py   # PostgreSQL schema scoping & guardrails
├── docs/
│   ├── SETUP.md            # Local setup, LLM config, and tests
│   └── SUPABASE_SETUP.md   # Supabase session pooler, grants, and preview behavior
└── tests/                  # Unit & integration tests (scripted LLM, no keys needed)
```

---

## Quick Start

### 1. Run locally (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
.\.venv\Scripts\python.exe -m uvicorn web.api:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) and choose **Try sample data**. The report runs without an API key. For development with Vite hot reload, see [local setup](docs/SETUP.md#development-with-vite).

### 2. Run the terminal CLI

```powershell
.\.venv\Scripts\python.exe -m agent.cli
```

### 3. Run the test suite

Tests use a scripted model and mocked connections, so no API key or live Supabase database is required:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

For file import rules and local model configuration, see [docs/SETUP.md](docs/SETUP.md). For database access and grants, see the [Supabase guide](docs/SUPABASE_SETUP.md).
