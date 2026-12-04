# Quarry DB

Quarry DB is a natural-language SQL workspace for local SQLite databases and Supabase PostgreSQL. You describe what you want to inspect or change in plain English, and a LangGraph agent plans the steps, validates the SQL with SQLGlot, tests it against a sandbox or rolled-back transaction, and asks for your approval before applying destructive changes.

- **Live App:** `[Streamlit Community Cloud URL pending — add live link here]`
- **Setup & Deployment:** [docs/SETUP.md](docs/SETUP.md)
- **Supabase Guide:** [docs/SUPABASE_SETUP.md](docs/SUPABASE_SETUP.md)

---

## What it does

- **Split-pane Streamlit studio (`app.py`):** Chat on the left; live database explorer on the right with table list, row previews, query results, and the exact SQL from the last run.
- **Zero-key sample mode:** Load the built-in `retail_demo` SQLite database and run the sample sales report without configuring an LLM API key or external database.
- **Dual database backends:** Switch between local SQLite files (`workspace/`) and a remote Supabase PostgreSQL schema (`agent_data` by default, with `read` or `readwrite` mode).
- **Terminal CLI (`agent/cli.py`):** Run the same LangGraph workflow directly from the terminal (`python -m agent.cli`).

---

## System Architecture & Request Flow

Every chat request runs through a stateful LangGraph pipeline (`agent/graph.py`, `agent/routing.py`). The graph separates **understanding and planning** from **static verification**, **sandbox preview**, and **live execution**.

```mermaid
flowchart TD
    START([User Request]) --> intent_check[intent_check]
    intent_check -->|not_db / failed| respond[respond]
    intent_check -->|db request| inspect_env[inspect_env]

    inspect_env -->|list / list_tables / failed| respond
    inspect_env -->|needs clarification| clarify[clarify]
    inspect_env -->|env ok| planner[planner]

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

    sandbox_run -->|retry on runtime error| generate_sql
    sandbox_run -->|next step| sandbox_run
    sandbox_run -->|failed| respond
    sandbox_run -->|all steps verified| risk_gate[risk_gate]

    risk_gate -->|destructive or revised| confirm[confirm - HITL Interrupt]
    risk_gate -->|read or safe write| execute_real[execute_real]

    confirm -->|approved| execute_real
    confirm -->|rejected with feedback| planner
    confirm -->|drop selection feedback| inspect_env
    confirm -->|clarify| clarify
    confirm -->|cancelled / max revisions| respond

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
4. **Sandbox / Transactional Preview (`prepare_sandbox`, `sandbox_run`):**
   - **SQLite:** Clones the target `.db` file into a disposable copy under `workspace/.sandbox/` and executes each step with a 5-second timeout (`SANDBOX_TIMEOUT_SEC`). Runtime errors loop back to `generate_sql` for self-healing retries.
   - **Supabase PostgreSQL:** Runs read queries in a read-only transaction (with a 5-second statement timeout, 2-second lock timeout, and `search_path` pinned to `DB_SCHEMA`). Write previews replay inside a transaction that rolls back, measuring affected row counts without committing.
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
| `write` | `INSERT`, scoped `UPDATE` (with `WHERE`), `create_database` | Runs automatically after sandbox/transactional preview |
| `destructive` | `DELETE`, `DROP`, `ALTER`, unscoped `UPDATE`, `UPDATE` with CTE/`REPLACE`, `INSERT OR REPLACE`, `drop_database` | **Pauses at `confirm` via LangGraph `interrupt()`** |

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

`agent/llm.py` supports OpenAI-compatible structured output (`json_mode` by default, or `json_schema` / `function_calling`) across:

- `agentrouter` (default, `deepseek-v4.1-flash`)
- `gemini` (`gemini-3.1-flash-lite`)
- `groq` (`openai/gpt-oss-20b`)
- `mistral` (`mistral-small-latest`, plus optional `MISTRAL_ALTERNATE_API_KEY`)
- `openai` (`gpt-4o-mini`)
- `openai-compatible` (custom `LLM_BASE_URL` and `LLM_MODEL`)

Set `LLM_FALLBACK_PROVIDERS` (for example, `groq,mistral`) to automatically fall back in order if the primary provider fails or hits rate limits. **Last run activity** in the UI shows which provider route succeeded.

---

## Repository Structure

```text
.
├── app.py                  # Streamlit split-pane workspace entrypoint
├── config.py               # Environment / Streamlit Secrets settings and limits
├── requirements.txt        # Runtime dependencies
├── requirements-dev.txt    # Test dependencies (pytest)
├── .env.example            # Example environment configuration
├── .streamlit/
│   └── config.toml         # Streamlit dark theme & client settings
├── agent/
│   ├── cli.py              # Interactive terminal CLI
│   ├── graph.py            # LangGraph StateGraph wiring and thread helpers
│   ├── llm.py              # Provider configuration, structured output, fallbacks
│   ├── prompts.py          # System prompts for intent, planning, SQL gen, response
│   ├── routing.py          # Conditional edge routing between nodes
│   ├── schemas.py          # Pydantic schemas for structured LLM outputs
│   ├── state.py            # AgentState TypedDict and turn initializer
│   └── nodes/              # Individual graph nodes (clarify, confirm, sandbox_run, etc.)
├── db/
│   ├── demo.py             # Built-in retail_demo SQLite generator
│   ├── executor.py         # Transactional SQLite execution & drift checks
│   ├── inspector.py        # Schema inspection helpers
│   ├── manager.py          # Workspace, backup, and trash management
│   ├── sandbox.py          # Disposable SQLite sandbox lifecycle
│   ├── supabase.py         # Supabase connection validator & CLI check
│   └── backends/           # Backend abstraction (sqlite_backend, postgres_backend)
├── safety/
│   ├── sql_guard.py        # SQLGlot AST parser, risk classifier, SQLite rules
│   └── postgres_guard.py   # PostgreSQL schema scoping & guardrails
├── ui/
│   ├── cache.py            # Cached schema & connection status helpers
│   ├── chat.py             # Chat history, HITL approval UI, suggestion chips
│   ├── intro.py            # Welcome / intro flow
│   ├── panel.py            # Right-hand database explorer & Last SQL panel
│   ├── studio.css          # Custom workspace styling
│   └── styles.py           # SVG marks and HTML/CSS injection
├── docs/
│   ├── SETUP.md            # Local setup, LLM config, and Streamlit Cloud deploy
│   └── SUPABASE_SETUP.md   # Supabase session pooler, grants, and preview behavior
└── tests/                  # Unit & integration tests (scripted LLM, no keys needed)
```

---

## Quick Start

### 1. Run locally (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501`. You can click **Load sample database → Run sample sales report** immediately without setting an API key.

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

For full configuration details (Streamlit Community Cloud deployment, LLM provider keys, and Supabase session pooler setup), see [docs/SETUP.md](docs/SETUP.md) and [docs/SUPABASE_SETUP.md](docs/SUPABASE_SETUP.md).
