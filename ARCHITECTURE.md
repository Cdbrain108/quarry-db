# Quarry DB — Complete System & Agentic Architecture Guide

Quarry DB is an AI-powered, multi-database **Text-to-SQL & Analytical Intelligence** platform built on **LangGraph**, **FastAPI**, **React**, **SQLite**, **DuckDB**, and **Supabase PostgreSQL**.

---

## 1. End-to-End LangGraph Agentic Workflow

Every user message enters a deterministic **LangGraph state machine** ([`agent/graph.py`](agent/graph.py)) backed by `AgentState` ([`agent/state.py`](agent/state.py)) and `InMemorySaver` checkpointing (which enables pause/resume for clarifications and Human-in-the-Loop approvals).

```mermaid
flowchart TD
    START([START]) --> intent_check
    intent_check -->|not_db / greeting / identity / creator| respond
    intent_check -->|db_task / data_question| inspect_env
    inspect_env -->|missing DB / invalid| respond
    inspect_env -->|need scope| clarify
    inspect_env -->|ready| planner
    planner -->|ambiguous| clarify
    clarify --> planner
    planner -->|steps ready| prepare_sandbox
    prepare_sandbox --> generate_sql
    generate_sql -->|explain_schema| respond
    generate_sql --> static_check
    static_check -->|syntax / guard error| generate_sql
    static_check -->|verified| sandbox_run
    sandbox_run -->|more steps| generate_sql
    sandbox_run -->|all steps dry-run| risk_gate
    risk_gate -->|read or safe write| execute_real
    risk_gate -->|destructive or bulk >100 rows| confirm
    confirm -->|approved| execute_real
    confirm -->|rejected / revised| respond
    execute_real --> respond
    respond --> END([END])
```

---

## 2. The 11 LangGraph Nodes (and What Each One Does)

| # | Node | File | Exact Role |
|---:|---|---|---|
| 1 | **`intent_check`** | `agent/nodes/intent.py` | Fast-paths greetings (`hi`/`hello`), creator (`Anuj Kesharwani`), identity (`Quarry DB`), list DBs/tables, and schema explanations (`EXPLAIN_SCHEMA`). Otherwise uses the LLM (`IntentResult`) to classify `db_task`, `data_question`, or `not_db`. |
| 2 | **`inspect_env`** | `agent/nodes/inspect_env.py` | Inspects available SQLite/Supabase databases, loads cached schemas & row counts (`cached_schema_and_counts`), and runs **autonomous cross-DB discovery** (`db/discovery.py`) when `auto_discover` is enabled or multiple DBs are selected. |
| 3 | **`planner`** | `agent/nodes/planner.py` | Uses the LLM (`PlanResult`) to break the request into ordered steps (`select_database`, `create_database`, `drop_database`, or `sql`) and declares any `write_actions`. If the request is ambiguous (e.g., `"delete rows?"` without a table/condition), emits `questions`. |
| 4 | **`clarify`** | `agent/nodes/clarify.py` | Pauses the LangGraph execution with `interrupt()` to ask the user up to 3 rounds of clarifying questions in the UI before resuming seamlessly. |
| 5 | **`prepare_sandbox`** | `agent/nodes/prepare_sandbox.py` | Prepares execution safely. For **read-only SQLite** plans (and federated DuckDB plans), enters **zero-copy read mode** (`read_only=True`, no file copy). For **write/DDL** plans, snapshots the SQLite `.db` into `workspace/.sandbox/` with a SHA-256 fingerprint. |
| 6 | **`generate_sql`** | `agent/nodes/generate_sql.py` | Generates type-safe, dialect-accurate SQL statements (`SqlResult`) for the current plan step using only verified schema metadata. Skips SQL generation for `explain_schema`. |
| 7 | **`static_check`** | `agent/nodes/static_check.py` | Runs **SQLGlot AST validation** (`safety/sql_guard.py` / `safety/guardians.py`) before any SQL executes—blocking stacked writes, unapproved `PRAGMA`s, host-file functions, and syntax errors (retrying up to `MAX_SQL_ATTEMPTS = 3`). |
| 8 | **`sandbox_run`** | `agent/nodes/sandbox_run.py` | Dry-runs SQL in the isolated sandbox (for writes) or executes directly in **zero-copy read mode** (`run_readonly_query` / DuckDB OLAP cache / `run_federated_query`). Measures exact row impact without modifying live data. |
| 9 | **`risk_gate`** | `agent/nodes/risk_gate.py` | Evaluates total measured risk (`read`, `write`, `destructive`) and row impact. Read queries and small safe writes proceed automatically; **destructive queries (`DROP`, `DELETE`) or bulk writes (`> 100` rows)** escalate to `confirm`. |
| 10 | **`confirm`** | `agent/nodes/confirm.py` | Pauses the graph via `interrupt()` and displays an interactive **Human-in-the-Loop (HITL) Approval Card** showing the exact SQL, affected rows, and warnings. Nothing touches the live DB until the user clicks **Approve**. |
| 11 | **`execute_real`** | `agent/nodes/execute_real.py` | Verifies the live database's SHA-256 fingerprint hasn't drifted while waiting for approval, saves a pre-write backup to `workspace/.backups/`, and commits the approved changes atomically. |
| 12 | **`respond`** | `agent/nodes/respond.py` | Cleans up any temporary sandbox and synthesizes a grounded, natural-language answer from the verified rows, effects, schema facts, or refusal/identity/creator handlers. |

*Bonus on-demand module:* **`Argus AI Analyst`** (`agent/argus_analyst.py`) runs deterministic EDA (Data Health Score, Tukey IQR outliers, correlations, SVG chart specs) only when explicitly triggered from the top bar or an analytical deep-dive.

---

## 3. The 4 Safety Guardians

1. **AST & Dialect Guardian:** Parses every query with **SQLGlot** across SQLite, DuckDB, and PostgreSQL dialects—blocking stacked multi-statement writes, dangerous functions, and DDL/write smuggling inside read queries.
2. **Volume & Impact Guardian:** Dry-runs mutations in an isolated sandbox first and forces Human-in-the-Loop approval whenever a `DELETE`, `DROP`, DDL change, or bulk write (`> 100` rows) is detected.
3. **Isolation & Drift Guardian:** Enforces `PRAGMA query_only = ON` for read queries, checks **SHA-256 fingerprints** before committing live writes, and creates pre-write backups (`workspace/.backups/`).
4. **Provenance & Evidence Guardian:** Grounds every natural-language answer strictly in verified SQL outputs, table counts, and foreign-key metadata—never fabricating numbers.

---

## 4. What Is DuckDB, and Why Do We Use It?

- **SQLite** is an **OLTP (row-oriented)** database: it stores each row's columns together on disk and processes queries mostly single-threaded. That makes it great for small transactional edits, but slow (`> 30s`) when joining millions of rows across 5–7 tables.
- **DuckDB** is an **in-process OLAP (column-oriented, vectorized)** analytical database:
  - Stores each **column** contiguously and compressed, so a query summing `l_extendedprice * (1 - l_discount)` only reads those two columns instead of all 16 columns of `lineitem`.
  - Executes **parallel hash joins** across CPU cores in vectorized batches.
  - Also powers **cross-database federated joins** (`db/federated.py`), allowing Quarry DB to join tables across two separate `.db` files in a single SQL query.

---

## 5. What Is the `.olap_cache` (DuckDB Cache) and How Does It Work?

Implemented in [`db/olap_cache.py`](db/olap_cache.py) and wired into [`run_readonly_query`](db/sandbox.py):

1. **Threshold (`>= 50 MiB`):** Small SQLite databases run directly in SQLite (`< 1 ms`). Any SQLite database `50 MiB` or larger (such as `tpch_sf1.db` at `2.08 GB`) automatically builds a companion columnar cache at `workspace/.olap_cache/<name>.duckdb` (`266 MB` compressed!).
2. **Type Inference (`typeof()`):** Because SQLite often leaves columns untyped (`""`), `ensure_duckdb_cache()` samples each column with SQLite `typeof()` and casts integers to `BIGINT` and floats/decimals to `DOUBLE` before materializing the DuckDB tables.
3. **Freshness Tracking (`.meta.json`):** Stores the source `.db`'s `size` and `mtime_ns`. If an approved write modifies the live SQLite database, the cache is automatically invalidated and rebuilt.
4. **Transparent Execution:** Read-only `SELECT` queries are transpiled from SQLite syntax to DuckDB syntax via `sqlglot`, executed in parallel DuckDB (`384 MB` memory limit on the cloud VM), and fall back transparently to SQLite if any SQLite-specific syntax isn't supported.

*Benchmark impact on `tpch_sf1` (`8.66M` rows):*
- **5-table CTE + `DENSE_RANK()` window query:** `> 30s` timeout in SQLite → **`5.01s`** in DuckDB OLAP.
- **7-table profit + `LAG()` YoY query:** `11.35s–>30s` in SQLite → **`1.62s`** in DuckDB OLAP.
- **6M-row TPC-H Q1 scan:** `8.39s–23.29s` in SQLite → **`0.77s`** in DuckDB OLAP.

---

## 6. Why Do We Need Indexing (and Columnar Statistics)?

- **Without an index:** Finding rows matching `WHERE o_orderdate >= '1995-03-01'` forces a **full table scan**, reading all `1,500,000` rows of `orders` one by one.
- **With a B-Tree index (`idx_orders_date`):** SQLite jumps directly to the matching date range in `O(log N)` steps.
- **With a Covering Index (`idx_lineitem_q1_cover`):** All columns needed by TPC-H Q1 live inside the index itself, cutting a 6M-row scan in SQLite from `~23s` down to `~8.4s`.
- **Why DuckDB goes even further:** Instead of millions of random B-Tree pointer hops across a `2.08 GB` file, DuckDB uses **columnar compression + min/max zone maps** (skipping entire row groups that don't match a filter) and **in-memory hash joins**, making multi-table analytics **5x–30x faster**.

---

## 7. Production Deployment Topology

- **Frontend (Firebase Hosting):** `https://quarry-db.web.app` serves the React/Vite bundle (`frontend/dist`) globally over HTTPS.
- **Backend (Google Cloud VM `autoapply-worker` / `34.59.2.73`):** Runs `quarry-db.service` (`uvicorn web.api:app` on `127.0.0.1:8016`) behind `nginx` HTTPS reverse proxy (`https://34-59-2-73.sslip.io/quarry/api/...`), alongside `workspace/tpch_sf1.db` (`2.08 GB`) and its pre-warmed `.olap_cache/tpch_sf1.duckdb` (`266 MB`).
