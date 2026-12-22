# Quarry DB — Complete System & Agentic Architecture Guide

Quarry DB is an AI-powered, multi-database **Text-to-SQL & Analytical Intelligence** platform built on **LangGraph**, **FastAPI**, **React**, **SQLite**, **DuckDB**, and **Supabase PostgreSQL**.

---

## 1. End-to-End LangGraph Agentic Workflow

Every user message enters a deterministic **LangGraph state machine** ([`agent/graph.py`](agent/graph.py)) backed by `AgentState` ([`agent/state.py`](agent/state.py)) and `InMemorySaver` checkpointing (which enables pause/resume for clarifications and Human-in-the-Loop approvals).

```mermaid
flowchart TD
    START([START]) --> intent_check
    intent_check -->|not_db / greeting / identity / creator| respond
    intent_check -->|db_task / data_question / needs_schema| inspect_env
    inspect_env -->|missing DB / list / explain_schema / conversation_qa| respond
    inspect_env -->|ambiguous DB| clarify
    inspect_env -->|fast path| planner
    inspect_env -->|inspection probe| plan_inspection
    inspect_env -->|standard read| dual_interpret
    plan_inspection -->|probe SQL ready| prepare_sandbox
    plan_inspection -->|failed| respond
    plan_inspection -->|more subrequests| advance_subrequest
    dual_interpret --> reconcile_node
    reconcile_node -->|ask_user| clarify
    reconcile_node -->|high-confidence spec| prepare_sandbox
    reconcile_node -->|needs planner| planner
    planner -->|ambiguous| clarify
    clarify --> planner
    planner -->|steps ready| prepare_sandbox
    prepare_sandbox -->|fast path sql| sandbox_run
    prepare_sandbox --> generate_sql
    generate_sql -->|explain_schema| respond
    generate_sql --> static_check
    static_check -->|syntax / AST / evidence repair| generate_sql
    static_check -->|read_requirements| review_read
    static_check -->|verified| sandbox_run
    review_read -->|verified| sandbox_run
    review_read -->|repair| generate_sql
    sandbox_run -->|runtime error repair| generate_sql
    sandbox_run -->|read_preview result check| review_result
    sandbox_run -->|more steps| generate_sql
    sandbox_run -->|all steps dry-run| risk_gate
    review_result -->|retry| generate_sql
    review_result -->|verified| risk_gate
    risk_gate -->|postgres read or safe write| execute_real
    risk_gate -->|sqlite write or destructive / postgres destructive or bulk >100 rows| confirm
    confirm -->|approved| execute_real
    confirm -->|rejected / revised| planner
    execute_real -->|more subrequests| advance_subrequest
    advance_subrequest --> intent_check
    execute_real --> respond
    respond --> END([END])
```

---

## 2. The 18 LangGraph Nodes (and What Each One Does)

Verified directly against [`build_graph()` in `agent/graph.py`](agent/graph.py): 17 node modules under `agent/nodes/` plus `advance_subrequest` in `agent/graph.py`.

| # | Node | File | Exact Role |
|---:|---|---|---|
| 1 | **`intent_check`** | `agent/nodes/intent.py` | Fast-paths greetings, creator/identity, `list`/`list_tables`, schema/relationship explanations (`agent/meta_fastpath.py`), follow-up run-history Q&A, unambiguous counts, sample rows, distinct values, and single-table `top N`. Otherwise uses `IntentResult`. |
| 2 | **`inspect_env`** | `agent/nodes/inspect_env.py` | Inspects SQLite/Supabase databases (`cached_schema_and_counts`), scopes tables, and runs cross-DB discovery (`db/discovery.py`) when requested or multi-DB cues exist without spurious single-DB federation. |
| 3 | **`plan_inspection`** | `agent/nodes/plan_inspection.py` | Compiles verified deterministic inspection jobs (join row-count profiles, histograms, grain examples via `db/join_probes.py`) into ordinary read-only plan steps handed into the protected sandbox/guardian pipeline. Never executes SQL directly. |
| 4 | **`dual_interpret`** | `agent/nodes/dual_interpret.py` | Runs independent Reader A & Reader B semantic parsers in parallel into `TaskSpec` with bounded DB value profiling (`<db_data>` isolation) and fingerprint-keyed interpretation caching. |
| 5 | **`reconcile_node`** | `agent/nodes/reconcile.py` | Diffs Reader A and Reader B semantically (`agent/contracts/equivalence.py`), suppresses non-material paraphrases, probes ambiguous distributions, bridges converged specs (`agent/spec_bridge.py`), or raises genuine clarifications / schema-absence abstentions. |
| 6 | **`planner`** | `agent/nodes/planner.py` | Executes deterministic tier-0 SQL synthesis (counts, samples, distinct values, top-N, numeric ranges, catalog rankings), or plans multi-step reads/writes with `IntentIR` contract binding and schema-graph connectivity proofs (`agent/join_support.py`). |
| 7 | **`clarify`** | `agent/nodes/clarify.py` | Pauses execution with `interrupt()` for up to `MAX_CLARIFY_ROUNDS = 3` rounds of user clarification before resuming. |
| 8 | **`prepare_sandbox`** | `agent/nodes/prepare_sandbox.py` | Enters **zero-copy read-only mode** for reads/federation, or snapshots SQLite `.db` files into `workspace/.sandbox/` with SHA-256 fingerprinting for writes/DDL. |
| 9 | **`generate_sql`** | `agent/nodes/generate_sql.py` | Emits dialect-accurate SQL (`SqlResult`) with repair context (`rejected_sql`, grain hints, outer/self/cross join guidance), or uses pre-verified `verified_read_sql` in zero LLM calls. |
| 10 | **`static_check`** | `agent/nodes/static_check.py` | Enforces SQLGlot AST guards (`safety/sql_guard.py`, `safety/guardians.py`), join fanout checks (`agent/evidence.py`), unrequested Cartesian join rejection, SQLite `RIGHT`/`FULL OUTER` AST rewrite verification (`agent/join_support.py`), and `IntentIR` contract checks (bounded retries up to `MAX_SQL_ATTEMPTS = 3`). |
| 11 | **`review_read`** | `agent/nodes/review_read.py` | Verifies complex multi-clause SQL against extracted `read_requirements` before database execution. |
| 12 | **`sandbox_run`** | `agent/nodes/sandbox_run.py` | Runs verified SQLite/DuckDB OLAP cache/federated reads (rewriting `RIGHT`/`FULL OUTER` joins transparently for SQLite while keeping native joins in DuckDB/Postgres) or sandboxed writes; retries DuckDB compatibility errors safely on SQLite or bounded repair. |
| 13 | **`review_result`** | `agent/nodes/review_result.py` | Runs deterministic post-execution result grain and semantic verification (`ResultReview`), catching unexpected empty filters or unreduced fanout rows. |
| 14 | **`risk_gate`** | `agent/nodes/risk_gate.py` | Runs `evaluate_guardians` (`read`, `write`, `destructive`). Data reads run automatically; SQLite non-read mutations and Postgres operations in `CONFIRM_ON = {"destructive"}` (including bulk writes `> 100` rows or revised plans) route to `confirm`. |
| 15 | **`confirm`** | `agent/nodes/confirm.py` | Pauses via `interrupt()` with the Human-in-the-Loop Approval Card showing exact SQL, sandbox row effects, and warnings until the user clicks **Approve**, **Cancel**, or **Revise**. |
| 16 | **`execute_real`** | `agent/nodes/execute_real.py` | Verifies live SHA-256 fingerprint match against preview, saves a pre-write backup to `workspace/.backups/`, and commits atomically. |
| 17 | **`advance_subrequest`** | `agent/graph.py` | Advances multi-question queues (`subrequests`) sequentially while carrying forward run context and `run_id` bindings. |
| 18 | **`respond`** | `agent/nodes/respond.py` | Cleans up sandboxes and returns zero-LLM schema/relationship explanations, natural narration strictly verified against result grids (`validate_narration`), or typed `FailureOutcome` explanations (`agent/failures.py`). |

---

## 3. The 4 Safety Guardians & Self-Rectifying Checks

1. **AST & Dialect Guardian:** Parses every query with **SQLGlot** across SQLite, DuckDB, and PostgreSQL dialects—blocking stacked multi-statement writes, dangerous functions, DDL/write smuggling inside read queries, and unrequested Cartesian joins (`agent/join_support.py`).
2. **Volume & Impact Guardian:** Dry-runs mutations in an isolated sandbox first and escalates any bulk write (`> 100` rows) to `destructive`; all SQLite writes and all `destructive` operations require Human-in-the-Loop approval at `confirm`.
3. **Isolation & Drift Guardian:** Enforces `PRAGMA query_only = ON` / read-only DuckDB connections for read queries, checks **SHA-256 fingerprints** before committing live writes, and creates pre-write backups (`workspace/.backups/`).
4. **Provenance & Evidence Guardian:** Enforces M:N/1:N join-fanout grain checks (`agent/evidence.py`, `agent/verification/`), `IntentIR` entity/output preservation (`agent/intent_ir.py`), and numeric grid-consistency narration (`validate_narration`)—never fabricating numbers or silently masking failed attempts (`agent/failures.py`).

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
4. **Transparent Execution:** Read-only `SELECT` queries are transpiled from SQLite syntax to DuckDB syntax via `sqlglot`, executed in parallel DuckDB (adaptive memory limit based on host RAM), and fall back transparently to SQLite if any SQLite-specific syntax isn't supported.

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

## 7. Deployment Topology

- **Frontend (Firebase Hosting):** `https://quarry-db.web.app` serves the React/Vite bundle (`frontend/dist`) globally over HTTPS.
- **Backend API (FastAPI + Uvicorn):** Runs `web.api:app` over HTTPS serving workspace sessions, DuckDB `.olap_cache`, local SQLite datasets, and user-supplied PostgreSQL / Supabase tunnel connections.
