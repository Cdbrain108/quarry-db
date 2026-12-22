# Quarry DB — End-to-End Execution Workflow

This document maps how a user request enters through `web/`, is orchestrated by `agent/`, is verified by `safety/` and `agent/` guards, and executes against `db/` and `workspace/`.

## 1. End-to-End Execution Diagram

```mermaid
flowchart TD
    UI["User / Frontend UI"] --> API["web/api.py (POST /session/turns) + identity.py"]
    API --> SESS["web/session.py (ThreadPoolExecutor) + session_store.py"]
    SESS --> GRAPH["agent/graph.py (LangGraph StateGraph + state.py + routing.py)"]

    subgraph S1["1. Discovery (agent/nodes -> db/)"]
        INT["intent.py -> inspect_env.py"] --> DISC["db/discovery.py + inspector.py + class_profile.py"]
        DISC -.-> WS1["workspace/*.db (Read Schema & Samples)"]
    end

    subgraph S2["2. Interpretation & Planning (agent/)"]
        DUAL["dual_interpret.py -> reconcile.py"] --> CLAR["clarify.py (HITL if ambiguous)"]
        DUAL --> PLAN["planner.py + intent_ir.py + contracts/ + planning/"]
        CLAR --> PLAN
        PLAN -.-> REL["db/relationships.py + agent/llm.py + key_pool.py"]
    end

    subgraph S3["3. SQL Gen, Safety Guards & Sandbox (agent/ -> safety/ -> db/)"]
        GEN["prepare_sandbox.py -> generate_sql.py"] --> CHK["static_check.py -> review_read.py"]
        CHK --> SG["safety/sql_guard.py / postgres_guard.py + guardians.py"]
        CHK --> EV["agent/evidence.py + sql_constraints.py + grain_guard.py"]
        SG --> SBOX["sandbox_run.py -> db/backends/ -> db/sandbox.py"]
        EV --> SBOX
        SBOX -.->|"Read-only SELECT"| OLAP["workspace/*.db or db/olap_cache.py (DuckDB)"]
        SBOX -.->|"Write / DDL Preview"| COPY["workspace/.sandboxes/*.db (Full Copy)"]
        SBOX --> REV["review_result.py"]
    end

    subgraph S4["4. Risk Gate, Live Execution & Response"]
        REV --> RG["risk_gate.py (safety/guardians.py: evaluate_guardians)"]
        RG -->|"Write / Destructive"| CONF["confirm.py (HITL Approval)"]
        CONF --> EXEC["execute_real.py -> db/executor.py + operation_lock.py"]
        EXEC -->|"Backup + Commit"| WS2["workspace/*.db + backups/"]
        RG -->|"Read-only"| RESP["respond.py"]
        EXEC --> RESP
    end

    GRAPH --> INT
    INT --> DUAL
    PLAN --> GEN
    RESP --> SESS
    SESS -->|"Result + Optional argus_analyst.py"| UI
```

## 2. Stage-by-Stage File Execution Breakdown

### Stage 0 — Request Entry & Background Session Dispatch (`web/`)
- **`web/api.py`**: Receives `POST /session/turns`, validates the request payload (`Turn` model), and checks Firebase JWT authentication via **`web/identity.py`**.
- **`web/session.py`**: Coordinates active `Workspace` sessions, prepares turn inputs (`prepare_turn`), and submits the LangGraph run asynchronously via `ThreadPoolExecutor(max_workers=4)` so the API server never blocks.
- **`web/session_store.py`**: Persists durable session metadata and turn history in SQLite.

### Stage 1 — Intent & Environment Discovery (`agent/` + `db/`)
- **`agent/graph.py` & `agent/state.py`**: Compiles the 17-node LangGraph `StateGraph` backed by `AgentState` and conditional edges in **`agent/routing.py`**.
- **`agent/nodes/intent.py` & `agent/nodes/inspect_env.py`**: Classifies intent and discovers relevant databases/tables using **`db/discovery.py`** (`discover_context`), **`db/inspector.py`** (schema reflection), and **`db/class_profile.py`** (observed column value samples) over **`workspace/*.db`**.

### Stage 2 — Dual Interpretation, Reconciliation & Planning (`agent/`)
- **`agent/nodes/dual_interpret.py` & `agent/nodes/reconcile.py`**: Runs parallel interpretations (`agent/spec_schemas.py`, `agent/llm.py`, `agent/key_pool.py`), compares canonical `IntentIR` (**`agent/intent_ir.py`**, **`agent/contracts/equivalence.py`**), and detects schema gaps (**`agent/contracts/gaps.py`**).
- **`agent/nodes/clarify.py` & `agent/hitl.py`**: Pauses execution for Human-in-the-Loop (HITL) clarification when genuine ambiguity exists.
- **`agent/nodes/planner.py`**: Builds validated execution steps using **`agent/contracts/read.py`**, **`agent/planning/dependencies.py`** (multi-stage anaphora & value bindings), **`agent/analytical_dag.py`**, **`db/relationships.py`**, and **`agent/schemas.py`**.

### Stage 3 — SQL Generation, Safety Guards & Sandbox Preview (`agent/` + `safety/` + `db/`)
- **`agent/nodes/prepare_sandbox.py` & `agent/nodes/generate_sql.py`**: Prepares context/examples (**`agent/memory_store.py`**) and generates SQL for each plan step.
- **`agent/nodes/static_check.py` & `agent/nodes/review_read.py`**: Validates every SQL statement before execution using:
  - **`safety/sql_guard.py`** / **`safety/postgres_guard.py`**: SQLGlot AST parsing, blocked functions, table/schema whitelisting, and risk classification (`read`, `write`, `destructive`).
  - **`safety/guardians.py`**: `validate_federated_sql()` for DuckDB cross-database reads.
  - **`agent/evidence.py`**, **`agent/sql_constraints.py`**, **`agent/grain_guard.py`**, **`agent/verification/`**: Join-fanout, contribution grain, period/conditional expression, and contract-obligation verification.
- **`agent/nodes/sandbox_run.py` & `agent/nodes/review_result.py`**: Executes SQL through **`db/backends/`** (`SQLiteBackend` / `PostgresBackend`) and **`db/sandbox.py`**:
  - **Read-only (`SELECT`)**: Runs zero-copy against `workspace/*.db` or **`db/olap_cache.py`** (DuckDB cache).
  - **Write / DDL**: Creates a full sandbox copy in `workspace/.sandboxes/*.db` (`copy_database`) to preview row effects safely.

### Stage 4 — Risk Gate, Live Commit & Response (`agent/` + `safety/` + `db/`)
- **`agent/nodes/risk_gate.py`**: Invokes `evaluate_guardians()` in **`safety/guardians.py`** (AST, Volume, Isolation, and Provenance guardians).
- **`agent/nodes/confirm.py`**: Pauses for explicit human approval (`review_lease` / HMAC token) for write or destructive plans.
- **`agent/nodes/execute_real.py`**: Calls **`db/executor.py`** (`run_plan`) with **`db/operation_lock.py`** and automatic snapshot backups in `workspace/backups/` to commit approved changes to **`workspace/*.db`**.
- **`agent/nodes/respond.py`**: Formats final answers, SQL, and tabular result grids back to **`web/session.py`** -> **`web/api.py`** -> UI (with optional post-query DataFrame profiling via **`agent/argus_analyst.py`**).
