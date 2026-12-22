# GPT Astra Architecture Prompt — Intelligent Front-Door Router & Hybrid Conversational Data Assistant

> Copy and paste everything below into GPT Astra.

---

You are reviewing the architecture of **Quarry DB**, a production-oriented Text-to-SQL and conversational data workspace built with:

- **API & Sessions:** FastAPI (`web/api.py`, `web/session.py`, `web/session_store.py`, `web/identity.py`)
- **Agent Orchestration:** LangGraph (`agent/graph.py`, `agent/routing.py`, `agent/state.py`, `agent/nodes/*`)
- **Schema Discovery & Backends:**
  - SQLite (`db/discovery.py`, `db/inspector.py`, `db/backends/sqlite_backend.py`)
  - DuckDB OLAP acceleration (`db/olap_cache.py`)
  - Per-session, read-only, in-memory PostgreSQL / Supabase tunnels (`db/pg_tunnel.py`, `db/backends/postgres_backend.py`)
  - Fast vectorized CSV / Parquet / Excel / JSON / DB importer (`db/import_files.py`)
- **Verification & Safety Layer:**
  - SQLGlot AST guard (`safety/sql_guard.py`, `safety/postgres_guard.py`)
  - Four Guardians (`safety/guardians.py`)
  - Constraint & contract checkers (`agent/sql_constraints.py`, `agent/contracts/*`, `agent/verification/proofs.py`)
  - Sandbox previews (`db/sandbox.py`), durable HITL write approvals, `SqliteSaver` checkpoints
  - Production 25s turn deadline (`QUARRY_TURN_DEADLINE_SEC`), `QUARRY_NEW_FLOW=1`

---

## 1. Current Architecture & Entry Flow

Every user message in `web/session.py` enters LangGraph at `START -> intent_check`:

| Turn class today | Graph path | SQL generated? |
|---|---|---|
| Greetings, identity, creator, pure chat history (`not_db`, `conversation_qa`) | `intent_check -> respond` | No |
| `list`, `list_tables`, `explain_schema` (includes conceptual "why" questions after recent fix) | `intent_check -> inspect_env -> respond` (inspected schema + `LIMIT 4` samples) | No |
| Unambiguous single-table counts, sample rows, distinct values, simple top-N (`_uses_deterministic_fast_path`) | `intent_check -> inspect_env -> planner -> ...` | Skips `dual_interpret` |
| Open-ended data questions (joins, aggregations, rankings, writes) | `intent_check -> inspect_env -> dual_interpret -> reconcile_node -> planner -> prepare_sandbox -> generate_sql -> static_check -> sandbox_run -> review_result -> risk_gate -> confirm/execute_real -> respond` | Yes (verified) |

---

## 2. Core Problem Statement

We want **Quarry DB to behave like an intelligent conversational data colleague**, not just a rigid SQL generator that forces every question through the full heavy pipeline.

Specifically, **four classes of natural human requests** expose weaknesses in our current routing:

1. **Purely conversational / conceptual questions about the data model:**
   - *"Why here we having different timestamp for each movie id?"*
   - *"Wait, why does that repeat?"*
   - *"So this column isn't the release date?"*
   - *"What's the difference between table A and table B here?"*
2. **Hybrid conversational + lightweight operational/inspection questions** (crucial requirement):
   - *"If I want to join table X with table Y, what common attributes / join keys exist between them?"*
   - *"If we merge table X and table Y with an INNER JOIN (or LEFT / RIGHT / FULL JOIN), how many rows will the result have?"*
   - *"Will joining X to Y cause duplicate rows / fan-out, and are there unmatched keys in either table?"*
   - *"Why are there multiple timestamps per movieId — show me one example movie with the most."*
   These require **both** real backend checks (schema/FK inspection, common-column discovery, bounded/exact SQL probes such as `COUNT(*)`, `COUNT(DISTINCT key)`, anti-join counts, or `LIMIT` samples) **and** a clear, natural, colleague-style conversational answer — **not** a cold SQL failure, timeout, or wall of internal jargon.
3. **Brittle regex vs LLM routing seam:**
   - Right now, fast paths rely on growing regex patterns (`GREETINGS`, `LIST_TABLES`, `EXPLAIN_SCHEMA`, `looks_like_conceptual_schema_question`, etc.).
   - Natural phrasing varies endlessly (typos, informal English, Hinglish, multi-turn follow-ups), so regexes miss edge cases and push simple/conversational turns into the slow 4–6 LLM-call SQL pipeline (`dual_interpret -> generate_sql`), burning free-tier quota and risking 25s timeouts.
4. **Database routing before schema inspection:**
   - Multiple large databases sit in the workspace simultaneously (e.g., `movielens_32m` with 34.3M rows + `imdb` with 5.6M rows + `tpch_sf1` with 8.6M rows).
   - Previously, the intent LLM guessed a DB name without seeing schemas, and `discover_context()` scored per-table hits instead of DB-level coverage.

---

## 3. Concrete Failure Traces Observed Recently

1. **Conceptual "why" question timed out (`24.8s`):**
   - Prompt: `"Why here we having different timestamp for each movie id?"` (active DB: `movielens_32m`)
   - Before fix: fell through `intent.py` into `dual_interpret` + `generate_sql` (`16.5s` LLM wait), then executed a 32M-row `GROUP BY r.movieId HAVING COUNT(DISTINCT r.timestamp) > 1`, exceeding the 25s turn deadline.
   - After adding `looks_like_conceptual_schema_question()`, camelCase tokenization (`movieId -> movie, id`), and DB-level token coverage in `db/discovery.py`: auto-routed to `movielens_32m` and answered conversationally with real `rated_on` / `tagged_on` sample rows in **`2.2s`**.
2. **Silent wrong database switch (`movielens_32m` -> `imdb`):**
   - Exact same question switched to `imdb` (which has `movies`, `movies_directors`, `movies_genres` — **no** `timestamp` column) because `_tokenize()` lowercased before splitting camelCase and `imdb` had more table-name hits.
3. **False-positive verifier rejection on valid `UNION`:**
   - Prompt: `"can you merge movieids from all different tables"`
   - Generated SQL: `SELECT movieId FROM (SELECT movieId FROM movies UNION SELECT movieId FROM links UNION SELECT movieId FROM movie_genres UNION SELECT movieId FROM ratings UNION SELECT movieId FROM tags) AS all_ids ORDER BY movieId ASC;`
   - Previously rejected with `[SPEC_VIOLATION:constraint] Return each requested value once with SELECT DISTINCT in the final result.` (fixed by adding a general SQLGlot set-op distinctness proof in `agent/sql_constraints.py`).
4. **Latency & quota burn:**
   - Routine data turns still make **4–6 serial LLM calls** (`intent_check -> dual_interpret -> generate_sql -> narration`), pushing simple queries close to the 25s deadline on free-tier providers.

---

## 4. Non-Negotiable Constraints

- **Zero hardcoding:** Never hardcode questions, domains, table names, column names, or phrasings. Every mechanism must be schema-driven and query-shape-driven so it generalizes to unseen databases and random identifiers.
- **Never weaken safety:** SQLGlot AST validation, Four Guardians, read-only enforcement for data questions and user PostgreSQL/Supabase tunnels, sandbox preview, and durable HITL write approvals remain mandatory for every SQL execution.
- **Zero fabrication:** Every number in a conversational answer (row counts, join output estimates, unmatched counts, sample values, common columns) **must** come from real executed SQL / DuckDB OLAP / inspected schema metadata — never guessed or estimated by an LLM.
- **Preserve platform contracts:** Keep session persistence, cancellation, telemetry, decision traces, Google-account-only chat saving, and both flow modes (`QUARRY_NEW_FLOW=0` and `1`) working.

---

## 5. What I Need You to Design (Deliverables)

Design a clean, production-grade **Intelligent Front-Door Router + Hybrid Conversational Inspection Mode** for Quarry DB:

1. **Architecture decision — Pre-LangGraph bypass vs lightweight LangGraph fast-lane:**
   - Compare skipping LangGraph completely for pure conversation vs keeping a fast 1-node/2-node LangGraph lane.
   - Cover latency, checkpointing, follow-up memory, cancellation, telemetry/decision traces, and failure recovery.
2. **Minimal, general intent taxonomy + confidence-gated classifier:**
   - Define the smallest clean set of turn classes covering:
     1. Pure conversational chat & follow-up on prior result
     2. Schema / data-model explanation (including conceptual *"why"* questions)
     3. **Hybrid relational / inspection dialogue** (common attributes between X and Y, declared/inferred join paths, fan-out/cardinality diagnosis, exact or bounded join-result row counts for `INNER` / `LEFT` / `RIGHT` / `FULL` / `CROSS` joins, unmatched-key counts)
     4. Deterministic simple reads (count, sample rows, distinct values, simple top-N)
     5. Full analytical read SQL (multi-hop joins, window functions, CTEs, comparisons)
     6. Write / DDL / DB-management tasks (sandbox + HITL approval)
   - Explain how to classify reliably across informal English, typos, Hinglish, and multi-turn anaphora **without** brittle regex sprawl.
3. **One-shot schema-aware database selection:**
   - How to give the router lightweight catalog summaries (tables + key columns + cached counts) without blowing context tokens so it never guesses the wrong database (`imdb` vs `movielens_32m`) before inspection.
   - Clear rule for when to stick to `active_db`, switch DBs, or ask a genuine cross-DB clarification.
4. **Universal Join-Analysis & Result-Size Tooling (for hybrid conversational turns):**
   - Specify a small set of **safe, read-only, schema-driven deterministic probe tools** (executed via existing SQLite/DuckDB OLAP/PostgreSQL read-only guards) that answer any universal table-relationship question:
     - `inspect_join_candidates(table_a, table_b)` — common columns, type compatibility, PK/FK constraints, name-based candidates
     - `estimate_or_count_join(table_a, table_b, join_type, on_cols)` — exact `INNER` / `LEFT` / `RIGHT` / `FULL` / `CROSS` resultant row count, unmatched left/right key counts, duplicate-key multiplicity (fan-out factor) using fast DuckDB OLAP / SQLite / PG queries with strict timeouts
     - `sample_entity_grain(table, key_col, value_col)` — fast bounded check explaining why a key has multiple values/timestamps with real sample rows
   - Show how those probe results feed into a **single grounded conversational response** (with optional inline result snapshot table when helpful).
5. **LLM call budget & latency targets:**
   - Concrete plan to achieve:
     - **0–1 LLM call, `< 2s` p50** for pure chat, schema explanations, and join-candidate checks
     - **1–2 LLM calls, `< 5s` p50** for hybrid join-size / grain explanations (deterministic probe + grounded narration)
     - **2–3 LLM calls, `< 8s` p50** for routine read SQL without skipping verification
6. **File-level implementation & verification plan:**
   - Exact changes across `web/session.py`, `agent/graph.py`, `agent/routing.py`, `agent/nodes/intent.py`, `agent/nodes/inspect_env.py`, `agent/nodes/respond.py`, `db/discovery.py`, and any new module (e.g., `agent/front_door.py` or `db/join_probes.py`).
   - Exact regression & evaluation tests using **unseen generated schemas with random identifiers** (proving zero hardcoding, exact parity on `INNER`/`LEFT`/`RIGHT`/`FULL`/`CROSS` join counts, zero silent wrong answers, and zero safety regressions).
   - Phased rollout flag and rollback criteria.
