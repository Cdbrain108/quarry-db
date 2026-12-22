# Quarry DB (`Text_to_SQL`) — Complete Architecture Briefing, Audit History & Failure Autopsy

**Date:** 2026-12-19  
**Purpose:** Give **GPT Astra 6.3** complete, verified ground truth (project layout, line counts, pipeline flow, all prior test suites, all upgrades already shipped, and exact traces of the latest 10-query live test) so it can diagnose the root architectural bottlenecks and design a principled, schema-agnostic refactor — **not** another round of regex/heuristic patches.

**Repositories (kept byte-for-byte synced with SHA-256 parity across code dirs):**
- Source repo: `D:\DATA_SCIENCE2.0\Projects\Text_to_SQL`
- Live webapp copy: `D:\DATA_SCIENCE2.0\Projects\SRK Sir Requirerements\webapp` (running on `http://127.0.0.1:8078`, `/api/health` = `200 {"status":"ok","olap":{"ready":true,"last_build_errors":{}}}`)
- Codebase size: **167 Python files / 64,571 lines** (excluding `.venv`, `node_modules`, caches, legacy)

---

## 1. Executive Diagnosis — Why Queries Keep Failing

**Quarry DB is safe (`0` silent wrong answers across every recent live test run), but attainment on fresh natural-language queries is poor (`2/10` full exact in the latest live test).**

The core architectural problem is **not** a single missing regex — it is **structural over-complexity and syntactic fragility across four giant files totaling 15,172 lines**:

| File | Lines | Problem |
|---|---:|---|
| `agent/sql_constraints.py` | **7,291** | Hundreds of overlapping AST special-cases, regex shape matchers, and brittle grain/projection rules |
| `agent/nodes/reconcile.py` | **3,741** | Diffs syntactic `TaskSpec` fields (`limit`, `having`, `filters`, `measures`, `group_by`) and accumulates rescue patches |
| `agent/nodes/planner.py` | **2,245** | Mixes join proving, sub-step dependency validation, replanning, and contract enforcement |
| `agent/evidence.py` | **1,895** | Mixes fanout checks, contribution proofs, entity checks, and `amount_product_sum` exceptions gated on fragile upstream metadata |

Every failure in the latest live 10-query test (`Q1`–`Q10`) stems from **five systemic root causes**:

1. **Syntactic Dual-Reader Diffing -> Spurious Clarifications (`5/10` queries: `Q1`, `Q4`, `Q8`, `Q9`, `Q10`).**  
   Two LLM readers independently emit verbose `TaskSpec` JSON. `reconcile.py` + `agent/contracts/equivalence.py` only tolerate narrow differences (`order_by` / `tie_policy` / equal positive `limit`). When the two readers describe the **exact same SQL query** with slight phrasing or representation differences (`actor.first_name, last_name` vs `actor.name`; `HAVING COUNT(DISTINCT m.id) >= 1000` vs `HAVING COUNT(m.rankscore) >= 1000`; `limit=None` vs `limit=all`), the pipeline halts immediately for human clarification.
2. **Premature Request Splitting (`3/10` queries: `Q3`, `Q8`, `Q9`).**  
   Multi-metric single-grain questions (`"top 5 genres by avg rating, and how many ratings each has"`, `"distinct products in April, and avg order value"`, `"busiest year, and avg rating in that year"`) are split into separate sequential LangGraph subrequests via `advance_subrequest` (`agent/graph.py:30-134`). This **doubles/triples LLM calls**, drops shared context (e.g., `Q9` dropped `"average rating"` completely), and wastes massive compute (e.g., `Q8` ran 30.8s on 32M rows for Part 1, then paused for clarification on Part 2!).
3. **Brittle Spec-Coupled SQL Verification -> Rejecting Exact SQL (`2/10` queries: `Q2`, `Q3` Part 2).**  
   - `Q2`: **100% mathematically exact SQL** using `WITH category_revenue AS (...), overall AS (SELECT SUM(...) ...) SELECT ... FROM category_revenue CROSS JOIN overall` was **rejected** by `sql_constraints.py:5550-5609` because the outer `CROSS JOIN` against a 1-row scalar CTE broke the grain proof.
   - `Q3` Part 2: `agent/evidence.py:1772-1786` *already* has `amount_product_sum`, yet it only runs when `product_at_fact_grain` (`agent/evidence.py:1703`) matches `[child_real, parent_real]` from upstream spec metadata. When it misses, `SUM(orders.quantity * products.price) / COUNT(orders.id)` is falsely rejected as `Join fanout risk: SUM(p.price) on parent products`.
4. **Weak Profile-Value Grounding Feedback During SQL Repair (`1/10` query: `Q5`).**  
   In `Q5`, the LLM wrote `WHERE LOWER(a.gender) = LOWER('female')` even though `imdb.db` stores `'F'`. `static_check` *correctly* caught the bad filter (`0` silent wrong answers!), **but** the repair message only said `"SQL must apply the required filter on actors.gender (= 'f') to the result."` instead of explicitly telling the SQL generator what it wrote wrong and listing the exact profiled distinct values (e.g., `'F'`, `'M'`).
5. **Free-Tier Multi-Provider Variance & Rate Limits.**  
   Observed live in `Q2` and `Q3`: `OpenAIRateLimitError` storms on `groq` (`5` in `Q3` alone), `OutputParserException`, `OpenAIInvalidRequestError`, and `wall_clock_timeout` (2.2s–6.0s) on `inception`, `nvidia`, and `gemini`. When `Q3` got split into 2 parts, it burned **19 model calls (11 reasoning) and 6 retries**.

---

## 2. Complete Project Layout & Execution Flow

### 2.1 Pipeline Graph (`agent/graph.py`)

```mermaid
flowchart TD
    START([START]) --> intent[intent_check]
    intent -->|data_question| inspect[inspect_env]
    intent -->|split subrequest| adv[advance_subrequest]
    intent -->|meta/chat| resp[respond]
    inspect --> dual[dual_interpret]
    dual --> rec[reconcile_node]
    rec -->|clear| plan[planner]
    rec -->|simple| prep[prepare_sandbox]
    rec -->|ambiguous| clar[clarify HITL]
    rec -->|insufficient evidence| resp
    plan --> prep
    plan -->|ambiguous| clar
    clar --> inspect
    clar --> plan
    clar --> prep
    prep --> gen[generate_sql]
    gen --> stat[static_check]
    stat -->|fail retry| gen
    stat -->|pass read| rread[review_read]
    stat -->|pass| sbx[sandbox_run]
    rread --> sbx
    rread -->|fail| gen
    rread -->|ambiguous| clar
    sbx --> rres[review_result]
    sbx -->|write| risk[risk_gate]
    rres -->|pass| risk
    rres -->|fail retry| gen
    risk -->|write/bulk/ddl| conf[confirm HITL]
    risk -->|read safe| exec[execute_real]
    conf -->|approve| exec
    exec -->|more subrequests| adv
    exec --> resp
    adv --> intent
    resp --> END([END])
```

**Important architectural facts:**
- Read-only `SELECT` queries run directly on SQLite or DuckDB OLAP mirror (`>= 50 MiB` threshold, pre-warmed in `workspace/.olap_cache/`). Write/DDL operations create a disposable sandbox copy under `workspace/.sandbox/`, verify effects, and pause via LangGraph `interrupt()` (`confirm`).
- `advance_subrequest` (`agent/graph.py:30-134`) wipes almost all working state (`spec`, `plan`, `schema`, `read_contract`, `prior_run`, `resolved_filters`) before looping back to `intent_check` for the next split clause.
- Checkpoints are deleted when a turn finishes without interrupt — so failed turns only retain `failure_outcome` (`last_sql`, `code`, `message`, `stage`), `model_attempts`, `timings`, and `counters` inside `workspace/.sessions.sqlite` (`workspace_sessions.payload_json`). Notice `spec` is currently `null` in `last_run` on failed turns, hurting replay debugging!

### 2.2 Directory & File Map (167 `.py` files, 64,571 lines)

#### Top-level
- `config.py` (80L) — env loading, `WORKSPACE_DIR`, `MAX_MODEL_CALLS`, `TURN_DEADLINE_SEC` (`90.0` in SRK webapp, often `25.0` in evals), `BULK_WRITE_CONFIRM_THRESHOLD`, `QUARRY_*` flags.
- `requirements-core.txt` (12L), `requirements-web.txt` (7L), `requirements-dev.txt` (2L).
- `scripts/ci.py` (104L) — offline CI orchestrator: dependency imports, `pytest tests -q` under `QUARRY_NEW_FLOW=1` and `0`, durable review suite, classroom oracle, static hygiene (no DB-name literals, no secrets), `git diff --check`.

#### `agent/` — Core Orchestration, Contracts, Planning, Verification & LLM Routing
- **Graph / State / Routing:**
  - `agent/graph.py` (191L) — LangGraph `StateGraph` wiring & `advance_subrequest`.
  - `agent/state.py` (227L) — `AgentState` `TypedDict` and `new_turn_state`.
  - `agent/routing.py` (246L) — conditional edge routers.
  - `agent/prompts.py` (200L) — system prompts (dual readers, planner, SQL gen, producer/consumer contract).
  - `agent/schemas.py` (165L) — Pydantic schemas (`IntentResult`, `PlanResult`, `Step`, `SqlResult`, `ReadBoundary`).
  - `agent/spec_schemas.py` (173L) — Pydantic schemas (`TaskSpec`, `Interpretation`, `Difference`, `Reconciliation`).
  - `agent/failures.py` (156L) — structured `failure_outcome` codes (`SPEC_VIOLATION:constraint`, `FANOUT_RISK`, etc.).
  - `agent/telemetry.py` (372L) — `TurnBudget`, deadlines, cancellation events, stage timings & counters.
  - `agent/hitl.py` (139L), `agent/cli.py` (87L), `agent/definitions.py` (300L), `agent/memory_store.py` (319L), `agent/meta_fastpath.py` (297L), `agent/profile_slice.py` (150L), `agent/argus_analyst.py` (396L).
- **LLM Routing & Key Pool:**
  - `agent/llm.py` (961L) — multi-provider dispatch, reasoning routes, timeout caps, HTTP `413` token gating, EWMA ordering, staggered hedging (`QUARRY_HEDGE_ENABLED`, gated on `use_circuit`).
  - `agent/key_pool.py` (421L) — multi-key round-robin pool, cooldowns, `RouteCircuit` (closed/open/half_open), `route_ewma_ms`, `record_payload_too_large`, `route_fits_payload`, `plan_stage_attempts`.
- **IR, Contracts & Planning:**
  - `agent/intent_ir.py` (432L) — immutable IntentIR representation.
  - `agent/analytical_dag.py` (461L) — typed analytical stage DAG.
  - `agent/planning/dependencies.py` (377L) — `producer.result_name` <-> `consumer.result_ref` validation.
  - `agent/contracts/read.py` (411L) — read contract lifecycle & validation.
  - `agent/contracts/equivalence.py` (173L) — benign tie/order/limit equivalence & anti-repeat clarification guard.
  - `agent/contracts/gaps.py` (253L) — `is_spurious_gap_complaint`, `is_explicit_schema_absence`, substitute-column proxy note detection, SQL implementation gap regexes.
  - `agent/spec_bridge.py` (996L) — translates `TaskSpec` <-> `PlanResult` / constraints.
- **Verification & Evidence (MAJOR BLOAT HOTSPOTS):**
  - `agent/sql_constraints.py` (**7,291L**) — constraint extractor, AST verifier, `amount_product_sum` (`L1449`), grain check (`L5550-5609`), required-filter check (`L7120-7198`).
  - `agent/evidence.py` (**1,895L**) — `verify_sql_evidence` (`L1334`), `semi_join_cohort` enforcement (`L1463-1486`), `product_at_fact_grain` (`L1703`), `FanoutStop` (`L1765`, `L1784`).
  - `agent/verification/contributions.py` (348L) — FK/unique-index contribution proofs, `resolve_semi_join_cohort` (`L253-348`), functional dependency & ranked-expansion helpers.
  - `agent/verification/expressions.py` (455L) — AST expression normalization & lineage helpers.
  - `agent/verification/properties.py` (492L) — property checks on SQL plans/outputs.
  - `agent/grain_guard.py` (117L), `agent/grounding.py` (124L), `agent/grouped_metrics.py` (189L), `agent/join_support.py` (710L), `agent/rankings.py` (296L), `agent/text_evidence.py` (309L).
- **Execution Nodes (`agent/nodes/` — 16 nodes + `__init__.py`):**
  - `intent.py` (481L) — intent classification, fastpaths, `split_subrequests` dispatch.
  - `inspect_env.py` (434L) — schema/profile loading, autonomous discovery, federated setup.
  - `dual_interpret.py` (270L) — parallel dual `TaskSpec` readers (`A` & `B`) + `DOCUMENTED_DEFAULTS`.
  - `reconcile.py` (**3,741L**) — spec normalization, rescues, semantic diffing, clarification generation.
  - `planner.py` (**2,245L**) — step planning, join/cohort resolution, 1-shot producer-binding replan.
  - `clarify.py` (151L) — HITL clarification `interrupt()`.
  - `prepare_sandbox.py` (72L) — read-direct vs writable sandbox setup.
  - `generate_sql.py` (507L) — SQL drafting & repair loop.
  - `static_check.py` (266L) — SQLGlot AST guards, `safety/sql_guard.py`, `evidence.py`, `sql_constraints.py`.
  - `review_read.py` (193L) — pre-execution read review.
  - `sandbox_run.py` (274L) — DuckDB OLAP / SQLite / Postgres / sandbox execution.
  - `review_result.py` (503L) — post-execution result critic (preview uniqueness, empty/sanity checks).
  - `risk_gate.py` (17L) — read-safe vs confirm gate.
  - `confirm.py` (122L) — HITL write/DDL approval `interrupt()`.
  - `execute_real.py` (111L) — locked transactional real write execution + backups.
  - `respond.py` (697L) — narration, multi-subrequest assembly, error formatting.

#### `db/` — Multi-Engine Storage, Discovery, OLAP & Sandboxing
- `db/olap_cache.py` (**1,163L**) — DuckDB OLAP mirror builder/cache/NUL-safe sync for SQLite DBs `>= 50 MiB`.
- `db/sandbox.py` (623L), `db/relationships.py` (601L), `db/import_files.py` (416L), `db/inspector.py` (413L), `db/discovery.py` (333L), `db/executor.py` (322L), `db/supabase.py` (285L), `db/class_profile.py` (269L), `db/federated.py` (112L), `db/manager.py` (99L), `db/demo.py` (95L), `db/pagination.py` (46L), `db/operation_lock.py` (16L).
- `db/backends/`: `base.py` (44L), `sqlite_backend.py` (125L), `postgres_backend.py` (610L).

#### `safety/` — AST & Guardian Enforcement
- `safety/sql_guard.py` (302L) — SQLite AST allowlist, read-only & statement safety.
- `safety/postgres_guard.py` (169L) — PostgreSQL AST safety.
- `safety/guardians.py` (137L) — federated SQL validation, volume/isolation/audit guardians.

#### `web/` & `frontend/src/`
- `web/session.py` (**1,146L**), `web/api.py` (883L), `web/session_store.py` (209L), `web/identity.py` (36L).
- `frontend/src/`: React/Vite UI (`Workspace.jsx` 543L, `Conversation.jsx` 734L, `Explorer.jsx` 857L, `ArgusPanel.jsx` 243L, `TopTaskbar.jsx` 456L, `useTurnActivity.js` 98L, `api.js` 135L, CSS ~3.9K lines).

#### `evals/` & `tests/`
- `evals/`: `hard_query_accuracy.py` (15 cases: `M1–M6`, `T1–T6`, `R1–R3`), `holdout_query_accuracy.py` (30 cases: `H1–H9`, `C1–C5`, `N1–N5`, `P1–P6`, `B1–B5`), `org_hard_multiturn.py` (10 scenarios / 34 turns), `org_hard_probes.py` (federated, abstain, SQLite & Postgres HITL), `postgres_parity.py`, `read_replay.py`, `classroom_lab.py`, `query_accuracy.py`, `semantic_demo.py`.
- `tests/`: **68 test files** (`1,351 passed, 27 subtests passed` in both `QUARRY_NEW_FLOW=1` and `0`), notably `test_read_shape.py` (2,861L), `test_v2_working_model.py` (1,865L), `test_hitl_and_multihop_fixes.py` (1,536L), `test_spec_bridge.py` (1,390L), `test_m1_m2_t5_reconcile_fixes.py` (872L), `test_llm.py` (635L), `test_timeout_recovery.py` (227L).

---

## 3. All Checks Performed & Upgrades Shipped So Far

### 3.1 Verification History (Chronological)

| Run | Scope / Suite | Budget | Result | Key Findings |
|---|---|---:|---|---|
| **V2.6 Freeze** (2026-12-14) | Offline CI + Hard-15 × 3 trials | 25s | CI PASS (`1,249 + 27`); Hard-15 `42/45` (`15/15`, `15/15`, `12/15`), `0` wrong | Baseline V2.6 freeze |
| **Read Architecture Audit** (2026-12-16) | `docs/QUARRY_READ_AUDIT.json` + `QUARRY_READ_UPGRADE_PLAN.md` | Offline | `73/73` focused tests; **6 defects reproduced** | CTE wrapper bypassed fanout guard; `IntentIR` entity/limit drift; bucket identity lost; DAG dataflow gap; preview critic composite-key rejection; bare missing concepts routed to clarify |
| **IMDb 5-Hard Test** (2026-12-15) | 5 complex multi-step IMDb queries | Live | `3/5` (`T2`, `T3`, `T5` abstain) | `T1` & `T4` rejected by join-fanout guard |
| **MovieLens 32M + IMDb Upgrade** (2026-12-17) | 15 hard NL MovieLens queries + 5 IMDb | Live | MovieLens **`10/15`**, IMDb **`4/5`** | Fixed FK-less shared-hub joins, calendar extraction, DuckDB case-folded `LIKE`, NUL-safe OLAP |
| **Full Hard Test Run** (`HARD_TEST_REPORT.md`, 2026-12-17/18) | Hard-15 + Holdout-30 + Org-10 (34 turns) + Probes-4 | 25s / 55s | Hard-15: `7/15` pass-1 (`12/15` best-observed); Probes: **`4/4`**; `0` wrong answers | Rate limits/cooldown storm wiped `P4–P6` & `B1–B5`; 6 spurious clarifications; 6 spec-bridge dead ends; 3 false abstentions |
| **`final9` Verification** (2026-12-19) | Full offline CI + Live IMDb director query × 3 + Holdout/Org spot-checks | 90s | CI **`1,350 + 27`** (both flows, `22` durable, classroom, hygiene); Director **`2/3` full exact**, `3/3` Part 1, `0/3` wrong; `C4, C5, B4, B5, ORG-K1` done; `ORG-G1` T1 done | Remaining 3 gaps: (1) self-contradictory proxy notes in `missing_facts`, (2) LLM latency variance / HTTP `413`, (3) undeclared non-PK cohort joins (`N5`) |
| **`final11` Verification** (2026-12-19, latest code) | Full offline CI + `ORG-G1-T1`, `N5`, `N2` + IMDb director × 3 | 90s | CI **`CI_EXIT=0` (`1,351 + 27` both flows, `22` durable, classroom, hygiene)**; `ORG-G1-T1` **exact** (`6.78s`); `N5` `clarify` (`2.97s`); `N2` guard reject unused join (`18.66s`); Director **`1/3` full exact**, `3/3` Part 1, **`0/3` proxy abstentions**, `0/3` wrong (`11.9–19.5s`) | Note: `final10` caught hedging running when `QUARRY_CIRCUIT_ROUTER=0` (fixed in `llm.py:621`) and `test_federated_cross_db_join_and_autonomous_discovery` 12s poll flakiness under load (`40.98s` solo pass) |
| **Fresh Random 10-Query Live Test** (2026-12-19, **this session**) | 10 varied NL queries via HTTP API `:8078` (`retail_demo`, `imdb`, `movielens_32m`) | 90s | **`2/10` full exact**, **`1/10` partial**, **`2/10` false/repair failures**, **`5/10` spurious clarifications**, **`0/10` silent wrong answers** | **See Section 4 autopsy below!** |

### 3.2 Upgrades Already Shipped (Do NOT Re-Do)
1. **Multi-provider key pooling & circuit routing** (`agent/key_pool.py`, `agent/llm.py`): multi-key rotation, zero-sleep failover, `RouteCircuit` (closed/open/half_open), `route_ewma_ms` latency ordering (preserving `half_open` probe priority), HTTP `413` payload-size token gating (`record_payload_too_large` / `route_fits_payload`), bounded staggered hedging on critical stages (`plan`, `sql`, `generate_sql`, `interpret`, `dual_interpret`, gated on `use_circuit`).
2. **Stage dependency & planner contract** (`agent/prompts.py`, `agent/nodes/planner.py`): full `producer.result_name` <-> `consumer.result_ref.{source_step_id, source_name, column}` contract + 1-shot bounded replan for in-plan producer binding errors (forged `source_run_id` stays fail-closed).
3. **Substitute-column proxy gap detection** (`agent/contracts/gaps.py`, `agent/nodes/dual_interpret.py`): notes naming an existing substitute column (e.g., `rankscore` used as rating proxy) are classified as spurious gaps and stored in `assumptions` (`changes_rows=False`) rather than `missing_facts`; truly absent attributes remain fail-closed.
4. **Undeclared non-PK cohort joins (`semi_join_cohort`)** (`agent/verification/contributions.py`, `agent/nodes/planner.py`, `agent/evidence.py`): resolves exact non-stop column match with compatible type family, composite PK on at least one side, single unique candidate, and non-empty read-only SQLite overlap — strictly for non-additive existence / relational-division / `COUNT(DISTINCT)` lookups. `verify_sql_evidence` rejects `SUM`/`AVG` over undeclared cohort tables.
5. **Earlier reconcile/constraint fixes** (`agent/nodes/reconcile.py`, `agent/sql_constraints.py`, `agent/contracts/gaps.py`): `NONE`-aggregate alias map in `_norm_order_item`, inner `SUM(COALESCE(expr, 0))` unwrap under `include_unmatched`, `BETWEEN` splitting, tie-break policy widening, anaphoric `prior_turn` filter-drop rescues, omitted `COUNT` on `"most"`, singular `"Which/Who"` handling, scalar percentage pseudo-formulas, relational-division lookahead in `requested_group_minimums`, `LEFT JOIN ... ON` filter scoping for `ranked_sum`, bidirectional declared-FK filter equivalence, and `Decimal` numeric string matching.
6. **OLAP & FK-less joins** (`db/olap_cache.py`, `agent/verification/contributions.py`): NUL-safe DuckDB mirror, shared-hub & unique-index proofs, calendar extraction, case-folded `LIKE` handling.

---

## 4. Detailed Autopsy — Latest 10-Query Live Test (`http://127.0.0.1:8078`)

Databases available in `SRK Sir Requirerements\webapp\workspace\`:
- `retail_demo` (per-session via `POST /api/sample`): `customers(5)`, `products(6)`, `orders(12)` (FK-declared)
- `imdb.db` (409 MB): `actors`, `directors`, `directors_genres`, `movies`, `movies_directors`, `movies_genres`, `roles` (FK-declared; `gender` stores `'F'`/`'M'`)
- `movielens_32m.db` (2.85 GB, DuckDB OLAP mirror): `movies`, `links`, `ratings` (32M rows), `tags`, `movie_genres` (FK-less)

### Summary Table
| ID | DB | Time | Calls | Outcome | Exact Failure / Clarification Reason |
|---|---|---:|---:|---|---|
| **Q1** | `retail_demo` | 19.25s | 4 | `pending_clarify` | Diff=`limit`: two **identical** options (*"Identify every customer... default 0..."* vs *"List every customer... defaulting to 0..."*) |
| **Q2** | `retail_demo` | 41.66s | 13 | `execution_error` | **Valid exact SQL rejected!** `WITH category_revenue ..., overall AS (SELECT SUM...) SELECT ... FROM category_revenue CROSS JOIN overall` rejected at `sql_constraints.py:5550-5609` (*"Return one row per `products.category`, with the requested labels in the result."*) |
| **Q3** | `retail_demo` | 19.66s | 19 | **Partial (`1/2`)** | Prematurely split into 2 subrequests. Part 1 exact (`6`). Part 2 hit false `FanoutStop` at `evidence.py:1784` (`SUM(orders.quantity * products.price) / COUNT(orders.id)`) because `product_at_fact_grain` (`evidence.py:1703`) missed! Also hit 5 `OpenAIRateLimitError`s on `groq` |
| **Q4** | `imdb` | 4.64s | 3 | `pending_clarify` | Diff=`having`: two **identical** options (*"5 movie genres with highest average `rankscore`, `>= 1,000` rated movies"*) |
| **Q5** | `imdb` | 19.55s | 8 | `execution_error` | **LLM wrote `WHERE LOWER(a.gender) = LOWER('female')`** (DB stores `'F'`). `static_check` *rightly* rejected it, but repair message only said `actors.gender (= 'f')` without surfacing observed values (`'F'`, `'M'`) or contrasting `'female'` |
| **Q6** | `imdb` | 23.17s | 4 | **PASS (exact)** | `321,024` (`SELECT COUNT(id) FROM movies WHERE rankscore IS NULL`, DuckDB OLAP) |
| **Q7** | `imdb` | 4.41s | 3 | **PASS (exact)** | Honest abstention: `box_office_revenue` missing across all 7 inspected tables |
| **Q8** | `movielens_32m` | 51.76s | 9 | `pending_clarify` | **Prematurely split!** Spent **30.8s** executing Part 1 on 32M rows, then on Part 2 asked to pick between two **identical** wordings of *"Count ratings per genre"* |
| **Q9** | `movielens_32m` | 3.00s | 3 | `pending_clarify` | Diff=`measures`: two paraphrases of *"calendar year with highest number of user ratings"* — **both dropped *"and what was the average rating in that year?"*** |
| **Q10** | `imdb` | 4.38s | 4 | `pending_clarify` | Diff=`group_by`: *"Show actor's name, director's name"* vs *"Show actor's first name, last name, director's first name, last name"* (display-shape diff, not semantic ambiguity!) |

### Exact SQL Evidence (for `Q2`, `Q3`, `Q5`)
- **`Q2` rejected SQL (actually EXACT):**
  ```sql
  WITH category_revenue AS (
    SELECT products.category AS category,
           SUM(orders.quantity * products.price) AS total_revenue
    FROM orders
    JOIN products ON orders.product_id = products.id
    GROUP BY products.category
  ),
  overall AS (
    SELECT SUM(total_revenue) AS grand_total FROM category_revenue
  )
  SELECT category_revenue.category,
         category_revenue.total_revenue,
         (category_revenue.total_revenue * 100.0 / overall.grand_total) AS percentage_share
  FROM category_revenue
  CROSS JOIN overall
  ORDER BY category_revenue.total_revenue DESC;
  ```
  Model attempts (13): `inception` timed out twice (6s each), `groq` returned `OutputParserException` (2.3s), `OpenAIRateLimitError` (63ms), `OpenAIInvalidRequestError` (422ms), `gemini` timed out once (3.5s) and succeeded twice.
- **`Q5` rejected SQL (rightly caught, poor repair feedback):**
  ```sql
  SELECT a.first_name, a.last_name, COUNT(DISTINCT r.movie_id) AS movie_count
  FROM actors a
  JOIN roles r ON r.actor_id = a.id
  WHERE LOWER(a.gender) = LOWER('female')
  GROUP BY a.id, a.first_name, a.last_name
  ORDER BY COUNT(DISTINCT r.movie_id) DESC
  LIMIT 5;
  ```
- **`Q3` Part 2 false `FanoutStop`:**  
  `Step 1 (Compute total revenue as SUM(orders.quantity * products.price) across all order rows joined to products on orders.product_id = products.id, then divide by the total row count via COUNT(orders.id) to yield the average order value as a single scalar.): Join fanout risk: SUM(p.price) on parent products is inflated by 1-to-many join with orders. Pre-aggregate orders in a CTE first.`

### Exact Clarification Prompts (`Q1`, `Q4`, `Q8`, `Q9`, `Q10`)
- **`Q1` (`limit`):**
  1. *"Identify every customer, their city, and total spend (sum of order quantity times product price). Include customers who never ordered with total spend of 0. Order by total spend descending to show the highest spenders..."*
  2. *"List every customer with their city and total spend. Total spend is the sum of (order quantity × product price) for all their orders, defaulting to 0 if the customer has no orders. Order customers by total spend..."*
- **`Q4` (`having`):**
  1. *"Identify the 5 movie genres with the highest average movie rating score (movies.rankscore), restricted to genres that have at least 1,000 movies with a non-NULL rating score."*
  2. *"Find the 5 movie genres with the highest average rating score (rankscore), considering only genres with at least 1,000 rated movies. Show the genre and average rating score."*
- **`Q8` (`filters`, after 30.8s Part 1 execution!):**
  1. *"Count the number of ratings in the ratings table for each genre value found in the movie_genres table, displaying the genre label and the rating count."*
  2. *"How many ratings does each genre have?"*
- **`Q9` (`measures`):**
  1. *"Find the calendar year with the highest number of user ratings submitted, using the rated_on column to derive the year. Group by year and order by the count descending, returning the top 1 year."*
  2. *"Find the calendar year that had the highest number of user ratings submitted."*
- **`Q10` (`group_by`):**
  1. *"Identify the actor-director pair who have worked together on the highest number of distinct movies. Show the actor's name, director's name, and the count of distinct shared movies."*
  2. *"Find the actor-director pair that collaborated on the highest number of distinct movies. Show the actor's first name, last name, director's first name, last name, and the number of shared movies."*

---

## 5. Non-Negotiable Design Constraints for Any Proposed Refactor
1. **Zero hardcoding:** Never hardcode table names, column names, database names, domain words, or benchmark phrasings. Every mechanism must work on unseen randomly named schemas (`calibration_log`, `kiln_ops`, `grant_ledger`, `field_service`, `press_archive`, `rehearsal_diary`, etc.) across SQLite, DuckDB OLAP, and PostgreSQL.
2. **Never weaken safety:** Preserve SQLGlot AST allowlists (`safety/sql_guard.py`, `safety/postgres_guard.py`), guardians (`safety/guardians.py`), read-only direct execution, sandbox write previews, HITL `interrupt()` approvals, fail-closed missing-column abstentions, `semi_join_cohort` ban on `SUM`/`AVG`, and CTE-wrapped M:N fanout rejection.
3. **Free-tier multi-provider LLM reality:** Assume 2–6s latency variance, sporadic `429` rate limits, occasional `OutputParserException`, and `HTTP 413` payload caps. Fewer, cleaner, smaller-context LLM calls beat complex multi-stage patch loops.
4. **Preserve offline CI parity** (`scripts/ci.py` across both `QUARRY_NEW_FLOW=1` and `0`, plus durable HITL reviews, classroom oracle, static hygiene, and `git diff --check`).
