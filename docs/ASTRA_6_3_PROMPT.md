# Master Prompt for GPT Astra 6.3 — Quarry DB Architecture Redesign

*(Attach `docs/ASTRA_ARCHITECTURE_BRIEFING.md` — and optionally `docs/QUARRY_READ_AUDIT.json`, `agent/graph.py`, `agent/contracts/equivalence.py`, `agent/evidence.py`, `agent/nodes/reconcile.py`, `agent/sql_constraints.py` — then paste the prompt below.)*

---

You are a principal distributed-systems & database/NLP architect reviewing **Quarry DB** (`Text_to_SQL`), a safety-critical LangGraph text-to-SQL agent serving SQLite, DuckDB OLAP (32M-row mirrors), and PostgreSQL/Supabase.

Read the attached `docs/ASTRA_ARCHITECTURE_BRIEFING.md` completely before answering.

## Current Reality (Verified Ground Truth)
- **Codebase:** 167 Python files / **64,571 lines**. Four core modules hold **15,172 lines** (`agent/sql_constraints.py` 7,291L, `agent/nodes/reconcile.py` 3,741L, `agent/nodes/planner.py` 2,245L, `agent/evidence.py` 1,895L).
- **Offline CI:** `1,351 passed, 27 subtests passed` in both `QUARRY_NEW_FLOW=1` and `0`, plus `22` durable HITL review tests, classroom oracle, and static hygiene (`CI_EXIT=0`).
- **Safety:** Excellent — `0` silent wrong answers across every recent live test run, honest abstention on missing columns (`Q7`), caught bad filter values (`Q5`), sandbox preview + HITL approvals work on SQLite & Postgres.
- **Attainment on fresh natural-language queries (MAJOR PROBLEM):** In the latest live 10-query test across `retail_demo`, `imdb.db` (409 MB), and `movielens_32m.db` (2.85 GB / 32M rows) at `http://127.0.0.1:8078`:
  - **`2/10` full exact** (`Q6`, `Q7`)
  - **`1/10` partial** (`Q3`: Part 1 exact `6`, Part 2 false `FanoutStop` on `SUM(orders.quantity * products.price) / COUNT(orders.id)`)
  - **`2/10` execution errors** (`Q2`: **exact textbook SQL using `CROSS JOIN overall` scalar CTE rejected** by `sql_constraints.py:5550-5609`; `Q5`: LLM wrote `LOWER(a.gender) = LOWER('female')` when DB stores `'F'`, `static_check` caught it but gave weak repair feedback)
  - **`5/10` spurious clarifications** (`Q1` `limit`, `Q4` `having`, `Q8` `filters` after 30.8s Part 1 execution, `Q9` `measures` while dropping *"avg rating"*, `Q10` `group_by` display-shape diff) — **every single pair described the same query!**
  - **`0/10` silent wrong answers**

## Non-Negotiable Rules
1. **NO whack-a-mole patches.** Do NOT propose adding more regexes, phrase lists, or one-off special cases to `sql_constraints.py` or `reconcile.py`.
2. **Zero hardcoding.** Every mechanism must be schema-driven and algebra-/AST-driven, working on unseen randomly named schemas across SQLite, DuckDB OLAP, and PostgreSQL.
3. **Never weaken safety.** Keep AST allowlists, guardians, read-only direct execution, sandbox write previews, HITL `interrupt()` approvals, fail-closed missing-column abstentions, `semi_join_cohort` ban on `SUM`/`AVG`, and CTE-wrapped M:N fanout rejection.
4. **Assume unreliable free-tier LLMs.** Design for 2–6s latency variance, `429` rate limits, `OutputParserException`, and `HTTP 413` payload limits — fewer, smaller, cleaner LLM calls per turn beat sprawling multi-round repair loops.

## What I Need From You (Be Concrete, Specific, and Brutally Honest)

1. **Root-Cause Architectural Verdict:**  
   Explain why a dual-`TaskSpec` + regex-reconciliation + 7,291-line post-hoc constraint-verifier architecture inevitably produces both spurious clarifications AND false rejections of valid SQL (citing the exact `Q1–Q10` patterns in the briefing).

2. **Target Architecture Blueprint (End-to-End):**  
   Design the cleanest, simplest, **strictly stronger** architecture that can shrink/replace the 15,172-line core without losing any safety invariant. Specifically cover:
   - **A. Dual-interpretation & Clarification Redesign (fixes `Q1`, `Q4`, `Q8`, `Q9`, `Q10`):**  
     When should we run dual readers vs. a single canonical reader + deterministic SQL/schema verifier? How should we compare **canonical executable meaning** (e.g., normalized relational algebra / AST / probe-row equivalence or cardinality/grain equivalence) instead of syntactic JSON diffs so paraphrases and display-shape diffs (`first_name, last_name` vs `name`) **never** trigger a clarification, while genuine ambiguities *still* ask?
   - **B. Request Splitting Redesign (fixes `Q3`, `Q8`, `Q9`):**  
     How should the system decide whether a multi-clause NL query is **one SQL query (multi-metric / CTE / scalar subquery)** vs. **truly independent subrequests** (e.g., separate mutations, different DBs, or genuinely distinct result grains) — and stop wiping state or dropping clauses like `"and what was the average rating in that year?"`?
   - **C. Principled Relational-Algebra / Cardinality-Tracking Verifier (replaces brittle heuristics, fixes `Q2`, `Q3` Part 2, and CTE fanout bypasses):**  
     Design a small, unified **relation-cardinality & functional-dependency (FD) type system** over SQLGlot scopes that proves:
     1. `CROSS JOIN` with a proven 1-row scalar CTE (`SELECT AGG(...)` without `GROUP BY`, or `LIMIT 1`) preserves the left input's row grain (`Q2`).
     2. Per-child-row arithmetic `SUM(child.qty * parent.price)` across a proven many-to-one FK/unique join is **grain-safe** directly from the AST + schema graph — **without** depending on fragile upstream `product_at_fact_grain` spec metadata (`Q3` Part 2).
     3. Repeated M:N joins wrapped in CTEs / `SELECT *` subqueries are **still rejected** whenever the aggregate input lacks a unique contribution key.
     4. `semi_join_cohort` non-PK joins stay strictly non-additive.
     5. Exact rules for SQLite, DuckDB OLAP, and PostgreSQL dialect differences.
   - **D. Value-Grounding & Self-Repair Protocol (fixes `Q5`):**  
     How should categorical/low-cardinality filter values (e.g., `'F'`/`'M'`, status enums, codes) be injected pre-generation **and** returned as structured counterexample feedback on mismatch (`you wrote 'female'; column actors.gender holds {'F', 'M'}`) — including when `LOWER()` / `COLLATE NOCASE` is acceptable vs. when to normalize literals?
   - **E. Observability & Replayability Gap:**  
     Note that completed/failed non-interrupted turns currently drop LangGraph checkpoints and set `last_run.spec = null` — design the minimal immutable turn trace schema (raw input, split decision, canonical IR, reader outputs, diff verdict, rejected SQL list, exact verifier rule ID, model attempts) so any live miss replays deterministically offline in < 1s.
   - **F. Module Consolidation & Target File Structure:**  
     Map the current 167-file layout (especially the 4 giant files: `sql_constraints.py`, `reconcile.py`, `planner.py`, `evidence.py`) into a clean, cohesive target module layout with **clear single responsibilities and rough line-count targets**. Show what gets deleted, merged, or wrapped behind a strangler-fig seam so our 1,351 offline tests stay green during migration.
   - **G. LLM Call Budget & Reliability Strategy:**  
     How to bring a typical single-grain analytical query down from `8–19` model calls to **`2–4` calls** while preserving failover across free-tier providers (`groq`, `gemini`, `inception`, `nvidia`, `mistral`, `openrouter`, `cloudflare`).

3. **Phased Migration Plan (Zero Big-Bang Rewrites):**  
   Give **4–6 ordered phases** with:
   - Exact files created / modified / shrunk
   - Formal invariants & edge cases
   - Concrete regression tests on **unseen randomly named schemas**
   - Measurable exit criteria (target: **`>= 9/10`** live exact attainment on fresh random NL queries, **`0`** silent wrong answers, **`<= 1/10`** spurious clarifications on unambiguous queries, median latency **`<= 10s`**, `<= 4` model calls/query).

4. **Top 5 Subtle Traps to Avoid:**  
   List the 5 ways this refactor could accidentally re-introduce silent wrong answers (e.g., over-relaxing fanout guards, hiding genuine entity drift, losing `ORDER BY`/tie determinism, mutating Postgres vs SQLite behavior, or breaking durable HITL resume) and the exact invariant that prevents each trap.

Be direct, rigorous, and opinionated. Prioritize **mathematical correctness and dramatic simplification** over backward-compatible patch layering.
