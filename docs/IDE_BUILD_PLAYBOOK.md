# Quarry DB V2 — Coding IDE Playbook (15-Hour Sprint)

Use this playbook with any coding IDE (Cursor, Windsurf, Copilot, Continue, Cline, etc.).  
**Golden Rules for Every IDE Session:**
1. **One task per prompt.** Attach only the files listed for that task + `docs/QUARRY_V2_MASTER_SPEC.md`.
2. **Tests first.** Quarry's `tests/conftest.py` provides `ScriptedModel` so tests run offline with zero API keys.
3. **Keep diffs small (`<= 200` lines).** All new code sits behind `config.NEW_FLOW` (`QUARRY_NEW_FLOW=1`). Never delete existing code in Phases 0–3.
4. **Verify every gate:** Run `python -m pytest -q tests` before and after each task. Zero new failures allowed.

---

## Phase 0 — Baseline & Feature Flag (~30 min)

### Task 0.1 — Baseline & Flag
- **Open files:** `config.py`, `agent/state.py`
- **Prompt to IDE:**
  > 1. Add `NEW_FLOW = get_setting("QUARRY_NEW_FLOW", "0") == "1"` and `PROFILE_DIR = WORKSPACE_DIR / ".profiles"` and `MEMORY_DIR = WORKSPACE_DIR / ".memory"` to `config.py`.
  > 2. Add optional state keys to `AgentState` in `agent/state.py` (and reset them in `advance_subrequest` in `agent/graph.py`): `profile`, `profile_slice`, `interp_a`, `interp_b`, `model_calls_a`, `model_calls_b`, `spec`, `reconcile_pending`, `probe_rounds`, `classification`, `result_review`, `critic_rounds`.
  > 3. Run `python -m pytest -q tests` and report pass/fail counts. Do not modify any other behavior yet.

---

## Phase 1 — Ground Truth Profile & Slice (~2 hours)

### Task 1.1 — Typed Contracts (`agent/spec_schemas.py`)
- **Open files:** `agent/schemas.py`, `docs/QUARRY_V2_MASTER_SPEC.md` (Section 3)
- **Prompt to IDE:**
  > Create `agent/spec_schemas.py` with the exact Pydantic models from Section 3 of `docs/QUARRY_V2_MASTER_SPEC.md` (all subclassing `ModelOutput` from `agent/schemas.py`).
  > Create `tests/test_spec_schemas.py` verifying valid round-trip JSON parsing and confirming `ValidationError` on extra unknown fields. Run `pytest tests/test_spec_schemas.py`.

### Task 1.2 — Rule-Based Database Profiler (`db/profiler.py`)
- **Open files:** `db/inspector.py`, `db/discovery.py`, `db/relationships.py`, `db/demo.py`, `agent/spec_schemas.py`
- **Prompt to IDE:**
  > Create `db/profiler.py` with `build_profile(db_path: Path, seconds_per_table: float = 2.0) -> DatabaseProfile`.
  > Rules:
  > - Reuse `db/inspector.py` for schema & row counts, `declared_foreign_keys` for FKs, and `resolve_metric_relationship` for probed joins.
  > - For tables with `> 100_000` rows, sample rows or skip full scans so each table stays within `seconds_per_table`.
  > - Compute `null_ratio`, `distinct_count`, `min_value`, `max_value`, `top_values` (only when `distinct_count <= 50`), and `sample_values` (max 5).
  > - Infer `role` (`identifier`, `metric`, `dimension`, `time`, `text`, `flag`, `other`) and `value_format` deterministically (zero LLM calls).
  > - Merge `load_trusted_metrics()` into `glossary`.
  > - Add `tests/test_profiler.py` testing on `retail_demo`: verify `customers.city` has `Seattle` and `Austin` in `top_values`, `orders.ordered_on` has role `time`, `customers.id` has role `identifier`, `orders.quantity` has role `metric`, and FKs to `customers` and `products` are found.

### Task 1.3 — Profile Cache & Table Meaning (`agent/profile_store.py`)
- **Open files:** `db/profiler.py`, `agent/llm.py`, `config.py`
- **Prompt to IDE:**
  > Create `agent/profile_store.py` with:
  > - `load_or_build_profile(db_name: str, db_path: Path, llm=None) -> DatabaseProfile` caching JSON in `config.PROFILE_DIR / f"{db_name}.json"` keyed by `fingerprint = f"{stat.st_size}:{int(stat.st_mtime)}"`.
  > - `describe_tables(profile, llm)`: optional 1 structured LLM call per table filling `grain` and 1-line column `meaning` (wrapped in `<db_data>` delimiters). Fail gracefully to rule-based profile if LLM fails or is `None`.
  > - Add unit tests in `tests/test_profiler.py` verifying cache hit, rebuild on file change, and graceful fallback when `llm=None`.

### Task 1.4 — Profile Slice & `value_hits` (`agent/profile_slice.py`)
- **Open files:** `agent/spec_schemas.py`, `db/profiler.py`
- **Prompt to IDE:**
  > Create `agent/profile_slice.py` with `slice_profile(request: str, profile: DatabaseProfile) -> dict` (0 LLM calls).
  > - Score tables/columns by token overlap against table/column names, `meaning`, `glossary`, and `top_values`.
  > - Whenever a token/phrase in `request` matches a value in `top_values` (case-insensitive), record `{table, column, matched_text, stored_value}` in `value_hits`.
  > - Include all tables if `len(profile.tables) <= 12`; otherwise keep top tables + 1-hop joined tables.
  > - Add tests in `tests/test_profile_slice.py` on `retail_demo`: `"customers from Austin"` produces a `value_hit` on `customers.city = 'Austin'`; `"customers from India"` produces zero `value_hits`.

### Task 1.5 — Wire Profile into `inspect_env.py`
- **Open files:** `agent/nodes/inspect_env.py`, `agent/profile_store.py`
- **Prompt to IDE:**
  > In `agent/nodes/inspect_env.py`, when `config.NEW_FLOW` is True and a single SQLite `target_db` is verified, load its cached profile via `load_or_build_profile` into `state["profile"]` (catching all exceptions so `inspect_env` never crashes). Run `python -m pytest -q tests`.

---

## Phase 2 — Parallel Readers & Consensus Reconciler (~3 hours)

### Task 2.1 — Add Micro-Prompts (`agent/prompts.py`)
- **Open files:** `agent/prompts.py`, `docs/QUARRY_V2_MASTER_SPEC.md` (Section 4)
- **Prompt to IDE:**
  > Add `DOCUMENTED_DEFAULTS`, `READER_A`, `READER_B`, `RECONCILE`, and `REVIEW_RESULT` prompt constants to `agent/prompts.py` exactly as specified in Section 4 of `docs/QUARRY_V2_MASTER_SPEC.md`. Ensure all DB-derived payload instructions emphasize `<db_data>` prompt-injection isolation.

### Task 2.2 — Parallel Dual Readers (`agent/nodes/reader.py`)
- **Open files:** `agent/nodes/intent.py` (`task_context`), `agent/llm.py`, `agent/spec_schemas.py`, `agent/prompts.py`
- **Prompt to IDE:**
  > Create `agent/nodes/reader.py` with `profile_slice_node(state)`, `reader_a(state, llm)`, and `reader_b(state, llm)`.
  > - `reader_a` writes ONLY `{"interp_a": ..., "model_calls_a": delta}` and `reader_b` writes ONLY `{"interp_b": ..., "model_calls_b": delta}` so LangGraph parallel fan-out has zero key conflicts.
  > - Wrap `profile_slice` JSON in `<db_data>...</db_data>` in the payload.
  > - On single-table requests with no ranking/time/comparison cues, `reader_a` may no-op (`interp_a=None`) to save 1 call.
  > - Add `tests/test_readers.py` using `ScriptedModel`.

### Task 2.3 — Deterministic-First Reconciler (`agent/nodes/reconcile.py`)
- **Open files:** `agent/spec_schemas.py`, `agent/definitions.py`, `agent/nodes/clarify.py`
- **Prompt to IDE:**
  > Create `agent/nodes/reconcile.py` with `reconcile(state, llm)`:
  > 1. Merge `model_calls_a` + `model_calls_b` into `model_calls`.
  > 2. Validate every `ColumnRef` against `state["profile"]` and verify `=` filters on columns with `top_values` use stored spellings (case-insensitive).
  > 3. Diff `interp_a` vs `interp_b` field-by-field. If identical with no `unknowns`, no `missing_facts`, and no `inference` filters -> return `decision="continue"` with **0 LLM calls**.
  > 4. Otherwise make 1 `invoke_structured(..., Reconciliation, prompts.RECONCILE, ...)` call.
  > 5. Map `ask_user` to `DefinitionQuestion` + `reconcile_pending=True`; map `cannot_answer` to `status="failed"`, `decision_verdict="abstain"`, `stop_reason="insufficient_evidence"`, `execution_status="cannot_answer"`.
  > 6. Add `tests/test_reconcile.py` covering: (a) agreement = 0 model calls, (b) `changes_rows=True` conflict = `ask_user`, (c) missing column = `cannot_answer`, (d) hallucinated column rejected in code.

### Task 2.4 — Wire into `agent/graph.py` & `agent/routing.py`
- **Open files:** `agent/graph.py`, `agent/routing.py`, `agent/nodes/planner.py`, `agent/nodes/respond.py`
- **Prompt to IDE:**
  > 1. Wire `profile_slice -> [reader_a, reader_b] -> reconcile` after `inspect_env` ONLY when `config.NEW_FLOW` is True, `intent == "data_question"`, `db_action is None`, and `state.get("profile")` is present.
  > 2. Update `routing.after_clarify` to route back to `reconcile` when `state.get("reconcile_pending")` is True.
  > 3. Pass `state["spec"]` into `planner` and `generate_sql` payloads with the rule: *"A verified TaskSpec is supplied; do not alter its entity, measures, filters, inclusion_policy, tie_policy, or time_range."*
  > 4. In `respond.py`, when `state.get("spec")` exists, prepend a brief `"How I understood your question"` note showing `restated_request` and any recorded assumptions.
  > 5. Run `python -m pytest -q tests` with `QUARRY_NEW_FLOW=0` (all existing tests must pass) and run `tests/test_reconcile.py`.

---

## Phase 3 — Explorer, Spec Bridge & Result Reviewer (~3 hours)

### Task 3.1 — Bounded High-Cardinality Explorer (`agent/nodes/explorer.py`)
- **Open files:** `db/inspector.py`, `db/relationships.py`, `agent/spec_schemas.py`
- **Prompt to IDE:**
  > Create `agent/nodes/explorer.py` handling `reconcile` verdicts of `probe_data` (max 1 round, `<= 2` probes, `0.75s` timeout each):
  > - `distinct_like`: `SELECT DISTINCT col FROM table WHERE LOWER(col) LIKE ? LIMIT 10`
  > - `check_cardinality`: measure `COUNT(*)` vs `COUNT(DISTINCT key)` on both sides of a join.
  > Append results to `state["evidence_ledger"]` and `state["profile_slice"]["value_hits"]`, increment `probe_rounds`, and route back to `reconcile`. Add unit tests in `tests/test_explorer.py`.

### Task 3.2 — Direct Spec-to-Step Bridge (`agent/spec_bridge.py` + `agent/nodes/classify.py`)
- **Open files:** `agent/schemas.py`, `agent/spec_schemas.py`, `agent/nodes/generate_sql.py`
- **Prompt to IDE:**
  > 1. Create `agent/nodes/classify.py` setting `complexity` deterministically (`hard` if `>= 3` tables, `MEDIAN`, `confidence == "low"`, post-clarification, or `origin == "prior_turn"`).
  > 2. Create `agent/spec_bridge.py` with `spec_to_step(spec: TaskSpec) -> Step` mapping high-confidence reads directly to a `Step` (bypassing `planner` LLM call), putting `in`/`like`/`between`, `inclusion_policy`, and `tie_policy` instructions clearly in `step.description`.
  > 3. Add `tests/test_spec_bridge.py`.

### Task 3.3 — Post-Execution Result Reviewer (`agent/nodes/review_result.py`)
- **Open files:** `agent/nodes/sandbox_run.py`, `agent/routing.py`, `agent/graph.py`, `docs/QUARRY_V2_MASTER_SPEC.md` (Section 5)
- **Prompt to IDE:**
  > Create `agent/nodes/review_result.py` and insert it between `sandbox_run` and `risk_gate` for `data_question` reads when `config.NEW_FLOW` is True.
  > Implement the 5 deterministic checks from Section 5 of `docs/QUARRY_V2_MASTER_SPEC.md` (expected columns/limit, **empty-result filter isolation**, duplicate entity/join fanout, all-NULL metric, tie-at-cutoff notice).
  > Invoke `REVIEW_RESULT` LLM call ONLY when `complexity == "hard"` or a code check failed. On `retry` (max 1 retry), set `last_error = retry_reason` and route back to `generate_sql`.
  > Add `tests/test_review_result.py` proving: (a) 0-row wrong spelling triggers filter isolation and retries, (b) join fanout duplicates are caught, (c) clean results pass with 0 LLM calls on simple queries.

---

## Final Pre-Demo Verification (~1 hour)
1. Run `python -m pytest -q tests` with `QUARRY_NEW_FLOW=0` and `QUARRY_NEW_FLOW=1`.
2. Run all 6 showstopper queries from Section 8 of `docs/QUARRY_V2_MASTER_SPEC.md` live in the UI (`http://127.0.0.1:8000`) and verify the trace, clarification buttons, honest abstention, and `"How I understood your question"` block.
