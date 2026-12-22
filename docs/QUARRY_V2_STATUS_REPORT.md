# Quarry DB V2 — Implementation, Test & Remaining Work Report

Generated: 2026-12-10

---

## 0. Work Completed So Far (Session Chronology)

1. **Unpacked & Integrated V2 Package:** Merged V2 modules into the workspace, repaired `web/session.py` stage tracking, `agent/routing.py` deterministic fast paths, `agent/nodes/dual_interpret.py` cancellation/deadline handling, and `tests/conftest.py` / legacy `ScriptedModel` test expectations.
2. **Added Empty-Filter Isolation:** Updated `agent/nodes/review_result.py` (`isolate_empty_filters` / `evaluate_result_deterministically`) to detect non-empty base tables and isolate failing predicates using `probe_distinct_like`, plus added unit test coverage in `tests/test_v2_working_model.py`.
3. **Built Direct `spec_to_step()` Bridge:** Created `agent/spec_bridge.py` and wired it into `reconcile_node`, `routing.after_reconcile`, and `agent/graph.py` so high-confidence converged reads skip the `planner` LLM call (`tests/test_spec_bridge.py`).
4. **Added Approved-Example FTS5 Memory:** Implemented `agent/memory_store.py` (`workspace/.memory/<db>.sqlite`), wired retrieval into `dual_interpret` and `generate_sql`, and gated writes in `execute_real` on explicit approval or post-clarification success (`tests/test_memory_store.py`).
5. **Retired Hardcoded Rules Behind Evals:** Migrated `retail_demo` revenue and MovieLens release-year rules into `workspace/trusted_metrics.json` / `db/discovery.py` / `db/demo.py`, fixed V2 precision bugs in `dual_interpret.py`, `reconcile.py`, and `review_read.py`, and retired the `QUARRY_NEW_FLOW=1` branches in `routing.py`, `planner.py`, and `evidence.py`.
6. **Extended PostgreSQL / Supabase Parity:** Shared profiling logic in `db/class_profile.py` and implemented `auto_prepare`, `value_hits`, and `probe_distinct_like` across `SQLiteBackend` and `PostgresBackend` (`tests/test_postgres_backend.py`).
7. **Fixed Live E2E Edge Cases:** Added `_EXPLICIT_WRITE_START` in `agent/nodes/intent.py` so imperative single-DB deletes route to HITL approval, and updated `QUALIFIER_SKIP` and `stated_phrase` in `agent/sql_constraints.py` so phrases like `"include labs"` and `"South campus"` pass validation on multi-child `LEFT JOIN` queries.
8. **Built Frontend & Ran Final Verification:** Built `frontend/dist` (`vite build`), passed `git diff --check`, ran `unittest` (`6/6`), full `pytest` on both `QUARRY_NEW_FLOW=0` and `QUARRY_NEW_FLOW=1` (`807/807` each), `evals.query_accuracy` (`7/7`), and 7/7 live HTTP checks on port `8008` across `retail_demo`, `movielens_32m`, and disposable `live_campus` (followed by cleanup of temporary `live_campus` artifacts).

---

## 1. What Was Implemented

### 1.1 V2 Pipeline Wiring & Guard Fixes
- **Configuration & Routing (`config.py`, `agent/routing.py`, `agent/graph.py`):**
  - `NEW_FLOW` defaults to `1` (`QUARRY_NEW_FLOW=0` reverts to baseline for A/B testing).
  - Wired deterministic fast paths (`after_inspect`, `after_reconcile`) and direct `prepare_sandbox` edge for bridged reads.
- **Session & Dual Interpretation (`web/session.py`, `agent/nodes/dual_interpret.py`):**
  - Updated `STAGES` metadata, cancellation/deadline propagation, and grounding rules (`DOCUMENTED_DEFAULTS`, `READER_B_PROMPT`) so matched values/columns are not misreported as `missing_facts`.
- **Imperative Write Guard (`agent/nodes/intent.py`):**
  - Added `_EXPLICIT_WRITE_START` so single-database imperative DDL/DML requests (`delete|remove|drop|truncate|insert|update|alter|create ...`) reliably route to `db_task` and trigger confirmation/HITL gates while preserving multi-DB federation rejection.
- **SQL Constraint False-Positive Fix (`agent/sql_constraints.py`):**
  - Extended `QUALIFIER_SKIP` (`include`, `including`, `exclude`, `excluding`, `keep`, `keeping`, `without`, `across`, `per`) and updated `stated_phrase` in `check_read_requirements` to match `<value> <column>` (e.g., `"South campus"`) as well as `<value> <entity>`, preventing valid filtered `LEFT JOIN` queries from being rejected.

### 1.2 Empty-Result Filter Isolation (`agent/nodes/review_result.py`)
- Updated `review_result`, `isolate_empty_filters`, `isolate_empty_filters_remote`, and `evaluate_result_deterministically` to check `base_has_rows` when `entity_rows` is absent and probe predicates via `probe_distinct_like` / bounded `SELECT COUNT(*)`, surfacing stored spellings or join drops in `retry_reason` while accepting genuine zero-row single filters.
- Preserved exact `rollback_sandbox_step()` cleanup on retry.

### 1.3 Direct `spec_to_step()` Bridge (`agent/spec_bridge.py`, `agent/nodes/reconcile.py`)
- Implemented `can_bridge_spec`, `spec_to_step`, and `bridge_spec_to_plan` to compile high-confidence converged `TaskSpec` reads directly into validated `Step` objects—bypassing the `planner` LLM call.
- Preserves `inclusion_policy`, `tie_policy` (`all_ties` clears `Step.limit`), half-open `time_range`, join paths (`required_joins` for scalar grain, `metric_relationships` for non-scalar grain, omitting unreferenced `NOT EXISTS` anti-join tables), and parent `group_by` entity inference.

### 1.4 Approved-Example SQLite FTS5 Memory (`agent/memory_store.py`, `config.py`)
- Added `MEMORY_DIR = WORKSPACE_DIR / ".memory"` storing `(question, spec, validated_sql, db_fingerprint)` in SQLite FTS5 (`approved_examples` + `examples_fts` + triggers) keyed by `compute_db_fingerprint`.
- Records examples via `record_turn_success` in `agent/nodes/execute_real.py` strictly on `explicit_approval` or `post_clarification` read success.
- Retrieves top-3 matches above Dice overlap threshold (`min_score=0.35`) wrapped in `<db_data>` delimiters (`format_untrusted_examples`) into `agent/nodes/dual_interpret.py` and `agent/nodes/generate_sql.py`.

### 1.5 Eval-Gated Hardcoded-Rule Retirement
- Migrated `retail_demo` revenue (`quantity * price`) and `movielens_32m` release-year title suffix (`'(YYYY)'`) out of active V2 query logic into `workspace/trusted_metrics.json`, `db/discovery.py` (`load_glossary_entries`, `match_glossary_amount_product`), and `db/demo.py` (`DEMO_TRUSTED_METRIC`, `_ensure_demo_glossary`).
- Retired `plan_movielens_release_year_count` / `MOVIE_RELEASE_YEAR_COUNT` bypass (`agent/routing.py`, `agent/nodes/planner.py`, `agent/rankings.py`) and hardcoded `demo.NAME` / `demo.REVENUE_COLUMNS` branching (`agent/nodes/planner.py`, `agent/evidence.py`) when `config.NEW_FLOW` is enabled.
- Normalized reconciliation (`_norm_entity`, `_norm_tie_policy`, `_norm_order_item`, `_norm_formula`, `_material_measures`, `_table_keys`, `_effective_filters`) in `agent/nodes/reconcile.py` and whitespace matching in `agent/nodes/review_read.py`.

### 1.6 PostgreSQL / Supabase Backend Parity
- Extracted engine-agnostic profiling helpers in `db/class_profile.py` (`write_cache_file`, `read_cache_file`, `needs_profile_sampling`, `profile_columns_from_fetcher`, `match_samples_to_question`).
- Extended `DatabaseBackend` (`db/backends/base.py`) with `auto_prepare`, `value_hits`, and `probe_distinct_like` across `SQLiteBackend` (`db/backends/sqlite_backend.py`) and `PostgresBackend` (`db/backends/postgres_backend.py`), and wired `_auto_value_hits` (`dual_interpret.py`) and `review_result` (`isolate_empty_filters_remote`) through the backend interface.

---

## 2. Tests & Verification Summary

### 2.1 Verified After the Final Code Edit (`agent/sql_constraints.py`)
| Check | Command / Target | Result |
|---|---|---|
| V2 Unit Tests | `python -m unittest -v tests/test_v2_working_model.py` | **6/6 passed** (`0.680s`) |
| Full Suite (Baseline) | `QUARRY_NEW_FLOW=0 python -m pytest -q tests` | **807 passed** (`124.04s`) |
| Full Suite (V2) | `QUARRY_NEW_FLOW=1 python -m pytest -q tests` | **807 passed** (`137.31s`) |
| Frontend Build | `npm --prefix frontend run build` | **Succeeded** (`vite v8.4.1`, `1.55s`) |
| Diff Hygiene | `git diff --check` | **Exit 0** |
| Standard Accuracy Eval | `QUARRY_NEW_FLOW=1 python -m evals.query_accuracy --runs 1` | **7/7 (`1.0`, `wrong_done: 0`)** |
| Live HTTP E2E (`127.0.0.1:8008`, `QUARRY_NEW_FLOW=1`) | Frontend `/`, fast count (`retail_demo`), ambiguous ranking clarify (`movielens_32m`) + 1994 glossary count (`785`), multi-child zero-fill `LEFT JOIN` (`live_campus`), missing-fact abstention (`retail_demo`), FK clarify + HITL write approve + backup (`live_campus`) | **All 7/7 checks passed** (temporary `live_campus` DB/backups cleaned afterward) |

### 2.2 Earlier Checkpoint Evals (Pre-Final `intent.py` / `sql_constraints.py` Guards, `QUARRY_NEW_FLOW=1`)
| Eval | Result | Notes |
|---|---|---|
| `evals/classroom_lab.py --live` | **Passed** (`6` model calls vs `5` baseline) | Run before final `intent.py` / `sql_constraints.py` fixes |
| `evals/hard_query_accuracy.py --runs 1` | **10/15** | Run before final `M4` / `intent.py` / `sql_constraints.py` edits |
| `evals/holdout_query_accuracy.py --suite holdout` | **`H1, H3, H4, H5, H6, H7, H9` passed** | Run before final edits |

---

## 3. What Remains to Fix / Next Priorities

1. **Re-run Full Evals & Improve Hard Query Accuracy (`10/15` -> `15/15`):**
   - `evals/hard_query_accuracy.py`, `evals/holdout_query_accuracy.py`, and `evals/classroom_lab.py` have not been re-run since the final `intent.py` and `sql_constraints.py` edits, and 5 of 15 hard benchmark cases still failed in the earlier checkpoint run.
2. **Live PostgreSQL / Supabase End-to-End Verification:**
   - `PostgresBackend` parity (`auto_prepare`, `value_hits`, `probe_distinct_like`) is covered by unit/mocked tests in `tests/test_postgres_backend.py`, but has not yet been tested live against a real remote PostgreSQL / Supabase database.
3. **Complete Retirement of Remaining Legacy / Dataset-Specific Helpers:**
   - Remove `if not config.NEW_FLOW:` legacy branches in `agent/routing.py`, `agent/nodes/planner.py`, and `agent/evidence.py` once A/B baseline fallback is no longer needed.
   - Generalize `_MOVIELENS_FIELDS` / `"movielens_32m"` tag-labeling helpers in `agent/text_evidence.py` into schema/glossary metadata.
4. **Tighten Subjective Ambiguity vs. Abstention Routing:**
   - In live testing, subjective phrasing like `"What is the best product?"` occasionally abstained (`insufficient_evidence`) when a reader flagged missing rating/quality columns in `missing_facts`, instead of consistently offering numbered computable interpretations (`clarification_needed`).
5. **Local Environment / Repo Cleanup:**
   - Port `127.0.0.1:8000` is currently held by external process PID `17924` (`quarry-session-transfer.py`), which forced live verification onto port `8008`.
   - Pre-existing untracked items in the repo root (`.query-intent-test-*`, `quarry-workflow-package/`, `quarry-workflow-package.zip`) remain untouched and should be removed or gitignored before committing.
