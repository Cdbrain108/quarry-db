# Quarry V2.6 patch plan (against Quarry_DB_V2_5_Audited_Verified.zip)

Design-first, minimal, schema-derived changes. No new prompt rules for the seven
blockers, no regex fast paths, no database-name hardcoding added. Safety rules
stay as tested code; meaning rules stay in readers/glossary/profile.

Baseline archive: `Quarry_DB_V2_5_Audited_Verified.zip`
SHA-256 `0d8e4d39163437c93ce62e5a88b6e235f778ecfb67c59c7fe2f149bb910b3441` (244 entries).
Candidate was edited only in the isolated `draft/` tree; the untouched extraction
was used for exact diffs (`../quarry-workflow-package`).

## The seven blockers and the chosen fix

1. **Structural anti-fanout (independent metric branches)**
   `agent/sql_constraints.py`: `independent_branch_error()` now proves, per
   aggregate branch, that the branch reaches the *complete* entity key without
   multiplying its input rows (`_measure_inputs`, `_branch_inner_edges`,
   `_source_key`). Intermediate path tables need not appear in the result.
   Row-product measures (`SUM(fact.qty * lookup.price)`) are recognised as one
   event grain only when the actual JOIN clauses prove every other operand
   table is a key-preserving lookup on the driving fact — catalog paths alone
   are not enough. Flat multi-hop SQL routes to repair; grouped/CTE forms pass.
   Composite-FK paths are proven component-by-component (FK `seq` ordinality is
   now preserved by `db/inspector.py` and honoured by `_parent_links`).

2. **Canonical FTS5 approval fingerprints**
   One run-scoped `db_fingerprint` is captured at inspection
   (`agent/nodes/inspect_env.py`, `agent/memory_store.py:compute_db_fingerprint`)
   and threaded through retrieval, success recording, run history, `/approve`
   (`web/api.py`) and `/sample/report`. The fingerprint namespaces approved
   examples (SQLite: file stamp incl. WAL; PostgreSQL: endpoint + schema); it
   never authorises writes. Failed runs expose no `validated_sql`; `/approve`
   accepts execution statuses `ok|done|zero_row_success|truncated_preview`
   with the recorded source, never the currently selected database.

3. **WAL-aware relationship caching** (`db/relationships.py`)
   Verified-key probes are cached with a key containing main-file and WAL
   stamps plus a schema signature; both positive and negative proofs
   invalidate when either file changes. `clear_relationship_cache(path)` runs
   on committed source mutations (executor/import paths).

4. **PostgreSQL write integrity** (`db/backends/postgres_backend.py`, `db/supabase.py`)
   Production is read-only: `DB_MODE=readwrite` is accepted only with
   `QUARRY_DEPLOYMENT=local` **and** `QUARRY_AUTH_MODE=local`; preview and
   execution both refuse writes otherwise (startup also validates via
   `supabase.get_mode()`). Local destructive approvals require a pre-write
   `pg_dump` custom-format artifact in `BACKUP_DIR`, produced from an exported
   snapshot on a separate connection (the execution transaction is never
   disturbed); if snapshot export is unavailable the dump falls back to a
   plain pre-write dump. Missing/failed backup aborts the write. Rollback
   previews and exact-effect checks are unchanged.

5. **Verified identity** (`web/identity.py`)
   Shared mode verifies Firebase RS256 ID tokens (issuer, audience, expiry,
   `auth_time`); the owner key is `sha256(issuer + NUL + subject)` (64 chars).
   Local/shared/demo session stores stay separate; legacy owners are not
   relinked automatically.

6. **Session CAS** (`web/session_store.py`, `web/session.py`)
   Durable sessions carry a store `revision`; save/delete are
   revision-checked (`SessionConflict` → HTTP 409, state reloads, no stale
   resurrection). Snapshot import is insert-only. Persistence happens before
   mutations are acknowledged or queued. Documented limitation: CAS does not
   coordinate process-local checkpoints/busy state/cancellation, so run with
   `--workers 1` until session concurrency is safe.

7. **Direct SQLite upload limits** (`db/import_files.py`)
   A single `.db/.sqlite/.sqlite3` upload is staged to disk and validated
   before publication or DuckDB warming: at most 60 ordinary stored tables,
   150 columns/table, 2,000,000 cumulative rows, integrity `quick_check`.
   Views, virtual tables and shadow tables are rejected; rejection leaves the
   active database unchanged and triggers no warming.

Supporting determinism fixes found during live evaluation (all schema-derived,
no new prompt rules): reader-reconciliation equivalences in
`agent/nodes/reconcile.py` (child-FK vs parent-key group columns, PK-vs-label
per-entity grain, omitted group_by under `include_unmatched`/limit-1,
calendar half-open vs `between` encodings, glossary catalog-encoding filters,
non-computable clarification options, dimension-grain inclusion policies,
superlative order direction, formula alias normalisation, order-value ranking
binding to the recorded order total in both planner and spec bridge,
anti-join is-null markers, prior-run refinement carry-over via the recorded
prior `spec`), evidence-gate identity exemption for verified keys and
correlated `EXISTS/NOT EXISTS` metric links (`agent/evidence.py`), ranked
amount-product ordering (`agent/sql_constraints.py`), review-fragment repair
instead of abstention (`agent/nodes/review_read.py`), and the
`evals.classroom_lab` duplicate-id demo crash (insert id 105; fixture unchanged).

## Rollout / rollback

- Pin `QUARRY_NEW_FLOW=1` in production (`.env.example` already defaults to it).
  Startup in production mode refuses local auth or new-flow-off.
- Production PostgreSQL: `DB_MODE=read` (default). `readwrite` only for local
  disposable parity (`QUARRY_DEPLOYMENT=local`, `QUARRY_AUTH_MODE=local`).
- Run exactly one uvicorn worker (`--workers 1`) until session concurrency is
  safe; CAS protects stored revisions, not in-process checkpoints.
- Keep `pg_dump`/`pg_restore` (PostgreSQL 16+) on `PATH` wherever local
  destructive approvals are enabled; the backup is abort-on-failure.
- Rollback: set `QUARRY_NEW_FLOW=0` to return to the legacy planner flow;
  set `DB_MODE=read` to freeze PostgreSQL writes. Session store, memory and
  backup files are additive and can be left in place.
- Retire legacy branches only after live evaluations pass repeatedly (see
  tracker below); do not remove them in this patch.

## Evidence tracker (status changes only with a pasted run result)

| Gate | Result | Evidence |
|---|---|---|
| Archive baseline verified | SHA-256 above; baseline multi-hop false-accept/false-reject reproduced | `../quarry-workflow-package` untouched extraction |
| Anti-fanout + composite/verified keys + row-product | unit tests pass | `tests/test_independent_branches.py` |
| WAL positive/negative invalidation | unit test pass | `tests/test_relationship_cache.py` |
| PostgreSQL production refusal + backup abort | unit tests pass | `tests/test_postgres_backend.py` |
| Session CAS stale save/delete | unit test pass | `tests/test_session_persistence.py` |
| SQLite upload rejection limits | unit tests pass | `tests/test_sqlite_import_limits.py` |
| Approval fingerprint end-to-end | unit test pass | `tests/test_web_api.py::test_sample_run_approval_uses_recorded_fingerprint_after_source_change` |
| `evals.classroom_lab` offline demo (B1) | `Passed:` | run 2026-12-11 |
| Hard live suite ≥14/15 | **14/15** on `v26-hard-final05` (miss: T5 turn-2 unexpected clarification) | `audit_logs/v26-hard-final05.jsonl` |
| PostgreSQL 16 HTTP checks 7/7 | **7/7** on `v26-pg-diag07` (fresh `quarry_parity_diag07`, PG 16.16) | `audit_logs/v26-pg-diag07.jsonl` |
| Full pytest new flow (`QUARRY_NEW_FLOW=1`) | **855 passed** | `../pytest-newflow2.log` |
| Full pytest legacy flow (`QUARRY_NEW_FLOW=0`) | **855 passed** | `../pytest-legacy.log` |
| Dedicated PostgreSQL suite | included in both full runs above | `tests/test_postgres_backend.py` |

Notes on variance (classified in `audit_logs/v26-classification.md`):
live hard/PG outcomes vary run-to-run with provider latency/timeouts and
reader encodings; several full runs scored 10–13/15 before the reconciliation
normalisations above. The count-minimum gate relaxation tried during
evaluation was reverted to preserve the baseline test contract
(`COUNT(*)`/non-null key only); M5 may need the COUNT(*) SQL form.

## V3 blueprint (plan only — no build without review)

Phase 1 — Executable IntentIR. Replace the loose TaskSpec dicts with a typed,
versioned IR (entities, measures with explicit grain, filters with provenance,
inclusion/tie policies, calendar periods as half-open ranges) that both readers
emit and the bridge compiles without planner LLM round-trips. Acceptance:
hard suite ≥14/15 across three consecutive runs; zero mode-collapse clarifications.

Phase 2 — Analytical Dependency DAG. Replace the linear step list with a DAG
of typed nodes (scan, join-on-proven-key, aggregate-to-grain, anti-join,
rank/cutoff) so multi-step and follow-up requests compose explicitly and
independent branches are structurally separated by construction.
Acceptance: M6/T5-style follow-ups pass without prompt reminders; fanout is
unrepresentable rather than detected.

Phase 3 — Unified SourceAdapter. One interface over SQLite/Postgres/federated
sources: schema+fingerprint, verified relationships, read preview, backup and
commit with the same semantics (the PostgreSQL backend is the reference).
Legacy planner branches retire only after both flow modes score equally on
the live sets. Acceptance: PG parity 7/7 and SQLite suites green through the
same adapter tests; `--workers >1` only after checkpoint/busy coordination
moves behind the adapter.
