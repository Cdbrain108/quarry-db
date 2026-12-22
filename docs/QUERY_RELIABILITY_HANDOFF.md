# Quarry query reliability handoff

Continue in the existing Text_to_SQL checkout. Preserve staged, unstaged and untracked work. In particular, agent/rankings.py and several regression tests are currently untracked. Use the working directory itself when switching IDEs. A fresh clone will omit these changes.

## Status on 9 December 2026

The production frontend built successfully. The full local workspace on port 8016 served that build, listed `movielens_32m`, `retail_demo` and `tpch_sf1`, and returned **87,585 movies** after database selection. This checks connectivity and a simple count. The ten-row ranking below still needs its own end-to-end result. The previous chat located `school.db` in Quarry's trash. Preserve that state.

Earlier Chromium checks passed for Backspace, Back/Forward, draft restoration, CSV import, turn completion and desktop/mobile pagination. The compact eight-turn session response fell from 28.7 KB to 12.8 KB before compression. The workspace JavaScript chunk fell from 56.8 KB to 24.7 KB gzipped. An ordinary completed read avoided a second session fetch and a schema catalog reload. Use these as regression baselines.

## Start with the unfinished MovieLens check

The previous chat recorded 363 passing backend tests. Its real MovieLens API run reached the clarification but timed out during SQL execution. The current ranking implementation aggregates ratings by movie ID before joining titles. Verify that revision against the 32M dataset before making further changes.

1. From the repository root, start the current checkout on a free local port. For example, run `.\.venv\Scripts\python.exe -m uvicorn web.api:app --host 127.0.0.1 --port 8032`. Open its workspace or use the API sequence below. An older server may still be listening on 8030.
2. POST `/api/session`. Use the returned ID as the `X-Workspace-Session` header. POST `/api/session/turns` with `{"text":"use movielens_32m and find out top movies from it","auto_discover":true}`. Poll GET `/api/session` until `busy` is false. Expect option 2 to be “Most frequently rated.”
3. POST a second turn with `{"text":"2","interrupt_id":"<pending.id>"}` and poll again. Record the database, execution status, validated SQL, ordered rows, active elapsed time, model request count and stop reason. On failure inspect `last_failed_run` and the final assistant message.
4. Independently open `workspace/movielens_32m.db` read-only. Compute the expected ten rows with the query below. Compare every ID, title and count in order. The previous direct lookup found *The Shawshank Redemption (1994)* first with 102,929 ratings.

```sql
WITH counts AS (
    SELECT movieId, COUNT(movieId) AS n
    FROM ratings
    GROUP BY movieId
)
SELECT m.movieId, m.title, counts.n
FROM counts JOIN movies AS m ON m.movieId = counts.movieId
ORDER BY counts.n DESC, m.movieId ASC
LIMIT 10
```

Acceptance for this turn requires all ten rows to match, execution to finish within the configured turn deadline, and zero actual model requests. Run once more in a fresh session to distinguish first-run and repeat timings. Keep the source dataset read-only.

## Fix the first failing stage

| Observed failure | Where to investigate | Check after a change |
| --- | --- | --- |
| The reply “2” loses its meaning or uses the wrong database | agent/nodes/clarify.py, agent/definitions.py, agent/nodes/intent.py and web/session.py | The resumed turn retains the selected count metric, movie entity and original database. |
| The planner sees only ratings or rejects the relationship | agent/nodes/inspect_env.py, agent/nodes/planner.py and db/relationships.py | Both tables are visible. The entity key is unique and the metric uses a supported relationship. Preserve rejection of ambiguous relationships. |
| Valid grouped SQL is rejected, or incorrect SQL passes | agent/sql_constraints.py and tests/test_metric_relationship.py | Follow the grouping key from the ratings subquery through the equality join to movies. Check descending count, deterministic tie order and limit. Add a test for the smallest observed failure. |
| Query execution consumes the deadline | agent/rankings.py and agent/nodes/sandbox_run.py | Capture EXPLAIN QUERY PLAN and time the validated SQL read-only. Determine whether time is spent scanning ratings, joining titles or retrying after a timeout. Preserve deadline and result semantics. |

## Measure natural-language accuracy beyond MovieLens

1. Run focused tests first with `.\.venv\Scripts\python.exe -m pytest -q tests/test_ranked_entities.py tests/test_metric_relationship.py tests/test_movie_metric_sql.py tests/test_query_accuracy_eval.py`. These include the exact prompt, a filtered follow-up, duplicate titles and a books/loans example.
2. Run the existing seven-case benchmark using `.\.venv\Scripts\python.exe -m evals.query_accuracy --runs 1` with the configured provider and synthetic dispatch fixture. Record correct answers, correct clarifications, wrong answers marked done, other failures and model calls. Record provider unavailability separately. Scripted tests establish graph behavior but cannot estimate live model accuracy.
3. Extend that benchmark with held-out multi-table questions and conversational follow-ups. Include a paraphrase without the word “top,” a grouped ranking with a filter, and a case with two plausible joins. Define expected rows or the required clarification before running each case. Compare the same questions and fixture before and after any fix.
4. For each new failure, trace the first divergence across database selection, schema discovery, metric clarification, planning, verification and execution. Replay with a controlled model response to distinguish a model error from a deterministic graph error. Fix at that stage and rerun the failing case, focused tests and then the full backend suite with `.\.venv\Scripts\python.exe -m pytest -q tests`.

Deliver the exact MovieLens result and timings, the live benchmark numerator and denominator, any wrong answers marked done, changed files, and remaining reproducible failures. Report unavailable checks explicitly.

## Remaining work from the earlier reviews

Start with the MovieLens reproduction above. Use the [architecture plan](QUERY_RELIABILITY_ARCHITECTURE.md) for the semantic failure cases. Run existing checks before changing code. A missing measurement calls for a measurement first.

| Priority | Work for the next IDE | Evidence needed to close it |
|---|---|---|
| 1 | Run the full backend suite on the current working tree. The 363-pass result belongs to an earlier run. The latest attempt stopped with Windows error 5 in pytest's temporary directory. | Use a fresh writable temp path as shown below. Record passed, failed and skipped totals. Investigate any application failure and rerun. |
| 2 | Verify live reasoning, provider fallback and held-out accuracy. Earlier timeout tests exercised standard and reasoning fallback with simulated providers. Include a MovieLens minimum-rating filter, a follow-up changing that threshold and a TPC-H aggregation with independently computed rows. | Record the route actually used, attempts, correct rows or clarification, provider failures and stage timings. Compare models on identical synthetic cases and budgets. The earlier automatic review blocked sending uncommitted planner instructions and schemas externally. Obtain the required authorization before running that comparison. |
| 3 | Check OLAP correctness and speed under load. Start with `tests/test_olap_correctness.py`. Compare indexed lookups, scans and grouped joins on SQLite and DuckDB, with a missing snapshot, a warm snapshot and concurrent requests. Use disposable copies for writes and source replacement. | Match ordered results, confirm committed changes invalidate stale snapshots, and verify that cancelled or timed-out work releases its worker. Record engine, fallback reason, first-build time and p50/p95. Earlier warm measurements favored SQLite for the indexed lookup and DuckDB for scans. The historical first TPC-H snapshot read took 78.4 seconds. |
| 4 | Check portability and shared deployment separately. Exercise the supported SQLite, real staging Supabase PostgreSQL and local read-only federation paths. Check the deployed authentication configuration and user ownership of sessions and writable resources with two staging test accounts. | Record the backend and deployment used for each check, expected query rows, and expected access decisions. Keep unavailable staging environments open. Local tests with mocked connections do not establish hosted behavior. |
| 5 | Recheck UI/API behavior on the final revision. Run `frontend/tests/workspace_navigation.py` against a disposable server. Exercise query completion, database switching, history, import and pagination. Check compact responses and legacy clients. | An ordinary completed read displays its rows without redundant full-session or catalog requests. A catalog-changing operation refreshes the explorer. Record request counts, bytes and stage p50/p95 for a count, lookup, evidence-dependent query and abstention. Label local and hosted measurements separately. |
| 6 | Finish the requested repository handoff. Review staged, unstaged and untracked changes, including the ranking implementation, UI activity hook, regression tests and both reliability documents. | Rebuild in `frontend` with `npm.cmd run build`. If application code changed, restart port 8016 and repeat the live catalog and MovieLens count checks. Review the intended source changes for the pending commit, exclude credentials, databases and temp fixtures, then record the commit ID and remaining changes. |

From PowerShell in the repository root, give pytest a new fixture directory for each run.

```powershell
$testTemp = Join-Path $env:TEMP ("quarry-tests-" + [guid]::NewGuid())
.\.venv\Scripts\python.exe -m pytest tests -q --basetemp $testTemp
```
