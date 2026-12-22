# Antigravity prompt for Quarry DB

Implement a focused correctness and integration pass in `D:\DATA_SCIENCE2.0\Projects\Text_to_SQL`. Read `docs/ASTRA_READ_RELIABILITY.md`, `docs/ASTRA_ARCHITECTURE_BRIEFING.md` and `docs/QUARRY_DECISION_REPLAY_AND_INTENT_PLAN.md` first. Inspect current code and call sites. The previous report described the full roadmap as implemented. Several components are still standalone helpers. Prove changes through the real graph and API paths.

Work in the source checkout. Preserve existing uncommitted work. Keep application defaults conservative. Do not deploy, restart the running webapp, change live flags, overwrite the sibling copy, use private user data, spend provider quota or perform real writes against existing databases in this pass. Use synthetic fixtures, scripted provider responses and disposable test workspaces. If the code has changed, rerun each reproduction and report its actual status.

## 1. Fix false success reports first

Write failing regression tests before each fix. Keep an evidence table with the original result, expected result, changed files and passing test command. Do not weaken existing tests or hardcode benchmark questions, names, identifiers, prompts or expected rows in application code.

### Evaluation

In `evals/unseen_read.py`, the CLI contains `if args.self_check or True`. The self-check runs reference SQL and unconditionally assigns exact success. In an offline probe, replacing `score_rows` with a function that always returns False still yielded 10 exact.

* Keep `--self-check` for fixture validation. Report `mode=oracle_only`, references executed, errors and fixture runtime. Omit candidate accuracy, silent-wrong counts and application latency. Require an explicit mode and fail on missing candidate configuration.
* Add a separate candidate mode using the real Quarry HTTP turn path and a fresh isolated session for each question. Reuse existing helpers in `evals/hard_query_accuracy.py`. Expose only the question and normal scoped catalog to Quarry. Keep the independent reference SQL, expected rows and scoring code outside the candidate. Confirm the service received the exact seeded fixture. Fail the run if no candidate submissions occurred or the wrong engine ran.
* Score full typed results, duplicates, nulls, required columns, order and peer ties. Use exact integer and decimal comparison, a declared float tolerance, no unconditional four-decimal rounding, no bool/int equivalence. Distinguish incomplete previews from complete results. Count timeouts, parser failures, outages, abstentions, clarifications and partial answers. Score confidently delivered wrong results as silent wrong. Keep first draft, repaired completion and repeat trials separate.
* Run offline API tests with scripted model outputs through the graph. Inject one wrong count, a missing WHERE, incorrect tie membership, dropped duplicate, reversed explicit order, spurious clarification, timeout, truncated result and wrong engine. Each must fail its own criterion. Include a good control. Keep scripted, oracle-only and live scores separate.
* The current generator mostly renames a single parent-child graph. Add structurally different schemas including a composite key, two child branches and a genuine multi-hop relationship. Include ties at the cutoff. Align prompts with the oracle so unspecified peer order or an unstated extra ID cannot create false failures. Hash DDL, seed, fixture data, questions, references and scorer policy in the manifest.

### Replay

In `evals/decision_replay.py`, the CLI provides no evaluator. Counting loop iterations currently allows an empty private segment with `complete=false` to return `ok=true, status=matched, replayed_events=0`. A changed expected event action also passed without recomputation.

* Split envelope/digest validation from actual replay. Only report `matched` after reconstructing deterministic decisions from complete independent inputs. Return a nonzero CLI exit for empty, incomplete, truncated, missing-input, unsupported-version, missing-evaluator, malformed, dangling-reference or unevaluable fixtures. A validation-only command must say `validated_only`.
* Implement real baseline and candidate evaluator registries. Pass the stage and frozen inputs to evaluators. Never pass the expected output or original event into the candidate evaluator. Inject saved model responses, schema, scoped evidence, glossary, prior bindings, policy and clock. Rerun deterministic binding, reconciliation, plan validation and SQL verification where supported. Deny network, provider calls, database access, checkpoint writes and SQL execution during offline replay. Do not stub the decision under test.
* Compare actual action, material differences, rule IDs, selected semantics, plan obligations, violations and next route. Count only evaluated boundaries. Report the first divergence and explain missing downstream inputs. Add command-line tests without a supplied test lambda, including a valid fixture, mutated expected decision, changed input with recomputed digest, corrupted object, zero evaluations and an unknown stage. An optional partial diagnostic must never certify the whole trace.

## 2. Close the active order-validation gap

Review `agent/contracts/read.py`, `agent/contracts/bindings.py`, `agent/nodes/planner.py`, `agent/spec_bridge.py` and `agent/nodes/static_check.py`. These are two reproduced helper-level failures. Check the entire path before making claims about delivered results.

* For an alias `n = COUNT_DISTINCT(events.id)`, `verify_order_sequence_against_contract(["n DESC"], step, measures=...)` returned no error for `step.order_by=[{table:"events",column:"id",function:"COUNT",distinct:false,direction:"DESC"}]`. Remove alias expansions that conflate DISTINCT, ordinary aggregates, bare input columns or same-named columns on another role.
* `verify_plan_against_contract` accepted a contract requiring `events.id DESC` with a special step containing only `verified_read_sql="SELECT id FROM events"` and no order. Inspect planning-required, prior-result, product and formula paths too. A flag alone cannot discharge an order obligation. When order is represented directly in verified SQL or a prior binding, independently prove it from the right scope.
* Resolve the complete sequence by expression lineage, source role, aggregate, distinctness, direction, NULL placement and applicable collation. Keep formula and ordinary keys in their requested positions. Distinguish final display order from ranking, selection and pagination. Restore a missing key only from an unambiguous accepted binding. Reject conflicts or missing evidence before delivery. Maintain existing valid tie-break semantics.
* Test bridge, planner and final normalized SQL separately. Include valid aliases, mixed formula and label ordering, dropped secondary key, reversed direction, CTE-only order, wrong table, changed DISTINCT and added cap. Exercise both flows and existing product-winner controls.

## 3. Make decision traces usable through clarification and recovery

* In `agent/decision_trace.py` and graph nodes, capture real inputs and outputs, including both reader roles before and after grounding, unavailable peers, cache status, required slots, scoped schema fingerprint and metadata, glossary revision, selected contract, planner output, rejected SQL and proof witnesses. The current explicit `append_event` call in `static_check.retry_sql` does not provide private boundary inputs. A telemetry fallback cannot reconstruct them. Avoid losing other stages when one explicit event exists. Require coverage for each relevant stage before marking complete.
* Keep one turn ID and increment segment exactly once per accepted resume, including recovery. Distinguish parts from segments. Ensure segment-local references remain resolvable. Cover pending → resume → terminal, duplicate delivery, cancellation, exception, restart and split requests. Do not classify a write approval as a read clarification. Use current-turn timings and status, with wall and active time measured separately.
* In `web/session.py` and `web/session_store.py`, coordinate trace insertion with the successful workspace revision update using a savepoint in the same transaction. Preserve session and approval failure behavior. Do not discard private input objects before the outcome of persistence is known. Handle digest conflicts and cap/eviction explicitly. Preserve traces on ordinary restore. Clear only on a successful owner-scoped reset/delete. Schedule bounded expiry cleanup. Test failed revision and different-owner access.
* Keep private capture opt-in, bounded and short-lived. Keep raw SQL, values, user text, secrets and result data out of general logs, browser timelines and exported examples. Use one allowlisted summary projection for API and run history. Bind the timeline to the displayed turn, including the latest failure or pending clarification. Prove with a success → failure UI test. Default tracing off in the source application.

## 4. Integrate IntentIR v4 in shadow after fixing semantic loss

The current source contains `bind_candidate`, `compare`, `seal_v4_contract` and `intent_mode`, but the review found no production reconciliation path invoking this pipeline. A flag in trace metadata is insufficient.

* Regression first. Bind two count requests differing only in `time_range` on the same date column, one for 2023 and one for 2024. The current comparator returned `agree`. Preserve half-open time ranges, role bindings, distinct populations, predicate scope, provenance, dependencies, requested slots, missing facts, unresolved fields, limit zero and positive offsets. Never silently drop unrepresentable constraints. Ensure semantic comparison distinguishes materially different requests and ignores only proven presentation differences.
* Wire a pure candidate evaluation into normal, handoff, clarification and repeated-choice paths. Ground facts using existing scoped evidence only. Preserve both reader identities and the full request through stage transitions. Keep `legacy` authoritative by default. In `shadow`, run v4 on immutable copies and emit a redacted decision diff with old/new action, changed fields, rule IDs and first divergent boundary. Require identical public results, provider calls and probe counts with shadow on/off. Mode 0 must retain planner-first routing without fabricated readers.
* Exercise Q1-style all-entity reports versus top-N per group, inactive ties versus boundary ties, case differences versus undocumented code mappings, missing year encodings and duplicate metric kinds. Repeat under reader exchange and renamed schemas. Do not promote an unreviewed comparator into enforcement. If enforcement is unavailable, make this explicit in configuration and diagnostics. Never advertise a no-op flag as active protection.

## 5. Fix the compiler before connecting it

`compile_grouped_threshold_select` currently reads `filters` and string order entries, while real `agent.schemas.Step.model_dump()` supplies `predicates` and structured order entries. The helper was not found in the production bridge call path.

Reproduce with this SQLite fixture and a real validated Step, without hand-constructing an alternate step format.

```sql
CREATE TABLE events(grp INTEGER, id INTEGER, flag TEXT);
INSERT INTO events VALUES (1,1,'yes'), (1,2,'no'), (2,3,'yes'), (2,4,'yes');
SELECT grp, COUNT(id) FROM events
WHERE flag = 'yes' GROUP BY grp HAVING COUNT(id) >= 2;
```

The expected result is `[(2, 2)]`. The standalone helper emitted SQL without WHERE and returned `[(1, 2), (2, 2)]`.

* Use the canonical Step model. Prove every predicate, grouping key, visible aggregate, HAVING operator and threshold, DISTINCT, ordered key, selection and offset survived compilation. Return unsupported for any unconsumed material obligation. Never silently discard filters or change the population.
* `prove_grouped_threshold` currently relies on GROUP BY, HAVING and key count. Treat that as shape evidence only. Compare actual key identities, population, aggregate inputs and threshold. Test wrong grouping with the same number of keys, wrong operator, wrong threshold, wrong distinctness and a missing filter. Keep all existing fanout, composite identity, contribution, cohort, guardian and SQLGlot checks.
* Only after passing these tests, integrate eligible shapes into `bridge_spec_to_plan` behind a reversible switch. Exercise a real scripted graph turn proving the compiler was invoked, returned exact rows, avoided the expected provider call and still passed all applicable validators. Default to the existing guarded path on unsupported shapes. For F5-style repair, use structured failed obligations from the verifier and one bounded retry. Never assume every correlated query is wrong.

## 6. Verification and delivery

Run focused tests first, then `.venv\Scripts\python.exe scripts\ci.py` without skip flags. Preserve the reported baseline of 1,416 tests and 27 subtests per flow, all 22 durable checks, classroom oracle, hygiene, frontend build and whitespace checks. Add graph-level legacy/shadow parity, trace off/summary/private and persistence/recovery tests. Include explicit negative controls that fail if the new feature is disconnected or its evaluator is skipped.

Deliver a short report with files changed, failing-before/passing-after evidence, exact commands, both flow totals, invoked production call sites, remaining unsupported shapes and rollback flags. Mark each item implemented, wired, tested or unverified with supporting evidence. Keep the live unseen-schema score, live PostgreSQL 16 parity, Docker build/startup and provider latency explicitly unverified until actually run. Provide separate commands and prerequisites for those later gates. No best-of retries or invented scores.

Stop broad refactoring and new UI work until the above correctness gates are met. If a phase cannot be completed, keep its risky path disabled, document the concrete blocker and continue independent fixes. Preserve SQLGlot, guardian, sandbox, HITL, durable approval identity, source isolation, both flow modes and the current landing page throughout.
