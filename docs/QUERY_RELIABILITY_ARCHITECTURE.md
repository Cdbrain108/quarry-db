# Quarry query reliability architecture

**Design decision.** Keep the existing LangGraph. Make the meaning of a request checkable at three boundaries: the request becomes a plan, the plan becomes SQL, and execution becomes a user-visible answer. Each boundary can fail independently. A correct SQL translation of the wrong plan still gives the wrong answer.

**Current evidence.** The earlier backend run recorded 363 passing tests. The exact MovieLens clarification passed on a small fixture. The earlier 32M-rating API run timed out. The working tree now contains a count-before-title-lookup query. Real-data verification of that revision and a live-model accuracy baseline are open. This document is a design and test plan.

## System map

The diagram shows the principal data flow. The actual conditional routes, retries, revisions and transitions between subrequests live in `agent/graph.py` and `agent/routing.py`.

```mermaid
flowchart TD
    UI[React workspace or CLI] --> S[Session and turn state]
    S --> I[Resolve intent and conversation references]
    I --> D[Inspect permitted databases and schema]
    D --> P[Build plan with entity, metric and evidence]
    P -->|Meaning or scope unresolved| Q[Ask a focused clarification]
    Q -->|Resume the same turn| D
    P -->|Ready| G[Prepare execution and generate SQL]
    G --> V[Verify SQL against schema, plan and policy]
    V -->|Repairable mismatch within budget| G
    V -->|Accepted| E[Execute read or preview write]
    E --> R[Evaluate evidence, effects and risk]
    R -->|Approval required| A[Show preview and await decision]
    A -->|Approved and still current| W[Apply verified operation]
    R -->|Permitted operation| W
    W --> O[Render rows, effects and outcome]
    I -->|Local metadata or terminal response| O
```

## What exists and what each boundary must prove

| Boundary | Existing implementation | Acceptance check |
|---|---|---|
| Input and session | React workspace, FastAPI in `web/api.py`, background turn execution and in-memory graph checkpoints in `web/session.py`, CLI in `agent/cli.py` | The turn uses the intended workspace, selected databases and pending interrupt. Exercise duplicate submit, two tabs, cancel and expired session. A restart should produce a clear session outcome. Durable resume would require persisted session state as well as checkpoints. |
| Intent and conversation | `agent/nodes/intent.py`, `agent/evidence.py`, `agent/definitions.py`, prior runs and confirmed definitions in `agent/state.py` | “2” selects the option actually displayed. “Now just the top three” inherits the prior metric. An explicit new database resets incompatible references. Keep multiple measures together when they share filters and grouping. |
| Discovery and relationships | `agent/nodes/inspect_env.py`, `db/inspector.py`, `db/discovery.py`, `db/relationships.py` | Resolve names within permitted scope. Distinguish a database name from a table name. Include both the result entity and the table supplying its metric. Record how a join was established. Check key uniqueness on the entity side and whether multiple paths would change the answer. |
| Meaning and planning | Typed `PlanResult` and `Step` in `agent/schemas.py`, planner, metric definitions and `agent/rankings.py` | Each explicit requirement survives into the plan. Capture output grain (what one row represents), metric and denominator, filters, grouping, order, limit and relevant tie policy. For “top movies,” count and average imply different winners. Clarify before choosing one. |
| SQL generation and review | `agent/nodes/generate_sql.py`, `agent/nodes/static_check.py`, `agent/sql_constraints.py` and `safety/guardians.py` | Resolve aliases and subquery columns back to source columns. Verify that the chosen metric drives ranking and that each aggregate belongs to the displayed entity. Check filters, distinctness, grouping, ordering and requested limits. Exercise valid equivalent SQL and plausible wrong SQL. |
| Read execution | `agent/nodes/sandbox_run.py`, `db/sandbox.py`, SQLite/Postgres adapters, DuckDB cache and federated path | Correct rows on each enabled engine. Compare against source data after changes. Measure first run and repeat run separately. Enforce the remaining active-time budget across discovery, execution and repair. |
| Writes and approvals | Sandbox preview, risk gate, confirmation, `agent/nodes/execute_real.py` and `db/executor.py` | For each backend's supported operations, test preview scope, cancellation, stale approval, duplicate approval and rollback using disposable data. Verify before/after contents and backup recovery where supported. |
| Answer and diagnostics | `agent/nodes/respond.py`, telemetry, per-subrequest outcomes, API and conversation UI | Result grid, explanation and terminal status agree. Distinguish zero matches, truncated results, insufficient evidence, timeout, cancellation and partial completion. A retry must preserve the user’s confirmed meaning. |

## The highest-priority design change

Strengthen **request-to-plan validation** alongside existing SQL checks. The current typed plan represents many requirements, but several fields are optional. An empty filter list can mean either “the user requested all rows” or “the planner missed a restriction.” A downstream checker comparing SQL with that plan alone cannot tell which happened.

1. Reuse `original_request`, confirmed definitions, `requested_entity`, `Step` and the evidence ledger. For meaningful requirements, retain their origin (user wording, clarification, prior turn or documented default). Make missing evidence visible at planning time. Extend existing types only for semantics that cannot currently be represented.
2. Validate explicit constraints before SQL generation. For “top two movies by number of ratings,” require one row per movie, a count on related rating rows, descending count and a limit of two. For “include unrated movies,” require the plan to preserve entities with zero matches. Add distinct fixtures that make each omission change the expected rows.
3. Resolve ambiguity by consequence. If two supported interpretations change the result, ask the smallest question that distinguishes them. If the user already selected a metric, carry it through retries. If the dataset lacks the requested fact, name the missing fact. Only offer a proxy when its different meaning is made explicit.
4. Render the chosen measure and scope beside the rows when they affect interpretation. Surface “most frequently rated,” the applied limit and any truncation. This lets the user inspect the decision that produced the result.

## Failure cases to keep in the evaluation set

| User request or condition | Fixture that exposes the mistake | Passing behavior |
|---|---|---|
| “Show the top movies” → “2” | Most-rated movie differs from highest-average movie. Two films share a title. | Preserve the displayed choice, group by movie identity, return titles with correct counts. |
| “Which book spent the most days on loan?” | Several loans on one book outweigh the single longest loan. | Rank books by summed days. Show the winning book. |
| “Total and average shipment weight by depot” | Depots have different totals and averages. | One row per depot with both measures in the same result. |
| “Top two customers by sales last month” | One sale exactly on each month boundary. Several orders have multiple line items. | Use defined calendar boundaries and business timezone. Prevent join multiplication. Clarify the sales measure if unresolved. |
| “Show every movie, including those nobody rated” | One film has no ratings and another has two. | Preserve both films. If returning counts, the first film has zero. |
| “Same thing, but for the other store” | Two candidate stores and a prior metric. | Retain the metric and ask which store if context cannot resolve it. |
| Database or model unavailable | Provider failure during planning, missing column, expired session and cancellation tested separately. | Report the actual failure. Never label unrelated metadata as the answer. |
| “Delete these two rows” → approve or cancel | Data changes after preview, or the client resends its approval. | A cancelled or stale request causes no change. An accepted operation has the expected effect exactly once. |

Include empty tables, NULLs, ties at the cutoff, duplicate display names, multiple plausible joins and contradictory corrections. For comparisons across engines, specify ordering, NULL handling, date interpretation and numeric tolerance in the expected answer. Grade ambiguous cases on the content of the clarification.

## Implementation sequence and release checks

The [cross-chat handoff and outstanding checklist](QUERY_RELIABILITY_HANDOFF.md#remaining-work-from-the-earlier-reviews) records the latest local verification, the Windows test blocker, and the remaining live-provider, OLAP, staging, UI and commit checks. Start with its MovieLens reproduction.

| Order | Work | Exit evidence |
|---|---|---|
| 1. Establish the baseline | Follow the [MovieLens API handoff](QUERY_RELIABILITY_HANDOFF.md) on the current checkout. Run its focused regressions, then the seven existing synthetic dispatch cases through the configured live provider. | Ten real MovieLens rows match independent read-only SQLite in order within the configured deadline. Save per-case outcomes, provider/model route and timings. Mark unavailable runs explicitly. |
| 2. Close semantic gaps | Add the counterexamples above to fixtures with known answers. Identify the earliest incorrect boundary in each trace. Fix that boundary and run its neighboring integration tests. | The previous failure passes through the normal API entry point. A changed metric, filter or join still produces a detectable difference. |
| 3. Verify engines and lifecycle | Run matched fixtures on available backends, including cache refresh and federated qualification. Exercise read, write, approval and interruption through the UI/API. Use disposable databases for mutations. | Record supported combinations, skipped environments, correct effects and failure behavior. Measure cold and warm execution on realistic data. |
| 4. Decide whether to change models | Freeze the fixtures, held-out wording, schema, prompts, tool budgets and evaluator. Replay failures first with a known-good scripted plan, then compare live providers with repeated trials under the same settings. | If the correct plan still fails, fix Quarry. If only the live plans fail, compare model accuracy, latency and request cost on those cases. Select a model using measured results. |

**Proposed release criteria.** Require all fixed regressions to pass, zero incorrect answers marked successful in the release set, and zero unintended mutations in the write suite. Separately report correct answers over all answerable questions and correct clarifications over all ambiguous questions. A system that declines every query can have zero wrong successes and still be unusable. Establish a minimum completion rate and latency target from the baseline and intended workloads before choosing a release model.

Record coverage by question family and engine, the number of independent questions and trials, deadline failures, and active-time latency by stage. Keep a held-out set separate from development examples. When a failure recurs, save the request, relevant schema, expected result, first divergent stage and a minimal reproducible fixture. Passing this suite demonstrates reliability for the measured workloads. New schemas, business definitions and question families require additional evidence.
