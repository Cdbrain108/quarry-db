# Quarry DB conversational router and relationship inspection

**Decision** — keep a single LangGraph ingress. Extend `intent_check` with an evidence-based router, give it a small authorized catalog, and let it select a typed inspection job when the question needs facts. Answer pure conversation in two nodes. Keep every data query on the guarded execution path.

This is a design for the [router brief](ASTRA_INTELLIGENT_ROUTER_PROMPT.md). The [offline arithmetic experiment](examples/check_join_multiplicity.py) exercises the proposed join calculation. Application wiring, production latency and live PostgreSQL behavior remain to be verified.

## 1. Which path should a turn take?

| Concern | Answer directly in FastAPI | Short path inside the existing graph |
|---|---|---|
| Latency | Saves graph invocation and checkpoint overhead. Still needs session and client delivery. | Two nodes for chat. Measure dispatch and persistence separately from model latency. |
| Memory | Requires a second way to update message history, selected source and references. | Reuses `prepare_turn`, existing run records and prior-turn resolution. |
| Interrupts and recovery | Risks treating clarification, revision or approval text as a fresh question. Needs its own replay and deduplication logic. | Existing Command, interrupt identity, claim, revision, checkpoint and response publication paths remain authoritative. |
| Cancellation and telemetry | Duplicates request clocks, cancellation registration and trace sealing. | Shares turn budget, cancellation, segment IDs, counters and owner controls. |

Keep session transport, uploads, health checks and existing pending-review controls in the web layer. Do not add a second chat endpoint. A model turn never gets to interpret an approval token. Process pending clarify/confirm through the existing resume path before any fresh classification.

```mermaid
flowchart TD
  S[New turn] --> I[intent_check + route]
  I -->|chat or saved answer| R[respond]
  I -->|needs a source| E[inspect_env + live binding]
  E -->|ambiguous| C[clarify]
  C -->|resume and rebind| E
  E -->|schema or keys only| R
  E -->|inspection needs rows| P[plan_inspection]
  P -->|bound read step| A[prepare_sandbox]
  P -->|unknown meaning| C
  E -->|simple read| B[existing deterministic planner]
  E -->|analysis or changes| L[existing flow-specific planning]
  B --> A
  L --> A
  A --> G[generate_sql or load compiled statement]
  G --> V[static_check + applicable review]
  V --> D[sandbox_run or read-only preview]
  D --> K[result checks and risk_gate]
  K -->|verified read| X[execute_real reuses preview]
  K -->|changes| H[existing approval and execution path]
  X --> R
  H --> R
```

Diagram omits existing failure, retry, subrequest and approval-revision edges. Preserve them. `plan_inspection` constructs a plan and never opens a connection. A conceptual turn requiring a sample takes the guarded read path. An explanation already supported by inspected metadata or the displayed result makes no additional data query.

### Six routes, one decision

| Route | Admission | Result |
|---|---|---|
| `conversation` | Greeting, identity, or explanation answerable from an authorized prior result. No new data operation. | Existing `not_db` or `conversation_qa` response. Quote only verified facts, distinguish a visible page from a full population. |
| `schema` | Table or column meaning, key descriptions, or an explanation supported by schema, glossary or a prior verified example. | Describe what the evidence establishes. A data type alone cannot establish a business meaning. |
| `inspection` | Relationship candidates, output size, overlap, missing keys, repetition, or an example tied to an explanation. | Metadata-only answer or a typed read job plus one grounded response. |
| `simple_read` | A fully bound supported count, sample, distinct list or ordered top-N. | Existing deterministic plan/bridge, with every requested filter, order, tie and limit preserved. |
| `analysis` | Remaining reads, including multistage or filtered metrics, arbitrary SQL semantics and unsupported relational shapes. | Existing analytical route, dual readers where flow 1 requires them, planner-first in flow 0. |
| `management` | Database changes, mutation, DDL, import or source management. | Existing action-specific authorization, sandbox, validation and approval path. Reject writes to a user tunnel. Keep non-mutating catalog listings on the schema path. |

Clarification, insufficient evidence, cancellation and timeout are outcomes, never additional intents. Represent explanation as a **presentation request** that may accompany any read. “Explain why, and show the group with the most” requires both an explanation and an exact ranked result. One word such as “why” cannot erase the rank. A union of values, a hypothetical join and a request to persist a merged table are different operations.

### Router interface and admission

Add frozen, extra-forbidden Pydantic models. Store JSON-compatible projections in `AgentState`. The classifier proposes action and references. Code resolves physical names, validates spans, computes confidence gates and seals execution scope. Example after binding, using opaque per-catalog IDs.

```json
{
  "version": "route/1",
  "route": "inspection",
  "presentation": "explain_and_show",
  "source": {"id": "d1", "origin": "active", "generation": "g7", "catalog_revision": 8},
  "prior_run_id": null,
  "relations": [{"role": "left", "id": "t4"}, {"role": "right", "id": "t9"}],
  "job": {
    "kind": "join_profile",
    "join_type": "left",
    "key_pairs": [["c8", "c11"], ["c9", "c12"]],
    "key_basis": "declared_fk",
    "equality": "sql_eq",
    "requested": ["result_rows", "unmatched_rows", "unmatched_keys", "multiplicity"],
    "precision": "exact"
  },
  "evidence_ids": ["fk2"],
  "unresolved": [],
  "decision": "admit",
  "rule_ids": ["scope.active_complete.v1", "edge.full_fk.v1"]
}
```

Use separate discriminated jobs for `join_candidates`, `join_profile`, `grain_example` and a narrow `schema_sample`. Use a null job for ordinary routes. The model may return only route, presentation, operation, referenced IDs, quoted evidence spans, explicit precision, remaining obligations and ambiguity. No raw SQL, expressions, flags, deadlines, source generations or authorization decisions from the classifier.

1. **Preserve scope and operations.** Resolve pending controls, quoted identifiers, prior references and explicit sources. Retain the original utterance and clause spans. First isolate mutations and independent operations using the existing splitter. A read-only fast path must consume every material clause. Do not split an explanation from its requested example. Route uncertain write/read mixtures to clarification or existing protected planning. Never silently perform only the read half.
2. **Use deterministic evidence first.** Reuse current narrow parsers for greetings, scoped identifiers, previous results, metadata and supported read shapes. A match proposes a job. Admit directly only on unique binding, complete coverage, allowed source, supported semantics and no conflicting intent. Treat database strings and user-provided labels as data. Never use a regex hit as authority to perform an operation.
3. **One fallback classification.** Replace the existing `IntentResult` call for eligible turns with one structured multilingual route proposal carrying clause links and source candidates. Reuse its boundary decision instead of paying for both `ReadBoundary` and the classifier. Keep the old calls on the untouched legacy path. Use the original user language, Unicode normalization for search, typo suggestions and prior referents. Preserve exact quoted names and literal case for binding. No per-language phrase lists or new domain branches.
4. **Validate independently.** High confidence means all references are grounded and one operation covers the whole request. Medium means the operation is known but a source, key, direction, output or referent is ambiguous. Ask one question about that difference. Low means no supported interpretation. Route clearly read-only complex work to analysis, otherwise ask or abstain. Ignore self-reported LLM probabilities for admission. A malformed or timed-out classification cannot authorize probes or writes.
5. **Follow-up memory.** Use the most recent compatible successful turn's `run_id`, source generation, role-specific keys, result-column lineage, predicates and whether the result is truncated. “Why does that repeat?” can refer to a duplicate label, a repeated key or two underlying values. Explain from the prior evidence when unique. If the distinction matters and is unresolved, ask which field. Recompute on a new data request. Never infer the current population from a preview. Invalidate bindings on source, scope, tunnel, definition or schema changes. Do not save an explanation as a new analytical result.

### Conversation acceptance examples

These are evaluation examples. Keep them out of production routing rules.

| User turn | Expected decision and answer behavior |
|---|---|
| “Why here we having different timestamp for each movie id?” | If the prior result already shows the same ID on different events and the schema confirms the event grain, explain that the time belongs to each event. Otherwise use an admitted witness check. Avoid a global GROUP BY unless the user asks for a population statistic. |
| “So this isn't the release date?” | If only a timestamp type is known, say “I can see that this field stores a time. The schema doesn't say what event it records, so I can't confirm a release date.” Use a reviewed definition if one exists. |
| “In dono ko left join karun toh kitni rows aayengi?” | Resolve both relations from the current authorized context, show the key pairing and return the measured LEFT count in the user's language. Ask which two relations if the reference is unclear. |
| “Wait, why does that repeat? Show me the one with the most.” | Resolve the prior result, rank by the intended metric and return one verified witness with the explanation. If both total rows and distinct values could be meant, ask which to rank. |
| “What do these have in common, and can I safely sum the amounts after joining?” | List compatible columns and declared paths. Determine the measure's contribution grain and the join's preservation of that grain. A small current fan-out or a matching sample cannot certify safe future sums. |

## 2. Select the database once and verify it once

The current intent fallback supplies database names. `inspect_env` can then inspect every available schema in auto-discovery. `discover_context` already splits camelCase and scores database-level coverage, but a no-match branch can choose the first database. Remove that fallback for the new path.

**Catalog before inference.** Build an authorized search index over schema metadata at import, source selection and catalog refresh. Restrict by backend, owner/session, `allowed_databases`, `selected_context` and selected tables before ranking or serializing. Never call the unfiltered `build_sqlite_catalog()` on behalf of a scoped request. A missing or invalid explicit selection must never widen to every table. Preserve distinct roles for self-joins.

* Index original identifiers, case-preserving exact forms, Unicode search forms, camelCase and snake_case parts, verified glossary aliases, types, PK tuples, declared FK pairs and uniqueness evidence. Maintain an inverted index by source. Never inject sample values, credentials, connection labels, unrestricted comments or row content into the router prompt.
* Pack at most three databases, four relevant tables per database and six relevant columns per table, with an initial 900-token catalog budget. Keep active and explicit candidates, whole composite keys and missing evidence markers. If a key cannot fit, include its opaque edge ID and bind locally. Omitted metadata is unknown. Use counts already cached in `CatalogMetadata` with `exact|estimated|unknown`, generation and as-of. SQLite statistics and MAX(rowid) are estimates. Never use them as exact facts. Avoid cold full-table counts in routing.
* Rank databases by **distinct requested bindings covered**, giving exact scoped identifiers priority over approved aliases, then token overlap. Resolve within a connected role graph when a join is required. Fuzzy similarity, additional tables repeating one token, row count and popularity can order suggestions only. Never switch solely on a score. Verify all selected IDs against the live authorized schema in `inspect_env`. A stale generation permits one bounded metadata refresh and local rebind, with no second classifier call.

| Situation | Policy |
|---|---|
| Explicit permitted source or checked scope | Lock it. Clarify conflicting explicit choices or missing references. Never search outside the allowed scope. |
| Follow-up on a prior run | Pin that run's source if still authorized and compatible. If the user changed source, ask whether to use the prior result or the new source. |
| Active source covers all required bindings | Stay there, including ties. With auto-discovery disabled, ask before moving elsewhere. |
| Active source lacks an essential field | With auto-discovery enabled, use another source for this turn only if it is the unique fully grounded candidate, live revalidation succeeds and the request is independent of the prior source. Name the source in the answer. Otherwise ask. |
| No active source, no match, tied candidates or incomplete catalog | Use a sole fully validated candidate when permitted. Otherwise offer a short scoped choice. No arbitrary first database. |
| Multiple databases explicitly required | Require explicit scope and an existing supported federated plan. Never infer federation from a generic join verb. No implicit SQLite/tunnel combination. |

Keep `target_db` distinct from the UI selection. `execute_real` currently promotes a read's target to `active_db`. Preserve the previous selection for a turn-only discovery and record the resolved source in history. Never substitute an application PostgreSQL connection after a tunnel disconnect. Use a fresh opaque tunnel generation on connect, scoped to owner and session, independent of the schema label. Retain `use_tunnel` and context propagation in bounded workers. Never serialize the connection object.

## 3. Three inspection tools

All tool arguments are bound catalog IDs. The application owns SQL construction, identifier quoting, limits and predicates. A tool returns metadata or a proposed read plan, never an executable string from the model. Begin with one authorized source per job.

### inspect_join_candidates(left, right)

Use inspected PK, FK and applicable unique-index tuples in both directions, preserving column pairing and role. Return `common_columns[{left,right,type_compatibility}]`, `edges[{pairs,basis,target_unique,nullable,direction,path}]`, `conflicts` and `schema_generation`. Use `db/relationships.py` for path enumeration. Prefer declared direct constraints, then reviewed relationships. Label same-name, compatible-type and overlap candidates as hypotheses. An FK may connect differently named columns. Several matching names are not automatically a composite key.

No row scan is needed to list candidates. A single compatible declared or reviewed edge, or a complete user-specified ON condition, may authorize profiling. Ask which role to use for multiple edges. For an inferred edge, show the candidate and ask for confirmation before claiming a result for the user's intended join. A user can request a hypothetical measurement on explicitly chosen columns. It does not establish business meaning or allow future additive analytics across that edge. Require an explicit Cartesian product request for CROSS. For self-joins require distinct roles. If a path needs an intermediate relation, display it as a path and use the existing analytical planner for a count across it.

### estimate_or_count_join(left, right, join_type, key_pairs)

Return `{status, precision, snapshot, join_type, pairs, key_basis, input_rows, matched_rows, result_rows, unmatched_rows, unmatched_nonnull_keys, null_key_rows, repeated_match_keys, many_many_keys, max_matches_per_row, fanout, lower_bound, upper_bound, reason}`. Every side-specific metric uses explicit left/right fields. Encode large counts as decimal strings at the JSON boundary. Null means unknown or inapplicable, never zero.

**Exact equijoin.** Support ordinary SQL equality on complete ordered key tuples when each side's grouping partitions match the comparison semantics. Check compatible types, case, collations and null rules. No concatenated key strings, casts guessed from samples, null-safe comparison, range predicates or arbitrary ON expressions in this compiler. Route other semantics through a fully validated direct count or analytical plan. Confirm both relations and any required filters before compiling. Initially decline filtered jobs unless their scope is fully bound and independently checked.

Use one statement on one snapshot. Group each input by its own key tuple and count rows per tuple. Return two tagged totals and a compressed histogram of **matching key frequencies**. The experiment contains executable SQL. In production construct SQLGlot nodes from the scoped catalog. Ensure generated aliases cannot collide with physical objects.

| Tag | a | b | c |
|---|---|---|---|
| 0 | Total left rows L | Distinct non-null left keys KL | Left rows with any null key component |
| 1 | Total right rows R | Distinct non-null right keys KR | Right rows with any null key component |
| 2 | Rows a on the left per matched key | Rows b on the right per matched key | Number c of distinct shared keys having these two frequencies |

For tag 2 rows use exact integer arithmetic in the reducer. Empty sums are zero.

```text
shared = sum(c)
ML = sum(a*c)                  MR = sum(b*c)
UL = L - ML                    UR = R - MR
I  = sum(a*b*c)

INNER = I        LEFT = I + UL        RIGHT = I + UR
FULL  = I + UL + UR                   CROSS = L * R

unmatched distinct non-null keys = (KL - shared, KR - shared)
left rows repeated by right matches = sum(a*c where b > 1)
right rows repeated by left matches = sum(b*c where a > 1)
many-to-many key count = sum(c where a > 1 and b > 1)
```

UL and UR count **rows** including incomplete keys. Report null-key rows separately. Do not collapse all nulls into an unmatched distinct key. For CROSS, execute only two input counts in one statement and multiply. Key diagnostics are inapplicable. Matched-key definitions stay the same across LEFT and RIGHT joins.

Show fan-out as matches per matched input row, `I/ML` and `I/MR`, undefined when the denominator is zero. Also report the number of affected rows and peak matches, `max(b)` and `max(a)`, because an average can conceal a skewed key. Keep a separate output/left ratio for a LEFT join when useful. Never use output size alone to certify uniqueness. Keep full-precision counts and label any rounded ratio.

**Admission and fallback.** Validate exactly one tag 0 and one tag 1, unique frequency pairs, positive integral histogram fields, valid totals, nonnegative deltas and `I ≤ L × R`. Reject truncation, numeric overflow, inconsistent counts or source-generation mismatch. Choose an internal row budget below the backend cap, initially 128 total summary rows plus one overflow sentinel. The limit caps transport, **not** scan cost. A relation with many distinct keys can still be expensive. Use existing read admission, statement timeout, cancellation and remaining turn budget. No synchronous mirror builds, unrestricted fallback scans or giant materialized joins. High diversity can favor a guarded direct COUNT for a single join shape when supported, with separate diagnostics unavailable. Only retry if budget and engine admission allow it.

**Bounds.** When allowed, use exact snapshot-aligned L and R for conservative ordinary equality-join bounds. INNER is in [0, LR], LEFT in [L, L × max(1,R)], RIGHT in [R, R × max(1,L)], FULL in [max(L,R), LR + L + R]. These are deliberately loose. A proven unique right key under the exact comparison yields LEFT = L. The reverse holds for RIGHT. If an exact count was requested and cannot finish, say so. Report a bound only when useful and explicitly labeled. If reliable inputs are missing, return unavailable. No extrapolating a sample into a cardinality, inferring no unmatched rows from a declared FK alone, or labeling an estimate exact.

### sample_entity_grain(table, key_cols, value_col, mode)

* `example` — reuse a verified prior witness when available. Otherwise inspect an admitted bounded projection of key and value for up to 128 rows. Return up to two distinct non-null values actually observed for the same complete non-null key. A positive witness proves existence. A miss means no example was seen in that sample. Do not infer global uniqueness. Prefer a selective lookup for an already identified key.
* `most_distinct` — require an exact grouped computation over the requested population. Group by the complete key and order by COUNT(DISTINCT value) descending. Preserve requested ties. For “one example with the most”, break ties by the complete key and disclose that one co-winner is shown. If the question means most rows rather than most distinct values, bind the correct metric or ask. For a repeated-value witness require more than one distinct value. Return the winning key, distinct count and actual MIN/MAX values where orderable and semantically appropriate, in one statement. A bounded scan cannot establish the maximum.
* Explain the observed row grain using metadata and evidence. A repeated identifier may identify the object while another field varies per recorded event. Only call a field a release date, creation time or other business event if documented. Preserve original units and timezone when interpreting timestamps. Distinguish repeated rows from distinct values and from join multiplication.

### Rendering contract

Produce one `InspectionResult` containing `status, requested_metrics, facts[], source_id, generation, engine, precision, coverage, guard_ref, snapshot_rows, limitations`. Each fact has `id, kind, value, unit, scope, evidence_ref`. A value requires a validated metadata record, authorized prior result, verified query cell or a registered deterministic calculation with referenced operands. Keep identifiers, units and key pairings in the same evidence graph.

Use deterministic language templates by default. Optional model output is a constrained selection of sentence types, fact IDs and language. Resolve references in code and reject unsupported claims, causal conclusions, comparisons or arbitrary literal values. Fall back to the deterministic renderer on validation failure. This is stricter than checking whether a digit occurred somewhere in the prompt. No SQL execution, sample fetching or free-text fact generation inside the new response renderer. Keep raw frequency tables out of chat and long-term memory.

**Example verified on both local engines.** The synthetic left keys were `[1,1,2,NULL]` and right keys were `[1,1,1,3,NULL]`. The direct join sizes were 6 inner, 8 left, 8 right, 10 full and 20 cross. A response to a LEFT JOIN question would be

> The left join returns **8 rows**. One shared key appears twice on the left and three times on the right, so it produces 6 matches. The other 2 left rows stay in the result without a match. One of those rows has a missing key.

This answer needs only the histogram. Naming a particular key would require a verified key witness. Prefer a short snapshot table when users ask to compare join types.

## 4. Execution and change map

**Do not add a SQL shortcut inside a chat handler.** The current `respond.schema_explanation` can run sample reads and `SELECT DISTINCT ... LIMIT 8`. Its general explanation may consult up to twelve tables. On the new route, move all such data work into declared jobs. Keep existing trusted catalog access restricted to its current scoped metadata APIs. Any newly requested data measurement, including a fresh row count, must enter the same read controls.

| File | Smallest useful change |
|---|---|
| `config.py`, `agent/state.py` | Add router policy, `route_decision`, `source_binding`, `inspection_job`, `inspection_result`, `route_policy_version`, scoped prior reference and per-turn attempt budget. Default all new fields for old persisted states. Pin policy and reset part-local fields on advance. |
| `web/session.py`, `web/session_store.py` | Keep `prepare_turn`, `Command`, worker locks, CAS receipt, checkpoint retirement and trace sealing. Add public summary fields through `build_run_record` and preserve `last_successful_run`. On resume recheck authorization and generations. Sessions for unsaved chat cannot acquire new persistence through router caches or traces. |
| `agent/front_door.py` (new), `agent/nodes/intent.py`, `agent/schemas.py` | Implement `propose_route`, `validate_proposal` and `bind_route`. Call within `intent_check`, before conceptual or greeting short-circuits can swallow another clause. Use only existing LLM transport and one typed fallback. Keep existing `intent` and `db_action` compatibility. Convert code-specific matching in the new path to schema-bound capabilities. |
| `db/discovery.py`, `db/inspector.py`, `agent/nodes/inspect_env.py` | Add `catalog_slice` and `select_source` with coverage, unresolved terms and reason IDs. Keep scoped metadata generation and confidence. Rebind after live lookup. Skip the existing all-database discovery loop for a locked target. Leave `inspect_postgres` confined to its connected scope. |
| `agent/graph.py`, `agent/routing.py`, `agent/nodes/clarify.py` | Register `plan_inspection` and its conditional edges. In `after_inspect`, preserve failures and ambiguity first, then route jobs before the generic schema return. For a clarified key or scope, clear stale plan and reground before compiling. Preserve `advance_subrequest` behavior. No new branch from approval directly into a probe. |
| `agent/nodes/plan_inspection.py`, `db/join_probes.py` (new) | Bind complete roles and supported capabilities. Produce a single read-only Step with no actions and a frozen probe contract. Compile the statement locally for the selected dialect. Use `verified_read_sql` solely as existing transport. Store the job outside model-writable fields. Decline unsupported plans. Never dispatch SQL here. |
| `agent/nodes/static_check.py`, `agent/verification/inspection.py` (new) | Keep existing statement, scope, evidence, contract and safety checks. Independently verify job-specific AST lineage, input tables, equality pairs, filters, NULL handling, aggregation, tag arms, histogram completeness and final output. Use the inspection contract for internal columns and separately prove the delivered metric. Reject unrecognized nodes. If a generic verifier rejects a valid shape, add a narrow positive proof with negative mutations before enabling it. No blanket exemptions. |
| `agent/nodes/prepare_sandbox.py`, `sandbox_run.py`, `review_result.py`, `risk_gate.py`, `execute_real.py` | Retain existing backend validation, read-only preview, applicable reviews, risk gate and single execution. Verify probe rows before publication in **both flows**, even where flow 0 skips the general result critic. Reduce to typed facts in memory. Preserve actual engine and SQL lineage. Exclude internal probe SQL from example memory and prior analytical bindings. Prevent automatic LLM regeneration of a failed deterministic probe. |
| `safety/guardians.py`, `db/olap_cache.py`, `db/backends/*` | Require existing AST and read-only validation plus preflight cost, isolation and provenance checks before executing. Keep the post-preview guardian report and risk gate. The existing volume check concerns changed rows and cannot bound scan cost. Validate translated SQL and use only a fresh eligible mirror, or an admitted source read. Preserve cancellation and statement timeouts. No new driver or tunnel. |
| `agent/nodes/respond.py`, `agent/inspection_answer.py` (new) | Choose a schema, inspection or ordinary result renderer in `_render_single_subrequest`. Deliver one response with a compact verified table when requested. Only user-facing facts belong in the public result. |
| `agent/telemetry.py`, `agent/decision_trace.py`, `evals/decision_replay.py` | Emit route proposal, selected source, coverage, admission, proof and response fact references with stable reason IDs. Register real replay evaluators for the new deterministic boundaries. Replay from captured inputs without opening a database, calling a provider or replaying an approval. Distinguish summary-only records from complete fixtures. |

**Safety invariants.** Read AST checks must pass before a preview. Every probe must satisfy the four existing guardian responsibilities. Trace a real guard outcome for each executed statement. A post-hoc report cannot substitute for preflight. Execute nothing on cancellation, stale selection, disconnected tunnel, unapproved write, unsupported dialect or lost isolation. Mutations stay on their existing sandbox, approval identity, backup and transactional execution path. A conversational explanation of a hypothetical change never authorizes it.

Keep Google-only saving enforced server-side on shared save/history paths. In `web/identity.py` the provider rejection currently requires a truthy provider. Add a missing-provider negative control and require explicit verified Google identity for shared Google-only history. Keep local/guest behavior distinct. A frontend display check or a caller-provided owner label is insufficient to grant saved history access. No caching raw prior results across owners.

## 5. Latency and call budget

Measure from accepted HTTP submission to a published usable answer, including queueing, catalog, checkpointing, provider attempts, verification and serialization. Report warm/cold and language cohorts separately plus the full distribution. The following are engineering budgets and require measurement.

| Route | Actual outbound requests | Illustrative p50 allocation | Target |
|---|---|---|---|
| Chat, schema, candidate keys | 0–1 | 200 ms dispatch/catalog + 1,250 ms optional classification **or** phrasing + 300 ms delivery | <2 s |
| Join size or grain explanation | 1–2, zero if already bound | 250 ms catalog + 1,300 ms classification + 2,500 ms admitted execution + 650 ms checks and delivery | <5 s |
| Routine data read | 2–3, fewer on fully deterministic paths | 350 ms ingress + 1,300 ms classification + 2,600 ms parallel reader stage + 2,500 ms execution + 850 ms verification and delivery | <8 s |

* Use the existing deterministic renderer after a classifier call. For a hybrid second call, spend only actual measured slack on optional phrasing. Slow providers cannot guarantee a two-second conversational median. At least half of routine short turns need a genuinely local or sufficiently quick path. Avoid competing classifier and narration calls.
* For routine reads use classifier + two parallel readers + deterministic bridge/compiler, or deterministic routing + two readers + one generator. Do not eliminate mandatory independent review. Complex or unresolved work may exceed the call target. Count those turns and explain the overage. No silent fallback from two required readers to one.
* Enforce reservations at the actual provider dispatch point in `agent/llm.py`. Count every hedge, retry, failover, boundary classification, planning, review and narration call across all parts. A cache hit is zero requests. Preserve existing circuit controls. Prefer zero retries for optional LLM work.
* Keep the configured turn deadline, initially 25 s. Proposed fast-path ceilings are 250 ms for a catalog hit and 3 s for a standard probe, with at least 750 ms reserved for publication. Derive child deadlines from the remaining monotonic clock. A timeout yields only verified partial information. Never quietly turn an exact maximum into an example. Offer a separately requested deeper analysis for an expensive exact query. Cap concurrent probes per owner and globally using existing bounded I/O. Propagate cancellation through the worker to the backend operation.

## 6. Verification and phased release

### Completed design experiment

Run from the source checkout with `.venv/Scripts/python.exe -B -m docs.examples.check_join_multiplicity`. It creates only in-memory synthetic databases. The fixed seed covers 32 fixtures with generated identifiers, one to three key components, partial NULLs, empty inputs, unmatched keys, duplicate and skewed keys. It compares the compressed computation to each engine's direct COUNT over all five join types and separately compares unmatched/multiplicity metrics to a Python row-membership oracle.

| Local check | Observed |
|---|---|
| SQLite 3.49.1 join counts and diagnostic vectors | 160/160 counts, 32/32 vectors |
| DuckDB 2.0.1 join counts and diagnostic vectors | 160/160 counts, 32/32 vectors |
| Quarry SQLite and PostgreSQL SQLGlot policy checks | 32/32 accepted per dialect on the proposed histogram SQL |
| Existing discovery, conceptual QA, tunnel and auth tests | 14 passed in each flow, one live embedded-server test excluded per run |

This tests integer equijoin arithmetic and existing guard parsing on synthetic inputs. It does not validate the proposed graph, live PostgreSQL, DuckDB mirror translation, all safety layers, free-tier performance or end-to-end attainment.

### Required tests for implementation

| Suite | Assertions |
|---|---|
| `tests/test_front_door.py` | Scripted full turns in both flows. Same schema and meaning under English, informal phrasing, typos, Hinglish, Devanagari and pronouns. One-word contrast pairs for example versus maximum, repeat versus duplicate, hypothetical join versus saved table, chat versus pending approval. Validate every clause and call count. |
| `tests/test_source_binding.py` | Randomize catalog order, names and distractor counts. Include a source with many token hits and a second covering the essential field. Assert active-source tie policy, required switch evidence, no arbitrary fallback, scoped-table restrictions, denied sources, stale schema, same-name reconnect and true federation. Inspect classifier payloads for unauthorized IDs or sample values. |
| `tests/test_join_probes.py` | Reuse the arithmetic oracle with fresh seeds and differently named keys per side. Add composite FK permutations, null-only groups, self roles, two FK choices, unequal collations, duplicate labels, many-to-many, views, strings, unusual identifiers, numeric limits and output truncation. Compare every accepted shape to direct SQL. Unsupported shapes must decline cleanly. |
| `tests/test_inspection_safety.py` | Mutate one key component, join predicate, frequency alias, scope, filter, limit, source or output field. Require rejection before execution. Exercise read-only tunnels, write-like identifiers, untrusted sample text, timeouts, cancellation, missing guardian results, stale mirrors and unsupported cross-source reads. Verify a read executes once. Preserve durable rejection, approval, resume and backup tests. |
| `tests/test_inspection_dialogue.py` | Real FastAPI submission through published response with scripted models, owner-scoped history, clarification/resume and full graph traces. Verify every number and fact reference. Require an exact global winner when requested. An empty sample cannot justify a universal negative. No new SQL on an authorized prior-result explanation. |
| `evals/router_matrix.py` | Sealed unseen-schema questions through the API. Freeze fixture, DDL, data, prompts and references independently. Verify selected source and each result grid's actual engine. Count submitted turns separately from failed setup. Report confusion matrix, omitted operations, wrong source, spurious clarifications, completion, unsupported claims, p50/p95 and actual attempts. Keep provider failures in the denominator. |

Use 12 independent held-out schema families with new populations and identifiers. Include a star, a bridge, sibling facts, ambiguous paths, role-playing dimensions and disconnected tables. For each family use ten answerable turns and at least four separate ambiguity/safety controls. Pair cases across flows and engines. Run an isolated live read-only PostgreSQL lane with disposable fixtures and confirmed tunnel context. Maintain distinct scoreboards for scripted responses, live providers and pure SQL parity. A wrong engine, missing submission, incomplete result or stale fixture invalidates the affected claim.

### Promotion sequence

1. **Observe.** `QUARRY_FRONT_DOOR=off|shadow|on`, default off. Add a separate allowlist `QUARRY_INSPECTION_CAPS=metadata,example,join_profile,grain_max`, initially empty. In shadow compare deterministic routing on identical inputs only. Evaluate a new classifier on sealed offline or explicitly budgeted trials. No extra live calls or probes in shadow.
2. **Admit metadata.** Enable existing chat and schema-only responses, source pinning and candidate discovery first. Verify no lost operations. Then add bounded examples with grounded rendering. Keep the same session and approval lifecycle.
3. **Admit measured inspections.** Enable join profiles per proven dialect, then ranked grain examples. Run the full `scripts/ci.py` gate with no skips. Include both flow modes, durable reviews, classroom, hygiene, frontend build and diff checks. Gate new capabilities independently of `QUARRY_NEW_FLOW`, IntentIR enforcement and other compiler switches.
4. **Expand only with evidence.** Require exact parity for every accepted join profile, zero observed silent errors, unauthorized source use, fabricated facts or approval regressions, and at least 9/10 exact with at most one spurious clarification per answerable block. Require the stated route medians and report call-budget misses. Preserve the prior baseline for ordinary analytical work. An abstain-everywhere router cannot pass.
5. **Rollback.** Disable the offending capability immediately on a wrong answer, wrong source, missing safety check, ownership leak or false claim of exactness. Return new turns to the existing router on a broader regression. Revalidate in-flight work, expire unsafe plans and preserve pending approvals under their original identities. Never reinterpret a pending confirmation as a fresh turn. Save a minimized synthetic failing case before re-enabling.

**First merge recommendation** — ship the route schema, scoped catalog, source selection tests and passive trace comparison together. These address wrong-source and lost-clause failures without opening a new SQL path. Follow with the guarded inspection compiler and the complete evaluation matrix.
