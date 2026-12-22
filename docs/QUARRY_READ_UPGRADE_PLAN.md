# Quarry DB read correctness review and implementation plan

16 December 2026 · Working files on `v26-merge`, HEAD `82f5363` plus staged, unstaged and untracked changes · Design review only

## Decision

**Close the false-acceptance path for wrapped joins first.** Then enforce a single semantic contract across all read paths before expanding SQL generation. A retry can be useful for a different physical strategy, as T4 illustrates. It cannot repair a lost request or supply a missing proof of uniqueness.

### Findings in order of risk

| Risk | Finding and evidence | Confidence and first action |
|---|---|---|
| Critical | An ordinary CTE can hide fanout from `verify_sql_evidence`. In a controlled example the weighted answer **4** passed, although each distinct sample should count once and the answer is **5**. [Reproducer](#reproducible-fanout-check) | Reproduced at the verifier boundary on a synthetic plan. Block unproved contributions through derived sources. This does not establish that the full live pipeline published this result. |
| Critical | A plan changing both entity and positive limit produced **zero contract errors**. `bind_read_contract` omits metrics and filters. Its validator checks selected fields and skips entire classes of plans. [intent_ir.py](../agent/intent_ir.py#L346) | Reproduced at the contract boundary. Freeze a stage contract independent of planner output and check it again against SQL. |
| High | Year and decade variants compared equal in `equivalent_ir`. A separate probe with a year-based Step and an explicit decade comparison passed raw year grouping through SQL evidence. [signature](../agent/intent_ir.py#L298) · [bucket check](../agent/sql_constraints.py#L3326) | Reproduced independently. Require a proven grouping expression in both decisions. |
| High | An arbitrary nonempty `source_run_id` passed the planner's dependency helper. A checked SQLite plan can also be rejected solely for having multiple results. [planner.py](../agent/nodes/planner.py#L933) · [requirement gate](../agent/nodes/planner.py#L1697) | Helper probe and source. Resolve typed dependency edges before the plan becomes executable. |
| High | The preview critic treated two distinct pairs with the same first component as duplicates under `per_entity`. [review_result.py](../agent/nodes/review_result.py#L328) | Reproduced. Carry the complete result key through planning, SQL and preview. |
| High | Both supplied M10 notes classify as subjective. The final decision additionally depends on computable options and reader differences. [reconcile.py](../agent/nodes/reconcile.py#L2201) | Reproduced with the supplied strings and controlled reader pairs. Validate required facts separately from ambiguous choices. |

**Evidence boundary.** The supplied post-edit complex run was 4/5. The earlier industrial run was 7/12 with one partial, and the multi-question run was 1/10. These are different suites on different revisions. No treatment effect follows from comparing them. I did not find matching raw turn traces in the evaluation artifacts searched. The cases below map reported symptoms to current code and give falsifiable tests. Exact reader outputs, source constraints, retries, and the first divergence of each historical turn remain unverified. No live scoring, provider calls or changes to the frozen candidate were part of this review.

The [structured audit](QUARRY_READ_AUDIT.json) records the six reproducible checks. Confidence applies only to the observed behavior of the tested functions. It does not estimate the probability that a particular live incident followed that path.

## Where meaning is lost

1. **Interpretation.** The readers emit flat [TaskSpec](../agent/spec_schemas.py#L104) objects. [Reconciliation](../agent/nodes/reconcile.py#L1103) uses `diff_specs`, normalizers and rescue rules. The full IR comparator is not the governing reader gate. [The bridge](../agent/spec_bridge.py#L794) constructs an IntentIR for a narrower ranking path. Merely extending the IR leaves other routes unchanged.
2. **Planning.** [Reconcile](../agent/nodes/reconcile.py#L2863) binds a summary. [Clarify](../agent/nodes/clarify.py#L92) can select a candidate and bridge directly without rebinding it, or clear the spec while leaving the old summary untouched. [Planner](../agent/nodes/planner.py#L1726) checks a model result, updates `requested_entity` from the gate and eventually returns normalized, renumbered steps. The [alignment gate](../agent/evidence.py#L897) permits connected targets with a rationale. Connectivity alone cannot prove which role the user requested.
3. **SQL and repair.** [Generation](../agent/nodes/generate_sql.py#L255) supplies prior SQL, error and step context. [Evidence](../agent/evidence.py#L1169) prefers the step target and checks reachable sources. A correctly bound target **does** reject a completely unrelated result in a direct probe. Neither source membership nor a fluent explanation proves the returned key plays the right role. [Static check](../agent/nodes/static_check.py#L29) permits three attempts in the ordinary failure sequence, including the initial draft. A claimed branch repair has [separate restrictions](../agent/nodes/static_check.py#L137). The critic can rewind after sandbox success. Do not equate three attempts with three additional calls or one universal turn limit.
4. **Execution.** [Sandbox](../agent/nodes/sandbox_run.py#L46) already captures stage bindings. [Role extraction](../agent/evidence.py#L494) uses one grid, label heuristics and up to five example rows. [Constraint checks](../agent/sql_constraints.py#L6267) pool numeric IDs from several roles. These are useful hints but cannot establish exact producer identity or full-set membership. [Routing](../agent/routing.py#L199) can skip result review after a critic retry. Mandatory correctness checks must execute even when additional model calls are exhausted.

### Case-by-case diagnosis and acceptance oracle

| Case | Likely break or confirmed gate | Required outcome |
|---|---|---|
| T1 | The reported `partial_success` deserves a trace check before attributing the run to a retry. The quoted question yields **one** part in [split_subrequests](../agent/evidence.py#L219). The [response merge](../agent/nodes/respond.py#L521) produces that status for multiple subrequests with some completed output. Check raw input, wrapper, session reuse and per-part SQL. | For the supplied semantics count distinct qualifying items per locked subject, apply ≥10 to that same population, then rank descending and take five under the bound tie policy. Assert the subject at every transition. A rejected draft is not an executed wrong answer. |
| M8 | A clarification can replace the entire spec or reopen interpretation. A new subject may be valid only in the consumer. | Preserve producer role, probability definition and ≥30 eligibility. Bind its key into the top-five consumer. Reject an unrelated producer even if connected. |
| H6 | Parent AVG across a bridge depends on pair uniqueness, actual join predicates and nullable qualification. The [existing test](../tests/test_hitl_and_multihop_fixes.py#L993) already accepts one defensible shape. | Each rated item contributes once per subject. Count and average the non-null cohort, apply ≥10 before ordering. Nine rated plus one null fails. |
| M1 | [Branch diagnosis](../agent/sql_constraints.py#L3644) can yield `unknown_path` for a relationship requiring deduplication. The winning entity and detail list may have been combined as independent facts. | Select winner at its requested metric grain, then semijoin eligible items using its key. Repeated relationship detail must not duplicate the five items. |
| M5 | Same contribution issue as H6 plus a second ordering scope. | Keep ≥20 items and the AVG denominator separate unless the question explicitly equates them. Choose the lowest eligible score within the winning subject using the agreed null and tie rules. |
| H7 | A many-column group is expressible today. A string `expected_grain`, inferred identity and first-column checks can disagree. [Current test](../tests/test_hitl_and_multihop_fixes.py#L1027) uses COUNT(*) under a stronger key assumption. | Qualify by distinct non-null detail values **within each pair**. If the user requests subjects only, project distinct subjects after qualification. Two plus two across separate items must fail. |
| M9 | The selection grain and display grain differ. | Count distinct participants and cut off five items first. Expand to all associated names afterward, either a list per item or one row per association as requested. Five items may yield more than five detail rows. |
| H10, M2 | [Pronoun recognition](../agent/evidence.py#L172) includes “they” and “that …” but [resolution](../agent/evidence.py#L373) needs an existing candidate. Same-clause references can precede any result. | H10 consumes a winner key and preserves the requested category on both sides. M2 consumes a category value, possibly text, then ranks three subjects in it. No older run may silently supply either. |
| M3, M4 | M3's exact failing evidence rule is unknown. M4's message matches the conditional `read_requirements` gate. A producer and consumer require separate obligations. | For M3 apply the period before selecting the winner, then return every associated creator. For M4 preserve the distinct-detail metric in the producer and the selected definition of best in the consumer. |
| H4, M7 | A flat list of predicates loses population, metric-local and eligibility scopes. The [existing controls](../tests/test_hitl_and_multihop_fixes.py#L1086) cover specific conditional SQL and M7 splitting. A split test cannot validate result semantics. | H4 needs two independent distinct counts ≥5 joined by AND. An item may count in both. M7 needs two comparison groups with total, conditional count and average computed over their own intended inputs. A global score filter corrupts the total. |
| H8 | [Derived owner resolution](../agent/sql_constraints.py#L3326) admits a raw column and many expressions with the same owner. Ownership alone cannot establish period width. | Return the two requested periods on the supplied population. Reject twenty annual groups, even when labeled as decades. |
| M10 | [Missing-gap classification](../agent/nodes/reconcile.py#L2214) exits before token checks for bare noun phrases. With no alternatives a controlled pair still abstained. Adding two computable choices caused clarification. | If indispensable award evidence is unavailable after a sufficient catalog check, abstain before SQL or metric questions. Do not substitute activity counts or text mentions. Block the dependent result. |

**Passing controls to preserve.** Keep T2 and H9 for grouped ratios and count thresholds, T3 for time-filtered distinct ranking, T4 and H2 for unmatched entities, T5 and H12 for abstention, H1 for co-occurrence with distinct roles, H3 for partitioned ranking, H5 for the percentage denominator, H11 for exact numeric qualification and M6 for aligned year and maximum outputs. Check their actual grids and definitions, including duplicates and ties, on the same revision as the repaired cases.

## Implementation sequence

These are proposed increments within the existing [V3 roadmap](V3_UPGRADES.md). All paths marked **new** are proposals. Maintain the current approval, deadline, cancellation, tenant and write boundaries. No case IDs, schema names, dataset names, benchmark constants or sample answers enter prompts, routing, compilers or validators. Examples and oracles belong in tests only.

### 0 · Establish replay and contain wrong answers · P0

**Files.** `agent/telemetry.py`, `agent/graph.py`, `agent/nodes/{intent,static_check,sandbox_run,respond}.py`, `agent/evidence.py`, `agent/sql_constraints.py`, **new** `evals/read_replay.py` and `tests/test_read_replay.py`.

- Capture turn, part, stage, attempt, revision, contract digest, source generation, plan digest, evidence code, remaining budget and route. Distinguish proposed, rejected, validated, engine-executed and displayed SQL. Keep digests in ordinary telemetry. Use isolated, access-controlled fixtures for replayable sanitized inputs, reader pairs, selected choices, SQL, schema constraints and oracle grids. Never log credentials or raw rows by default.
- Record the first changing field at each boundary. Replay T1 in a clean thread and a reused thread with identical inputs. Compare the raw turn, split spans, chosen candidate, target, failed SQL, executed SQL and merged outcome. Pin a source manifest, dependency versions, fixture generation and flow flag for each comparison.
- Immediately require a complete uniqueness witness for a derived bridge feeding a multiplicity-sensitive aggregate. A plain wrapper passes through input keys unchanged. If the key is unknown, reject that proof and try only an already-supported safe alternative. Keep unrelated supported reads working.

**Exit.** The example below rejects both unsafe spellings and accepts the deduplicated one. The harness distinguishes correct abstention, wrong completion, incomplete result, invalid plan, transport failure and exhausted budget. Replay failures surface as missing evidence, never as passes.

### 1 · Make the accepted request authoritative · P0

**Files.** `agent/{spec_schemas,schemas,intent_ir,state,spec_bridge}.py`, `agent/nodes/{reconcile,clarify,planner,generate_sql,static_check,confirm}.py`, `agent/evidence.py`, **new** `agent/contracts/read.py`, `tests/test_read_contract_lifecycle.py`.

Use one deterministic binder for accepted reader agreement, selected candidates, free-text patches and fast paths. Bind any unambiguous original entity and explicit limits provisionally before the first clarification. Keep unresolved alternatives as slots. The planner may propose missing physical details but must never author the expectations used to verify itself.

| Representation | Owner and guarantees |
|---|---|
| TaskSpec and clause spans | Readers propose source concepts, typed expressions and uncertainty. Preserve evidence spans, including user edits. |
| Bound IntentIR per logical stage | Resolver owns catalog identities, roles, key tuples, typed literals, expression tree, metric domains, scoped predicates, HAVING, time buckets, inclusion, nulls, projection, distinctness, order, offset, limit and ties. No free SQL as a fact. |
| Frozen ReadContract | Immutable tuples and frozen nested models. Include version, source identity and schema fingerprint, revision, stage IDs, exports and dependency edges. Hash canonical serialization. Bind execution proofs separately to the current data generation. A digest identifies the object, it does not establish its correctness. |
| AnalyticalDAG and Step | Compiler chooses a legal relational strategy. A Step references the logical stages it implements. A single SQL statement may implement several stages. Name helper scans separately from the requested output role. |
| SQL evidence and result | Independently derive properties of the actual AST and compare in both directions with the contract. Match outputs by lineage and role. Extra filters, grouping, joins, cutoffs or outputs require an equivalence proof. Recheck after normalization and any material dialect rewrite. |

**Lifecycle.** Lock `(source, stage, semantic role, complete identity)`. A metric clarification patches only that slot. Explicit user retargeting creates a new revision and invalidates dependent plans, drafts, bindings and previews. Recheck interrupt ID and base digest on resume. Fail closed on an incompatible old checkpoint. Reset the active lock for a new independent request. Carry only declared exports across parts.

**Repair.** Compare the final normalized plan, including any renumbering, with the lock before dispatch. Pass structured `{stage, contract_hash, failure_code, offending_scope, permitted_rewrites}` into generation. Preserve the existing stricter branch claim checks. Recompute evidence on every attempt including compiled SQL, prior-run refinements and model fallback. Permit equivalent FK projections only with proven complete identity and compatible null/inclusion semantics. An unrelated entity in a dead CTE or an incidental join is insufficient. Reject changed intent before sandbox, deduplicate repeated failed shapes, and stop within the original turn budget.

**Exit.** Mutate one field at a time on both planner and bridge paths. Test connected role swap, changed positive limit, zero, offset, lost HAVING, wrong aggregate DISTINCT, extra predicate, dead CTE, source switch, stale interrupt, full reader reversal, user-authorized retargeting, valid anti-join retry and legitimate stage-to-stage subject changes. Each illegal mutation has zero engine calls.

### 2 · Prove metric contributions and composite grain · P0

**Files.** `db/{relationships,inspector,class_profile}.py`, `agent/{grain_guard,analytical_dag,sql_constraints,evidence,spec_bridge}.py`, `agent/nodes/review_result.py`, **new** `agent/verification/{properties,contributions}.py`, `tests/test_contribution_proofs.py`, `tests/test_composite_grain.py`.

**Existing leverage.** [Contribution discovery](../db/relationships.py#L328) distinguishes bridges needing deduplication. [Branch diagnosis](../agent/sql_constraints.py#L3650) admits a restricted subset. [The flat join loop](../agent/evidence.py#L1376) uses direct table aliases, while [source keys](../agent/sql_constraints.py#L3927) handle some derived scopes. [grain_guard](../agent/grain_guard.py#L41) estimates independent branches. Its standalone `verify_grain_contract` is not the final production gate. Extend the shared proof machinery and retire overlapping verdicts only after differential tests.

1. Add `Grain(keys: tuple[BoundExpr, ...], kind)` to reader proposals, IR and Step. Bind separate input identity, per-metric contribution key, grouping key, ranking partition and output key. Include relation occurrence/role for self-joins. Carry visible labels separately. A non-unique label cannot replace a key.
2. Visit reachable SQLGlot scopes bottom-up. Track exported slots, lineage, candidate key **sets of tuples**, functional dependencies, nullability, join coverage, filters and multiplicity. Preserve whole FK constraints grouped by constraint ID and ordinal. Validate complete conjunctive equalities. Separate aliases and alternative paths. An ambiguous path, partial composite match, nullable unique key without a null proof, sampled uniqueness or missing profile is insufficient.
3. Filter preserves uniqueness. Projection preserves only provably recoverable keys. DISTINCT proves uniqueness over its entire projection. GROUP BY proves the grouping tuple. A CTE name proves nothing. A semijoin preserves left multiplicity. A lookup preserves it only when the right match is unique. Check dropped rows and outer-join null extension separately. UNION ALL, OR joins and unknown transforms need independent proof.
4. For an item-weighted metric in a group require one contribution per `(group_key, item_key)` with a functionally determined measure. If the bridge already has this uniqueness, allow the direct join. Otherwise filter eligible relationship rows, then project DISTINCT on the complete pair **before** joining the unique item key. Use EXISTS for membership-only filters. If the requested unit is an event, preserve event multiplicity. Never infer the unit from the proposed SQL.
5. For independent facts reduce each filtered branch to the full common output key before combining it. Join reduced results on every component. Prove the actual aggregate input is downstream of that reduction. A disconnected dedup CTE cannot qualify. Compute AVG over unique contributions, or combine disjoint partial sums with non-null counts. Never average averages or use AVG(DISTINCT value) to deduplicate identities.
6. Reuse [DeduplicateByKey](../agent/analytical_dag.py#L91), semijoin, aggregate and rank nodes. Add composable derived inputs and role-aware joins behind the verifier. [compile_grouped_rank](../agent/analytical_dag.py#L379) currently constrains direct fact inputs. Emit rank-before-expansion for M9.
7. In the preview critic compare tuples at the bound output positions only when present. If keys are hidden, rely on static proof or a bounded private validation projection that cannot change DISTINCT, limit or order. Never force IDs into the display. A truncated preview cannot prove completeness. Enforce mandatory checks on all stages independently of the optional critic budget.

**Exit.** Test flat, wrapped, nested and renamed equivalents. Vary repeated pairs, repeated scores on different items, nulls, duplicate labels, two roles pointing to one parent, composite tenant keys, missing join components, independent facts, filter-only branches, late dedup and all-ties expansion. Compare ordered grids or multisets as specified against an independent oracle on SQLite and DuckDB. Keep `test_independent_branches.py`, `test_include_unmatched.py` and `test_hitl_and_multihop_fixes.py` green.

### 3 · Bind dependencies before splitting the turn · P1

**Files.** `agent/{graph,routing,state,schemas,evidence,intent_ir}.py`, `agent/nodes/{intent,dual_interpret,planner,generate_sql,review_read,sandbox_run,review_result,respond}.py`, `web/{session,session_store}.py`, **new** `agent/planning/dependencies.py`, `tests/test_stage_dependencies.py`.

- Treat [split results](../agent/nodes/intent.py#L224) as candidate spans. Classify shared projection, independent question, dependent result or source change. Build a turn-local symbol table of proposed exports before looking up historical runs. Resolve references against preceding compatible roles, type and cardinality. Use an explicit historical reference when requested. Ask once if multiple materially different bindings survive.
- Extend [ResultRef](../agent/schemas.py#L76) to a list of edges with stable producer ID, export slot tuple, semantic role, type, cardinality, scope and consumer operator. Require exactly one origin. Validate existence, order, permissions, source, revision, types, arity, compatible keys and acyclicity. Preserve IDs through prepended source selection and renumbering. A descriptive name alone is insufficient.
- Replace the conditional single-result check only after each quoted requirement is grounded, assigned to a stage or cross-stage edge, and verified for coverage. Remove implicit `plan[0]` ownership. Preserve one checked SELECT/WITH **per physical read**, existing maximum steps and denial of writes. Keep independent subrequests on their existing path.
- Prefer one composed statement where it preserves the requested grids. A scalar consumer needs exactly one non-null value unless explicitly nullable. An entity consumer needs the full key. A set consumer uses a semijoin over the full verified relation. For separate reads, use typed parameters or an engine-owned relation under a consistent snapshot. Never interpolate display strings or use the first five preview values as a set. Verify the exact producer feeds the actual result filter or join.
- For zero winners, return an empty dependent section with a reason. For multiple winners use the selected tie policy, never a silent first row. On source change invalidate the dependency chain and recompute within budget or stop. Persist stage receipts keyed by turn, revision, generation, stage and inputs. Roll back descendants on retry. Keep [checkpoint recovery](../web/session.py#L646) distinct from the session's display projection. A failed producer blocks its descendants. Independent successes can still be shown with explicit per-part status.

**Exit.** Script complete turns with no history and conflicting prior history, text-valued winners, hidden composite keys, ties, no rows, 6+ values, stale run IDs, forged cross-session refs, rollback, source mutation and interrupt recovery. Reject ignored edges, wrong producer predicates and cycles. Verify both result grids survive API and UI rendering without repeating clarification.

### 4 · Separate missing evidence from user choice · P1

**Files.** `agent/{spec_schemas,intent_ir,profile_slice,definitions}.py`, `agent/nodes/{dual_interpret,reconcile,clarify}.py`, `db/{class_profile,discovery}.py`, **new** `agent/contracts/{gaps,equivalence}.py`, `tests/test_gap_resolution.py`, `tests/test_reader_equivalence.py`.

Replace the binary prose classifier with required concept records carrying request span, role, relation, measure, unit, candidate bindings, derivation and coverage status. Validate proposals against the authorized catalog, trusted glossary, relationship paths and documented derivations. Match the requested relation and meaning, not overlapping nouns. Treat a profile slice, sample miss, inaccessible source or timed-out probe as incomplete evidence. Negative evidence requires checking the relevant full authorized metadata within budget. Remove domain-specific tokens from [_SCHEMA_ABSENCE_RE](../agent/nodes/reconcile.py#L2184) when the typed route takes over.

| Evidence | Decision |
|---|---|
| A required fact has a verified column or complete derivation | Continue with that proof even when a reader supplied a missing-fact note. |
| Required fact is unsupported after sufficient inspection and proposed alternatives are proxies | Return `cannot_answer` for the affected chain, identify the unavailable relationship and skip downstream SQL. This takes priority over optional ambiguity. |
| Evidence is incomplete | Attempt bounded targeted inspection. If unresolved, report insufficient evidence or request an actionable source mapping. Never assert database-wide absence from a sample. |
| The user left a definition open and genuinely distinct grounded choices exist | Ask one question presenting the computed differences. “Best” can require a choice. Never offer proxies for a specifically requested fact. |

Canonicalize both readers against the same verified snapshot. Compare typed expression trees, roles, stage edges, contribution keys, bucket definitions, predicate scopes, null policy, order, cutoffs, offset, ties and visible outputs. Ignore aliases and provably redundant grouping labels while retaining the requested presentation. COUNT(*) equals COUNT(column) only with a non-null proof on the actual input. A distinct count also requires uniqueness at that grain. Fill an omitted limit from an unambiguous explicit span **in the same clause**. A scalar at most one row can make LIMIT 1 redundant when skip and ordering semantics permit. Preserve zero, conflicting positive limits and ties.

Store the unresolved slot and alternatives fingerprint with the answer. Reuse only a still-valid decision on the same revision. If the identical question recurs without new evidence, stop with the specific unresolved requirement. Do not spend the rest of the clarification allowance repeating it.

**Exit.** Test both reader orders, bare missing nouns, verbose negatives, synonyms, trusted encodings, usable derivations, contradictory readers, sliced catalogs, irrelevant text columns, subjective alternatives and mixed missing-plus-subjective requests. Equivalent readers produce zero cards. A single resolvable difference produces one. Recheck T5 and H12 as abstention controls.

### 5 · Verify periods and conditional metrics · P1

**Files.** `agent/{spec_schemas,schemas,intent_ir,spec_bridge,analytical_dag,sql_constraints}.py`, `agent/nodes/review_result.py`, `db/olap_cache.py`, **new** `agent/verification/expressions.py`, `tests/test_period_groups.py`, `tests/test_scoped_metrics.py`.

- Separate a time window from a grouping function. Define `Bucket(source, calendar, zone, unit, width, origin, intervals, label, empty_policy)`. For the reported comparison the normalized year intervals are [1980, 1990) and [1990, 2000). Derive them from requested spans. For actual dates bind timezone and precision before boundary conversion. Prefer disjoint CASE ranges or a proven dialect-specific equivalent.
- Require the bound bucket to govern the contributing rows, grouping and output label. Reject raw year, wrong width, off-by-one, overlapping ranges, wrong date source and annual subgroups hidden behind labels. Explicitly requested empty periods may need a period relation and LEFT JOIN. Bind count-zero versus undefined AVG separately.
- Bind predicate scope to row population, membership, metric, eligibility, join or post-rank selection. Represent conditional distinct counts as a key plus condition. Prove CASE and FILTER equivalence only with matching null and false-branch behavior. For two independent thresholds use two unique metric IDs and conjunctive eligibility. Require group-specific filters to reach the measured input. A predicate in an unrelated CTE is insufficient.

**Exit.** Compare ordered rows at both boundaries, missing periods, null dates and timestamp transitions on both engines. Include an item belonging to both groups, repeated membership, below-cutoff items, a null score, counts 4/5 and 5/5, AND-to-OR mutations and a global filter replacing a conditional aggregate. Preserve T2, H3, H9 and M6.

### 6 · Consolidate ownership and roll out by capability · P2

Start with adapters so each extraction has a differential test. Avoid an all-at-once directory move.

| Current pressure | Destination and boundary |
|---|---|
| `agent/sql_constraints.py` (~6,420 lines) and `agent/evidence.py` (~1,598) mix text heuristics, SQL scopes and history | Move text-to-obligation recognition into `agent/grounding.py` and focused helpers. Put AST lineage, keys, contributions and expression checks in `agent/verification/`. Keep one public verifier returning structured findings with proof IDs and affected slots. |
| `agent/nodes/reconcile.py` (~2,922) and `planner.py` (~1,821) normalize overlapping meanings | Put semantic decisions in `agent/contracts/`, dependency scheduling in `agent/planning/` and physical lowering in `agent/analytical_dag.py`. Nodes own state transitions, interrupts and routing. Keep `spec_bridge.py` as an adapter until parity is demonstrated. |
| Data inspection, execution and approval | `db/` owns catalog facts, proven constraints, source versions and engine capabilities. `safety/` retains read/write policy and statement validation. Semantic proof cannot authorize a write. Preserve confirmation tokens, cancellation, operation locks and independent PostgreSQL/federated gates. |
| Transport, session and presentation | Keep `agent/key_pool.py` and `agent/llm.py` responsible for provider availability. Provider changes cannot change the contract. `web/session.py` owns orchestration, `web/session_store.py` the durable projection, and `web/api.py` the public envelope. `frontend/src/Conversation.jsx` renders stage outcomes and the exact clarification slot. |

**Performance.** Build one scope graph per distinct validated AST and reuse its proof results within the attempt. Cache catalog proofs by source, generation, permissions and schema version. Invalidate on data or schema changes as appropriate. Preserve safe deterministic compilation for proven shapes. Measure active p50/p95 separately from user wait, calls per stage, duplicate cards, proof rejection codes, replays, tokens, cache hits and wrong completions. Compare on identical fixtures and provider settings. The supplied absence of API stalls does not explain semantic correctness or establish a new latency baseline.

**Documentation.** Make `START_HERE.md` the short entry point linking setup, a generated route map, the contract glossary, and a replay guide. Generate topology from [build_graph](../agent/graph.py#L129) and [routing](../agent/routing.py), including `advance_subrequest`, interrupts and rollback edges. Keep the four-stage view as an overview. The current builder registers **17** named nodes including the advance node, excluding START/END. In `ARCHITECTURE.md` show one accepted, one blocked and one dependent read end to end. Add decision records for contribution grain, stage identity and snapshot recovery. Label older plans as historical or proposed. Keep the [verification tracker](QUARRY_V26_VERIFICATION.md) authoritative for release status.

**Release gates.**

1. Shadow the richer verifier and record differences without weakening existing enforcement. Contain known wrong-answer shapes immediately. Promote one supported shape at a time. If a compiler fails, a model may draft only under the same proof obligations. If proof is unavailable, return a specific limitation.
2. For every positive fixture generate mutations that remove a key, change scope, alter a threshold, add a join or substitute a role. Require rejection of every known wrong mutation and acceptance of safe equivalent rewrites. Rename all relations, roles and values, permute data and reader order, and translate shapes into a second domain. Use independently authored references. Never tune against a held-out oracle.
3. Run the full `scripts/ci.py` matrix including frontend, durable resumes and both flow modes. Exercise clean and reused sessions, read-only enforcement, write approval, engine parity, source replacement, cancellation and downstream failures. Compare all result grids, order, ties, answer text and abstention reasons. A plausible partial result cannot satisfy a complete dependent request.
4. Freeze the exact working inputs. Rerun all three supplied suites on those same bytes with original prompts and agreed reference semantics, repeated trials and per-case traces. Treat any wrong completion or unsafe execution as a rollout veto. Track false refusals separately. Preserve the documented candidate and blind-suite gates. These new diagnostic runs cannot confer release sign-off. Roll back a failing emitter by capability while retaining the verifier.

## Review verification

The focused local run passed **73 tests** across `tests/test_hitl_and_multihop_fixes.py`, `tests/test_request_splitting.py`, `tests/test_v26_1_intent_ir_dag.py` and `tests/test_independent_branches.py`. These tests describe current behavior. The phase-specific files above are proposed regressions. Full CI and the live benchmarks were not rerun.

### Reproducible fanout check

Run the following from the repository root with the project Python environment. It uses only in-memory fixtures. The metric in this fixture weights each sample once per lab. Sample scores 2 and 8 give 5. Repeating the first sample across two trials gives the incorrect trial-weighted mean of 4. The verifier receives the SQLite AST in both cases. Execution then checks the SQL independently on each engine, outside the application sandbox.

| Form | Current evidence | SQLite / DuckDB | Required evidence |
|---|---|---|---|
| Flat repeated bridge | Reject | 4 / 4 | Reject |
| Identical bridge wrapped in SELECT * | Accept | 4 / 4 | Reject |
| DISTINCT on the full lab and sample pair | Accept | 5 / 5 | Accept |

```python
import sqlite3
import duckdb
from sqlglot import parse_one
from agent.evidence import verify_sql_evidence

def relation(keys, extra=(), links=()):
    return dict(kind="table", columns=[
        dict(name=k, type="INTEGER", pk=k in keys) for k in (*keys, *extra)
    ], foreign_keys=[{"from": k, "to": "id", "table": t} for k, t in links])

schema = {
    "labs": relation(("id",)),
    "samples": relation(("id",), ("score",)),
    "events": relation(("lab_id", "sample_id", "trial"),
                       links=(("lab_id", "labs"), ("sample_id", "samples"))),
}
step = dict(kind="sql", target_entity="labs",
            aggregates=[dict(table="samples", column="score", function="AVG")],
            group_by=[dict(table="labs", column="id")])
state = dict(intent="data_question", user_request="Show average sample score per lab.",
             plan=[step], step_index=0)
setup = [
    "CREATE TABLE labs(id INTEGER PRIMARY KEY)",
    "CREATE TABLE samples(id INTEGER PRIMARY KEY, score INTEGER)",
    """CREATE TABLE events(lab_id INTEGER REFERENCES labs(id),
       sample_id INTEGER REFERENCES samples(id), trial INTEGER,
       PRIMARY KEY(lab_id,sample_id,trial))""",
    "INSERT INTO labs VALUES (1)",
    "INSERT INTO samples VALUES (1,2),(2,8)",
    "INSERT INTO events VALUES (1,1,1),(1,1,2),(1,2,1)",
]
forms = {
    "flat": ("", "events"),
    "wrapped": ("WITH x AS (SELECT * FROM events) ", "x"),
    "pairs": ("WITH x AS (SELECT DISTINCT lab_id, sample_id FROM events) ", "x"),
}
for engine in (sqlite3, duckdb):
    con = engine.connect(":memory:")
    try:
        for stmt in setup:
            con.execute(stmt)
        for label, (prefix, source) in forms.items():
            sql = prefix + f"""SELECT l.id, AVG(s.score) AS mean_score
                FROM labs l JOIN {source} e ON l.id=e.lab_id
                JOIN samples s ON s.id=e.sample_id GROUP BY l.id"""
            ok, reason = verify_sql_evidence([parse_one(sql, read="sqlite")], schema, state)
            print(engine.__name__, label, ok, con.execute(sql).fetchall(), reason)
    finally:
        con.close()
```
