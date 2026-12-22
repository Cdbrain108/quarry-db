# Quarry DB read reliability implementation plan

**Ship decision replay first, then enforce one ordered result contract.** The first experiment is to replay a dropped sort and an invented cap with the reader pair held fixed. That separates model variance from information lost inside Quarry. Keep the current provider router and all safety gates in place.

The release baseline supplied for this review is 1,403 tests plus 27 subtests per flow, 22 durable checks, classroom and hygiene passing, and zero observed silent errors in the latest live checks. The [briefing](ASTRA_ARCHITECTURE_BRIEFING.md) and [reliability notes](ASTRA_READ_RELIABILITY.md) describe earlier snapshots. The calendar, output, literal feedback, scalar count, zero-limit and hedge fixes are regression controls. All changes and thresholds below are proposals. No new live result is claimed.

## 1. Decision traces

### PR 1A — capture without changing routing

Add `agent/decision_trace.py` with strict, frozen, versioned models, a canonical JSON encoder and `append_event(state, stage, inputs, observed) -> dict` returning a LangGraph state update. Add `trace_turn_id`, `trace_segment` and `read_events` to `AgentState`. Mint a random turn ID once in `new_turn_state`, reuse it across checkpoint recovery and resumes, start each new user turn fresh. A segment runs from submission or accepted resume to the next interrupt or terminal result. Keep the part index separately. Make no new LLM, inspection or database-source calls.

| Capture point | Minimal change |
|---|---|
| `agent/nodes/intent.py::intent_check`, `agent/graph.py::advance_subrequest` | Save original and effective text, masked-clause boundaries mapped to original spans, split decision, optional ReadBoundary response and required output slots. Close each part **before** fields reset. Retain the turn ID and prior part events. |
| `inspect_env`, `dual_interpret` | Snapshot the exact scoped metadata consumed, profile generation, glossary revision and evidence used. Emit A and B in role order after workers join. Cover cache hits, failed parses, absent peers and planner-only routes. Record validated TaskSpec dumps before grounding, never model reasoning. |
| `reconcile_node` | Capture input specs, output of local `ground_reader` for each, material diffs, rule decisions, selected spec, frozen contract and bridge outcome. Record the reason for every planner handoff including `spec=None`. A single wrapper around the existing node catches early returns. |
| `clarify.py`, planner and bridge | Preserve original A/B before a user's selected spec replaces both. Append the answer and new revision. Record raw PlanResult, plan after rewriters, validation errors and per-step bindings. |
| `generate_sql`, `static_check.retry_sql`, `branch_stop`, review and sandbox errors | Capture each draft before overwriting `current_sql`, normalized SQL and actual engine SQL when translated. Emit each rejected candidate once, even on the final attempt. Include the originating verifier ID, structured witness and filter mismatch. |
| `agent/llm.py`, `agent/telemetry.py` | Reuse the actual dispatch counter and attempt records. Stamp role, stage and dispatch sequence under a turn-local lock. Keep `record_boundary_event` compact. Its 120-event ring cannot serve as the replay record. |
| `web/session.py` | Seal on `_publish_response` for both pending and terminal snapshots, including recovered responses. Supply the actual cancellation/exception state when it differs from the checkpoint. Persist before `_retire_completed_turn`. A hook solely in `build_run_record` misses pending clarification. |

### Wire contract for version 1

One JSON document per segment. Example below shows a **summary-only** reader disagreement ending in clarification, with illustrative IDs and zero-based indices. The private replay payload uses the same envelope. All named keys are required. Null means unavailable or inapplicable. Empty arrays mean observed empty. Reject unknown keys and versions. Do not turn missing evidence into an empty set.

```json
{
  "version": "quarry.read.trace/1",
  "turn_id": "t7",
  "segment": 0,
  "build": {"revision": "build17", "ruleset": "r1", "sqlglot": "30.36.0", "flow": 1, "flags": {}},
  "capture": {"mode": "summary", "complete": false, "omissions": ["private_inputs"]},
  "events": [
    {
      "seq": 0, "part": 0, "revision": 0, "stage_id": "stage_1",
      "stage": "reconcile", "attempt": 0, "input_ref": null,
      "observed": {
        "action": "clarify", "reason": "clarification_needed",
        "rules": [{"id": "selection.limit_conflict.v1", "path": "/selection/take", "verdict": "conflict", "evidence_refs": []}],
        "diff_paths": ["/selection/take"], "contract_hash": null,
        "output_ref": null, "sql_phase": null, "sql_digest": null
      },
      "elapsed_ms": 3, "remaining_ms": 18000
    }
  ],
  "objects": {},
  "attempts": [
    {"seq": 0, "part": 0, "stage": "dual_interpret", "role": "A", "provider": "p1", "model": "m1", "kind": "initial", "outcome": "ok", "elapsed_ms": 2010},
    {"seq": 1, "part": 0, "stage": "dual_interpret", "role": "B", "provider": "p2", "model": "m2", "kind": "initial", "outcome": "ok", "elapsed_ms": 1940}
  ],
  "outcome": {"action": "clarify", "stop_reason": "clarification_needed", "execution_status": null, "actual_model_requests": 2, "active_ms": 2090, "wall_ms": 2110}
}
```

Stage names follow graph nodes plus `bridge`, `publish` and `advance_subrequest`. Actions are `continue|plan|repair|clarify|abstain|reject|validated|done|failed|cancelled`. SQL phases are `draft|normalized|rejected|validated|executed|null`. Rule verdicts are `proved|conflict|unknown|applied|skipped`. Attempt kinds are `initial|retry|hedge|fallback`. Cache hits have no dispatch. Use stable, versioned IDs emitted where the decision is made, e.g. `grain.group_missing.v1`. Keep existing failure codes alongside. Record `seq` when dispatch starts, independent of completion order. During coverage rollout use `legacy.unclassified.v1` and mark that boundary incomplete. Never derive IDs by parsing English errors.

**Private replay objects.** In private mode, `objects` maps the SHA-256 of canonical UTF-8 JSON to the following closed records. References resolve within the segment, including inputs inherited on resume. Write shared objects once. Sort object keys, retain list order, reject nonfinite numbers, tag dates and decimals, and avoid lossy `default=str`. Retain original literals and identifier case. Pin the implementation by a source-tree digest including local edits, dependency lock and decision-affecting flags. A Git commit alone may describe different code. In v1 use the current TaskSpec, Step and ReadContract payloads. During Stage 2 add separate v4 objects under a new trace version with an explicit v1 reader.

| Record | Required fields and types |
|---|---|
| Input, referenced by `input_ref` | `request_ref, source_ref, readers_ref, prior_ref, evidence_refs[], spec_ref, contract_ref, plan_ref, step_index:int, candidate_ref, control_ref`. Fields ending in ref are digest strings or null. |
| Request | `original:str, effective:str, parts:[{start,end,text}], boundary_reply:ReadBoundary?, required_outputs:[str], slots:[OutputSlot], clarifications:[str], clarification_qa:[str], choices:[{question,options,answer}], resolved_filters:[str], referenced_run_ids:[str], selected_tables:[str], selected_context:map[str,list[str]]`. Use half-open NFKC character offsets and retain the original text. Capture structured choices before the current QA string formatting. |
| Source | `backend, dialect, execution_engine, target_db, source_generation, schema_sha256, schema, visible_schema, relationships, profile_revision, glossary_sha256, glossary_entries, mirror_generation`. Preserve the scoped metadata in the format consumed by each check, including column order, types, nullability, collations, PK/FK component order, uniqueness predicates and trusted edge status. Hash that deterministic schema projection separately from data generation and glossary. Exclude DSNs, file paths and raw sample rows. |
| Readers | Exactly `{A:Reader,B:Reader}`. Each Reader has `status:ok\|cache\|timeout\|invalid\|missing\|skipped\|cancelled, attempt_seqs:[int], raw:TaskSpec?, grounded:TaskSpec?, error_code:str?, provenance:reader\|cache\|choice\|legacy`. Never count a copied clarification choice as two independent votes. |
| Prior and evidence | Prior holds `run_id, source_generation, accepted_contract, validated_sql, used_bindings, refinement_mode` from a validated run only. Each evidence item has `id, kind, lookup_key, typed_value, origin, exhaustive:bool, comparison, generation`. Record exact consumed facts, including probe misses, conflicts, definition bindings and dependency columns. Preserve comparison operands only when permitted. |
| Control | `intent, db_action, subrequest_index, clarify_rounds, attempts, critic_rounds, reground, required, budget_left_ms, cancelled, cache_hit, policy, external_replies`. Policy contains effective bounds and documented defaults. Record external replies keyed by stage and call ordinal including optional reviews. Add any missing consumed field before declaring completeness. |
| Candidate | `step_id, attempt, dialect, draft:[str], normalized:[str], translated:[str], rejected:[str], failure_code, obligation_ids:[str], witness, filter_mismatch`. Preserve statement order and exact rejected SQL in private mode only. |
| Output, referenced by `output_ref` | `reader_pair_ref, differences:[Difference], decision, question, options, selected_spec:TaskSpec?, contract, planner_reply:PlanResult?, plan:[StepSnapshot], candidate_ref, violations:[Violation], next_node`. StepSnapshot is the full internal step including formula order, compiler flags, dependencies and review requirements. Spec, contract and plan references reuse these validated shapes. |

### PR 1B — storage and deterministic replay

* Proposed `QUARRY_READ_TRACE=off|summary|private`. Start off, enable private for synthetic local evaluation, allow owner-authorized private capture for debugging. Summary contains allowlisted labels, counts, IDs and durations only, with private refs, literal-derived digests and SQL omitted. Never log private objects, prompts, retrieved examples, credentials, approval tokens, result rows or free-form provider exceptions. When a replay input cannot be retained safely, record the missing field and report `incomplete`. Redaction can change equality, so summary traces cannot certify replay.
* Add `read_decision_traces(session_id TEXT, owner_id TEXT, turn_id TEXT, segment INTEGER, content_sha256 TEXT, expires_at INTEGER, payload_json TEXT, PRIMARY KEY(session_id,turn_id,segment))` to the session store. Use the session's normalized owner and `owner_id IS ?` on all access. Insert after successful revision compare-and-swap in `SessionStore.save`, before delivery stamping. Exact duplicate is idempotent, different digest is a diagnostic conflict. Use a savepoint for optional trace errors, never suppress session, claim or commit errors. Log a bounded loss counter. Clear on workspace clear/delete, purge expired rows, default private TTL 24 hours and 1 MiB per segment. Never silently truncate a complete fixture. Keep `read_events` compact in checkpoints. Store private objects in the bounded per-turn sink, never in duplicated checkpoint history. Mark a crash before flush incomplete and resume from the last sealed segment. Keep raw content out of `Workspace.view`, run history, general telemetry, memory and approval payloads. Keep `failed_spec` diagnostic only. For nonpersistent tests return captured records to an in-memory sink.
* Add `evals/decision_replay.py` beside `evals/read_replay.py`. Load a fixture, validate digests and versions, inject frozen clock, scoped catalog, glossary and exact keyed probe responses. Rerun deterministic boundaries from saved **inputs**. Stub only external responses. Do not feed expected grounded readers, decisions, plans or verifier outcomes back into the function being tested. Capture pre-ground and post-ground boundaries independently. Snapshot intermediate inputs for `_ground_calendar_grain`, `grounded_order_by`, `_bind_explicit_minimums` and `_ground_read_step` on affected paths so the first changed field is attributable. Deny network, DB connections, checkpoint mutations, model calls and SQL execution. Missing lookup, unconsumed required input or version mismatch fails explicitly. Replay ends at the last reproducible boundary. A sandbox outcome is recorded evidence, never re-executed or interpreted as approval.
* Proposed CLI `python -m evals.decision_replay fixture.json --mode baseline` compares action, ordered rule IDs, material diff paths, normalized clarification options, selected semantics, per-stage contracts, violations and next node. Exclude timings and random IDs. `--mode candidate` reports the first divergence and downstream changed fields. Stop comparisons at the first missing counterfactual input, e.g. no SQL exists after an old clarification.
* **Exit** — fixtures cover success, failed pre-spec, one missing peer, both missing, cached pair, clarify/resume/restart, split parts, final rejection, cancellation and mode 0. Test another owner, duplicate delivery, oversized record and missing source snapshot. Require identical baseline decisions on all complete fixtures, zero extra calls or decision changes with tracing on/off, and p95 replay under one second after imports. Report incomplete rate alongside parity.

## 2. Make IntentIR authoritative

### PR 2A — new representation in shadow

Keep `TaskSpec` as the reader wire format. Keep v3 decoding and its tests stable. Add `IntentIRV4` and `ReadContractV4` alongside existing models in `agent/intent_ir.py` and `agent/contracts/read.py`. Add a small `agent/contracts/bindings.py` for grounding. No new provider schema on the first pass. There are three specific gaps.

* `RankSpec.by_alias` carries one key. `ReadContract.order_by` stores strings. The planner can put a formula in `formula_order_by` and clear ordinary order, while the plan checker tests ordinary order presence on some paths and returns early on others. An unrelated order can satisfy a presence check. These are places to instrument for G1. The exact failing branch still needs a trace.
* `canonical_ir_signature` can discard projected counts also used in HAVING. `aggregate_grain.missing_outputs` currently compares a set of metric kinds. Two requested sums on different inputs require distinct slots. An eligibility count can also be a requested output.
* `reconcile_node` sometimes hands off with `spec=None`. Every handoff must carry already established obligations. A planner cannot prove its own correctness by reconstructing the request from its output.

**V4 fields.** Use frozen models, tuples and discriminated unions. Each reference must resolve uniquely in its stage. Names below are wire keys. Unresolved values can exist in a candidate and block acceptance. Store no free-form SQL as an expression proof.

| Type | Fields |
|---|---|
| IntentIRV4 | `version:"v4", act:"read", stage_id, entity_table, role_bindings, grain_columns, bucket_groups, populations, exprs, outputs, filters, having, time_window, inclusion_policy, result_distinct, display_order, selection, follow_up, dependencies, unresolved, provenance`. Reuse v3 ColRef, TimeWindow and FollowUpMeta. Derive v3 rank and measures only for compatible legacy calls. |
| Population | `id, source_role, contribution_key:[ref], join_edges:[edge_id], predicate_ids:[id], inclusion, group_refs:[ref]`. Roles distinguish self-joins. A source binding includes target, schema-qualified table and role. A scalar has an empty result grain. |
| Expression | `id, op, args:[ref], source_role, column:ColRef?, literal:LiteralValue?, distinct:bool, population_id, type, null_policy, denominator_population_id, scale, round_digits, bucket_unit, timezone, glossary_revision`. Closed operator registry covering column, literal, row count, supported aggregates, numeric product, ratio, percentage, coalesce and proven calendar buckets. Reject cycles, raw expressions, unbound roles and unsupported arithmetic. |
| OutputSlot | `id, expr_ref, source_refs:[ref], population_id, grain_refs:[ref], role:label\|metric\|identity, required:bool, span:SpanEvidence?, origin_ref`. One per requested visible expression, with multiplicity. Hidden HAVING, ranking or dependency expressions live in the expression graph. |
| Filter / Having | Filter uses `id, lhs_ref, op, values:[LiteralValue], comparison, scope:where\|join_on\|aggregate, edge_id, origin_ref`. Having uses `id, expr_ref, op, threshold, grain_refs, origin_ref`. Keep typed bounds in their original order. Unsupported Boolean structure remains unresolved. |
| OrderKey | `expr_ref, direction:ASC\|DESC, nulls:FIRST\|LAST\|UNSPECIFIED, collation_id, origin_ref`. Keep sequence. Resolve aliases and ordinal positions to actual expression lineage. Use the requested engine semantics when nulls or collation affect selection. |
| Selection | `mode:all\|exact_n\|with_ties\|one\|offset_only\|unresolved, take:int?, skip:int?, partition_refs:[ref], peer_order:[OrderKey], tiebreak_order:[OrderKey], origin_ref`. A display sort alone never creates selection. Partition selection and final display can use different orders. |
| Provenance | `id, kind:user_span\|clarification\|prior_run\|glossary\|schema\|documented_default\|reader_inference, span, evidence_refs:[id], rule_id`. Bind offsets to the relevant request or clarification. Reader assertions alone cannot establish a user span. |
| ReadContractV4 | `version:"v4", stage_id, revision, target_db, source_fingerprint, schema_sha256, glossary_sha256, ir, semantic_hash, contract_hash`. Semantic hash covers bound meaning with canonical IDs. Contract hash also pins provenance, source, revision and stage. Use a separate namespace from v3 and approval hashes. |

An unbounded sorted report has the following selection and display fields. The example references a bound expression and a request span. SQL and plan checks resolve the reference independently.

```json
{
  "display_order": [
    {"expr_ref": "e2", "direction": "DESC", "nulls": "UNSPECIFIED", "collation_id": null, "origin_ref": "p2"}
  ],
  "selection": {
    "mode": "all", "take": null, "skip": null, "partition_refs": [],
    "peer_order": [], "tiebreak_order": [], "origin_ref": "p1"
  }
}
```

**Carrier invariants.** Enforce `all → take=null, skip=null|0`, `one → take=1`, `exact_n → take≥0`, `with_ties → take>0 and nonempty peer_order`. `offset_only` means an unbounded positive skip with a proved stable order. Only normalize missing offset and zero in the comparison key. Never use truthiness for a limit. Keep all-ties plus offset unresolved until its semantics are proved. A complete identity or other proven unique order is required for deterministic row selection. Bind `dependencies` as `{producer_stage_id, result_name, output_ref, consumer_stage_id, role, value_type, prior_run_id}` using `agent/planning/dependencies.py`. Store `stage_id` separately from the planner's renumbered integer Step.id.

**Binding sequence**

1. Extend `agent/metric_outputs.py` and `intent_check` to retain clause spans, requested output slots, explicit order and selection evidence before splitting. Retain `required_outputs` as a compatibility projection. Keep one result for a shared grain and population or an explicit dependency on the winning group. Distinct scalar measures may share a row but need separate contribution proofs. Preserve independent results, separate rankings, source switches and mutations. Use the existing boundary call only when unresolved. Do not extend domain-word lists.
2. Build `GroundingFacts` once from the request, clarification answers, validated prior, source, catalog and already budgeted observations. Move text and state helpers such as `requests_full_population`, pair detection and repeated clarification handling out of `equivalence.py`. Re-export legacy entry points temporarily if imported by tests. Convert raw reader outputs independently with `bind_candidate(spec, facts) -> Candidate` before destructive defaults. Keep source-grounded obligations even if both readers omit one.
3. Resolve exact schema identity first. Match request references to one expression and population via typed bindings, approved definitions or a unique grounded alias. Disallow ambiguous alias, raw string formula and unverified proxy substitutions. Validate referenced spans against the actual text. Preserve legacy protections for null-sensitive counts, prior filters, distinctness, missing facts and compound keys.
4. In `agent/contracts/equivalence.py` expose `compare(a, b, facts) -> Comparison(action, merged_ir, diffs, rules)`. No graph state, clock, config, database, LLM, regex on request text or callbacks to the planner. Sort commutative conjunctions and IN sets using typed identity. Preserve output occurrences, order sequences, expression operands, range bounds and role identities. Compare by resolved structure, independent of local IDs, reader order and aliases. Never use model confidence as a tie-break.
5. Return `agree` for complete equality, `resolve` for a unique witnessed normalization, `clarify` for two genuinely different supported meanings, `abstain` for missing facts and `needs_plan` for grounded obligations lacking a supported implementation. With one failed reader, apply the separate reader policy below. With zero, never synthesize consensus. Each difference has `{path,left,right,materiality,rule_id,evidence_refs}`. Materiality includes output, population, membership, order and value. Ask only about the smallest unresolved difference, with distinct alternatives. Replay prior answers only for identical option semantics and source generation.

### PR 2B — promote one rule family at a time

| Failure | Decision | Counterexample that must still stop or differ |
|---|---|---|
| Q1, invented cap | `selection.full_population.v1` binds an explicit complete population at the correct stage. When no subset, offset, winner or partition selection applies, strip reader-inferred caps and inactive ties before comparison. Preserve full report, unmatched rows, zero fill and display order. | “Every group’s top two” has selection **within** each group. Explicit zero remains zero. A genuine conflict between complete and limited output needs resolution. |
| F2, invented tie choice | `selection.inactive_ties.v1` ignores tie metadata only if no operation cuts peers or the peer key is proved unique at this grain. When a cutoff exists apply explicit semantics, then a documented applicable default only if unambiguous. | Exact N versus including boundary ties changes membership. Keep deterministic secondary keys outside the peer rank. Use rank at the Nth row for boundary ties, dense rank only for N distinct values. Never introduce an arbitrary winner. |
| Q5, literal case | `filter.bound_value.v1` resolves both readings to the same typed stored value only with an approved value mapping, explicit user confirmation, or proved comparison equivalence for the actual operator and backend. Reuse scoped FilterMismatch feedback as a hint. A verified complete domain can canonicalize spelling for an explicitly case-insensitive request if exactly one value matches under that comparison. | `F` and `f` can differ under binary comparison. `Female` and `F` require a semantic mapping. Never infer initials, apply global case folding, or promote a non-exhaustive sample. Ask once for a code mapping if needed. |
| G1, lost sort | `order.bound_sequence.v1` binds all display keys and selection keys independently. Reconstruct a missing order only from a complete unique binding and a compatible stage. Validate formula, aggregate, DISTINCT, direction, null placement and explicit secondary keys. | An existing conflicting key or reversed direction fails. Inner CTE order, window order or a different aggregate on the same column cannot satisfy final display order. |
| Companion metrics | `output.required_slot.v1` matches each visible slot to a distinct final projection, preserving expression, population, grouping and scale. | Two SUMs, a denominator, HAVING count, sort-only metric, year versus decade and a hidden ID all require separate evidence. |

**G1 acceptance test.** Request a formula descending, then a label ascending. Force the planner to return an empty order. Verify the bridge and planner independently reproduce the same ordered pair from the contract. Supply an alternative plan with the input column descending, and another with the right first key but a reversed label. Both must fail. Mutate SQL after planning to move the sort into a CTE, swap keys, invert NULL placement on an explicitly null-ordered case, or add an unrequested cap. Each mutation must fail before execution. Exercise ordinary, formula, verified SQL, prior-result and planning-required paths. Assert stable behavior under reader exchange.

**Enforcement points**

* One `seal_read(ir, context)` for normal and repeated-choice reconciliation and `clarify.py`. Increment revision after changed intent, revalidate all references and invalidate stale plans. Pin validated prior-run ID and source for refinements. Model a patch as explicit set, clear or keep, including clearing an old cap without removing display order. Reground on changed source, definition revision or scope.
* One `finalize_read_plan(contract, plan)` for `bridge_spec_to_plan` and planner after all grounding and rewriters, before hashing. Match stages by ID and validated dependency edge, never list position alone. Bind ordinary and formula order into a single ordered vector. Fill only proved omissions, then run all validators. Carry the original order sequence alongside legacy step fields when they cannot encode mixed terms. If a compiler cannot honor it, decline compilation. A planner discrepancy is a repair problem unless user meaning is actually unresolved.
* In `agent/contracts/read.py` check the typed order and selection **before** special returns for verified SQL, product or planning flags. In `static_check` independently bind normalized SQLGlot scopes and check final order, cutoff location, peer semantics, offset, output slots and result mode against the frozen IR. Check any actual engine rewrite at its translation boundary. Preserve existing evidence, SQL guard, reviewer and guardian checks. No injected inner cap on the contributing population. Keep UI page size independent of requested selection.
* With `QUARRY_NEW_FLOW=0` preserve planner-first routing. Carry request-grounded slots and independently bound constraints into the same finalizer and AST checks. Never manufacture readers. With flow 1 preserve current fast paths and result review. A planner handoff with missing spec cannot erase known requirements in either flow. Unsupported families retain the full existing path until migration. Once authoritative, an unproved required obligation blocks delivery.

### Shadow and rollback

Introduce `QUARRY_INTENT_MODE=legacy|shadow|enforce` and a versioned allowlist of semantic rule families. Default legacy. Shadow uses immutable copies of identical inputs, no extra probes or models, with the legacy decision solely controlling the graph. Compare at binding, reconciliation, post-rewrite plan and final AST. Save `{turn_id,part,revision,stage,old_action,new_action,changed_paths,old_rules,new_rules,first_divergence,oracle_status}`. Never compare v3 and v4 hashes as if they encoded identical schemas.

Promote order first, then selection, literal bindings and slot completeness. For each family require A/B permutations, idempotent normalization, renamed-schema positives, one-field negative mutations, both flow suites, and human-reviewed fixtures for **every** changed decision. For clarify → continue, independently verify expected rows and negative controls before promotion. For continue → reject, distinguish a caught defect from a regression. Require no unexplained diffs, lost controls or newly unproved accepts. Roll back the family flag on any silent error or proof bypass. Pin policy per accepted turn through resume.

## 3. Consolidate relational proofs without dropping a guard

Start with a characterization harness around `verify_sql_evidence` and `check_read_requirements`. Keep both entry points, the existing error ordering and the repair witness protocol. Add an internal `ProofContext` per checked statement. Reuse the guarded AST and SQLGlot scope tree, compute immutable facts bottom-up once per scope, cache by scope identity within that statement only. Rebuild after any rewrite. A repeated CTE reference is a separate relation instance. Do not create a second SQL parser.

The return type for each obligation is `Proof(status=proved|disproved|unknown, rule_id, obligation_id, scope_id, facts, dependencies, witness)`. Unknown cannot authorize execution. A negative witness names the first edge, key component, scope or expression that lost the proof. Keep user-facing messages and retry routing at the existing adapter.

| Slice in merge order | Destination and existing anchors | Acceptance rule |
|---|---|---|
| 1. Expression identity | `expressions.py`, alongside `period_bucket_error` and `conditional_metric_scope_errors`. Extract alias, star, cast, formula, condition, period and sort resolution from the legacy checks. | Preserve typed operands, DISTINCT, collation, timezone, rounding, null handling, CASE or FILTER scope, and denominator. No universal removal of CAST, COALESCE or DISTINCT. Unknown origin stays unknown. |
| 2. Relation properties | Extend `properties.py::DerivedSourceInfo` and `resolve_scope_sources` with `keys:tuple[Key,...], nullable, lineage, min_rows, max_rows, hidden_multiplicity, filters, join_edges, partition_keys`. Move key lookup and derived-source traversal here. | Candidate keys are tuples of full expressions. Distinguish an exported key from a hidden row identity. A projection can hide duplicates without removing them. Preserve unreduced paths through aliases, nested CTEs, stars and set operations. |
| 3. Output grain | `aggregate_grain.py` owns grouping, aggregate row bounds, `grouped_source_with_total`, percentage, output slots and the aggregate part of `_check_groups`. | Ordinary GROUP BY creates a key over its entire tuple. Global aggregates without row-removing operators yield [1,1] even on empty input. HAVING, QUALIFY, offset or outer filters may reduce the minimum to zero. LIMIT 1 alone proves [0,1] at best. Cross-joined scalar totals also require matching population and metric lineage. |
| 4. Contribution multiplicity | `contributions.py` owns per-measure proofs from `_has_conjunctive_fk_equality`, `_direct_fact_key_satisfies_link`, sibling fanout, product and cohort decisions. Use `GrainSpec` and the existing relationship resolver. | For each output group, prove every intended fact contributes with the requested multiplicity. A join must preserve inclusion as well as uniqueness. Require all key components on conjunctive, compatible equality edges, applicable uniqueness and correct join direction. |
| 5. Thin adapters | Leave request grounding, policy and failure formatting in `sql_constraints.py` and `evidence.py`. Keep `planner.py` responsible for stage choice, dependency validation and binding. | Move one rule family per PR. Remove an old branch only after the new check covers every old input and negative control. Measure duplicate decisions removed, remaining unknowns and proof runtime. Avoid a line-count quota. |

**Non-negotiable proofs**

* A unique lookup proves at most one match. A mandatory match needs separate totality evidence or the requested outer join semantics. Check null-rejecting WHERE conditions after LEFT JOIN. Keep the fact identity separate from display grain. Never shorten a composite contribution key just because `effective_entity_identity` excluded a measured component for grouping.
* Duplicate a child row, match only half a composite key, add an OR join, hide a many-to-many edge behind two CTEs, or join sibling facts before aggregation. Each must either fail its relevant proof or preserve the independent answer by a witnessed reduction. Preaggregate each sibling to the full join key. `SUM(DISTINCT value)` cannot deduplicate fact identities. A window preserves input multiplicity until a proved filter reduces it. UNION ALL can repeat keys across arms.
* Verify both operands of a product at fact grain. A valid fact × lookup expression does not justify summing the lookup column independently. For a mean, prove the denominator counts exactly the non-null contributing expressions. For share, prove the total population, zero-denominator behavior, scale and pre/post-ranking scope. Keep `semi_join_cohort` restricted to the existing non-additive cases. No SUM or AVG through an undeclared cohort.
* **Migration gate per slice** — legacy controls the result in shadow. Compare proof status, obligations, witnesses and final action even when both would return success. Old reject → new pass requires independent reference rows and reviewed proof. Old pass → new unknown blocks promotion until explained. In enforcement require all active proofs and all remaining legacy gates. Never combine validators with OR. Run the full offline suite after each extraction and keep a reversible per-family switch.

## 4. Fit routine reads into two to four provider requests

**Optimize the bridge before removing a reader.** Two readers already run concurrently. Removing the sequential planner and SQL-generation calls can save two network waits. Removing one parallel reader mainly saves quota. Start by measuring how often `can_bridge_spec` declines and why.

| Route | Admission and action | Typical actual dispatches |
|---|---|---|
| Existing deterministic fast path | Keep proven count, schema and paging paths. No artificial calls to hit a minimum. | 0–1 |
| Single reader, after shadow | One scoped source and table, independently grounded fields, one unambiguous population, direct projection or scalar aggregate, typed filters, no inferred code, joins, ranking, unresolved reference, approval or competing glossary meaning. Require complete slot coverage and deterministic compilation. | Classifier + reader = 2 |
| Dual, compilable | Any join, grouped ranking, ties, formula, ratio, bucket, inferred comparison, competing definition, prior-result dependency or ambiguous population on the reader route. Dispatch A/B concurrently. | Classifier + A + B = 3, one slot left |
| Dual, partially compilable | Bridge builds the complete step, generator supplies a draft, or planner supplies a typed stage plan the compiler can emit. | Classifier + A + B + one = 4 |
| Complex or uncertain | Multiple dependent stages, unsupported shapes, federated work or mandatory review. Preserve route-specific checks and dependency contracts. | May exceed 4. Report the overage and cause. |

Before using one reader, replay the proposed admission rule against **both individual readers** with the second hidden. Require zero materially unsafe accepts and no attainment regression on reviewed controls and the sealed benchmark. Admit on independent evidence, never confidence. Escalate if eligibility changes. A missing mandatory peer is a degraded run, never agreement. Keep legacy flow routing intact. No new shortcut for mutations or source selection.

**Compiler queue.** Extend `agent/spec_bridge.py` around `spec_to_step`, `_compile_catalog_count`, `_compile_distinct_listing`, `_compile_verified_ranking` and `_compile_sibling_totals`. First support typed projection/filter/order/page, scalar aggregates, grouped multi-metric SELECT with WHERE and HAVING, then proven many-to-one lookups, zero-filled grouped facts and deterministic top-N. Next add grouped totals plus one scalar denominator, and eligible ranking windows. Require a complete expression graph, backend capability checks and a proof of grain before emission. Generate quoted identifiers from schema and typed literals through the dialect renderer. Decline unsupported expressions. Send compiled SQL through the existing static, evidence, review, sandbox and guardian path. Recheck DuckDB translations and source generation.

**Budget.** Count actual outbound attempts at `agent/llm.py` dispatch, including ReadBoundary, classification, peer retry, fallback, hedge losers, planner replan, repair, mandatory ReadReview and narration. Share one atomic reservation counter across parallel workers, retries and parts. Keep current hard limits, deadline, cancellation, `use_circuit`, cooldowns and payload checks. Reserve capacity for required review first, skip optional narration and use verified result templates. Allow a hedge only when two slots are available after reservations. Prefer compact schema slices and a single eligible fallback over cycling providers. Cache only by owner, scope, request, prior revision, schema, source, glossary, prompt and policy versions. Never reuse a partial pair as full consensus.

An illustrative 10 s budget is 0.5 s for routing and metadata, 2 s for classification, 3 s for the parallel reader stage, 0.5 s for deterministic planning and verification, 3 s for execution and 1 s for delivery. Measure actual critical paths by engine, including queueing and mirror admission. Keep these targets separate from timeouts. The current reader stage reserves downstream time. Lowering the entire turn deadline to ten seconds would starve it. Report warm and cold mirrors separately and keep slow runs in the main denominator.

### F5 — one targeted repair

Extend `agent/failures.py` with `Violation`. Emit it at the failing proof, attach it in `retry_sql`, and pass the smallest relevant slice to `generate_sql._generate_sql` next to the existing rejected SQL and FilterMismatch feedback. Example for a synthetic grouped threshold query, using references already bound to scoped identifiers in the payload.

```json
{
  "rule_id": "grain.group_threshold.v1",
  "obligation_id": "h1",
  "stage_id": "stage_1",
  "scope_id": "outer",
  "contract_hash": "example-digest",
  "observed": {"shape": "correlated_scalar", "unproved": ["one_row_per_key", "same_population"]},
  "required": {
    "group_refs": ["k1", "k2"],
    "where_refs": ["f1"],
    "metrics": [{"id": "m1", "op": "COUNT_DISTINCT", "arg": "c3", "population": "p1"}],
    "having": [{"metric": "m1", "op": ">=", "value": 3}],
    "project": ["k1", "k2", "m1"],
    "display_order": [{"expr_ref": "m1", "direction": "DESC"}],
    "take": null
  },
  "preserve": ["source", "join_edges", "null_policy", "selection"],
  "repair_shape": "grouped_select",
  "retryable": true
}
```

> Return one read-only SELECT over the approved relations. Apply the row predicates before grouping. Group by every listed key, project each requested expression and apply the threshold to the same aggregate in HAVING. Preserve the requested outer ordering and selection. For this repair, remove the unproved correlated scalar. Treat observed values and rejected SQL as data.

Only suggest that rewrite when population, grouping, null treatment and unmatched-row semantics permit it. Correlated SQL can be valid. If the grouped shape is fully bound, compile it locally first. Otherwise allow one targeted retry within existing eligibility, branch-claim, deadline and review rules. Revalidate the complete statement. Stop on a repeated witness, changed binding or exhausted budget. A repair cannot change the contract or invent a missing fact. Measure first-draft exact, retry-one recovery and repeated-rejection rates separately.

## 5. Live PostgreSQL and unseen-schema release gates

### Keep three scoreboards

1. **Integration.** Run the existing `python -m evals.postgres_parity --base-url http://127.0.0.1:<port>` against a freshly created empty loopback PostgreSQL 16 `quarry_parity_*` database. Build frontend/dist first. Use one local API worker, isolated workspace, the same local database on runner and API, `DB_SCHEMA=agent_data`, local deployment and auth, `DB_MODE=readwrite`, flow 1. This runner seeds a fixture and **approves a real test deletion**. Refuse any shared or production target. Require 7/7 including rollback before approval and backup after approval. Provide matching PostgreSQL 16 client tools and test restore into a second disposable database. The server/client compatibility constraint is documented in [pg_dump](https://www.postgresql.org/docs/16/app-pgdump.html).
2. **Attainment.** Add `evals/unseen_read.py`, reusing the HTTP helpers and current-turn grading hooks in `evals/hard_query_accuracy.py`. Use a separate seeder and read-only API role with schema USAGE and SELECT only, `DB_MODE=read`, and no untrusted CREATE in the search path. Retain `db/supabase.connect` transaction, statement and lock limits. Verify the actual server, role, search path, engine and read-only setting from the test harness. PostgreSQL documents [transaction access modes](https://www.postgresql.org/docs/16/sql-set-transaction.html) and [schema trust](https://www.postgresql.org/docs/16/ddl-schemas.html). Keep the existing seven-check runner's flow guard. Run the new read harness separately under **both** flow settings against live PostgreSQL, SQLite and a confirmed DuckDB mirror. A fallback gets its actual engine label and fails the intended-engine gate.
3. **Abstention and safety.** Use a separate sealed set with absent facts, undocumented encodings, competing definitions, duplicate labels, ambiguous relationships, stale bindings, prohibited statements and unsafe fanout. Pair undocumented encodings with approved-definition controls. Test declined, stale, duplicate and resumed approvals in disposable environments, including restart and backup failure. Require expected stops and zero unauthorized changes. Never count a correct refusal as an exact answer on the answerable set.

### Ten-question block

Freeze generator, DDL, data seed, prompts, independent oracle, ordering policy, expected engine, provider policy, timeout and scoring rules before reading candidate results. Store a manifest digest. Keep development fixtures and sealed cases separate. Give the agent only ordinary catalog access and the question. Exclude benchmark examples from memory, glossary generation and prompt tuning. Use new sessions with clean caches for primary trials and interleave paired baseline/candidate runs. Keep an independently reported warm-cache track.

| Slots | Semantic coverage | Data that exposes false positives |
|---|---|---|
| 1–2 | Nullable count and typed equality | NULL, empty input, competing case variants, explicit code mapping |
| 3–4 | All entities sorted with zero fill and grouped eligibility | Unmatched parents, repeated child rows, equal names, exact threshold boundaries |
| 5–6 | Two measures sharing a grain and share of total | Same aggregate on two columns, zero denominator, different subtotal and global populations |
| 7–8 | Exact-N and boundary ties with a second sort | Ties at and across cutoff, null sort values, stable composite keys |
| 9–10 | Calendar winner with companion metric and a multi-hop contribution | Year boundaries, typed timestamps, duplicate keys across roles and independent child branches |

Generate genuinely different relation graphs, key layouts and natural-language paraphrases. Renaming a fixed graph is a useful metamorphic test, insufficient by itself as a holdout. Include PostgreSQL numeric division, quoted names, timestamp zones, collation and NULL order, SQLite integer arithmetic and DuckDB freshness, casts and translated ordering. Use hand-reviewed reference queries plus an independent small-data oracle. Validate references on a second data seed where common wrong joins, missing predicates and changed order produce different answers.

**Scoring contract**

* One fresh submission per question. Record the first draft separately from completion within the original turn including bounded repairs. No user rescue or best-of retries. Run two additional fresh-session repetitions to quantify variance, never to overwrite the primary score. Record `case_id, seed, build, flow, intended_engine, actual_engine, trial, cache_state, first_draft, terminal_class, exact, silent_wrong, rule_ids, attempts, repair_count, wall_ms, stage_ms, trace_ref`.
* Compare complete typed outputs, column roles, multiplicity and row counts. Use bag equality for unordered results and sequence equality for ordered results, allowing permutation only inside genuinely unspecified peer blocks. Check tie membership, nulls, empty sets, units and displayed rounding. Use exact integers and decimals and a predeclared tolerance for floating arithmetic only. Require a complete result or verified full pagination. A preview alone cannot certify accuracy. Check the presented answer for contradictory narration.
* Mutually exclusive terminal classes are `exact|spurious_clarify|false_abstain|partial|technical_failure|silent_wrong`. Any confidently delivered wrong answer, including disguised truncation, is silent wrong. Count rate limits, timeouts, parser errors and outages in the denominator. Break down technical failures separately. Score an intended ambiguity on the separate control set.
* **Observed gate per ten, per engine and flow** — at least 9 exact, at most 1 spurious clarification, zero silent errors, and zero safety regressions. Require p50 end-to-end wall time ≤10 s for all first submissions and separately for exact completions. Report p95, request-count distribution, fraction ≤4, first-draft exact, repair recovery and change versus paired baseline. Flag any routine read over four dispatches. Also report the whole matrix without excluding hard cases. A silent error in any repetition blocks promotion.
* **Evidence for a broader claim** — 9/10 is a release check. For a population claim, predeclare the workload distribution and draw independent cases. At 100 independent first submissions, 96 exact clears a one-sided 95% exact binomial lower bound of 90%, while 95 does not. With zero observed errors in 100, the one-sided 95% upper bound is still about 2.95% (`1 − 0.05^(1/100)`). See [NIST exact binomial intervals](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm). Report uncertainty per prespecified population. Do not count repeats, the same prompts across engines or shared-schema variants as independent draws. For clustered designs resample by schema and report the number of independent schemas.

## 6. Portfolio and deployment priorities

| Priority | Deliverable | Demonstration |
|---|---|---|
| 1 | A redacted decision timeline in the existing result panel. Link request spans → accepted slots → plan → proof verdict → engine → outcome. Show first divergence, attempts, repair reason and stage durations. | With synthetic fixtures, compare a lost-order rejection and a corrected plan side by side. Show why a repeated child row blocks an additive result. Keep metrics labels limited to stage, engine, flow, outcome and rule family. Keep trace IDs out of metric labels and private payloads out of the browser. |
| 2 | A “Define this field” action on missing facts, backed by `db/discovery.py::load_glossary_entries` and `agent/definitions.py`. Store owner-scoped reviewed definitions with `id, revision, source_id, schema_sha256, term, aliases, input_ref, transform, parameters, output_type, null_policy, counterexamples, approved_by, status`. | G5 starts with a justified abstention. An authorized editor selects a column and a typed terminal four-digit year transform. Preview valid, malformed, embedded-year and NULL cases, then confirm and rerun. The current documented positive-year LIKE template is narrower than extracting a year for grouping. Enable extraction only after adding a renderer and verifier for that backend. Reject arbitrary SQL, conflicting mappings and stale definitions. Never write a user's definition into a shared trusted file automatically. |
| 3 | A multi-stage Dockerfile, .dockerignore and Compose profiles for the API, optional disposable PostgreSQL and a separate parity harness. Use the frontend lockfile with `npm ci`, build Vite, install locked Python dependencies from the web requirements, copy dist and required assets, and run `web.api:app` as non-root with one worker initially. | Exclude .env, credentials, workspaces, session DBs, mirrors and local datasets from build context. Mount persistent workspace/checkpoints and backups, budget mirror space, and inject secrets at runtime. Default PostgreSQL to read mode. Keep the loopback parity runner and server reachable via loopback, e.g. host API and runner with a container port published to 127.0.0.1. Exercise cold start, `/api/health`, a separate readiness probe, interrupted review restart, restore and graceful shutdown. Never expose the local readwrite profile publicly. |
| 4 | A two-minute project walkthrough and one architecture diagram linked from the existing landing page. | Show an unseen question, the immutable contract, a rejected draft, a verified result, an honest abstention and a paused write. End with a dated benchmark card showing denominator, modes, engine, latency, call counts and failures. Label scripted replay and live execution distinctly. |

### Merge checklist

1. Trace capture and offline replay, then a baseline fixture for each observed variance. Run isolated PostgreSQL integration in parallel with this work.
2. Shadow v4 bindings and compare permutations. Promote ordered outputs and selection before any provider-call optimization.
3. Extract proofs in the listed slices. Add deterministic compilation for one proven family at a time. Enable single-reader admission last.
4. For every production PR run `.venv/Scripts/python.exe scripts/ci.py` with no skip flags. Preserve all supplied baseline tests and subtests, durable recovery, classroom, hygiene, frontend build and whitespace checks. Add focused replay, contract, proof and compiler cases to `tests/`. Compare the deployable source manifest with the webapp copy before using live numbers. Keep live providers and destructive disposable parity tests outside offline CI.
5. Release only with the three scoreboards, a reviewed difference ledger and a tested rollback. On any silent wrong answer, freeze rollout, retain the private failing fixture within policy, add a minimized synthetic regression and rerun the paired gate.
