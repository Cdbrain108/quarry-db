# Quarry read reliability

Engineering follow-up to [the December 19 briefing](ASTRA_ARCHITECTURE_BRIEFING.md). This document separates changes in the source checkout from the longer migration. The webapp in the adjacent project has its own code and data.

## Findings and implemented changes

The main failure was loss of information between stages. A request could lose a whole metric before the readers saw it. A later default could invent a row limit after both readers had agreed. The SQL verifier then had to reconstruct intent from incomplete evidence.

| Case | Evidence and change | Boundary that still applies |
| --- | --- | --- |
| Q1 | Both stored readers had a null limit. One reader's tie policy caused a later default to introduce a winner. Full-population requests now preserve the complete list, with explicit checking of descending product order, zero fill and unmatched rows for the supported plan. | A single-winner product still needs a proved order and window. A different sum, missing zero fallback or a cap on a complete report fails. |
| Q2 | A grouped CTE can keep its grain through a cross join to a global sum over that same CTE. Percentage checks bind the displayed metric and the total. | A grouped, filtered, windowed, limited or unrelated helper does not qualify. A limit of one gives an upper bound only. |
| Q3 | Requested output kinds survive splitting and planning. A two-source mean of a numeric product can use the declared many-to-one edge and SQL lineage when product metadata is absent. | A parent-only sum, a disjunctive join, extra fanout or a nullable count denominator cannot use this proof. Arithmetic safety does not establish the business definition of a measure. |
| Q4 | Both saved readers used a positive threshold on the same nullable score. One supplied an extra null exclusion. A positive count excludes all-null groups, and every aggregate in this proof ignores the same null input. | Preserve prior-turn restrictions. A zero threshold, different input, formula or different distinct count needs separate evidence. |
| Q5 | The saved sample contained only one code. Repair now reports the attempted literal and looks up the required spelling using scoped evidence. A SQLite cache miss can use one budgeted, cancellable inspection on the first retry. | Samples are untrusted and non-exhaustive. An unrelated spelling cannot establish a synonym. No additional model call is introduced. PostgreSQL uses cached evidence. |
| Q6–Q7 | The null-count control and missing-fact abstention remain controls. | Never infer a missing external fact from a related table. |
| Q8–Q9 | The saved states held only parts of the requests. The full questions now retain the count and average together. The final SELECT must expose each recognized output separately. | A count used only for sorting, eligibility or as the denominator of an average cannot satisfy a requested count column. |
| Q10 | One stored reading grouped by labels alone. The other supplied complete keys for both participants. The explicitly named pair now retains both identities in either reader order. | Equal names do not imply equal entities. Ambiguous pair names, partial keys and explicit alternative grouping cannot use this alignment. |

Failed data reads now carry a separate `failed_spec` when a specification exists. The successful prior-run `spec` and validated SQL fields remain unavailable on failure. This is a diagnostic improvement. A turn that fails before reconciliation can still lack a specification.

## What was verified

The checks below use saved reader states, scripted model outputs, and read-only SQL. They do not measure fresh model attainment.

* Replaying Q1, Q4 and Q10 in both reader orders produced the intended group keys and limits. Q1 also passed a scripted planner and static SQL check in both orders.
* SQLite and DuckDB agreed on all three Q2 category totals of 729, 510 and 340 and their shares of 1,579. The combined April query returned six distinct products and a mean of 138.50 on both engines.
* On the IMDb mirror the two Q4 formulations agreed on all five genres and scores. The Q5 draft using the long spelling was rejected. The repair payload included the attempted value, the required code and both observed codes. Q6 counted 321,024 null scores.
* On the MovieLens mirror, the direct genre join and an independent per-movie aggregation agreed on all five averages and counts across 32,000,204 ratings. Two year extractions agreed on 2016, 1,918,739 ratings and a mean of 3.53644086.
* An additional local probe generated ten renamed schemas. Four positive and negative controls per schema passed with each of the SQLite, DuckDB and PostgreSQL SQLGlot dialects. Twenty positive executions matched between SQLite and DuckDB. No PostgreSQL server was used.

Both full suite runs reached 1,396 passing tests plus 27 subtests per flow before the final product display-order correction. The durable review suite passed 22 tests. The classroom oracle, hygiene checks, frontend build and whitespace checks passed. After the correction, 161 focused tests passed in each flow, including the added all-groups planner case. The focused set comprises `test_astra_read_contracts.py`, `test_product_winner.py`, `test_request_splitting.py` and `test_mission5_reconcile_polish.py`.

Reproduce the checked-in controls with `.venv/Scripts/python.exe -m pytest tests/test_astra_read_contracts.py -q`. Run the full offline gates with `.venv/Scripts/python.exe scripts/ci.py`. The saved sessions and large database mirrors are local evidence and are unnecessary for those tests.

## Migration plan

The current implementation keeps the dual readers, legacy verifier and provider router. The following stages describe how to retire duplicated decisions without bypassing existing checks. Line counts are planning estimates for focused modules.

1. **Record decision inputs.** Extend `web/session.py` and `agent/telemetry.py` with a versioned read trace. Capture request and clarification boundaries, source and schema fingerprints, metric slots, both normalized readers, selected contract, rejected SQL, rule IDs, decision, attempts and elapsed time. Keep database samples and credentials out of general logs. Store the minimum replay fixture under the session's existing access controls. Require deterministic replay of each saved decision without a provider or database connection, targeting under one second after import.
2. **Make the output contract authoritative.** Extend `agent/intent_ir.py` and `agent/metric_outputs.py` to represent each output's expression, source, population, group key and request span. Model ordering separately from row selection. Retain a request as one result when its fields share a grain or explicitly depend on that result. Preserve separate operations for independent outputs, source changes and mutations. Have `agent/nodes/reconcile.py` call a pure comparator in `agent/contracts/equivalence.py` of roughly 300–500 lines. Run the old and new decisions side by side until differences have reviewed fixtures.
3. **Unify relational proofs.** Expand `agent/verification/aggregate_grain.py`, `properties.py` and `contributions.py` into modules of roughly 300–600 lines each. A scope exports its keys, nullability, minimum and maximum row bounds, output lineage and contribution keys. A projection can hide an identity without changing multiplicity. Grouping creates a key. A lookup preserves fact multiplicity only when conjunctive equalities cover a unique target. A global aggregate yields one row unless a later operation can remove it. Track every path through aliases, stars, nested CTEs and set operations. Keep unknown multiplicity unresolved. Remove duplicated checks from `agent/evidence.py` and `agent/sql_constraints.py` one proof at a time after negative controls pass.
4. **Reduce model work.** Use one reader for fully bound low-risk reads only after shadow verification. Request the second reader for ambiguous identities, competing definitions or uncertain populations. Compile supported shapes deterministically. Reserve a planner call for multi-stage work and a repair call for a specific failed obligation. Count retries and hedges against the same request budget. Retain provider cooldowns and payload limits. Aim for two to four calls. Keep safety, source selection, approvals and write execution independent of this policy.
5. **Gate rollout.** Compare exact rows, duplicate counts, ordering, ties, empty sets and honest abstentions against independent references. Include renamed tables, duplicate labels, missing relationships, null inputs, repeated child rows and adversarial derived joins. Run both flow modes, durable recovery, classroom checks, frontend build and hygiene before promoting a change. On fresh unambiguous ten-question sets, target at least nine exact results, at most one spurious clarification, zero silent wrong answers, median latency at most ten seconds and at most four model calls per question. Report every trial, including outages.

### Safety invariants during migration

* A sample match never proves uniqueness, a missing concept or equivalence between arbitrary literals. Case folding must match the backend's actual collation and the requested comparison.
* A scalar helper must contribute exactly one row to preserve the population. A window, HAVING clause, offset or empty input to a limited query can invalidate that claim.
* A full key must survive every contributing join. A CTE wrapper cannot erase repeated rows. Undeclared cohort links remain unsuitable for additive measures.
* Preserve the requested identity, time bucket, null treatment, order, ties, limit and offset through planning and final projection. Test SQLite integer division and date functions, DuckDB translation and mirror freshness, and PostgreSQL typed casts and null ordering separately.
* Never replay a failed read as a successful result or a diagnostic trace as an approval. Sandbox writes, guardian checks, approval identity and durable resume remain mandatory.
