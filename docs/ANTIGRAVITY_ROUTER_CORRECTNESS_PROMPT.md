# Antigravity prompt for Quarry DB join inspection correctness

Work in `D:\DATA_SCIENCE2.0\Projects\Text_to_SQL`. Read `docs/ASTRA_READ_RELIABILITY.md`, `docs/ASTRA_ARCHITECTURE_BRIEFING.md` and `docs/QUARRY_INTELLIGENT_ROUTER_DESIGN.md`. Inspect the actual working tree first. Preserve unrelated edits. Keep `QUARRY_FRONT_DOOR=off` by default and do not enable it in a running service. Fix the following release blockers with regression tests first. No schema names, specific utterances or benchmark exceptions in application code.

## Reproduce before editing

Run fresh LangGraph turns with an in-memory checkpointer, disposable SQLite workspace and a model double that records and rejects unexpected calls. Exercise both `QUARRY_NEW_FLOW=1` and `0`. For the following reproductions set `QUARRY_FRONT_DOOR=on` and `QUARRY_INSPECTION_CAPS=metadata,join_profile,grain_example` in tests only. Use `tests/test_front_door.py` for the API version. Compare to independent direct SQLite queries on the same fixture.

```sql
CREATE TABLE teams(id INTEGER PRIMARY KEY, code INTEGER);
CREATE TABLE tasks(id INTEGER PRIMARY KEY, team_id INTEGER REFERENCES teams(id), flag TEXT);
INSERT INTO teams VALUES(1,10),(2,20),(3,30);
INSERT INTO tasks VALUES(11,1,'yes'),(12,1,'no'),(13,NULL,'yes');
CREATE TABLE rooms(room_no INTEGER PRIMARY KEY);
CREATE TABLE chairs(chair_no INTEGER PRIMARY KEY);
```

Ask “How many rows will teams <join expression> return?” Use the declared relationship `teams.id = tasks.team_id` when no other key is specified, except for CROSS. These are observed graph results in both modes. Each numeric answer was marked `done` with zero model calls.

| Join expression | SQLite count | Observed |
|---|---:|---|
| LEFT JOIN tasks | 4 | 4 |
| LEFT OUTER JOIN tasks | 4 | 5, FULL |
| RIGHT OUTER JOIN tasks | 3 | 5, FULL |
| INNER JOIN tasks ON teams.id = tasks.id | 0 | 2, used FK instead |
| INNER JOIN tasks WHERE tasks.flag = 'yes' | 1 | 2, omitted filter |
| CROSS JOIN tasks | 9 | 9 |

Additional graph failures to lock down

- “Show me the teams.code and tasks.flag columns from teams INNER JOIN tasks.” returned an INNER count of 2. Preserve the projection and return the two requested columns through the verified read path.
- With `selected_context={"demo":["teams"]}` and `selected_tables=["teams"]` in database `demo`, the LEFT count still used tasks and returned 4. Ask to expand scope before using excluded tables. Table selection and database authorization are distinct obligations.
- “How many rows will rooms INNER JOIN chairs return?” produced a `clarify` proposal yet ended as `done` with metadata. Require a real clarification and zero data statements.
- The successful LEFT profile produced SQL and rows with no guardian report and `data_statements=0`. A normal single-table count with the router off reported a guardian report and one statement. Count actual attempts in the shared execution layer.

## Implement in order

1. **Require complete intent before admission.** In `agent/front_door.py` parse the most specific join phrase as one span. Generic OUTER must never consume LEFT OUTER or RIGHT OUTER. Require an explicit inspection goal and exactly the supported roles. Preserve table orientation. Represent and account for every material clause. If ON, USING, WHERE, projection, grouping, additional joins, prior-turn constraints or mixed operations cannot be represented and proven, hand the original request intact to the existing protected flow. Never infer a replacement predicate or default to LEFT when intent is unresolved. A common column name alone is a hypothesis. Preserve the zero-call path for unambiguous supported counts.
2. **Bind and enforce scope before discovery.** In `agent/nodes/intent.py`, `db/discovery.py` and `agent/nodes/inspect_env.py`, filter authorized database IDs before opening catalog entries. Restrict table candidates to the checked scope, revalidate the bound source, generation and keys at execution, and clarify stale or conflicting selections. In on mode dispatch only enabled, fully resolved `decision=admit` jobs. Wire clarification through the existing clarification state. Keep shadow passive. Report typed failure or cancellation on errors. Never mark a failed probe done.
3. **Separate execution from rendering.** Follow `agent/routing.py` and `agent/graph.py`. Move data execution out of `agent/nodes/respond.py::_run_inspection_response` into the existing guarded read pipeline. Preserve SQLGlot, read-only access, sandbox, guardian decisions, result review, deadlines, cancellation, statement accounting, trace/replay and HITL. Keep metadata-only replies free of data probes. Use the existing supported backend path or decline unsupported inspection. Never route a PostgreSQL session through SQLite.
4. **Verify the exact job.** Pass bound role and key pairs and supported predicates into `agent/verification/inspection.py`. Require exact histogram arms, tags, group keys, comparison semantics and null handling. Keep the join type tied to reduction and rendering. Test altered keys, missing composite components, altered tags, extra arms, missing filters and incorrect reduction. Reject unverifiable SQL before executing it. Preserve existing fanout and multiplicity proofs.
5. **Prove the fix.** Run graph and FastAPI tests with off, shadow and on under both flow flags. For unsupported shapes assert original-request handoff, then use a scripted downstream read to check the actual requested result. Include randomized identifiers, reversed roles, empty inputs, nulls, repeated keys and composite FKs. Check result rows, column labels, wording, status, SQL attempts, guardian outcomes and call counts. Require zero wrong completed answers, no out-of-scope reads and unchanged off/shadow behavior. Run `.venv\Scripts\python.exe scripts/ci.py` and report actual results separately from live tests. No live credentials or provider calls needed for these regressions.

## Delivery

Report failing then passing tests, changed files, known gaps, flag settings and rollback. Keep rollout disabled pending review. The adjacent `SRK Sir Requirerements\webapp` copy lacked `agent/front_door.py`, `agent/verification/inspection.py` and `db/join_probes.py` at review time. Its `config.py`, `agent/nodes/intent.py` and `agent/nodes/respond.py` differed by file hash. Recheck and provide a source-only synchronization plan. Leave that separate copy, credentials, workspaces, databases and sessions untouched.
