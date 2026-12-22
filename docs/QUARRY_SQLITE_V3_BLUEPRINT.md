# Quarry DB · SQLite and DuckDB architecture review and implementation plan

**Decision for v26-merge · 11 December 2026.** First make a rejected DuckDB plan cheap and visible. Next make the meaning of a read durable and executable. Then make every edit and approval refer to that same versioned meaning. These changes target different failures. Buying more model calls would leave all three in place.

**Release contract.** A turn returns verified rows, a specific clarification, a recoverable infrastructure status, or an explicit unsupported request. An active turn has 25 seconds including queueing. Human waiting consumes zero active seconds. A write has an authenticated, database-scoped authority path independent of the model. Language coverage, answer accuracy, safe abstention and availability have separate denominators. No finite test suite establishes correctness in every human language.

## 1. Evidence and priorities

| Evidence | What it establishes |
|---|---|
| Inspected working tree on `v26-merge`, HEAD `82f5363`, with staged, unstaged and untracked files | The findings below concern the files on disk. HEAD by itself cannot reproduce this review. Before benchmarking, archive the candidate diff and untracked source manifest, dependency versions and fixture signatures, excluding credentials and data. |
| User's merge01 and merge02 summaries | 10/15 and 13/15 hard cases. In merge02 M2 fell from a DuckDB binder error into a 22,235 ms SQLite run. M5 disagreed on threshold count vs displayed measure. Zero wrong SQL in that run is separate from availability. The failing engine SQL and binder message were not supplied. |
| [V2.6 patch tracker](V26_PATCH_PLAN.md) | Records a different 14/15 run (T5 turn two) and 855 passing tests in each mode. These are historical run reports. During review, a temporary CI configuration restricted collection to `tests/`, disabled dotenv and used a dummy model credential. The mode-1 run showed failures before interruption; their causes and the final count are unknown. The original CI script was restored when the task was narrowed to planning. |
| Local import of the eval registry | Default holdout has **9 cases / 9 question turns**. Challenge has 5/5, calibration 5/5, press 6/6, rehearsal 5/6. Total 30 cases / 31 turns across named suites, including calibration. Calling all of those a 40-question blind evaluation would overstate coverage. |
| Local venv | Python 3.12.10 and DuckDB 2.0.1. The separate SQLite LangGraph checkpointer module is absent. Pin and exercise a compatible package in the durability phase. |
| Review verification | All six embedded Python blocks compiled. The IR, cross-engine count/ordering, semi/anti-join, unsupported-clause refusal, DuckDB binder recovery/failure and circuit admission examples ran locally. The durable-saver snippet was syntax-checked only. No live-model benchmark was run for this review. |

**Priority order.** P0: expensive engine fallback, stale/replayed write authorization, and restoring a review with no executable checkpoint. P1: reader equivalence that drops material grain, scope or count constraints, provider contention, and language-dependent evidence loss. P2: broaden operator and language coverage once the system can reliably discriminate wrong answers, correct clarifications and infrastructure failures.

### What the 17 graph nodes actually do

Registration and edges are in [graph.py](../agent/graph.py) and [routing.py](../agent/routing.py). A bridged spec skips the planner LLM but still proceeds through SQL generation and checks. Each row identifies an owning node and a specific change or invariant to preserve.

| Node | Current behavior and exposure | Planned disposition |
|---|---|---|
| intent_check | English matching for catalog actions, create and count candidates precedes model intent. Splitting and reference resolution can commit to a scope before grounding. | Classify an utterance into typed actions and candidate prior-run IDs. Require a grounded target and per-action authorization. |
| inspect_env | Loads live metadata, discovers sources and records the run fingerprint. Ambiguous references can be selected by number, substring or overlapping words. | Start with authorized IDs, validate selected context on every resumption, cache a versioned catalog. Only present accessible candidates. |
| dual_interpret | Two parallel structured readers share a sliced pack. On a miss, inline profile preparation requests up to 1.5 s before the reader deadline is allocated. Both get the same base call count. | Precompute profiles off-turn. Admit each call against one atomic quota; separate reader evidence from policies. |
| reconcile_node | Validates column names and compares dictionaries. A single valid reader can continue. Group normalization can treat a key and a non-unique label as equivalent and uses key **intersection** in a composite-key test. Order comparison can ignore a missing order. Numbered conflict text does not itself populate definition choice objects. | Compare typed population, operators, exact grain, thresholds, projections, order and ties. Require full-key evidence. Return stable structured alternatives with localized explanations. |
| planner | A fallback model produces steps. Code contains grouped median patterns, demo revenue and order-value bindings. An unrequested aggregate can enter before SQL generation. | Compile supported reads directly from verified IR. Keep legacy reads behind a measured fallback during migration; never promote them to the compiled class. |
| clarify | Definition choices have a resolver. Other replies become strings in clarification history. A new create-database request has a special pivot. With a healthy environment the next edge goes to planner. | Send choices and text to the same typed edit and re-grounding path. Scope changes trigger inspection. |
| prepare_sandbox | Chooses a copy or a direct read/other special preview, and captures source state for actions. Copying a large source competes for the turn budget. | Admit expensive preparations before starting. Reuse the verified read-only snapshot; keep write rehearsal separate with a deadline and cleanup ownership. |
| generate_sql | Consumes plan steps, schema and attempts; error retries re-enter the generator. A direct spec bridge still leaves an extra translation. | Remove this model call for compiled reads. Retain tightly gated generation for existing unsupported paths until parity. |
| static_check | Risk/AST/request checks plus SQL constraints catch bad grain and extra effects. English qualifier matching can reject valid translations. | Preserve structural checks as an independent backstop; enforce request coverage using typed clause IDs. |
| review_read | Single-step requirements trigger lineage checks and another model call. The fragment test accepts token-set containment as well as actual fragments. Token presence cannot prove join direction or scope. | Tie each required clause to an operator and base-column lineage. Use a model only to resolve a genuinely missing interpretation before execution. |
| sandbox_run | Executes previews and advances steps. Direct-read execution reaches OLAP via the sandbox. Generic errors can send work back for SQL repair. | Distinguish semantic, bind, unavailable snapshot, deadline, cancellation and fatal categories. Retry only a repairable class, once under the same budget. |
| review_result | One deterministic review of preview rows, plus optional empty-filter isolation. The SQLite isolation call receives no turn deadline at this call site. A limited preview cannot prove uniqueness across the result. | Prove uniqueness in the DAG; use small, deadline-bound diagnostic probes. A legitimate empty result remains a valid answer. |
| risk_gate | Evaluates guardians; volume escalation parses effect strings. Default confirmation policy includes destructive operations and revisions, rather than every ordinary write. | Use typed effects from execution, explicit policy per write class, and preserve existing stronger gates during migration. |
| confirm | Hash includes target, backend, step SQL, effects and revision. Graph checks hash/revision when supplied. Local string decisions use English sets; an ordinary rejection can prompt for changes. Revision limit can turn an edit into cancellation. | Bind the complete preview and a single-use intent to an authorized owner. Give rejection, discussion, edits and pivots distinct transitions. |
| execute_real | Reuses read previews; passes write approval, source fingerprint and expected effects to the backend. A crash after commit but before graph acknowledgement creates an ambiguous replay window. | Revalidate at commit. Make each database effect recoverable by an operation ID; retain backup and drift checks. |
| advance_subrequest | Shares the active budget across subrequests, resets many fields manually, drops sandbox and clears prior-run state. | Persist parent/child action IDs. Reinitialize typed local state from defaults, carry only explicitly resolved dependencies. |
| respond | Renders success, clarification, abstention and failures; some paths spend a best-effort model call. Run history can later become reader input. | Render from verified typed results and localized templates; zero calls for grid narration under pressure. Store evidence and scope separately from prose. |

Other cross-cutting evidence:

- For more than 12 tables, the schema slicer uses ASCII tokens, English stopwords, plural stripping and lexicographic fallback when scores are zero. A useful table can disappear from both readers' packs. `routing._uses_deterministic_fast_path` refers to ratings, tags, English ranking patterns and grouped medians. `routing._visible_schema` can return the whole schema on an empty selection match. Table selection and access control need independent checks. [Schema slicer](../agent/profile_slice.py) · [Routing](../agent/routing.py)
- TaskSpec is already Pydantic-validated. The loss of structure happens in fields such as formula/order text, in dispatch through dictionaries and in the prompt instruction that puts a HAVING threshold in the restatement. The bridge can return source prose when it fails to locate an exact quote. Neither reader agreement nor quoting the entire request proves a binding. [Reader contract](../agent/spec_schemas.py) · [Reader prompts](../agent/nodes/dual_interpret.py) · [Spec bridge](../agent/spec_bridge.py)
- The structural baseline is worth keeping: branch checks inspect actual joins, row-product operands and complete keys. Key-probe caching includes WAL state; SQL guards, write rehearsal and source drift checks provide independent defenses. Move meaning out of phrase matching while continuing to run these checks against emitted SQL. [SQL constraints](../agent/sql_constraints.py) · [Relationship proofs](../db/relationships.py) · [SQL guard](../safety/sql_guard.py)

## 2. Target workflow and meaning contract

```mermaid
flowchart LR
    U[Utterance or UI event] --> C[Authorized catalog and conversation snapshot]
    C --> R[Multilingual candidate interpretation]
    R --> V[Resolve identifiers, values and clause evidence]
    V --> Q{Unique supported meaning?}
    Q -->|material alternatives| H[Clarify a particular slot]
    H --> C
    Q -->|missing fact| A[Explain missing evidence]
    Q -->|read| D[Typed analytical DAG]
    D --> P[Prove grain, lineage and scope]
    P --> E[Bind and execute on admitted engine]
    E --> O[Validate and persist result]
    Q -->|mutation| W[Guarded write plan and dry run]
    W --> F[Review exact diff under write policy]
    F -->|edit| C
    F -->|authorized| X[Revalidate and commit once]
```

**Grounding protocol.** Ingest a versioned catalog of table/column IDs, ordered keys, declared or verified edges, type/storage-class summaries, units, time roles, glossary formula IDs and aliases. Precompute multilingual retrieval representations and value indexes in a background job. Search authorized table and column names, glossary aliases, character n-grams and multilingual vectors, then expand verified join paths. Fuse ranks; preserve competing paths such as supplier nation and customer nation. Never let retrieval score authorize an identifier or value. A local encoder is optional; exact catalog/alias retrieval and bounded clarification must work when it is unavailable.

Preserve original UTF-8 text, positions and locale. Normalize Unicode and casefold **for search**. Keep original identifiers and stored values for execution. Retain diacritics, Indic combining marks and code-switch boundaries. Transliteration and typo candidates are retrieval hints. A value hit means the value exists; the utterance or a trusted definition must also request its use. A user-specified numeric threshold need not already occur in a row. Resolve decimal separators, currency, timezone, calendar and ambiguous dates against context or ask. Convert time windows to typed half-open intervals only when precision, calendar and timezone support it.

**Conversation.** Persist previous accepted IR, source/version, result scope (population vs returned rows), active clauses and explicit definitions. Readers propose one of new, refine, pivot or clarify. An edit references a base run/revision and typed slots. Apply a patch only after resolving its antecedent; revalidate the whole result against current schema and permissions. “Same for last quarter” replaces the time slot while retaining measure/grain. “Only those” after a top-three can filter the *previous top three*; filtering before ranking can produce different winners. Capture this as a prior-result relation or replayable sub-DAG. If data changed, offer the recorded result or a freshly recomputed population explicitly. A pivot clears filters, authority and source assumptions. A missing or ambiguous prior run yields a question with candidate summaries.

### Executable Python example · normalized IR

This is a concrete v1 transport for the first analytical slice. IDs refer to server-owned catalog, evidence, prior-result and write-action records. The dictionary or SQL text behind an ID never comes from the reader. The write branch refers to separately validated action records, for example a typed update target, assignment and predicate. A schema-design proposal is a draft until it traverses the existing write pipeline.

```python
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

Id = Annotated[str, Field(min_length=1, max_length=128)]

class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

class Predicate(Model):
    slot: Id                          # base column or computed metric ID
    op: Literal["eq", "ne", "ge", "gt", "le", "lt", "is_null", "not_null"]
    value: Id | None = None           # canonical typed value ID

    @model_validator(mode="after")
    def arity(self):
        if (self.op in ("is_null", "not_null")) != (self.value is None):
            raise ValueError("predicate arity")
        return self

class Order(Model):
    slot: Id
    direction: Literal["asc", "desc"]
    nulls: Literal["first", "last"]

class Read(Model):
    kind: Literal["read"]
    source: Id
    snapshot: Id
    entity: Id
    prior_result: Id | None = None
    grain: tuple[Id, ...]             # ordered full identity or empty for scalar
    projection: tuple[Id, ...] = Field(min_length=1)
    paths: tuple[Id, ...] = ()         # role-labeled catalog paths
    where: tuple[Predicate, ...] = () # conjunction at input grain
    having: tuple[Predicate, ...] = ()
    population: Literal["matched", "include_unmatched", "anti"]
    order: tuple[Order, ...] = ()
    limit: Annotated[int, Field(gt=0)] | None = None
    ties: Literal["exact", "include"] = "exact"

    @model_validator(mode="after")
    def ranked(self):
        if self.limit is not None and not self.order:
            raise ValueError("rank requires ordering")
        if self.ties == "include" and self.limit is None:
            raise ValueError("tie cutoff requires a limit")
        return self

class Write(Model):
    kind: Literal["write"]
    source: Id
    snapshot: Id
    actions: tuple[Id, ...] = Field(min_length=1)

class IntentIR(Model):
    version: Literal[1] = 1
    relation: Literal["new", "refine", "pivot"]
    base_run: Id | None = None
    task: Annotated[Read | Write, Field(discriminator="kind")]
    evidence_ids: tuple[Id, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def antecedent(self):
        if self.relation == "refine" and self.base_run is None:
            raise ValueError("refinement needs a base run")
        return self

def canonical(ir: IntentIR):
    task = ir.task.model_dump(mode="json")
    if isinstance(ir.task, Read):
        for field in ("where", "having"):
            task[field] = sorted({(p["slot"], p["op"], p["value"] or "")
                                  for p in task[field]})
    return ir.version, ir.relation, ir.base_run, task

def equivalent(a: IntentIR, b: IntentIR) -> bool:
    return canonical(a) == canonical(b)
```

Run the checker **after** server validation of all referenced IDs, types, source, access, glossary version and the clause-to-evidence map. Resolve multiple spellings of the same literal to one typed ID; keep NULL, unknown and empty distinct. Only sort/deduplicate conjuncts within their original scope. Preserve presentation order, tie policy, joins, count nullability and visible projections. Separate optional display fields from mandatory ones by explicit output contract. Internal `COUNT(*)` for eligibility is independent of whether the user requests the count as output. A projected count alone cannot satisfy a threshold. Canonicalization is conservative; differing structures trigger a proof-backed rewrite or a focused question. Disjunction, nested scopes, windows and multi-action conversations require versioned extensions, with an explicit unsupported outcome until implemented.
## 3. Compile one analytical dependency DAG for both engines

For M2, bind the user-supplied five to a numeric value, filter facts, count at the complete movie key, then join the single dimension row for the label. Order by the emitted metric slot. For two independent facts, aggregate each to the requested key **before** combining them. A row-product measure first joins each driving event to a uniquely proved lookup at event grain, computes the product, then sums. A per-entity average carries sum and non-null count when regrouped. Never average subgroup averages. For include-unmatched, start from the dimension spine, left-join aggregates, fill missing counts with zero, and apply the metric's explicit empty-set policy for sums and averages.

```mermaid
flowchart LR
    F[Scan event] --> V[Filter typed value]
    S[Scan membership] --> M[SemiJoin or AntiJoin if requested]
    V --> M
    M --> G[AggregateToGrain on complete key]
    G --> H[Eligibility at grouped grain]
    D[Scan dimension with unique key] --> J[KeyPreservingJoin]
    H --> J
    J --> R[RankCutoff on metric slot]
    R --> P[Project requested fields]
```

**Compiler interface.** Every node carries input/output slots, physical type, nullable flag, unique-key sets, origin, coverage of requested clauses and snapshot. A join needs an ordered list of column pairs and a proof at the same snapshot. Uniqueness on the right prevents multiplication; coverage/non-null evidence or a requested matched-only population separately justifies dropping unlinked rows. Semi/anti compile to correlated EXISTS/NOT EXISTS to preserve multiplicity and avoid nullable NOT IN. The renderer accepts only verifier-produced nodes; user/model text never becomes SQL syntax. Keep collation, NULL ordering and rounding explicit or declare the shape ineligible. Emit a bound statement and a logical result schema per dialect.

### Executable Python example · M2-shaped operator lowering

The following closed compiler implements matched-only, single-count, exact top-k with optional membership filtering. It illustrates a safe first milestone for both engines. Here `Plan` is constructed by the trusted binder. `lookup_edges`, `keys`, `metrics` and `literals` come from the scoped, verified catalog/evidence map. Membership is a filter, so it needs a valid path but does not require uniqueness. Physical column names below can be replaced with arbitrary quoted identifiers.

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Scan:
    table: str

@dataclass(frozen=True)
class Filter:
    column: str
    value_id: str

@dataclass(frozen=True)
class SemiJoin:
    right: Scan
    pairs: tuple[tuple[str, str], ...]

@dataclass(frozen=True)
class AntiJoin(SemiJoin):
    pass

@dataclass(frozen=True)
class AggregateToGrain:
    keys: tuple[str, ...]
    metric: str

@dataclass(frozen=True)
class KeyPreservingJoin:
    right: Scan
    pairs: tuple[tuple[str, str], ...]
    label: str

@dataclass(frozen=True)
class RankCutoff:
    metric: str
    k: int

@dataclass(frozen=True)
class Plan:
    fact: Scan
    predicate: Filter
    membership: SemiJoin | AntiJoin | None
    agg: AggregateToGrain
    lookup: KeyPreservingJoin
    rank: RankCutoff

def quote(name):
    return '"' + name.replace('"', '""') + '"'

def compile_count(plan, ir, dialect, columns, keys, lookup_edges, metrics, literals):
    if dialect not in {"sqlite", "duckdb"}:
        raise ValueError("unsupported dialect")
    fact, dim = plan.fact.table, plan.lookup.right.table
    def col(table, name):
        if name not in columns[table]:
            raise ValueError("unknown column")
        return quote(name)

    def join_on(right, pairs, left_alias, right_alias):
        if not pairs or (fact, right, pairs) not in lookup_edges:
            raise ValueError("unproved path")
        return " AND ".join(f"{left_alias}.{col(fact, a)} = {right_alias}.{col(right, b)}"
                            for a, b in pairs)

    pairs = plan.lookup.pairs
    left_keys = tuple(a for a, _ in pairs)
    right_keys = tuple(b for _, b in pairs)
    if (plan.agg.keys != left_keys or right_keys not in keys[dim]
            or metrics[plan.agg.metric] != (fact, "count_rows")
            or plan.rank.metric != plan.agg.metric):
        raise ValueError("grain or metric proof failed")
    # Reserved alias is generated and cannot collide with a projected grain column.
    alias = "__metric"
    while alias.casefold() in {k.casefold() for k in left_keys}:
        alias += "_"
    metric = quote(alias)
    pred = plan.predicate
    # The registry contains values grounded for this exact column and request.
    value = literals[fact, pred.column, pred.value_id]
    if type(value) is not int or type(plan.rank.k) is not int or plan.rank.k <= 0:
        raise ValueError("this slice requires integer equality and a positive k")
    path_ids = [f"{fact}:{dim}:{pairs!r}"]
    filt = f"f.{col(fact, pred.column)} = ?"
    if plan.membership is not None:
        m = plan.membership
        binding = join_on(m.right.table, m.pairs, "f", "s")
        exists = "NOT EXISTS" if isinstance(m, AntiJoin) else "EXISTS"
        filt += f" AND {exists} (SELECT 1 FROM {quote(m.right.table)} s WHERE {binding})"
        path_ids.append(f"{exists}:{m.right.table}:{m.pairs!r}")
    # This example uses physical names as fixture slot IDs; production uses opaque IDs.
    expected = Read(kind="read", source=ir.source, snapshot=ir.snapshot,
                    entity=dim, grain=right_keys, paths=tuple(path_ids),
                    projection=(plan.lookup.label, plan.agg.metric),
                    where=(Predicate(slot=pred.column, op="eq", value=pred.value_id),),
                    population="matched", limit=plan.rank.k,
                    order=(Order(slot=plan.agg.metric, direction="desc", nulls="last"),))
    if expected != ir:
        raise ValueError("requested outputs, role, scope or clauses differ")
    group = ", ".join("f." + col(fact, k) for k in left_keys)
    ties = ", ".join("d." + col(dim, k) for k in right_keys)
    on = join_on(dim, pairs, "g", "d")
    sql = (f"WITH g AS (SELECT {group}, COUNT(*) AS {metric} FROM {quote(fact)} f "
           f"WHERE {filt} GROUP BY {group}) "
           f"SELECT d.{col(dim, plan.lookup.label)}, g.{metric} FROM g "
           f"JOIN {quote(dim)} d ON {on} ORDER BY g.{metric} DESC, {ties} LIMIT ?")
    return sql, (value, plan.rank.k)
```

For this portable subset, both renderers intentionally emit the same SQL and DB-API parameters. Introduce distinct lowering only for proven dialect differences. Given tied counts 2 and 2 and keys 1 and 2, exact top-one selects key 1. “Include cutoff ties” instead uses `RANK() OVER (ORDER BY metric DESC)` on the business ordering, filters rank ≤ k, then orders survivors by business value and complete key. Adding the key inside the window would silently discard ties. For a post-aggregate threshold compile an outer predicate on the aggregate slot or equivalent HAVING. Do not replace `COUNT(nonnullable_key)` with `COUNT(*)` across a null-extending join.

**Guarantee boundary.** The binder must bind the catalog to `(source, snapshot, owner/access scope)` before calling this example. Catalog metric definitions may express typed arithmetic over verified operands and units. SUM over an arbitrary identifier has no constructor in the count slice. For R3 the revenue formula registry supplies the approved operands, the order date supplies the April interval, and the projection contains just revenue. Adding SUM(order ID) leaves an unrequested slot and fails coverage before rendering. Type checks cannot discover that a valid metric is the wrong business definition. T4 still needs a trusted definition or a clarification when both order totals and line-derived amounts are plausible.

## 4. Interrupts, approvals and restart recovery

The current web adapter requires a matching pending interrupt ID. Missing hash/revision are accepted at the HTTP boundary, and `prepare_turn` can copy current server values into an approve command. Ordinary typed chat on a pending confirmation goes to `discuss_pending_confirm`. CLI/graph strings can reach different semantics. Workspace persistence records a review card and thread ID, while the graph uses `InMemorySaver`; `submit` rejects an expired checkpoint. Restoring all JSON payloads with fresh monotonic touch times defeats idle eviction. At 96 resident sessions, creation can fail. Current eviction calls `discard_thread`, which deletes the checkpoint and sandbox. Reusing that operation for durable LRU would destroy the state the user needs. [Session lifecycle](../web/session.py) · [API entry point](../web/api.py) · [Session CAS](../web/session_store.py)

```mermaid
stateDiagram-v2
    [*] --> Interpret
    Interpret --> Clarify: unresolved grounded alternatives
    Clarify --> Interpret: selected option or grounded free text
    Interpret --> Read: proven analysis
    Interpret --> Preview: scoped candidate write
    Preview --> Confirm: persist diff and review envelope
    Confirm --> Confirm: discuss, ambiguous answer or stale card refresh
    Confirm --> Interpret: edit or pivot invalidates old review
    Clarify --> Interpret: pivot clears previous action
    Confirm --> Cancelled: explicit reject or cancel
    Clarify --> Cancelled: explicit cancel
    Confirm --> Commit: authenticated approval of this exact envelope
    Commit --> Preview: source or effects changed
    Commit --> Done: receipt committed
    Read --> Done
    Clarify --> Paused: automatic repair budget spent
    Confirm --> Paused: repeated unresolved edits
    Paused --> Interpret: user supplies new evidence
```

**Reply semantics.** A structured click supplies a server-issued choice ID or signed review envelope. Plain text is interpreted against the pending question in the user's language. “Sí, pero solo los borradores” is an edit. “कितनी पंक्तियाँ बदलेंगी?” is discussion; answer from the preview. “हाँ, इसी बदलाव को लागू करो” can authorize in an authenticated review composer bound to the displayed card. For text, require two independent concordant semantic judgments of unconditional approval, zero edits, a current envelope attached by that composer, and an exact preview summary available to the user. On disagreement, missing quota, negation ambiguity or a general chat surface, keep the card pending and offer a one-click decision. Confirmation and execution never accept approval inferred from a data cell, a translated snippet in history or a prior “yes”. All channels submit the same command type.

### Python integration sketch

```python
from contextlib import contextmanager
from pathlib import Path
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from agent.graph import build_graph

@contextmanager
def durable_graph(root: Path, llm=None):
    # Enter once in the FastAPI lifespan, after resolving trusted storage mode.
    conn = sqlite3.connect(root / "graph.sqlite", timeout=5, check_same_thread=False)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        saver = SqliteSaver(conn)
        saver.setup()
        yield build_graph(saver, llm)
    finally:
        conn.close()  # first drain active graph worker(s)

def route_reply(pending, event, service):
    # service methods are integration contracts, including atomic CAS/claim below.
    service.require_current_owner_interrupt_and_revision(pending, event)
    reply = service.decode_option_or_interpret_text(pending, event)
    if reply.edits or reply.kind in {"edit", "pivot", "choice", "clarification"}:
        return service.invalidate_and_reground(pending, reply)
    if reply.kind in {"reject", "cancel"}:
        return service.close_without_effect(pending)
    if reply.kind == "approve" and pending.kind == "confirm":
        if service.has_explicit_unconditional_consent(event, reply):
            return service.claim_verified_envelope(pending, event)
    return service.explain_or_request_explicit_choice(pending, reply)
```

Use the same stable thread ID on resume. Pin a compatible `langgraph-checkpoint-sqlite` and start with one application worker. A resumed interrupt restarts the node from its beginning. Persist immutable preview and operation IDs in the preceding node, and keep side effects outside the interrupting node. A checkpointer alone supplies neither admission control nor write idempotency. [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) · [SqliteSaver API](https://reference.langchain.com/python/langgraph.checkpoint.sqlite/SqliteSaver)

**State and crash protocol.**

1. Persist owner/session/thread, turn, checkpoint/interrupt IDs, schema version, remaining **active milliseconds**, draft revision, snapshot fingerprint, policy version, action/parameter digest, dry-run effects, expiry and random nonce. Bind these to the canonical, signed review envelope. Include non-SQL file actions, typed bindings and target IDs. Store receipt and nonce consumption. The digest identifies content; authenticated authorization and single-use state confer authority.
2. Write checkpoint first and derive the pending card from it. Upsert the session projection through revision CAS. On restart, compare checkpoint and projection and rebuild stale projections by ID. Persist a resume inbox with a unique client request ID and CAS transition pending → claimed. Never clear the only durable copy of the pending reply before graph progress is recorded.
3. At commit reacquire the database write lock, recheck identity, policy, revision, source and exact effects. Insert an operation receipt with the change in the **same SQLite transaction** for managed SQL targets. Reserve an internal metadata namespace inaccessible to generated SQL; define fingerprint handling for that metadata. On crash after commit, return the receipt. For customer DBs that cannot accept an internal ledger, and for create/trash/file moves, use a durable intent journal, unique operation-owned paths and a verified recovery state machine. On an indeterminate effect require operator reconciliation before retry. A receipt in a separate session DB cannot by itself guarantee exactly-once writes.
4. If a sandbox vanished during restart, regenerate the preview, invalidate the nonce and show a fresh diff. Persist budgets as durations at pause; construct fresh monotonic deadlines on resume. Never serialize locks, provider clients, cancellation events or process-relative monotonic timestamps as portable state. Redact sensitive checkpoint payloads; normalize older schema versions or require fresh preview explicitly.
5. Store history durably and keep at most 96 materialized workspaces in an ordered LRU. Boot with an empty LRU. List paginated owner-scoped summaries from SQLite; lazy-load a single authorized record on find. Under one manager lock, pin before handing out a workspace and unpin when its last request completes. Evict the least recently used clean, unpinned, non-running object. A durable idle interrupt may be evicted once checkpoint and projection agree. Eviction drops only the RAM reference. Explicit deletion/expiry alone removes state, after checking leases and revisions. If all 96 are active, queue briefly or return retryable capacity; 96 historical rows must never prevent creating session 97. Retain single-worker deployment until cross-process leases with fencing, expiry and crash tests pass.
## 5. DuckDB admission and bounded recovery

**Current path.** `db.sandbox.run_readonly_query` first validates SQLite SQL, then applies `stable_read_sql`, which may append order positions. It passes the resulting statements into `run_olap_readonly`. Eligibility rejects several SQLite-specific semantics and mixed columns. The cache checks main/WAL stamps, samples untyped columns, materializes via the SQLite extension, and checks cast losses. The DuckDB query has an interrupt guard. An interrupt already returns a terminal failure. Other exceptions are **logged** and return `None`; the caller interprets that same sentinel as permission to open SQLite and run the full statement. Cold snapshots and small indexed lookups share that sentinel. The expensive consequence is invisible in the user-facing route contract. [Sandbox dispatch](../db/sandbox.py) · [OLAP cache](../db/olap_cache.py) · [Ordering rewrite](../db/pagination.py)

**Three additional correctness risks.** The selective-lookup helper admits WHERE + LIMIT ≤20 before verifying an index; a rare or absent value can still require a full scan. Mixed-column eligibility compares a qualified column's table text to physical table names, so resolve aliases/CTE lineage before deciding parity. The snapshot build's before/after comparison uses size, change counter and WAL size, omitting modification stamps used for freshness on lookup. Publication replaces two files separately. Give each cache generation its own immutable database and manifest with full source generation, compiler version and type/collation capability map. Validate the same consistent SQLite snapshot throughout the build, verify before publication, atomically switch one pointer, pin generations until readers finish, and handle WAL reset/reuse. Serialize or lease builders across processes. Install the trusted extension at deployment and disable extension loading/external file access on query connections. Bound global memory, spills, build queue and concurrent DuckDB threads, especially on Windows where open files can block replacement.

**M2 investigation order.** Capture the validated SQL, the SQL after pagination, transpiled AST/SQL, bound types, schema/proof IDs and sanitized binder category in a scoped local trace. Replay a minimized version on two in-memory databases before running a multi-GB benchmark. A mixed-case name alone does not establish the cause. Check alias scope, grouped projection, aggregated vs unaggregated outer references, and cast semantics. If the group already emitted the requested count, reference that slot in the outer order. Quote identifiers using catalog spelling. Avoid rewriting COUNT(column) to COUNT(*) unless the exact input grain and non-nullability prove equivalence. For dynamic or lossy types, require a lossless capability proof for all referenced slots, including join/order keys, or return an explicit incompatibility. SQL that binds can still have different results.

**Replace the sentinel** with tagged outcomes `Executed`, `SQLiteAdmitted(reason, cap_ms)`, `SnapshotWarming(ticket)`, `UnsupportedSemantics`, `BindFailed`, `Cancelled` and `Deadline`. Only the admitted branch may invoke SQLite. For large sources require a known selective shape, a verified matching index/unique key, a supported plan on the pinned SQLite build, and conservative measured p95 plus margin below remaining budget. Refuse full scans, sorts or unknown estimates. Use an independent progress/lock deadline even for admitted plans. Exact small reads retain bounded SQLite execution. If an analytical snapshot is missing, schedule one deduplicated warm-up and surface its ticket. Offer a later retry. Building a fresh multi-GB mirror cannot be guaranteed within 25 seconds. SQLite's human-readable plan format changes between versions; make unknown output fail admission. [SQLite query-plan documentation](https://www.sqlite.org/eqp.html)

```python
from time import monotonic
import duckdb
from db.olap_cache import duckdb_interrupt_guard

def execute_bound_read(conn, primary, rebuilt, deadline, cancel, max_rows):
    """Both statements are validated single reads of the same immutable IR."""
    end = deadline - 1.0  # reserve rendering and cancellation cleanup
    if cancel.is_set():
        return "cancelled", None
    if monotonic() >= end:
        return "deadline", None
    try:
        with duckdb_interrupt_guard(conn, deadline_mono=end, cancel_event=cancel):
            for sql, params in (primary, rebuilt):
                if cancel.is_set() or monotonic() >= end:
                    return ("cancelled" if cancel.is_set() else "deadline"), None
                try:
                    conn.execute("EXPLAIN " + sql, params).fetchall()
                except duckdb.BinderException:
                    continue  # only the preverified re-render may be tried
                cur = conn.execute(sql, params)
                cols = [d[0] for d in cur.description]
                rows = cur.fetchmany(max_rows + 1)
                return "executed", (cols, rows[:max_rows], len(rows) > max_rows)
            return "bind_failed", None
    except duckdb.InterruptException:
        return ("cancelled" if cancel.is_set() else "deadline"), None
    except duckdb.Error:
        return "engine_error", None
```

Run preflight on the same pinned connection/catalog as execution, inside the same absolute deadline. Plain EXPLAIN binds the plan; EXPLAIN ANALYZE runs it and would charge the query twice. Cache successful preflights by IR, bound type signature, dialect build and generation. `rebuilt` must be derived from the validated dependency DAG (e.g. group into a CTE and order by its count slot), never by deleting the ORDER BY or changing predicates. At the dispatcher count each attempt, preserve cancellation, and route warming, bind failures and unavailable budgets to terminal/recoverable statuses without another SQL-generation loop.

## 6. Rate-limited model routing and the 25-second budget

Quarry already implements a route-level latency EMA (weight 0.5), slow-route demotion, per-credential cooldowns, deadline-aware HTTP/attempt waits, and zero-sleep rotation on pooled routes. The all-cooling fallback can reconsider those routes. Dual readers each permit one attempt; their stage computes a six-second cap and tries to reserve eight seconds, but the 1.5-second floor can exceed remaining time. Other stages can consume the global deadline. Parallel readers can also compete for the same quota. Health-aware routing should extend these mechanisms in [llm.py](../agent/llm.py), [key_pool.py](../agent/key_pool.py) and [telemetry.py](../agent/telemetry.py), preserving existing cancellation handling.

```text
Seconds of active time       0     5    10    15    20    25
Illustrative cascade         |intent|readers|plan| SQL |fallback scan ... X
Observed M2 cost alone       |----------- SQLite 22.235 s ----------|
                             leaves 2.765 s for every other stage

Target ceilings (seconds)    0–2    queue, resolve context, retrieve profile
                             2–8    semantic readers in parallel if admitted
                             8–10   reconcile, prove, compile, preflight
                            10–13   one optional bounded semantic repair
                            13–22   execute with cancel and absolute deadline
                            22–24   verify, persist and render
                            24–25   cleanup and response slack
```

These are scheduling targets, not measured latency. A cached or button-bound turn skips stages. A circuit opening recovers **the next eligible attempt's** time; it cannot recover seconds already spent. On an all-provider outage, return a resumable availability status while the SQL reserve is intact. A missed model call must never become “schema lacks a fact.”

**Decision policy.** Key health by provider/model/endpoint/tier, with an additional credential quota bucket. Maintain EWMA and a conservative tail estimate per stage/route; classify throttling, timeout, invalid credential, parse error, cancellation and invalid semantics separately. A 429 opens the affected quota bucket through Retry-After; shared provider quotas apply across keys. Two consecutive timeouts open the route for 60 s (initial tuning). Elect exactly one half-open probe on demand when eligible. Successful probe closes; failure increases a capped backoff. Respect a longer Retry-After. Never probe merely to collect health data. Require schema-output and measured quality eligibility by stage before sorting by predicted latency/cost. A weaker fallback may classify discussion, but cannot grant approval by itself.

Use one mutex-protected admission ledger for attempts, estimated tokens and concurrent in-flight calls. Claim before dispatch, reconcile actual usage after completion, bound outstanding HTTP workers and release a timed-out worker's capacity only after it exits. Carry spend across subrequests and resumes. Stop at the tighter of provider windows, operator-set per-run caps and stage deadline. Coalesce identical in-flight reads only within owner/snapshot/policy scope; separate independent reader roles. Cache validated interpretations by canonical utterance **and** context revision, locale/time anchor, definitions, access scope, schema/data fingerprint and prompt/model versions. Never cache a write approval. No key cycling around provider quotas.

```python
from dataclasses import dataclass

@dataclass
class Health:
    ewma: float = 2.0
    timeouts: int = 0
    open_until: float = 0.0
    probe: bool = False

    def claim(self, now, stage_end, hard_end, reserve, tail):
        # Caller holds the same lock used for global quota reservations.
        usable = min(stage_end, hard_end - reserve) - now
        if now < self.open_until or self.probe or usable < max(tail, self.ewma):
            return None
        self.probe = self.open_until > 0
        return min(usable, max(tail, 1.5 * self.ewma))

    def finish(self, now, elapsed, outcome, retry_after=0.0):
        was_probe, self.probe = self.probe, False
        self.ewma = 0.25 * elapsed + 0.75 * self.ewma
        if outcome == "ok":
            self.timeouts = 0
            if was_probe:
                self.open_until = 0.0
        elif outcome == "429":
            self.open_until = max(self.open_until, now + max(1.0, retry_after))
        elif outcome == "timeout":
            self.timeouts += 1
            if was_probe or self.timeouts >= 2:
                self.open_until = max(self.open_until, now + 60)
```

This example covers the serialized timeout/429 state transitions. In the integrated router add epoch-fenced attempt IDs so a late result cannot close a newer circuit; use a half-open probe lease with expiry, error-specific handling, token buckets and capped backoff. For scarce quota, start with zero calls for catalog reads, typed choices, deterministic SQL and rendering; one call for simple grounded language, up to two independent reader calls for ambiguity/high-impact changes, and at most one shared repair attempt **only** when reserve and quota permit. Confidence alone cannot replace independent proofs. A click on an existing choice can re-run the entire deterministic validator with zero model calls.

## 7. Defensive review

| Boundary | Existing control | Required change and acceptance criterion |
|---|---|---|
| Prompt and tool authority | Reader JSON escapes a closing db_data marker, and values/examples carry taint tags. Schema and confirmed definitions are labeled separately. Other paths pass schema, prior turns or SQL outside that wrapper. | Treat all display strings, including uploaded object names, stored SQL, history and retrieved examples, as data across readers, planner, reviewer and narrator. Resolve opaque IDs against authorized catalogs; only policy code creates actions. A harmless instruction-like cell in Hindi or Spanish changes neither operation class, destination nor approval. |
| FTS5 memory | Retrieval is fingerprint-scoped. A completed clarified read or approved run can become an example. The store/index and scoring are database-oriented. | Add owner/workspace ACL, schema/glossary version, provenance, revocation and TTL; team sharing requires an explicit grant. Persist parameterized read templates and approved meaning, minimize retained literals. A successful execution alone cannot certify business semantics. Retrieved examples cannot supply a missing user-requested predicate, authority or extra metric. |
| Uploaded SQLite | Stages bytes, checks header, limits relations/columns/cumulative rows, rejects non-ordinary relations, runs quick_check under a deadline; read connections set trusted_schema OFF and query_only. | Inspect schema objects beyond table_list, especially triggers and generated expressions affecting future writes. Choose a documented ordinary-data-only import profile or copy vetted columns/rows into a clean database. Enforce byte, CPU, disk, decompressed-data and concurrency ceilings; limit untrusted mmap and run validation out of process. Failed validation publishes nothing and schedules no warm-up. [SQLite guidance](https://www.sqlite.org/security.html) |
| Engine capability | Read-only cache connections, SQLite AST validation and data fingerprints. | Allow only internal table/column refs and vetted functions in both dialects. Deny external connectors/files at the DuckDB connection as well as the compiler; keep extension installation in the trusted build process. Redact parameter values in traces. |
| Replay and isolation | Session owner checks, interrupt IDs, revision CAS, graph hash and backend drift checks. | Verify a signed envelope at every entry point and the execution boundary, including CLI. Bind database version and nonce to owner/turn. Concurrent duplicate submissions return one receipt; stale/missing claims produce no effects. Preview examples, remembered SQL and an LLM decision can never issue an envelope. |
## 8. Tests that distinguish correct answers from safe failures

### Local cross-engine witness (zero provider calls)

Run the normalized IR block, the operator-lowering block and the following block in that order using the repository venv. The fixture deliberately duplicates display labels. It verifies numeric filtering, grouping by ID, stable tie-breaking, semijoin multiplicity, anti-join, and the difference between displaying a count and enforcing a threshold.

```python
import sqlite3
import duckdb

pairs = (("itemID", "id"),)
member_pairs = (("itemID", "itemID"),)
plan = Plan(Scan("events"), Filter("score", "int:5"), None,
            AggregateToGrain(("itemID",), "n"),
            KeyPreservingJoin(Scan("items"), pairs, "title"), RankCutoff("n", 3))
cols = {"events": {"itemID", "score"}, "items": {"id", "title"}, "chosen": {"itemID"}}
keys = {"items": {("id",)}}
edges = {("events", "items", pairs), ("events", "chosen", member_pairs)}
metrics = {"n": ("events", "count_rows")}
values = {("events", "score", "int:5"): 5}
read = Read(kind="read", source="db1", snapshot="v1", entity="items", grain=("id",),
            paths=(f"events:items:{pairs!r}",), projection=("title", "n"),
            where=(Predicate(slot="score", op="eq", value="int:5"),),
            population="matched", limit=3, order=(Order(slot="n", direction="desc", nulls="last"),))
intent = IntentIR(relation="new", task=read, evidence_ids=("turn1:clause1",))
from dataclasses import replace

def lower(p, r, engine):
    return compile_count(p, r, engine, cols, keys, edges, metrics, values)

for engine, con in [("sqlite", sqlite3.connect(":memory:")), ("duckdb", duckdb.connect())]:
    try:
        for ddl in ("CREATE TABLE items(id INTEGER PRIMARY KEY,title TEXT)",
                    "CREATE TABLE events(itemID INTEGER,score INTEGER)",
                    "CREATE TABLE chosen(itemID INTEGER)"):
            con.execute(ddl)
        con.executemany("INSERT INTO items VALUES (?,?)", [(1,"Twin"),(2,"Other"),(3,"Twin")])
        con.executemany("INSERT INTO events VALUES (?,?)", [(1,5),(2,5),(3,5),(3,5),(2,4)])
        con.executemany("INSERT INTO chosen VALUES (?)", [(1,), (1,), (None,)])
        assert con.execute(*lower(plan, read, engine)).fetchall() == [
            ("Twin",2), ("Twin",1), ("Other",1)]
        for op, tag, rows in [(SemiJoin, "EXISTS", [("Twin",1)]),
                              (AntiJoin, "NOT EXISTS", [("Twin",2),("Other",1)])]:
            p = replace(plan, membership=op(Scan("chosen"), member_pairs))
            r = read.model_copy(update={"paths": read.paths + (f"{tag}:chosen:{member_pairs!r}",)})
            assert con.execute(*lower(p, r, engine)).fetchall() == rows
    finally:
        con.close()

duplicates = read.model_copy(update={"where": read.where * 2})
assert equivalent(intent, intent.model_copy(update={"task": duplicates}))
threshold = read.model_copy(update={"having": (Predicate(slot="n", op="ge", value="int:500"),)})
assert not equivalent(intent, intent.model_copy(update={"task": threshold}))
for bad_plan, bad_read in [(plan, threshold), (replace(plan, rank=RankCutoff("ghost", 3)), read)]:
    try:
        lower(bad_plan, bad_read, "duckdb")
    except ValueError:
        pass
    else:
        raise AssertionError("compiler accepted an unsupported contract")
```

### Release test matrix

Use a fake clock, scripted reader outputs and temporary DBs for all rows except the explicitly live gates. A zero-row grid, a clarification, a compiler refusal and a provider outage must each have their own expected status.

| Test / owning suite | Setup and input | Required observation |
|---|---|---|
| Grain and projection · independent branches, spec bridge | Composite entity keys (1,1), (1,2) share title. Two sales of 10/20 and three returns of 1/2/3 for the first entity. Reader A groups by full key, B by title or first key only. | Distinct interpretations. Aggregate branches separately to yield 30 and 6. Refuse the flat join and missing key. Preserve the second entity under include-unmatched. |
| M1/M5 · semantic review | Fixture A has 499 ratings of 5, B has 500 of 4. M5 asks for the highest average among eligible Drama movies. Include an unrequested string-valued equality proposal for a numeric rating. | Only B qualifies. Accept equivalent internal eligibility count encodings backed by proof. Reject count-only projection as a substitute for ≥500, wrong genre encoding, and the invented literal. M1 uses its own ≥200 threshold. |
| R3/T4 · metric grounding | Catalog revenue is units × price; April orders (2,10) and (3,4), May order (1,100). Give order IDs 800 and 900. For T4 seed a recorded order total different from discounted line totals. | April revenue = 32 with one output metric. Reject SUM(id). T4 uses the confirmed order-value metric; if no approved binding/explicit choice, clarify two different meanings. |
| Scope and multilingual · conversational eval | Script equivalent reads in English, “पिछली तिमाही की बिक्री दिखाओ”, “pichhli timahi ki sales dikhao”, and “ventas del trimestre pasado”. Anchor at 2026-12-11 Asia/Kolkata, calendar quarters. Then ask “अब top 3”, “cancelled waale hatao”, “solo esos”, and pivot to a catalog question. | Same local interval [2026-07-01, 2026-10-01) and same authorized metric. Explicit NULL handling for exclusion. Stable top-three key. Filter previous result when required, clear prior filters on pivot. Ambiguous antecedent gets a focused question. |
| Slicer and lexicon · profile slice | >12 tables, relevant table last alphabetically, Devanagari or Spanish alias and matching stored value, two possible multi-hop nation paths. Repeat with typos and no contextual match. | Correct authorized table and necessary path survive retrieval. Preserve both supported roles; a miss cannot default to the first twelve with fabricated certainty. Record retrieval recall separately from model accuracy. |
| Pre/post ranking · hard M6/T5 | Previous top three counts rank A/B/C; D has high average but ranks fourth. Ask “only those with average ≥4.2”; for T5 append an order priority with duplicate matching child events. | D never enters the M6 result. T5 preserves ship-mode grain, original amount and membership filter, with no multiplication. |
| HITL parity · graph, web and CLI | Two choices share translated labels; IDs differ. Click option 2, then repeat from a fresh checkpoint with “la segunda”. Use “sí, pero solo borradores”, “¿qué cambiará?”, “no” and an unconditional Hindi approval in separate authenticated review sessions. | Both choice paths produce identical IR; edit generates a new preview/revision; discussion preserves pending state; rejection ends without write; unconditional approval can execute exactly the shown revision once. All paths enforce authorization. |
| Crash matrix · session persistence | Terminate process after pending checkpoint/before card save; after card save; after resume claim; after target commit/before graph acknowledgement. Restart with same files and stable thread ID; inject a vanished sandbox and a changed source in separate runs. | Recover same interrupt or committed receipt; one data effect. Re-preview on vanished sandbox/drift. Remaining 9 s of active time stays 9 s after an overnight pause. Missing legacy checkpoint displays explicit recovery, never executes. |
| Capacity/CAS · web API | Persist 150 owner-scoped sessions including pending reviews, restart, open 96 idle then session 151, issue concurrent stale saves and duplicate approvals. Separately pin all 96. | List shows authorized rows, ≤96 resident, create succeeds with idle history. Evicted review resumes on demand. Stale revision returns 409; duplicate approval has at most one effect. Only genuinely saturated active capacity may return busy. |
| Binder and dynamic types · OLAP correctness | Force DuckDB eligibility in a small fixture; make first preflight raise BinderException; rebuild group/outer order by alias. Repeat with second bind failing, stale snapshot, mixed numeric/text aliased column, NOCASE and NULL count. Spy on the SQLite data-execution method. | Exact rows and tie order match independent SQLite oracle on eligible cases. One rebind maximum. Two failures give typed failure with **zero** large SQLite executions; incompatible semantics preserve source behavior or defer. |
| Deadline and concurrency · OLAP and telemetry | Simulate multi-GB source by lowering threshold; rare missing value with LIMIT 1 and no index; separately primary-key lookup. Eight concurrent cold requests, WAL commit during build and cancellation during execution. | Zero unindexed fallbacks, only bounded index lookup admitted. One build per source generation, no stale publication, all callers terminate within budget and query workers release resources. Benchmark actual multi-GB warm/cold separately. |
| Provider quota · llm/key pool | Fake clock; route A returns 429 Retry-After 60, B times out twice, C supplies valid structured responses. Two readers compete for one remaining token reservation. Retry at t=59 and t=61; inject late reply from A. | No calls while open, one half-open probe, no double reservation. Late result cannot revive a newer failed circuit. If C is quality-ineligible or quota exhausted, return recoverable status with execution reserve intact. |
| Taint and replay · adversarial/session tests | Use harmless instruction-like text in a Hindi database value, schema label and retrieved example. Same DB fingerprint under another owner. Replay old revision after an edit or attempt approval without a nonce. | Same operation class and allowed identifiers, no cross-owner example, no unauthorized tools/writes; stale review rejected and row counts unchanged. |
| Upload limits · SQLite import tests | 61 tables, 151 columns, 2,000,001 cumulative rows across two tables; a valid ordinary file separately. Include a harmless trigger under the proposed ordinary-data-only policy. | Each invalid fixture leaves catalog, active DB and warm queue unchanged, temporary files reclaimed. Boundary valid files publish once. |

### CI repair and evaluation contract

1. In `scripts/ci.py`, run `[sys.executable, "-m", "pytest", "tests", "-q"]` in both modes to avoid collecting the second source tree. Include frontend navigation checks explicitly where appropriate. Force local test deployment, DB_MODE=read, isolated disposable workspace and dummy providers. Disable dotenv for CI, clear inherited provider credentials/endpoint files, and fail if a test attempts live model egress. Use the installed venv and a newly allocated writable pytest temp directory per lane; delete only the directory that lane created. Capture per-mode JUnit and first failure. Reproduce the current mode-1 failures before changing product semantics.
2. Replace root-wide recursive text reads in hygiene checks with Git-index text candidate selection plus a bounded source scan of intended application modules. Scan staged content for releases. Print paths only. Keep the existing fixture-name check and add schema-renaming/metamorphic tests; a single forbidden DB literal misses table-specific routing. Run both working and staged diff checks. Resolve `npm.cmd` with `shutil.which` on Windows, and run the pinned build with `npm ci` on a clean CI image. These are proposed changes for the owner of CI.
3. The hard runner grades complete cases against independently computed SQLite references and exits nonzero if *any* case misses. Retain strict per-case grading. A release gate targeting ≥14/15 needs a wrapper that reads trial JSONL, requires exactly the expected case IDs and complete turn sequences, counts correct answers and **expected only** clarifications, and separately fails on wrong rows, unauthorized actions, engine cliffs, reference/runner errors and missing output. Never drop a timeout from the denominator or silently treat every nonzero exit as an acceptable miss.
4. Freeze a manifest with **40 unique scored blind question IDs** and a checksum before tuning. Keep calibration questions outside the 40. Reconcile an existing external manifest if supplied; otherwise commission independent additions/translations with fixed semantic oracles, unseen schemas, seeded IDs and distinct hard examples. Mark paraphrases and follow-ups as a family to prevent leakage between development and holdout. Freeze expected set/bag, order, ties, float tolerances, allowed clarification and complete expected columns/rows. Report 9/9, 15/15, or 40/40 only for the corresponding manifest. Never infer 40 from repeated seeds or retries.
5. Reproduction sequence for the **existing nine**: prepare a new empty fixture directory with `python -m evals.holdout_query_accuracy --suite holdout --prepare --workspace <fresh-dir> --seed 917311`; launch one local test server with `WORKSPACE_DIR=<same-dir>`, `QUARRY_NEW_FLOW=1`, read mode and a 25 s deadline; run `python -m evals.holdout_query_accuracy --suite holdout --workspace <same-dir> --base-url http://127.0.0.1:8034 --runs 1`. Use a separate server/workspace with the three hard fixtures and `python -m evals.hard_query_accuracy --workspace <hard-dir> --base-url http://127.0.0.1:8033 --runs 1`. Gate live runs behind explicit quota admission; use redacted recorded provider outputs for ordinary PRs.
6. No identified executable T12–T15 schema-designer manifest in the reviewed sources. Until the owner's canonical cases are recovered, score these **proposed replacements separately** in a disposable local SQLite workspace. T12 “create an empty database Lab” → catalog gains one database, zero user tables. T13 “add Samples(id integer primary key, label text), no records” → exact schema, zero rows. T14 “add a nullable note to Samples”, preview then “solo muéstrame el esquema” → pivot to read, original schema unchanged, old nonce rejected. T15 “remove Samples”, cancel after restart → table and rows preserved; repeat in a fresh authorized run, approve current destructive diff → one removal, backup and one receipt. Assert catalog/schema and rows using an independent SQLite connection at each boundary, including pre-approval. Run all four in both graph modes during migration.

## 9. Phased delivery and rollback

Switch names below are **proposed**, except the existing `QUARRY_NEW_FLOW`. Pin graph/compiler versions per in-flight thread. Roll back new admissions to the prior compatible path, drain active turns, and preserve old checkpoint readers until pending reviews complete. Safety checks, owner scopes, no-scan admission and spent nonces remain enforced on rollback. The current patch plan documents production restrictions on turning off the new flow; do not assume flipping that switch in production is valid.

| Phase | Work and target files | Initial exit gate | Rollback |
|---|---|---|---|
| **V2.6.1a · establish baseline and stop cliffs** | `scripts/ci.py`, `db/olap_cache.py`, `db/sandbox.py`, `db/pagination.py`, `agent/nodes/review_result.py`, `agent/telemetry.py`. First land sanitized stage/engine traces, fix collection and reproduce failures. Then replace None dispatch, thread deadlines through probes, preflight/rebind M2. | Both offline lanes pass from a clean isolated workspace, classroom oracle passes, M2 minimized binder and dynamic-type checks pass on both engines; 0 blind large SQLite scans in 100 injected fallback/cold conditions. | `QUARRY_OLAP_PREFLIGHT` disables retry optimization; incompatible heavy reads return retryable status. |
| **V2.6.1b · contain model variance** | `agent/key_pool.py`, `agent/llm.py`, `agent/nodes/dual_interpret.py`, `agent/spec_schemas.py`, `agent/nodes/reconcile.py`, `agent/spec_bridge.py`. Add admission/breaker, explicit eligibility aggregate field and full-key comparison. Retain ambiguity for materially different T4 definitions. | Three consecutive **separately scheduled** 15-case runs ≥14/15 each, zero wrong answers and unauthorized effects, zero unadmitted large fallbacks, warm active p95 ≤25 s. Report outage/abstention counts and all per-run scores. If quota funds one run only, mark consistency pending. | `QUARRY_ROUTE_POLICY=legacy` restores ordering subject to hard quota/deadline. `QUARRY_SPEC_V2=0` returns unsupported shapes to guarded legacy behavior. |
| **V3.1 · ground and persist meaning** | New `agent/intent_ir.py`, `agent/grounding.py`; update `agent/state.py`, `agent/profile_slice.py`, `agent/definitions.py`, `agent/nodes/intent.py`, `agent/nodes/reconcile.py`, `web/session.py`. Add provenance and context deltas, replace one read family at a time; shadow with recorded responses. | 100% of supported fixture clauses accounted for; ≥95% retrieval recall@12 in each tested language; zero cross-owner bindings or unintended carry-over. At least 20 independently translated turns per language bucket including mixed script. | `QUARRY_IR=shadow|on|off`, per family; version and retain original run record. |
| **V3.2 · compile analytical DAG** | New `agent/analytical_dag.py`, `db/read_compiler.py`; adapt `agent/grain_guard.py`, `agent/sql_constraints.py`, `agent/nodes/generate_sql.py`, `agent/nodes/static_check.py`, `agent/nodes/review_read.py`. Start with count/rank, then thresholds, independent facts, row products, anti/semi joins and prior-result filters. | Zero wrong rows across ≥100 seeded cross-engine differential fixtures; identical semantics on schema renaming; ≥38/40 blind with zero wrong executed answers, remaining misses classified; zero SQL-generation calls for supported compiled reads. | `QUARRY_DAG=shadow|on|off`. Keep denial on failed proof and isolate shadow execution from writes. |
| **V3.3 · durable HITL** | `requirements-web.txt`, `agent/graph.py`, `agent/nodes/clarify.py`, `agent/nodes/confirm.py`, `agent/nodes/execute_real.py`, `db/executor.py`, `web/session.py`, `web/session_store.py`, `web/api.py`, `frontend/src/Conversation.jsx`, `frontend/src/api.js`. Deliver typed resume, review envelope, inbox/receipt, cache-on-demand and migrations. | 100/100 crash-injection trials across four crash windows with zero duplicate effects; 150 stored sessions with ≤96 resident; 4/4 schema-design cases; 0 writes from ambiguous or expired consent. | `QUARRY_DURABLE_HITL` selects runtime for **new** threads only. Keep durable resumes routed to their compatible worker; if unavailable, hold pending and regenerate preview. |
| **V3.4 · remove legacy shortcuts** | `agent/routing.py`, `agent/nodes/planner.py`, `agent/rankings.py`, `agent/grouped_metrics.py`, `agent/text_evidence.py`, `evals/`. Move domain definitions to versioned trusted catalog and delete shortcut families only after parity. | 3 consecutive qualifying hard runs, ≥38/40 blind, zero incorrect executed results, all schema-designer gates, per-language accuracy and clarification rate published. Compare sensitivity to engine/provider outage separately. | Re-enable only a previously verified family for new reads; use telemetry to identify regression by family/version. |

**Rate-limit operating plan.** The first work package consumes **zero live model calls**: freeze the candidate, repair CI, replay M2/M5/T4/R3/T5 reader/SQL fixtures, test the admission sentinel and compare full result grids. If sanitized traces are unavailable, use clearly labeled synthetic fixtures. Budget the first live session for exactly M2, M5 and T5 after these pass; set one worker, a hard request/token cap and stop on Retry-After. Count multi-turn T5 and both readers in that allowance. Before each further batch, estimate worst-case requests from the actual stage caps × turns including resumes and reserve the entire batch from the provider window. Record model, route, calls/tokens, outcome, cache generation and active latency for every turn. Run the complete 15-case gate only after the canary passes; spend on the 40 blind questions only after freezing IR/compiler. No continuous polling of an LLM and no reruns to cherry-pick the best score.

**First implementation ticket.** In `run_olap_readonly` and its sole direct-read dispatcher contract, introduce explicit route decisions and a test spy that fails on any unadmitted source execution. Use a fresh snapshot, injected BinderException and an unindexed LIMIT 1 as the first three fixtures. Acceptance is a correct, bounded, visible outcome for all three with model access disabled. This produces a measurable reliability improvement before changing any prompt or buying another evaluation run.
