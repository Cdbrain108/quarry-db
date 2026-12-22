# V3 upgrades — index

**Final product = candidate-`23`.** Freeze record: tracker
[FINAL PRODUCT FREEZE (2026-12-14, owner decision)](QUARRY_V26_VERIFICATION.md)
in `docs/QUARRY_V26_VERIFICATION.md` — CI PASS (1,249 + 27 subtests per flow),
frozen hard-15 **NOT MET strictly** (15/15, 15/15, 12/15 = 42/45, zero wrong
completions; strict-pass artifacts remain candidates `09`+`17`+`21`).
Sign-off status is unchanged by the freeze: successor replacement series-1
**FAIL** (veto SYN-03 on candidate-`17` bytes), original blind-40/T12–T15
**Blocked / not run**, V2.6 sign-off incomplete pending the owner
originals/series-2 paperwork.

**V3 scope = future upgrades only.** Nothing in this index or the linked
folder changes candidate-`23` bytes, gates, or claims. V3 remains blocked
until the tracker gates resolve; the files below plan the work that a future
candidate cycle would pick up, integrate, and re-verify under the tracker's
rules (fresh unskipped offline CI + three frozen hard-15 trials ≥14/15 each,
same bytes, new declaration).

## Folder index — `workspace/.evaluation/v3-upgrades/`

| File | Contents |
|---|---|
| [README.md](../workspace/.evaluation/v3-upgrades/README.md) | Folder index and how each future cycle uses it (pick items → integrate → CI + scoring gates). |
| [FAILED_CASES.md](../workspace/.evaluation/v3-upgrades/FAILED_CASES.md) | Complete register of failed/stopped cases: frozen hard-15 candidates `10`–`23`, replacement SYN-03 veto, live unfamiliar H2/C2/B3/C1/P6 rotations, demo tie-break variance shapes. Per case: candidate/trial, outcome class, active ms, tracker root-cause summary, status. |
| [ROADMAP.md](../workspace/.evaluation/v3-upgrades/ROADMAP.md) | Phased future upgrades (Phase A carriers → Phase B typed metric tree + exact-set sqlglot verifier + lineage plumbing → Phase C compiler expansion → Phase D schema-knowledge layer), Astra register ranks 5–12 residuals, and provider-recovery design status — each with entry and exit criteria. |
| [STAGED_PATCHES.md](../workspace/.evaluation/v3-upgrades/STAGED_PATCHES.md) | Inventory of staged patches/prototypes with paths and hashes, each marked integrated (with candidate) or staged-not-integrated against the tracker. Never claim staged as integrated. |

## Source of truth

Gate verdicts, candidate compositions, and freeze status live in
[`docs/QUARRY_V26_VERIFICATION.md`](QUARRY_V26_VERIFICATION.md). Phased design
detail lives in
[`workspace/.evaluation/astra-results/v3-integration-plan.md`](../workspace/.evaluation/astra-results/v3-integration-plan.md)
and the remaining-issues register it feeds
([`remaining-issues-master.md`](../workspace/.evaluation/astra-results/remaining-issues-master.md)).
If this index and the tracker disagree, the tracker wins.
