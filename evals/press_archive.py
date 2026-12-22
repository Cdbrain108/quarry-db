"""Transfer cases written against a print archive, independently of Quarry's planner."""

import sqlite3
from contextlib import closing
from random import Random

from evals.hard_query_accuracy import Case, Field, Question


ARCHIVE = "press_archive"
EDITION = Field("edition_code")
BATCH = Field("batch_no")
IMPRINT = Field("imprint")

CASES = (
    Case("P1", ARCHIVE, (Question(
        "I need the last released press run for each edition that has one. A release has disposition 'released'. "
        "Go by printed_on; if the dates match, take the larger batch_no. Give me edition_code and batch_no in edition_code order.",
        "SELECT e.edition_code, p.batch_no FROM editions e JOIN press_runs p ON p.volume_ref = e.edition_code "
        "WHERE p.disposition = 'released' AND NOT EXISTS (SELECT 1 FROM press_runs later "
        "WHERE later.volume_ref = p.volume_ref AND later.disposition = 'released' "
        "AND (later.printed_on, later.batch_no) > (p.printed_on, p.batch_no)) ORDER BY e.edition_code",
        (EDITION, BATCH),
    ),)),
    Case("P2", ARCHIVE, (Question(
        "Make an edition ledger, keeping even the editions with no activity. Next to edition_code put signed_runs "
        "(how many press runs carry a non-NULL operator_tag, counting repeat signatures) and rebate_cents "
        "(sum of credit_cents on the edition's rebates with decision 'allowed', otherwise zero). Order by edition_code.",
        "SELECT e.edition_code, (SELECT COUNT(p.operator_tag) FROM press_runs p WHERE p.volume_ref = e.edition_code), "
        "COALESCE((SELECT SUM(r.credit_cents) FROM rebates r WHERE r.book_ref = e.edition_code "
        "AND r.decision = 'allowed'), 0) FROM editions e ORDER BY e.edition_code",
        (EDITION, Field("signed_runs"), Field("rebate_cents")),
    ),)),
    Case("P3", ARCHIVE, (Question(
        "Flag a released batch if it printed at most half as many copies as that edition's preceding released batch. "
        "Sequence releases by printed_on then batch_no, both ascending; drafts never enter the sequence. "
        "Leave out first releases. Return only edition_code and batch_no, sorted by edition_code then batch_no.",
        "SELECT e.edition_code, p.batch_no FROM editions e JOIN press_runs p ON p.volume_ref = e.edition_code "
        "WHERE p.disposition = 'released' AND 2*p.copies <= (SELECT prev.copies FROM press_runs prev "
        "WHERE prev.volume_ref = p.volume_ref AND prev.disposition = 'released' AND "
        "(prev.printed_on, prev.batch_no) < (p.printed_on, p.batch_no) ORDER BY prev.printed_on DESC, "
        "prev.batch_no DESC LIMIT 1) ORDER BY e.edition_code, p.batch_no",
        (EDITION, BATCH),
    ),)),
    Case("P4", ARCHIVE, (Question(
        "Find edition codes that went to press in both February and March 2026 but skipped April 2026 altogether. "
        "In all three months only a press run with disposition 'released' counts; use printed_on. "
        "A single edition_code column, alphabetically, please.",
        "WITH months AS (SELECT volume_ref, SUBSTR(printed_on, 1, 7) AS ym FROM press_runs WHERE disposition = 'released') "
        "SELECT edition_code FROM editions WHERE edition_code IN (SELECT volume_ref FROM months WHERE ym = '2026-02' "
        "INTERSECT SELECT volume_ref FROM months WHERE ym = '2026-03' EXCEPT SELECT volume_ref FROM months "
        "WHERE ym = '2026-04') ORDER BY edition_code",
        (EDITION,),
    ),)),
    Case("P5", ARCHIVE, (Question(
        "Break down the catalogue by imprint. What percentage of its editions have any allowed rebate? "
        "Each edition counts once, including editions that never claimed a rebate. Use rebates.decision = 'allowed'. "
        "Show imprint and share_pct rounded to one decimal place, in imprint order.",
        "WITH eligible AS (SELECT DISTINCT book_ref FROM rebates WHERE decision = 'allowed') "
        "SELECT e.imprint, ROUND(100.0 * COUNT(a.book_ref) / COUNT(*), 1) FROM editions e LEFT JOIN eligible a "
        "ON a.book_ref = e.edition_code GROUP BY e.imprint ORDER BY e.imprint",
        (IMPRINT, Field("share_pct", tolerance=1e-8)),
    ),)),
    Case("P6", ARCHIVE, (Question(
        "Within an imprint, consider the distinct copies values of its released press runs. I want all the batch numbers "
        "at the second-largest such value, including ties. Skip imprints with fewer than two sizes. Use disposition "
        "'released'. Return imprint and batch_no sorted first by imprint and then by batch_no, both ascending.",
        "WITH releases AS (SELECT e.imprint, p.batch_no, p.copies FROM editions e JOIN press_runs p "
        "ON p.volume_ref = e.edition_code WHERE p.disposition = 'released') SELECT a.imprint, a.batch_no FROM releases a "
        "WHERE 1 = (SELECT COUNT(DISTINCT b.copies) FROM releases b WHERE b.imprint = a.imprint AND b.copies > a.copies) "
        "ORDER BY a.imprint, a.batch_no",
        (IMPRINT, BATCH),
    ),)),
)


def prepare(directory, seed):
    directory.mkdir()
    rng = Random(seed)
    codes = [f"ED-{n}" for n in rng.sample(range(100, 999), 6)]
    unit = rng.randint(15, 120)
    # Include same-day releases, a newer draft, repeated signatures, sibling facts,
    # and an imprint with a single distinct size. Batch numbers need not follow dates.
    runs = [
        (101, 0, '2026-02-28', 'released', 8, 'MK'), (320, 0, '2026-03-01', 'released', 4, 'MK'),
        (660, 0, '2026-03-01', 'released', 2, None), (780, 0, '2026-04-01', 'draft', 20, 'AB'),
        (110, 1, '2026-02-01', 'released', 4, None), (800, 1, '2026-03-31', 'released', 4, 'MK'),
        (615, 1, '2026-04-30', 'released', 1, 'AB'), (220, 2, '2026-02-01', 'released', 3, 'PB'),
        (145, 2, '2026-03-07', 'draft', 12, 'PB'), (315, 2, '2026-03-14', 'released', 2, None),
        (411, 3, '2026-04-02', 'released', 2, 'PB'), (520, 4, '2026-03-10', 'released', 9, None),
    ]
    rng.shuffle(runs)
    with closing(sqlite3.connect(directory / f"{ARCHIVE}.db")) as db, db:
        db.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE editions(edition_code TEXT NOT NULL PRIMARY KEY, imprint TEXT NOT NULL);
            CREATE TABLE press_runs(batch_no INTEGER PRIMARY KEY, volume_ref TEXT NOT NULL REFERENCES editions(edition_code),
                                   printed_on TEXT NOT NULL, disposition TEXT NOT NULL, copies INTEGER NOT NULL, operator_tag TEXT);
            CREATE TABLE rebates(ticket_no INTEGER PRIMARY KEY, book_ref TEXT NOT NULL REFERENCES editions(edition_code),
                                 decision TEXT NOT NULL, credit_cents INTEGER NOT NULL);
        """)
        db.executemany("INSERT INTO editions VALUES (?, ?)", zip(codes, ("Ash", "Ash", "Beech", "Beech", "Yew", "Yew")))
        db.executemany("INSERT INTO press_runs VALUES (?, ?, ?, ?, ?, ?)", [
            (batch, codes[edition], day, status, copies * unit, tag) for batch, edition, day, status, copies, tag in runs
        ])
        db.executemany("INSERT INTO rebates(book_ref, decision, credit_cents) VALUES (?, ?, ?)", [
            (codes[i], status, amount * unit) for i, status, amount in (
                (0, 'allowed', 4), (0, 'allowed', 4), (0, 'denied', 13), (1, 'denied', 8),
                (2, 'allowed', 3), (3, 'allowed', -1), (4, 'denied', 10),
            )
        ])
