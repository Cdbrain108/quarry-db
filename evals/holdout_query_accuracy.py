"""Exercise the live SQLite API on seeded, unfamiliar schemas with independent answers."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from random import Random

from evals.hard_query_accuracy import Case, Field, Question, run_suite
from evals import press_archive, rehearsal_diary


CASES = (
    Case("H1", "kiln_ops", (Question(
        "For every kiln, including those with zero 'ok' firings, return the kiln name and the number of firings with state = 'ok'. Sort by kiln name ascending.",
        "SELECT name, (SELECT COUNT(*) FROM firings f WHERE f.kiln_id = k.id AND state = 'ok') FROM kilns k ORDER BY name",
        (Field(r"(?:kiln_)?name"), Field(
            r"(?:kiln_)?(?:(?:ok|successful)_)?(?:firings?_counts?|counts?(?:_\w+)?|number_of_firings|num_firings)"
            r"|firings?_(?:ok|successful)|(?:ok|successful)_firings?(?:_per_kiln)?"
        )),
    ),)),
    Case("H2", "kiln_ops", (Question(
        "How many distinct operators ran a firing on at least two different calendar dates during June 2026? The first 10 characters of started_at are the date.",
        "SELECT COUNT(*) FROM (SELECT DISTINCT operator_id FROM firings a WHERE a.operator_id IS NOT NULL "
        "AND SUBSTR(a.started_at, 1, 7) = '2026-06' AND EXISTS (SELECT * FROM firings b "
        "WHERE b.operator_id = a.operator_id AND SUBSTR(b.started_at, 1, 7) = '2026-06' "
        "AND SUBSTR(a.started_at, 1, 10) <> SUBSTR(b.started_at, 1, 10)))",
        (Field(r"(?:(?:total|distinct|qualifying|num|number_of)_)*operators?(?:_\w+)?|count(?:_\w+)?"),),
    ),)),
    Case("H3", "kiln_ops", (Question(
        "What are the top 2 sites by total fuel_wh for firings with state = 'ok', breaking ties by ascending site name? Show site and total.",
        "WITH ok AS (SELECT kiln_id, SUM(fuel_wh) AS wh FROM firings WHERE state = 'ok' GROUP BY kiln_id) "
        "SELECT k.site, SUM(ok.wh) FROM ok JOIN kilns k ON ok.kiln_id = k.id GROUP BY k.site ORDER BY 2 DESC, 1 LIMIT 2",
        (Field(r"site(?:_name)?"), Field(r"(?:total|sum)(?:_(?:\w+_)?fuel_wh)?")),
    ),)),
    Case("H4", "kiln_ops", (Question(
        "Which kiln names have no firings with state = 'ok'? Sort names in ascending order.",
        "SELECT name FROM kilns WHERE id NOT IN (SELECT kiln_id FROM firings WHERE state = 'ok') ORDER BY name",
        (Field(r"(?:kiln_)?name"),),
    ),)),
    Case("H5", "kiln_ops", (Question(
        "Which calendar month had the most firings? Return the YYYY-MM month from started_at and the count, including every month tied for first.",
        "WITH monthly AS (SELECT SUBSTR(started_at, 1, 7) AS month, COUNT(*) AS n FROM firings GROUP BY 1) "
        "SELECT month, n FROM monthly WHERE n = (SELECT MAX(n) FROM monthly)",
         (Field(r"(?:firing_|calendar_)?(?:year_)?month|yyyy_mm|m"),
          Field(r"(?:total_)?(?:firings?|(?:fire|firings?)_counts?|count(?:_\w+)?|num_firings)|cnt")),
        ordered=False,
    ),)),
    Case("H6", "grant_ledger", (Question(
        "Which grant programs overspent their allocation? Return program name and overspent_cents sorted by program name. Overspent means sum of posted expense amount_cents minus allocated_cents is greater than zero; ignore voided expenses.",
        "SELECT name, overspent FROM (SELECT p.name, (SELECT SUM(e.amount_cents) FROM expenses e "
        "WHERE e.program_id = p.id AND state = 'posted') - p.allocated_cents AS overspent FROM programs p) "
        "WHERE overspent > 0 ORDER BY name",
        (Field(r"(?:program_)?name"), Field(r"(?:amount_)?overspent(?:_cents)?|(?:overage|over_budget)_cents")),
    ),)),
    Case("H7", "grant_ledger", (Question(
        "For each grant program with at least 3 posted expenses, return its name and average posted amount_cents. Sort by that average descending, then program name ascending. Return only those two columns.",
        "WITH amounts AS (SELECT program_id, AVG(amount_cents) AS avg_cents FROM expenses WHERE state = 'posted' "
        "GROUP BY program_id HAVING COUNT(*) >= 3) SELECT p.name, avg_cents FROM amounts "
        "JOIN programs p ON p.id = amounts.program_id ORDER BY 2 DESC, 1 ASC",
         (Field(r"(?:program_)?name"), Field(
             r"(?:avg|average)_(?:(?:posted|expense)_)*(?:amount_)?cents|program_avg_posted|avg_poted_amount_cents",
             tolerance=1e-8,
         )),
    ),)),
    Case("H8", "grant_ledger", (Question(
        "Return total refund cents as a positive amount. Refunds are expenses with amount_cents < 0 and state = 'posted'. Use only posted_on dates from 2026-06-01 inclusive to 2026-07-01 exclusive; return zero if there are no matches.",
        "SELECT COALESCE(SUM(ABS(amount_cents)), 0) FROM expenses "
        "WHERE amount_cents < 0 AND state = 'posted' AND posted_on LIKE '2026-06-%'",
        (Field(r"(?:total_)?(?:refunds?|refund_amount)(?:_cents)?|total_cents|total"),),
    ),)),
    Case("H9", "grant_ledger", (Question(
        "List program names where allocated_cents < 0.",
         "SELECT name FROM programs WHERE allocated_cents < 0", (Field(r"(?:program_)?names?"),),
    ),)),
)

FIELD_SERVICE = "field_service"
SITE = Field(r"(?:service_)?site(?:_code)?|code")
JOB = Field(r"(?:latest_|completed_)?job_?id")
CHARGES = Field(r"(?:total|sum)(?:_(?:cleared_|charge_)*\w+)?|(?:cleared_)?charge_(?:total(?:_cents)?|cents)")
CHALLENGES = (
    Case("C1", FIELD_SERVICE, (Question(
        "For every job, including those with zero visits, show only job_id, the number of visits, and the total "
        "amount_cents of its charges with status = 'cleared'. Use zero if there are no qualifying charges. Sort by job_id ascending.",
        "SELECT j.job_id, (SELECT COUNT(*) FROM visits v WHERE v.job_id = j.job_id), "
        "(SELECT COALESCE(SUM(c.amount_cents), 0) FROM charges c WHERE c.job_id = j.job_id AND c.status = 'cleared') "
        "FROM jobs j ORDER BY j.job_id",
        (JOB, Field(r"(?:job_)?(?:visits?|visits?_count|count|num_visits|number_of_visits|total_visits)"), CHARGES),
    ),)),
    Case("C2", FIELD_SERVICE, (Question(
        "Within each region, which completed jobs tie for the highest total cleared charge amount_cents? Use state = 'completed' "
        "and status = 'cleared'. Compare only jobs with a qualifying charge. Return every tied job; show region, job_id and total "
        "cleared charge cents. Sort by region ascending and then job_id ascending.",
        "WITH amounts AS (SELECT job_id, SUM(amount_cents) AS total FROM charges WHERE status = 'cleared' GROUP BY job_id), "
        "job_totals AS (SELECT s.region, j.job_id, a.total FROM jobs j JOIN amounts a USING (job_id) "
        "JOIN service_sites s USING (site_id) WHERE j.state = 'completed') "
        "SELECT region, job_id, total FROM job_totals cur WHERE NOT EXISTS "
        "(SELECT 1 FROM job_totals other WHERE other.region = cur.region AND other.total > cur.total) ORDER BY region, job_id",
        (Field(r"(?:site_)?region"), JOB, CHARGES),
    ),)),
    Case("C3", FIELD_SERVICE, (Question(
        "For each site with a completed job (state = 'completed'), return the site code and the job_id with the latest closed_at "
        "among its completed jobs. When timestamps tie, choose the higher job_id. Return only those two columns, sorted by site code ascending.",
        "SELECT s.site_code, j.job_id FROM service_sites s JOIN jobs j USING (site_id) WHERE j.state = 'completed' AND NOT EXISTS "
        "(SELECT 1 FROM jobs other WHERE other.site_id = s.site_id AND other.state = 'completed' "
        "AND (other.closed_at, other.job_id) > (j.closed_at, j.job_id)) ORDER BY s.site_code",
        (SITE, JOB),
    ),)),
    Case("C4", FIELD_SERVICE, (Question(
        "What percentage of jobs with closed_at from 2026-09-01 inclusive to 2026-10-01 exclusive had at least one "
        "charge with status = 'cleared'? Use all jobs in that date range in the denominator, even those with no charges. "
        "Return one percentage rounded to one decimal place, or zero if no jobs match.",
        "WITH eligible AS (SELECT job_id FROM jobs WHERE SUBSTR(closed_at, 1, 7) = '2026-09'), "
        "charged AS (SELECT job_id FROM eligible INTERSECT SELECT job_id FROM charges WHERE status = 'cleared') "
        "SELECT COALESCE(ROUND(100.0 * (SELECT COUNT(*) FROM charged) / (SELECT COUNT(*) FROM eligible), 1), 0)",
        (Field(r"(?:pct|percent|percentage)(?:_\w+)?|\w+_(?:pct|percent|percentage)"
               r"|coalesce_round_100_0_count_distinct_case_when_exists_.*_status_cleared_.*_nullif_count_distinct_.*_1_0",
               tolerance=1e-8),),
    ),)),
    Case("C5", FIELD_SERVICE, (Question(
        "Which engineers visited at least one job in every region? Use the region of the job's service site and the regions "
        "in service_sites. Ignore visits with no engineer_id. List only engineer_id in ascending order.",
        "SELECT DISTINCT candidate.engineer_id FROM visits candidate WHERE candidate.engineer_id IS NOT NULL AND NOT EXISTS "
        "(SELECT DISTINCT target.region FROM service_sites target EXCEPT SELECT s.region FROM visits v "
        "JOIN jobs j USING (job_id) JOIN service_sites s USING (site_id) WHERE v.engineer_id = candidate.engineer_id) "
        "ORDER BY candidate.engineer_id",
        (Field(r"engineer_?id"),),
    ),)),
)


CALIBRATION = "calibration_log"
OCTOBER = "outcome = 'accepted' AND SUBSTR(recorded_at, 1, 7) = '2026-10'"
STATION = Field(r"station(?:_code)?|code")
CALIBRATION_CASES = (
    Case("N1", CALIBRATION, (Question(
        "Which station codes have no observations with outcome = 'accepted' during October 2026? "
        "Use recorded_at >= '2026-10-01' and recorded_at < '2026-11-01'. List only station_code in ascending order.",
        f"WITH absent AS (SELECT station_id FROM stations EXCEPT SELECT station_id FROM observations WHERE {OCTOBER}) "
        "SELECT station_code FROM absent JOIN stations USING (station_id) ORDER BY station_code",
        (STATION,),
    ),)),
    Case("N2", CALIBRATION, (Question(
        "List station_code for stations where at least one instrument had at least two accepted observations on one "
        "October 2026 calendar date and no instrument had accepted observations on different October dates at that "
        "station. Use recorded_at and ignore non-accepted observations. Sort by station_code ascending.",
        "WITH days AS (SELECT station_id, instrument_id, SUBSTR(recorded_at, 1, 10) AS day, COUNT(*) AS n "
        f"FROM observations WHERE {OCTOBER} GROUP BY 1, 2, 3) "
        "SELECT station_code FROM stations WHERE station_id IN (SELECT station_id FROM days WHERE n >= 2) "
        "AND station_id NOT IN (SELECT station_id FROM days GROUP BY station_id, instrument_id HAVING COUNT(*) > 1) "
        "ORDER BY station_code", (STATION,),
    ),)),
    Case("N3", CALIBRATION, (Question(
        "For each station with accepted observations in October 2026, show station_code and the median reading_mv. "
        "Ignore NULL readings and omit stations with no known readings in this set. If the count is even, take the "
        "mean of the two middle values. Sort by station_code ascending.",
        f"WITH known AS (SELECT * FROM observations WHERE {OCTOBER} AND reading_mv IS NOT NULL), "
        "positions AS (SELECT a.*, (SELECT COUNT(*) FROM known b WHERE b.station_id = a.station_id) AS n, "
        "(SELECT COUNT(*) FROM known b WHERE b.station_id = a.station_id AND "
        "(b.reading_mv, b.observation_id) <= (a.reading_mv, a.observation_id)) AS position FROM known a) "
        "SELECT s.station_code, AVG(p.reading_mv) FROM positions p JOIN stations s USING (station_id) "
        "WHERE p.position BETWEEN (p.n + 1) / 2 AND (p.n + 2) / 2 GROUP BY s.station_id ORDER BY s.station_code",
        (STATION, Field(r"median(?:_(?:reading_)?mv|_reading|_measurement)?", tolerance=1e-8)),
    ),)),
    Case("N4", CALIBRATION, (Question(
        "Which stations had strictly more accepted observations in October 2026 than the average of the other stations "
        "in their zone? Other stations with no accepted observations contribute zero to that average. Exclude stations "
        "that are alone in their zone. Return station_code and the station's accepted observation count, sorted by "
        "station_code ascending.",
        "WITH totals AS (SELECT s.*, (SELECT COUNT(*) FROM observations o WHERE o.station_id = s.station_id "
        f"AND {OCTOBER}) AS n FROM stations s) "
        "SELECT a.station_code, a.n FROM totals a WHERE a.n > (SELECT AVG(b.n) FROM totals b "
        "WHERE b.zone = a.zone AND b.station_id <> a.station_id) ORDER BY a.station_code",
        (STATION, Field(r"(?:accept(?:ed)?_)?(?:observations?(?:_count)?|count(?:_\w+)?|total|n)")),
    ),)),
    Case("N5", CALIBRATION, (Question(
        "Which instruments had an accepted observation in October 2026 for every stage required for their class in "
        "procedures? Ignore classes without required stages. An observation for an unrelated stage does not count. "
        "List only instrument_code in ascending order.",
        "SELECT i.instrument_code FROM instruments i WHERE EXISTS (SELECT 1 FROM procedures p WHERE p.class = i.class) "
        "AND NOT EXISTS (SELECT p.stage FROM procedures p WHERE p.class = i.class EXCEPT SELECT o.stage FROM observations o "
        f"WHERE o.instrument_id = i.instrument_id AND {OCTOBER}) ORDER BY i.instrument_code",
        (Field(r"instrument(?:_code)?|code"),),
    ),)),
)


def prepare(directory, seed):
    directory.mkdir()
    random = Random(seed)
    with closing(sqlite3.connect(directory / "kiln_ops.db")) as db, db:
        db.executescript("""
            CREATE TABLE kilns(id INTEGER PRIMARY KEY, name TEXT NOT NULL, site TEXT NOT NULL);
            CREATE TABLE firings(id INTEGER PRIMARY KEY, kiln_id INTEGER NOT NULL REFERENCES kilns(id),
                                 operator_id INTEGER, started_at TEXT NOT NULL, fuel_wh INTEGER NOT NULL, state TEXT NOT NULL);
            INSERT INTO kilns VALUES (1, 'Atlas', 'West'), (2, 'Birch', 'West'), (3, 'Cedar', 'East'),
                                     (4, 'Delta', 'South'), (5, 'Elm', 'South'), (6, 'Frost', 'North');
        """)
        rows = []
        for month, count in ((5, 39), (6, 39), (7, 19)):
            for _ in range(count):
                kiln = random.choice((1, 2, 3, 4, 6))
                operator = random.choice((1, 2, 3, 3, 7, None))
                day = 1 if operator == 7 and month == 6 else random.choice((1, 1, 8, 21, 24, 29))
                state = "scrapped" if kiln == 4 or random.randrange(5) == 0 else "ok"
                rows.append((kiln, operator, f"2026-{month:02d}-{day:02d} {random.randrange(24):02d}:30:00",
                             random.randint(10, 200) * 100, state))
        db.executemany("INSERT INTO firings(kiln_id, operator_id, started_at, fuel_wh, state) VALUES (?, ?, ?, ?, ?)", rows)
    with closing(sqlite3.connect(directory / "grant_ledger.db")) as db, db:
        db.executescript("""
            CREATE TABLE programs(id INTEGER PRIMARY KEY, name TEXT NOT NULL, allocated_cents INTEGER NOT NULL);
            CREATE TABLE expenses(id INTEGER PRIMARY KEY, program_id INTEGER NOT NULL REFERENCES programs(id),
                                  amount_cents INTEGER NOT NULL, state TEXT NOT NULL, posted_on TEXT NOT NULL);
            INSERT INTO programs VALUES (1, 'Art', 15000), (2, 'Bridges', 12000), (3, 'Canopy', 85000),
                                       (4, 'Daycare', 0), (5, 'Energy', 45000);
        """)
        rows = [(1, -630, "posted", "2026-06-01"), (1, -12500, "posted", "2026-07-01"),
                (1, 25001, "posted", "2026-06-30"), (2, -15001, "voided", "2026-06-10"),
                (3, 400, "posted", "2026-05-31"), (4, 12000, "voided", "2026-06-01")]
        for program, count in ((1, 5), (2, 6), (3, 4), (5, 2)):
            for _ in range(count):
                rows.append((program, random.randrange(300, 12000), "posted", f"2026-06-{random.randrange(1, 31):02d}"))
        db.executemany("INSERT INTO expenses(program_id, amount_cents, state, posted_on) VALUES (?, ?, ?, ?)", rows)


def prepare_challenge(directory, seed):
    directory.mkdir()
    random = Random(seed)
    with closing(sqlite3.connect(directory / f"{FIELD_SERVICE}.db")) as db, db:
        db.executescript("""
            CREATE TABLE service_sites(site_id INTEGER PRIMARY KEY, site_code TEXT NOT NULL UNIQUE, region TEXT NOT NULL);
            CREATE TABLE jobs(job_id INTEGER PRIMARY KEY, site_id INTEGER NOT NULL REFERENCES service_sites(site_id),
                              state TEXT NOT NULL, closed_at TEXT);
            CREATE TABLE visits(visit_id INTEGER PRIMARY KEY, job_id INTEGER NOT NULL REFERENCES jobs(job_id), engineer_id INTEGER);
            CREATE TABLE charges(charge_id INTEGER PRIMARY KEY, job_id INTEGER NOT NULL REFERENCES jobs(job_id),
                                 amount_cents INTEGER NOT NULL, status TEXT NOT NULL);
            INSERT INTO service_sites VALUES (1, 'N-01', 'North'), (2, 'S-01', 'South'), (3, 'N-04', 'North'),
                                             (4, 'W-01', 'West'), (5, 'W-03', 'West');
            INSERT INTO jobs VALUES (1, 1, 'completed', '2026-09-30 19:00:00'), (2, 1, 'completed', '2026-09-30 19:00:00'),
                                    (3, 3, 'completed', '2026-09-01 00:00:00'), (4, 1, 'cancelled', '2026-10-01 00:00:00'),
                                    (5, 2, 'completed', '2026-09-16 11:00:00'), (6, 2, 'pending', NULL),
                                    (7, 4, 'completed', '2026-08-31 23:59:59'), (8, 4, 'completed', '2026-09-25 09:00:00'),
                                    (9, 1, 'cancelled', '2026-09-30 23:59:59');
            INSERT INTO visits(job_id, engineer_id) VALUES (1, 10), (1, 10), (1, 11), (5, 10), (5, 11),
                                                          (7, 10), (3, NULL), (5, NULL), (7, NULL);
        """)
        winner = random.randrange(5000, 9000, 2)
        cleared = [(1, winner // 2), (1, winner // 2), (2, winner), (3, winner - 1),
                   (4, winner * 2), (5, random.randint(900, 3000)), (7, random.randint(200, 1600))]
        cleared.extend((7, random.randint(-150, 150)) for _ in range(4))
        db.executemany("INSERT INTO charges(job_id, amount_cents, status) VALUES (?, ?, 'cleared')", cleared)
        db.executemany("INSERT INTO charges(job_id, amount_cents, status) VALUES (?, ?, 'pending')",
                       [(3, winner * 2), (6, random.randint(1, 100)), (8, random.randint(1, 100))])
        db.executemany("INSERT INTO visits(job_id, engineer_id) VALUES (?, ?)",
                       [(random.choice((1, 2, 3, 5, 6)), random.randint(11, 16)) for _ in range(18)])


def prepare_calibration(directory, seed):
    directory.mkdir()
    random = Random(seed)
    with closing(sqlite3.connect(directory / f"{CALIBRATION}.db")) as db, db:
        db.executescript("""
            CREATE TABLE stations(station_id INTEGER PRIMARY KEY, station_code TEXT NOT NULL UNIQUE, zone TEXT NOT NULL);
            CREATE TABLE instruments(instrument_id INTEGER PRIMARY KEY, instrument_code TEXT NOT NULL UNIQUE, class TEXT NOT NULL);
            CREATE TABLE procedures(class TEXT NOT NULL, stage TEXT NOT NULL, PRIMARY KEY (class, stage));
            CREATE TABLE observations(observation_id INTEGER PRIMARY KEY, station_id INTEGER NOT NULL REFERENCES stations(station_id),
                                      instrument_id INTEGER NOT NULL REFERENCES instruments(instrument_id), stage TEXT NOT NULL,
                                      outcome TEXT NOT NULL, recorded_at TEXT NOT NULL, reading_mv REAL);
            INSERT INTO stations VALUES (1, 'AX', 'Coastal'), (2, 'BX', 'Coastal'), (3, 'CX', 'Coastal'),
                                        (4, 'DX', 'Inland'), (5, 'EX', 'Inland'), (6, 'FX', 'Solo'), (7, 'GX', 'Inland');
            INSERT INTO instruments VALUES (101, 'F-01', 'flux'), (102, 'F-02', 'flux'), (201, 'H-01', 'hertz'),
                                           (202, 'H-02', 'hertz'), (301, 'O-01', 'optical');
            INSERT INTO procedures VALUES ('flux', 'warmup'), ('flux', 'pulse'), ('hertz', 'baseline'), ('hertz', 'stress');
        """)
        low, high = sorted(random.sample(range(200, 800), 2))
        rows = [
            (1, 101, 'warmup', 'accepted', '2026-10-01 00:00:00', low),
            (1, 101, 'pulse', 'accepted', '2026-10-01 10:59:00', high),
            (1, 101, 'pulse', 'accepted', '2026-10-03 16:01:00', low),
            (2, 201, 'baseline', 'accepted', '2026-10-31 18:45:00', random.randint(50, 199)),
            (2, 201, 'stress', 'accepted', '2026-10-31 23:59:59', random.randint(1200, 1400)),
            (2, 102, 'warmup', 'accepted', '2026-10-22 00:00:00', random.randint(850, 1000)),
            (2, 102, 'noise', 'accepted', '2026-10-22 12:00:00', None),
            (2, 102, 'pulse', 'accepted', '2026-11-01 00:00:00', high),
            (3, 202, 'stress', 'accepted', '2026-09-30 23:59:59', high),
            (3, 202, 'stress', 'pending', '2026-10-11 23:59:59', high),
            (4, 202, 'baseline', 'accepted', '2026-10-12 12:59:59', high),
            (4, 202, 'stress', 'rejected', '2026-10-12 23:59:59', high),
            (4, 301, 'screen', 'accepted', '2026-10-31 23:59:59', low),
            (5, 301, 'screen', 'accepted', '2026-10-12 23:59:59', None),
            (5, 301, 'test', 'accepted', '2026-10-24 12:00:00', None),
        ]
        rows.extend((6, 301, 'screen', 'accepted', f'2026-10-{day:02d} 08:00:00', random.randint(1, 1000))
                    for day in (10, 15, 20, 25))
        random.shuffle(rows)
        db.executemany("INSERT INTO observations(station_id, instrument_id, stage, outcome, recorded_at, reading_mv) "
                       "VALUES (?, ?, ?, ?, ?, ?)", rows)


SUITES = {
    "holdout": (CASES, prepare),
    "challenge": (CHALLENGES, prepare_challenge),
    "calibration": (CALIBRATION_CASES, prepare_calibration),
    "press": (press_archive.CASES, press_archive.prepare),
    "rehearsal": (rehearsal_diary.CASES, rehearsal_diary.prepare),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true", help="Create a new workspace of generated fixtures and exit.")
    parser.add_argument("--seed", type=int, default=917311)
    parser.add_argument("--suite", choices=SUITES, default="holdout")
    parser.add_argument("--base-url", default="http://127.0.0.1:8034")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--case", choices=[case.name for cases, _ in SUITES.values() for case in cases], action="append")
    args = parser.parse_args()
    suite, factory = SUITES[args.suite]
    if args.prepare:
        factory(args.workspace, args.seed)
        return 0
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    cases = [case for case in suite if not args.case or case.name in args.case]
    if not cases or (args.case and set(args.case) != {case.name for case in cases}):
        parser.error("--case must select a case in the requested suite")
    return run_suite(args.base_url, args.workspace, cases, args.runs)


if __name__ == "__main__":
    raise SystemExit(main())
