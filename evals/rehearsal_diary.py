"""Conversational holdout on rehearsal bookings; all times are minutes on the same day."""

import sqlite3
from contextlib import closing
from random import Random

from evals.hard_query_accuracy import Case, Field, Question


DIARY = "rehearsal_diary"
ROOM = Field("room_code")
FREE_ROOMS = (
    "SELECT room_code FROM rooms r WHERE NOT EXISTS (SELECT 1 FROM bookings b "
    "WHERE b.room_ref = r.room_code AND b.state = 'firm' AND b.begins < 660 AND b.ends > 600)"
)
ROOM_TOTALS = (
    "SELECT room_code, capacity, COALESCE((SELECT SUM(b.ends - b.begins) FROM bookings b "
    "WHERE b.room_ref = r.room_code AND b.state = 'firm'), 0) AS booked_minutes FROM rooms r"
)

CASES = (
    Case("B1", DIARY, (Question(
        "I might have promised the same studio twice. Could you pull the pairs of firm bookings in the same room "
        "that actually overlap? Touching endpoints are fine. Just left_ticket and right_ticket, smaller ticket "
        "first in each pair, sorted by those two numbers.",
        "SELECT a.ticket, b.ticket FROM bookings a JOIN bookings b ON a.room_ref = b.room_ref AND a.ticket < b.ticket "
        "WHERE a.state = 'firm' AND b.state = 'firm' AND MAX(a.begins,b.begins) < MIN(a.ends,b.ends) ORDER BY 1,2",
        (Field("left_ticket"), Field("right_ticket")),
    ),)),
    Case("B2", DIARY, (Question(
        "I'd like a room for the whole 600 to 660 slot. What's free? Only firm bookings block time, and one "
        "that ends at 600 or starts at 660 doesn't get in the way. Give me just room_code in alphabetical order.",
        FREE_ROOMS + " ORDER BY room_code", (ROOM,),
    ),)),
    Case("B3", DIARY, (Question(
        "Help me staff the wings. For each wing, what's the largest number of different rooms in use at the "
        "same instant? Firm bookings only; begins is inclusive and ends exclusive. Two bookings in one room still "
        "use one room. Include wings that never get busy. I'd like wing and peak_rooms, sorted by wing.",
        "WITH instants AS (SELECT DISTINCT begins AS t FROM bookings WHERE state = 'firm'), "
        "levels AS (SELECT w.wing, i.t, (SELECT COUNT(*) FROM rooms r WHERE r.wing = w.wing AND EXISTS "
        "(SELECT 1 FROM bookings b WHERE b.room_ref = r.room_code AND b.state = 'firm' AND b.begins <= i.t "
        "AND b.ends > i.t)) AS n FROM (SELECT DISTINCT wing FROM rooms) w CROSS JOIN instants i) "
        "SELECT wing, MAX(n) FROM levels GROUP BY wing ORDER BY wing",
        (Field("wing"), Field("peak_rooms")),
    ),)),
    Case("B4", DIARY, (
        Question(
            "I'm comparing rehearsal spaces. Put room_code, capacity, and booked_minutes side by side for every "
            "room, in room_code order. Booked minutes means the sum of ends minus begins for each firm booking, "
            "even when two overlap; use zero for no firm bookings.",
            ROOM_TOTALS + " ORDER BY room_code", (ROOM, Field("capacity"), Field("booked_minutes")),
        ),
        Question(
            "So which one came out ahead?", "SELECT room_code, booked_minutes FROM (" + ROOM_TOTALS
            + ") ORDER BY booked_minutes DESC, room_code LIMIT 1", (ROOM, Field("booked_minutes")),
            clarify=(r"measure|metric|criteria|capacity|minutes|rank|mean by",),
            reply="The room with the most booked_minutes from that comparison. Break ties by room_code ascending. "
                  "Just room_code and booked_minutes, please.",
        ),
    )),
    Case("B5", DIARY, (Question(
        "We owe a heads-up to groups who have firm bookings in more than one wing. Which troupes is that? "
        "I only need the troupe names once each, alphabetically. Two rooms in the same wing don't qualify.",
        "SELECT DISTINCT a.troupe FROM bookings a JOIN rooms x ON x.room_code = a.room_ref "
        "WHERE a.state = 'firm' AND EXISTS (SELECT 1 FROM bookings b JOIN rooms y ON y.room_code = b.room_ref "
        "WHERE b.state = 'firm' AND b.troupe = a.troupe AND x.wing <> y.wing) ORDER BY a.troupe",
        (Field("troupe|troupe_name"),),
    ),)),
)


def prepare(directory, seed):
    directory.mkdir()
    rng = Random(seed)
    codes = [f"R{v}" for v in rng.sample(range(100, 990), 7)]
    bookings = [
        (0, 570, 605, "Echo"), (0, 600, 615, "Reed"), (0, 610, 660, "Echo"), (0, 660, 675, "Cove"),
        (1, 550, 600, "Echo"), (1, 660, 690, "Finch"), (2, 585, 635, "Reed"), (2, 610, 650, "Finch"),
        (3, 580, 610, "Iris"), (3, 620, 645, "Iris"), (4, 660, 830, "Lark"),
    ]
    # Some rooms are idle or have only a hold. Idle capacity and booked minutes rank differently.
    rows = [(codes[i], a, b, t, "firm") for i, a, b, t in bookings]
    rows += [(codes[1], 595, 670, "Cove", "hold"), (codes[5], 540, 900, "Echo", "hold")]
    tickets = rng.sample(range(1000, 9000), len(rows))
    with closing(sqlite3.connect(directory / f"{DIARY}.db")) as db, db:
        db.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE rooms(room_code TEXT NOT NULL PRIMARY KEY, wing TEXT NOT NULL, capacity INTEGER NOT NULL);
            CREATE TABLE bookings(ticket INTEGER PRIMARY KEY, room_ref TEXT NOT NULL REFERENCES rooms(room_code),
                                  begins INTEGER NOT NULL, ends INTEGER NOT NULL, troupe TEXT NOT NULL, state TEXT NOT NULL);
        """)
        db.executemany("INSERT INTO rooms VALUES (?,?,?)", zip(codes, ("East", "East", "West", "West", "East", "Loft", "Loft"),
                                                              (25, 24, 30, 40, 18, 72, 80)))
        db.executemany("INSERT INTO bookings VALUES (?,?,?,?,?,?)", [(key, *row) for key, row in zip(tickets, rows)])
