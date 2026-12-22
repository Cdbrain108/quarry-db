PRAGMA foreign_keys = ON;

CREATE TABLE labs (
    lab_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    campus TEXT NOT NULL
);

CREATE TABLE bookings (
    booking_id INTEGER PRIMARY KEY,
    lab_id INTEGER NOT NULL REFERENCES labs(lab_id),
    minutes INTEGER NOT NULL
);

CREATE TABLE inspections (
    check_id INTEGER PRIMARY KEY,
    lab_id INTEGER NOT NULL REFERENCES labs(lab_id)
);

INSERT INTO labs (lab_id, name, campus) VALUES
    (1, 'Orchid', 'South'),
    (2, 'Maple', 'South'),
    (3, 'Cedar', 'North');

INSERT INTO bookings (booking_id, lab_id, minutes) VALUES
    (201, 1, 30),
    (202, 1, 30),
    (203, 3, 45);

INSERT INTO inspections (check_id, lab_id) VALUES
    (101, 1),
    (102, 1),
    (103, 1),
    (104, 2);
