PRAGMA foreign_keys = ON;

CREATE TABLE clients (
    client_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    client_id INTEGER NOT NULL REFERENCES clients(client_id),
    ordered_on TEXT NOT NULL,
    billed_cents INTEGER NOT NULL
);

CREATE TABLE receipts (
    receipt_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    paid_on TEXT NOT NULL,
    paid_cents INTEGER NOT NULL
);

INSERT INTO clients (client_id, name) VALUES
    (1, 'Asha'),
    (2, 'Dev');

INSERT INTO orders (order_id, client_id, ordered_on, billed_cents) VALUES
    (101, 1, '2026-05-10', 10000),
    (102, 1, '2026-07-10', 7000),
    (103, 1, '2026-08-10', 8000),
    (201, 2, '2026-05-10', 12000),
    (202, 2, '2026-07-10', 4000),
    (203, 2, '2026-08-10', 4000);

INSERT INTO receipts (receipt_id, order_id, paid_on, paid_cents) VALUES
    (1001, 101, '2026-05-15', 10000),
    (1002, 102, '2026-07-15', 2000),
    (1003, 103, '2026-08-15', 3000),
    (2001, 201, '2026-05-15', 4000),
    (2002, 202, '2026-07-15', 3000),
    (2003, 203, '2026-08-15', 4000);
