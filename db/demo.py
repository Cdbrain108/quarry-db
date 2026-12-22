import json

import config
from db.executor import run_plan
from db.manager import database_exists, database_path, require_writes, writes_enabled
from db.sandbox import drop_sandbox, make_sandbox, run_in_sandbox, run_readonly_query


NAME = "retail_demo"
REVENUE_COLUMNS = (("orders", "quantity"), ("products", "price"))
QUERY = """SELECT p.category,
       SUM(o.quantity) AS units_sold,
       ROUND(SUM(o.quantity * p.price), 2) AS revenue
FROM orders AS o
JOIN products AS p ON p.id = o.product_id
GROUP BY p.category
ORDER BY revenue DESC;"""
SEED = [
    "CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL, price REAL NOT NULL)",
    "CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL, city TEXT NOT NULL)",
    "CREATE TABLE orders (id INTEGER PRIMARY KEY, product_id INTEGER NOT NULL REFERENCES products(id), "
    "customer_id INTEGER NOT NULL REFERENCES customers(id), quantity INTEGER NOT NULL, ordered_on TEXT NOT NULL)",
    "INSERT INTO products VALUES (1,'Atlas Desk Lamp','Lighting',68), (2,'Arc Floor Lamp','Lighting',175), "
    "(3,'Grid Notebook','Stationery',16), (4,'Draft Pen Set','Stationery',28), "
    "(5,'Field Tote','Accessories',42), (6,'Studio Tray','Accessories',54)",
    "INSERT INTO customers VALUES (1,'Maya Chen','Seattle'), (2,'Theo Brooks','Austin'), "
    "(3,'Leila Morgan','Chicago'), (4,'Noah Diaz','Denver'), (5,'Ari Patel','Boston')",
    "INSERT INTO orders VALUES (1,1,1,2,'2026-04-02'), (2,3,2,6,'2026-04-03'), (3,5,3,3,'2026-04-05'), "
    "(4,4,1,2,'2026-04-11'), (5,2,4,1,'2026-04-14'), (6,6,5,3,'2026-04-15'), "
    "(7,3,3,3,'2026-04-19'), (8,1,2,1,'2026-04-21'), (9,5,4,4,'2026-04-24'), "
    "(10,2,5,2,'2026-04-29'), (11,4,2,5,'2026-05-02'), (12,6,1,1,'2026-05-05')",
]


DEMO_TRUSTED_METRIC = {
    "database": NAME,
    "term": "revenue",
    "name": "revenue",
    "label": "Total revenue / spend (SUM(orders.quantity * products.price))",
    "aliases": ["total revenue", "spend", "total spent", "spent the most", "spent", "most money", "highest spend"],
    "formula": "SUM(orders.quantity * products.price)",
    "amount_product": [list(pair) for pair in REVENUE_COLUMNS],
    "notes": (
        "Revenue and customer spend equal SUM(orders.quantity * products.price) at the order-row grain, "
        "joining orders.product_id = products.id."
    ),
}


def _ensure_demo_glossary() -> None:
    path = config.WORKSPACE_DIR / "trusted_metrics.json"
    entries: list[dict] = []
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                entries = loaded
        except (OSError, ValueError):
            entries = []
    exists = any(
        (item.get("database") or "").casefold() == NAME
        and (item.get("term") or item.get("name") or "").casefold() == "revenue"
        for item in entries
    )
    if not exists:
        entries.append(dict(DEMO_TRUSTED_METRIC))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def load_sample() -> None:
    if database_exists(NAME):
        if writes_enabled():
            _ensure_demo_glossary()
        return
    require_writes()
    plan = [{"kind": "create_database", "target_db": NAME}, {"kind": "sql"}]
    sandbox = make_sandbox(None)
    try:
        preview = run_in_sandbox(sandbox, SEED)
        if not preview.ok:
            raise ValueError(preview.error)
        result = run_plan(NAME, plan, [SEED], preview.risk, expected_effects=preview.effects)
        if not result.ok and not database_exists(NAME):
            raise ValueError(result.error)
        _ensure_demo_glossary()
    finally:
        drop_sandbox(sandbox)


def run_example():
    result = run_readonly_query(database_path(NAME), [QUERY])
    if not result.ok:
        raise ValueError(result.error)
    return result
