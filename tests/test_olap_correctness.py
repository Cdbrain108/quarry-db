import sqlite3
from contextlib import closing

import config
from db import olap_cache
from db.discovery import declared_foreign_keys, infer_cross_db_links
from db.executor import run_plan
from db.federated import run_federated_query
from db.manager import create_database
from db.sandbox import run_readonly_query


def test_literal_numeric_suffix_has_sqlite_semantics_on_duckdb(monkeypatch):
    monkeypatch.setattr(config, 'OLAP_CACHE_MIN_BYTES', 1)
    path = create_database('catalog_suffix')
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('CREATE TABLE entries(id INTEGER PRIMARY KEY, label TEXT)')
        values = ['a (2021)', 'a (2021) extension', 'x (2021)\x00z', 'x\x00z (2021)', None]
        db.executemany('INSERT INTO entries(label) VALUES (?)', [(v,) for v in values])
    assert olap_cache.ensure_duckdb_cache(path)
    for pattern, engine in [("LIKE '%(2021)'", 'duckdb'), ("NOT LIKE '%(2021)'", 'duckdb'),
                            ("LIKE '%A%'", 'sqlite'), ("LIKE '%(2021)' ESCAPE '-'", 'sqlite')]:
        sql = f'SELECT id FROM entries WHERE label {pattern} ORDER BY id'
        with closing(sqlite3.connect(path)) as db:
            expected = [list(r) for r in db.execute(sql)]
        result = run_readonly_query(path, [sql])
        assert result.ok and result.rows == expected and result.read_engine == engine


def test_duckdb_groups_projected_labels_only_for_a_unique_join_key(monkeypatch):
    monkeypatch.setattr(config, 'OLAP_CACHE_MIN_BYTES', 1)
    path = create_database('grouped_catalog')
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript('''CREATE TABLE sites(id INTEGER, label TEXT); CREATE UNIQUE INDEX uid ON sites(id);
            CREATE TABLE events(site_id INTEGER, weight REAL); INSERT INTO sites VALUES (1,'A'), (2,'B');
            INSERT INTO events VALUES (1,3), (1,5), (2,2);''')
    sql = ('SELECT s.id, s.label, AVG(e.weight) AS score FROM events e JOIN sites s ON s.id=e.site_id '
           'GROUP BY e.site_id HAVING COUNT(*) >= 2 ORDER BY score DESC LIMIT 1')
    assert olap_cache.ensure_duckdb_cache(path)
    result = run_readonly_query(path, [sql])
    assert result.ok and result.read_engine == 'duckdb' and result.rows == [[1, 'A', 4.0]]
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('DROP INDEX uid')
        db.execute("INSERT INTO sites VALUES (1,'C')")
    assert olap_cache.ensure_duckdb_cache(path)
    result = run_readonly_query(path, [sql])
    assert result.ok and result.read_engine == 'sqlite'


def test_wal_commit_invalidates_stale_olap_cache(monkeypatch, tmp_path):
    monkeypatch.setattr("config.OLAP_CACHE_MIN_BYTES", 1)
    db_path = create_database("wal_fresh")
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, val TEXT)")
        conn.executemany("INSERT INTO items VALUES (?, ?)", [(1, "a"), (2, "b")])
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    # Build snapshot at 2 rows
    cache_path = olap_cache.ensure_duckdb_cache(db_path)
    assert cache_path is not None and cache_path.is_file()
    res1 = run_readonly_query(db_path, ["SELECT COUNT(*) FROM items"])
    assert res1.ok and res1.rows == [[2]] and "DuckDB OLAP" in res1.effects[0]

    # Commit a 3rd row in WAL mode without checkpointing main file
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("INSERT INTO items VALUES (3, 'c')")
        conn.commit()

    # Freshness check must detect WAL change and return 3 (never stale 2)
    res2 = run_readonly_query(db_path, ["SELECT COUNT(*) FROM items"])
    assert res2.ok and res2.rows == [[3]]


def test_source_replacement_and_concurrent_change_abort(monkeypatch):
    monkeypatch.setattr("config.OLAP_CACHE_MIN_BYTES", 1)
    db_path = create_database("replace_me")
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)")
        conn.execute("INSERT INTO t VALUES (1, 100)")
        conn.commit()

    old_generation = olap_cache.ensure_duckdb_cache(db_path)
    assert old_generation is not None

    # Simulate a write committed through run_plan invalidating the cache
    res = run_plan(
        "replace_me",
        [{"id": 1, "kind": "sql", "description": "Insert row", "write_actions": [{"operation": "INSERT", "object_name": "t"}]}],
        [["INSERT INTO t VALUES (2, 200)"]],
        "write",
    )
    assert res.effects
    assert olap_cache.fresh_mirror(db_path) is None

    # Simulate source changing mid-build: must abort publish cleanly
    calls = {"n": 0}
    orig_sig = olap_cache._sqlite_version_signature

    def shifting_sig(p):
        calls["n"] += 1
        sig = orig_sig(p)
        if calls["n"] >= 2 and sig is not None:
            sig = {**sig, "change_counter": (sig.get("change_counter") or 0) + 99}
        return sig

    monkeypatch.setattr(olap_cache, "_sqlite_version_signature", shifting_sig)
    assert olap_cache.ensure_duckdb_cache(db_path) is None
    assert list(old_generation.parent.glob('*.duckdb')) == [old_generation]


def test_open_reader_stays_on_its_generation_during_rebuild(school, monkeypatch):
    monkeypatch.setattr('config.OLAP_CACHE_MIN_BYTES', 1)
    old_path = olap_cache.ensure_duckdb_cache(school)
    assert old_path is not None
    mirror = olap_cache.fresh_mirror(school)
    assert mirror is not None
    sql = 'SELECT COUNT(*) FROM students'
    with closing(olap_cache.open_mirror_reader(school, mirror)) as pinned:
        with closing(sqlite3.connect(school)) as db, db:
            db.execute("INSERT INTO students VALUES (4, 'Drew', 300)")
        assert olap_cache.fresh_mirror(school) is None
        new_path = olap_cache.ensure_duckdb_cache(school)
        assert new_path is not None and new_path != old_path
        assert pinned.execute(sql).fetchall() == [(3,)]
        current = run_readonly_query(school, [sql])
        assert current.ok and current.rows == [[4]] and current.read_engine == 'duckdb'


def test_nocase_mixed_types_selective_routing_and_analytical_duckdb(monkeypatch):
    monkeypatch.setattr("config.OLAP_CACHE_MIN_BYTES", 1)

    # 1. NOCASE collation parity
    nocase_db = create_database("nocase_db")
    with closing(sqlite3.connect(nocase_db)) as conn:
        conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT COLLATE NOCASE)")
        conn.execute("INSERT INTO users VALUES (1, 'Alice')")
        conn.commit()
    olap_cache.ensure_duckdb_cache(nocase_db)
    r_nocase = run_readonly_query(nocase_db, ["SELECT name FROM users WHERE name = 'alice'"])
    assert r_nocase.ok and r_nocase.rows == [["Alice"]]

    # 2. Mixed-type column parity (COUNT(score) must be 2, not 1)
    mixed_db = create_database("mixed_db")
    with closing(sqlite3.connect(mixed_db)) as conn:
        conn.execute("CREATE TABLE scores (id INTEGER PRIMARY KEY, score INTEGER)")
        conn.executemany("INSERT INTO scores VALUES (?, ?)", [(1, 10), (2, "N/A")])
        conn.commit()
    olap_cache.ensure_duckdb_cache(mixed_db)
    r_mixed = run_readonly_query(mixed_db, ["WITH aliased AS (SELECT s.score AS value FROM scores AS s) SELECT COUNT(value) FROM aliased"])
    assert r_mixed.ok and r_mixed.rows == [[2]]
    assert r_mixed.route_reason == 'mixed_storage_classes' and r_mixed.read_engine == 'sqlite'

    # 3. Selective indexed lookup routes to SQLite; compatible GROUP BY uses DuckDB
    olap_db = create_database("olap_ok")
    with closing(sqlite3.connect(olap_db)) as conn:
        conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, region TEXT, amount REAL)")
        conn.executemany(
            "INSERT INTO orders VALUES (?, ?, ?)",
            [(1, "US", 10.0), (2, "US", 20.0), (3, "EU", 30.0)],
        )
        conn.commit()
    assert olap_cache.ensure_duckdb_cache(olap_db) is not None

    r_point = run_readonly_query(olap_db, ["SELECT region, amount FROM orders WHERE id = 2"])
    assert r_point.ok and r_point.rows == [["US", 20.0]]
    assert "DuckDB OLAP" not in r_point.effects[0]

    r_agg = run_readonly_query(olap_db, ["SELECT region, SUM(amount) FROM orders GROUP BY region ORDER BY region"])
    assert r_agg.ok and r_agg.rows == [["EU", 30.0], ["US", 30.0]]
    assert "DuckDB OLAP" in r_agg.effects[0]


def test_federated_timeout_and_trusted_discovery(monkeypatch):
    a_db = create_database("fed_a")
    with closing(sqlite3.connect(a_db)) as conn:
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, fk_b INTEGER)")
        conn.executemany("INSERT INTO t VALUES (?, ?)", [(i, i) for i in range(1, 200)])
        conn.commit()

    res = run_federated_query(
        ["fed_a"],
        ["SELECT COUNT(*) FROM fed_a.t a, fed_a.t b, fed_a.t c, fed_a.t d"],
        timeout_sec=0.01,
    )
    assert not res.ok and "time limit" in res.error.lower()

    # Declared FKs + cardinality hints
    fks = declared_foreign_keys({
        "orders": {"kind": "table", "columns": [], "foreign_keys": [{"from": "cust_id", "table": "customers", "to": "id"}]}
    })
    assert fks == [{"from": "orders.cust_id", "to": "customers.id", "cardinality": "many_to_one", "source": "declared_fk"}]

    links = infer_cross_db_links({
        "db1": {"schema": {"users": {"kind": "table", "columns": [{"name": "user_id", "pk": True}]}}},
        "db2": {"schema": {"logs": {"kind": "table", "columns": [{"name": "user_id", "pk": False}]}}},
    })
    assert links and links[0]["cardinality"] == "one_to_many" and links[0]["source"] == "heuristic_name_match"
