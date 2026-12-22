"""General unseen-schema regression tests for canary-discovered defect classes."""
from __future__ import annotations

from sqlglot import parse_one
from sqlglot.optimizer.scope import build_scope

from agent.key_pool import STAGE_TIMEOUT_CAP
from agent.meta_fastpath import looks_like_schema_or_rel_meta
from agent.sql_constraints import _check_order


UNSEEN_HUB_SCHEMA = {
    "assets": {
        "kind": "table",
        "columns": [{"name": "asset_key", "type": "INTEGER", "pk": True}],
        "foreign_keys": [],
    },
    "tags_log": {
        "kind": "table",
        "columns": [{"name": "asset_key", "type": "INTEGER", "pk": False}],
        "foreign_keys": [],
    },
    "reviews": {
        "kind": "table",
        "columns": [{"name": "asset_key", "type": "INTEGER", "pk": False}],
        "foreign_keys": [],
    },
    "archive_links": {
        "kind": "table",
        "columns": [{"name": "item_key", "type": "INTEGER", "pk": False}],
        "foreign_keys": [],
    },
}


def test_sort_bindings_resolves_multiway_union_subquery_positionally():
    sql = """
    SELECT DISTINCT asset_key
    FROM (
        SELECT asset_key FROM assets
        UNION ALL SELECT asset_key FROM tags_log
        UNION ALL SELECT asset_key FROM reviews
        UNION ALL SELECT item_key FROM archive_links
    ) AS merged
    ORDER BY asset_key ASC
    LIMIT 10
    """
    root = build_scope(parse_one(sql, read="sqlite"))
    assert root is not None
    # Requesting assets.asset_key ASC succeeds because position 0 comes from assets.asset_key
    assert _check_order(root, UNSEEN_HUB_SCHEMA, [(None, "assets", "asset_key", False, False)]) is None
    # Requesting archive_links.item_key ASC also succeeds via positional UNION alignment
    assert _check_order(root, UNSEEN_HUB_SCHEMA, [(None, "archive_links", "item_key", False, False)]) is None
    # Direction flip must STILL be rejected
    err_dir = _check_order(root, UNSEEN_HUB_SCHEMA, [(None, "assets", "asset_key", False, True)])
    assert err_dir is not None and "DESC" in err_dir
    # Unrelated column must STILL be rejected
    err_col = _check_order(root, UNSEEN_HUB_SCHEMA, [(None, "assets", "other_col", False, False)])
    assert err_col is not None


def test_schema_and_keys_questions_route_to_fastpath_meta():
    assert looks_like_schema_or_rel_meta("What is the schema and keys of the warehouse database?")
    assert looks_like_schema_or_rel_meta("Show the primary keys and foreign keys of analytics db")
    assert looks_like_schema_or_rel_meta("Describe the tables and relationships of the catalog database")
    assert looks_like_schema_or_rel_meta("Explain the layout and structure of crm")
    # Must NEVER capture real data/compute/write queries
    assert not looks_like_schema_or_rel_meta("How many rows are in the orders table?")
    assert not looks_like_schema_or_rel_meta("Show top 5 customers by total revenue")
    assert not looks_like_schema_or_rel_meta("Delete old keys from the sessions table")


def test_intent_stage_timeout_cap_allows_normal_free_tier_latency():
    assert STAGE_TIMEOUT_CAP["intent"] >= 5.0
    assert STAGE_TIMEOUT_CAP["interpret"] >= 5.5
    assert STAGE_TIMEOUT_CAP["dual_interpret"] >= 5.5


def test_per_provider_slots_isolate_hung_routes():
    from agent.llm import _slots_for_provider

    sem_a = _slots_for_provider("alpha_provider_test")
    sem_b = _slots_for_provider("beta_provider_test")
    assert sem_a is not sem_b
    # Draining provider A must never block provider B
    drained = 0
    while sem_a.acquire(blocking=False):
        drained += 1
    try:
        assert drained >= 1
        assert sem_b.acquire(blocking=False) is True
        sem_b.release()
    finally:
        for _ in range(drained):
            sem_a.release()
