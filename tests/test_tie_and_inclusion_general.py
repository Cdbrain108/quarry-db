"""General, schema-agnostic regression tests for tie meta-option stripping
and descending-count inclusion_policy equivalence.

Uses completely unseen synthetic schemas (authors/articles, warehouses/shipments)
to prove zero domain/table hardcoding.
"""

from agent.nodes.reconcile import (
    _computable_options,
    _desc_count_ranking_inclusion_equivalent,
    _is_tie_policy_unknown,
    reconcile_node,
)
from agent.state import new_turn_state


AUTHORS_SCHEMA = {
    "authors": {
        "kind": "table",
        "columns": [
            {"name": "id", "type": "INTEGER", "pk": 1, "not_null": True},
            {"name": "full_name", "type": "TEXT", "pk": 0, "not_null": True},
        ],
        "foreign_keys": [],
    },
    "articles": {
        "kind": "table",
        "columns": [
            {"name": "article_id", "type": "INTEGER", "pk": 1, "not_null": True},
            {"name": "author_id", "type": "INTEGER", "pk": 0, "not_null": True},
        ],
        "foreign_keys": [{"from": "author_id", "table": "authors", "to": "id"}],
    },
}


def _author_spec(*, inclusion_policy="matched_only", limit=1, order="desc", unknowns=None, having=None):
    return {
        "entity": "authors",
        "tables_needed": ["authors", "articles"],
        "measures": [
            {
                "name": "article_count",
                "aggregate": "COUNT",
                "column": {"table": "articles", "column": "article_id"},
            }
        ],
        "group_by": [{"table": "authors", "column": "id"}, {"table": "authors", "column": "full_name"}],
        "filters": [],
        "having": having or [],
        "order_by": [f"article_count {order}"],
        "limit": limit,
        "tie_policy": "exact_limit",
        "inclusion_policy": inclusion_policy,
        "confidence": "high",
        "requires_planning": False,
        "missing_facts": [],
        "assumptions": [],
        "unknowns": unknowns or [],
        "restated_request": "Find the author with the highest count of articles.",
    }


def test_computable_options_strips_meta_control_choices():
    opts = _computable_options([
        "return only one author using deterministic_one by authors.id",
        "return all authors tied for the highest article_count",
        "clarify tied handling",
        "ask the user how to proceed",
        "request clarification on ties",
    ])
    assert opts == [
        "return only one author using deterministic_one by authors.id",
        "return all authors tied for the highest article_count",
    ]


def test_is_tie_policy_unknown_handles_tied_entity_handling_and_strips_meta_option():
    assert _is_tie_policy_unknown(
        {
            "term": "tied highest author handling",
            "options": [
                "return only one author using deterministic_one by authors.id",
                "return all authors tied for the highest article_count",
                "clarify tied handling",
            ],
        },
        allow_single=False,
    )
    assert _is_tie_policy_unknown(
        {
            "term": "tied top warehouse policy",
            "options": [
                "keep all tied warehouses",
                "return one warehouse by id asc",
            ],
        },
        allow_single=False,
    )
    assert not _is_tie_policy_unknown(
        {
            "term": "metric definition",
            "options": ["revenue before tax", "revenue after tax"],
        },
        allow_single=False,
    )


def test_reconcile_resolves_tied_unknown_and_desc_count_inclusion_without_clarifying():
    state = new_turn_state("which author published highest count of articles", None)
    state.update(
        intent="data_question",
        backend="sqlite",
        target_db="pub",
        env_status="ok",
        schema=AUTHORS_SCHEMA,
        live_schema=AUTHORS_SCHEMA,
        interp_a=_author_spec(
            inclusion_policy="include_unmatched",
            unknowns=[{
                "term": "tied highest author handling",
                "options": [
                    "return only one author using deterministic_one by authors.id",
                    "return all authors tied for the highest article_count",
                    "clarify tied handling",
                ],
            }],
        ),
        interp_b=_author_spec(inclusion_policy="matched_only"),
    )
    out = reconcile_node(state)
    assert not out.get("questions"), f"Unexpected clarification: {out.get('questions')}"
    assert out.get("spec") is not None
    assert out["spec"]["limit"] == 1
    assert out["spec"]["tie_policy"] == "exact_limit"


def test_desc_count_inclusion_equivalence_preserves_non_equivalent_cases():
    a = _author_spec(inclusion_policy="include_unmatched")
    b = _author_spec(inclusion_policy="matched_only")
    assert _desc_count_ranking_inclusion_equivalent(a, b, "which author has highest count of articles", AUTHORS_SCHEMA)

    # Ascending / lowest count MUST keep inclusion_policy difference
    assert not _desc_count_ranking_inclusion_equivalent(
        _author_spec(inclusion_policy="include_unmatched", order="asc"),
        _author_spec(inclusion_policy="matched_only", order="asc"),
        "which author has lowest count of articles",
        AUTHORS_SCHEMA,
    )
    # Full population (limit=None) MUST keep inclusion_policy difference
    assert not _desc_count_ranking_inclusion_equivalent(
        _author_spec(inclusion_policy="include_unmatched", limit=None),
        _author_spec(inclusion_policy="matched_only", limit=None),
        "count articles per author",
        AUTHORS_SCHEMA,
    )
    # Explicit unmatched/zero wording MUST keep inclusion_policy difference
    assert not _desc_count_ranking_inclusion_equivalent(
        a, b, "highest count of articles including authors with zero articles", AUTHORS_SCHEMA
    )
    # HAVING admitting 0 MUST keep inclusion_policy difference
    zero_having = [{
        "aggregate": "COUNT",
        "column": {"table": "articles", "column": "article_id"},
        "operator": "=",
        "threshold": 0,
    }]
    assert not _desc_count_ranking_inclusion_equivalent(
        _author_spec(inclusion_policy="include_unmatched", having=zero_having),
        _author_spec(inclusion_policy="matched_only", having=zero_having),
        "which author has highest count of articles",
        AUTHORS_SCHEMA,
    )


def test_schema_overview_fastpath_matches_tables_and_columns_are_in_db():
    from agent.meta_fastpath import looks_like_schema_or_rel_meta

    assert looks_like_schema_or_rel_meta("What tables and columns are in this database?")
    assert looks_like_schema_or_rel_meta("which tables exist in this db?")
    assert looks_like_schema_or_rel_meta("show tables, columns and keys of warehouse")
    assert not looks_like_schema_or_rel_meta("how many rows are in orders")


def test_integer_bound_equivalence_and_null_ignoring_avg_not_null():
    from agent.nodes.reconcile import diff_specs

    schema = {
        "entries": {
            "kind": "table",
            "columns": [
                {"name": "entry_id", "type": "INTEGER", "pk": 1, "not_null": True},
                {"name": "category", "type": "TEXT", "pk": 0, "not_null": True},
                {"name": "pub_year", "type": "INTEGER", "pk": 0, "not_null": False},
                {"name": "score", "type": "REAL", "pk": 0, "not_null": False},
            ],
            "foreign_keys": [],
        }
    }
    base = {
        "entity": "entries",
        "tables_needed": ["entries"],
        "measures": [{"name": "avg_score", "aggregate": "AVG", "column": {"table": "entries", "column": "score"}}],
        "group_by": [{"table": "entries", "column": "category"}],
        "having": [],
        "order_by": ["avg_score desc"],
        "limit": 5,
        "tie_policy": "exact_limit",
        "inclusion_policy": "matched_only",
        "confidence": "high",
        "requires_planning": False,
        "missing_facts": [],
        "assumptions": [],
        "unknowns": [],
        "restated_request": "Top 5 categories by average score from 2010 onward.",
    }
    a = {**base, "filters": [{"column": {"table": "entries", "column": "pub_year"}, "operator": ">=", "value": "2010", "origin": "user_words"}]}
    b = {**base, "filters": [{"column": {"table": "entries", "column": "pub_year"}, "operator": ">", "value": "2009", "origin": "user_words"}]}
    assert diff_specs(a, b, schema) == []

    # Extra NOT NULL on AVG(score) on a descending top-5 resolves silently in reconcile_node
    c = {**a, "filters": [*a["filters"], {"column": {"table": "entries", "column": "score"}, "operator": "not_null", "value": None, "origin": "user_words"}]}
    state = new_turn_state("top 5 categories by average score from 2010 onward", None)
    state.update(
        intent="data_question", backend="sqlite", target_db="cat", env_status="ok",
        schema=schema, live_schema=schema, interp_a=a, interp_b=c,
    )
    out = reconcile_node(state)
    assert not out.get("questions"), f"Unexpected clarification: {out.get('questions')}"
    assert out.get("spec") is not None


def test_anaphoric_prior_binding_recognized_even_without_origin_tag():
    state = new_turn_state("name their top 5 articles by article_id", None)
    articles_spec_base = {
        "entity": "articles",
        "tables_needed": ["articles", "authors"],
        "measures": [],
        "group_by": [],
        "having": [],
        "order_by": ["articles.article_id desc"],
        "limit": 5,
        "tie_policy": "exact_limit",
        "inclusion_policy": "matched_only",
        "confidence": "high",
        "requires_planning": False,
        "missing_facts": [],
        "assumptions": [],
        "unknowns": [],
        "restated_request": "Top 5 articles for the prior author.",
    }
    dropped = {**articles_spec_base, "filters": []}
    bound_no_origin = {
        **articles_spec_base,
        "filters": [{"column": {"table": "authors", "column": "full_name"}, "operator": "=", "value": "Ada Lovelace", "origin": "user_words"}],
    }
    state.update(
        intent="data_question", backend="sqlite", target_db="pub", env_status="ok",
        schema=AUTHORS_SCHEMA, live_schema=AUTHORS_SCHEMA,
        interp_a=dropped, interp_b=bound_no_origin,
        prior_run={"result_bindings": {"sample_rows": [{"id": 7, "full_name": "Ada Lovelace", "article_count": 42}]}},
    )
    out = reconcile_node(state)
    assert not out.get("questions"), f"Unexpected clarification: {out.get('questions')}"
    assert out.get("spec") is not None
    assert len(out["spec"]["filters"]) == 1
    assert out["spec"]["filters"][0]["value"] == "Ada Lovelace"


def test_filter_followup_preserves_prior_limit_when_one_reader_drops_it():
    state = new_turn_state("now only articles after 2020", None)
    base = _author_spec(inclusion_policy="matched_only", limit=5)
    filt = [{"column": {"table": "articles", "column": "article_id"}, "operator": ">", "value": "100", "origin": "user_words"}]
    with_lim = {**base, "limit": 5, "filters": filt}
    dropped_lim = {**base, "limit": None, "filters": filt}
    state.update(
        intent="data_question", backend="sqlite", target_db="pub", env_status="ok",
        schema=AUTHORS_SCHEMA, live_schema=AUTHORS_SCHEMA,
        interp_a=with_lim, interp_b=dropped_lim,
        prior_run={"spec": {**base, "limit": 5}},
    )
    out = reconcile_node(state)
    assert not out.get("questions"), f"Unexpected clarification: {out.get('questions')}"
    assert out.get("spec") is not None
    assert out["spec"]["limit"] == 5
