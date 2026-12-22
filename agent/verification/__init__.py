"""Deterministic AST verification helpers for derived lineage, keys, and contribution grain."""

from agent.verification.contributions import (
    GrainSpec,
    count_preserves_fact_minimum,
    effective_entity_identity,
    extra_columns_functionally_determined,
    supports_ranked_expansion_shape,
)
from agent.verification.expressions import (
    PeriodBucket,
    conditional_metric_scope_errors,
    period_bucket_error,
)
from agent.verification.properties import (
    DerivedSourceInfo,
    resolve_scope_sources,
    unreduced_derived_fanout_error,
)
from agent.verification.proofs import (
    Proof,
    ProofContext,
    ProofStatus,
    ScopeFacts,
    build_proof_context,
    prove_grouped_threshold,
)

__all__ = [
    "DerivedSourceInfo",
    "GrainSpec",
    "PeriodBucket",
    "Proof",
    "ProofContext",
    "ProofStatus",
    "ScopeFacts",
    "build_proof_context",
    "conditional_metric_scope_errors",
    "count_preserves_fact_minimum",
    "effective_entity_identity",
    "extra_columns_functionally_determined",
    "period_bucket_error",
    "prove_grouped_threshold",
    "resolve_scope_sources",
    "supports_ranked_expansion_shape",
    "unreduced_derived_fanout_error",
]
