"""Shared output requirements for coordinated read clauses."""

from agent.grounding import words


def _metric(tokens):
    for i, token in enumerate(tokens):
        if token in {"average", "avg", "mean"}:
            return "AVG"
        if token in {"percentage", "percent", "share", "proportion", "ratio"}:
            return "PCT"
        if token == "count" or tokens[i:i + 2] in (["how", "many"], ["number", "of"]):
            return "COUNT_DISTINCT" if {"distinct", "unique"}.intersection(tokens[i + 1:i + 4]) else "COUNT"
        if token in {"sum", "total", "revenue", "sales", "spend"}:
            # Skip "total ratings" when followed closely by a counted noun without monetary/sum wording
            if token == "total" and i + 1 < len(tokens) and tokens[i + 1] in {"count", "number"}:
                continue
            return "SUM"
    return None


def companion_outputs(left: str, right: str) -> tuple[str, ...]:
    """Bind a second metric to a named population, ranked group or scalar summary.

    Input comes from the splitter with quoted values and parentheses masked.
    Do not combine independent commands or a second independently ranked result.
    """
    first, second = words(left), words(right)
    if not first or not second or second[0] not in {"how", "what", "average", "avg"}:
        return ()
    if {"top", "bottom", "first", "last", "separately", "instead"}.intersection(second):
        return ()
    a, b = _metric(first), _metric(second)
    if not a or not b or a == b:
        return ()
    linked = {"its", "their", "they", "each", "it"}.intersection(second)
    linked = linked or any(token == "that" and second[i + 1] in first
                           for i, token in enumerate(second[:-1]))
    # Two scalar measures joined in one question can share a leading filter.
    _scalar_pair_ok = (
        (first[:2] == ["how", "many"] and b in {"AVG", "SUM", "PCT"})
        or (a == "PCT" and b in {"COUNT", "COUNT_DISTINCT", "SUM", "AVG"})
    )
    scalar = (_scalar_pair_ok
              and not {"per", "by", "each", "every", "top", "bottom"}.intersection(first)
              and not {"per", "by", "in", "during", "from", "for", "where"}.intersection(second))
    return (a, b) if linked or scalar else ()
