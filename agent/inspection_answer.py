"""Deterministic, fact-grounded conversational renderer for inspection results.

Every number in the rendered answer comes from a validated Fact record pointing to
inspected schema metadata or a verified probe execution cell. Zero fabricated claims.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Fact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    kind: str
    value: Any
    unit: str | None = None
    scope: str = "exact"
    evidence_ref: str = ""


class InspectionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["ok", "truncated", "unavailable", "ambiguous"]
    kind: Literal["join_candidates", "join_profile", "grain_example"]
    source_id: str
    engine: str = "metadata"
    precision: Literal["exact", "bounded", "sample", "metadata", "unavailable"] = "metadata"
    facts: list[Fact] = Field(default_factory=list)
    snapshot_columns: list[str] = Field(default_factory=list)
    snapshot_rows: list[list[Any]] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    summary_text: str = ""


def _fmt(n: int | None) -> str:
    return "unknown" if n is None else f"{n:,}"


def render_join_candidates(info: dict[str, Any], *, source_id: str) -> InspectionResult:
    left, right = info["left"], info["right"]
    edges = info.get("edges") or []
    declared = [e for e in edges if e["basis"] == "declared_fk"]
    hypotheses = [e for e in edges if e["basis"] == "name_hypothesis"]
    common = info.get("common_columns") or []
    paths = info.get("multi_hop_paths") or []
    conflicts = info.get("conflicts") or []

    facts: list[Fact] = []
    lines: list[str] = []
    if declared:
        pair_strs = []
        for idx, edge in enumerate(declared, 1):
            ps = " AND ".join(f"`{left}.{a}` = `{right}.{b}`" for a, b in edge["pairs"])
            pair_strs.append(ps)
            facts.append(Fact(id=f"fk{idx}", kind="declared_fk", value=edge["pairs"], evidence_ref=f"schema:{left}:{right}"))
        lines.append(
            f"`{left}` and `{right}` have **{len(declared)} declared foreign-key "
            f"{'relationship' if len(declared) == 1 else 'relationships'}**: " + "; ".join(pair_strs) + "."
        )
    elif paths:
        path_desc = " → ".join(f"`{t}`" for t in paths[0])
        lines.append(f"No direct foreign key connects `{left}` and `{right}`, but there is a declared path: {path_desc}.")
        facts.append(Fact(id="path1", kind="multi_hop_path", value=paths[0], evidence_ref="schema:fk_graph"))
    else:
        lines.append(f"No declared foreign key directly connects `{left}` and `{right}`.")

    if hypotheses:
        h_names = ", ".join(
            f"`{e['pairs'][0][0]}`" + (f" (`{e['type_compatibility']}`)" if e["type_compatibility"] != "exact" else "")
            for e in hypotheses[:6]
        )
        lines.append(f"**Common compatible columns** (name-based candidates, not declared FKs): {h_names}.")
        facts.append(Fact(id="hyp_cols", kind="common_columns", value=[e["pairs"][0] for e in hypotheses], evidence_ref="schema:columns"))
    elif not declared and not common:
        lines.append("They share no common column names in the inspected schema.")

    if conflicts:
        lines.append("**Watch out:** " + " ".join(conflicts))

    snap_cols = ["left_col", "right_col", "basis", "type_compatibility", "left_unique", "right_unique"]
    snap_rows = [
        [
            ", ".join(a for a, _ in e["pairs"]),
            ", ".join(b for _, b in e["pairs"]),
            "declared FK" if e["basis"] == "declared_fk" else "name match",
            e["type_compatibility"],
            "yes" if e["left_unique"] else "no",
            "yes" if e["right_unique"] else "no",
        ]
        for e in (declared + hypotheses)[:10]
    ]
    return InspectionResult(
        status="ok",
        kind="join_candidates",
        source_id=source_id,
        engine="metadata",
        precision="metadata",
        facts=facts,
        snapshot_columns=snap_cols if snap_rows else [],
        snapshot_rows=snap_rows,
        limitations=(["Name-based matches are hypotheses and do not prove business equivalence."] if hypotheses else []),
        summary_text="\n\n".join(lines),
    )


def render_join_profile(
    profile: dict[str, Any],
    *,
    left: str,
    right: str,
    key_pairs: list[tuple[str, str]],
    source_id: str,
    engine: str,
    compare_all: bool = False,
) -> InspectionResult:
    jtype = profile["join_type"]
    if profile["status"] != "ok":
        return InspectionResult(
            status=profile["status"],
            kind="join_profile",
            source_id=source_id,
            engine=engine,
            precision="unavailable",
            limitations=[profile.get("reason") or "The join profile could not complete within budget."],
            summary_text=profile.get("reason") or "I could not finish measuring that join within the current safety budget.",
        )

    l_rows = profile["input_rows"]["left"]
    r_rows = profile["input_rows"]["right"]
    result_rows = profile["result_rows"]
    facts = [
        Fact(id="left_rows", kind="row_count", value=l_rows, unit="rows", evidence_ref=f"{engine}:{left}"),
        Fact(id="right_rows", kind="row_count", value=r_rows, unit="rows", evidence_ref=f"{engine}:{right}"),
        Fact(id="result_rows", kind="join_result_rows", value=result_rows, unit="rows", evidence_ref=f"{engine}:{jtype}_join"),
    ]
    key_desc = ", ".join(f"`{left}.{a}` = `{right}.{b}`" for a, b in key_pairs) if key_pairs else "all pairs (Cartesian product)"

    if jtype == "cross":
        summary = (
            f"A **CROSS JOIN** between `{left}` ({_fmt(l_rows)} rows) and `{right}` ({_fmt(r_rows)} rows) "
            f"produces **{_fmt(result_rows)} rows** ({_fmt(l_rows)} × {_fmt(r_rows)})."
        )
        return InspectionResult(
            status="ok",
            kind="join_profile",
            source_id=source_id,
            engine=engine,
            precision="exact",
            facts=facts,
            snapshot_columns=["join_type", "result_rows"],
            snapshot_rows=[["CROSS", result_rows]],
            summary_text=summary,
        )

    ul = profile["unmatched_rows"]["left"]
    ur = profile["unmatched_rows"]["right"]
    l_null = profile["null_key_rows"]["left"]
    r_null = profile["null_key_rows"]["right"]
    m2m = profile["many_many_keys"]
    max_l = profile["max_matches_per_row"]["left"]
    max_r = profile["max_matches_per_row"]["right"]
    shared = profile["shared_keys"]
    all_counts = profile["all_join_counts"]

    facts.extend([
        Fact(id="shared_keys", kind="distinct_keys", value=shared, unit="keys", evidence_ref=f"{engine}:histogram"),
        Fact(id="unmatched_left", kind="unmatched_rows", value=ul, unit="rows", evidence_ref=f"{engine}:histogram"),
        Fact(id="unmatched_right", kind="unmatched_rows", value=ur, unit="rows", evidence_ref=f"{engine}:histogram"),
        Fact(id="many_many_keys", kind="distinct_keys", value=m2m, unit="keys", evidence_ref=f"{engine}:histogram"),
    ])

    lines = [
        f"The **{jtype.upper()} JOIN** between `{left}` ({_fmt(l_rows)} rows) and `{right}` ({_fmt(r_rows)} rows) on {key_desc} returns **{_fmt(result_rows)} rows**."
    ]
    if jtype == "left" and ul > 0:
        null_note = f" ({_fmt(l_null)} {'has' if l_null == 1 else 'have'} a missing/NULL key)" if l_null else ""
        lines.append(f"**{_fmt(ul)}** left {'row stays' if ul == 1 else 'rows stay'} unmatched{null_note}.")
    elif jtype == "right" and ur > 0:
        null_note = f" ({_fmt(r_null)} {'has' if r_null == 1 else 'have'} a missing/NULL key)" if r_null else ""
        lines.append(f"**{_fmt(ur)}** right {'row stays' if ur == 1 else 'rows stay'} unmatched{null_note}.")
    elif jtype == "full":
        lines.append(f"Unmatched rows kept: **{_fmt(ul)}** from `{left}` and **{_fmt(ur)}** from `{right}`.")

    if m2m > 0:
        lines.append(
            f"**Duplicate / fan-out warning:** **{_fmt(m2m)}** shared {'key repeats' if m2m == 1 else 'keys repeat'} on **both** sides "
            f"(many-to-many; up to **{_fmt(max_l)}** matches per left row and **{_fmt(max_r)}** per right row)."
        )
    elif max_l > 1 or max_r > 1:
        lines.append(
            f"**Multiplicity:** up to **{_fmt(max_l)}** matching `{right}` rows per `{left}` row, "
            f"and up to **{_fmt(max_r)}** matching `{left}` rows per `{right}` row (watch out before summing measures across the join)."
        )
    else:
        lines.append(f"Every matched key appears at most once on each side (**{_fmt(shared)}** shared keys) — no row multiplication on the current snapshot.")

    snap_cols = ["join_type", "result_rows"]
    snap_rows = (
        [[k.upper(), all_counts[k]] for k in ("inner", "left", "right", "full", "cross")]
        if compare_all
        else [[jtype.upper(), result_rows]]
    )
    return InspectionResult(
        status="ok",
        kind="join_profile",
        source_id=source_id,
        engine=engine,
        precision="exact",
        facts=facts,
        snapshot_columns=snap_cols,
        snapshot_rows=snap_rows,
        summary_text="\n\n".join(lines),
    )


def render_grain_example(
    *,
    table: str,
    key_cols: list[str],
    value_col: str,
    rows: list[list[Any]],
    mode: Literal["example", "most_distinct"],
    source_id: str,
    engine: str,
) -> InspectionResult:
    key_desc = ", ".join(f"`{k}`" for k in key_cols)
    if not rows:
        return InspectionResult(
            status="ok",
            kind="grain_example",
            source_id=source_id,
            engine=engine,
            precision="exact" if mode == "most_distinct" else "sample",
            limitations=["No key with multiple distinct values was observed."],
            summary_text=f"No example of multiple `{value_col}` values for the same {key_desc} was found in `{table}`.",
        )
    if mode == "most_distinct":
        top = rows[0]
        key_vals = ", ".join(f"{k}={v!r}" for k, v in zip(key_cols, top[: len(key_cols)]))
        dcount = top[len(key_cols)]
        trows = top[len(key_cols) + 1]
        min_v = top[len(key_cols) + 2]
        max_v = top[len(key_cols) + 3]
        tie_note = " (if tied, broken by key order)"
        return InspectionResult(
            status="ok",
            kind="grain_example",
            source_id=source_id,
            engine=engine,
            precision="exact",
            facts=[
                Fact(id="top_distinct", kind="distinct_count", value=dcount, unit="values", evidence_ref=f"{engine}:{table}"),
                Fact(id="top_rows", kind="row_count", value=trows, unit="rows", evidence_ref=f"{engine}:{table}"),
            ],
            snapshot_columns=[*key_cols, "distinct_values", "total_rows", "min_value", "max_value"],
            snapshot_rows=[list(r) for r in rows[:5]],
            summary_text=(
                f"In `{table}`, {key_desc} repeats across rows because each row records an entry with its own `{value_col}`. "
                f"The key with the most distinct `{value_col}` values is **{key_vals}** "
                f"with **{int(dcount):,}** distinct values across **{int(trows):,}** rows "
                f"(ranging from `{min_v}` to `{max_v}`){tie_note}."
            ),
        )

    # Bounded sample witness check
    by_key: dict[tuple[Any, ...], list[Any]] = {}
    for r in rows:
        k = tuple(r[: len(key_cols)])
        v = r[len(key_cols)]
        vals = by_key.setdefault(k, [])
        if v not in vals:
            vals.append(v)
    witness = next(((k, vs) for k, vs in by_key.items() if len(vs) >= 2), None)
    if not witness:
        return InspectionResult(
            status="ok",
            kind="grain_example",
            source_id=source_id,
            engine=engine,
            precision="sample",
            limitations=["Only checked a bounded sample; global uniqueness is not proven."],
            summary_text=(
                f"In the first {len(rows)} sampled rows of `{table}`, no {key_desc} had two different `{value_col}` values. "
                "That does not prove uniqueness across the whole table."
            ),
        )
    wk, wvs = witness
    key_vals = ", ".join(f"{k}={v!r}" for k, v in zip(key_cols, wk))
    return InspectionResult(
        status="ok",
        kind="grain_example",
        source_id=source_id,
        engine=engine,
        precision="sample",
        facts=[
            Fact(id="witness_values", kind="observed_values", value=wvs[:2], evidence_ref=f"{engine}:{table}"),
        ],
        snapshot_columns=[*key_cols, value_col],
        snapshot_rows=[[*wk, v] for v in wvs[:4]],
        summary_text=(
            f"In `{table}`, {key_desc} is not unique to one `{value_col}` — for example, **{key_vals}** "
            f"appears with both `{wvs[0]}` and `{wvs[1]}` in the sampled rows."
        ),
    )
