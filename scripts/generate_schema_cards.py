"""Generate crisp, exact ER schema card PNGs from live SQLite workspace DBs.

Reads real table/column/PK/FK metadata via PRAGMA (read-only) and renders
retinal 2x HTML+SVG diagrams via Playwright into frontend/public/schema-cards/.

Usage:
    .venv/Scripts/python.exe scripts/generate_schema_cards.py
"""
from __future__ import annotations

import html
import json
import pathlib
import sqlite3
from typing import Any

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[1]
WS = ROOT / "workspace"
OUT = ROOT / "frontend" / "public" / "schema-cards"

# Known row counts from live catalog (refreshed fallback if sqlite file is huge).
KNOWN_ROWS: dict[str, dict[str, int]] = {
    "imdb": {
        "actors": 817_718,
        "directors": 86_880,
        "directors_genres": 156_562,
        "movies": 388_269,
        "movies_directors": 371_180,
        "movies_genres": 395_119,
        "roles": 3_431_966,
    },
    "movielens_32m": {
        "links": 87_585,
        "movie_genres": 147_090,
        "movies": 87_585,
        "ratings": 32_000_204,
        "tags": 2_000_072,
    },
    "tpch_sf1": {
        "customer": 150_000,
        "lineitem": 6_001_215,
        "nation": 25,
        "orders": 1_500_000,
        "part": 200_000,
        "partsupp": 800_000,
        "region": 5,
        "supplier": 10_000,
    },
}

# Clean hand-tuned grid layouts (coordinates in the 1480x760 diagram canvas).
CARD_SPECS: dict[str, dict[str, Any]] = {
    "imdb": {
        "title": "IMDb Relational Database",
        "subtitle": "5.65M rows · 7 tables · Declared PK/FK graph · Movies, actors, directors, roles & genres",
        "badge": "FLAGSHIP PAIR · DECLARED PK/FK",
        "engine": "SQLite + DuckDB OLAP",
        "size_hint": "391 MB",
        "pair_note": "Pairs with movielens_32m via movies / links.imdbId concepts",
        "footer_prompts": [
            "Which director directed the most movies and what are their top 5 by rankscore?",
            "Top 10 actors with the most distinct roles after year 2000",
            "Genre share breakdown across movies with rankscore >= 8.0",
        ],
        "canvas_w": 1480,
        "canvas_h": 720,
        "positions": {
            "actors": (52, 62, 310),
            "roles": (432, 62, 310),
            "movies": (812, 165, 316),
            "movies_genres": (1186, 62, 248),
            "directors_genres": (52, 430, 310),
            "directors": (432, 430, 310),
            "movies_directors": (812, 468, 316),
        },
        "logical_edges": [],
        "highlights": {"movies": "core", "roles": "bridge", "movies_directors": "bridge"},
    },
    "movielens_32m": {
        "title": "MovieLens 32M Star Hub",
        "subtitle": "34.32M rows · 5 tables · FK-less logical hub on movieId · Ratings, tags, genres & external IDs",
        "badge": "FLAGSHIP PAIR · LOGICAL HUB (movieId)",
        "engine": "DuckDB OLAP Mirror",
        "size_hint": "2.72 GB",
        "pair_note": "No declared FKs — Quarry infers safe joins on shared movieId hub & links.imdbId",
        "footer_prompts": [
            "Top 10 most-rated movies with average rating >= 4.2",
            "Monthly rating volume trend across the entire dataset",
            "Which genres have the highest average rating variance?",
        ],
        "canvas_w": 1480,
        "canvas_h": 720,
        "positions": {
            "ratings": (58, 72, 360),
            "tags": (58, 398, 360),
            "movies": (560, 224, 344),
            "links": (1048, 86, 356),
            "movie_genres": (1048, 398, 356),
        },
        "logical_edges": [
            ("ratings", "movieId", "movies", "movieId", "N : 1 logical"),
            ("tags", "movieId", "movies", "movieId", "N : 1 logical"),
            ("links", "movieId", "movies", "movieId", "1 : 1 logical"),
            ("movie_genres", "movieId", "movies", "movieId", "N : 1 logical"),
        ],
        "highlights": {"movies": "core", "ratings": "fact", "tags": "fact"},
    },
    "tpch_sf1": {
        "title": "TPC-H SF1 Enterprise Benchmark",
        "subtitle": "8.66M rows · 8 tables · Normalized snowflake schema · Orders, line items, parts & supply chain",
        "badge": "ENTERPRISE BENCHMARK · DECLARED PK/FK",
        "engine": "DuckDB OLAP Mirror",
        "size_hint": "1.99 GB",
        "pair_note": "Full TPC-H decision-support schema ideal for multi-hop analytical SQL",
        "footer_prompts": [
            "Total revenue by region and customer market segment",
            "Top 5 suppliers by shipped quantity and average discount",
            "Year-over-year order volume and average order value",
        ],
        "canvas_w": 1480,
        "canvas_h": 800,
        "positions": {
            "region": (44, 46, 250),
            "nation": (356, 46, 260),
            "customer": (690, 46, 296),
            "orders": (1066, 46, 316),
            "supplier": (356, 396, 260),
            "partsupp": (690, 444, 276),
            "part": (1066, 404, 316),
            "lineitem": (44, 396, 250),
        },
        "logical_edges": [],
        "highlights": {"lineitem": "fact", "orders": "core"},
        "max_cols": 8,
    },
}


def fmt_rows(n: int | None) -> str:
    if n is None:
        return ""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}".rstrip("0").rstrip(".") + "M rows"
    if n >= 10_000:
        return f"{n / 1_000:.1f}".rstrip("0").rstrip(".") + "K rows"
    return f"{n:,} rows"


def read_schema(db_name: str) -> dict[str, dict[str, Any]]:
    path = WS / f"{db_name}.db"
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    tables = [
        r[0]
        for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    ]
    out: dict[str, dict[str, Any]] = {}
    for t in tables:
        cols = [
            {"name": r[1], "type": (r[2] or "").upper(), "notnull": bool(r[3]), "pk": bool(r[5])}
            for r in con.execute(f'PRAGMA table_info("{t}")')
        ]
        fks = [
            {"from": r[3], "table": r[2], "to": r[4] or "id"}
            for r in con.execute(f'PRAGMA foreign_key_list("{t}")')
        ]
        row_count = KNOWN_ROWS.get(db_name, {}).get(t)
        if row_count is None:
            row_count = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
        out[t] = {"cols": cols, "fks": fks, "rows": row_count}
    con.close()
    return out


def build_html(db_name: str, spec: dict[str, Any], schema: dict[str, dict[str, Any]], theme: str) -> str:
    is_dark = theme == "night"
    bg = "#07090f" if is_dark else "#f4f7fc"
    panel = "rgba(15, 20, 32, 0.96)" if is_dark else "rgba(255, 255, 255, 0.97)"
    panel_head = "rgba(24, 32, 52, 0.98)" if is_dark else "rgba(238, 243, 252, 0.98)"
    border = "rgba(148, 163, 184, 0.22)" if is_dark else "rgba(15, 23, 42, 0.14)"
    ink = "#f1f5f9" if is_dark else "#0f172a"
    muted = "#94a3b8" if is_dark else "#475569"
    grid_dot = "rgba(148, 163, 184, 0.11)" if is_dark else "rgba(71, 85, 105, 0.10)"
    accent = "#818cf8" if is_dark else "#4f46e5"
    accent2 = "#38bdf8" if is_dark else "#0284c7"
    pk_col = "#fbbf24" if is_dark else "#b45309"
    fk_col = "#60a5fa" if is_dark else "#2563eb"
    logic_col = "#f59e0b" if is_dark else "#d97706"
    fact_border = "rgba(56, 189, 248, 0.55)" if is_dark else "rgba(2, 132, 199, 0.45)"
    core_border = "rgba(129, 140, 248, 0.65)" if is_dark else "rgba(79, 70, 229, 0.5)"
    bridge_border = "rgba(52, 211, 153, 0.48)" if is_dark else "rgba(5, 150, 105, 0.4)"
    chip_bg = "rgba(129, 140, 248, 0.14)" if is_dark else "rgba(79, 70, 229, 0.09)"
    shadow = "0 18px 40px rgba(0, 0, 0, 0.45)" if is_dark else "0 14px 30px rgba(15, 23, 42, 0.08)"
    prompt_bg = "rgba(15, 23, 42, 0.72)" if is_dark else "rgba(255, 255, 255, 0.88)"
    glow_a = "rgba(79, 70, 229, 0.18)" if is_dark else "rgba(79, 70, 229, 0.08)"
    glow_b = "rgba(14, 165, 233, 0.14)" if is_dark else "rgba(14, 165, 233, 0.08)"

    cw, ch = spec["canvas_w"], spec["canvas_h"]
    max_cols = spec.get("max_cols", 12)
    positions = spec["positions"]
    highlights = spec.get("highlights", {})

    # Estimate table card heights accurately to emit crisp edge anchors.
    cards_html: list[str] = []
    boxes: dict[str, dict[str, Any]] = {}
    for tname, (x, y, w) in positions.items():
        info = schema[tname]
        cols = info["cols"]
        shown_cols = cols[:max_cols]
        hidden = len(cols) - len(shown_cols)
        head_h = 54
        row_h = 28
        foot_h = 26 if hidden > 0 else 10
        h = head_h + len(shown_cols) * row_h + foot_h
        role = highlights.get(tname, "")
        c_border = (
            core_border if role == "core"
            else fact_border if role == "fact"
            else bridge_border if role == "bridge"
            else border
        )
        role_tag = (
            f'<span class="role-tag role-{role}">{"HUB" if role == "core" else "FACT" if role == "fact" else "JOIN"}</span>'
            if role else ""
        )
        fk_lookup = {fk["from"]: f'{fk["table"]}.{fk["to"]}' for fk in info["fks"]}
        logical_cols = {
            src_c for s_t, src_c, _, _, _ in spec.get("logical_edges", []) if s_t == tname
        } | {
            dst_c for _, _, d_t, dst_c, _ in spec.get("logical_edges", []) if d_t == tname
        }

        col_rows = []
        col_y: dict[str, float] = {}
        for i, c in enumerate(shown_cols):
            cy = y + head_h + i * row_h + row_h / 2
            col_y[c["name"]] = cy
            badges = []
            if c["pk"]:
                badges.append('<span class="b-pk">PK</span>')
            if c["name"] in fk_lookup:
                badges.append('<span class="b-fk">FK</span>')
            elif c["name"] in logical_cols and not c["pk"]:
                badges.append('<span class="b-log">KEY</span>')
            short_type = c["type"].replace("CHARACTER VARYING", "VARCHAR").replace("INTEGER", "INT")
            if len(short_type) > 12:
                short_type = short_type[:11] + "…"
            type_html = f'<span class="col-type">{html.escape(short_type)}</span>' if short_type else ""
            col_rows.append(
                f'<div class="col-row" style="height:{row_h}px">'
                f'<span class="col-left">{"".join(badges)}<span class="col-name">{html.escape(c["name"])}</span></span>'
                f'{type_html}'
                f'</div>'
            )
        if hidden > 0:
            col_rows.append(f'<div class="col-more">+{hidden} more columns</div>')

        boxes[tname] = {"x": x, "y": y, "w": w, "h": h, "col_y": col_y}
        cards_html.append(
            f'<div class="tbl" style="left:{x}px;top:{y}px;width:{w}px;border-color:{c_border}">'
            f'<div class="tbl-head">'
            f'<div class="tbl-title-line"><span class="tbl-name">{html.escape(tname)}</span>{role_tag}</div>'
            f'<div class="tbl-meta">{html.escape(fmt_rows(info["rows"]))} · {len(cols)} cols</div>'
            f'</div>'
            f'<div class="tbl-body">{"".join(col_rows)}</div>'
            f'</div>'
        )

    # Build declared FK + logical edges SVG.
    edges: list[tuple[str, str, str, str, str, bool]] = []
    for tname, info in schema.items():
        if tname not in boxes:
            continue
        for fk in info["fks"]:
            if fk["table"] in boxes:
                edges.append((tname, fk["from"], fk["table"], fk["to"], "FK", False))
    for s_t, s_c, d_t, d_c, label in spec.get("logical_edges", []):
        if s_t in boxes and d_t in boxes:
            edges.append((s_t, s_c, d_t, d_c, label, True))

    svg_paths: list[str] = []
    for s_t, s_c, d_t, d_c, label, is_logical in edges:
        a, b = boxes[s_t], boxes[d_t]
        ay = a["col_y"].get(s_c, a["y"] + 28)
        by = b["col_y"].get(d_c, b["y"] + 28)
        a_cx, b_cx = a["x"] + a["w"] / 2, b["x"] + b["w"] / 2
        if s_t == "lineitem" and d_t == "orders":
            # Route cleanly down the center gap so it never cuts through supplier/customer boxes.
            ax = a["x"] + a["w"]
            bx = b["x"]
            d = f"M {ax:.1f} {ay:.1f} C {ax + 38:.1f} {ay:.1f}, {ax + 24:.1f} {292:.1f}, {645:.1f} {316:.1f} S {bx - 60:.1f} {by:.1f}, {bx:.1f} {by:.1f}"
            lx, ly = 645, 304
        elif s_t == "lineitem" and d_t == "part":
            ax = a["x"] + a["w"]
            bx = b["x"]
            d = f"M {ax:.1f} {ay:.1f} C {ax + 40:.1f} {ay:.1f}, {640:.1f} {708:.1f}, {995:.1f} {708:.1f} S {bx - 30:.1f} {by:.1f}, {bx:.1f} {by:.1f}"
            lx, ly = 800, 696
        elif abs(a_cx - b_cx) < 80:
            # Stacked vertically: connect via right edge arc.
            ax = a["x"] + a["w"]
            bx = b["x"] + b["w"]
            cp = max(ax, bx) + 56
            d = f"M {ax:.1f} {ay:.1f} C {cp:.1f} {ay:.1f}, {cp:.1f} {by:.1f}, {bx:.1f} {by:.1f}"
            lx, ly = cp - 4, (ay + by) / 2
        elif a_cx < b_cx:
            ax = a["x"] + a["w"]
            bx = b["x"]
            dx = max(46, abs(bx - ax) * 0.45)
            d = f"M {ax:.1f} {ay:.1f} C {ax + dx:.1f} {ay:.1f}, {bx - dx:.1f} {by:.1f}, {bx:.1f} {by:.1f}"
            lx, ly = (ax + bx) / 2, (ay + by) / 2 - 8
        else:
            ax = a["x"]
            bx = b["x"] + b["w"]
            dx = max(46, abs(ax - bx) * 0.45)
            d = f"M {ax:.1f} {ay:.1f} C {ax - dx:.1f} {ay:.1f}, {bx + dx:.1f} {by:.1f}, {bx:.1f} {by:.1f}"
            lx, ly = (ax + bx) / 2, (ay + by) / 2 - 8

        stroke = logic_col if is_logical else accent
        dash = ' stroke-dasharray="7 5"' if is_logical else ""
        marker = "url(#arrow-log)" if is_logical else "url(#arrow-fk)"
        svg_paths.append(
            f'<path d="{d}" fill="none" stroke="{stroke}" stroke-opacity="0.78" stroke-width="2.2"{dash} marker-end="{marker}" />'
            f'<circle cx="{ax:.1f}" cy="{ay:.1f}" r="4.2" fill="{stroke}" />'
        )
        if is_logical:
            svg_paths.append(
                f'<rect x="{lx - 42:.1f}" y="{ly - 10:.1f}" width="84" height="20" rx="10" fill="{bg}" stroke="{stroke}" stroke-opacity="0.65" stroke-width="1"/>'
                f'<text x="{lx:.1f}" y="{ly + 4:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="{stroke}">{html.escape(label)}</text>'
            )

    prompts_html = "".join(
        f'<div class="prompt-pill"><span class="prompt-q">Ask:</span> {html.escape(p)}</div>'
        for p in spec["footer_prompts"]
    )
    total_rows = sum(v["rows"] or 0 for v in schema.values())
    total_cols = sum(len(v["cols"]) for v in schema.values())
    fk_count = sum(len(v["fks"]) for v in schema.values())
    rel_label = f"{fk_count} declared FKs" if fk_count else f"{len(spec.get('logical_edges', []))} logical joins (movieId)"

    return f"""<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: {cw}px;
    height: {ch + 190}px;
    background: {bg};
    color: {ink};
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
    overflow: hidden;
  }}
  .frame {{
    position: relative;
    width: 100%;
    height: 100%;
    background:
      radial-gradient(65% 55% at 15% 0%, {glow_a}, transparent 65%),
      radial-gradient(50% 45% at 92% 10%, {glow_b}, transparent 62%),
      {bg};
    display: flex;
    flex-direction: column;
  }}
  .header {{
    height: 108px;
    padding: 22px 42px 16px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid {border};
  }}
  .badge {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.1em;
    color: {accent};
    background: {chip_bg};
    border: 1px solid {accent}44;
    padding: 4px 10px;
    border-radius: 999px;
    margin-bottom: 8px;
  }}
  .title {{
    font-size: 29px;
    font-weight: 800;
    letter-spacing: -0.025em;
    line-height: 1.1;
  }}
  .subtitle {{
    font-size: 13.5px;
    color: {muted};
    margin-top: 5px;
  }}
  .kpis {{
    display: flex;
    gap: 10px;
  }}
  .kpi {{
    min-width: 112px;
    padding: 10px 14px;
    border-radius: 12px;
    background: {panel};
    border: 1px solid {border};
    text-align: right;
  }}
  .kpi strong {{
    display: block;
    font-size: 17px;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: {ink};
  }}
  .kpi span {{
    font-size: 10.5px;
    color: {muted};
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }}
  .canvas {{
    position: relative;
    width: {cw}px;
    height: {ch}px;
    background-image: radial-gradient({grid_dot} 1.2px, transparent 1.2px);
    background-size: 26px 26px;
  }}
  svg.edges {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
  }}
  .tbl {{
    position: absolute;
    background: {panel};
    border: 1.6px solid {border};
    border-radius: 14px;
    overflow: hidden;
    box-shadow: {shadow};
  }}
  .tbl-head {{
    padding: 10px 13px 8px;
    background: {panel_head};
    border-bottom: 1px solid {border};
  }}
  .tbl-title-line {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }}
  .tbl-name {{
    font-family: "JetBrains Mono", "Cascadia Code", Consolas, monospace;
    font-size: 14.5px;
    font-weight: 700;
    color: {ink};
  }}
  .tbl-meta {{
    font-size: 11px;
    color: {muted};
    margin-top: 2px;
  }}
  .role-tag {{
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.08em;
    padding: 2px 6px;
    border-radius: 999px;
  }}
  .role-core {{ color: {accent}; background: {accent}22; border: 1px solid {accent}55; }}
  .role-fact {{ color: {accent2}; background: {accent2}22; border: 1px solid {accent2}55; }}
  .role-bridge {{ color: #10b981; background: rgba(16,185,129,0.16); border: 1px solid rgba(16,185,129,0.45); }}
  .tbl-body {{ padding: 4px 0 6px; }}
  .col-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0 13px;
    font-size: 12px;
  }}
  .col-left {{ display: flex; align-items: center; gap: 6px; min-width: 0; }}
  .col-name {{
    font-family: "JetBrains Mono", "Cascadia Code", Consolas, monospace;
    color: {ink};
    font-weight: 500;
    white-space: nowrap;
  }}
  .col-type {{
    font-family: "JetBrains Mono", "Cascadia Code", Consolas, monospace;
    font-size: 10.5px;
    color: {muted};
    margin-left: 8px;
  }}
  .b-pk, .b-fk, .b-log {{
    font-size: 8.5px;
    font-weight: 800;
    padding: 1px 4px;
    border-radius: 4px;
    letter-spacing: 0.04em;
  }}
  .b-pk {{ color: {pk_col}; background: {pk_col}24; border: 1px solid {pk_col}66; }}
  .b-fk {{ color: {fk_col}; background: {fk_col}22; border: 1px solid {fk_col}55; }}
  .b-log {{ color: {logic_col}; background: {logic_col}22; border: 1px solid {logic_col}55; }}
  .col-more {{
    padding: 4px 13px 0;
    font-size: 11px;
    color: {muted};
    font-style: italic;
  }}
  .legend {{
    position: absolute;
    right: 34px;
    bottom: 14px;
    display: flex;
    align-items: center;
    gap: 14px;
    background: {panel};
    border: 1px solid {border};
    padding: 7px 14px;
    border-radius: 999px;
    font-size: 11px;
    color: {muted};
  }}
  .leg-dot {{ display: inline-flex; align-items: center; gap: 6px; }}
  .sw-solid {{ width: 18px; height: 2.5px; background: {accent}; border-radius: 2px; }}
  .sw-dash {{ width: 18px; height: 0; border-top: 2.5px dashed {logic_col}; }}
  .footer {{
    height: 82px;
    padding: 12px 42px;
    border-top: 1px solid {border};
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
  }}
  .prompts {{
    display: flex;
    gap: 10px;
    flex-wrap: nowrap;
    overflow: hidden;
  }}
  .prompt-pill {{
    background: {prompt_bg};
    border: 1px solid {border};
    border-radius: 999px;
    padding: 7px 13px;
    font-size: 11.5px;
    color: {ink};
    white-space: nowrap;
  }}
  .prompt-q {{ color: {accent}; font-weight: 700; margin-right: 4px; }}
  .brand {{
    font-size: 11.5px;
    font-weight: 700;
    color: {muted};
    white-space: nowrap;
    letter-spacing: 0.03em;
  }}
  .brand strong {{ color: {accent}; }}
</style>
</head>
<body>
<div class="frame">
  <header class="header">
    <div>
      <div class="badge">{html.escape(spec["badge"])} · {html.escape(spec["engine"])}</div>
      <div class="title">{html.escape(spec["title"])}</div>
      <div class="subtitle">{html.escape(spec["subtitle"])}</div>
    </div>
    <div class="kpis">
      <div class="kpi"><strong>{total_rows:,}</strong><span>Total Rows</span></div>
      <div class="kpi"><strong>{len(schema)}</strong><span>Tables</span></div>
      <div class="kpi"><strong>{total_cols}</strong><span>Columns</span></div>
      <div class="kpi"><strong>{html.escape(spec["size_hint"])}</strong><span>Disk Size</span></div>
    </div>
  </header>

  <main class="canvas">
    <svg class="edges" viewBox="0 0 {cw} {ch}">
      <defs>
        <marker id="arrow-fk" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="{accent}"/>
        </marker>
        <marker id="arrow-log" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="{logic_col}"/>
        </marker>
      </defs>
      {"".join(svg_paths)}
    </svg>
    {"".join(cards_html)}
    <div class="legend">
      <span class="leg-dot"><span class="b-pk">PK</span> Primary Key</span>
      <span class="leg-dot"><span class="b-fk">FK</span> Declared FK</span>
      <span class="leg-dot"><span class="sw-solid"></span> Verified Join</span>
      <span class="leg-dot"><span class="sw-dash"></span> Logical Join (no FK)</span>
      <span>· {html.escape(rel_label)}</span>
    </div>
  </main>

  <footer class="footer">
    <div class="prompts">{prompts_html}</div>
    <div class="brand"><strong>Quarry DB</strong> · Schema Model Card</div>
  </footer>
</div>
</body>
</html>"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {}
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for db_name, spec in CARD_SPECS.items():
            db_path = WS / f"{db_name}.db"
            if not db_path.exists():
                print(f"SKIP missing {db_path}")
                continue
            schema = read_schema(db_name)
            manifest[db_name] = {
                "title": spec["title"],
                "badge": spec["badge"],
                "engine": spec["engine"],
                "size_hint": spec["size_hint"],
                "pair_note": spec["pair_note"],
                "prompts": spec["footer_prompts"],
                "total_rows": sum(v["rows"] or 0 for v in schema.values()),
                "tables": len(schema),
                "columns": sum(len(v["cols"]) for v in schema.values()),
                "declared_fks": sum(len(v["fks"]) for v in schema.values()),
            }
            for theme in ("night", "day"):
                doc = build_html(db_name, spec, schema, theme)
                page = browser.new_page(
                    viewport={"width": spec["canvas_w"], "height": spec["canvas_h"] + 190},
                    device_scale_factor=1.5,
                )
                page.set_content(doc, wait_until="load")
                out_file = OUT / f"{db_name}-{theme}.png"
                page.screenshot(path=str(out_file), full_page=True)
                page.close()
                print(f"WROTE {out_file.relative_to(ROOT)} ({out_file.stat().st_size // 1024} KB)")
        browser.close()
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"WROTE {(OUT / 'manifest.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
