import math
import re
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from agent.llm import invoke_structured


class ArgusNarrativeResult(BaseModel):
    headline: str = Field(description="Concise 1-sentence analytical headline grounded strictly in the provided stats.")
    narrative: str = Field(description="2-4 sentence executive explanation using only numbers from the fact sheet.")
    recommendations: list[str] = Field(default_factory=list, description="Up to 3 concrete follow-up observations.")


def _safe_num(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _frame_from_result(columns: list[str], rows: list[list]) -> pd.DataFrame:
    if not columns:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=columns)
    for col in df.columns:
        series = df[col]
        if series.dtype == object:
            cleaned = series.replace({"": None, "NULL": None, "null": None, "N/A": None, "n/a": None})
            numeric_try = pd.to_numeric(cleaned, errors="coerce")
            non_null = cleaned.dropna()
            if len(non_null) > 0 and numeric_try.notna().sum() / len(non_null) >= 0.85:
                df[col] = numeric_try
            else:
                df[col] = cleaned
    return df


def _logical_type(series: pd.Series, name: str) -> str:
    non_null = series.dropna()
    if len(non_null) == 0:
        return "empty"
    if non_null.nunique() <= 1:
        return "constant"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        if pd.api.types.is_integer_dtype(series):
            if (name.lower().endswith("_id") or name.lower() == "id") and non_null.nunique() == len(non_null):
                return "identifier"
            return "integer"
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    # Check date-like strings cleanly
    sample = non_null.astype(str).head(50)
    if sample.str.match(r"^\d{4}-\d{2}-\d{2}").mean() >= 0.85:
        return "datetime"
    if (name.lower().endswith("_id") or name.lower() == "id") and non_null.nunique() == len(non_null) and len(non_null) > 3:
        return "identifier"
    avg_len = sample.str.len().mean()
    if non_null.nunique() <= min(40, max(10, int(len(non_null) * 0.5))) and avg_len < 60:
        return "categorical"
    return "text"


def _compute_iqr_outliers(series: pd.Series) -> int:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) < 4:
        return 0
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    if iqr <= 0:
        return 0
    return int(((clean < q1 - 1.5 * iqr) | (clean > q3 + 1.5 * iqr)).sum())


def profile_dataframe(df: pd.DataFrame, *, title: str = "Result Dataset") -> dict:
    """Compute deterministic Argus EDA profile, health score, correlations, and chart specs."""
    row_count = int(len(df))
    col_count = int(len(df.columns))
    if row_count == 0 or col_count == 0:
        return {
            "title": title,
            "rows": row_count,
            "columns_count": col_count,
            "health": {"score": 100 if row_count == 0 else 0, "missing_pct": 0.0, "duplicate_rows": 0, "outliers": 0, "constant_cols": 0},
            "columns": [],
            "correlations": [],
            "charts": [],
            "insights": ["The dataset has no rows to profile yet."],
            "fact_sheet": "0 rows returned.",
        }

    total_cells = row_count * col_count
    missing_cells = int(df.isna().sum().sum())
    missing_pct = round((missing_cells / total_cells) * 100, 2) if total_cells else 0.0
    duplicate_rows = int(df.duplicated().sum())

    col_profiles = []
    total_outliers = 0
    constant_cols = 0
    numeric_cols = []
    categorical_cols = []
    datetime_cols = []

    for col in df.columns:
        series = df[col]
        ltype = _logical_type(series, str(col))
        non_null = int(series.notna().sum())
        col_missing_pct = round(((row_count - non_null) / row_count) * 100, 1)
        unique_cnt = int(series.dropna().nunique())
        entry = {
            "name": str(col),
            "logical_type": ltype,
            "non_null": non_null,
            "missing_pct": col_missing_pct,
            "unique": unique_cnt,
        }
        if ltype == "constant":
            constant_cols += 1
        elif ltype in {"numeric", "integer"}:
            numeric_cols.append(str(col))
            num = pd.to_numeric(series, errors="coerce").dropna()
            if len(num) > 0:
                outliers = _compute_iqr_outliers(num)
                total_outliers += outliers
                skew_val = _safe_num(num.skew()) if len(num) > 2 else 0.0
                entry.update({
                    "sum": round(float(num.sum()), 4),
                    "mean": round(float(num.mean()), 4),
                    "median": round(float(num.median()), 4),
                    "std": round(float(num.std(ddof=1)), 4) if len(num) > 1 else 0.0,
                    "min": round(float(num.min()), 4),
                    "max": round(float(num.max()), 4),
                    "skew": round(skew_val or 0.0, 3),
                    "outliers": outliers,
                })
        elif ltype in {"categorical", "boolean"}:
            categorical_cols.append(str(col))
            vc = series.dropna().astype(str).value_counts().head(5)
            entry["top_values"] = [{"value": k, "count": int(v)} for k, v in vc.items()]
        elif ltype == "datetime":
            datetime_cols.append(str(col))
            s_str = series.dropna().astype(str).sort_values()
            if len(s_str) > 0:
                entry["min"] = s_str.iloc[0]
                entry["max"] = s_str.iloc[-1]
        col_profiles.append(entry)

    # Argus health formula: missing (max 40) + duplicates (max 20) + outliers (max 40) + constant (max 10)
    miss_penalty = min(40.0, missing_pct * 0.8)
    dup_penalty = min(20.0, (duplicate_rows / max(1, row_count)) * 40.0)
    out_penalty = min(40.0, (total_outliers / max(1, row_count * max(1, len(numeric_cols)))) * 100.0)
    const_penalty = min(10.0, constant_cols * 3.0)
    health_score = max(0, round(100 - miss_penalty - dup_penalty - out_penalty - const_penalty))

    # Correlations among numeric columns
    correlations = []
    if len(numeric_cols) >= 2 and row_count >= 3:
        corr_df = df[numeric_cols].corr(numeric_only=True)
        for i, col_a in enumerate(numeric_cols):
            for col_b in numeric_cols[i + 1:]:
                r_val = _safe_num(corr_df.loc[col_a, col_b])
                if r_val is not None and abs(r_val) >= 0.25:
                    correlations.append({
                        "col_a": col_a,
                        "col_b": col_b,
                        "r": round(r_val, 3),
                        "strength": "Strong" if abs(r_val) >= 0.7 else "Moderate" if abs(r_val) >= 0.45 else "Mild",
                    })
        correlations.sort(key=lambda item: abs(item["r"]), reverse=True)

    # Build interactive deterministic SVG chart specs
    charts = _build_charts(df, col_profiles, numeric_cols, categorical_cols, datetime_cols)

    # Deterministic grounded insights
    insights = [
        f"Dataset contains {row_count:,} rows across {col_count} columns ({len(numeric_cols)} numeric, {len(categorical_cols)} categorical) with an Argus Health Score of {health_score}/100."
    ]
    if missing_pct > 0:
        insights.append(f"Overall missingness is {missing_pct}% ({missing_cells:,} empty cells).")
    if duplicate_rows > 0:
        insights.append(f"Detected {duplicate_rows:,} duplicate rows.")
    for prof in col_profiles:
        if prof.get("outliers", 0) > 0:
            insights.append(f"Column `{prof['name']}` has {prof['outliers']} statistical IQR outlier(s) (range {prof['min']} to {prof['max']}).")
        if prof["logical_type"] in {"numeric", "integer"} and "mean" in prof:
            insights.append(f"`{prof['name']}` averages {prof['mean']:,.2f} (median {prof['median']:,.2f}, total {prof['sum']:,.2f}).")
            break
    if correlations:
        top_c = correlations[0]
        insights.append(f"{top_c['strength']} correlation between `{top_c['col_a']}` and `{top_c['col_b']}` (Pearson r = {top_c['r']}).")

    fact_lines = [f"Title: {title}", f"Shape: {row_count} rows x {col_count} columns", f"Health: {health_score}/100, Missing: {missing_pct}%, Duplicates: {duplicate_rows}, Outliers: {total_outliers}"]
    for p in col_profiles[:12]:
        if "mean" in p:
            fact_lines.append(f"- {p['name']} ({p['logical_type']}): min={p['min']}, median={p['median']}, mean={p['mean']}, max={p['max']}, sum={p['sum']}, outliers={p.get('outliers', 0)}")
        elif "top_values" in p:
            tops = ", ".join(f"{t['value']} ({t['count']})" for t in p["top_values"][:3])
            fact_lines.append(f"- {p['name']} ({p['logical_type']}): {p['unique']} unique; top={tops}")
        else:
            fact_lines.append(f"- {p['name']} ({p['logical_type']}): {p['unique']} unique, missing={p['missing_pct']}%")
    if correlations:
        fact_lines.append("Correlations: " + "; ".join(f"{c['col_a']} vs {c['col_b']} r={c['r']}" for c in correlations[:4]))

    return {
        "title": title,
        "rows": row_count,
        "columns_count": col_count,
        "health": {
            "score": health_score,
            "missing_pct": missing_pct,
            "duplicate_rows": duplicate_rows,
            "outliers": total_outliers,
            "constant_cols": constant_cols,
        },
        "columns": col_profiles,
        "correlations": correlations[:6],
        "charts": charts,
        "insights": insights[:6],
        "fact_sheet": "\n".join(fact_lines),
    }


def _build_charts(df: pd.DataFrame, profiles: list[dict], numeric_cols: list[str], categorical_cols: list[str], datetime_cols: list[str]) -> list[dict]:
    charts = []
    # 1. Categorical x Numeric breakdown bar chart
    if categorical_cols and numeric_cols:
        cat = categorical_cols[0]
        num = numeric_cols[0]
        grouped = df.groupby(cat, dropna=True)[num].sum(numeric_only=True).sort_values(ascending=False).head(8)
        if len(grouped) > 0:
            charts.append({
                "id": f"bar-{cat}-{num}",
                "type": "bar",
                "title": f"{num} by {cat}",
                "x_label": cat,
                "y_label": f"Total {num}",
                "items": [{"label": str(k), "value": round(float(v), 2)} for k, v in grouped.items() if math.isfinite(float(v))],
            })

    # 2. Time-series trend if datetime + numeric
    if datetime_cols and numeric_cols:
        dt_col = datetime_cols[0]
        num_col = numeric_cols[0]
        grouped = df.groupby(dt_col, dropna=True)[num_col].sum(numeric_only=True).sort_index().head(24)
        if len(grouped) >= 2:
            charts.append({
                "id": f"line-{dt_col}-{num_col}",
                "type": "line",
                "title": f"{num_col} over {dt_col}",
                "x_label": dt_col,
                "y_label": num_col,
                "items": [{"label": str(k), "value": round(float(v), 2)} for k, v in grouped.items() if math.isfinite(float(v))],
            })

    # 3. Numeric distribution histogram
    if numeric_cols:
        num_col = numeric_cols[0]
        vals = pd.to_numeric(df[num_col], errors="coerce").dropna()
        if len(vals) >= 4 and vals.nunique() > 3:
            counts, edges = np.histogram(vals, bins=min(8, max(4, int(math.sqrt(len(vals))))))
            charts.append({
                "id": f"hist-{num_col}",
                "type": "bar",
                "title": f"Distribution of {num_col}",
                "x_label": num_col,
                "y_label": "Rows",
                "items": [
                    {"label": f"{edges[i]:.1f}–{edges[i + 1]:.1f}", "value": int(counts[i])}
                    for i in range(len(counts))
                ],
            })

    # 4. Scatter plot if 2+ numeric columns
    if len(numeric_cols) >= 2 and len(df) >= 3:
        x_col, y_col = numeric_cols[0], numeric_cols[1]
        sub = df[[x_col, y_col]].dropna().head(120)
        if len(sub) >= 3:
            charts.append({
                "id": f"scatter-{x_col}-{y_col}",
                "type": "scatter",
                "title": f"{y_col} vs {x_col}",
                "x_label": x_col,
                "y_label": y_col,
                "points": [
                    {"x": round(float(r[x_col]), 3), "y": round(float(r[y_col]), 3)}
                    for _, r in sub.iterrows()
                ],
            })

    return charts[:3]


def analyze_result(columns: list[str], rows: list[list], *, title: str = "SQL Result", llm=None) -> dict:
    """Run full Argus EDA + optional LLM grounded narration on any SQL query result."""
    df = _frame_from_result(columns, rows)
    profile = profile_dataframe(df, title=title)
    profile["headline"] = profile["insights"][0] if profile["insights"] else "Profile ready."
    profile["narrative"] = " ".join(profile["insights"][:3])
    profile["recommendations"] = []

    if llm is not None and profile["rows"] > 0:
        instructions = (
            "You are Argus AI Analyst. Explain the provided SQL result dataset strictly using numbers in the fact_sheet. "
            "Never invent or estimate any metric not explicitly present in fact_sheet."
        )
        res, _, err, _ = invoke_structured(
            llm, ArgusNarrativeResult, instructions, {"fact_sheet": profile["fact_sheet"]}, 0, None
        )
        if res and not err:
            profile["headline"] = res.headline
            profile["narrative"] = res.narrative
            profile["recommendations"] = res.recommendations
    return profile


def answer_argus_question(columns: list[str], rows: list[list], question: str, *, title: str = "SQL Result", llm=None) -> dict:
    """Answer an analytical follow-up question strictly grounded in the active SQL result DataFrame."""
    df = _frame_from_result(columns, rows)
    profile = profile_dataframe(df, title=title)
    q_low = question.lower()
    matched_facts = [profile["fact_sheet"]]

    # Deterministic column-specific breakdown if user mentions column names
    for col in df.columns:
        if re.search(rf"\b{re.escape(str(col).lower())}\b", q_low):
            prof = next((p for p in profile["columns"] if p["name"] == str(col)), None)
            if prof:
                matched_facts.append(f"Focused column `{col}`: {prof}")
            if pd.api.types.is_numeric_dtype(df[col]):
                s = pd.to_numeric(df[col], errors="coerce").dropna()
                if len(s) > 0:
                    matched_facts.append(f"Top 3 values in `{col}`: {s.nlargest(3).tolist()}, Bottom 3: {s.nsmallest(3).tolist()}")

    parts = []
    if any(w in q_low for w in ("health", "quality", "missing", "clean", "duplicate")):
        h = profile["health"]
        parts.append(
            f"Argus Data Health Score is {h['score']}/100: {h['missing_pct']}% missing cells, "
            f"{h['duplicate_rows']} duplicate rows, {h['outliers']} IQR outliers, and {h['constant_cols']} constant columns."
        )
    if any(w in q_low for w in ("outlier", "anomaly", "unusual", "spike", "extreme")):
        out_cols = [p for p in profile["columns"] if p.get("outliers", 0) > 0]
        if out_cols:
            parts.append("Detected outliers: " + "; ".join(
                f"`{p['name']}` has {p['outliers']} IQR outlier(s) (range {p['min']} to {p['max']})" for p in out_cols
            ) + ".")
        else:
            parts.append(f"No Tukey IQR outliers were detected across the {profile['rows']} rows in `{title}`.")
    if any(w in q_low for w in ("correlat", "relation", "driver", "impact", "depend")):
        if profile["correlations"]:
            parts.append("Key numeric relationships: " + "; ".join(
                f"`{c['col_a']}` vs `{c['col_b']}` ({c['strength']}, r = {c['r']})" for c in profile["correlations"]
            ) + ".")
        else:
            parts.append("No strong linear correlations (|r| >= 0.25) were found among the numeric columns.")
    if not parts:
        # Concise summary grounded in the actual returned rows/columns (no unsolicited health/outlier jargon)
        summary_bits = [f"`{title}` returned {profile['rows']:,} row(s) across {profile['columns_count']} column(s)."]
        for p in profile["columns"][:4]:
            if "mean" in p:
                summary_bits.append(f"`{p['name']}` ranges from {p['min']:,} to {p['max']:,} (total {p['sum']:,.2f}, avg {p['mean']:,.2f}).")
            elif "top_values" in p and p["top_values"]:
                tops = ", ".join(f"{t['value']} ({t['count']})" for t in p["top_values"][:3])
                summary_bits.append(f"Top `{p['name']}` values: {tops}.")
        parts = summary_bits
    answer_text = " ".join(parts)

    if llm is not None and profile["rows"] > 0:
        instructions = (
            "You are Argus AI Analyst answering a follow-up question about a SQL result dataset. "
            "Use ONLY numbers present in facts. Be concise and direct."
        )
        res, _, err, _ = invoke_structured(
            llm,
            ArgusNarrativeResult,
            instructions,
            {"question": question, "facts": "\n".join(matched_facts)},
            0,
            None,
        )
        if res and not err:
            answer_text = f"{res.headline}\n\n{res.narrative}"
            if res.recommendations:
                answer_text += "\n\n" + "\n".join(f"- {rec}" for rec in res.recommendations)

    return {"answer": answer_text, "profile": profile}
