import re
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

import config
from safety.sql_guard import READS, max_risk, reserved_alias_error, split_statements


DUCKDB_BLOCKED_FUNCTIONS = {
    "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_json_auto",
    "read_ndjson", "read_ndjson_auto", "read_text", "read_blob", "glob",
    "sqlite_attach", "sqlite_scan", "postgres_attach", "postgres_scan",
    "http_get", "http_post", "getenv", "current_setting", "set_setting",
    "copy", "export_database", "import_database",
}

EFFECT_ROW_RE = re.compile(r"^(INSERT|UPDATE|DELETE)\s+on\s+([^:]+):\s+([\d,]+)\s+row", re.IGNORECASE)


@dataclass
class FederatedGuardResult:
    ok: bool = True
    error: str | None = None
    expressions: list[exp.Expression] = field(default_factory=list)


def validate_federated_sql(
    statements: list[str],
    schemas_by_db: dict[str, dict],
) -> FederatedGuardResult:
    """Guardian 1 (Federated AST): Allow only read-only DuckDB SELECT/CTE queries over attached workspace DBs."""
    if not 1 <= len(statements) <= 10:
        return FederatedGuardResult(False, "Provide 1–10 federated read statements per step.")
    db_tables = {
        db.lower(): {name.lower() for name, entry in schema.items() if entry.get("kind") != "index"}
        for db, schema in schemas_by_db.items()
    }
    all_tables = {tbl for tbls in db_tables.values() for tbl in tbls}
    expressions = []
    try:
        for sql in statements:
            if len(sql) > 100_000:
                return FederatedGuardResult(False, "Each SQL statement must be under 100,000 characters.")
            if len(split_statements(sql)) != 1:
                return FederatedGuardResult(False, "Expected exactly one SQL statement per item.")
            expr = sqlglot.parse_one(sql, read="duckdb")
            if not isinstance(expr, READS):
                return FederatedGuardResult(False, "Cross-database federated mode only permits read-only SELECT queries.")
            if expr.find(exp.Into):
                return FederatedGuardResult(False, "SELECT INTO is not permitted in federated mode.")
            if error := reserved_alias_error(expr, "duckdb"):
                return FederatedGuardResult(False, error)
            for func in expr.find_all((exp.Anonymous, exp.Func)):
                fname = (getattr(func, "name", None) or func.sql_name() or "").lower()
                if fname in DUCKDB_BLOCKED_FUNCTIONS or fname.startswith(("pragma_", "duckdb_")):
                    return FederatedGuardResult(False, f'Function "{fname}" is not permitted in federated queries.')
            ctes = {cte.alias.lower() for cte in expr.find_all(exp.CTE) if cte.alias}
            for table in expr.find_all(exp.Table):
                tname = table.name.lower()
                qdb = table.db.lower() if table.db else ""
                if table.catalog and table.catalog.lower() not in db_tables:
                    return FederatedGuardResult(False, f'Database "{table.catalog}" is not attached.')
                if qdb:
                    if qdb not in db_tables:
                        return FederatedGuardResult(
                            False,
                            f'Database "{table.db}" is not attached. Available: {", ".join(sorted(schemas_by_db))}.',
                        )
                    if tname not in db_tables[qdb]:
                        return FederatedGuardResult(
                            False,
                            f'Table "{table.db}.{table.name}" not found.',
                        )
                elif tname not in ctes and tname not in all_tables:
                    return FederatedGuardResult(
                        False,
                        f'Table "{table.name}" not found in attached databases.',
                    )
            expressions.append(expr)
    except (ValueError, sqlglot.errors.SqlglotError, RecursionError) as exc:
        return FederatedGuardResult(False, str(exc) or "Federated SQL could not be parsed.")
    return FederatedGuardResult(ok=True, expressions=expressions)


def evaluate_guardians(state: dict) -> dict:
    """Run Volume & Impact, Isolation, and Provenance Guardians prior to risk_gate confirmation."""
    risk = state.get("risk", "read")
    effects = list(state.get("sandbox_effects") or [])
    warnings = list(state.get("warnings") or [])
    changed = dict(state.get("changed_tables") or {})
    federated_dbs = list(state.get("federated_dbs") or [])
    target_db = state.get("target_db")

    max_affected = 0
    bulk_hits = []
    for eff in effects:
        match = EFFECT_ROW_RE.match(eff.strip())
        if match:
            op, obj, raw_count = match.groups()
            count = int(raw_count.replace(",", ""))
            max_affected = max(max_affected, count)
            if count > config.BULK_WRITE_CONFIRM_THRESHOLD:
                bulk_hits.append(f"{op.upper()} on {obj.strip()} affects {count:,} rows (threshold {config.BULK_WRITE_CONFIRM_THRESHOLD:,})")

    if bulk_hits and risk != "destructive":
        risk = max_risk(risk, "destructive")
        warnings.append(
            "Volume Guardian escalated this plan to human approval: " + "; ".join(bulk_hits) + "."
        )

    sources = federated_dbs if federated_dbs else ([target_db] if target_db else [])
    report = {
        "ast_guardian": {"status": "verified", "detail": "SQLGlot AST & read/write policy passed"},
        "volume_guardian": {
            "status": "escalated" if (risk == "destructive" or bulk_hits) else "verified",
            "max_rows_affected": max_affected,
            "threshold": config.BULK_WRITE_CONFIRM_THRESHOLD,
            "detail": "; ".join(bulk_hits) if bulk_hits else (
                "Destructive operation requires approval" if risk == "destructive" else "Within safe row threshold"
            ),
        },
        "isolation_guardian": {
            "status": "verified",
            "detail": "Federated read-only DuckDB isolation" if federated_dbs else (
                "Indexed read-only delete preview" if state.get("deferred_delete_preview") else
                "Zero-copy read-only mode" if state.get("read_only_direct") else "Isolated sandbox + backup lock"
            ),
        },
        "provenance_guardian": {
            "status": "verified",
            "sources": sources,
            "tables_touched": sorted(changed.keys()) if changed else state.get("selected_tables", []),
        },
    }
    return {"risk": risk, "warnings": warnings, "guardian_report": report}
