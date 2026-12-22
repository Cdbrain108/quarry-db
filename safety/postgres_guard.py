import re

import sqlglot
from sqlglot import exp

from safety.sql_guard import (
    DDL, DDL_KINDS, READS, WRITES, GuardResult, classify_risk, max_risk, reserved_alias_error, target_of,
)


SAFE_FUNCTIONS = {
    "abs", "arrayagg", "array_agg", "avg", "case", "cast", "ceil", "ceiling", "charlength", "char_length",
    "coalesce", "concat", "concatws", "concat_ws", "count", "currentdate", "currenttimestamp",
    "datepart", "date_part", "date_trunc", "datetrunc", "denserank", "extract", "firstvalue", "floor",
    "greatest", "groupconcat", "if", "lag", "lastvalue", "lead", "least", "left", "length", "lower",
    "max", "min", "nullif", "percentile_cont", "percentile_disc", "percentilecont", "percentiledisc",
    "rank", "replace", "right", "round", "rownumber", "row_number", "sqrt",
    "string_agg", "substring", "sum", "timestamptrunc", "trim", "upper",
}
SAFE_TYPES = {
    "ARRAY", "BIGINT", "BIGSERIAL", "BOOLEAN", "CHAR", "DATE", "DECIMAL", "DOUBLE", "FLOAT", "INT",
    "INTERVAL", "JSON", "JSONB", "REAL", "SERIAL", "SMALLINT", "SMALLSERIAL", "TEXT", "TIME",
    "TIMESTAMP", "TIMESTAMPTZ", "UUID", "VARCHAR",
}
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,62}", re.ASCII)


def postgres_identifier(name: str) -> str:
    if not IDENTIFIER.fullmatch(name):
        raise ValueError("Use plain PostgreSQL identifiers of up to 63 ASCII characters.")
    return name


def postgres_name(node: exp.Expression) -> str:
    return node.name if node.this.args.get("quoted") else node.name.lower()


def identifier_name(node: exp.Identifier) -> str:
    return node.name if node.args.get("quoted") else node.name.lower()


def index_name(expression: exp.Create) -> str:
    node = expression.this.this
    if not isinstance(node, exp.Identifier):
        raise ValueError("Give the index a plain name.")
    return identifier_name(node)


def postgres_target(expression: exp.Expression) -> exp.Expression | None:
    if isinstance(expression, exp.Create) and expression.args["kind"] == "INDEX":
        return expression.this.args["table"]
    return target_of(expression)


def postgres_risk(expression: exp.Expression) -> str:
    if isinstance(expression, READS) and expression.find(exp.Lock):
        return "write"
    return classify_risk(expression)


def validate_postgres(expression: exp.Expression, known: dict[str, str], schema: str) -> None:
    kind = expression.args.get("kind")
    if not (isinstance(expression, (*READS, *WRITES)) or
            isinstance(expression, (exp.Create, exp.Drop)) and kind in DDL_KINDS or
            isinstance(expression, exp.Alter) and kind == "TABLE"):
        raise ValueError("That PostgreSQL statement is outside the supported query and table operations.")
    if expression.find(exp.Command, exp.Into, exp.Dot, exp.TemporaryProperty, exp.VirtualProperty):
        raise ValueError("Qualified functions, SELECT INTO and temporary or virtual objects are unavailable.")
    alter_actions = expression.args.get("actions") or () if isinstance(expression, exp.Alter) else ()
    column_drops = {id(action) for action in alter_actions if isinstance(action, exp.Drop) and
                    action.args.get("kind") in {"COLUMN", "CONSTRAINT"}}
    if any(node is not expression and id(node) not in column_drops and
           isinstance(node, (*WRITES, *DDL)) for node in expression.walk()):
        raise ValueError("Use a separate statement for each SQL write, including writes inside CTEs.")
    if isinstance(expression, DDL):
        if any(expression.args.get(key) for key in ("cascade", "concurrently", "replace", "properties", "materialized")):
            raise ValueError("Use ordinary transactional DDL without CASCADE, CONCURRENTLY or special object properties.")
        if isinstance(expression, exp.Drop) and len(expression.args.get("tables") or ()) > 1:
            raise ValueError("Provide one DROP target per statement.")
        if isinstance(expression, exp.Create) and kind == "TABLE" and expression.args.get("expression"):
            raise ValueError("Create the table first, then use a separate INSERT with a bounded row count.")
        for reference in expression.find_all(exp.Reference):
            options = reference.args.get("options") or ()
            if any(any(action in str(option).upper() for action in ("CASCADE", "SET NULL", "SET DEFAULT")) for option in options):
                raise ValueError("Use foreign keys without automatic update or delete actions.")
        if isinstance(expression, exp.Alter):
            supported = (exp.ColumnDef, exp.AlterColumn, exp.AlterRename, exp.RenameColumn, exp.AddConstraint, exp.Drop)
            if not alter_actions or any(not isinstance(action, supported) or action.args.get("cascade") for action in alter_actions):
                raise ValueError("That ALTER TABLE action is unavailable in a rollback preview.")
    for name in expression.find_all(exp.Identifier):
        postgres_identifier(name.name)
    if error := reserved_alias_error(expression, "postgres"):
        raise ValueError(error)
    for datatype in expression.find_all(exp.DataType):
        if datatype.this.name not in SAFE_TYPES:
            raise ValueError("Use built-in PostgreSQL data types supported by Quarry DB.")
    for function in expression.find_all(exp.Func):
        # SQLGlot represents these standard operators/predicates as Func nodes too.
        if isinstance(function, (exp.And, exp.Or, exp.Exists)):
            continue
        name = function.name.lower() if isinstance(function, exp.Anonymous) else function.key
        if name not in SAFE_FUNCTIONS:
            raise ValueError(f'Function "{name}" is unavailable in the PostgreSQL preview.')
    for column in expression.find_all(exp.Column):
        if column.catalog or (column.db and identifier_name(column.args["db"]) != schema):
            raise ValueError(f"Only the {schema} schema is available.")

    target = postgres_target(expression)
    rename = expression.find(exp.AlterRename) if isinstance(expression, exp.Alter) else None
    if isinstance(expression, (*WRITES, *DDL)) and not isinstance(target, exp.Table):
        raise ValueError("The statement must identify one PostgreSQL target.")
    if isinstance(expression, WRITES) and known.get(postgres_name(target)) == "view":
        raise ValueError("Write to an ordinary table in agent_data.")
    ctes = {identifier_name(alias.this)
            for cte in expression.find_all(exp.CTE) if (alias := cte.args.get("alias"))}
    for table in expression.find_all(exp.Table):
        if table.catalog or (table.db and identifier_name(table.args["db"]) != schema):
            raise ValueError(f"Only the {schema} schema is available.")
        if not isinstance(table.this, exp.Identifier):
            raise ValueError("Table-valued functions are unavailable in PostgreSQL previews.")
        name = postgres_name(table)
        if name.startswith("pg_"):
            raise ValueError("PostgreSQL system objects are unavailable.")
        if rename and table is rename.this:
            if table.db:
                raise ValueError("An ALTER TABLE rename must stay in agent_data.")
            continue
        creating_relation = isinstance(expression, exp.Create) and kind in {"TABLE", "VIEW"}
        if creating_relation and (table is target or table.find_ancestor(exp.Reference) and name == postgres_name(target)):
            continue
        if table is target and isinstance(expression, exp.Drop) and (expression.args.get("exists") or name in known):
            continue
        if known.get(name) in {"table", "view"} or (table is not target and not table.db and name in ctes):
            continue
        names = ", ".join(sorted(n for n, k in known.items() if k != "index")) or "(none)"
        raise ValueError(f'Table "{table.name}" not found. Available tables: {names}.')


def check_postgres(statements: list[str], schema: dict, target_schema: str) -> GuardResult:
    if not 1 <= len(statements) <= 25:
        return GuardResult(False, "Provide 1–25 SQL statements per step.")
    known = {name: entry["kind"] for name, entry in schema.items()}
    expressions = []
    risk = "read"
    try:
        postgres_identifier(target_schema)
        if target_schema != "agent_data":
            raise ValueError("Supabase SQL is restricted to the agent_data schema.")
        for statement in statements:
            if len(statement) > 100_000:
                raise ValueError("Each SQL statement must be under 100,000 characters.")
            parsed = sqlglot.parse(statement, read="postgres")
            if len(parsed) != 1 or parsed[0] is None:
                raise ValueError("Expected exactly one SQL statement per item.")
            expression = parsed[0]
            validate_postgres(expression, known, target_schema)
            risk = max_risk(risk, postgres_risk(expression))
            target = postgres_target(expression)
            if isinstance(expression, exp.Create):
                kind = expression.args["kind"]
                name = index_name(expression) if kind == "INDEX" else postgres_name(target)
                known.setdefault(name, kind.lower())
            elif isinstance(expression, exp.Drop):
                known.pop(postgres_name(target), None)
            elif isinstance(expression, exp.Alter) and (rename := expression.find(exp.AlterRename)):
                known[postgres_name(rename.this)] = known.pop(postgres_name(target), "table")
            expressions.append(expression)
    except (AttributeError, KeyError, ValueError, sqlglot.errors.SqlglotError, RecursionError) as exc:
        return GuardResult(False, str(exc) if isinstance(exc, ValueError) else "Could not parse supported PostgreSQL SQL.")
    return GuardResult(risk=risk, expressions=expressions)
