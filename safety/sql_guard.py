from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.tokens import TokenType

import config
from db.manager import clean_identifier


RISK_ORDER = ("read", "write", "destructive")
DDL_KINDS = {"TABLE", "INDEX", "VIEW"}
READS = (exp.Select, exp.SetOperation, exp.Values)
WRITES = (exp.Insert, exp.Update, exp.Delete)
DDL = (exp.Create, exp.Alter, exp.Drop)
BLOCKED_FUNCTIONS = {"load_extension", "readfile", "writefile", "eval", "fts3_tokenizer"}
TABLE_FUNCTIONS = {"json_each", "json_tree", "jsonb_each", "jsonb_tree"}

# Reserved-word alias sets per dialect and AST context (column alias, table alias, CTE name).
# SQLite sets were probed empirically against stdlib sqlite3 (3.49.1): AS-column and
# AS-table contexts reject the same core clause words, implicit column aliases also
# reject operator words (glob/like/match/regexp/indexed), CTE names also reject
# "recursive". Join words (left/right/full/outer/inner/cross/natural) stay legal
# after AS in SQLite, so they are deliberately absent from the column/table sets;
# the implicit forms that sqlglot parses poorly already fail parsing. "cast" is
# likewise legal as a SQLite alias (FROM t cast executes), so it is absent.
# PostgreSQL sets derive from the PostgreSQL fully-reserved keyword categories
# (no PG engine is available here); "asc/desc/end/window" are ColLabel-legal after
# AS, so the column set excludes them while table/CTE contexts keep the full core.
# DuckDB sets were probed against duckdb 2.0.1: AS-column aliases accept every
# probed word, so the column set keeps the implicit-alias rejects minus the
# AS-legal words above; table/CTE contexts share one large reject set.
_SQLITE_AS_BAD = {
    "join", "is", "from", "select", "where", "group", "order", "case", "when", "then",
    "else", "distinct", "all", "and", "or", "not", "in", "between", "exists", "union",
    "except", "intersect", "limit", "having", "on", "using", "collate", "escape",
    "isnull", "notnull", "null", "primary", "foreign", "check", "constraint", "default",
    "references", "unique", "as", "to", "values", "set", "returning", "add", "alter",
    "create", "delete", "drop", "insert", "update", "table", "index", "commit",
    "transaction", "autoincrement", "deferrable", "nothing",
}
_PG_CORE_RESERVED = {
    "all", "analyse", "analyze", "and", "any", "array", "as", "asc", "asymmetric",
    "authorization", "binary", "both", "case", "cast", "check", "collate", "collation",
    "column", "concurrently", "constraint", "create", "cross", "current_catalog",
    "current_date", "current_role", "current_schema", "current_time", "current_timestamp",
    "current_user", "default", "deferrable", "desc", "distinct", "do", "else", "end",
    "except", "false", "fetch", "for", "foreign", "freeze", "from", "full", "grant",
    "group", "having", "ilike", "in", "initially", "inner", "intersect", "into", "is",
    "isnull", "join", "lateral", "leading", "left", "like", "limit", "localtime",
    "localtimestamp", "natural", "not", "notnull", "null", "offset", "on", "only", "or",
    "order", "outer", "overlaps", "placing", "primary", "references", "returning",
    "right", "select", "session_user", "similar", "some", "symmetric", "table",
    "tablesample", "then", "to", "trailing", "true", "union", "unique", "user", "using",
    "variadic", "verbose", "when", "where", "window", "with",
}
_DUCKDB_TABLE_BAD = {
    "asc", "by", "end", "left", "right", "full", "outer", "inner", "cross", "natural",
    "join", "is", "from", "select", "where", "group", "order", "cast", "case", "when",
    "then", "else", "distinct", "all", "and", "or", "not", "in", "like", "glob", "union",
    "except", "intersect", "limit", "having", "on", "using", "window", "collate",
    "isnull", "notnull", "null", "primary", "foreign", "check", "constraint", "default",
    "references", "unique", "as", "to", "returning", "create", "table", "deferrable",
    "desc", "both", "leading", "trailing", "lateral", "authorization", "concurrently",
    "freeze", "ilike", "overlaps", "placing", "similar", "some", "symmetric",
    "tablesample", "true", "false", "verbose", "analyse", "analyze", "any", "array",
    "binary", "column", "do", "fetch", "for", "initially", "only", "variadic", "with",
}
RESERVED_ALIAS_SETS = {
    "sqlite": {
        "column": _SQLITE_AS_BAD | {"glob", "like", "match", "regexp", "indexed"},
        "table": set(_SQLITE_AS_BAD),
        "cte": _SQLITE_AS_BAD | {"recursive"},
    },
    "postgres": {
        "column": _PG_CORE_RESERVED - {"asc", "desc", "end", "window"},
        "table": set(_PG_CORE_RESERVED),
        "cte": set(_PG_CORE_RESERVED),
    },
    "duckdb": {
        "column": {
            "join", "is", "from", "select", "where", "group", "order", "cast", "case",
            "when", "then", "else", "distinct", "all", "and", "or", "not", "in", "like",
            "glob", "union", "except", "intersect", "limit", "having", "on", "using",
            "collate", "escape", "null", "primary", "foreign", "check", "constraint",
            "default", "references", "unique", "as", "to", "returning", "create",
            "table", "deferrable", "both", "leading", "trailing", "lateral",
            "authorization", "concurrently", "freeze", "ilike", "overlaps", "placing",
            "similar", "some", "symmetric", "tablesample", "true", "false", "verbose",
            "analyse", "analyze", "any", "array", "binary", "column", "do", "fetch",
            "for", "initially", "only", "variadic", "with",
        },
        "table": set(_DUCKDB_TABLE_BAD),
        "cte": _DUCKDB_TABLE_BAD | {"recursive"},
    },
}


def reserved_alias_error(expression: exp.Expression, dialect: str = "sqlite") -> str | None:
    """Reject unquoted reserved keywords used as aliases, walked on the sqlglot AST.

    Covers explicit and implicit column aliases (exp.Alias), table aliases
    (exp.TableAlias, including derived tables), CTE names, and CTE/table
    column-name lists. Quoted identifiers pass; operators such as IS NULL are
    not Alias nodes, so they never match. Returns a repairable error or None.
    """
    sets = RESERVED_ALIAS_SETS.get(dialect)
    if sets is None:
        return None

    def check(identifier, context: str) -> str | None:
        if not isinstance(identifier, exp.Identifier) or identifier.args.get("quoted"):
            return None
        if identifier.name.casefold() in sets[context]:
            return (f"Reserved keyword '{identifier.name}' cannot be used as an unquoted "
                    f"{context} alias in {dialect}; quote it or rename the alias.")
        return None

    cte_alias_ids = set()
    for cte in expression.find_all(exp.CTE):
        table_alias = cte.args.get("alias")
        if isinstance(table_alias, exp.TableAlias):
            cte_alias_ids.add(id(table_alias))
            if error := check(table_alias.this, "cte"):
                return error
            for column in table_alias.args.get("columns") or ():
                if error := check(column, "column"):
                    return error
        elif error := check(table_alias, "cte"):
            return error
    for alias in expression.find_all(exp.Alias):
        target = alias.args.get("alias")
        if isinstance(target, exp.TableAlias):
            if error := check(target.this, "table"):
                return error
        elif error := check(target, "column"):
            return error
    for table_alias in expression.find_all(exp.TableAlias):
        if id(table_alias) in cte_alias_ids:
            continue
        if error := check(table_alias.this, "table"):
            return error
        for column in table_alias.args.get("columns") or ():
            if error := check(column, "column"):
                return error
    return None


class SQLiteTokenizer(sqlglot.Dialect.get_or_raise("sqlite").tokenizer_class):
    COMMANDS = set()


@dataclass
class GuardResult:
    ok: bool = True
    error: str | None = None
    risk: str = "read"
    expressions: list[exp.Expression] = field(default_factory=list)


def max_risk(*risks: str) -> str:
    return max(risks, key=RISK_ORDER.index)


def split_statements(sql: str) -> list[str]:
    starts = 0
    statements = []
    tokenizer = SQLiteTokenizer()
    for token in tokenizer.tokenize(sql):
        if token.token_type == TokenType.SEMICOLON:
            statements.append(sql[starts:token.start].strip())
            starts = token.end + 1
    statements.append(sql[starts:].strip())
    return [item for item in statements if tokenizer.tokenize(item)]


def parse_statement(sql: str) -> exp.Expression:
    if len(sql) > 100_000:
        raise ValueError("Each SQL statement must be under 100,000 characters.")
    if len(split_statements(sql)) != 1:
        raise ValueError("Expected exactly one SQL statement per item.")
    tokens = SQLiteTokenizer().tokenize(sql)
    # SQLite's REPLACE shorthand is not parsed as an INSERT by SQLGlot.
    for index, token in enumerate(tokens[:-1]):
        if token.token_type == TokenType.REPLACE and tokens[index + 1].token_type == TokenType.INTO:
            if index == 0 or tokens[index - 1].token_type != TokenType.OR:
                sql = sql[:token.start] + "INSERT OR REPLACE" + sql[token.end + 1:]
            break
    return sqlglot.parse_one(sql, read="sqlite")


def target_of(expression: exp.Expression) -> exp.Expression | None:
    if isinstance(expression, exp.Drop):
        return next(iter(expression.args.get("tables") or ()), expression.this)
    target = expression.this if isinstance(expression, (*WRITES, *DDL)) else None
    return target.this if isinstance(target, exp.Schema) else target


def classify_risk(expression: exp.Expression) -> str:
    if isinstance(expression, READS):
        return "read"
    if isinstance(expression, (exp.Delete, exp.Drop, exp.Alter)):
        return "destructive"
    if isinstance(expression, exp.Update):
        if (expression.args.get("where") is None or expression.args.get("with_") or
                expression.args.get("alternative") == "REPLACE"):
            return "destructive"
    if isinstance(expression, exp.Insert) and expression.args.get("alternative") == "REPLACE":
        return "destructive"
    return "write"


def validate(expression: exp.Expression, known: dict[str, str]) -> None:
    kind = expression.args.get("kind")
    if not (isinstance(expression, (*READS, *WRITES)) or
            isinstance(expression, (exp.Create, exp.Drop)) and kind in DDL_KINDS or
            isinstance(expression, exp.Alter) and kind == "TABLE"):
        raise ValueError("Only SQLite queries, INSERT/UPDATE/DELETE, and supported table, index or view DDL are permitted.")
    if expression.find(exp.TemporaryProperty, exp.VirtualProperty, exp.Into):
        raise ValueError("Temporary or virtual objects and SELECT INTO are not supported.")
    if error := reserved_alias_error(expression, "sqlite"):
        raise ValueError(error)
    for function in expression.find_all(exp.Anonymous):
        name = function.name.lower()
        if name.startswith("pragma_"):
            raise ValueError(
                f'Function "{name}" is not permitted in generated SQL. '
                "Do not use pragma_* functions or sqlite_master catalog queries to answer "
                "schema questions; use only the supplied inspector schema (table and column names) instead."
            )
        if name in BLOCKED_FUNCTIONS:
            raise ValueError(f'Function "{name}" is not permitted.')

    target = target_of(expression)
    rename = expression.find(exp.AlterRename) if isinstance(expression, exp.Alter) else None
    new_names = [node for node in (target if isinstance(expression, exp.Create) else None,
                                   rename.this if rename else None) if node is not None]
    for node in new_names:
        if clean_identifier(node.name) != node.name.lower():
            raise ValueError(f'Use a SQLite workspace identifier for "{node.name}".')
    if isinstance(expression, (*WRITES, *DDL)) and target is None:
        raise ValueError("The statement must identify one target object.")
    if isinstance(expression, exp.Drop) and len(expression.args.get("tables") or ()) > 1:
        raise ValueError("Provide one DROP target per statement.")
    if target is not None and target.name.lower().startswith("sqlite_"):
        raise ValueError("Changes to SQLite internal objects are not permitted.")

    ctes = {cte.alias.lower() for cte in expression.find_all(exp.CTE)}
    tables = {name for name, entry in known.items() if entry != "index"}
    for table in expression.find_all(exp.Table):
        name = table.name.lower()
        if name == config.RECEIPT_TABLE:
            raise ValueError('This table is reserved for managed operation receipts.')
        if table.catalog or (table.db and table.db.lower() != "main"):
            raise ValueError("Only the main database schema is permitted.")
        if isinstance(table.this, exp.Func):
            if table.this.name.lower() in TABLE_FUNCTIONS:
                continue
            raise ValueError("This table-valued function is not supported.")
        if any(table is node for node in new_names):
            continue
        if table is target and isinstance(expression, exp.Drop):
            if expression.args.get("exists") or name in known:
                continue
        if name.startswith("sqlite_") and table is not target:
            continue
        if name in tables or (table is not target and not table.db and name in ctes):
            continue
        if table.find_ancestor(exp.Reference) and any(node.name.lower() == name for node in new_names):
            continue  # A foreign key can reference the table being created.
        raise ValueError(f'Table "{table.name}" not found. Available tables: {", ".join(sorted(tables)) or "(none)"}.')


def check(statements: list[str], schema: dict, *, dialect: str = "sqlite",
          target_schema: str = "agent_data") -> GuardResult:
    if dialect == "postgres":
        from safety.postgres_guard import check_postgres

        return check_postgres(statements, schema, target_schema)
    if dialect != "sqlite":
        return GuardResult(False, "Unsupported SQL dialect.")
    known = {name.lower(): entry["kind"] for name, entry in schema.items()}
    risk = "read"
    expressions = []
    if not 1 <= len(statements) <= 25:
        return GuardResult(False, "Provide 1–25 SQL statements per step.")
    try:
        for sql in statements:
            expression = parse_statement(sql)
            validate(expression, known)
            risk = max_risk(risk, classify_risk(expression))
            target = target_of(expression)
            if isinstance(expression, exp.Create):
                known.setdefault(target.name.lower(), expression.args["kind"].lower())
            elif isinstance(expression, exp.Drop):
                known.pop(target.name.lower(), None)
            elif isinstance(expression, exp.Alter) and (rename := expression.find(exp.AlterRename)):
                known[rename.this.name.lower()] = known.pop(target.name.lower())
            expressions.append(expression)
    except (ValueError, sqlglot.errors.SqlglotError, RecursionError) as exc:
        return GuardResult(False, str(exc) or "SQLite SQL could not be parsed.")
    return GuardResult(risk=risk, expressions=expressions)
