"""Keep ordered SQLite result pages consistent, including ties at a page boundary."""

from sqlglot import exp
from sqlglot.tokens import TokenType

from safety.sql_guard import SQLiteTokenizer


def can_page(query):
    return (isinstance(query, (exp.Select, exp.SetOperation)) and query.args.get("order") is not None
            and not query.find(exp.Rand) and not any(f.name.lower() == "randomblob" for f in query.find_all(exp.Anonymous)))


def end_of_order(sql):
    """Insert before the outer LIMIT, preserving projection spelling, nested limits and comments."""
    depth = end = 0
    for token in SQLiteTokenizer().tokenize(sql):
        kind = token.token_type
        if depth == 0 and kind in (TokenType.LIMIT, TokenType.SEMICOLON):
            break
        depth += (kind == TokenType.L_PAREN) - (kind == TokenType.R_PAREN)
        end = token.end + 1
    return end


def stable_read_sql(sql, query, connection):
    if not can_page(query):
        return sql
    order = [item.this for item in query.args['order'].expressions]
    projections = query.selects
    if any(item.is_star for item in projections):
        # SQLite expands *, qualified stars and USING joins without reading result rows.
        width = len(connection.execute(sql[:end_of_order(sql)] + ' LIMIT 0').description)
    else:
        width = len(projections)
    positions = {int(item.this) for item in order if isinstance(item, exp.Literal) and item.is_int}
    if width == len(projections) and not any(item.is_star for item in projections):
        for i, item in enumerate(projections, 1):
            if any(term == item.unalias() or (isinstance(term, exp.Column) and not term.table
                   and term.name.casefold() == item.output_name.casefold()) for term in order):
                positions.add(i)
    missing = [str(i) for i in range(1, width + 1) if i not in positions]
    if not missing:
        return sql
    end = end_of_order(sql)
    return sql[:end] + ', ' + ', '.join(missing) + sql[end:]
