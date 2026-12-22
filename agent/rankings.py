"""Plan plain entity rankings when a related ratings table supplies both possible measures."""

import re

from sqlglot import exp, parse_one
from sqlglot.errors import SqlglotError

import config
from agent.evidence import read_question_text, resolve_table_name
from agent.schemas import DefinitionOption, DefinitionQuestion, PlanResult, ReadAggregate, ReadColumn, ReadOrderKey, Step
from db.inspector import quote
from db.pagination import can_page, end_of_order
from safety.sql_guard import check


ENTITY_RANKING = re.compile(
    r"(?:(?:please[,\s]+|(?:can|could|would)\s+you\s+))*"
    r"(?:(?:show(?:\s+me)?|give\s+me|find(?:\s+out)?|list|what\s+are|which\s+are)\s+)?"
    r"(?:the\s+)?(?P<rank>top|best)\s+(?:(?P<limit>[1-9]\d{0,3})\s+)?(?P<entity>[a-z][\w]*)"
    r"(?:\s+(?:from|in)\s+(?:it|(?:this|the)\s+(?:database|dataset)))?[.?!]*", re.I,
)

# "Which movies have the most ratings?" names the count measure itself, so it
# needs no clarification between count and average; rank by count directly.
MOST_RATINGS = re.compile(
    r"(?:(?:please[,\s]+|(?:can|could|would)\s+you\s+))*"
    r"(?:which|what)\s+(?P<entity>[a-z][\w]*)\s+(?P<verb>have|has)\s+the\s+most\s+ratings"
    r"(?:\s+(?:from|in)\s+(?:it|(?:this|the)\s+(?:database|dataset)))?[.?!]*", re.I,
)
HIGHEST_RATINGS = re.compile(r"(?:which|what)\s+(?P<entity>[a-z]\w*)\s+"
                             r"(?:are having|have|has|had|received|got)\s+(?:the\s+)?highest (?P<term>ratings?)(?: score)?", re.I)
AVERAGE_RATING_SUBSET = re.compile(
    r"^(?:now\s+)?(?:show(?: me)?|keep|return|list)\s+only\s+those\s+with\s+(?:an?\s+)?average\s+rating\s+"
    r"(?:of\s+)?(?P<op>at least|at most|above|below|>=|<=|>|<|=)\s*(?P<score>-?\d+(?:\.\d+)?)[.?!]*$", re.I,
)
PRIOR_WINNER_REPLY = re.compile(
    r"(?:the [\w ]+ with the |(?:use|pick|choose) (?:the )?)?"
    r"(?P<direction>most|highest|largest|fewest|least|lowest|smallest)\s+(?P<measure>[\w ]+?)"
    r"(?:\s+from (?:that comparison|the (?:previous|prior) result))?"
    r"(?:[.!;]\s*(?:break (?:ties|a tie) by |if tied,? (?:take|pick|choose) (?:the )?)(?P<tie>[\w ]+?)\s+"
    r"(?P<tie_direction>ascending|descending|asc|desc|(?:first|last) alphabetically))?"
    r"(?:[.!;]\s*(?:just|(?:return|show|give) only)\s+(?P<columns>[\w, ]+?)(?:,?\s+please)?)?[.!?]*", re.I,
)


def _rating_link(entity, schema, relationship):
    fact = resolve_table_name("ratings", schema)
    if not entity or not fact or entity == fact:
        return None
    score = next((c["name"] for c in schema[fact]["columns"] if c["name"].casefold() == "rating"
                  and re.search(r"int|real|float|double|numeric|decimal", c.get("type") or "", re.I)), None)
    if not score or any(fk["table"].casefold() == fact.casefold() for fk in schema[entity].get("foreign_keys", [])):
        return None
    link = relationship(entity, fact)
    if not link:
        return None
    key = link["entity_column"]
    names = {c["name"].casefold(): c["name"] for c in schema[entity]["columns"]}
    display = names.get("title") or names.get("name")
    return fact, score, link["fact_column"], [key] + ([display] if display and display != key else [])


def _ranking_sql(entity, fact, score, child, keys, function, limit, *, count_scores=False):
    name = {'COUNT': 'rating_count', 'AVG': 'average_rating', 'MAX': 'highest_rating'}[function]
    columns = ", ".join("e." + quote(key) for key in keys)
    operand = child if function == 'COUNT' and not count_scores else score
    expression = f"{function}(f.{quote(operand)})"
    has_score = f"WHERE f.{quote(score)} IS NOT NULL " if function != "COUNT" else ""
    return (f"SELECT {columns}, scores.{name} FROM ("
            f"SELECT f.{quote(child)} AS entity_key, {expression} AS {name} FROM {quote(fact)} AS f "
            f"{has_score}GROUP BY f.{quote(child)}) AS scores "
            f"JOIN {quote(entity)} AS e ON e.{quote(keys[0])} = scores.entity_key "
            f"ORDER BY scores.{name} DESC, e.{quote(keys[0])} ASC LIMIT {limit}")


def _rating_winners_sql(entity, fact, score, child, keys, function):
    columns = ', '.join(f'e.{quote(key)}' for key in keys)
    value = f'f.{quote(score)}'
    joined = f'FROM {quote(entity)} AS e JOIN {quote(fact)} AS f ON e.{quote(keys[0])} = f.{quote(child)}'
    if function == 'MAX':
        return (f'SELECT DISTINCT {columns}, {value} AS highest_rating {joined} '
                f'WHERE {value} = (SELECT MAX({quote(score)}) FROM {quote(fact)}) ORDER BY e.{quote(keys[0])}')
    # Rank catalog entities by their own means; several may share the highest average.
    output = ', '.join(f'w.{quote(key)}' for key in keys)
    return (f'SELECT {output}, w.average_rating FROM (SELECT {columns}, AVG({value}) AS average_rating, '
            f'DENSE_RANK() OVER (ORDER BY AVG({value}) DESC) AS score_rank {joined} '
            f'WHERE {value} IS NOT NULL GROUP BY {columns}) AS w WHERE w.score_rank = 1 ORDER BY w.{quote(keys[0])}')


def plan_rating_ranking(request, schema, definitions, relationship):
    """Return a checked plan and its SQL, or let the general planner handle the full request."""
    text = read_question_text(request)
    match = ENTITY_RANKING.fullmatch(text)
    most = None
    highest = HIGHEST_RATINGS.fullmatch(text)
    if not match:
        most = MOST_RATINGS.fullmatch(text)
        match = most or highest
        if not match:
            return None
    entity = resolve_table_name(match["entity"], schema)
    if not (source := _rating_link(entity, schema, relationship)):
        return None
    fact, score, child, keys = source
    parent = keys[0]
    average = ReadAggregate(table=fact, column=score, function="AVG")
    count = ReadAggregate(table=fact, column=score if highest else child, function="COUNT")
    if most:
        term = f"most ratings {entity}"
        option_label = "Most frequently rated"
        selected = count
        limit = 1 if match["verb"].casefold() == "has" else 10
        definition_terms = []
    else:
        term = f"highest {highest['term'].lower()}" if highest else f"{match['rank'].lower()} {entity}"
        options = [
            DefinitionOption(label="Highest average rating", aliases=["average rating", "average score"], aggregates=[average]),
            DefinitionOption(label="Most ratings (popularity)" if highest else "Most frequently rated",
                             aliases=["most ratings", "rating count", "number of ratings"], aggregates=[count]),
        ]
        if highest:
            options.insert(1, DefinitionOption(label='Highest individual rating', aggregates=[
                ReadAggregate(table=fact, column=score, function='MAX')]))
            if term == 'highest rating':
                options.pop()  # A single score is ambiguous between its average and its individual maximum.
        choices = DefinitionQuestion(term=term, options=options)
        if not definitions:
            return PlanResult(requested_entity=entity, definition_question=choices), None
        if len(definitions) != 1 or definitions[0]["term"].casefold() != term.casefold():
            return None
        option = definitions[0]["option"]
        measures = option.get("aggregates") or []
        if option.get("predicates") or len(measures) != 1:
            return None
        selected = ReadAggregate.model_validate(measures[0])
        if selected.distinct or selected.model_copy(update={"distinct": None}) not in [opt.aggregates[0] for opt in options]:
            return None
        option_label = option["label"]
        limit = 10 if highest else int(match["limit"] or 10)
        definition_terms = [term]

    if highest and (selected.function == 'MAX' or term == 'highest rating'):
        step = Step(id=1, kind='sql', target_entity=entity, expected_grain=f'one row per {entity}.{parent}',
                    description=f'Return every {entity} tied for the {option_label}, ordered by {parent}.',
                    definition_terms=definition_terms, aggregates=[selected])
        sql = _rating_winners_sql(entity, fact, score, child, keys, selected.function)
        return PlanResult(requested_entity=entity, requested_fact=option_label, steps=[step]), sql

    step = Step(
        id=1, kind="sql", target_entity=entity, description=f"Return up to {limit} {entity} by {option_label}.",
        expected_grain=f"one row per {entity}.{parent}", definition_terms=definition_terms, aggregates=[selected],
        group_by=[ReadColumn(table=entity, column=key) for key in keys],
        order_by=[ReadOrderKey(**selected.model_dump(), direction="DESC"),
                  ReadOrderKey(table=entity, column=parent, direction="ASC")], limit=limit,
    )
    sql = _ranking_sql(entity, fact, score, child, keys, selected.function, limit, count_scores=bool(highest))
    return PlanResult(requested_entity=entity, requested_fact=option_label, steps=[step]), sql


def plan_prior_winner(state, schema):
    """Rank a complete, same-source result by the exact fields named in the reply."""
    prior = state.get("prior_run") or {}
    statements = prior.get("validated_sql") or []
    columns = prior.get("result_columns") or []
    if (prior.get("database") != state["target_db"] or prior.get("result_truncated") is not False
            or len(statements) != 1 or not columns):
        return None
    reply = PRIOR_WINNER_REPLY.fullmatch(state["clarifications"][-1].strip())
    if not reply:
        return None

    names = {re.sub(r"\s+", "_", column.casefold()): column for column in columns}
    if len(names) != len(columns):
        return None
    measure = names.get(re.sub(r"\s+", "_", reply["measure"].casefold()))
    tie = names.get(re.sub(r"\s+", "_", (reply['tie'] or '').casefold()))
    projection = columns
    if reply['columns']:
        requested = re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", reply['columns'].casefold())
        projection = [names.get(re.sub(r"\s+", "_", column.strip())) for column in requested]
    if not measure or (reply['tie'] and (not tie or measure == tie)) or None in projection or len(set(projection)) != len(projection):
        return None

    checked = check(statements, schema)
    if not checked.ok or checked.risk != "read" or len(checked.expressions) != 1:
        return None
    previous = checked.expressions[0]
    if not isinstance(previous, (exp.Select, exp.SetOperation)) or [item.output_name for item in previous.selects] != columns:
        return None

    label_sql = ", ".join(f"prior.{quote(column)}" for column in projection)
    sort_sql = f"prior.{quote(measure)}"
    direction = "DESC" if reply["direction"].casefold() in {"most", "highest", "largest"} else "ASC"
    ranking = [(measure, direction)]
    source_sql = previous.sql(dialect='sqlite')
    if tie:
        tie_direction = 'DESC' if reply['tie_direction'].casefold().startswith(('desc', 'last')) else 'ASC'
        ranking.append((tie, tie_direction))
        sql = (f'SELECT {label_sql} FROM ({source_sql}) AS prior WHERE {sort_sql} IS NOT NULL '
               f'ORDER BY {sort_sql} {direction}, prior.{quote(tie)} {tie_direction} LIMIT 1')
        step = Step(id=1, kind='sql', description=f'Rank by {measure} and break ties by {tie}.', limit=1)
    else:
        # Evaluate the complete previous query once and retain every tied, non-null winner.
        source = 'previous_rows'
        occupied = {table.name.casefold() for table in previous.find_all(exp.Table)}
        while source in occupied:
            source += '_'
        extreme = 'MAX' if direction == 'DESC' else 'MIN'
        sql = (f'WITH {source} AS ({source_sql}) SELECT {label_sql} FROM {source} AS prior '
               f'WHERE {sort_sql} = (SELECT {extreme}({quote(measure)}) FROM {source}) ORDER BY {sort_sql} {direction}')
        step = Step(id=1, kind='sql', description=f'Return all rows tied for the {extreme} of {measure} in the previous result.')
    return PlanResult(requested_fact=measure, steps=[step]), sql, ranking


def plan_next_page(state, schema, request):
    prior = state.get('prior_run') or {}
    statements = prior.get('validated_sql') or []
    if (prior.get('database') != state['target_db'] or not prior.get('result_columns') or 'page_rows' not in prior
            or len(statements) != 1 or len(prior.get('actual_engine_sql') or []) != 1):
        return None
    checked = check(statements, schema)
    if not checked.ok or checked.risk != 'read' or not can_page(query := checked.expressions[0]):
        return None
    subject = (request['subject'] or '').casefold()
    if subject not in {'', 'page', 'rows', 'records', 'results', 'ones', 'items'}:
        table = resolve_table_name(subject, schema)
        if not table or table.casefold() not in {t.name.casefold() for t in query.find_all(exp.Table)}:
            return None
    cap, skipped = query.args.get('limit'), query.args.get('offset')
    if any(clause and not (isinstance(clause.expression, exp.Literal) and clause.expression.is_int)
           for clause in (cap, skipped)):
        return None
    # An unbounded first query exposes its inline preview in the conversation. A requested
    # page advances by its actual length, even when its last page was short or empty.
    returned = prior['page_rows']
    consumed = returned if cap and not prior['result_truncated'] else min(returned, config.CHAT_PREVIEW_ROWS)
    offset = (max(0, int(skipped.expression.this)) if skipped else 0) + consumed
    size = int(request['size'] or (cap.expression.this if cap else 10))
    if not 1 <= size <= config.MAX_RESULT_ROWS:
        return None
    sql = statements[0][:end_of_order(statements[0])] + f' LIMIT {size} OFFSET {offset}'
    return {'id': 1, 'kind': 'sql', 'description': 'Continue the previous ordered result.', 'write_actions': [],
            'verified_read_sql': sql, 'page_offset': offset, 'applied_definitions': prior.get('business_definitions', [])}


def plan_prior_rating_filter(state, schema, relationship):
    """Filter the IDs displayed by a previous rating ranking, preserving their order."""
    match = AVERAGE_RATING_SUBSET.fullmatch(state["user_request"].strip())
    prior = state.get("prior_run") or {}
    statements = prior.get("validated_sql") or []
    grid = prior.get("displayed_result")
    if not match or not grid or len(statements) != 1 or prior.get("database") != state["target_db"]:
        return None
    try:
        previous = parse_one(statements[0], read="sqlite")
    except SqlglotError:
        return None
    joins = previous.args.get("joins") or []
    cap = previous.args.get("limit")
    if len(joins) != 1 or not isinstance(joins[0].this, exp.Table) or not cap or not cap.expression.is_int:
        return None
    entity = resolve_table_name(joins[0].this.name, schema)
    if not (source := _rating_link(entity, schema, relationship)):
        return None
    fact, score, child, keys = source
    original_measure = grid["columns"][-1] if grid["columns"] else ""
    functions = {"rating_count": "COUNT", "average_rating": "AVG"}
    if original_measure not in functions or grid["columns"] != [*keys, original_measure]:
        return None
    original_sql = _ranking_sql(entity, fact, score, child, keys, functions[original_measure], int(cap.expression.this))
    if previous != parse_one(original_sql, read="sqlite"):
        return None
    ids = []
    for row in grid["rows"]:
        if len(row) != len(grid["columns"]) or type(row[0]) is not int:
            return None
        ids.append(str(row[0]))
    if len(ids) != len(set(ids)):
        return None

    parent = f"e.{quote(keys[0])}"
    child_key = f"f.{quote(child)}"
    columns = ", ".join("e." + quote(key) for key in keys)
    average = f"AVG(f.{quote(score)})"
    comparison = {"at least": ">=", "at most": "<=", "above": ">", "below": "<"}.get(match["op"].casefold(), match["op"])
    membership = f"{parent} IN ({', '.join(ids)})" if ids else "1 = 0"
    cases = " ".join(f"WHEN {key} THEN {position}" for position, key in enumerate(ids))
    order = f" ORDER BY CASE {parent} {cases} END" if len(ids) > 1 else ""
    sql = (f"SELECT {columns}, COUNT({child_key}) AS rating_count, {average} AS average_rating "
           f"FROM {quote(fact)} AS f JOIN {quote(entity)} AS e ON {parent} = {child_key} "
           f"WHERE {membership} GROUP BY {columns} HAVING {average} {comparison} {match['score']}{order}")
    step = Step(id=1, kind="sql", target_entity=entity, description="Filter the previously returned entities by average rating.",
                aggregates=[ReadAggregate(table=fact, column=child, function="COUNT"),
                            ReadAggregate(table=fact, column=score, function="AVG")],
                group_by=[ReadColumn(table=entity, column=key) for key in keys])
    return PlanResult(requested_entity=entity, steps=[step]), sql, [entity, keys[0]], ids
