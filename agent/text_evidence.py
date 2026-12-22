"""Ground literal text searches and distinguish them from claims about an entity."""

import re

from sqlglot import exp

from agent.definitions import definition_scope, schema_binding
from agent.evidence import QUOTED_TEXT, read_question_text, resolve_table_name
from agent.schemas import ColumnInspection, PlanResult, ReadAggregate, ReadPredicate, Step
from agent.sql_constraints import COUNTRY_NAMES, is_origin_country, table_name_forms
from db.discovery import load_glossary_entries
from db.inspector import quote


_COUNT_OR_EXISTS = (r"(?:(?:is|are)(?:\s+there)?|do\s+(?:we|you)\s+have|"
                    r"does\s+(?:the|this)\s+(?:catalog|database)\s+(?:have|contain)|how\s+many|count)"
                    r"\s+(?:(?:any|an?|the)\s+)?")
_ENDING = r"(?:\s+(?:here|there|are there|do we have|in (?:this|the) (?:catalog|database)))?"
_FILM_ORIGIN = re.compile(_COUNT_OR_EXISTS + r"(?:(?P<noun2>[\w-]+)\s+(?:(?:made|produced)\s+in|from)\s+(?P<place>[\w -]+?)|"
                          r"(?P<adjective>[\w -]+?)\s+(?P<noun>[\w-]+))" + _ENDING, re.I)
_FILM_NOUNS = {"movie", "movies", "film", "films"}
_COUNTRY_COLUMNS = {"country", "nation", "nationality", "homeland", "countrycode", "country_code"}
_TAG_VALUE = rf"(?P<value>{QUOTED_TEXT}|[\w-]+)"
_TAG_PATTERNS = [re.compile(p + _ENDING, re.I) for p in (
    rf"(?:is|are) there (?:any |an? |the )?{_TAG_VALUE} (?:user )?tags? (?:in|on) (?:the )?(?P<entity>[\w-]+)",
    _COUNT_OR_EXISTS + rf"(?P<entity>[\w-]+) (?:that are |are )?tagged (?:with |as )?{_TAG_VALUE}",
    _COUNT_OR_EXISTS + rf"(?P<entity>[\w-]+) (?:with|have|has) (?:the |an? )?(?:exact )?(?:user )?tag {_TAG_VALUE}",
    _COUNT_OR_EXISTS + rf"(?P<entity>[\w-]+) (?:with|have|has) (?:the |an? )?(?P<value2>{QUOTED_TEXT}|[\w-]+) (?:user )?tag",
    _COUNT_OR_EXISTS + rf"(?P<entity>[\w-]+) (?:with|have|has) (?:the |an? )?(?:exact )?(?:user )?tags? {_TAG_VALUE}",
)]
def origin_terms(request: str) -> tuple[str, tuple[str, ...], str] | None:
    """Parse '<demonym> <entity>' / '<entity> from <place>' for any catalog entity noun."""
    match = _FILM_ORIGIN.fullmatch(read_question_text(request))
    if not match:
        return None
    name = (match["adjective"] or match["place"]).casefold()
    noun = (match["noun"] or match["noun2"] or "").casefold()
    for adjective, names in COUNTRY_NAMES.items():
        if name == adjective.casefold() or (match["place"] and name == names[0].casefold()):
            return adjective, names, noun
    return None


def film_origin_terms(request: str) -> tuple[str, tuple[str, ...]] | None:
    """Movie/film-only view of `origin_terms`, kept for existing callers."""
    terms = origin_terms(request)
    if not terms or terms[2] not in _FILM_NOUNS:
        return None
    return terms[0], terms[1]


def _id_column(meta) -> str | None:
    cols = meta.get("columns") or []
    by_name = {c["name"].casefold(): c["name"] for c in cols}
    for candidate in ("movieid", "id"):
        if candidate in by_name:
            return by_name[candidate]
    return next((c["name"] for c in cols if c.get("pk")), None)


def resolve_origin_entity(noun: str, schema) -> str | None:
    """Resolve an origin question's noun to a titled catalog table, if there is one.

    A ``title`` column plus an id column is required: people tables
    (students, customers…) and name-only entities go through normal planning,
    where nationality/origin semantics belong to the planner, not this shortcut.
    """
    if not schema:
        return None
    entity = resolve_table_name(noun, schema)
    if not entity and noun in _FILM_NOUNS:
        entity = resolve_table_name("movies", schema)
    if not entity:
        return None
    fields = {c["name"].casefold() for c in schema[entity].get("columns", [])}
    if "title" not in fields or not _id_column(schema[entity]):
        return None
    return entity


def _no_country_evidence(schema, database=None) -> bool:
    """True only when no visible table records origin country and no glossary entry documents an encoding."""
    for meta in schema.values():
        if meta.get("kind") == "index":
            continue
        for col in meta.get("columns", []):
            name = col["name"].casefold()
            if is_origin_country(name) or name in _COUNTRY_COLUMNS or "country" in name:
                return False
    for entry in load_glossary_entries(database):
        blob = " ".join(str(entry.get(k) or "") for k in ("term", "formula", "notes")).casefold()
        if "countr" in blob or "origin" in blob:
            return False
    return True


def explicit_tag_terms(request: str) -> tuple[str, str] | None:
    text = read_question_text(request)
    for pattern in _TAG_PATTERNS:
        if match := pattern.fullmatch(text):
            value = match["value2"] if "value2" in match.groupdict() and match["value2"] else match["value"]
            entity = match["entity"]
            if value[0] in "'\"‘“`":
                value = value[1:-1].strip()
            if not value or value.casefold() in {"a", "an", "the", "any", "no", "not", "some", "this", "that", "these", "those", "as", "with", "tag", "tags"}:
                return None
            return entity, value
    return None


def explicit_tag_match(request, schema, relationship, database):
    terms = explicit_tag_terms(request)
    if not terms:
        return None
    name, value = terms
    entity = resolve_table_name(name, schema)
    if not entity and name.casefold() in {"film", "films"}:
        entity = resolve_table_name("movies", schema)
    table = resolve_table_name("tags", schema)
    if not entity or not table or entity == table:
        return None
    column = next((c["name"] for c in schema[table]["columns"] if c["name"].casefold() == "tag"), None)
    if not column:
        return None
    field = next(c for c in schema[table]["columns"] if c["name"] == column)
    if not re.search(r"text|char|clob", field.get("type") or "", re.I):
        return None
    link = relationship(entity, table)
    if not link:
        # Fall back to a declared FK from tags to entity.
        for fk in schema[table].get("foreign_keys", []):
            if fk["table"].casefold() == entity.casefold():
                link = {"entity_table": entity, "entity_column": fk.get("to") or _id_column(schema[entity]),
                        "fact_table": table, "fact_column": fk["from"], "source": "declared_fk", "coverage": "declared"}
                break
    if not link or not link.get("entity_column"):
        return None
    primary = [c["name"] for c in schema[entity]["columns"] if c.get("pk")]
    if len(primary) == 1:
        key = primary[0]
    elif not primary:
        key = link["entity_column"]
    else:
        return None
    label = "user tag" if "tag" in table.casefold() else "tag"
    return {"entity": entity, "key": key, "table": table, "column": column, "value": value,
            "exact": True, "link": link, "label": label,
            "description": f'with the exact {label} “{value}”',
            "limitation": f"A match in `{table}.{column}` shows the tag was applied; it does not verify production country."}


def movie_origin_evidence(request, schema, observe, database=None):
    """Count by a verified origin-country attribute, or abstain honestly when none is recorded.

    Works for any titled catalog (movies, books, albums…): the entity is resolved
    from the question's noun and must have a title/name plus an id column.
    """
    terms = origin_terms(request)
    if not terms:
        return None
    adjective, names, noun = terms
    entity = resolve_origin_entity(noun, schema)
    if not entity:
        return None
    is_film = entity.casefold() in {"movies", "movie", "films", "film"} or noun in _FILM_NOUNS
    fact = "production country" if is_film else "country of origin"
    fields = {c["name"].casefold(): c for c in schema[entity]["columns"]}
    key = _id_column(schema[entity])
    countries = [c for c in fields.values() if is_origin_country(c["name"])]
    if len(countries) == 1 and re.search(r"text|char|clob", countries[0]["type"], re.I):
        country = countries[0]["name"]
        values = [*names, adjective]
        if not observe(entity, country, values):
            return None  # The source may use another encoding or a separate country relation.
        literals = ", ".join(exp.Literal.string(v.lower()).sql(dialect="sqlite") for v in values)
        alias = "movie_count" if is_film else "entity_count"
        sql = (f"SELECT COUNT(DISTINCT {quote(key)}) AS {alias} FROM {quote(entity)} "
               f"WHERE LOWER(TRIM({quote(country)})) IN ({literals})")
        step = Step(id=1, kind="sql", target_entity=entity, expected_grain="scalar",
                    description=f"Count distinct {entity} by their recorded {country} for {names[0]}.",
                    aggregates=[ReadAggregate(function="COUNT", table=entity, column=key, distinct=True)])
        return PlanResult(requested_entity=entity, requested_fact=fact, steps=[step]), sql

    # Only assert absence when the whole visible schema documents no country
    # evidence and no glossary entry encodes origin country for this database.
    # A new column, view or relationship may still supply it via normal planning.
    if not _no_country_evidence(schema, database):
        return None
    tags = resolve_table_name("tags", schema)
    tag_column = next((c["name"] for c in schema[tags]["columns"] if c["name"].casefold() == "tag"), None) if tags else None
    proposal = [ColumnInspection(table=tags, column=tag_column, match_values=[adjective])] if tag_column else []
    reason = ("The selected tables do not record a movie’s production country." if is_film
              else f"The selected tables do not record country of origin for {entity}.")
    return PlanResult(requested_entity=entity, requested_fact=fact, is_proxy_only=True,
                      cannot_do_reason=reason, inspect_columns=proposal), None


def literal_search_question(result, state, schema, relationship, *, limitation=None):
    """Bind a single literal to a text field and a countable entity before offering it."""
    if result.is_proxy_only and len(result.inspect_columns) == 1:
        proposal = result.inspect_columns[0]
        if len(proposal.match_values) != 1:
            return None
        value = proposal.match_values[0].strip()
    elif len(result.steps) == 1 and len(result.steps[0].predicates) == 1 and not result.steps[0].write_actions:
        proposal = result.steps[0].predicates[0]
        if proposal.operator != "=" or not isinstance(proposal.value, str):
            return None
        value = proposal.value.strip()
    else:
        return None
    entity = resolve_table_name(result.requested_entity, schema)
    binding = schema_binding(proposal.model_dump(), schema)
    if not entity or not binding or not value:
        return None
    table, column = binding["table"], binding["column"]
    field = next(c for c in schema[table]["columns"] if c["name"] == column)
    role = column.casefold().split("_")[-1]
    if role not in {"tag", "label", "notes", "note", "description", "comment", "comments"} or not re.search(
        r"text|char|clob", field.get("type") or "", re.I,
    ):
        return None
    if not _simple_literal_request(read_question_text(state["user_request"]), entity, value):
        return None
    link = relationship(entity, table) if table != entity else None
    if table != entity and not link:
        return None
    primary = [c["name"] for c in schema[entity]["columns"] if c.get("pk")]
    if len(primary) == 1:
        key = primary[0]
    elif not primary and link and not any(fk["table"].casefold() == table.casefold() for fk in schema[entity].get("foreign_keys", [])):
        key = link["entity_column"]  # Referenced parent key (including verified keys on SQLite imports).
    else:
        return None
    exact = role in {"tag", "label"}
    label = "user tag" if role == "tag" and "tag" in table.casefold() else column.replace("_", " ")
    description = (f'with the exact {label} “{value}”' if exact else f'where `{table}.{column}` mentions “{value}”')
    fact = result.requested_fact or f'“{value}” status'
    limitation = limitation or f"A match in `{table}.{column}` cannot verify {fact} for {entity}."
    approved_names = ["yes", "text search", label, "tags" if role == "tag" else "search the text"]
    declined_names = ["no", "no thanks", fact, "verified only"]
    if fact == "production country":
        declined_names.extend(["country", "country of origin"])
    return {"term": fact, "scope": definition_scope(state), "requested_entity": entity,
            "heading": f"{limitation} Would a literal search help?",
            "options": [{"label": f"Count {entity} {description}", "aliases": approved_names, "search": True},
                        {"label": f"Only verified {fact}", "aliases": declined_names}],
            "text_match": {"entity": entity, "key": key, "table": table, "column": column, "value": value,
                           "exact": exact, "link": link, "description": description, "limitation": limitation}}


def _simple_literal_request(request, entity, value):
    """Never replace a scoped population or multi-part request with an unfiltered text count."""
    names = set(table_name_forms(entity))
    if entity.casefold() in {"movies", "films"}:
        names.update(("movie", "movies", "film", "films"))
        if (match := _FILM_ORIGIN.fullmatch(request)) and match["place"]:
            return match["place"].casefold() in {value.casefold(), COUNTRY_NAMES.get(value, ("",))[0].casefold()}
    noun = "(?:" + "|".join(re.escape(n) for n in names) + ")"
    literal = re.escape(value)
    subject = rf"(?:{literal}\s+{noun}|{noun}\s+(?:(?:that|who)\s+are\s+)?{literal})"
    return bool(re.fullmatch(_COUNT_OR_EXISTS + subject + _ENDING, request, re.I))


def boolean_attribute_count(request, schema, observe):
    """A directly named, verified SQLite boolean is stronger evidence than any text mention."""
    request = read_question_text(request)
    if not re.match(_COUNT_OR_EXISTS, request, re.I):
        return None
    matches = []
    for entity, meta in schema.items():
        if meta.get("kind") != "table" or not any(c.get("pk") for c in meta["columns"]):
            continue
        for field in meta["columns"]:
            column = field["name"]
            label = column.casefold().removeprefix("is_").replace("_", " ")
            if (field.get("type") or "").casefold() in {"bool", "boolean"} and _simple_literal_request(request, entity, label):
                matches.append((entity, column, label))
    if len(matches) != 1:
        return None
    entity, column, label = matches[0]
    values = observe(entity, column, [])
    if values is None or not set(values) <= {"0", "1"}:
        return None  # A nonstandard status encoding needs its own evidence.
    alias = label.replace(" ", "_") + "_count"
    step = Step(id=1, kind="sql", target_entity=entity, expected_grain="scalar", description=f"Count {label} {entity}.",
                predicates=[ReadPredicate(table=entity, column=column, operator="=", value=1)],
                aggregates=[ReadAggregate(table=entity, column="*", function="COUNT")])
    sql = f"SELECT COUNT(*) AS {quote(alias)} FROM {quote(entity)} WHERE {quote(column)} = 1"
    return PlanResult(requested_entity=entity, requested_fact=label, steps=[step]), sql


def plan_literal_count(match):
    entity, key, table, column = (match[k] for k in ("entity", "key", "table", "column"))
    source = f"{quote(entity)} AS e"
    owner = "e"
    if link := match["link"]:
        owner = "t"
        source += f" JOIN {quote(table)} AS t ON e.{quote(link['entity_column'])} = t.{quote(link['fact_column'])}"
    field = f"{owner}.{quote(column)}"
    literal = exp.Literal.string(match["value"]).sql(dialect="sqlite")
    condition = (f"LOWER(TRIM({field})) = LOWER({literal})" if match["exact"] else
                 f"INSTR(LOWER({field}), LOWER({literal})) > 0")
    alias = "tagged_movie_count" if entity.casefold() == "movies" and column.casefold() == "tag" else "text_match_count"
    sql = f"SELECT COUNT(DISTINCT e.{quote(key)}) AS {alias} FROM {source} WHERE {condition}"
    step = Step(id=1, kind="sql", target_entity=entity, expected_grain="scalar",
                description=f"Count distinct {entity} {match['description']}.",
                aggregates=[ReadAggregate(function="COUNT", table=entity, column=key, distinct=True)])
    return PlanResult(requested_entity=entity, requested_fact=step.description, steps=[step]), sql
