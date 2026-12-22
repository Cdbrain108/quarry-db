"""Resolve the relationship a grouped measure uses in the selected SQLite schema."""

import re

from agent.definitions import definition_scope, schema_binding
from agent.evidence import GROUPED_COUNT_OUTPUT, read_question_text, resolve_table_name
from agent.schemas import PlanResult, ReadAggregate, ReadColumn, ReadOrderKey, Step
from agent.sql_constraints import COUNT_TOKEN, table_name_forms
from db.inspector import quote
from db.relationships import declared_metric_paths


_GROUPED_TOTAL = re.compile(
    r"(?:please\s+)?(?:show(?: me)?|give me|return|calculate|list)\s+(?:the\s+)?(?:total|sum)\s+(?:of\s+)?"
    r"(?:(?P<fact>\w+)\.)?(?P<measure>\w+)\s+(?:grouped\s+)?by\s+(?:the\s+)?"
    r"(?:(?P<role>\w+)['’]s\s+)?(?P<label>\w+(?:[ .]\w+){0,2})[.?!]*", re.I,
)
_GROUPED_COUNT = re.compile(
    r"(?:how many|count|(?:show(?: me)? |give me )?(?:the )?number of)\s+(?P<fact>\w+)\s+"
    r"(?:per|by|for each)\s+(?P<entity>\w+)", re.I,
)
RANK_BY = re.compile(rf'\b(?P<direction>top|bottom)\s+{COUNT_TOKEN}\s+(?P<entity>[\w ]+?)\s+by\s+(?:the\s+)?', re.I)


def catalog_rank(request, schema, glossary):
    """Resolve an explicitly ranked metric through a single catalog definition and fact-to-entity path."""
    rank = RANK_BY.search(request)
    if not rank or not (entity := resolve_table_name(rank['entity'], schema)):
        return None
    phrase = re.split(r'[.?!;,\n]', request[rank.end():], maxsplit=1)[0].strip().casefold()
    entries = [entry for entry in glossary if phrase in {
        str(term).strip().casefold() for term in [entry['term'], *entry.get('aliases', [])]
    }]
    if len(entries) != 1:
        return None
    expr = re.fullmatch(r'\s*(SUM|AVG|MIN|MAX)\s*\(\s*(\w+)\.(\w+)\s*\)\s*', entries[0]['formula'], re.I)
    if not expr:
        return None
    metric = schema_binding({'function': expr[1].upper(), 'table': expr[2], 'column': expr[3], 'distinct': False}, schema)
    if not metric or len(declared_metric_paths(schema, metric['table'], entity) or []) != 1:
        return None
    return entity, metric, 'DESC' if rank['direction'].casefold() == 'top' else 'ASC'


def bind_catalog_rank(step, rank):
    """Replace the single proposed rank metric, retaining independent sort keys and other clauses."""
    if not rank or len(step['aggregates']) > 1 or step.get('target_entity') != rank[0]:
        return False
    _, metric, direction = rank
    previous = step['aggregates']
    order = step['order_by']
    if order and (not previous or any(order[0].get(k) != previous[0].get(k) for k in ('function', 'table', 'column'))):
        return False
    step['aggregates'] = [metric]
    step['order_by'] = [{**metric, 'direction': direction}, *order[1:]]
    step['description'] = (f"Rank {rank[0]} by the catalog metric {metric['function']}({metric['table']}.{metric['column']}). "
                           + step['description'])[:1200]
    return True


def grouped_count_role_question(request, state, schema):
    """Offer actual role keys for an unqualified 'how many X per Y' with competing direct FKs."""
    head, *tail = re.split(r"[.?!;]+\s*", read_question_text(request), maxsplit=1)
    count = _GROUPED_COUNT.fullmatch(head)
    output = GROUPED_COUNT_OUTPUT.fullmatch(tail[0]) if tail else None
    if not count or (tail and not output):
        return None
    entity = resolve_table_name(count["entity"], schema)
    fact = resolve_table_name(count["fact"], schema)
    if not entity or not fact or entity == fact:
        return None
    paths = declared_metric_paths(schema, fact, entity)
    if not paths or not 2 <= len(paths) <= 4 or any(len(path) != 1 for path in paths):
        return None  # Composite keys and multi-hop paths aren't interchangeable column choices.
    options = []
    for (link,) in sorted(paths, key=lambda path: path[0]["fact_column"]):
        column = link["fact_column"]
        label = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", column).replace("_", " ").lower()
        options.append({"label": label, "aliases": [column], "metric_relationship": link})
    if len({option["label"] for option in options}) != len(options):
        return None
    question = {"term": f"{fact} per {entity}", "heading": f"Which field on {fact} should I use to count by {entity}?",
                "scope": definition_scope(state), "options": options}
    if output:
        label = output["label"].casefold()
        names = {form.replace("_", "") + label for form in table_name_forms(entity)} | {label}
        matches = [col["name"] for col in schema[entity]["columns"] if col["name"].casefold().replace("_", "") in names]
        if len(matches) == 1:
            question["label_column"] = matches[0]
            if output["alphabetical"]:
                question["order_column"] = matches[0]
    return question


def bind_grouped_count_role(result, choice, schema):
    """Count matched fact rows using the selected role; the join key is non-NULL on every match."""
    link = choice["option"]["metric_relationship"]
    entity = link["entity_table"]
    keys = [col["name"] for col in schema[entity]["columns"] if col.get("pk")] or [link["entity_column"]]
    step = result.steps[0]
    order = step.order_by
    if column := choice.get("order_column"):
        order = [ReadOrderKey(table=entity, column=column, direction="ASC")]
    step = step.model_copy(update={
        "target_entity": entity, "group_by": [ReadColumn(table=entity, column=key) for key in keys],
        "aggregates": [ReadAggregate(table=link["fact_table"], column=link["fact_column"], function="COUNT", distinct=False)],
        "order_by": order, "limit": None, "offset": None,
    })
    return result.model_copy(update={"requested_entity": entity, "steps": [step]})


def _label_column(text, schema):
    table, sep, label = re.match(r"(\w+)([ .]?)(.*)", text).groups()
    if sep and (owner := resolve_table_name(table, schema)):
        candidates = [(owner, col["name"]) for col in schema[owner]["columns"] if (
            col["name"].casefold() == label or re.sub(r"^[a-z]_", "", col["name"].casefold()) == label
        )]
    else:
        candidates = [(name, col["name"]) for name, meta in schema.items() if meta.get("kind") == "table"
                      for col in meta["columns"] if col["name"].casefold() == text]
    return candidates[0] if len(candidates) == 1 else None


def _roles(path):
    return list(dict.fromkeys(link["entity_table"] for link in path))[:-1]


def plan_grouped_total(state, schema):
    match = _GROUPED_TOTAL.fullmatch(state["user_request"].strip())
    if not match:
        return None
    facts = [(table, col["name"]) for table, meta in schema.items() if meta.get("kind") == "table"
             and (not match["fact"] or table.casefold() == match["fact"].casefold())
             for col in meta["columns"] if col["name"].casefold() == match["measure"].casefold()]
    group = _label_column(match["label"].casefold(), schema)
    if len(facts) != 1 or group is None:
        return None
    entity, label = group
    fact, measure = facts[0]
    if entity == fact:
        return None
    paths = declared_metric_paths(schema, fact, entity)
    if paths is None:
        return {"questions": [f"Which relationship from {fact} to {entity} should I use for the total?"]}
    if role := match["role"]:
        role_table = resolve_table_name(role, schema)
        paths = [path for path in paths if role_table in _roles(path)]
        if not paths:
            return {"questions": [f"I couldn't verify a path from {fact} to {entity} through {role}. Which relationship should I use?"]}
    if not paths:
        return None

    labels = ["Via " + " → ".join([*_roles(path), entity]) for path in paths]
    if len(set(labels)) < len(labels):
        labels = [label + " (" + ", ".join(link["fact_column"] for link in path) + ")"
                  for label, path in zip(labels, paths)]
    if len(paths) > 1:
        selection = next((i for i, label in enumerate(labels) if label in state["clarifications"]), None)
        if selection is None:
            if len(paths) > 4:
                return {"questions": [f"{fact} can reach {entity} through several relationships. Which tables or foreign keys should I use?"]}
            options = []
            for label_text, path in zip(labels, paths):
                aliases = sorted({alias for role in _roles(path) for alias in table_name_forms(role)})
                label_names = {match["label"].replace(".", " "), entity}
                if match["label"].endswith(" name"):
                    label_names.add(match["label"].removesuffix(" name"))
                phrases = {phrase for alias in aliases for name in label_names
                           for phrase in (f"{alias}'s {name}", f"{alias} {name}")}
                options.append({"label": label_text, "aliases": [*aliases, *sorted(phrases)]})
            return {"definition_question": {"term": f"{entity} for {fact}.{measure}", "options": options, "scope": ""}}
        path = paths[selection]
    else:
        path = paths[0]

    joins = {}
    for link in path:
        parent = link["entity_table"]
        joins.setdefault(parent, []).append(
            f"{quote(parent)}.{quote(link['entity_column'])} = {quote(link['fact_table'])}.{quote(link['fact_column'])}"
        )
    join_sql = "".join(f" JOIN {quote(table)} ON " + " AND ".join(keys) for table, keys in joins.items())
    group_sql = f"{quote(entity)}.{quote(label)}"
    sql = (f"SELECT {group_sql}, SUM({quote(fact)}.{quote(measure)}) AS {quote('total_' + measure)} "
           f"FROM {quote(fact)}{join_sql} GROUP BY {group_sql}")
    step = Step(id=1, kind="sql", description=f"Total {fact}.{measure} by {entity}.{label}.", target_entity=entity,
                aggregates=[ReadAggregate(function="SUM", table=fact, column=measure)],
                group_by=[ReadColumn(table=entity, column=label)])
    return {"result": PlanResult(requested_entity=entity, steps=[step]), "sql": sql, "joins": path}
