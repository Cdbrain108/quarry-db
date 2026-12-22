"""Resolve and bind business terms whose alternatives can be checked against live schema."""

import hashlib
import json
import re

from pydantic import ValidationError

from agent.llm import invoke_structured
from agent.schemas import ClarificationSelection, DefinitionOption
from agent.telemetry import deadline_mono_of


def _words(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def _mentions(text: str, term: str) -> bool:
    name = _words(term)
    return bool(name and f" {name} " in f" {text} ")


def _option_names(option: dict) -> list[str]:
    return [option["label"], *option.get("aliases", [])]


def definition_scope(state) -> str:
    snapshot = (state.get("backend", "sqlite"), state.get("target_db"), state.get("live_schema") or {})
    return hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()


def _constraints(option: dict):
    return (*option.get("predicates", []), *option.get("aggregates", []))


def _identifier(name, names):
    if name in names:
        return name
    matches = [candidate for candidate in names if candidate.casefold() == name.casefold()]
    return matches[0] if len(matches) == 1 else None


def schema_binding(binding, schema, *, allow_table_rows=False):
    table = _identifier(binding["table"], schema)
    if table is None or schema[table].get("kind") not in {"table", "view"}:
        return None
    column = binding["column"]
    if not (column == "*" and (allow_table_rows or binding.get("function") == "COUNT")):
        column = _identifier(column, [c["name"] for c in schema[table]["columns"]])
    return {**binding, "table": table, "column": column} if column is not None else None


def _ground_option(option, schema):
    if not _constraints(option):
        return None
    grounded = dict(option)
    for field in ("aggregates", "predicates"):
        bindings = [schema_binding(binding, schema) for binding in option.get(field, [])]
        if None in bindings:
            return None
        grounded[field] = bindings
    return grounded


def _option_key(option: dict):
    constraints = _constraints(option)
    if not constraints:
        return (_words(option["label"]),)
    return tuple(sorted(json.dumps(binding, sort_keys=True) for binding in constraints))


def _distinct(options):
    return list({_option_key(option): option for option in options}.values())


def _choice(question: dict, option: dict, source: str) -> dict:
    return {**question, "option": option, "source": source}


def _explicit_option(request: str, question: dict):
    term = _words(question["term"])
    return [option for option in question["options"] if any(
        _words(label) != term and _mentions(request, label) for label in _option_names(option)
    )]


def known_definitions(state, schema: dict, metrics: list[dict]) -> tuple[list[dict], dict | None]:
    """Find scoped defaults and selections without an extra model call."""
    if state.get("intent") != "data_question":
        return [], None
    request = _words(state["user_request"])
    # Let explicit one-turn redefinitions go to the planner without a saved default.
    redefinition = re.search(
        r"\b(?:this time|instead|rather than|not use|for this (?:query|request)|define .+ as|by .+ i mean)\b", request,
    )
    choices = state.get("definition_choices") or []
    remembered = state.get("confirmed_definitions") or []
    if not (choices or remembered or metrics):
        return [], None
    scope = definition_scope(state)
    resolved = {_words(choice["term"]): choice for choice in choices if choice["scope"] == scope}
    groups = {}
    for item in metrics:
        if not isinstance(item, dict) or (
            item.get("database"), item.get("backend", "sqlite")
        ) != (state["target_db"], state.get("backend", "sqlite")):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not _words(name):
            continue
        try:
            option = DefinitionOption.model_validate({
                "label": item.get("label", name),
                "aliases": item.get("aliases", []),
                "predicates": item.get("predicates", []),
                "aggregates": item.get("aggregates", []),
            }).model_dump()
        except ValidationError:
            continue
        if (option := _ground_option(option, schema)) is not None:
            key = _words(name)
            entry = groups.setdefault(key, {"term": name, "scope": scope, "options": []})
            entry["options"].append(option)
    for record in remembered:
        if record["scope"] != scope or not _ground_option(record["option"], schema):
            continue
        key = _words(record["term"])
        if key not in resolved:
            catalog = groups.get(key, {}).get("options", [])
            groups[key] = {**record, "options": _distinct([*record["options"], *catalog])}
    for term, question in groups.items():
        if term in resolved or redefinition:
            continue
        explicit = _explicit_option(request, question)
        if len(explicit) == 1 and _ground_option(explicit[0], schema):
            resolved[term] = _choice(question, explicit[0], "request")
            continue
        if explicit or not _mentions(request, term):
            continue
        if question.get("option"):
            resolved[term] = question
            continue
        options = _distinct(question["options"])
        if len(options) > 1:
            return list(resolved.values()), {**question, "options": options[:4]}
        resolved[term] = _choice(question, options[0], "catalog")
    return list(resolved.values()), None


def question_from_plan(result, state, schema: dict, known: list[dict]) -> dict | None:
    proposed = result.definition_question
    if proposed:
        term = proposed.term.strip()
        options = [_ground_option(option.model_dump(), schema) for option in proposed.options]
        if any(_words(entry["term"]) == _words(term) for entry in known):
            return None
        if not all(options):
            # Keep the clarification useful without ever offering an unqueryable binding.
            return {"term": term, "options": [], "scope": definition_scope(state)}
        options = _distinct(options)
    else:
        term = ""
        if any(not entry["term"] for entry in known):
            return None
        options = _distinct({"label": text.strip()} for text in result.candidate_interpretations if _words(text))
    if len(options) < 2:
        return None
    if len({_words(option["label"]) for option in options}) != len(options):
        options = []
    return {"term": term, "scope": definition_scope(state), "options": options,
            "requested_entity": result.requested_entity}


def definition_question_text(question: dict) -> str:
    term = question["term"]
    if not question["options"]:
        return f"How should I define {term}? Please specify the available field or calculation to use."
    heading = question.get("heading") or (f"How should I define {term}?" if term else "Which interpretation should I use?")
    options = []
    for index, option in enumerate(question["options"], 1):
        details = [
            f"{item['function']}({item['table']}.{item['column']})" for item in option.get("aggregates", [])
        ] + [
            f"{item['table']}.{item['column']} {item['operator']} {item['value']!r}" for item in option.get("predicates", [])
        ]
        description = f" ({', '.join(details)})" if details else ""
        options.append(f"({index}) {option['label']}{description}")
    options = " · ".join(options)
    return f"{heading} {options} Reply in your own words, or choose a number."


def match_definition_reply(question: dict, reply: str) -> dict | None:
    answer = re.sub(r"\s+(?:please|thanks)$", "", _words(reply)).removeprefix("please ")
    answer = re.sub(r"^(?:(?:let s |i ll |i d |i would )?(?:go with|use|choose|pick|take|select)|"
                    r"i prefer|i (?:d|would) like|(?:group|rank|sort)(?: it| them| the results)? by|by)\s+", "", answer)
    answer = re.sub(r"\s+for (?:this|the) (?:query|report|analysis)$", "", answer)
    options = question["options"]
    labels = {answer, answer.removeprefix("the ").removeprefix("option ")}
    matched = [option for option in options if labels.intersection(_words(name) for name in _option_names(option))]
    if matched:
        return _choice(question, matched[0], "confirmed") if len(matched) == 1 else None
    position = re.fullmatch(r"(?:the )?(?:(?:option|choice)(?: number)? )?(\w+)(?: (?:one|option|choice))?", answer)
    if position:
        names = (("1", "1st", "first", "one"), ("2", "2nd", "second", "two"),
                 ("3", "3rd", "third", "three"), ("4", "4th", "fourth", "four"))
        for option, ordinals in zip(options, names):
            if position[1] in ordinals:
                return _choice(question, option, "confirmed")
        if len(options) == 2 and position[1] in {"former", "latter"}:
            return _choice(question, options[int(position[1] == "latter")], "confirmed")
    return None


def definition_payload(known) -> list[dict]:
    return [{"term": choice["term"], "source": choice["source"], **choice["option"]} for choice in known]


def resolve_definition_reply(question, reply, llm, calls, route, telemetry):
    choice = match_definition_reply(question, reply)
    words = _words(reply)
    if choice or not words or re.fullmatch(
        r"(?:(?:option|choice|number) )?\d+|yes|no|ok(?:ay)?|sure|thanks|both|either|neither|not sure|i don t know", words,
    ):
        return choice, calls, None, route

    result, calls, error, route = invoke_structured(
        llm, ClarificationSelection,
        "Match the reply to the offered meanings. Choose one only if the user's own words clearly identify it; "
        "paraphrases are valid. Quote the part of the reply that distinguishes it. For a question, a new condition, "
        "an ambiguous reply, or a choice of multiple options, return option 0 and an empty quote. Do not guess.",
        {"question": definition_question_text(question), "reply": reply}, calls, route, max_attempts=1,
        telemetry=telemetry, deadline_mono=deadline_mono_of(telemetry),
    )
    if result and 1 <= result.option <= len(question["options"]) and _mentions(words, result.quote):
        choice = _choice(question, question["options"][result.option - 1], "confirmed")
    return choice, calls, error, route


def bind_definitions(plan: list[dict], known: list[dict]) -> str | None:
    """Make a grounded definition a requirement of its result-producing SQL step."""
    sql_steps = [step for step in plan if step["kind"] == "sql" and not step.get("write_actions")]
    for choice in known:
        option = choice["option"]
        if not _constraints(option):
            continue
        term = _words(choice["term"])
        targets = sql_steps if len(sql_steps) == 1 else [
            step for step in sql_steps if term in {_words(name) for name in step.get("definition_terms", [])}
        ]
        if not targets:
            return f"I could not attach the definition of {choice['term']} to the requested result."
        for step in targets:
            step.setdefault("applied_definitions", []).extend(definition_payload([choice]))
    by_term = {_words(choice["term"]): choice for choice in known}
    for step in sql_steps:
        applied = step.get("applied_definitions") or []
        if not applied:
            continue
        for key in ("predicates", "aggregates"):
            required = [binding for definition in applied for binding in definition.get(key, [])]
            alternatives = [
                binding for definition in applied
                for option in by_term[_words(definition["term"])]["options"]
                for binding in option.get(key, []) if binding not in required
            ]
            # Earlier planner proposals for a competing definition must yield to the selected meaning.
            step[key] = [binding for binding in step.get(key, []) if binding not in required + alternatives] + required
            if key == "aggregates" and required:
                selected_fields = {(a["function"], a["table"], a["column"]) for a in required}
                if len(required) == 1:
                    rejected = {(a["function"], a["table"], a["column"], bool(a.get("distinct"))) for a in alternatives}
                    for order in step.get("order_by", []):
                        if (order.get("function"), order["table"], order["column"], bool(order.get("distinct"))) in rejected:
                            order.update(required[0])
                step["alternative_definition_aggregates"] = [
                    item for item in alternatives
                    if item["function"] != "COUNT" and (item["function"], item["table"], item["column"]) not in selected_fields
                ]
    return None


def remembered_after_read(state, status: str) -> list[dict]:
    records = list(state.get("confirmed_definitions") or [])
    applied = applied_definitions(state, status)
    for chosen in state.get("definition_choices") or []:
        if definition_payload([chosen])[0] in applied:
            scope, term = chosen["scope"], _words(chosen["term"])
            records = [record for record in records if (record["scope"], _words(record["term"])) != (scope, term)]
            records.append(chosen)
    return records[-20:]


def applied_definitions(state, status: str) -> list[dict]:
    if status != "done" or not state.get("step_sql"):
        return []
    definitions = {}
    for step in state.get("plan") or []:
        for definition in step.get("applied_definitions") or []:
            definitions[_words(definition["term"])] = definition
    return list(definitions.values())
