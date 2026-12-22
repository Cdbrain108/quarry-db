"""Ground request text and catalog words without treating stored values as instructions."""
import re
import unicodedata


def grounding_text(state: dict) -> str:
    """Use the current request and user answers, keeping each reply separate."""
    return '\n'.join([state.get('user_request') or '', *(state.get('clarifications') or [])]).strip()


def stated_entity_tie_break(request: str, entity: str, schema: dict) -> tuple[str, str] | None:
    """Bind one explicitly directed tie-break to a visible entity column."""
    clause = re.search(r'\bbreak(?:ing)? (?:any )?ties (?:by|using)\s+((?:\w+\.)?[^.!?;\r\n]+)', request, re.I)
    if not clause:
        return None
    for column in schema[entity]['columns']:
        name = re.escape(column['name']).replace('_', '[_ ]')
        named = re.fullmatch(rf'(?:(asc|desc)(?:ending)?\s+)?(?:{re.escape(entity)}\.)?{name}'
                             r'(?:\s+(asc|desc)(?:ending)?)?', clause[1].strip(), re.I)
        if named and bool(named[1]) != bool(named[2]):
            return column['name'], (named[1] or named[2]).upper()
    return None


_RANK_DIRECTION = re.compile(
    r'\b(?:(?P<high>top|highest|most|largest|greatest|heaviest|latest|maximum|best|desc(?:ending)?)|'
    r'bottom|lowest|fewest|least|smallest|lightest|earliest|minimum|worst|asc(?:ending)?)\b', re.I,
)


def grounded_order_by(spec: dict, request: str = '') -> list[str]:
    """Fill omitted directions on reader sort keys; only the leading key inherits a ranking."""
    keys = list(spec.get('order_by') or [])
    aliases = {m['name'].casefold() for m in spec.get('measures') or [] if m.get('name')}
    for i, key in enumerate(keys):
        alias, sep, direction = key.rpartition('_')
        if sep and direction.casefold() in {'asc', 'desc'} and alias.casefold() in aliases and key.casefold() not in aliases:
            keys[i] = f'{alias} {direction.upper()}'
    primary_direction = 'ASC'
    for line in reversed((request or spec.get('restated_request') or '').splitlines()):
        text = re.sub(r'''"[^"]*"|'[^']*'|\bat\s+(?:most|least)\b''', ' ', line, flags=re.I)
        if match := _RANK_DIRECTION.search(text):
            primary_direction = 'DESC' if match['high'] else 'ASC'
            break
    # A leading-directed key already carries its direction; appending the
    # request-implied primary would manufacture a contradiction no parser
    # downstream can resolve. Leave leading-directed keys untouched.
    return [key if re.search(r'\s(?:asc|desc)\s*$', key, re.I)
            or re.match(r'\s*(?:asc|desc)(?:ending)?\s+', key, re.I) else
            f"{key.strip()} {primary_direction if index == 0 else 'ASC'}" for index, key in enumerate(keys)]


def normalized_text(text: str) -> str:
    return unicodedata.normalize('NFKC', text or '').casefold()


def _word_char(char: str) -> bool:
    return unicodedata.category(char)[0] in 'LNM'


def contains_value(normalized: str, value: str) -> bool:
    """Match an exact normalized value without starting or ending inside a word."""
    value = normalized_text(value)
    if not value:
        return False
    start = normalized.find(value)
    while start >= 0:
        end = start + len(value)
        before = normalized[start - 1] if start else ' '
        after = normalized[end] if end < len(normalized) else ' '
        if not (_word_char(before) or before == '_' or _word_char(after) or after == '_'):
            return True
        start = normalized.find(value, start + 1)
    return False


def words(text: str) -> list[str]:
    return ''.join(ch if _word_char(ch) else ' ' for ch in normalized_text(text)).split()


def parse_in_values(raw) -> list[str]:
    """Parse list-like or comma-separated IN filter literals cleanly into individual unquoted values."""
    if raw is None:
        return []
    if isinstance(raw, (list, tuple, set)):
        items = [str(item) for item in raw]
    else:
        text = str(raw).strip()
        if not text:
            return []
        if len(text) >= 2 and ((text[0] == "[" and text[-1] == "]") or (text[0] == "(" and text[-1] == ")")):
            text = text[1:-1].strip()
        # Handle quoted sequences like `"Drama', 'Comedy'` or `'Action', 'Sci-Fi'` without swallowing internal delimiters.
        if re.search(r"""['"]\s*,\s*['"]""", text):
            items = re.split(r"""['"]\s*,\s*['"]""", text)
        else:
            items = []
            buf: list[str] = []
            quote: str | None = None
            for ch in text:
                if quote:
                    if ch == quote:
                        quote = None
                    else:
                        buf.append(ch)
                elif ch in {"'", '"'}:
                    quote = ch
                elif ch == ",":
                    items.append("".join(buf))
                    buf = []
                else:
                    buf.append(ch)
            items.append("".join(buf))
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        cleaned = item.strip()
        while len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"'}:
            cleaned = cleaned[1:-1].strip()
        cleaned = cleaned.strip("'\" ")
        if cleaned and cleaned.casefold() not in seen:
            seen.add(cleaned.casefold())
            out.append(cleaned)
    return out
