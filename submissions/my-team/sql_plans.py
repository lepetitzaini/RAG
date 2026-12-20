"""Small SQL plans for explicit evidence. No examples, question IDs or model calls.

A plan is optional. We bind names to the schema, confirm filter values in
read-only SQLite and abstain on ambiguous paths or unsupported expressions.
"""
from __future__ import annotations

from collections import deque
from contextlib import closing
import re

from harness import kit
from harness.trace import tool


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def literal(value):
    return "'" + value.replace("'", "''") + "'"


def field(table, col):
    return f"{quote(table)}.{quote(col)}"


def unique_path(meta, source, target):
    """Shortest FK path in either direction. Parallel edges count as a tie."""
    if source == target:
        return []
    queue = deque([(source, [])])
    depth = {source: 0}
    result = None
    while queue:
        table, path = queue.popleft()
        if result and len(path) >= len(result):
            break
        for a, ac, b, bc in meta.edges:
            if b == table:
                a, ac, b, bc = b, bc, a, ac
            if a != table or depth.get(b, len(path)+1) < len(path)+1:
                continue
            step = path + [(a, ac, b, bc)]
            if b == target:
                if result is not None:
                    return None
                result = step
            else:
                depth[b] = len(step)
                queue.append((b, step))
    return result


def joins(meta, base, targets):
    seen, parts = {base}, ["FROM " + quote(base)]
    for target in targets:
        path = unique_path(meta, base, target)
        if path is None:
            return None
        for a, ac, b, bc in path:
            if b not in seen:
                parts.append(f"JOIN {quote(b)} ON {field(a, ac)}={field(b, bc)}")
                seen.add(b)
    return " ".join(parts)


def owners(meta, name):
    return [pair for (_, col), pair in meta.names.items() if col == name.casefold()]


def only(items):
    return items[0] if len(items) == 1 else None


NUMBERS = "zero one two three four five six seven eight nine ten".split()


def precision(question):
    requests = re.findall(r"\b(\d{1,2}|" + "|".join(NUMBERS) + r")\s+decimal(?:\s+places?)?s?\b",
                          question.casefold())
    if len(requests) == 1:
        n = int(requests[0]) if requests[0].isdigit() else NUMBERS.index(requests[0])
        if n <= 12:
            return n
    return None


# Supported evidence has simple equality predicates. We never paste evidence
# into SQL. Each captured identifier must resolve to a database column.
VALUE = r"(?:'(?:''|[^'])*'|[+-]?\d{1,12}(?:\.\d{1,10})?(?![\w.]))"
PRED = rf"(?:YEAR\s*\(\s*\w+\s*\)|\w+)\s*=\s*{VALUE}"
EQ = re.compile(rf"(?<![\w.])(?:YEAR\s*\(\s*(\w+)\s*\)|(\w+))\s*=\s*({VALUE})", re.I)
SHARE = re.compile(rf"\bDIVIDE\s*\(\s*(?:SUM|COUNT)\s*\(\s*({PRED})\s*\)\s*,"
                   r"\s*COUNT\s*\(\s*(\w+)\s*\)\s*\)", re.I)
COUNT_WHERE = rf"COUNT\s*\(\s*(\w+)\s*\)\s+WHERE\s+({PRED}(?:\s+AND\s+{PRED})*)"
PAIR = re.compile(rf"\bDIVIDE\s*\(\s*{COUNT_WHERE}\s*,\s*{COUNT_WHERE}\s*\)", re.I)
EXTREME = re.compile(r"\b(MIN|MAX)\s*\(\s*(\w+)\s*\)", re.I)


def predicates(text):
    return list(dict.fromkeys(((year or col).casefold(), val, bool(year))
                              for year, col, val in EQ.findall(text)))


def comparison(conn, owner, predicate):
    """Validate bound data first. Text must have a unique case-insensitive match."""
    table, column = owner
    _, raw, year = predicate
    quoted = raw.startswith("'")
    value = raw[1:-1].replace("''", "'") if quoted else raw
    expr = field(table, column)
    if year:
        if not re.fullmatch(r"\d{4}", value):
            return None
        expr = f"strftime('%Y',{expr})"
        quoted = True
    if quoted:
        rows = conn.execute(f"SELECT DISTINCT {expr} COLLATE BINARY FROM {quote(table)} "
                            f"WHERE {expr} COLLATE NOCASE=? LIMIT 2", (value,)).fetchall()
        if len(rows) != 1:
            return None
        return expr + "=" + literal(str(rows[0][0]))
    number = float(value) if "." in value else int(value)
    if conn.execute(f"SELECT 1 FROM {quote(table)} WHERE {expr}=? LIMIT 1", (number,)).fetchone():
        return expr + "=" + str(number)
    return None


def count_ratio(meta, question, hint, percent, siblings):
    """Use the numerator and denominator in the supplied order.

    A conditional count divides by all eligible rows. A pair of counts
    instead has separate predicates and a shared population.
    """
    share, pair = SHARE.search(hint), PAIR.search(hint)
    if share:
        top = predicates(share[1])
        key = share[2].casefold()
        bottom = []
        common = [p for p in predicates(hint) if p not in top]
        if not common and re.search(r"\b(among|where|within|from|with)\b", question, re.I):
            return None
    elif pair and pair[1].casefold() == pair[3].casefold():
        key = pair[1].casefold()
        left, right = predicates(pair[2]), predicates(pair[4])
        if set(predicates(hint)) != set(left + right):
            return None
        common = [p for p in left if p in right]
        top = [p for p in left if p not in common]
        bottom = [p for p in right if p not in common]
        if len(bottom) != 1 or len(top) != 1 or top[0][0] != bottom[0][0]:
            return None
    else:
        return None
    if len(top) != 1 or len({p[0] for p in common + top}) != len(common)+1:
        return None
    # Prefer a single table that contains the counted key and all predicates.
    def local(t, p):
        return meta.names.get((t.casefold(), p[0]))
    candidates = owners(meta, key)
    same = [(t, c) for t, c in candidates if all(local(t, p) for p in common + top)]
    if same:
        anchor = only(same)
    else:
        anchor = only([(t, c) for t, c in candidates if meta.primary[t] == [c]])
    if not anchor:
        return None
    base, column = anchor
    counted = field(*anchor)
    source = "FROM " + quote(base)
    numerator = local(base, top[0])
    if not numerator:
        # A conditional share of child records can use a single direct FK.
        direct = [(t, c) for t, c in owners(meta, top[0][0])
                  if any(a == t and b == base and bc == column for a, _, b, bc in meta.edges)]
        numerator = only(direct)
        if not numerator or bottom or not common or not all(local(base, p) for p in common):
            return None
        source = joins(meta, base, [numerator[0]])
        if not source:
            return None
    filters = []
    with closing(kit.connect(meta.name)) as db:
        yes = comparison(db, numerator, top[0])
        no = comparison(db, numerator, bottom[0]) if bottom else None
        if not yes or (bottom and not no):
            return None
        for p in common:
            target = local(base, p) or only(owners(meta, p[0]))
            if not target:
                return None
            expr = comparison(db, target, p)
            if not expr:
                return None
            if target[0] != base:
                if not siblings:
                    return None
                # Two child tables sharing a parent: a matching sibling limits
                # membership without multiplying each row by the sibling count.
                links = [(ac, bc, parent) for a, ac, parent, pk in meta.edges
                         for b, bc, parent2, pk2 in meta.edges
                         if a == base and b == target[0] and (parent, pk) == (parent2, pk2)]
                if len(links) != 1 or len(common) != 1 or numerator[0] != base:
                    return None
                here, there, parent = links[0]
                if not re.search(r"\b" + re.escape(parent) + r"s?\b", question, re.I):
                    return None
                expr = (f"{field(base, here)} IN (SELECT {field(target[0], there)} "
                        f"FROM {quote(target[0])} WHERE {expr})")
            filters.append(expr)
    def count(condition):
        arg = f"CASE WHEN {condition} THEN {counted} END" if condition else counted
        return f"COUNT({arg})"
    scale = "100.0" if percent else "1.0"
    result = f"{scale} * {count(yes)} / NULLIF({count(no)},0)"
    digits = precision(question)
    if digits is not None:
        result = f"ROUND({result},{digits})"
    return f"SELECT {result} {source}" + (" WHERE " + " AND ".join(filters) if filters else "")


def extreme_lookup(meta, question, hint):
    """Return the named field of the row attaining one explicit MIN or MAX."""
    match = only(EXTREME.findall(hint))
    if not match or not re.match(r"^(which|what|who)\b", question, re.I):
        return None
    if re.search(r"\b(and|all|many|sum|total|average|count|first|last|second|top|most)\b|\d+(?:st|nd|rd|th)\b",
                 question, re.I):
        return None
    op, name = match
    metric = only(owners(meta, name))
    if not metric:
        return None
    # A mapping in the evidence or an exact compound column name can identify
    # the requested attribute. Exclude qualifiers and the sorting field itself.
    constraints = predicates(hint)
    mapped = re.findall(r"\b(?:refers? to|means?)\s+(\w+)\s*(?=[;.]|$)", hint, re.I)
    projection = set()
    for t, c in meta.names.values():
        if (t, c) == metric or any(c.casefold() == p[0] for p in constraints):
            continue
        if (c.casefold() in {v.casefold() for v in mapped} or
                ("_" in c and re.search(r"\b"+re.escape(c.replace("_", " "))+r"\b", question, re.I))):
            projection.add((t, c))
    if len(projection) != 1:
        return None
    output = projection.pop()
    refs, filters = [output[0]], [field(*metric) + " IS NOT NULL"]
    with closing(kit.connect(meta.name)) as db:
        for p in constraints:
            target = only(owners(meta, p[0]))
            if not target:
                return None
            predicate = comparison(db, target, p)
            if not predicate:
                return None
            refs.append(target[0])
            filters.append(predicate)
    source = joins(meta, metric[0], refs)
    if not source:
        return None
    direction = "ASC" if op.upper() == "MIN" else "DESC"
    return (f"SELECT {field(*output)} {source} WHERE {' AND '.join(filters)} "
            f"ORDER BY {field(*metric)} {direction} LIMIT 1")


@tool
def aggregate_plan(meta, question, hint, siblings=False):
    """Restrict local generation to small, explicit evidence formulas."""
    if not hint or question.count("?") > 1 or re.search(
            r"\b(not|no|without|except|per|each|group|distinct|unique|or|between|having|"
            r"like|list|also|include|including|deviation|difference|change|other)\b", question+" "+hint, re.I):
        return None
    if re.search(r"[<>!]|--|/\*|\b(?:IN|IS NULL|OFFSET|LIMIT)\b\s*\(", hint, re.I):
        return None
    # Never discard unsupported conditions or arbitrary tokens as extra SQL.
    bare = EQ.sub("", hint)
    bare = re.sub(r"=\s*(?=DIVIDE\s*\()", "", bare, flags=re.I)
    if "=" in bare or re.search(r"\b(?:WHERE|AND)\s+\w+\s*(?:!=|LIKE|IS\b)", bare, re.I):
        return None
    if any(n not in hint for n in re.findall(r"\b\d+\b(?!\s+decimal)", question, re.I)):
        return None
    percent = bool(re.search(r"\bpercent(?:age)?\b|%", question, re.I))
    ratio = bool(re.search(r"\bratio\b", question, re.I))
    if percent != ratio and len(re.findall(r"\bDIVIDE\s*\(", hint, re.I)) == 1:
        if re.search(r"\b(?:round\w*|decimals?)\b", question, re.I) and precision(question) is None:
            return None
        return count_ratio(meta, question, hint, percent, siblings)
    if not percent and not ratio and EXTREME.search(hint):
        return extreme_lookup(meta, question, hint)
    return None


def relational_plan(meta, question, hint):
    """Compile a deliberately narrow count/existence IR; abstain on other intents."""
    q = question.strip().rstrip('?').casefold()
    m = re.fullmatch(r'how many (?:different |distinct |unique )?([\w ]+?) (?:have|has) (at least one|a|no) (?:matching )?(?:entry|record|row)s? in ([\w ]+)', q)
    if not m:
        return None
    base, quantifier, target = m.groups()
    names = {t.casefold().replace('_', ' '): t for t in meta.tables}
    base, target = names.get(base), names.get(target)
    if not base or not target or base == target or not meta.primary.get(base):
        return None
    if hint.strip() and not re.fullmatch(r'count (?:unique|distinct) entities\.?', hint.strip(), re.I):
        return None
    path = unique_path(meta, base, target)
    if not path or len({(a,b) for a,ac,b,bc in path}) != len(path):
        return None
    # Reject composite or parallel FK edges: the legacy metadata does not group them.
    for a, ac, b, bc in path:
        if sum({x,z} == {a,b} for x,y,z,w in meta.edges) != 1:
            return None
    a, ac, b, bc = path[0]
    parts = ['FROM ' + quote(b)]
    for x, xc, y, yc in path[1:]:
        parts.append(f'JOIN {quote(y)} ON {field(x,xc)}={field(y,yc)}')
    plan = {'entity': base, 'relationship': target, 'quantifier': quantifier, 'operation': 'count'}
    exists = 'NOT EXISTS' if plan['quantifier'] == 'no' else 'EXISTS'
    return f'SELECT COUNT(*) FROM {quote(base)} WHERE {exists} (SELECT 1 {" ".join(parts)} WHERE {field(a,ac)}={field(b,bc)})'
