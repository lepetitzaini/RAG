"""Metadata and syntax checks independent of the database and its vocabulary."""
from __future__ import annotations

import re
from contextlib import closing

from harness import kit
from harness.trace import tool
from sql_plans import quote, literal


# A textual key may have a large domain. Probe a bounded list of values against
# declared single-column primary keys instead of sending samples of them all.
@tool
def key_matches(meta, question, hint):
    text = question + " " + hint
    tokens = re.findall(r"(?<![\w-])[\w-]{2,64}(?![\w-])", text)
    values = [v for v in tokens if any(c.isalpha() for c in v) and any(c.isdigit() for c in v)]
    values += re.findall(r"""['"]([^'"\n]{2,48})['"]""", text)
    probes = list(dict.fromkeys(values))[:12]
    if not probes:
        return []
    slots = ",".join("?" for _ in probes)
    matches = {}
    with closing(kit.connect(meta.name)) as db:
        for table, keys in sorted(meta.primary.items()):
            if len(keys) != 1:
                continue
            column = keys[0]
            sql = f"SELECT {quote(column)} FROM {quote(table)} WHERE {quote(column)} IN ({slots})"
            for (value,) in db.execute(sql, probes):
                if isinstance(value, str) and value in probes:
                    matches.setdefault(value, []).append((table, column))
    return [(matches[v][0][0], matches[v][0][1], v) for v in probes if len(matches.get(v, [])) == 1]


def describe_keys(matches):
    return ", ".join(f"{quote(t)}.{quote(c)}={literal(v)}" for t,c,v in matches)


# The lexer skips strings and quoted identifiers when scanning punctuation.
TOKENS = re.compile(r"""'(?:''|[^'])*'|"(?:""|[^"])*"|`(?:``|[^`])*`|\[[^\]]*\]|--|/\*|['"`\[\]();,{}]|\b\w+\b""")
SIMPLE = re.compile(r"""[A-Za-z_]\w*|"[^"]+"|`[^`]+`|\[[^\]]+\]""")
STRING = r"'(?:''|[^'])*'"


@tool
def key_conflict(meta, sql, matches):
    """Ask for a review only if a WHERE equality cannot match its column.

    A key can also be a valid descriptor or foreign key. Check it on the
    actual column. Never automatically substitute an identifier for a label.
    """
    if not matches or not sql.upper().startswith("SELECT "):
        return ""
    masked = re.sub(STRING, lambda m: " "*len(m[0]), sql)
    if len(re.findall(r"\bSELECT\b", masked, re.I)) != 1 or re.search(
            r"\b(?:OR|NOT|UNION|EXCEPT|INTERSECT|COLLATE)\b|--|/\*", masked, re.I):
        return ""
    where = re.search(r"\bWHERE\b", masked, re.I)
    if not where:
        return ""
    name = SIMPLE.pattern
    sources = rf"\b(?:JOIN|FROM)\s+({name})(?:\s+(?:AS\s+)?(?!JOIN\b|ON\b|WHERE\b|INNER\b|LEFT\b)({name}))?"
    def bare(t):
        return t.strip('`"[]').casefold()
    aliases = {bare(a or t): bare(t) for t,a in re.findall(sources, masked[:where.start()], re.I)}
    checks = rf"({name})\s*\.\s*({name})\s*=\s*({STRING})(?=\s*(?:\)|$|AND\b|ORDER\b|GROUP\b|LIMIT\b))"
    for m in re.finditer(checks, sql[where.end():], re.I):
        alias, column, raw = m.groups()
        if not masked[where.end()+m.start():where.end()+m.end()].strip():
            continue
        owner = meta.names.get((aliases.get(bare(alias)), bare(column)))
        value = raw[1:-1].replace("''", "'")
        for t, key, v in matches:
            if v != value or not owner or owner[0] != t or owner[1] == key:
                continue
            with closing(kit.connect(meta.name)) as db:
                exists = db.execute(f"SELECT 1 FROM {quote(t)} WHERE {quote(owner[1])}=? LIMIT 1",
                                    (value,)).fetchone()
            if not exists:
                return (f"{quote(t)}.{quote(owner[1])} contains no {literal(value)}. "
                        f"The value matches its primary key {quote(key)}. Check the filter.")
    return ""


def divide_expression(sql, tokens):
    """Translate one two-argument DIVIDE call, including nested expressions."""
    positions = [i for i,tok in enumerate(tokens) if tok[0].upper() == "DIVIDE"]
    if len(positions) != 1:
        return sql
    i = positions[0]
    if i + 1 == len(tokens) or tokens[i+1][0] != "(":
        return sql
    depth, comma = 0, None
    for token in tokens[i+2:]:
        if token[0] == "(":
            depth += 1
        elif token[0] == "," and depth == 0:
            if comma is not None:
                return sql
            comma = token
        elif token[0] == ")":
            if depth == 0:
                if comma is None:
                    return sql
                a = sql[tokens[i+1].end():comma.start()].strip()
                b = sql[comma.end():token.start()].strip()
                if a and b:
                    return (sql[:tokens[i].start()] + f"(1.0 * ({a}) / NULLIF(({b}),0))"
                            + sql[token.end():])
                return sql
            depth -= 1
    return sql


@tool
def syntax_repair(meta, sql, error):
    """Run only after SQLite rejects SQL. Each proposal is re-executed by the caller."""
    tokens = list(TOKENS.finditer(sql))
    if not tokens or any(m[0] in ("--", "/*", ";", "'", '"', '`', "[", "]") for m in tokens):
        return sql
    if re.search(r"no such function: DIVIDE\b", error, re.I):
        return divide_expression(sql, tokens)
    if tokens[-1][0] == "}" and sql.endswith("}") and not any(
            m[0] in ("{", "}") for m in tokens[:-1]):
        return sql[:-1].rstrip()
    # A closing parenthesis belonging to a quoted column may be outside
    # its quotes. Only move it if the complete spelling is in the schema.
    real = {c.casefold() for _,c in meta.names.values()}
    changes = []
    for token, after in zip(tokens, tokens[1:]):
        word = token[0]
        if word[0] not in ('"', '`', '[') or after[0] != ')' or token.end()!=after.start():
            continue
        name = word[1:-1]
        if (name.count("(") == name.count(")")+1 and name.casefold() not in real
                and name.casefold()+")" in real):
            changes.append((token.start(), after.end(), word[:-1]+")"+word[-1]))
    if changes:
        for start, end, fixed in reversed(changes):
            sql = sql[:start]+fixed+sql[end:]
        return sql
    # Remove exactly one unexpected close if all other pairs balance.
    if 'near ")": syntax error' in error:
        depth, extra = 0, []
        for tok in tokens:
            if tok[0] == "(":
                depth += 1
            elif tok[0] == ")":
                if depth:
                    depth -= 1
                else:
                    extra.append(tok.start())
        if depth == 0 and len(extra) == 1:
            i = extra[0]
            return sql[:i]+sql[i+1:]
    return sql
