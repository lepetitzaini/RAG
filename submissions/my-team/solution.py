"""Local two-task assistant. Only the harness sees questions with reference answers."""
from __future__ import annotations

import difflib
import hashlib
import html
import json
import os
import re
import sqlite3
import time
import unicodedata
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np

from harness import config, kit, llm
from harness.trace import tool
from grounding import describe_keys, key_conflict, key_matches, syntax_repair
from sql_plans import aggregate_plan, literal, quote, unique_path, relational_plan

# The normal run uses these defaults. The experiment runner isolates variants.
CFG = dict(bridge=True, title_match=True, dense=False, passages=4, fallback=True,
           sql_values=True, retry=True, local_repair=True, structured=True, review=True,
           compact=True, formulas=False, short_choices=True, hint_check=False,
           safe_plans=True, join_focus=True, prune=False, ground_keys=True,
           fix_syntax=True, keep_evidence=True, answer_shape=False, relational=True, semantic_review=True, adaptive_dense=False, retry_passages=1,
           # V8 options, all measured by cluster/sweep.py
           snap_choice=True, reason=False, empty_retry=True, polar_kinds=True, best_last=False, trim=0,
           comma_alias=True)
changes = json.loads(os.getenv("RAG_CFG", "{}"))
if not isinstance(changes, dict) or changes.keys() - CFG.keys():
    raise ValueError("Unknown RAG_CFG option")
CFG.update(changes)
CACHE = Path(__file__).resolve().parent / ".cache"

STOP = set("""a an the of in on at to for from by with and or but is are was were be been being
which who whom whose what when where why how that this these those it its as than
did do does done has have had both either same also into about after before over
under between during many much more most other another such only one two first""".split())


def words(text):
    text = unicodedata.normalize("NFKD", html.unescape(text).casefold())
    return re.findall(r"[^\W_]+", "".join(c for c in text if not unicodedata.combining(c)))


def content(text):
    return [w for w in words(text) if w not in STOP and len(w) > 1]


class Wiki:
    def __init__(self):
        self.docs = kit.load_corpus()
        self.fts = kit.build_fts(self.docs)
        self.titles = defaultdict(list)
        self.names = []
        self.terms = []
        for i, d in enumerate(self.docs):
            name = " ".join(words(re.sub(r"\s*\([^()]*\)\s*$", "", d["title"])))
            self.names.append(name)
            if (len(name) >= 4 or (len(name) == 3 and any(c.isdigit() for c in name))) and name not in STOP:
                self.titles[name.split()[0]].append((name, i))
            plain = re.sub(r"\s*\([^()]*\)\s*$", "", d["title"])
            if CFG["comma_alias"] and "," in plain:
                # "Salisbury, Nassau County, New York" is mentioned as just "Salisbury".
                alias = " ".join(words(plain.split(",")[0]))
                if len(alias) >= 4 and alias not in STOP and alias != name:
                    self.titles[alias.split()[0]].append((alias, i))
            self.terms.append(set(content(d["title"] + " " + d["text"])))
        self.out = []
        self.inc = defaultdict(set)
        for i, d in enumerate(self.docs):
            links = set(self.mentions(d["text"])) - {i}
            self.out.append(links)
            for j in links:
                self.inc[j].add(i)
        self.emb = None
        if CFG["dense"] or CFG["adaptive_dense"]:
            texts = [f"search_document: {d['title']}. {d['text']}" for d in self.docs]
            key = hashlib.sha256("\0".join(texts).encode()).hexdigest()[:16]
            path = CACHE / f"nomic-{key}.npy"
            CACHE.mkdir(exist_ok=True)
            if path.exists():
                self.emb = np.load(path, allow_pickle=False)
            else:
                self.emb = llm.embed(texts, label="index corpus")
                np.save(path, self.emb)

    def mentions(self, text):
        tokens = words(text)
        i = 0
        while i < len(tokens):
            matches = [(len(s.split()), j) for s, j in self.titles.get(tokens[i], ())
                       if tokens[i:i+len(s.split())] == s.split()]
            length = max((n for n, _ in matches), default=1)
            for n, j in matches:
                if n == length:
                    yield j
            i += length

    @tool
    def retrieve(self, query):
        """Lexical search, optional dense fusion, then a single graph expansion."""
        terms = list(dict.fromkeys(content(query)))[:64] or words(query)[:16]
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        rows = self.fts.execute(
            "SELECT rowid-1, -bm25(docs,0,4,1) FROM docs WHERE docs MATCH ? "
            "ORDER BY 2 DESC, rowid LIMIT 40", (match,)).fetchall()
        scale = rows[0][1] if rows else 1
        scores = {i: s / scale for i, s in rows}
        if self.emb is not None and (CFG["dense"] or not rows or len(set(self.mentions(query))) == 0):
            v = llm.embed("search_query: " + query, label="query")[0]
            for rank, i in enumerate(kit.topk(self.emb, v, 30)):
                scores[i] = scores.get(i, 0) + 0.65 * 10 / (10 + rank)
        if CFG["title_match"]:
            for i in sorted(set(self.mentions(query))):
                scores[i] = scores.get(i, 0) + 1.5
        if CFG["bridge"]:
            boost = {}
            for rank, i in enumerate(sorted(scores, key=scores.get, reverse=True)[:3]):
                for j in sorted(self.out[i] | self.inc[i]):
                    if self.names[j] == self.names[i]:
                        continue
                    # A linked article covering other question terms is stronger evidence.
                    extra = len((self.terms[j] - self.terms[i]).intersection(terms))
                    bonus = (0.65 + 0.25 * min(2, extra) + 0.15 * (j in self.out[i])) / (1 + rank)
                    boost[j] = max(boost.get(j, 0), bonus)
            for i, bonus in boost.items():
                scores[i] = scores.get(i, 0) + bonus
        return sorted(scores, key=lambda i: (-scores[i], i))

    @tool
    def passages(self, ids, question=""):
        ids = list(ids)
        order = ids[::-1] if CFG["best_last"] else ids  # best passage next to the question
        return "\n".join(f"[{html.unescape(self.docs[i]['title'])}] {self.trimmed(i, ids.index(i), question)}"
                         for i in order)

    def trimmed(self, i, rank, question):
        """Optionally keep, beyond the two best passages, the first sentence and the `trim` best matching ones."""
        text = self.docs[i]["text"]
        if not CFG["trim"] or rank < 2 or not question:
            return text
        sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text)
        asked = set(content(question))
        ranked = sorted(range(1, len(sents)), key=lambda n: (-len(set(content(sents[n])) & asked), n))
        keep = {0} | {n for n in ranked[:CFG["trim"]] if set(content(sents[n])) & asked}
        return " ".join(sents[n] for n in sorted(keep))

    @tool
    def select(self, question, ranked):
        # Two unambiguous options in a comparison rarely need more context.
        pair = set(self.mentions(question))
        if (CFG["title_match"] and len(pair) == 2 and set(ranked[:2]) == pair
                and re.search(r"\b(and|or|both)\b", question, re.I)):
            return ranked[:2]
        return ranked[:CFG["passages"]]

    def answer(self, question):
        ranked = self.retrieve(question)
        ids = self.select(question, ranked)
        reply = ask_wiki(question, self.passages(ids, question), CFG["fallback"])
        missing = re.fullmatch(r"\s*(?:SEARCH\s*:\s*(.*)|NOT FOUND[.!]?)\s*", reply, re.I)
        wrong_type = (CFG["answer_shape"] and not polar(question)
                      and re.fullmatch(r"(yes|no)[.!]?", reply.strip(), re.I))
        if (missing or wrong_type) and CFG["fallback"]:
            query = (missing.group(1) or "").strip() if missing else ""
            candidates = (self.retrieve(query) if query else []) + ranked
            more = [i for i in dict.fromkeys(candidates) if i not in ids][:CFG["retry_passages"]]
            if more or wrong_type:
                # Preserve the first lookup on a second hop. It may contain
                # the actual answer even when the model asks for an entity.
                ids = (ids if CFG["keep_evidence"] else ids[:2]) + more
                reply = ask_wiki(question, self.passages(ids, question), False)
        answer = clean_answer(question, reply)
        if CFG["snap_choice"]:
            answer = snap_choice(question, answer)
        return {"answer": answer, "sources": [self.docs[i]["id"] for i in ids]}


def polar(question):
    return bool(re.match(r"^(?:is|are|was|were|do|does|did|has|have|had|can|could|will|would|should)\b",
                         question, re.I))


# Lower-case words allowed inside a name ("José Echegaray y Eizaguirre", "The Wind in the Willows").
NAME_LINKS = {"y", "of", "the", "de", "la", "le", "von", "van", "der", "du", "da", "di", "del", "and", "in",
              "on", "for", "a", "an", "&"}
QUESTION_WORDS = {"is", "are", "was", "were", "which", "who", "whom", "whose", "what", "when", "where",
                  "did", "does", "do", "has", "have", "had", "between", "can", "could", "will", "would"}


def name_chain(text, backward):
    """The capitalised name that touches one end of `text`, as written."""
    tokens = text.split()
    if backward:
        tokens = tokens[::-1]
    chain = []
    for n, raw in enumerate(tokens):
        if backward and re.search(r"[,:;]$", raw):
            break  # punctuation closes the previous clause
        tok = raw.strip("\"'()[]?!,:;")
        if not tok or tok.casefold() in QUESTION_WORDS:
            break
        if tok[0].isupper() or tok[0].isdigit():
            chain.append(raw)
        elif tok.casefold() in NAME_LINKS and n + 1 < len(tokens):
            chain.append(raw)  # kept only if a capitalised word follows
        else:
            break
        if not backward and re.search(r"[,:;?!]$", raw):
            break
    if backward:
        chain = chain[::-1]
    # Drop lower-case link words at either end ("the Laurus"), keep a capitalised "The".
    def link(raw):
        tok = raw.strip("\"'()[]?!,:;")
        return tok.casefold() in NAME_LINKS and not tok[:1].isupper()
    while chain and link(chain[0]):
        chain.pop(0)
    while chain and link(chain[-1]):
        chain.pop()
    return " ".join(chain).strip("\"'()[]?!,:;") if chain else ""


def choice_options(question):
    """The two options of a single 'A or B' question, exactly as the question writes them."""
    seps = list(re.finditer(r"\s+or\s+", question))
    if len(seps) != 1:
        return []
    left = name_chain(question[:seps[0].start()], backward=True)
    right = name_chain(question[seps[0].end():], backward=False)
    return [left, right] if left and right else []


def overlap_f1(a, b):
    """Token F1 after SQuAD-style normalisation (lower case, no punctuation or articles)."""
    def norm(s):
        s = "".join(ch for ch in s.lower() if ch.isalnum() or ch.isspace())
        return [t for t in s.split() if t not in ("a", "an", "the")]
    x, y = norm(a), norm(b)
    same = sum((Counter(x) & Counter(y)).values())
    if not same:
        return 0.0
    p, r = same / len(x), same / len(y)
    return 2 * p * r / (p + r)


@tool
def snap_choice(question, answer):
    """Return the option exactly as the question writes it, when the answer clearly picks one."""
    if answer.casefold() in ("yes", "no", "unknown"):
        return answer
    options = choice_options(question)
    if len(options) != 2:
        return answer
    scores = [overlap_f1(answer, o) for o in options]
    best = 0 if scores[0] >= scores[1] else 1
    if scores[best] >= 0.5 and scores[best] > scores[1 - best]:
        return options[best]
    return answer


@tool
def wiki_prompt(question, passages, allow_search):
    if CFG["reason"]:
        prompt = ('Use the passages together. Return JSON: "facts" holds the facts that lead to the answer, '
                  f'under 20 words; "answer" holds only the shortest exact {answer_kinds(question)}. '
                  "For a choice between two options, the answer is one option exactly as written.")
        if allow_search:
            prompt += ' If evidence is missing, the answer is "SEARCH: " followed by missing keywords.'
        return [{"role": "system", "content": prompt},
                {"role": "user", "content": f"{passages}\nQuestion: {question}"}]
    if not CFG["answer_shape"]:
        prompt = (f"Use the passages together. Answer only with the shortest exact {answer_kinds(question)}. "
                  "For comparisons give the chosen name. No explanation.")
    else:
        prompt = "Connect the facts across passages. Return only the final answer. "
        if polar(question):
            prompt += "Check each claim separately. Answer yes or no."
        elif re.search(r"\bor\b", question, re.I) and re.match(r"^(which|who|what)\b", question, re.I):
            prompt += "For a choice, compare both facts and return only the chosen name."
        else:
            prompt += ("Copy the shortest complete answer from the text, preserving full names, "
                       "dates and units. Give the requested fact, not the intermediate entity.")
    if allow_search:
        prompt += " If evidence is missing, write SEARCH: followed by missing keywords."
    elif CFG["answer_shape"] and not polar(question):
        prompt += " Use the best supported phrase. Do not reply yes or no."
    return [{"role": "system", "content": prompt},
            {"role": "user", "content": f"{passages}\nQuestion: {question}"}]


def answer_kinds(question):
    """Offer yes/no only for a yes/no question: otherwise a 4B model answers 'no' when unsure."""
    if not CFG["polar_kinds"] or polar(question):
        return "name, phrase, date, number or yes/no"
    return "name, phrase, date or number"


# Facts first, so the model states the bridge before it commits to an answer.
WIKI_REASON_FORMAT = {"type": "object", "properties": {"facts": {"type": "string"}, "answer": {"type": "string"}},
                      "required": ["facts", "answer"], "additionalProperties": False}


def ask_wiki(question, passages, allow_search):
    label = "wiki" if allow_search else "wiki final"
    if not CFG["reason"]:
        return llm.chat(wiki_prompt(question, passages, allow_search), max_tokens=32, label=label).content.strip()
    reply = llm.chat(wiki_prompt(question, passages, allow_search), max_tokens=96, label=label,
                     json_schema=WIKI_REASON_FORMAT).content.strip()
    try:
        answer = json.loads(reply)["answer"]
        return answer.strip() if isinstance(answer, str) else ""
    except (ValueError, KeyError, TypeError):
        m = re.search(r'"answer"\s*:\s*"((?:\\.|[^"\\])*)', reply)  # cut off mid-JSON
        return m[1].strip() if m else ""


@tool
def clean_answer(question, raw):
    text = re.sub(r"^(?:the )?answer(?: is|:)\s*", "", raw.strip(), flags=re.I)
    text = text.partition("\n")[0].strip(' "*`')
    if re.match(r"^(search\s*:|not found\b)", text, re.I):
        return "unknown"
    if polar(question):
        m = re.match(r"(yes|no)\b", text, re.I)
        if m:
            return m[1].lower()
    # Only return a choice verbatim when it occurs at the start of the answer
    # and is followed by a predicate echoed from the question.
    if CFG["short_choices"] and re.search(r"\bor\b", question, re.I):
        stripped = question.rstrip(" ?.!")
        parts = re.split(r"\s+or\s+", stripped, flags=re.I)
        if len(parts) == 2:
            left, right = parts
            choices = [re.split(r"[:,]", left)[-1].strip(), right.strip()]
            for choice in choices:
                if not choice or not text.casefold().startswith(choice.casefold() + " "):
                    continue
                tail = text[len(choice):].strip(" .,?!").casefold()
                if len(tail) > 3 and " " + tail + " " in " " + " ".join(words(question)) + " ":
                    return choice
    return text.rstrip(".")


# SQLite schema, compact in-context examples and deterministic error handling.
def identifier(name):
    return name if re.fullmatch(r"[A-Za-z_]\w*", name) else quote(name)


def split_name(name):
    return set(words(re.sub(r"([a-z])([A-Z])", r"\1 \2", name)))


def stems(text):
    """Question/hint keywords with naive plural folding. No domain vocabulary."""
    out = set()
    for t in words(text):
        if t in STOP or len(t) < 2 or t.isdigit():
            continue
        out.add(t)
        for suffix in ("ies", "es", "s"):
            if t.endswith(suffix) and len(t) - len(suffix) >= 3:
                out.add(t[:-len(suffix)] + ("y" if suffix == "ies" else ""))
    return out


def column_matches(column, keywords, text):
    """A column is relevant when a name part and a keyword share a prefix of 3+ chars.

    Covers abbreviations both ways ("adm" in AdmFName vs "administrator",
    "birthday" vs "birth") without any database-specific synonym list.
    """
    if len(column) >= 3 and re.search(r"(?<!\w)" + re.escape(column) + r"(?!\w)", text, re.I):
        return True
    for part in split_name(column):
        if part.isdigit():
            continue
        for kw in keywords:
            if part == kw:
                return True
            if len(part) >= 3 and len(kw) >= 3 and (kw.startswith(part) or (len(kw) >= 4 and part.startswith(kw))):
                return True
    return False


def related_tables(meta, question, hint, hits):
    """In a large schema keep named tables and their shortest join paths.

    Missing anchors, disconnections and ambiguous paths leave the context
    intact. Treat multiple foreign keys between the same two tables alike
    for *visibility* only. The model still sees every candidate key.
    """
    all_tables = set(meta.tables)
    if not CFG["join_focus"] or len(all_tables) < 6:
        return all_tables
    text = re.sub(r"^state\s+", "", question+" "+hint, flags=re.I).casefold()
    tokens = set(words(text))
    anchors = {t for t in all_tables if t.casefold() in tokens or t.casefold()+"s" in tokens}
    named_table = bool(anchors)
    anchors.update(t for t,c,v in hits)
    ambiguous = []
    for name in sorted({c.casefold() for t, c in meta.names.values() if len(c) >= 3}):
        pattern = r"(?<!\w)" + re.escape(name).replace("_", "[ _]") + r"(?!\w)"
        if re.search(pattern, text):
            owners = {t for t in all_tables if (t.casefold(), name) in meta.names}
            if len(owners) == 1:
                anchors.update(owners)
            else:
                ambiguous.append(owners)
    # Homonyms with no explicitly named table make the intended
    # population ambiguous. Give the model the wider context.
    if ambiguous and not named_table:
        return all_tables
    for owners in ambiguous:
        if not (owners & anchors):
            anchors.update(owners)
    if len(anchors) < 2:
        return all_tables
    visible = set(anchors)
    for a in sorted(anchors):
        for b in sorted(anchors):
            if a >= b:
                continue
            if any({x,y} == {a,b} for x,_,y,_ in meta.edges):
                continue
            path = unique_path(meta, a, b)
            if path is None:
                return all_tables
            visible.update(step[2] for step in path)
    return visible


def focused_schema(meta, question, hint, hits):
    """Narrow wide tables only when there is a lexical anchor. Keep join keys."""
    full = question + " " + hint
    keywords = stems(full) - {"name", "type", "number", "value", "list", "give", "state", "show"}
    visible = related_tables(meta, question, hint, hits)
    kept = {}
    for table, columns in meta.tables.items():
        if table not in visible:
            continue
        useful = set(meta.keys[table])
        useful.update(c for t, c, _ in hits if t == table)
        useful.update(c for c in columns if column_matches(c, keywords, full))
        if len(columns) > WIDE and useful - meta.keys[table]:
            kept[table] = [c for c in columns if c in useful]
        else:
            kept[table] = columns
    tables = [f"{identifier(t)}({','.join(map(identifier, cols))})" for t, cols in kept.items()]
    links = [f"{identifier(a)}.{identifier(ac)}={identifier(b)}.{identifier(bc)}"
             for a, ac, b, bc in meta.edges if a in kept and b in kept]
    return "\n".join(tables) + ("\nKeys: " + ", ".join(links) if links else "")


WIDE = 20
SAMPLE_COLUMNS = 3


def show_value(v):
    if isinstance(v, str):
        v = v if len(v) <= 24 else v[:21] + "..."
        return literal(v)
    return repr(v) if isinstance(v, float) else str(v)


@tool
def orient_order(question, sql):
    """Correct a single trailing ORDER BY on a simple field with explicit direction."""
    dirs = re.findall(r"\b(ascending|descending)\b", question, re.I)
    if len(dirs) != 1 or len(re.findall(r"\bORDER\s+BY\b", sql, re.I)) != 1:
        return sql
    m = re.search(rf"\bORDER\s+BY\s+(?:{IDENT}\.)?{IDENT}\s+(ASC|DESC)$", sql, re.I)
    if not m:
        return sql
    direction = "ASC" if dirs[0].lower() == "ascending" else "DESC"
    return sql[:m.start(1)] + direction


def scalar_average(question):
    """Detect a single requested average, regardless of the hint's arithmetic."""
    if not re.match(r"^(?:what(?:'s| is)|calculate|compute|find|give(?: me)?|show) (?:the )?(?:average|mean)\b",
                    question.strip(), re.I):
        return False
    return not re.search(r"\b(and|also|each|per|by|every|grouped|alongside|ratio|rate|share|proportion|"
                         r"versus|vs|list|include|including|together)\b|percent|%|,|;", question, re.I)


class Database:
    def __init__(self, name):
        self.name = name
        self.tables = {}
        self.examples = {}
        self.samples = {}
        self.lookup = defaultdict(list)
        self.names = {}
        self.primary = defaultdict(list)
        self.edges = []
        self.keys = defaultdict(set)
        links = []
        with closing(kit.connect(name)) as db:
            for t in sorted(kit.table_names(name)):
                foreign = {x[3] for x in db.execute(f"PRAGMA foreign_key_list({quote(t)})")}
                cols = list(db.execute(f"PRAGMA table_info({quote(t)})"))
                self.tables[t] = [col[1] for col in cols]
                for _, c, kind, _, _, key in cols:
                    self.names[t.casefold(), c.casefold()] = (t, c)
                    if key:
                        self.primary[t].append(c)
                        self.keys[t].add(c)
                    if not key and c not in foreign:
                        # Most frequent values show the model what a column holds (code vs label, format).
                        top = [v for v, _ in db.execute(
                            f"SELECT {quote(c)}, COUNT(*) n FROM {quote(t)} WHERE {quote(c)} IS NOT NULL "
                            f"AND {quote(c)} <> '' GROUP BY 1 ORDER BY n DESC, 1 LIMIT 11")]
                        # Free numeric measurements say little; codes, flags and text do.
                        if any(isinstance(v, str) for v in top) or len(top) <= 10:
                            self.samples[t, c] = top[:3]
                    if key or c in foreign or not re.search(r"text|char|date|clob", kind, re.I):
                        continue
                    # Keep a small dictionary only for columns with a bounded vocabulary.
                    col = quote(c)
                    vals = [v for v, in db.execute(
                        f"SELECT DISTINCT {col} FROM {quote(t)} WHERE {col} IS NOT NULL LIMIT 501")]
                    if len(vals) > 500:
                        continue
                    vals = sorted(v for v in vals if isinstance(v, str) and v and len(v) <= 48)
                    if vals and len(vals) <= 5:
                        self.examples[t, c] = vals
                    for v in vals:
                        key_words = tuple(words(v))
                        if (1 <= len(key_words) <= 6 and len(v) >= 3
                                and any(ch.isalpha() for ch in v) and len(v.strip()) == len(v)):
                            self.lookup[key_words].append((t, c, v))
                for fk in db.execute(f"PRAGMA foreign_key_list({quote(t)})"):
                    if fk[4]:
                        self.edges.append((t, fk[3], fk[2], fk[4]))
                        self.keys[t].add(fk[3])
                        self.keys[fk[2]].add(fk[4])
                        links.append(f"{identifier(t)}.{identifier(fk[3])}={identifier(fk[2])}.{identifier(fk[4])}")
        self.schema = "\n".join(f"{identifier(t)}({','.join(map(identifier, cs))})" for t, cs in self.tables.items())
        if links:
            self.schema += "\nKeys: " + ", ".join(links)

    @tool
    def context(self, question, hint, full=False, matches=None):
        schema = self.schema
        text = question + " " + hint
        tokens = words(text)
        lower = text.casefold()
        hits = {}
        for pos, token in enumerate(tokens):
            if token in STOP:
                continue
            for n in range(1, min(6, len(tokens)-pos)+1):
                for t, c, v in self.lookup.get(tuple(tokens[pos:pos+n]), ()):
                    # A match on "ALT" alone should not retrieve "ALT (+)".
                    if v.casefold() in lower and (n > 1 or v.casefold() not in self.tables):
                        hits[t, c, v] = n
        # Text that is part of a column name ("Enrollment (K-12)") is a column mention, not a value.
        hits = {k: n for k, n in hits.items()
                if not any(k[2].casefold() in c.casefold() and k[2].casefold() != c.casefold()
                           for _, c in self.names.values())}
        if matches is None:
            matches = key_matches(self, question, hint) if CFG["ground_keys"] and CFG["sql_values"] else []
        if CFG["compact"] and not full:
            schema = focused_schema(self, question, hint, {**hits, **{k: 1 for k in matches}})
        if not CFG["sql_values"]:
            return schema
        notes = self.value_notes(question, hint, hits, schema)
        if matches:
            notes += "\nVerified primary key matches: " + describe_keys(matches)
        return schema + notes

    @tool
    def value_notes(self, question, hint, hits, schema):
        """Real values for the columns the question points at, and same-name columns.

        Everything comes from the database itself, so it works unchanged on an unseen one.
        """
        text = question + " " + hint
        keywords = stems(text) - {"name", "type", "number", "value", "list", "give", "state", "show"}
        shown = {}
        for line in schema.split("\n"):
            m = re.match(r'^("?)(.+?)\1\((.*)\)$', line)
            if m and m[2] in self.tables:
                shown[m[2]] = {c for c in self.tables[m[2]] if identifier(c) in m[3].split(",")}
        hit_cols = {}
        for t, c, v in sorted(hits, key=lambda k: (-hits[k], k)):
            if c in shown.get(t, ()):
                hit_cols.setdefault((t, c), []).append(v)
        ranked = []
        for t, cols in shown.items():
            for c in cols:
                if (t, c) not in self.samples or (t, c) in hit_cols:
                    continue
                literal_hit = len(c) >= 3 and re.search(r"(?<!\w)" + re.escape(c) + r"(?!\w)", text, re.I)
                if literal_hit or column_matches(c, keywords, ""):
                    ranked.append((0 if literal_hit else 1, t, c))
        notes = []
        for (t, c), vals in list(hit_cols.items())[:5]:
            notes.append(f"{t}.{identifier(c)}={','.join(map(literal, vals[:2]))}")
        for _, t, c in sorted(ranked)[:max(0, SAMPLE_COLUMNS - len(notes))]:
            vals = [show_value(v) for v in self.samples[t, c]]
            if vals:
                notes.append(f"{t}.{identifier(c)} e.g. {','.join(vals)}")
        out = "\nValues: " + "; ".join(notes) if notes else ""
        # Same column name in several shown tables: make the choice explicit.
        owners = defaultdict(list)
        for t, cols in shown.items():
            for c in cols:
                if c not in self.keys[t]:
                    owners[c.casefold()].append((t, c))
        dup = [f"{pairs[0][1]} ({', '.join(t for t, _ in pairs)})" for k, pairs in sorted(owners.items())
               if len(pairs) > 1 and (column_matches(pairs[0][1], keywords, text))]
        if dup:
            out += "\nIn several tables: " + "; ".join(dup[:3])
        return out

    @tool
    def check(self, sql):
        if not re.match(r"^(SELECT|WITH)\b", sql, re.I):
            return "Expected a single SELECT or WITH statement", False
        try:
            cols, rows = kit.run_query(self.name, sql, max_rows=2, timeout_s=4.0)
            if not cols:
                return "No result columns", False
            return "", bool(rows and any(v is not None for row in rows for v in row))
        except sqlite3.Error as exc:
            return str(exc)[:180], False

    def empty(self, sql):
        """A query that runs but answers nothing: no rows, only NULLs, or one zero.

        Reference answers on the public questions never look like this, so it signals a wrong
        filter or join rather than a true empty answer.
        """
        try:
            _, rows = kit.run_query(self.name, sql, max_rows=3, timeout_s=4.0)
        except Exception:
            return False
        if not rows or all(v is None for row in rows for v in row):
            return True
        return len(rows) == 1 and len(rows[0]) == 1 and rows[0][0] in (0, 0.0)

    @tool
    def empty_feedback(self, sql):
        """Name equality filters whose value does not occur in its column, with real neighbours."""
        notes = []
        aliases = alias_map(sql)
        with closing(kit.connect(self.name)) as conn:
            for m in EQUALITY.finditer(sql):
                if m["safe"]:
                    continue
                col = unquote(m["c"])
                tables = [aliases.get(unquote(m["t"]))] if m["t"] else list(dict.fromkeys(aliases.values()))
                owners = list(dict.fromkeys(self.names[t.casefold(), col] for t in tables
                                            if t and (t.casefold(), col) in self.names))
                if len(owners) != 1:
                    continue
                t, c = owners[0]
                value = m["v"][1:-1].replace("''", "'")
                if conn.execute(f"SELECT 1 FROM {quote(t)} WHERE {quote(c)} = ? LIMIT 1", (value,)).fetchone():
                    continue
                similar = [v for v, in conn.execute(
                    f"SELECT DISTINCT {quote(c)} FROM {quote(t)} WHERE {quote(c)} LIKE ? LIMIT 3", (f"%{value}%",))]
                if not similar:
                    pool = [v for v, in conn.execute(
                        f"SELECT DISTINCT {quote(c)} FROM {quote(t)} WHERE {quote(c)} IS NOT NULL LIMIT 3000")
                        if isinstance(v, str)]
                    similar = difflib.get_close_matches(value, pool, n=3, cutoff=0.5)
                if not similar:
                    # A short code list ('F', 'M') is more useful than nothing.
                    common = [v for v, _ in conn.execute(
                        f"SELECT {quote(c)}, COUNT(*) n FROM {quote(t)} WHERE {quote(c)} IS NOT NULL "
                        f"GROUP BY 1 ORDER BY n DESC LIMIT 9")]
                    if len(common) <= 8:
                        similar = common
                note = f"{identifier(t)}.{identifier(c)} has no value {literal(value)}"
                if similar:
                    note += "; real values: " + ", ".join(literal(str(v)) for v in similar)
                notes.append(note)
        text = "The query returned no rows, only NULL or 0."
        if notes:
            return text + " " + ". ".join(notes[:3]) + "."
        return text + " Check filter values, columns and joins against the schema and hint."

    @tool
    def feedback(self, error, sql=""):
        m = re.search(r"no such column: (.*)", error, re.I)
        if not m:
            return error
        missing = m[1].strip()
        field = missing.split(".")[-1].strip('`"[]')
        notes = []
        owners = [t for (t, c) in self.names.values() if c.casefold() == field.casefold()]
        if owners:
            # The column exists, just not where the query looked: name its tables and the join.
            notes.append(f"{identifier(field)} is a column of {', '.join(sorted(set(owners)))}")
            if "." in missing and sql:
                alias = missing.split(".")[0].strip('`"[]').casefold()
                found = alias_map(sql).get(alias, "")
                table = next((t for t in self.tables if t.casefold() == found.casefold()), None)
                if table and table not in owners:
                    notes.append(f"{table} has columns {','.join(map(identifier, self.tables[table]))}")
                    paths = [p for p in (self.join_path(table, o) for o in sorted(set(owners))) if p]
                    path = min(paths, key=len) if paths else None
                    if path:
                        notes.append("join via " + ", ".join(path))
        else:
            bad = "".join(words(field))
            ranked = sorted(self.names.values(), key=lambda p: -difflib.SequenceMatcher(
                None, bad, "".join(words(p[1]))).ratio())
            notes.append("similar columns: " + ", ".join(f"{t}.{identifier(c)}" for t, c in ranked[:4]))
        return error + ". " + "; ".join(notes)

    def join_path(self, start, goal):
        """Shortest foreign-key path between two tables, as join conditions."""
        graph = defaultdict(list)
        for a, ac, b, bc in self.edges:
            cond = f"{identifier(a)}.{identifier(ac)}={identifier(b)}.{identifier(bc)}"
            graph[a].append((b, cond))
            graph[b].append((a, cond))
        seen, frontier = {start: []}, [start]
        while frontier:
            nxt = []
            for t in frontier:
                for u, cond in graph[t]:
                    if u not in seen:
                        seen[u] = seen[t] + [cond]
                        nxt.append(u)
            frontier = nxt
        return seen.get(goal)

    @tool
    def repair(self, sql, error):
        # Only touch unambiguous, local expressions. Ignore quoted SQL content.
        if not sql or "--" in sql or "/*" in sql:
            return sql
        if error and CFG["fix_syntax"]:
            fixed = syntax_repair(self, sql, error)
            if fixed != sql:
                return fixed
        # Repair one unmatched quote after a type in CAST, never balanced literals.
        if error and sql.count("'") % 2 and re.search(r"\bCAST\s*\(", sql, re.I):
            fixed, n = re.subn(r"(?i)(\bAS\s+(?:INTEGER|REAL|NUMERIC|TEXT|BLOB))'(?=\s*\))", r"\1", sql)
            if n == 1:
                return fixed
        if re.search(r"incomplete input|syntax error", error, re.I):
            fixed = balance_parens(sql)
            if fixed != sql:
                return fixed
        if re.search(r"no such function: (?:YEAR|NOW)\b", error, re.I):
            return fix_year(sql)
        if error.lower().startswith("no such column:"):
            fixed = normalize_identifiers(self, sql)
            if fixed != sql:
                return fixed
            return fix_column(self, sql, error.partition(":")[2].strip())
        if error:
            return sql
        return fix_case(self, sql)

    def candidate(self, response):
        sql = parse_sql(response)
        error, _ = self.check(sql)
        if CFG["local_repair"] and (error or has_text_filter(sql)):
            changed = self.repair(sql, error)
            if changed != sql:
                err2, rows2 = self.check(changed)
                # Moving punctuation inside an identifier can expose an
                # unfinished outer expression. Try one final bounded balance.
                if error and err2 == "incomplete input" and CFG["fix_syntax"]:
                    balanced = balance_parens(changed)
                    if balanced != changed:
                        changed = balanced
                        err2, rows2 = self.check(changed)
                if not err2 and (rows2 or error):
                    return changed, ""
        return sql, error

    def finalize_sql(self, question, hint, sql, error):
        if error or not CFG["local_repair"]:
            return sql
        if single_value_question(question):
            change = keep_asked_column(question, sql)
            if change and not self.check(change)[0]:
                sql = change
        # Leave relationship constraints alone by default.
        changed = orient_order(question, sql)
        changed = ratio_scale(question, hint, changed)
        if CFG["prune"] and re.search(r"\bJOIN\b", changed, re.I):
            changed = prune_joins(self, question, hint, changed)
        if changed != sql and not self.check(changed)[0]:
            return changed
        return sql

    def direct(self, question, hint):
        if CFG["relational"] and CFG["safe_plans"]:
            plan = relational_plan(self, question, hint)
            if plan and not self.check(plan)[0]:
                return plan
        if CFG["safe_plans"] or CFG["formulas"]:
            plan = aggregate_plan(self, question, hint, siblings=CFG["formulas"])
            if plan and not self.check(plan)[0]:
                return plan
        return None

    def answer(self, question, hint):
        plan = self.direct(question, hint)
        if plan:
            return {"sql": plan}
        matches = key_matches(self, question, hint) if CFG["ground_keys"] and CFG["sql_values"] else []
        schema = self.context(question, hint, matches=matches)
        prompt = sql_prompt(question, hint)
        if re.search(r"(?<!\w)" + re.escape(self.name) + r"(?!\w)", question, re.I):
            prompt += f" {self.name} names the database. Only use it as a filter if supported by data."
        messages = [{"role": "system", "content": prompt},
                    {"role": "user", "content": f"{schema}\nHint: {hint}\nQuestion: {question}"}]
        started = time.monotonic()
        first = generate(messages)
        sql, error = self.candidate(first)
        sql = self.finalize_sql(question, hint, sql, error)
        # A second long request on a slow CPU can zero the entire question.
        # Keep the best available result once a first pass uses half the budget.
        if not CFG["retry"] or time.monotonic() - started >= config.QUESTION_TIME_LIMIT_S / 2:
            return {"sql": sql}
        # A valid empty result can be correct. Spend another call only on an
        # execution failure or on a specific contradiction we can re-check.
        issues = [] if error or not CFG["review"] else review(question, hint, sql, self)
        conflict = key_conflict(self, sql, matches) if matches and not error and CFG["review"] else ""
        if conflict:
            issues.append(conflict)
        empty = bool(not error and CFG["empty_retry"] and self.empty(sql))
        if empty:
            issues.append(self.empty_feedback(sql))
        if not error and not issues:
            return {"sql": sql}
        reason = "SQLite error: " + self.feedback(error, sql) if error else " ".join(issues)
        if error and CFG["compact"] and re.search("no such (column|table)", error, re.I):
            # The short schema may have hidden a useful column. Restore the full list once.
            expanded = self.context(question, hint, full=True, matches=matches)
            messages[1]["content"] = f"{expanded}\nHint: {hint}\nQuestion: {question}"
        if error:
            # An independent draft avoids anchoring the model to a failed query.
            if "aggregate" in error.casefold():
                reason += " Aggregate per group in a subquery before aggregating again. Filter groups in HAVING."
            if "syntax" in error.casefold() or "token" in error.casefold():
                reason += " Copy quoted identifiers exactly, including all punctuation."
            messages[1]["content"] += "\nPrevious attempt failed. " + reason + " Write a fresh query."
        else:
            messages.extend([
                {"role": "assistant", "content": first[:1200]},
                {"role": "user", "content": f"{reason} Check requested fields, filters and joins."}
            ])
        try:
            other, err2 = self.candidate(generate(messages, retry=True))
            other = self.finalize_sql(question, hint, other, err2)
        except llm.LLMError:
            if not error:
                return {"sql": sql}
            raise
        if err2:
            return {"sql": sql}
        if issues:
            remaining = review(question, hint, other, self)
            if matches and key_conflict(self, other, matches):
                remaining.append("key conflict")
            if empty and self.empty(other):
                remaining.append("still empty")
            if len(remaining) >= len(issues):
                return {"sql": sql}
            # Replacing a wrong filter by forgetting the identifier is not a fix.
            if conflict and any(literal(v) in sql and literal(v) not in other for _,_,v in matches):
                return {"sql": sql}
        return {"sql": other}


@tool
def review(question, hint, sql, meta=None):
    """Flag a few checkable mismatches. This is not a proof of semantic accuracy."""
    issues = []
    if CFG["hint_check"]:
        lost = missing_hint_values(hint, sql, meta)
        if lost:
            issues.append("The hint gives " + ", ".join(lost) + " but the query does not use it.")
        if single_value_question(question) and len(select_list(sql)) > 1 and not keep_asked_column(question, sql):
            issues.append("The question asks for one value: return only that column.")
    if (re.search(r"\b(now\s*\(|current_timestamp|current_date)", hint, re.I)
            and not re.search(r"\b(now|current_timestamp|current_date)\b", sql, re.I)):
        issues.append("Use the current date as specified in the hint, e.g. date('now').")
    if (re.search(r"\bdistinct\b", hint, re.I) and re.search(r"\bcount\s*\(", sql, re.I)
            and not re.search(r"\b(distinct|group\s+by)\b", sql, re.I)):
        issues.append("Count distinct entities as required by the hint.")
    if CFG["semantic_review"]:
        if (re.search(r"\bhow many (?:different|distinct|unique)\b", question, re.I)
                and re.search(r"\bjoin\b", sql, re.I)
                and re.search(r"\bcount\s*\(\s*(?!distinct\b)", sql, re.I)
                and not re.search(r"\b(?:distinct|group\s+by|exists)\b", sql, re.I)):
            issues.append("Count unique entities, not joined rows; check join multiplicity.")
    direction = re.findall(r"\b(ascending|descending)\b", question, re.I)
    if len(direction) == 1:
        wanted = "ASC" if direction[0].lower() == "ascending" else "DESC"
        orders = re.findall(r"\border\s+by\s+([^,;]+?)(?=,|\blimit\b|;|$)", sql, re.I)
        if not orders or (len(orders) == 1 and
                          ("DESC" if re.search(r"\bdesc\s*$", orders[0], re.I) else "ASC") != wanted):
            issues.append(f"Apply the requested ORDER BY direction {wanted}.")
    return issues


@tool
def sql_prompt(question, hint):
    text = (question + " " + hint).casefold()
    rules = ["SQLite SELECT only. Use exact identifiers as shown, single-quoted values. "
             "Follow the hint. Only requested columns, in order. Use one table if sufficient. Only join via keys for a required field or relationship."]
    if re.search(r"\b(age|year|years|birthday|oldest|youngest|now)\b", text):
        rules.append("Year: strftime('%Y', d). Current year: strftime('%Y','now').")
    if re.search(r"(?:above|below|more than|less than|greater than|higher than).{0,18}average", question, re.I):
        rules.append("Compare each row to a scalar AVG subquery. Apply the same population filters unless stated otherwise.")
    if scalar_average(question):
        rules.append("A mean over groups needs one value per group before AVG. No percentage scaling.")
    elif re.search(r"percent|%", question, re.I):
        rules.append("Percentage: 100.0*x/y. Keep numerator-only filters inside CASE.")
    elif re.search(r"\bratio\b|how many times|divide", text):
        rules.append("Ratio: 1.0*x/y, follow DIVIDE order.")
    if re.search(r"\b(?:underage|age|aged|older|younger)\b", question, re.I):
        rules.append("Age = year at the event minus birth year.")
    if re.search(r"\brank(?:ed|ing)?\b", question, re.I):
        rules.append("For a requested ranking include the metric and RANK() OVER (ORDER BY ...).")
    if re.search(r"\b(distinct|unique|different)\b", text):
        rules.append("Use COUNT(DISTINCT key) for unique entities.")
    if re.search(r"\b(highest|lowest|most|least|largest|smallest|biggest|oldest|youngest|maximum|minimum|"
                 r"top|best|worst|cheapest|longest|shortest|earliest|latest)\b", question, re.I):
        if not re.search(r"\b(?:top|bottom|per|each)\b|\b\d+(?:st|nd|rd|th)\b", question, re.I):
            rules.append("For a single extreme use ORDER BY ... LIMIT 1.")
    if re.search(r"\bdecimal|\bround", text):
        rules.append("Round with ROUND(x, n) as requested.")
    elif re.search(r"\b(?:ratio|average|divide|percent(?:age)?)\b", text):
        rules.append("Use real division without rounding.")
    if re.search(r"\b(?:top|bottom)\s+(?:\d+|\w+)|\b\d+(?:st|nd|rd|th)\b", question, re.I):
        rules.append("Respect the requested count or rank. Use OFFSET for an ordinal and window functions for per-group ranks.")
    if re.search(r"\b(?:ascending|descending)\b", question, re.I):
        rules.append("Use the explicit order in the question.")
    rules.append('Return JSON {"sql":"SELECT ..."} only.' if CFG["structured"] else "Return SQL only.")
    return " ".join(rules)


SQL_FORMAT = {"type": "object", "properties": {"sql": {"type": "string"}},
              "required": ["sql"], "additionalProperties": False}


def generate(messages, retry=False):
    return llm.chat(messages, label="sql retry" if retry else "sql",
                    max_tokens=300, json_schema=SQL_FORMAT if CFG["structured"] else None).content


@tool
def parse_sql(text):
    text = text.strip()
    if text.startswith("{"):
        try:
            text = json.loads(text)["sql"]
            if not isinstance(text, str):
                return ""
        except (ValueError, KeyError, TypeError):
            return ""
    block = re.search(r"```(?:sqlite|sql)?\s*(SELECT\b.*?|WITH\b.*?)(?:```|$)", text, re.I | re.S)
    if block:
        text = block[1]
    # Leave spaces and punctuation inside identifiers and string literals intact.
    text = text.strip().removesuffix(";").strip()
    start = rf"^(?:SELECT\b|WITH\s+(?:RECURSIVE\s+)?{IDENT}\s*(?:\([^)]*\)\s*)?AS\b)"
    return text if re.match(start, text, re.I) else ""


IDENT = r'(?:\w+|"[^"]+"|`[^`]+`|\[[^\]]+\])'
STRING = r"'(?:''|[^'])*'"
QUOTED = STRING + r'|"[^"]*"|`[^`]*`|\[[^\]]*\]'
YEAR = re.compile(rf"(?P<safe>{QUOTED})|\bYEAR\s*\(\s*(?P<arg>NOW\s*\(\s*\)|{STRING}|(?:{IDENT}\.)?{IDENT})\s*\)", re.I)


def fix_year(sql):
    def replace(m):
        if m["safe"]:
            return m[0]
        arg = m["arg"]
        if re.fullmatch(r"now\s*\(\s*\)|current_timestamp|current_date", arg, re.I):
            arg = "'now'"
        return f"CAST(strftime('%Y',{arg}) AS INTEGER)"
    fixed = YEAR.sub(replace, sql)
    return re.sub(rf"({QUOTED})|\bNOW\s*\(\s*\)", lambda m: m[1] or "CURRENT_TIMESTAMP",
                  fixed, flags=re.I)


def mask_strings(sql):
    return re.sub(STRING, lambda m: "'" + " " * (len(m[0]) - 2) + "'", sql)


def balance_parens(sql):
    """Append missing closing parentheses; never touches quoted text."""
    masked = re.sub(QUOTED, "", sql)
    depth = 0
    for ch in masked:
        depth += (ch == "(") - (ch == ")")
        if depth < 0:
            return sql
    return sql + ")" * depth if 0 < depth <= 3 else sql


def select_list(sql):
    """Top-level expressions of the outermost SELECT."""
    masked = re.sub(QUOTED, lambda m: m[0][0] + " " * (len(m[0]) - 2) + m[0][-1], sql)
    m = re.match(r"\s*SELECT\s+(?:DISTINCT\s+)?", masked, re.I)
    if not m:
        return []
    depth, start, items = 0, m.end(), []
    for i in range(m.end(), len(masked)):
        ch = masked[i]
        depth += (ch == "(") - (ch == ")")
        if depth == 0 and ch == ",":
            items.append(sql[start:i]); start = i + 1
        elif depth == 0 and re.match(r"\bFROM\b", masked[i:i+5], re.I) and re.match(r"\W", masked[i-1]):
            items.append(sql[start:i]); return [x.strip() for x in items]
    items.append(sql[start:])
    return [x.strip() for x in items]


AGG_WORDS = {"avg": {"average", "mean"}, "sum": {"total", "sum"}, "count": {"many", "number", "count"},
             "max": {"highest", "maximum", "most", "largest"}, "min": {"lowest", "minimum", "least", "smallest"}}


@tool
def keep_asked_column(question, sql):
    """For a one-value question, keep the one output column whose alias or aggregate matches it.

    Returns the narrowed query, or None when no single column is clearly the asked one.
    """
    items = select_list(sql)
    if len(items) < 2 or re.search(r"\b(?:GROUP BY|HAVING|UNION|ORDER BY|OVER)\b", sql, re.I):
        return None
    asked = stems(question) | set(words(question))
    scores = []
    for item in items:
        alias = re.search(r"\bAS\s+(" + IDENT + r")\s*$", item, re.I)
        terms = stems(alias[1].strip('`"[]').replace("_", " ")) if alias else set()
        for fn, syn in AGG_WORDS.items():
            if re.match(fn + r"\s*\(", item.strip(), re.I):
                terms |= syn
        scores.append(len(terms & asked))
    best = max(scores)
    if best == 0 or scores.count(best) != 1 or any(0 < x < best for x in scores):
        return None
    keep = items[scores.index(best)]
    m = re.match(r"\s*SELECT\s+(?:DISTINCT\s+)?", sql, re.I)
    head = sql[:m.end()]
    tail = sql[m.end():]
    # Find the end after consuming each distinct expression in sequence.
    stop = 0
    for item in items:
        pos = tail.find(item, stop)
        if pos < 0 or not item:
            return None
        stop = pos + len(item)
    return head + keep + tail[stop:]


def single_value_question(question):
    """One sentence asking for one quantity ("What is the average ...?")."""
    q = question.strip()
    if re.search(r"[.?!;]\s+\S", q) or re.search(r"\b(and|list|indicate|include|show|along|respectively|each|per)\b|,", q, re.I):
        return False
    return bool(re.match(r"(?:how many|how much)\b|(?:what is|what's|what was|calculate)\s+(?:the\s+)?"
                         r"(?:average|percentage|percent|ratio|total|sum|number|count|difference|proportion)\b", q, re.I))


def missing_hint_values(hint, sql, meta=None):
    """Literal filter values stated in the hint that the query never mentions."""
    lost = []
    low = sql.casefold()
    for col, value in re.findall(r"([`\w\-\(\) ]{1,40}?)\s*=\s*'([^']{1,60})'", hint):
        found = "'" + value.casefold().replace("'", "''") + "'" in low or (
            re.fullmatch(r"-?\d+(?:\.\d+)?", value)
            and re.search(r"(?<![\w.'])" + re.escape(value) + r"(?![\w.'])", sql))
        if not found:
            quoted = re.findall(r"`([^`]+)`", col)
            col = quoted[-1] if quoted else (col.split() or [""])[-1].strip("()")
            if meta is not None and not any(c.casefold() == col.casefold() for _, c in meta.names.values()):
                continue  # the hint names something that is not a column; do not insist
            lost.append(f"{col} = '{value}'")
    for value in re.findall(r"(?:>=|<=|<>|!=|>|<|=)\s*(-?\d+(?:\.\d+)?)\b", hint):
        if not re.search(r"(?<![\w.])" + re.escape(value) + r"(?![\w.])", sql):
            lost.append(value)
    # One clear signal is enough; avoid long lists from hints with OR alternatives.
    return lost[:2] if not re.search(r"\bor\b", hint, re.I) else []


def alias_map(sql):
    out = {}
    reserved = set("where join inner left right cross outer full on group order having limit using natural".split())
    for tb, alias in TABLE.findall(mask_strings(sql)):
        t = tb.strip('`"[]')
        out[t.casefold()] = t
        if alias and alias.casefold() not in reserved:
            out[alias.casefold()] = t
    return out


def has_text_filter(sql):
    return bool(re.search(r"=\s*'", sql))


# Restrict spelling repairs to plain comparisons in simple SELECT statements.
TABLE = re.compile(rf"\b(?:FROM|JOIN)\s+({IDENT})(?:\s+(?:AS\s+)?(?!join\b)(\w+))?", re.I)
EQUALITY = re.compile(rf"(?P<safe>{STRING})|(?P<left>(?:(?P<t>{IDENT})\s*\.\s*)?(?P<c>{IDENT})\s*=\s*)(?P<v>{STRING})", re.I)


def unquote(s):
    return s.strip('`"[]').casefold()


def fix_column(meta, sql, missing):
    """A unique spelling equivalent on an explicitly referenced table.
    No fuzzy substitution. Let the model handle aliases and ambiguous candidates.
    """
    if missing.count(".") != 1:
        return sql
    owner, field = missing.split(".")
    tables = {unquote(t) for t, _ in TABLE.findall(re.sub(STRING, "''", sql))}
    if owner.casefold() not in tables:
        return sql
    key = "".join(words(field))
    targets = [(t, c) for t, c in meta.names.values()
               if t.casefold() in tables and "".join(words(c)) == key]
    if not key or len(targets) != 1:
        return sql
    table, col = targets[0]
    pattern = rf"(?P<string>{STRING})|(?P<t>{IDENT})\s*\.\s*(?P<c>{IDENT})"
    def replace(m):
        if (not m["string"] and unquote(m["t"]) == owner.casefold()
                and unquote(m["c"]) == field.casefold()):
            return f"{quote(table)}.{quote(col)}"
        return m[0]
    return re.sub(pattern, replace, sql)


def fix_case(meta, sql):
    masked = re.sub(STRING, "''", sql)
    if len(re.findall(r"\bSELECT\b", masked, re.I)) != 1 or not re.match("SELECT", sql, re.I):
        return sql
    aliases = {}
    reserved = set("where join inner left right cross outer full on group order having limit using".split())
    for tb, alias in TABLE.findall(masked):
        aliases[unquote(tb)] = unquote(tb)
        if alias and alias.casefold() not in reserved:
            aliases[alias.casefold()] = unquote(tb)
    where = re.search(r"\bWHERE\b", re.sub(STRING, lambda m: " "*len(m[0]), sql), re.I)
    if not where:
        return sql
    with closing(kit.connect(meta.name)) as conn:
        def replace(m):
            if m["safe"] or m.start() < where.end():
                return m[0]
            col = unquote(m["c"])
            tables = {aliases.get(unquote(m["t"]))} if m["t"] else set(aliases.values())
            options = [meta.names[t, col] for t in tables if (t, col) in meta.names]
            if len(options) != 1:
                return m[0]
            t, c = options[0]
            value = m["v"][1:-1].replace("''", "'")
            if not value.isascii() or not any(x.isalpha() for x in value):
                return m[0]
            rows = conn.execute(f"SELECT DISTINCT {quote(c)} COLLATE BINARY FROM {quote(t)} "
                                f"WHERE {quote(c)} COLLATE NOCASE = ? LIMIT 2", (value,)).fetchall()
            if len(rows) == 1 and isinstance(rows[0][0], str) and rows[0][0].lower() == value.lower():
                return m["left"] + literal(rows[0][0])
            return m[0]
        return EQUALITY.sub(replace, sql)


# A model can add an INNER JOIN that changes the population of an aggregate.
# Only consider a flat tree of declared FK equalities. Retain every bridge,
# every referenced table and any table named by the user or evidence.
SIMPLE_NAME = r'(?:[A-Za-z_]\w*|"\w+"|`\w+`|\[\w+\])'
SOURCE = re.compile(rf"({SIMPLE_NAME})(?:\s+(?:AS\s+)?({SIMPLE_NAME}))?", re.I)
LINK = re.compile(rf"({SIMPLE_NAME})\.({SIMPLE_NAME})\s*=\s*({SIMPLE_NAME})\.({SIMPLE_NAME})", re.I)


@tool
def prune_joins(meta, question, hint, sql):
    """Remove unsupported leaves from simple aggregate queries only."""
    masked = re.sub(STRING, lambda m: " " * len(m[0]), sql)
    if (not re.match(r"SELECT\s+", sql, re.I)
            or not re.search(r"\b(?:COUNT|SUM|AVG)\s*\(", masked, re.I)
            or len(re.findall(r"\bSELECT\b", masked, re.I)) != 1
            or re.search(r"\b(?:left|cross|right|full|outer|natural|using|union|except|intersect|"
                         r"group|having|over|limit|order)\b|;|--|/\*", masked, re.I)
            or re.search(r"\b(?:without|lack|exists?|absent|missing|at least|any|never)\b", question+" "+hint, re.I)):
        return sql
    body = re.search(r"\s+FROM\s+(.+?)\s+WHERE\s+", masked, re.I | re.S)
    if not body:
        return sql
    parts = re.split(r"\s+(?:INNER\s+)?JOIN\s+", body[1], flags=re.I)
    if len(parts) < 2:
        return sql
    tables, clauses, edges = {}, {}, []
    declared = {tuple(x.casefold() for x in step) for step in meta.edges}
    for i, part in enumerate(parts):
        pair = re.split(r"\s+ON\s+", part, flags=re.I)
        source = SOURCE.fullmatch(pair[0])
        if not source or len(pair) != (2 if i else 1):
            return sql
        table, alias = unquote(source[1]), unquote(source[2] or source[1])
        if table in tables.values() or alias in tables:
            return sql
        if i:
            link = LINK.fullmatch(pair[1])
            if not link:
                return sql
            x, xc, y, yc = map(unquote, link.groups())
            if x == alias:
                x, xc, y, yc = y, yc, x, xc
            if y != alias or x not in tables:
                return sql
            if {(tables[x], xc, table, yc), (table, yc, tables[x], xc)}.isdisjoint(declared):
                return sql
            edges.append((x, y, pair[1]))
        tables[alias], clauses[alias] = table, pair[0]
    expressions = masked[:body.start()] + " " + masked[body.end():]
    required = {unquote(a) for a in re.findall(rf"({SIMPLE_NAME})\s*\.", expressions)}
    if not required or not required <= tables.keys():
        return sql
    # If any field could be unqualified, leave ownership to the model.
    rest = re.sub(rf"{SIMPLE_NAME}\s*\.\s*{IDENT}", " ", expressions)
    if any(re.search(r"(?<!\w)" + re.escape(c) + r"(?!\w)", rest, re.I)
           for t, c in meta.names if t in tables.values()):
        return sql
    terms = stems(question + " " + hint)
    for alias, table in tables.items():
        if any(x[:4] == y[:4] for x in words(table) for y in terms):
            required.add(alias)
    active = set(tables)
    for _ in range(len(tables)):
        leaves = {a for a in active-required if sum(a in (x, y) for x, y, _ in edges) == 1}
        if not leaves:
            break
        active -= leaves
        edges = [(x, y, e) for x,y,e in edges if x in active and y in active]
    if not active or active == set(tables):
        return sql
    root = next(a for a in tables if a in active)
    source = clauses[root] + "".join(f" JOIN {clauses[y]} ON {e}" for _, y, e in edges)
    return sql[:body.start(1)] + source + sql[body.end(1):]


@tool
def ratio_scale(question, hint, sql):
    """A ratio or 'how many times' can be inflated by a percentage prefix."""
    if (not re.search(r"\bratio\b|\bhow many times\b", question, re.I)
            or re.search(r"%|percent|\b100\b", question + " " + hint, re.I)
            or len(select_list(sql)) != 1 or "/" not in sql):
        return sql
    return re.sub(r"^(SELECT\s+)100(?:\.0+)?\s*\*\s*(?=(?:SUM|COUNT)\s*\()",
                  r"\g<1>1.0 * ", sql, flags=re.I)


@tool
def normalize_identifiers(meta, sql):
    """Undo a second layer of quotes on a known identifier, never in a value."""
    names = {c.casefold() for _, c in meta.names.values()}
    def fix(m):
        if m[1] or m[2].casefold() not in names:
            return m[0]
        return quote(m[2])
    return re.sub(rf'({STRING})|`\\?"([^"`\\]+)\\?"`', fix, sql)


class Solution:
    def setup(self):
        self.wiki = Wiki()
        self.dbs = {p.stem: Database(p.stem) for p in sorted(kit.DB_DIR.glob("*.sqlite"))}

    def answer(self, task, q):
        question = q["question"].strip()
        if task == "doc_qa":
            return self.wiki.answer(question)
        if task == "sql_qa":
            return self.dbs[q["db_id"]].answer(question, (q.get("evidence") or "").strip())
        raise ValueError(f"Unknown task {task}")
