"""The exact keys a knowledge query may name: identifier-shaped terms (`orders_daily`,
`server.port`, `pool.max-size`, `userId`) the exact-key leg of `knowledge.search`
looks up in the `keys` an extractor gave each chunk (the objects and columns a SQL
statement defines or reads, a TOML key path). Pure.

A term counts when it cannot be a plain word: it has an underscore, a dot, a `$` or
a digit, or a capital after a lowercase letter. A plain word (`status`, `name`) or an
acronym (`ID`, `TTL`) is a column of many tables as often as it is the word a prose
question means, and the lexical leg matches it already; it counts only when it is
the whole query, a lookup of one name. A dash joins the segments of a dotted path (a
TOML bare key may hold one) and nothing else, so prose like `well-known` stays out.

Keys are stored as their source spells them. Each term is looked up as written and
lowercased, so `Events` also finds a key `events`; `events` does not find `Events`.

A search that names a key kind a source extractor declares (`kinds`) also looks each
term of the query up as the key `<kind>:<term>` (`kind_keys`), digits alone included,
lowercased: a key output stores its value case-folded. Within the bound, the terms that
hold a digit go first, then those that hold a mark, then plain words, so a long question
keeps the code it ends with.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from itertools import islice

# A dotted path whose segments may hold dashes (a qualified table, a TOML key path),
# or a single identifier; the term is group 1 or group 2. A dotted path is tried
# once per run, from its first letter: a later letter in the run reads the same
# run to the same end, so trying each one costs the square of the run.
_TERM = re.compile(
    r"(?<![A-Za-z0-9_$-])[0-9$-]*+([A-Za-z_][A-Za-z0-9_$-]*+(?:\.[A-Za-z0-9_$-]+)+)"
    r"|([A-Za-z_][A-Za-z0-9_$]*)"
)
# A term of a query that names a key kind: a run of letters, digits and `_.:/-` that
# starts with a letter or digit and ends with one or `_`, so a sentence's last `.` is
# left out.
_KIND_TERM = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9_.:/-]*[A-Za-z0-9_])?")
# What ranks a key kind's term first.
_DIGIT = re.compile(r"[0-9]")
# What a plain word or an acronym has none of.
_IDENTIFIER_MARK = re.compile(r"[_.$0-9]|[a-z][A-Z]")
# Terms shorter than this name too many keys to narrow anything.
MIN_KEY_CHARS = 2  # not a setting: a property of what a key is
# The most candidates one query sends to the leg.
MAX_QUERY_KEYS = 32  # not a setting: bounds the statement's parameter


def query_keys(query: str) -> list[str]:
    """The query's candidate keys, in the order written, each once."""
    terms = [(dotted or word).rstrip("-") for dotted, word in _TERM.findall(query or "")]
    terms = [t for t in terms if len(t) >= MIN_KEY_CHARS]
    whole = len(terms) == 1 and (query or "").strip() == terms[0]
    out: dict[str, None] = {}
    for term in terms:
        if whole or _IDENTIFIER_MARK.search(term):
            out.setdefault(term, None)
            out.setdefault(term.lower(), None)
    return list(out)[:MAX_QUERY_KEYS]


def kind_keys(query: str, kinds: Sequence[str]) -> list[str]:
    """`<kind>:<term>` for each term of the query and each key kind of `kinds`, which the
    source filter names once each, the term lowercased, as a key output stores its value
    case-folded, each once, at most MAX_QUERY_KEYS: the terms that hold a digit first,
    then those that hold a mark (`_.:/-`), then plain words, each group in the order
    written, so the bound cuts a long question's words before its codes. Unlike
    `query_keys`, a term of digits alone counts: a key kind says the term is an
    identifier, such as error code 62."""
    if not kinds:
        return []
    terms = dict.fromkeys(_KIND_TERM.findall((query or "").lower()))
    # A term holds letters, digits and marks alone, so one with no digit that is not all
    # letters holds a mark; the sort is stable, so each group keeps the order written.
    ranked = sorted(terms, key=lambda t: (_DIGIT.search(t) is None, t.isalpha()))
    return list(islice((f"{kind}:{term}" for term in ranked for kind in kinds), MAX_QUERY_KEYS))


def leg_keys(query: str, kind_keys: Sequence[str] = ()) -> list[str]:
    """The keys the exact-key leg ranks by: `kind_keys` (`kind_keys` of a search's key
    kinds) first, then the query's own (`query_keys`), each once, at most MAX_QUERY_KEYS,
    so the bound never cuts a kind key."""
    return list(dict.fromkeys([*kind_keys, *query_keys(query)]))[:MAX_QUERY_KEYS]
