"""Entities are canonical where they enter a row (the writer's input, the extractor's
reply), in the form a search's entity filter is canonicalised to. Canonicalisation is
idempotent, so a row that already holds canonical text keeps it."""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import pytest

from server.memory.domain import graph_quality
from server.memory.domain.graph_quality import (
    LEXICON_FILE,
    MAX_ENTITY_CHARS,
    canonical_entities,
    canonical_entity_text,
    entity_spelling,
    entity_spellings,
)
from server.memory.workers.entity_extractor import Named, _parse_entities


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [
        ("api responses", "api response"),
        ("sql databases", "sql database"),
        ("Billing Services", "billing service"),
        ("sizes", "size"),
        ("classes", "class"),
        ("buzzes", "buzz"),
        ("boxes", "box"),
        ("parties", "party"),
        ("shelves", "shelf"),
        ("The Ledger's", "ledger"),
        ("status", "status"),
    ],
)
def test_canonical_text_is_a_fixed_point(raw: str, canonical: str) -> None:
    assert canonical_entity_text(raw) == canonical
    assert canonical_entity_text(canonical) == canonical


def test_canonical_entities_fold_surface_forms_once_in_order() -> None:
    assert canonical_entities(["Billing Services", "billing service", "The Ledger", ""]) == [
        "billing service",
        "ledger",
    ]


def test_the_extractor_reply_is_canonical() -> None:
    assert _parse_entities('["API Responses", "api response", "Kafka"]') == Named(
        ["api response", "kafka"], {}
    )


@pytest.mark.parametrize(
    ("plural", "singular"),
    [
        ("buses", "bus"),
        ("gases", "gas"),
        ("lenses", "lens"),
        ("irises", "iris"),
        ("statuses", "status"),
        ("viruses", "virus"),
        ("classes", "class"),
        ("aliases", "alias"),
        ("responses", "response"),
        ("databases", "database"),
        ("cases", "case"),
        ("uses", "use"),
        ("sizes", "size"),
        ("buzzes", "buzz"),
        ("waltzes", "waltz"),
        ("kits", "kit"),
        ("parties", "party"),
        ("boxes", "box"),
        ("breaches", "breach"),
        ("shelves", "shelf"),
    ],
)
def test_a_plural_and_its_singular_are_one_entity(plural: str, singular: str) -> None:
    assert canonical_entity_text(plural) == canonical_entity_text(singular) == singular


@pytest.mark.parametrize("raw", ['"The Ledger"', "(The Ledger)", "the the ledger", "[a] ledger"])
def test_an_article_behind_punctuation_is_dropped_once(raw: str) -> None:
    assert canonical_entity_text(raw) == "ledger"
    assert canonical_entity_text(canonical_entity_text(raw)) == "ledger"


@pytest.mark.parametrize("raw", ["re.S", "re.S.S.S.S.S", "Re.S.", "v2.x's", "(the) Ledgers."])
def test_trailing_punctuation_is_taken_and_a_dotted_name_kept(raw: str) -> None:
    once = canonical_entity_text(raw)
    assert canonical_entity_text(once) == once
    assert canonical_entity_text("re.S") == "re.s"


@pytest.mark.parametrize(
    ("raw", "canonical"), [("HTTPS", "https"), ("HTTP", "http"), ("DNS", "dns"), ("GCS", "gcs")]
)
def test_an_acronym_is_not_a_plural(raw: str, canonical: str) -> None:
    assert canonical_entity_text(raw) == canonical
    assert canonical_entities(["HTTP", "HTTPS"]) == ["http", "https"]


# Names that are no plural, the 67 measured when the noun lexicon was chosen: each keeps
# its spelling, so its canonical form is the name in lower case. The spelling rule alone
# cuts the final "s" of 37 of them ("toma", "kubernete", "texa").
NAMES_KEPT = {
    "named in the issue": [
        "Tomas", "James", "Charles", "Texas", "Las Vegas", "Netherlands", "United States",
        "analytics", "CORS", "depends", "Jonas", "Ines", "Paris", "status",
    ],
    "product names": [
        "Kubernetes", "Postgres", "Redis", "Jenkins", "Keras", "macOS", "iOS", "AWS", "DNS",
        "Prometheus", "Hermes", "Mercedes", "Chaos Mesh",
    ],
    "people and places": [
        "Thomas", "Nicholas", "Lucas", "Douglas", "Marcus", "Agnes", "Doris", "Dennis",
        "Lewis", "Hughes", "Jules", "Moses", "Carlos", "Elias", "Tobias", "Lukas",
        "Andreas", "Dallas", "Kansas", "Athens", "Wales", "Mars", "Venus", "Celsius",
    ],
    "singular words that end in s": [
        "news", "physics", "series", "mathematics", "atlas", "canvas", "lens", "bias",
        "analysis", "basis", "crisis", "thesis", "axis", "bonus", "campus", "focus",
    ],
}  # fmt: skip
_KEPT = [name for names in NAMES_KEPT.values() for name in names]


@pytest.mark.parametrize("raw", _KEPT)
def test_a_name_that_is_no_plural_keeps_its_spelling(raw: str) -> None:
    assert canonical_entity_text(raw) == raw.lower()
    assert canonical_entity_text(raw.lower()) == raw.lower()


def test_the_kept_names_are_the_67_measured() -> None:
    assert len(_KEPT) == len(set(_KEPT)) == 67


@pytest.mark.parametrize(
    "raw",
    [
        # The name ends in a proper noun the lexicon lists, after an article or a phrase.
        "the Netherlands",
        "city of Las Vegas",
        # An acronym the lexicon lists, and a plural that ends in its lower-case spelling.
        "AIDS",
        "hearing aids",
        # A code identifier whose last segment is no English noun.
        "Part::setColumnsSizes",
    ],
)
def test_a_name_that_ends_in_one_that_keeps_its_s_keeps_it(raw: str) -> None:
    kept = entity_spelling(raw)
    assert kept.endswith("s")
    assert canonical_entity_text(raw) == kept
    assert canonical_entity_text(kept) == kept


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [
        ("Rockets", "rocket"),
        ("Workers", "worker"),
        ("Houston Rockets", "houston rocket"),
        ("Cloudflare Workers", "cloudflare worker"),
        # WordNet lists these as a surname, a book and a product; they are plurals first.
        ("user sessions", "user session"),
        ("form fields", "form field"),
        ("phone numbers", "phone number"),
        ("browser windows", "browser window"),
        # A surname alone reads as the plural; the full name WordNet lists is kept below.
        ("Gates", "gate"),
    ],
)
def test_a_name_that_is_also_a_common_plural_still_folds(raw: str, canonical: str) -> None:
    # A team or a product named with an English plural reads as that plural: the
    # canonical form cannot tell them apart.
    assert canonical_entity_text(raw) == canonical
    assert canonical_entity_text(canonical) == canonical


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [
        ("Paris hotels", "paris hotel"),
        ("Wales offices", "wales office"),
        ("api keys", "api key"),
        ("companies", "company"),
        ("feature views", "feature view"),
        ("Kafka topics", "kafka topic"),
    ],
)
def test_a_common_plural_is_singular_after_a_name(raw: str, canonical: str) -> None:
    assert canonical_entity_text(raw) == canonical
    assert canonical_entity_text(canonical) == canonical


def _lexicon_sections() -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    names: list[str] = []
    for line in LEXICON_FILE.read_text(encoding="utf-8").splitlines():
        if line.startswith("["):
            names = sections.setdefault(line, [])
        elif line and not line.startswith("#"):
            names.append(line)
    return sections


def test_the_noun_lexicon_is_sorted_and_spelled_as_names_are() -> None:
    sections = _lexicon_sections()
    assert list(sections) == ["[proper]", "[common]"]
    proper, common = sections["[proper]"], sections["[common]"]
    assert proper == sorted(set(proper)) and common == sorted(set(common))
    assert len(proper) > 5000 and len(common) > 40000
    assert all(name.endswith("s") for name in proper)
    assert not any(c in name for name in common for c in " ./_-:")
    assert all(entity_spelling(name) == name for name in proper + common)
    assert "WordNet 3.0 Copyright 2006 by Princeton University" in LEXICON_FILE.read_text()


@pytest.mark.parametrize(
    ("raw", "spellings"),
    [
        # A plural the lexicon keeps (it does not know the word) and its singular.
        ("repos", ["repos", "repo"]),
        ("Repo", ["repo", "repos"]),
        ("webhook", ["webhook", "webhooks"]),
        ("api keys", ["api key", "api keys"]),
        # The node the spelling rule alone gives, and back.
        ("Tomas", ["tomas", "toma"]),
        ("Kubernetes", ["kubernetes", "kubernete"]),
        ("Las Vegas", ["las vegas", "las vega"]),
        # A proper noun written with another segment end keeps its "s" as well.
        ("United_States", ["united_states", "united_state"]),
        ("docs/United-States", ["docs/united-states", "docs/united-state"]),
        ("toma", ["toma", "tomas"]),
        # An abbreviation's plural; a two-letter word with a vowel is no abbreviation.
        ("pr", ["pr", "prs"]),
        ("io", ["io"]),
        # The lexicon stores "kits" as "kit"; "kit" has no other spelling.
        ("kit", ["kit"]),
        ("The user", ["user", "the user"]),
        # A word without a vowel is no plural; a name that keeps its "s" keeps it.
        ("HTTP", ["http"]),
        ("HTTPS", ["https"]),
        # A kept plural the spelling rule does not read as one ("-is") has no pair.
        ("API", ["api"]),
        ("APIs", ["apis"]),
        ("status", ["status"]),
        ("news", ["news"]),
        # A facet row can hold the name lowered; a facet name has no other number.
        ("error:HTTPError(404)", ["error:httperror 404", "error:httperror(404)"]),
        ("commit:abc123", ["commit:abc123"]),
        # An identifier names one thing exactly: a file path, a URL, an error name, a version.
        ("src/app/utils", ["src/app/utils"]),
        ("decisions.py", ["decisions.py"]),
        ("https://example.com/repos", ["https://example.com/repos"]),
        ("PaymentError", ["paymenterror"]),
        ("v2.1", ["v2.1"]),
        (" ", []),
    ],
)
def test_entity_spellings_are_the_canonical_form_first_then_the_stored_ones(
    raw: str, spellings: list[str]
) -> None:
    assert entity_spellings(raw) == spellings
    if spellings:
        assert spellings[0] == canonical_entity_text(raw)


def test_the_lexicon_is_read_on_first_use_not_at_import() -> None:
    # A fresh interpreter: importing the modules that canonicalise names reads nothing, a
    # name the spelling rule does not take for a plural reads nothing either, and the
    # first that it does reads the file once.
    program = (
        "import server.memory.app.facts, server.memory.app.entity_resolution\n"
        "import server.memory.workers.entity_extractor\n"
        "from server.memory.domain import graph_quality as g\n"
        "reads = lambda: g._lexicon.cache_info().currsize\n"
        "seen = [reads()]\n"
        "g.canonical_entity_text('Kafka topic'); seen.append(reads())\n"
        "g.canonical_entities(['Kafka topics', 'Tomas']); seen.append(reads())\n"
        "print(*seen, g._lexicon.cache_info().misses)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", program], text=True, capture_output=True, timeout=60, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.split() == ["0", "0", "1", "1"]


# each ligature is "fi" once normalised
@pytest.mark.parametrize("n", [MAX_ENTITY_CHARS // 2 + 1, MAX_ENTITY_CHARS])
def test_text_longer_than_the_cap_once_normalised_is_no_entity(n: int) -> None:
    assert canonical_entity_text("\ufb01" * n) == ""


@pytest.mark.parametrize(("prefix", "unit"), [("re", ".S"), ("", "x"), ("", "the "), ("", "s.")])
def test_a_name_at_the_cap_is_a_fixed_point(prefix: str, unit: str) -> None:
    once = canonical_entity_text((prefix + unit * MAX_ENTITY_CHARS)[:MAX_ENTITY_CHARS])
    assert once and canonical_entity_text(once) == once


def test_a_long_name_keeps_all_of_itself() -> None:
    prefix = "https://example.test/" + "x" * 179
    alpha, beta = canonical_entity_text(prefix + "/alpha"), canonical_entity_text(prefix + "/beta")
    assert alpha != beta and alpha.endswith("/alpha")


@pytest.mark.parametrize(
    "raw", ["İstanbul/" + "a" * 191, "İ" * 200, "ß" * 50 + "S", "\ufb01" * (MAX_ENTITY_CHARS // 2)]
)
def test_text_normalising_lengthens_is_a_fixed_point_too(raw: str) -> None:
    once = canonical_entity_text(raw)
    assert once and canonical_entity_text(once) == once


@pytest.mark.parametrize(
    ("raw", "canonical"),
    # "İ" and an accent: the dot goes and the "i" takes the accent ("í"); a second
    # dot goes too. U+03D4 is a symbol NFKC makes an upper-case letter of, and with
    # an accent its lower case is one letter ("ΰ").
    [
        ("x\u0130\u0301y", "x\u00edy"),
        ("x\u0130\u0307y", "xiy"),
        ("\u03d4", "\u03cb"),
        ("x\u03d4\u0301y", "x\u03b0y"),
    ],
)
def test_a_letter_normalising_changes_is_a_fixed_point(raw: str, canonical: str) -> None:
    assert canonical_entity_text(raw) == canonical
    assert canonical_entity_text(canonical) == canonical


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [
        ("The .NET Services", "net service"),
        ("the .the .net", "net"),
        (". a . the . ledgers", "ledger"),
        ("a.b", "a.b"),
        ("theory", "theory"),
    ],
)
def test_a_prefix_article_removal_exposes_is_taken_too(raw: str, canonical: str) -> None:
    assert canonical_entity_text(raw) == canonical
    assert canonical_entity_text(canonical) == canonical


@pytest.mark.parametrize(
    "raw",
    # A mark after a possessive: once the "'s" goes, the mark must join the letter
    # before it in the same pass, an upper-case "'S" included.
    ["x's\u0308y", "e'S\u0308e", "\u0130\u0307\u0307\u2019S\u0308", "1\u0386\u0307's\u0e38"],
)
def test_a_mark_after_a_possessive_is_a_fixed_point(raw: str) -> None:
    once = canonical_entity_text(raw)
    assert canonical_entity_text(once) == once


def test_canonical_text_is_a_fixed_point_for_any_mix_of_its_edge_pieces() -> None:
    import random

    pieces = ["the ", "a ", "an ", ".", " ", "'s", "s", "es", "ies", "net", "re", "x", "(", '"']
    pieces += ["error:", "commit:", "`", ")", "[", "]", "<", ">", "{", "}", "\t"]
    rng = random.Random(0)
    for _ in range(20000):
        raw = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 8)))
        once = canonical_entity_text(raw)
        assert canonical_entity_text(once) == once, raw


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [
        ("node.js", "node.js"),
        ("foo.rs", "foo.rs"),
        ("cyclic_aliases", "cyclic_alias"),
        ("system.databases", "system.database"),
        ("flaky-tests", "flaky-test"),
        ("Parts::Columns", "parts::column"),
        ("my_status", "my_status"),
        ("foo/", "foo/"),
    ],
)
def test_only_the_last_segment_of_a_name_is_singular(raw: str, canonical: str) -> None:
    assert canonical_entity_text(raw) == canonical
    assert canonical_entity_text(canonical) == canonical


# Frozen examples from this module, test_graph_quality.py, and the combining-mark
# corpus in test_entity_stopwords_and_embed_batch.py, plus coercion and cap edges.
_TEXT_ONLY_CASES = [
    ("api responses", "api response", "api_response", ["api responses"]),
    ("The Ledger's", "ledger", "ledger", ["The Ledger's"]),
    (
        "Alice's   API responses",
        "alice api response",
        "alice_api_response",
        ["Alice's   API responses"],
    ),
    ("  an Acme, Inc.  ", "acme inc", "acme_inc", ["an Acme, Inc."]),
    ("I", "user", "user", ["I"]),
    ("node.js", "node.js", "node.js", ["node.js"]),
    ("system.databases", "system.database", "system.database", ["system.databases"]),
    ("error:Classes", "error:classes", "error:classes", ["error:Classes"]),
    ("दिल्ली", "दिल्ली", "दिल्ली", ["दिल्ली"]),
    ("กรุงเทพ", "กรุงเทพ", "กรุงเทพ", ["กรุงเทพ"]),
    ("Zu\u0308rich", "zürich", "zürich", ["Zu\u0308rich"]),
    ("İstanbul", "istanbul", "istanbul", ["İstanbul"]),
    ("The Straße", "straße", "straße", ["The Straße"]),
    ("Café-Bar!", "café-bar", "café-bar", ["Café-Bar!"]),
    ("ＴＯＫＹＯ", "tokyo", "tokyo", ["ＴＯＫＹＯ"]),
    ("ﬁnance", "finance", "finance", ["ﬁnance"]),
    ("x\u0130\u0301y", "x\u00edy", "x\u00edy", ["x\u0130\u0301y"]),
    ("", "", "", []),
    ("   ", "", "", []),
    (None, "", "", []),
    (False, "", "", []),
    (0, "", "", []),
    ([], "", "", []),
    ({}, "", "", []),
    ((), "", "", []),
    ("...", "", "", ["..."]),
    (
        "x" * MAX_ENTITY_CHARS,
        "x" * MAX_ENTITY_CHARS,
        "x" * MAX_ENTITY_CHARS,
        ["x" * MAX_ENTITY_CHARS],
    ),
    ("x" * (MAX_ENTITY_CHARS + 1), "", "", []),
    (
        "ﬁ" * (MAX_ENTITY_CHARS // 2),
        "fi" * (MAX_ENTITY_CHARS // 2),
        "fi" * (MAX_ENTITY_CHARS // 2),
        ["ﬁ" * (MAX_ENTITY_CHARS // 2)],
    ),
    ("ﬁ" * (MAX_ENTITY_CHARS // 2 + 1), "", "", []),
]


@pytest.mark.parametrize(("raw", "canonical", "entity_id", "aliases"), _TEXT_ONLY_CASES)
def test_text_only_normalization_preserves_text_and_structured_outputs(
    raw: Any, canonical: str, entity_id: str, aliases: list[str]
) -> None:
    entity = graph_quality.canonical_entity(raw)
    assert entity.text == canonical
    assert entity.entity_id == entity_id
    assert entity.aliases == aliases
    assert graph_quality.canonical_entity_text(raw) == entity.text


def test_text_only_normalization_constructs_no_discarded_entities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entity_type = graph_quality.CanonicalEntity
    allocations = 0

    def counted_entity(*args: Any, **kwargs: Any) -> Any:
        nonlocal allocations
        allocations += 1
        return entity_type(*args, **kwargs)

    monkeypatch.setattr(graph_quality, "CanonicalEntity", counted_entity)
    actual = [graph_quality.canonical_entity_text(raw) for raw, _, _, _ in _TEXT_ONLY_CASES]
    assert actual == [canonical for _, canonical, _, _ in _TEXT_ONLY_CASES]
    assert allocations == 0
