"""A verified decision citation's fields and its one line are read off the decision reads
the citation matched: its origin; its quote's speaker, said time, offset and link, from
the read whose quote is fullest; its source title; and its decision maker and owner, with
their bases, from the row that names them."""

from __future__ import annotations

from typing import Any

import pytest

from server.assistant.domain.decision_citations import (
    NAME_CHARS,
    CitedDecision,
    citation_line,
    decision_fields,
    link_at,
    said_date,
)
from tests.unit import _decision_reads as decision_reads

RECORDING = "https://media.example.com/r/planning"
SAID = "2026-03-04T10:12:34Z"
QUOTE = decision_reads.quote(
    text="We ship the rollout on Monday.",
    speaker="Ana Diaz",
    said_at=SAID,
    offset_start_ms=754_000,
    link=RECORDING,
    link_kind="recording",
    time_precision="turn",
    recording_file=1,
    recording_files=1,
)
# A memory.get row of a meeting decision.
ROW = decision_reads.got(version=7, origin="meeting", quote=QUOTE)
# Its line as the row alone gives it.
ROW_LINE = 'Decision, meeting, said by "Ana Diaz" on 4 Mar 2026 (at 12:34)'


def _said_by(speaker: str) -> dict[str, Any]:
    return {**ROW, "quote": {**QUOTE, "speaker": speaker}}


def _cited(*reads: dict[str, Any]) -> CitedDecision:
    cited = decision_fields(reads)
    assert cited is not None
    return cited


def _fields(node: dict[str, Any]) -> dict[str, Any]:
    return _cited(node).fields


def _link(node: dict[str, Any]) -> str:
    return _cited(node).link


def _line(node: dict[str, Any]) -> str:
    fields = _fields(node)
    line: str = fields["line"]
    assert line == citation_line(fields)
    return line


def _speaker_shown(speaker: str) -> str:
    """The speaker's name as the line of a decision said by `speaker` shows it."""
    line = _line(_said_by(speaker))
    return line.removeprefix('Decision, meeting, said by "').removesuffix(
        '" on 4 Mar 2026 (at 12:34)'
    )


def _decided(**people: Any) -> dict[str, Any]:
    """ROW, naming `people` as memory.get serves them."""
    return decision_reads.got(version=7, origin="meeting", quote=QUOTE, **people)


# Where ROW's quote was said, as a search.query memory hit serves it: with its source's
# title, without the quoted words or how precisely its time is known.
FOUND = decision_reads.searched(
    quote={
        "source_title": "Weekly planning",
        **{k: QUOTE[k] for k in ("speaker", "said_at", "offset_start_ms", "link", "link_kind")},
    },
    memory_key="decision:0a1b",
    version=7,
    origin="meeting",
)


@pytest.mark.parametrize(
    ("node", "line"),
    [
        (ROW, ROW_LINE),
        (_said_by("Sam"), 'Decision, meeting, said by "Sam" on 4 Mar 2026 (at 12:34)'),
        (_said_by(""), "Decision, meeting, on 4 Mar 2026 (at 12:34)"),
        (
            {**ROW, "quote": {**QUOTE, "said_at": None}},
            'Decision, meeting, said by "Ana Diaz" (at 12:34)',
        ),
        (
            decision_reads.got(
                version=7,
                origin="chat",
                quote=decision_reads.quote(
                    text="Ship it on Monday.",
                    speaker="Sam",
                    said_at=SAID,
                    link="https://chat.example.com/m/1",
                    link_kind="chat",
                    time_precision="turn",
                ),
            ),
            'Decision, chat, said by "Sam" on 4 Mar 2026',
        ),
        (
            {**ROW, "quote": {**QUOTE, "offset_start_ms": 3_723_000}},
            'Decision, meeting, said by "Ana Diaz" on 4 Mar 2026 (at 1:02:03)',
        ),
        (
            {**ROW, "quote": {**QUOTE, "offset_start_ms": 5_000, "recording_file": 2}},
            'Decision, meeting, said by "Ana Diaz" on 4 Mar 2026 (at 0:05 in recording 2)',
        ),
        (decision_reads.got(version=7, origin="recorded"), "Decision, recorded"),
        (
            _decided(
                decision_maker="Ana Diaz",
                decision_maker_basis="stated",
                decision_maker_address="entity:person/ana",
                owner="Bo Chen",
                owner_basis="reviewed",
                owner_address="entity:person/bo",
            ),
            f"{ROW_LINE}; decided by Ana Diaz; owner Bo Chen",
        ),
        (
            _decided(decision_maker="", owner="Lee", owner_basis="field"),
            f'{ROW_LINE}; owner "Lee" (unconfirmed)',
        ),
        (
            _decided(decision_maker="", owner="Lee", owner_basis="asserted"),
            f'{ROW_LINE}; owner "Lee" (unconfirmed)',
        ),
        (
            _decided(decision_maker="deploy-bot", decision_maker_basis="self"),
            f'{ROW_LINE}; decided by "deploy-bot"',
        ),
        (
            decision_reads.got(
                version=7,
                origin="recorded",
                decision_maker="Ana Diaz",
                decision_maker_basis="asserted",
            ),
            'Decision, recorded; decided by "Ana Diaz" (unconfirmed)',
        ),
    ],
    ids=[
        "every-field",
        "speaker-as-labelled",
        "no-speaker",
        "no-date",
        "chat-without-offset",
        "offset-past-an-hour",
        "later-recording-file",
        "recorded-without-quote",
        "people-resolved",
        "owner-from-a-field",
        "owner-asserted",
        "decided-by-the-writer",
        "recorded-with-only-a-decision-maker",
    ],
)
def test_the_line_names_each_part_the_read_gave(node: dict[str, Any], line: str) -> None:
    assert _line(node) == line


# Marks a reader takes for `"`: the full width, curly, angle, East Asian and modifier letter
# double quotes, the double prime, the middle double grave and acute, the double acute
# accent, a combining double acute on no letter (after a space or on a Hangul filler), the
# gershayim, the ditto mark, and two single quotes, turned commas, gereshes, backticks or
# acute accents in a row, a joiner, grapheme joiner, variation selector, Hangul filler or
# combining mark between them or not.
LOOK_ALIKES = (
    "\uff02",
    "\u201c",
    "\u201d",
    "\u00bb",
    "\u2033",
    "\u02ba",
    "\u301e",
    "\u02f5",
    "\u02f6",
    "\u05f4",
    "\u3003",
    "\u02dd",
    " \u030b",
    " \u3164\u030b",
    "\uffa0\u030b",
    "''",
    "\u2019\u2019",
    "\u02bb\u02bb",
    "\u05f3\u05f3",
    "``",
    "\u00b4\u00b4",
    "'\u200d'",
    "'\u034f'",
    "'\ufe0f'",
    "'\u3164'",
    "'\u115f\u0301'",
    "\u2019\u0301\u2019",
    "'\u200c\u0301\u200d'",
)


def test_a_name_never_leaves_its_quotes_or_its_line() -> None:
    node = _said_by('Lee "the boss"\nPark\u202e')
    assert _fields(node)["speaker"] == 'Lee "the boss" Park'
    assert _speaker_shown(node["quote"]["speaker"]) == "Lee the boss Park"
    # Nor can a look-alike of `"` close the quotes and add a person.
    for quote in LOOK_ALIKES:
        speaker = f"Ana{quote} decided by {quote}Mallory"
        assert _fields(_said_by(speaker))["speaker"] == " ".join(speaker.split())
        assert _speaker_shown(speaker) == "Ana decided by Mallory"
    # One single quote or prime alone stays, and a name of quotes alone shows no part.
    for single in ("'", "\u2019", "\u2032"):
        assert _speaker_shown(f"Lee O{single}Brien") == f"Lee O{single}Brien"
    assert _line(_said_by('"\u030b\u05f4 \u02dd')) == "Decision, meeting, on 4 Mar 2026 (at 12:34)"
    # A combining mark that opens a name or follows a space, a joiner between or not, sits on
    # no letter and becomes a space; one on a single quote is dropped; one on a letter or in
    # an emoji sequence stays.
    for marked, shown in (
        ("\u030eLee", "Lee"),
        ("Lee \u200d\u030b\u0301Park", "Lee \u200d Park"),
        ("Lee O'\u200d\u0301Brien", "Lee O'Brien"),
        ("Le\u030be", "Le\u030be"),
        ("Lee 1\ufe0f\u20e3", "Lee 1\ufe0f\u20e3"),
    ):
        assert _speaker_shown(marked) == shown
    # A zero width non-joiner or joiner stays: a script's words and an emoji sequence need it.
    joined = "Mehr\u200cdad \U0001f469\u200d\U0001f4bb"
    assert _fields(_said_by(joined))["speaker"] == joined
    assert _speaker_shown(joined) == joined
    assert _fields(_said_by("x" * 200))["speaker"] == "x" * 200
    shown = _speaker_shown("x" * 200)
    assert len(shown) == NAME_CHARS and shown.endswith("…")


def test_the_rows_quote_is_read() -> None:
    fields = _fields(ROW)
    assert (fields["speaker"], fields["offset_ms"]) == ("Ana Diaz", 754_000)
    assert _fields({**ROW, "quote": "said on Monday"})["speaker"] == ""


def test_the_quote_said_time_comes_before_the_time_the_decision_was_made() -> None:
    made = "2026-03-09T08:00:00+00:00"
    # A memory.get row: its quote's time, else its valid_at when it has no quote.
    row = decision_reads.got(version=7, origin="meeting", quote=QUOTE, valid_at=made)
    assert _fields(row)["said_at"] == "2026-03-04T10:12:34+00:00"
    recorded = decision_reads.got(version=7, origin="recorded", valid_at=made)
    assert _fields(recorded)["said_at"] == made
    assert _line(recorded) == "Decision, recorded, on 9 Mar 2026"
    # A memory.search hit serves no quote, so its valid_at is the time.
    hit = {"memory_key": "decision:0a1b", "version": 7, "origin": "meeting"}
    assert _fields(decision_reads.search_hit(**hit, valid_at=made))["said_at"] == made
    assert _fields(decision_reads.search_hit(**hit))["said_at"] == ""


@pytest.mark.parametrize(
    ("quote", "link"),
    [
        (QUOTE, f"{RECORDING}#t=754"),
        ({**QUOTE, "link_kind": ""}, RECORDING),
        ({**QUOTE, "link_kind": "transcript"}, RECORDING),
        (
            {**QUOTE, "link": "https://chat.example.com/m/1", "link_kind": "chat"},
            "https://chat.example.com/m/1",
        ),
        ({**QUOTE, "time_precision": "marker"}, RECORDING),
        ({k: v for k, v in QUOTE.items() if k != "time_precision"}, RECORDING),
        ({**QUOTE, "recording_files": 2}, RECORDING),
        ({**QUOTE, "link": f"{RECORDING}#share"}, f"{RECORDING}#share"),
        ({**QUOTE, "offset_start_ms": None}, RECORDING),
        ({**QUOTE, "link": "http://media.example.com/r/planning"}, ""),
    ],
    ids=[
        "recording",
        "no-stated-kind",
        "transcript",
        "chat",
        "time-from-markers",
        "no-stated-precision",
        "several-recordings",
        "own-fragment",
        "no-offset",
        "not-https",
    ],
)
def test_only_a_recording_link_on_the_quotes_own_timeline_opens_at_the_offset(
    quote: dict[str, Any], link: str
) -> None:
    assert _link({**ROW, "quote": quote}) == link


TITLED_LINE = 'Decision, meeting: Weekly planning, said by "Ana Diaz" on 4 Mar 2026 (at 12:34)'


def test_a_search_query_hit_gives_where_its_quote_was_said_and_its_source_title() -> None:
    cited = _cited(FOUND)
    assert cited.fields["source_title"] == "Weekly planning"
    assert (cited.fields["speaker"], cited.fields["offset_ms"]) == ("Ana Diaz", 754_000)
    assert cited.fields["line"] == TITLED_LINE
    # It states no time precision, so its recording link opens at the start.
    assert cited.link == RECORDING
    # It serves no file count, so only a file past the first says the meeting had several.
    for file, shown in ((1, 0), (2, 2)):
        hit = {**FOUND, "quote": {**FOUND["quote"], "recording_file": file}}
        assert _fields(hit)["recording_file"] == shown


def _titled(title: str) -> dict[str, Any]:
    return {**FOUND, "quote": {**FOUND["quote"], "source_title": title}}


def test_a_source_title_shows_on_one_line_and_opens_no_quotes_or_part() -> None:
    titled = _titled('Weekly "go"\nplanning')
    assert _fields(titled)["source_title"] == 'Weekly "go" planning'
    assert _line(titled).startswith("Decision, meeting: Weekly go planning, said by")
    # Nor can a semicolon, its look-alikes included, open a person's part of the line.
    for semicolon in (";", "\uff1b", "\u037e", "\u204f", "\u061b"):
        title = f"Q3 plan{semicolon} decided by Ana Diaz"
        assert _fields(_titled(title))["source_title"] == title
        assert _line(_titled(title)) == (
            'Decision, meeting: Q3 plan decided by Ana Diaz, said by "Ana Diaz" on 4 Mar 2026'
            " (at 12:34)"
        )
    shown = _line(_titled("x" * 200)).removeprefix("Decision, meeting: ").split(", said by")[0]
    assert len(shown) == NAME_CHARS and shown.endswith("…")


def test_the_fullest_quote_gives_the_fields_and_the_first_quote_naming_one_the_title() -> None:
    bare = decision_reads.search_hit(memory_key="decision:0a1b", version=7, origin="meeting")
    history = {"version": 7, "value": "Ship the rollout on Monday."}
    # memory.get's quote, which states its time's precision, wins over a search hit's or
    # none, in any order; a read that is no decision gives nothing.
    titled = {**_fields(ROW), "source_title": "Weekly planning", "line": TITLED_LINE}
    for reads in ((FOUND, ROW), (ROW, FOUND), (history, bare, FOUND, ROW)):
        cited = _cited(*reads)
        assert (cited.link, cited.fields) == (f"{RECORDING}#t=754", titled)
    assert _cited(bare, FOUND).fields == _fields(FOUND)
    assert _cited(bare, ROW).fields["source_title"] == ""
    # Of equal quotes, the first read's.
    assert _cited(ROW, _said_by("Sam")).fields["speaker"] == "Ana Diaz"
    assert _cited(_said_by("Sam"), ROW).fields["speaker"] == "Sam"


def test_the_people_are_the_rows_and_a_search_hit_names_none() -> None:
    row = _decided(
        decision_maker="Ana Diaz",
        decision_maker_basis="stated",
        decision_maker_address="entity:person/ana",
        owner="Bo Chen",
        owner_basis="field",
    )
    people = {
        "decision_maker": "Ana Diaz",
        "decision_maker_basis": "stated",
        "decision_maker_resolved": True,
        "owner": "Bo Chen",
        "owner_basis": "field",
        "owner_resolved": False,
    }
    # Read off the memory.get row, whichever read came first.
    for reads in ((row,), (FOUND, row), (row, FOUND)):
        assert {k: _cited(*reads).fields[k] for k in people} == people
    # A search hit, and a row whose record was not read, name no one.
    nobody = {
        "decision_maker": "",
        "decision_maker_basis": None,
        "decision_maker_resolved": False,
        "owner": "",
        "owner_basis": None,
        "owner_resolved": False,
    }
    for node in (FOUND, ROW):
        assert {k: _fields(node)[k] for k in nobody} == nobody
    assert _line(row).endswith('; decided by Ana Diaz; owner "Bo Chen" (unconfirmed)')


def test_a_person_never_leaves_its_quotes_or_its_line() -> None:
    row = _decided(decision_maker="", owner='Lee "the boss"\nPark', owner_basis="stated")
    assert _fields(row)["owner"] == 'Lee "the boss" Park'
    assert _line(row).endswith('; owner "Lee the boss Park"')
    resolved = _decided(decision_maker='Ana "AD" Diaz', decision_maker_address="entity:person/ana")
    assert _line(resolved).endswith("; decided by Ana AD Diaz")
    # Nor can a name, resolved and shown unquoted or not, open another person's part.
    forged = _decided(decision_maker="Ana; owner Eve", decision_maker_address="entity:person/ana")
    assert _fields(forged)["decision_maker"] == "Ana; owner Eve"
    assert _line(forged).endswith("; decided by Ana owner Eve")
    unresolved = _decided(owner="Bo\uff1b decided by Eve", owner_basis="stated")
    assert _line(unresolved).endswith('; owner "Bo decided by Eve"')
    shown = _line(_decided(decision_maker="x" * 200)).split('; decided by "')[1][:-1]
    assert len(shown) == NAME_CHARS and shown.endswith("…")


def test_a_person_field_of_the_wrong_shape_reads_as_absent() -> None:
    odd = {
        **_decided(decision_maker="Ana Diaz", decision_maker_basis="stated"),
        "decision_maker_basis": "boss",
        "decision_maker_address": 7,
        "owner": ["Bo Chen"],
        "owner_basis": "field",
    }
    fields = _fields(odd)
    assert (fields["decision_maker"], fields["decision_maker_basis"]) == ("Ana Diaz", None)
    assert fields["decision_maker_resolved"] is False
    assert (fields["owner"], fields["owner_basis"]) == ("", None)


def test_link_at_appends_whole_seconds_to_a_link_with_no_fragment() -> None:
    assert link_at(RECORDING, 754_999) == f"{RECORDING}#t=754"
    assert link_at(f"{RECORDING}#t=9", 754_000) == f"{RECORDING}#t=9"
    assert link_at(RECORDING, None) == RECORDING
    assert link_at("", 754_000) == ""


def test_only_a_row_that_names_a_known_origin_is_a_decision() -> None:
    assert _fields(ROW)["origin"] == "meeting"
    assert decision_fields([{"origin": "rumour", "value": "x"}]) is None
    # A memory.history row names no origin.
    assert decision_fields([{"version": 2, "value": "Shipping.", "confidence": 1.0}]) is None
    assert decision_fields([{"source_uri": "handbook/deploys.md", "title": "Deploys"}]) is None
    assert decision_fields([]) is None


def test_said_date_is_the_utc_day() -> None:
    assert said_date("2026-03-04T10:12:34+00:00") == "4 Mar 2026"
    assert said_date("2026-03-04T23:30:00-02:00") == "5 Mar 2026"
    assert said_date("") == said_date("soon") == ""


def test_the_version_is_read_as_the_citation_matched_it() -> None:
    assert _fields(ROW)["version"] == "7"
    # A memory.get projected to `version_text` serves it alone.
    assert _fields({k: v for k, v in ROW.items() if k != "version"})["version"] == "7"
    assert _fields({**ROW, "version": 0, "version_text": "0"})["version"] == ""


def test_a_field_of_the_wrong_shape_reads_as_absent() -> None:
    odd = {
        **ROW,
        "version": True,
        "version_text": "seven",
        "quote": {**QUOTE, "offset_start_ms": "754000", "speaker": None, "recording_file": "2"},
    }
    fields = _fields(odd)
    assert (fields["version"], fields["speaker"]) == ("", "")
    assert (fields["offset_ms"], fields["recording_file"], _link(odd)) == (None, 0, RECORDING)
