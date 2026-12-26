"""Table contract 1 over the scripted ClickHouse: the refusals of a profile that breaks
it, the access mode a profile and its assignment must agree on, each row's access list
and its age, the end count of a snapshot listing, each mode's deletions, and a row's own
body format and descriptive columns. No test sends a request."""

from __future__ import annotations

import dataclasses
import json
import logging
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from loom_source_worker._syntax import ProfileRefused
from loom_source_worker.readers import table as table_reader
from loom_source_worker.readers.html_text import Converted
from loom_source_worker.readers.table import TableSource
from loom_source_worker.readers.table_contract import ACCESS_COLUMNS, access_of, iso_time
from loom_source_worker.readers.table_kit import KitResult
from loom_source_worker.service_backend import Profile, ServiceBackend, parse_profile
from loom_source_worker.sync_types import ReaderError, SyncAccess
from object_fakes import credential, objects_block
from table_fakes import BINDING, START_MS, Row, Table, document, object_profile, profile, secret
from test_table_reader import (
    _Held,
    _ids,
    _object_row,
    _pages,
    _refused,
    _rows,
    _soon,
    _store,
    _turn,
)

# The seconds since 1970 a reader's clock reads: an hour after the first row's time.
NOW_S = START_MS // 1000 + 3600
NOW_MS = NOW_S * 1000
# A mirrored assignment of the scripted source, which trusts a list for an hour.
MIRRORED = dataclasses.replace(BINDING, access="mirrored", permission_lag_bound_s=3600)


@pytest.fixture
def password(tmp_path: Path) -> Path:
    return secret(tmp_path / "password", "first-password")


def _per_document(password: Path, *optional: str, **keys: Any) -> Profile:
    """A per-document profile that sends a list read up to an hour before."""
    keys = {"access": "per_document", "permission_lag_s": 3600, **keys}
    return profile(password, *ACCESS_COLUMNS, *optional, **keys)


def _refusal(document: dict[str, Any]) -> ProfileRefused:
    with pytest.raises(ProfileRefused) as refused:
        TableSource(parse_profile(json.dumps(document).encode()))
    return refused.value


def _without(document: dict[str, Any], key: str) -> dict[str, Any]:
    return {name: value for name, value in document.items() if name != key}


def test_a_profile_that_breaks_the_contract_is_refused_by_its_rule(password: Path) -> None:
    """Fails when a profile that declares no contract, no access mode or no deletion
    mode, names both modes or the reserved one, names other than one namespace, deletes
    by a column it does not map, declares an access mode its access columns or lag
    contradict, or sets a key its access mode does not read loads, or is refused by
    another rule than the one it breaks."""
    plain = document(password)
    acl = document(password, *ACCESS_COLUMNS, access="per_document", permission_lag_s=3600)
    broken = [
        (_without(plain, "contract"), "contract_missing"),
        (_without(plain, "access"), "access_mode_missing"),
        (_without(plain, "deletion_mode"), "deletion_mode_missing"),
        ({**plain, "deletion_mode": ["column", "snapshot"]}, "deletion_mode_both"),
        ({**plain, "deletion_mode": "column,snapshot"}, "deletion_mode_both"),
        ({**plain, "deletion_mode": "feed"}, "deletion_mode_reserved"),
        ({**plain, "namespaces": ["team", "other"]}, "namespaces_not_one"),
        ({**plain, "namespaces": []}, "namespaces_not_one"),
        ({**plain, "deletion_mode": "column"}, "deleted_column_missing"),
        (_without(acl, "permission_lag_s"), "permission_lag_missing"),
        ({**acl, "columns": _without(acl["columns"], "acl_groups")}, "acl_columns_missing"),
        (document(password, "acl_emails"), "acl_columns_present"),
        (document(password, *ACCESS_COLUMNS), "acl_columns_present"),
        ({**acl, "acl_columns": "ignore"}, "acl_columns_ignored"),
        ({**plain, "permission_lag_s": 3600}, "permission_lag_present"),
    ]
    for wrong, code in broken:
        refused = _refusal(wrong)
        assert refused.code == code, wrong
        # The text names keys, never a value the profile holds.
        assert "documents" not in str(refused) and "item_id" not in str(refused)
    # A value outside a key's type is refused as any other profile's is.
    for wrong in (
        {**plain, "contract": 2},
        {**plain, "access": "mirrored"},
        {**acl, "permission_lag_s": 59},
        {**acl, "permission_lag_s": 604_801},
        {**plain, "acl_columns": "skip"},
    ):
        with pytest.raises(ValueError) as error:
            TableSource(parse_profile(json.dumps(wrong).encode()))
        assert not isinstance(error.value, ProfileRefused), wrong
    # Each mode as declared, and access columns a namespace table says it reads none of.
    TableSource(parse_profile(json.dumps(document(password, "deleted")).encode()))
    column = document(password, "deleted", deletion_mode="column")
    TableSource(parse_profile(json.dumps(column).encode()))
    TableSource(parse_profile(json.dumps({**acl, "deletion_mode": "snapshot"}).encode()))
    ignored = document(password, *ACCESS_COLUMNS, acl_columns="ignore")
    TableSource(parse_profile(json.dumps(ignored).encode()))


def test_a_refusal_at_start_names_the_profile_file(tmp_path: Path, password: Path) -> None:
    """Fails when a backend built of a profile read from a directory refuses it without
    naming its file, or names another key than the rule's."""
    held = profile(password, deletion_mode="feed")
    named = dataclasses.replace(held, name="wiki.json")
    with pytest.raises(ProfileRefused) as refused:
        ServiceBackend([named])
    assert (refused.value.code, str(refused.value), refused.value.where) == (
        "deletion_mode_reserved",
        "wiki.json: deletion_mode feed is reserved",
        "$.deletion_mode",
    )
    with pytest.raises(ProfileRefused) as refused:
        ServiceBackend([held])
    assert str(refused.value) == "deletion_mode feed is reserved"


async def test_access_columns_a_namespace_table_ignores_are_never_read(password: Path) -> None:
    """Fails when a namespace profile that maps access columns under `acl_columns:
    ignore` reads one of them, or a put of its source carries a list."""
    rows = _rows(2, acl_emails=["pat@example.com"], acl_checked_at=START_MS)
    table, loom = Table(rows), _Held()
    report = await _turn(loom, table, profile(password, *ACCESS_COLUMNS, acl_columns="ignore"))
    assert (report.error, report.counts["uploaded"]) == ("", 2)
    for _, statement, _ in table.sent:
        assert "acl_" not in statement
    assert all("access" not in put for put in loom.sent("put"))


async def test_a_profile_serves_only_an_assignment_of_its_access_mode(
    password: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails when a per-document profile serves a namespace assignment, a namespace
    profile a mirrored one, or a per-document profile an assignment that trusts a list
    longer than the profile's lag, when a request is sent before the refusal, or when
    the refusal is not logged with both sides."""
    table = Table(_rows(1))
    acl = table.source(_per_document(password))
    plain = table.source(profile(password))
    refused = [
        (acl, BINDING, "profile=per_document assigned=namespace"),
        (plain, MIRRORED, "profile=namespace assigned=mirrored"),
        (acl, dataclasses.replace(MIRRORED, permission_lag_bound_s=7200), "bound=7200 lag=3600"),
        (acl, dataclasses.replace(MIRRORED, namespace="other"), ""),
    ]
    for source, binding, logged in refused:
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="loom_source_worker.readers.table"):
            with pytest.raises(ReaderError) as error:
                source.reader(binding)
        assert error.value.code == "tool_not_allowed"
        assert logged in caplog.text
    assert table.requests == []
    acl.reader(MIRRORED)
    acl.reader(dataclasses.replace(MIRRORED, permission_lag_bound_s=1800))
    # A server that names no bound leaves the profile's lag.
    acl.reader(dataclasses.replace(MIRRORED, permission_lag_bound_s=0))


def _acl_row(name: str, checked_at: int | None, **keys: Any) -> Row:
    return Row(name, START_MS, body=f"Text of {name}.", acl_checked_at=checked_at, **keys)


async def test_each_row_sends_its_own_list_while_it_is_fresh(password: Path) -> None:
    """Fails when a row whose list was never read, cannot be read or is older than the
    lag is sent, or a fresh row is sent without its list as read, entries trimmed and
    blanks left out."""
    fresh = NOW_MS - 600_000
    rows = [
        _acl_row(
            "listed",
            fresh,
            acl_emails=[" pat@example.com ", ""],
            acl_groups=["writers"],
            acl_domains=["example.com"],
        ),
        _acl_row("open", fresh, acl_anyone=1),
        _acl_row("never", None, acl_emails=["pat@example.com"]),
        _acl_row("stale", NOW_MS - 3_600_001, acl_emails=["pat@example.com"]),
        _acl_row("edge", NOW_MS - 3_600_000, acl_emails=["pat@example.com"]),
        _acl_row("nobody", fresh),
        _acl_row("unknown", fresh, acl_anyone=None),
        _acl_row("no-list", fresh, acl_emails=None),
        _acl_row("wrong", fresh, acl_groups=[1]),
    ]
    reader = Table(rows).reader(_per_document(password), MIRRORED, wall=lambda: NOW_S)

    async def read(name: str) -> SyncAccess | str:
        try:
            return (await reader.fetch(name, deadline=_soon())).access or ""
        except Exception as e:  # noqa: BLE001 — the test reads each refusal's code
            return str(getattr(e, "code", e))

    checked = "2026-01-05T00:50:00+00:00"
    assert await read("listed") == SyncAccess(
        ("pat@example.com",), ("writers",), ("example.com",), False, checked
    )
    assert await read("open") == SyncAccess(anyone=True, checked_at=checked)
    # Empty lists admit nobody: sent, so the copy loses the readers it had.
    assert await read("nobody") == SyncAccess(checked_at=checked)
    assert await read("edge") == SyncAccess(
        ("pat@example.com",), checked_at="2026-01-05T00:00:00+00:00"
    )
    for name in ("never", "unknown", "no-list", "wrong"):
        assert await read(name) == "access_missing", name
    assert await read("stale") == "acl_stale"


async def test_a_shorter_bound_than_the_lag_ages_a_list_sooner(password: Path) -> None:
    """Fails when a list is measured against the profile's lag where the assignment
    trusts one for less."""
    rows = [_acl_row("half-hour", NOW_MS - 1_900_000, acl_emails=["pat@example.com"])]
    table = Table(rows)
    tight = dataclasses.replace(MIRRORED, permission_lag_bound_s=1800)
    reader = table.reader(_per_document(password), tight, wall=lambda: NOW_S)
    assert await _refused(reader.fetch("half-hour", deadline=_soon())) == "acl_stale"
    reader = table.reader(_per_document(password), MIRRORED, wall=lambda: NOW_S)
    assert (await reader.fetch("half-hour", deadline=_soon())).access is not None


def test_a_list_is_read_by_its_own_rules() -> None:
    """Fails when the age rule or a column's type rule differs from the contract's: a
    list read later than now, as a clock a little behind the table's reads one, is
    fresh."""
    row: dict[str, Any] = {
        "acl_at": str(NOW_MS + 5_000),
        "acl_emails": [],
        "acl_groups": [],
        "acl_domains": ["\ud800"],
        "acl_anyone": 0,
    }
    assert access_of(row, now_ms=NOW_MS, lag_s=60) == "access_missing"
    row["acl_domains"] = []
    assert isinstance(access_of(row, now_ms=NOW_MS, lag_s=60), SyncAccess)
    for at in ("", "soon", "-1", None):
        assert access_of({**row, "acl_at": at}, now_ms=NOW_MS, lag_s=60) == "access_missing"


async def test_a_list_read_again_changes_the_listed_revision(password: Path) -> None:
    """Fails when a row whose list alone was read again lists the revision its copy
    holds, which would leave the copy with the older list, or a namespace row's revision
    depends on an access column."""
    rows = [_acl_row("row-1", START_MS, acl_emails=["pat@example.com"])]
    table = Table(rows)
    reader = table.reader(_per_document(password), MIRRORED, wall=lambda: NOW_S)
    (before,) = (item.revision for page in await _pages(reader) for item in page.items)
    rows[0].acl_checked_at = START_MS + 60_000
    (after,) = (item.revision for page in await _pages(reader) for item in page.items)
    assert before != after
    fetched = await reader.fetch("row-1", deadline=_soon())
    assert fetched.revision == after

    # A revision that is no UTF-8 is listed as none, and the fetch refuses the row.
    rows[0].revision = "\ud800"
    held = _per_document(password, "revision")
    reader = table.reader(held, MIRRORED, wall=lambda: NOW_S)
    assert [item.revision for page in await _pages(reader) for item in page.items] == [""]
    assert await _refused(reader.fetch("row-1", deadline=_soon())) == "protocol"

    plain = Table([_acl_row("row-1", START_MS)])
    held = profile(password, *ACCESS_COLUMNS, acl_columns="ignore")
    (first,) = (item.revision for page in await _pages(plain.reader(held)) for item in page.items)
    plain.rows[0].acl_checked_at = START_MS + 60_000
    (second,) = (item.revision for page in await _pages(plain.reader(held)) for item in page.items)
    assert first == second


class _Mirrored(_Held):
    """`_Held` whose source is mirrored, trusted for an hour, on a server that stores
    access lists and dates and answers when each copy's list was read."""

    def __init__(self) -> None:
        super().__init__()
        self.checked: dict[str, str] = {}
        self.features = ["access_lists", "put_dates"]

    async def claim(self, readers: list[str], digests: list[str]) -> dict[str, Any]:
        answer = await super().claim(readers, digests)
        answer["source"].update(access="mirrored", permission_lag_bound_s=3600)
        return answer

    async def stored(self, arguments: dict[str, Any]) -> dict[str, Any]:
        answer = await super().stored(arguments)
        for item in answer["items"]:
            item["access_checked_at"] = self.checked.get(item["document_id"], "")
        return answer

    async def put(
        self, arguments: dict[str, Any], *, timeout_s: float | None = None
    ) -> dict[str, Any]:
        self.checked[arguments["document_id"]] = arguments["access"]["checked_at"]
        return await super().put(arguments, timeout_s=timeout_s)


async def test_a_mirrored_turn_sends_each_fresh_list_and_counts_the_rest(password: Path) -> None:
    """Fails when a mirrored turn sends a row without a usable list, does not count it by
    its reason, ends on it, or sends a fresh row without the list it carries."""
    now = int(time.time() * 1000)
    rows = [
        _acl_row("emails", now - 60_000, acl_emails=["pat@example.com"]),
        _acl_row("groups", now - 60_000, acl_groups=["writers"]),
        _acl_row("never", None, acl_emails=["pat@example.com"]),
        _acl_row("stale", now - 7_200_000, acl_emails=["pat@example.com"]),
    ]
    for n, row in enumerate(rows):
        row.at = START_MS + n
    loom = _Mirrored()
    report = await _turn(loom, Table(rows), _per_document(password))
    assert (report.error, report.outcome) == ("", "done")
    counts = report.counts
    assert (counts["uploaded"], counts["access_missing"], counts["acl_stale"]) == (2, 1, 1)
    assert counts["failed"] == 0
    sent = {put["document_id"]: put["access"] for put in loom.sent("put")}
    assert sent["emails"]["emails"] == ["pat@example.com"] and sent["emails"]["groups"] == []
    assert sent["groups"]["groups"] == ["writers"] and sent["groups"]["emails"] == []
    assert loom.sent("commit")[-1]["counts"]["acl_stale"] == 1


async def test_a_mirrored_manifest_puts_each_fresh_list_and_reads_no_other_object(
    password: Path, tmp_path: Path
) -> None:
    """Fails when an object row of a mirrored source is put without the list it carries,
    or a row whose list is stale or was never read is put, or its object read from the
    store."""
    now = int(time.time() * 1000)
    emails = ["pat@example.com"]
    rows = [
        _object_row(name, START_MS + n, f"calls/{name}.mp3", name.encode(), **acl)
        for n, (name, acl) in enumerate(
            [
                ("fresh", {"acl_emails": emails, "acl_checked_at": now - 60_000}),
                ("never", {"acl_emails": emails, "acl_checked_at": None}),
                ("stale", {"acl_emails": emails, "acl_checked_at": now - 7_200_000}),
            ]
        )
    ]
    store = _store(*((f"calls/{row.id}.mp3", row.id.encode()) for row in rows))
    loom = _Mirrored()
    loom.features = ["access_lists", "put_dates", "originals"]
    block = objects_block(credential(tmp_path / "objects.json"))
    keys = {"access": "per_document", "permission_lag_s": 3600}
    held = object_profile(password, block, *ACCESS_COLUMNS, **keys)

    report = await _turn(loom, Table(rows), held, http=True, store=store)

    counts = report.counts
    assert (report.error, counts["uploaded"], counts["failed"]) == ("", 1, 0)
    assert (counts["access_missing"], counts["acl_stale"]) == (1, 1)
    probe, put = loom.sent("put")
    assert probe["document_id"] == put["document_id"] == "fresh"
    assert probe["access"] == put["access"] and put["access"]["emails"] == emails
    assert loom.uploaded == [b"fresh"]
    assert [request.url.raw_path for request in store.requests] == [
        b"/team-recordings/calls/fresh.mp3"
    ]


async def test_a_copy_at_the_listed_revision_holds_the_newest_list(password: Path) -> None:
    """Fails when a mirrored turn reads a row again for the list its copy already holds,
    once that list is past half the bound, or does not send a row whose list alone was
    read again."""
    # Read 40 minutes ago: past half the hour the source trusts a list for.
    now = int(time.time() * 1000)
    rows = [_acl_row(f"row-{n}", now - 2_400_000, acl_emails=["pat@example.com"]) for n in (1, 2)]
    rows[1].at = START_MS + 1
    loom, table, held = _Mirrored(), Table(rows), _per_document(password)
    assert (await _turn(loom, table, held)).counts["uploaded"] == 2
    table.sent.clear()
    counts = (await _turn(loom, table, held)).counts
    assert (counts["unchanged"], counts["uploaded"]) == (2, 0)
    assert not table.of("body") and len(loom.sent("put")) == 2
    rows[0].acl_checked_at = now
    table.sent.clear()
    counts = (await _turn(loom, table, held)).counts
    assert (counts["unchanged"], counts["uploaded"], len(table.of("body"))) == (1, 1, 1)
    assert loom.sent("put")[-1]["document_id"] == "row-1"
    assert loom.checked["row-1"] == iso_time(now)


async def _listed(reader: Any, *, between: Any = None) -> list[Any]:
    """Every page of a full listing; `between` runs after the first."""
    pages = []
    async for page in reader.list_since(None, full=True, deadline=_soon()):
        pages.append(page)
        if between is not None and len(pages) == 1:
            between()
    return pages


async def test_a_snapshot_listing_is_complete_only_while_its_count_holds(
    password: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails when a snapshot listing reads the count other than with its walk's first
    page and once after its last page, reports a listing complete while a row was added
    or removed as it was read, or does not log the counts of one that changed."""
    table = Table(_rows(5, apart_ms=100_000))
    pages = await _listed(table.reader(profile(password, page_rows=1)))
    assert pages[-1].complete and len(_ids(pages)) == 5
    # Every page carries the count its first page read: the listing's estimate.
    assert {page.total_estimate for page in pages} == {5}
    # The walk, then the listing by change after its first row.
    assert table.kinds() == ["readonly", *["walk"] * 6, "listing", "count"]
    listings = [statement for kind, statement, _ in table.sent if kind in ("walk", "listing")]
    assert ") AS total FROM" in listings[0]
    assert all(" AS total" not in statement for statement in listings[1:])

    def add() -> None:
        table.rows.append(Row("row-9", START_MS + 9000))

    def drop() -> None:
        del table.rows[0]

    for change, counted in ((add, "total=5 ended=6 seen=6"), (drop, "total=5 ended=4 seen=4")):
        table.rows = _rows(5)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="loom_source_worker.readers.table"):
            pages = await _listed(table.reader(profile(password, page_rows=2)), between=change)
        assert not pages[-1].complete
        assert (
            f"table snapshot changed during its listing: source='team/wiki' {counted}"
            in caplog.text
        )

    # A row added above the walk's first and another dropped below its cursor leave the
    # counts as they were: the listing named the table as it ended.
    table.rows = _rows(5)

    def swap() -> None:
        table.rows[0] = Row("row-8", START_MS + 8000)

    pages = await _listed(table.reader(profile(password, page_rows=2)), between=swap)
    assert pages[-1].complete and _ids(pages)[-1] == "row-8"


@pytest.mark.parametrize(
    ("answer", "changed"),
    [
        (httpx.Response(200, json={"meta": [], "data": [{"total": "x"}], "rows": 1}), False),
        (httpx.Response(200, json={"meta": [], "data": [], "rows": 0}), False),
        (httpx.Response(500, content=b"TIMEOUT_EXCEEDED"), False),
        (httpx.Response(200, json={"meta": [], "data": [{"total": "4"}], "rows": 1}), True),
    ],
)
async def test_an_end_count_that_cannot_be_read_or_differs_leaves_the_listing_partial(
    password: Path, answer: httpx.Response, changed: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails when an end count that is no number, is missing, fails or differs from the
    first reports the listing complete, when one that fails takes the listing's last page
    with it, or when one that was not read is logged as a table that changed or logged
    more than once."""
    table = Table(_rows(5))
    table.instead[("count", 1)] = answer
    with caplog.at_level(logging.WARNING, logger="loom_source_worker.readers.table"):
        pages = await _listed(table.reader(profile(password)))
    assert not pages[-1].complete and len(_ids(pages)) == 5
    assert ("table snapshot changed during its listing" in caplog.text) is changed
    assert caplog.text.count("table row count unread") == (0 if changed else 1)


async def test_a_first_page_that_names_no_count_sends_no_end_count(
    password: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a snapshot listing whose first page named no count reports the listing
    complete, sends an end count whose answer could change nothing, or logs the count it
    did not read more than once."""
    table = Table(_rows(5))
    monkeypatch.setattr(table, "_count", lambda statement, values: [{"total": "x"}])
    with caplog.at_level(logging.WARNING, logger="loom_source_worker.readers.table"):
        pages = await _listed(table.reader(profile(password)))
    assert not pages[-1].complete and len(_ids(pages)) == 5
    assert "count" not in table.kinds()
    assert caplog.text.count("table row count unread") == 1


async def test_rows_listed_twice_or_a_resumed_listing_are_never_complete(password: Path) -> None:
    """Fails when a full listing of a table that holds a key twice starts, when a
    snapshot listing that skipped a second row of one key, or one that went on from an
    earlier call's checkpoint, reports itself complete, or when a resumed listing reads
    a count or checks the ids again."""
    table = Table([*_rows(3), Row("row-2", START_MS + 2000)])
    reader = table.reader(profile(password))
    assert await _refused(_listed(reader)) == "protocol"
    assert table.kinds() == ["readonly"]
    assert reader.kit == KitResult(False, "unique_id", "1 of 4 current rows repeats an id")
    # A row written twice after the check is skipped, and the listing is not complete.
    table = Table([*_rows(3), Row("row-2", START_MS + 2000)])
    passed = {"meta": [], "data": [{"n": "3", "u": "3"}], "rows": 1}
    table.instead[("unique", 1)] = httpx.Response(200, json=passed)
    pages = await _listed(table.reader(profile(password)))
    assert _ids(pages) == ["row-3", "row-2", "row-1"] and not pages[-1].complete

    table = Table(_rows(3))
    reader = table.reader(profile(password, page_rows=1), pages_per_call=1)
    (first,) = await _pages(reader)
    assert not first.complete and len(table.of("unique")) == 1
    del table.sent[:]
    pages = await _pages(reader, first.checkpoint)
    assert "count" not in table.kinds() and not any(page.complete for page in pages)
    # A full call that goes on with an open walk runs no id check.
    assert not table.of("unique")


async def test_rows_no_listing_names_may_share_an_id_or_run_ahead_of_the_clock(
    password: Path,
) -> None:
    """Fails when two rows with an empty id, or two sharing an id past the bound, which no
    listing names, refuse the table at its turn's checks, whether they share an id or
    run an hour ahead of the table server's clock, or keep its snapshot listing from
    being complete."""
    long, ahead = "x" * (table_reader.MAX_ID_BYTES + 1), START_MS + 3_600_000
    unnamed = [Row("", START_MS + 10_000), Row("", ahead)]
    unnamed += [Row(long, START_MS + 12_000), Row(long, ahead)]
    table = Table([*_rows(3), *unnamed])
    reader = table.reader(profile(password))
    pages = await _listed(reader)
    assert _ids(pages) == ["row-3", "row-2", "row-1"] and pages[-1].complete
    assert reader.kit == KitResult(True)
    bound = str(table_reader.MAX_ID_BYTES)
    assert table.of("clock") == [{"skew": "300", "id_bytes": bound}]
    assert table.of("unique") == [{"id_bytes": bound}]


async def test_a_column_listing_from_the_start_estimates_the_rows_it_names(password: Path) -> None:
    """Fails when a column table's listing from its start sends no estimate, counts other
    than every row of the scope, a removed one too, reads the count other than on its own
    before its first page, fails or stops for a count its ClickHouse does not answer, or
    when a listing that goes on from a checkpoint sends one."""
    rows = _rows(5)
    rows[2].deleted = 1  # named by the listing as removed, so counted
    table = Table(rows)
    column = profile(password, "deleted", deletion_mode="column", page_rows=2)
    pages = await _listed(table.reader(column))
    assert {page.total_estimate for page in pages} == {5} and pages[-1].complete
    assert table.kinds() == ["readonly", "count", *["walk"] * 3, "listing"]
    counted = [kind for kind, _, _ in table.sent].index("count")
    assert all(" AS total" not in statement for _, statement, _ in table.sent[counted + 1 :])

    # A count past the statement's limit: the listing goes on, with no estimate.
    del table.sent[:]
    table.instead[("count", 1)] = httpx.Response(500, content=b"TIMEOUT_EXCEEDED")
    pages = await _listed(table.reader(column))
    assert {page.total_estimate for page in pages} == {None} and pages[-1].complete
    assert table.kinds() == ["readonly", "count", *["walk"] * 3, "listing"]

    one_row = profile(password, "deleted", deletion_mode="column", page_rows=1)
    reader = table.reader(one_row, pages_per_call=1)
    (first,) = await _pages(reader)
    assert first.total_estimate == 5
    del table.sent[:]
    pages = await _pages(reader, first.checkpoint)
    assert pages and all(page.total_estimate is None for page in pages)
    assert "count" not in table.kinds()


async def test_a_column_table_retires_only_the_rows_it_marks(password: Path) -> None:
    """Fails when a column table reads an end count, retires the copy of a row it no longer
    holds, sends an absence observation, keeps the copy of a row it marks deleted, says
    its listing judged every copy while one it did not name is left, or not once none
    is, or does not say on each turn's last commit that its absence retires nothing, so
    a retirement held from before clears; a snapshot table retires the copy of a row it
    no longer holds and says no such thing."""
    rows = _rows(3)
    table, loom = Table(rows), _Held()
    held = profile(password, "deleted", deletion_mode="column")
    loom.copies = {"row-1": "r", "row-2": "r", "row-3": "r", "row-7": "r"}
    report = await _turn(loom, table, held)
    assert (report.error, report.listing, report.counts["absent"]) == ("", "complete", 0)
    assert loom.retired == [] and "row-7" in loom.copies
    # Only the estimate's count, before the first page: none after the last.
    kinds = [kind for kind in table.kinds() if kind in ("count", "listing")]
    assert kinds.count("count") == 1 and kinds[0] == "count"
    commits = loom.sent("commit")
    assert all(seen["kind"] != "absent" for c in commits for seen in c["observations"])
    assert not commits[-1].get("absence_checked")
    assert commits[-1]["absence_retires"] is False
    assert all("absence_retires" not in commit for commit in commits[:-1])

    rows[1].deleted, rows[1].at = 1, START_MS + 10_000
    report = await _turn(loom, table, held)
    assert (loom.retired, report.retired) == (["row-2"], 1)
    assert not loom.sent("commit")[-1].get("absence_checked")

    # The dropped row written again marked deleted retires its copy, and the listing
    # then named every copy the source holds.
    table.rows.append(Row("row-7", START_MS + 20_000, deleted=1))
    await _turn(loom, table, held)
    assert loom.retired == ["row-2", "row-7"]
    assert loom.sent("commit")[-1]["absence_checked"] is True
    assert loom.sent("commit")[-1]["absence_retires"] is False

    loom.copies["row-8"] = "r"
    report = await _turn(loom, table, profile(password, "deleted"))
    assert (report.counts["absent"], loom.retired) == (1, ["row-2", "row-7", "row-8"])
    assert "absence_retires" not in loom.sent("commit")[-1]


async def test_a_row_names_its_own_body_format(
    password: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when an HTML row is sent as HTML or its commit does not count what its
    conversion left out, a row's format is not the media type it is sent with, a row
    without one is not sent in the profile's, a row of a format the contract does not
    name is sent or ends the turn, or such rows are logged more than once a turn or with
    their format."""
    plan = "<h1>Plan</h1><p>Ship <b>it</b>.</p><img src='/plan.png'>"
    rows = [
        Row("html", START_MS + 1, body=plan, body_format="html"),
        Row("md", START_MS + 2, body="# Plan", body_format="markdown"),
        Row("text", START_MS + 3, body="Plan.", body_format="text"),
        Row("default", START_MS + 4, body="# Plan"),
        Row("odd-1", START_MS + 5, body="{}", body_format="transcript_json"),
        Row("odd-2", START_MS + 6, body="{}", body_format="pdf"),
    ]
    table, loom = Table(rows), _Held()
    held = profile(password, "body_format", body_format="markdown")
    with caplog.at_level(logging.WARNING, logger="loom_source_worker.readers.table"):
        report = await _turn(loom, table, held)
    assert (report.error, report.counts["uploaded"], report.counts["failed"]) == ("", 4, 2)
    puts = {put["document_id"]: (put["payload"], put["mime_type"]) for put in loom.sent("put")}
    assert puts == {
        "html": ("# Plan\n\nShip it.", "text/markdown"),
        "md": ("# Plan", "text/markdown"),
        "text": ("Plan.", "text/plain"),
        "default": ("# Plan", "text/markdown"),
    }
    assert loom.sent("commit")[-1]["dropped_elements"] == {"img": 1}
    logged = [r.getMessage() for r in caplog.records if "unknown body format" in r.getMessage()]
    # The newest of the two, which the walk lists first.
    assert logged == ["table source row names an unknown body format: source='team/wiki' length=3"]

    # HTML whose Markdown passes the text bound is too large, as any other row's text.
    monkeypatch.setattr(
        table_reader, "to_markdown", lambda html: Converted("", "x" * 4_000_001, ())
    )
    reader = table.reader(held)
    assert await _refused(reader.fetch("html", deadline=_soon())) == "too_large"


@pytest.mark.parametrize("features", [None, ["put_dates"]])
async def test_a_row_sends_its_author_and_creation_time_to_a_server_that_stores_them(
    password: Path, features: list[str] | None
) -> None:
    """Fails when a row's author or creation time is left out of a put to a server that
    stores them, or sent to one that does not; a field profile reads the author only
    when it keeps the column."""
    rows = [Row("row-1", START_MS, body="Text.", author="Pat Example", created_at=START_MS - 1)]
    table, loom = Table(rows), _Held()
    loom.features = features
    await _turn(loom, table, profile(password, "author", "created_at"))
    (put,) = loom.sent("put")
    if features is None:
        assert "created_at" not in put and "source_author" not in put
    else:
        assert (put["created_at"], put["source_author"]) == (
            "2026-01-04T23:59:59.999000+00:00",
            "Pat Example",
        )
    fields = {"keep": ["item_id", "body"]}
    profiled = Table(rows)
    await _pages(reader := profiled.reader(profile(password, "author", fields=fields)))
    assert (await reader.fetch("row-1", deadline=_soon())).author == ""
    assert all("`author`" not in statement for _, statement, _ in profiled.sent)
