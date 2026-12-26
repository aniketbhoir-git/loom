"""decision.record `supersedes`: the decisions a caller names leave `superseded`, the new
decision their successor. Same-key supersession's steps
(`key_supersession.supersede_same_key_rows`) over other keys, with the caller's authority:
team rows and the caller's own rows retire; another person's row, a pinned or locked one,
or one that outranks the new row is reported and stays live, and a new decision stored as
a proposal retires nothing. A retirement a person chose after reading both decisions (an
accepted `supersedes` suggestion) retires only the rows they read, and reads no standing:
no row outranks that choice; `shared_keys` names the keys where it retires nothing, which
the suggestion pass leaves out. The same call sent again answers a key whose rows already
left behind its decision as superseded, so a call that failed after rows retired closes
their records when it is sent again."""

from __future__ import annotations

import functools
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import server.memory.store as memory_repo
from server.core import pg
from server.core.ch import get_client
from server.core.errors import (
    AuthInsufficientError,
    BackendUnavailableError,
    IdentityIncompleteError,
)
from server.identity.app.request_scope import request_scope
from server.identity.domain.read_scope import ReadFilters
from server.memory.api.models_decision import SupersedeSkipped
from server.memory.app import key_supersession, record_publish
from server.memory.app import standing as row_standing
from server.memory.app.auto_resolution import (
    DECISION_SUPERSEDES,
    Follow,
    RetirementTracker,
    kept_entries,
    owe_retirements,
    refuse_outranked,
    settle_retirements,
)
from server.memory.domain import lock, standing
from server.memory.domain.decision_schema import SCHEMA_NAME, is_decision_key, may_retire
from server.memory.domain.temporal_sql import LIVE_STATUSES, PROPOSED_STATUS
from server.memory.store import MemoryRow, next_version, tombstone_kind_records

_PINNED_OR_LOCKED = (
    "pinned or locked; an admin unpins it with memory.unpin or unlocks it with memory.unlock"
)
_PROTECTED = "a person verified it, and in this namespace only a person can retire it"
_OUTRANKED = (
    "it stands above this decision (attested, or from a more trusted source); both are "
    "flagged for review"
)
_OTHERS = "a decision of another person or session; its writer supersedes it"
_AWAITS_REVIEW = (
    "this decision waits for review; once a person accepts it, record it again with the "
    "same fields and supersedes"
)
_UNKNOWN = "no live decision you can read at this key in {namespace}"
_SAME = "this is the key this call records"
_UNCHOSEN = "another live decision at this key was not chosen; a key retires whole or not at all"


@dataclass(frozen=True)
class Supersession:
    """The decision keys a call names (`decision.record` `supersedes`) and whom it retires
    them as: the new decision's writer, in the caller's namespace."""

    org: str
    namespace: str
    agent: str
    user_id: str
    session_id: str
    supersedes: Sequence[str]


@dataclass(frozen=True)
class SupersedeResult:
    superseded_keys: list[str]
    skipped: list[SupersedeSkipped]


class _Tracker(RetirementTracker):
    """A retirement tracker over rows of other keys that also keeps the live rows a pin or a
    lock held (`outranked` keeps those of higher standing, `protected` those only a person
    may retire)."""

    def __init__(self, behind: Mapping[str, float]) -> None:
        super().__init__(lock.refuses_cross_key_retirement, behind=behind)
        self.held: set[str] = set()

    def skip(self, row: MemoryRow) -> bool:
        refused = super().skip(row)
        if refused and row.status in LIVE_STATUSES and (row.pinned or lock.effective_mode(row)):
            self.held.add(str(row.memory_id))
        return refused


def named_keys(supersedes: Iterable[str], new_key: str) -> list[str]:
    """The decision keys of `supersedes` other than `new_key`, stripped, each once, in
    order: the keys a call reads and may retire."""
    keys = dict.fromkeys(s.strip() for s in supersedes)
    return [k for k in keys if k != new_key and is_decision_key(k)]


async def supersede_keys(
    input: Supersession,
    *,
    new_key: str,
    new_row: Mapping[str, Any],
    follows: list[Follow],
    chosen: Collection[str] | None = None,
) -> SupersedeResult:
    """Retire the live decision rows of `input.supersedes` the caller may retire behind
    `new_row`, the row of the decision `new_key` this call wrote (as stored, so it ranks
    with no read), and close the records of the keys left with no live row; each key not
    superseded is answered with why. The retired pairs go to `follows`. A key whose rows
    already left behind `new_row` (the same call, sent again after it failed) answers as
    superseded, and its record closes too. A retirement no read confirmed raises
    BackendUnavailableError before any record closes. A key outside the caller's read
    scope answers as one that holds no live decision. A new row the namespace's review
    rule stored as a proposal retires nothing: each decision key named other than its own
    answers `not_permitted`. `chosen`: the memory ids of the older decisions a person read
    beside the new one and chose to retire (an accepted suggestion). Only they retire, and
    a key that holds any other live decision retires nothing and answers `not_permitted`;
    no row outranks that choice (`standing.DECIDED`, as
    `conflicts.apply_refines(decided=...)`), while a pin, a lock or another person's
    row still stays live."""

    def retirable(r: Mapping[str, Any]) -> bool:
        return may_retire(str(r["user_id"]), str(r["session_id"]), input.user_id, input.session_id)

    new_memory_id = str(new_row["memory_id"])
    keys = list(dict.fromkeys(k.strip() for k in input.supersedes))
    wanted = named_keys(keys, new_key)
    # Served to no one until a person accepts it, so nothing may leave behind it: no key
    # is read, so none is planned, retired or closed.
    proposal = new_row.get("status") == PROPOSED_STATUS
    unknown = _UNKNOWN.format(namespace=input.namespace)
    rows = [] if proposal else await _decision_rows(input, wanted, new_memory_id)
    done = {r["memory_key"] for r in rows if r["status"] == "superseded"}
    live = [r for r in rows if r["status"] != "superseded"]
    # A person chose only the rows they read: a key holding any other live row retires
    # none of them rather than leaving the key half retired.
    unchosen = set() if chosen is None else _unchosen(live, chosen)
    planned = [
        {**key_supersession.victim(r, new_memory_id), "superseded_by_key": new_key}
        for r in live
        if r["memory_key"] not in unchosen and retirable(r) and not r.get("pinned")
    ]
    retired, held, protected, outranked = await _retire(
        input, planned, new_row, follows, person_decided=chosen is not None
    )
    superseded: list[str] = []
    skipped: list[SupersedeSkipped] = []
    for key in keys:
        at = [r for r in live if r["memory_key"] == key]
        mine = [r for r in at if retirable(r)]
        ids = {str(r["memory_id"]) for r in mine}
        if key == new_key:
            skipped.append(SupersedeSkipped(key=key, reason="same_key", message=_SAME))
        elif proposal and key in wanted:
            skipped.append(_not_permitted(key, _AWAITS_REVIEW))
        elif any(r.get("pinned") for r in mine) or ids & held:
            skipped.append(_not_permitted(key, _PINNED_OR_LOCKED))
        elif ids & protected:
            skipped.append(_not_permitted(key, _PROTECTED))
        elif ids & outranked:
            skipped.append(_not_permitted(key, _OUTRANKED))
        elif len(mine) < len(at):
            skipped.append(_not_permitted(key, _OTHERS))
        elif key in unchosen:
            skipped.append(_not_permitted(key, _UNCHOSEN))
        elif ids & retired or key in done:
            superseded.append(key)
        else:  # nothing live, or every row retired since the read
            skipped.append(SupersedeSkipped(key=key, reason="unknown", message=unknown))
    if superseded and pg.enabled():
        await record_publish.retire(
            input.org, input.namespace, superseded, kind=SCHEMA_NAME, status="superseded"
        )
    elif superseded:
        await tombstone_kind_records(
            input.org,
            input.namespace,
            superseded,
            schema=SCHEMA_NAME,
            version=next_version(),
            status="superseded",
        )
    return SupersedeResult(superseded, skipped)


def _not_permitted(key: str, message: str) -> SupersedeSkipped:
    return SupersedeSkipped(key=key, reason="not_permitted", message=message)


async def shared_keys(
    org: str, namespace: str, shown: Mapping[str, str], *, scope: ReadFilters
) -> set[str]:
    """The decision keys of `shown` (each with the memory id of the decision a person
    would be shown there) that hold another live decision inside `scope`: an accept that
    chose the one shown retires nothing at them (`supersede_keys(chosen=...)`)."""
    keys = [k for k in shown if is_decision_key(k)]
    return _unchosen(await _live_decisions(org, namespace, keys, scope), set(shown.values()))


def _unchosen(rows: Iterable[Mapping[str, Any]], chosen: Collection[str]) -> set[str]:
    """The keys of `rows` that hold a row whose memory id is not in `chosen`."""
    return {r["memory_key"] for r in rows if str(r["memory_id"]) not in chosen}


async def _decision_rows(
    input: Supersession, keys: list[str], new_memory_id: str
) -> list[dict[str, Any]]:
    """The decision rows of `keys` inside the caller's read scope that are live or already
    superseded behind `new_memory_id`; none when that scope does not resolve."""
    try:
        scope = request_scope()
    except (AuthInsufficientError, IdentityIncompleteError):
        return []
    return await _live_decisions(input.org, input.namespace, keys, scope, new_memory_id)


async def _live_decisions(
    org: str, namespace: str, keys: list[str], scope: ReadFilters, superseded_by: str = ""
) -> list[dict[str, Any]]:
    """The decision rows of `keys` inside `scope` that are live, or already superseded
    behind `superseded_by`."""
    if not keys:
        return []
    rows = await key_supersession.live_rows(
        org, namespace, keys, ch=get_client(), scope=scope, superseded_by=superseded_by
    )
    return [r for r in rows if r["memory_type"] == "decision"]


async def _retire(
    input: Supersession,
    planned: list[dict[str, Any]],
    new_row: Mapping[str, Any],
    follows: list[Follow],
    person_decided: bool,
) -> tuple[set[str], set[str], set[str], set[str]]:
    """Retire `planned` behind `new_row` as same-key supersession does: the ids whose
    retirement the re-read confirmed, those left live as pinned or locked, those only a
    person may retire, and those left live as outranking their successor (both rows
    flagged for review; never when `person_decided`). A retirement the re-read could not
    confirm raises BackendUnavailableError once it is recorded: the same call sent again
    finds the row behind the new one, or retires it again."""
    if not planned:
        return set(), set(), set(), set()
    org, ns, ch = input.org, input.namespace, get_client()
    # A person's choice is outranked by no row. Otherwise ranked as stored: a read back of
    # the row this call wrote that missed would rank it lowest, below every row it names.
    behind = (
        dict.fromkeys((str(v["memory_id"]) for v in planned), standing.DECIDED)
        if person_decided
        else await row_standing.behind(org, ns, planned, ch=ch, known=[new_row])
    )
    tracker = _Tracker(behind)
    intent = await owe_retirements(
        org=org, namespace=ns, victims=planned, reason=DECISION_SUPERSEDES, agent=input.agent
    )
    try:
        supersede = functools.partial(memory_repo.supersede_duplicates, org, planned)
        await tracker.retire(supersede, org=org, namespace=ns, ch=ch)
    finally:
        # What reached loom.memory is recorded even when the embeddings mirror failed.
        await settle_retirements(
            org=org,
            namespace=ns,
            retired=tracker.retired(planned),
            reason=DECISION_SUPERSEDES,
            follows=follows,
            agent=input.agent,
            intent=intent,
        )
        await refuse_outranked(
            org=org,
            namespace=ns,
            kept=kept_entries(tracker.outranked, planned),
            path=DECISION_SUPERSEDES,
        )
    if tracker.unconfirmed_ids:
        raise BackendUnavailableError(
            "no read confirmed the retirement of " + ", ".join(sorted(tracker.unconfirmed_ids))
        )
    outranked = {str(r.memory_id) for r in tracker.outranked}
    # A pass after a refused one can retire a row the refused pass held: its lock lapsed.
    done = tracker.ids
    return done, tracker.held - done, tracker.protected - done, outranked
