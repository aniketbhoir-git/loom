"""The board state of a `github` source: one row per source in the erased sync-state table
under the source's own `(org, namespace)`, keyed `knowledge_source_boards:<name>`. Its
detail holds the proposals of the source's board rules and each selected board's last
listing: titles, field names and counts, never an item's content. The sync writes it
inside the source's turn, whose turn lease serializes those writes, under the namespace's
sources lease while the source is registered. A removal empties it (`forget`) under that
lease once it retired the row, so a turn still running then writes none of it back. A
state names the source that wrote it by id, and a source added again under the name
reads none of the removed one's, such as a state a failed `forget` left. A state a later
build wrote, of a version past VERSION, is read empty and stamped with its version
(`written_later`), and the sync leaves it and its boards to that build: rolled back from
it, such a source's boards are neither listed nor retracted until that build serves again.
"""

from __future__ import annotations

import json
from typing import Any, TypedDict

from server.core.repo_base import _CHClient, _default_client
from server.core.versions import next_version

TABLE = "loom.code_index_state"
PREFIX = "knowledge_source_boards:"
# A build that raises VERSION stops this build's board step for each source whose state it
# wrote. Rolled back to this build, a board deselected on such a source keeps its
# `member_of` links until the raising build serves again: a raise keeps the state readable
# here or accepts that freeze.
VERSION = 1


class BoardsState(TypedDict, total=False):
    v: int  # VERSION
    source: str  # the id of the source whose state it is
    # each proposal: owner, number, title, rule, first_seen
    proposed: list[dict[str, Any]]
    # each owner's matching boards past the room selection leaves, by owner
    capped_by_owner: dict[str, int]
    # when the owners' boards were last asked for, ISO UTC, whether or not the listing ended
    proposals_tried_at: str
    proposal_rules: list[str]  # the board rules the last ended listing matched against
    # each selected board by `<owner>/<number>`: title, status, listed_at (the last
    # complete listing's start), tried_at (the last listing's start), fields {id: name},
    # counts, withheld_by_repository, error
    boards: dict[str, dict[str, Any]]


def key(name: str) -> str:
    return PREFIX + name


def written_later(state: BoardsState) -> bool:
    """Whether a later build wrote `state`, in a version this build does not read."""
    return state.get("v", VERSION) > VERSION


def _parsed(detail: str, source_id: str) -> BoardsState:
    """A row's detail as the state of source `source_id`, every key set; an empty state
    for none, for one that is no JSON object, for one of an earlier version and for one
    another source of the name wrote. One of a later version is empty too, with that
    version (`written_later`)."""
    try:
        found = json.loads(detail) if detail else {}
    except ValueError:
        found = {}
    if not isinstance(found, dict) or found.get("source") != source_id:
        found = {}
    version = found.get("v")
    if type(version) is int and version > VERSION:
        later = _parsed("", source_id)
        later["v"] = version
        return later
    if version != VERSION:
        found = {}
    boards = found.get("boards")
    proposed = found.get("proposed")
    capped = found.get("capped_by_owner")
    return BoardsState(
        v=VERSION,
        source=source_id,
        proposed=[p for p in proposed if isinstance(p, dict)] if isinstance(proposed, list) else [],
        capped_by_owner={str(o): n for o, n in capped.items() if type(n) is int and n > 0}
        if isinstance(capped, dict)
        else {},
        proposals_tried_at=str(found.get("proposals_tried_at") or ""),
        proposal_rules=[str(r) for r in rules]
        if isinstance(rules := found.get("proposal_rules"), list)
        else [],
        boards={k: v for k, v in boards.items() if isinstance(v, dict)}
        if isinstance(boards, dict)
        else {},
    )


def encoded(state: BoardsState) -> str:
    """The detail `write` stores for `state`: canonical JSON, so two equal states encode
    alike."""
    return json.dumps({**state, "v": VERSION}, separators=(",", ":"), sort_keys=True)


async def read(
    org: str, namespace: str, name: str, source_id: str, *, ch: _CHClient | None = None
) -> BoardsState:
    """The board state of the source `name` of id `source_id`; an empty one while none of
    it is stored."""
    row = await (ch or _default_client()).query_one(
        f"SELECT detail FROM {TABLE} FINAL WHERE org = {{org:String}} "
        "AND namespace = {ns:String} AND state_key = {key:String} LIMIT 1",
        params={"org": org, "ns": namespace, "key": key(name)},
    )
    return _parsed(str(row["detail"]) if row else "", source_id)


async def write(
    org: str, namespace: str, name: str, state: BoardsState, *, ch: _CHClient | None = None
) -> None:
    """The source's board state, as a version past every row of its key."""
    client = ch or _default_client()
    at = {"org": org, "namespace": namespace, "state_key": key(name)}
    version = await next_version(client, TABLE, at)
    await client.insert(
        TABLE, [{**at, "state_value": "", "detail": encoded(state), "version": version}]
    )


async def forget(org: str, namespace: str, name: str, *, ch: _CHClient | None = None) -> None:
    """An empty state for a removed source, whose sync state goes the same way."""
    client = ch or _default_client()
    at = {"org": org, "namespace": namespace, "state_key": key(name)}
    version = await next_version(client, TABLE, at)
    await client.insert(TABLE, [{**at, "state_value": "", "detail": "", "version": version}])


__all__ = [
    "PREFIX",
    "TABLE",
    "VERSION",
    "BoardsState",
    "encoded",
    "forget",
    "key",
    "read",
    "write",
    "written_later",
]
