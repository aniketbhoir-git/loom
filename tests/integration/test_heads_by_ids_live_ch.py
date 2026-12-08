"""Heads read by id in one batch (`reads.heads_by_ids`) answer as a read of each id alone
(`reads.get_by_id`) does, on a ClickHouse that keeps every version of a key until its
parts merge."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any

import pytest

from server.core import pg
from server.core.ch import get_client
from server.identity.domain.read_scope import WHOLE_NAMESPACE
from server.memory.store import reads
from tests.integration._resources import unique_org

pytestmark = pytest.mark.usefixtures("ch_target_required")

_COLUMNS = ["org", "namespace", "agent", "user_id", "session_id", "memory_key", "memory_type"]
_COLUMNS += ["value", "version", "memory_id", "tombstoned_at"]


@pytest.fixture
async def ch() -> AsyncIterator[Any]:
    client = get_client()
    await client.connect()
    yield client
    await client.disconnect()


def _ids(n: int) -> list[str]:
    return [str(uuid.uuid4()) for _ in range(n)]


@pytest.mark.parametrize("strong", [False, True])
async def test_a_batch_answers_each_id_as_a_read_of_it_alone(
    ch_client: Any, ch: Any, strong: bool
) -> None:
    if pg.enabled():
        pytest.skip("exercises the ClickHouse authority")
    org = unique_org("headsids")
    revised, plain, deleted, replaced, other_session, elsewhere, taker = _ids(7)
    gone = datetime(2026, 1, 2)
    rows = [
        ("n", "-", "revised", revised, 1, None),
        ("n", "-", "revised", revised, 2, None),
        ("n", "-", "plain", plain, 1, None),
        ("n", "-", "deleted", deleted, 1, None),
        ("n", "-", "deleted", deleted, 2, gone),
        ("n", "-", "taken", replaced, 1, None),
        ("n", "-", "taken", taker, 2, None),
        # The same key in another session: a row of its own.
        ("n", "s", "plain", other_session, 3, None),
        ("other", "-", "elsewhere", elsewhere, 1, None),
    ]
    ch_client.insert(
        "loom.memory",
        [
            [org, ns, "a", "-", session, key, "semantic", key, version, mid, tombstoned]
            for ns, session, key, mid, version, tombstoned in rows
        ],
        column_names=_COLUMNS,
        settings={"optimize_on_insert": 0},  # keep every version, as separate writes do
    )
    stored = ch_client.query(
        "SELECT count() FROM loom.memory WHERE org = {org:String}", parameters={"org": org}
    ).result_rows[0][0]
    assert stored == len(rows)
    asked = [revised, plain, deleted, replaced, other_session, elsewhere, taker, _ids(1)[0]]
    batch = await reads.heads_by_ids(org, "n", asked, ch=ch, strong=strong)
    alone = {
        mid: row
        for mid in asked
        if (
            row := await reads.get_by_id(
                mid, org=org, namespace="n", ch=ch, scope=WHOLE_NAMESPACE, strong=strong
            )
        )
        is not None
    }

    def seen(heads: dict[str, Any]) -> dict[str, tuple[str, str, int]]:
        return {mid: (h.session_id, h.memory_key, h.version) for mid, h in heads.items()}

    assert (
        seen(batch)
        == seen(alone)
        == {
            revised: ("-", "revised", 2),
            plain: ("-", "plain", 1),
            other_session: ("s", "plain", 3),
            taker: ("-", "taken", 2),
        }
    )


async def test_an_id_under_two_keys_answers_its_newer_head(ch_client: Any, ch: Any) -> None:
    """A restore can leave one id under two keys; the batch answers the newer head, and
    `get_by_id` one of the two."""
    if pg.enabled():
        pytest.skip("exercises the ClickHouse authority")
    org = unique_org("headsids")
    (mid,) = _ids(1)
    ch_client.insert(
        "loom.memory",
        [
            [org, "n", "a", "-", "-", "old", "semantic", "old", 4, mid, None],
            [org, "n", "a", "-", "s", "restored", "semantic", "restored", 2, mid, None],
        ],
        column_names=_COLUMNS,
    )
    batch = await reads.heads_by_ids(org, "n", [mid], ch=ch, strong=True)
    assert (batch[mid].memory_key, batch[mid].version) == ("old", 4)
    alone = await reads.get_by_id(
        mid, org=org, namespace="n", ch=ch, scope=WHOLE_NAMESPACE, strong=True
    )
    assert alone is not None and (alone.memory_key, alone.version) in {("old", 4), ("restored", 2)}
