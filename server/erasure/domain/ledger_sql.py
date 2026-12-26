"""The predicates over `loom.erasure_requests` of a reader's erasure fence.

One text for every statement that reads the fence: the ledger store's own reads and a
statement of another plane that carries the fence as one of its legs. A copy per
statement drifts, and a fence that drifts fails open.
"""

from __future__ import annotations

from typing import Any

from server.erasure.domain.failure_reason import ABANDONED_REASON_PREFIX

# Days `loom.erasure_requests` keeps a saga's rows: the table's TTL (migration 205).
LEDGER_TTL_DAYS = 90  # not a setting: the table's TTL fixes it
# Days a ledger read acts on (`ledger.LIVE_LEDGER`), a day short of the TTL, which drops a
# saga's rows part by part. LOOM_ERASURE_LEDGER_DAYS stops at it.
LIVE_LEDGER_DAYS = LEDGER_TTL_DAYS - 1

# The ledger's TTL drops a session saga's rows 7 days after `requested_at`, part by part, so
# near the end an older checkpoint can outlive the terminal row and read as the saga's state.
# A session saga ends within about 25 minutes (the recovery worker's 5 attempts 300 s apart),
# so a reader takes a session row for 6 days only and never acts on such a straggler.
SESSION_ROW_LIVE_DAYS = 6  # not a setting: the table's TTL fixes it
SESSION_ROW_LIVE = f"requested_at > now() - INTERVAL {SESSION_ROW_LIVE_DAYS} DAY"
# Every row but a session row past those 6 days.
LIVE_SESSION_ROWS = f"(scope_type != 'session' OR {SESSION_ROW_LIVE})"

# A speaker saga's scope as a fence reads it: its namespaces, decision reach and mirror
# lines, a few hundred bytes, never the stored scope (up to about 1.7 MB of selections).
# Every fence statement selects `{FENCE_SCOPE_VALUE} AS scope_value`; an unreadable value
# builds a text `scopes.speaker_fence_of` refuses, which its caller takes as "may cover".
FENCE_SCOPE_VALUE = """if(scope_type = 'speaker',
    concat('{"v":"speaker:fence","namespaces":', JSONExtractRaw(scope_value, 'namespaces'),
           ',"decisions_reach":', JSONExtractRaw(scope_value, 'decisions_reach'),
           ',"mirrors":', if(JSONHas(scope_value, 'mirrors'),
                             JSONExtractRaw(scope_value, 'mirrors'), '{}'), '}'),
    scope_value)"""
# The same text for a Postgres ledger read (`loom.erasure_ledger`).
PG_FENCE_SCOPE_VALUE = (
    "CASE WHEN scope_type = 'speaker' THEN json_build_object('v', 'speaker:fence', "
    "'namespaces', scope_value::jsonb -> 'namespaces', "
    "'decisions_reach', scope_value::jsonb -> 'decisions_reach', "
    "'mirrors', COALESCE(scope_value::jsonb -> 'mirrors', '{}'::jsonb))::text "
    "ELSE scope_value END"
)

# An erasure still open for a reader that started at `since`: not completed, or completed
# after it, less the clock margin.
UNFINISHED_SINCE = """(status != 'completed'
    OR completed_at >= fromUnixTimestamp({since:Int64}) - INTERVAL {margin:UInt32} SECOND)"""

# The erasures unfinished since `since` that may reach a row of the namespace `ns`: its
# own, the user scopes of `uid` (of every user with `any_user`), and every other scope
# but a session's, which the caller parses (namespace lists). A session saga deletes raw
# turns, which none of these readers serves (`scopes.may_cover`). `skip_abandoned` leaves
# out a saga the recovery worker gave up on.
UNFINISHED_REACHING = f"""org = {{org:String}} AND {UNFINISHED_SINCE}
              AND NOT ({{skip_abandoned:Bool}} AND status = 'failed'
                       AND startsWith(failure_reason, {{abandoned:String}}))
              AND ((scope_type = 'namespace' AND scope_value = {{ns:String}})
                   OR (scope_type = 'user_id'
                       AND ({{any_user:Bool}} OR scope_value = {{uid:String}}))
                   OR scope_type NOT IN ('namespace', 'user_id', 'session'))"""


def unfinished_reaching_params(
    org: str,
    namespace: str,
    user_id: str | None,
    since_s: int,
    margin_s: int,
    *,
    skip_abandoned: bool = False,
) -> dict[str, Any]:
    """What `UNFINISHED_REACHING` binds; `user_id` None reads every user's erasures."""
    return {
        "org": org,
        "ns": namespace,
        "uid": user_id or "",
        "any_user": user_id is None,
        "since": int(since_s),
        "margin": int(margin_s),
        "skip_abandoned": skip_abandoned,
        "abandoned": ABANDONED_REASON_PREFIX,
    }
