"""Per-request auth context for handlers.

A ContextVar carries the caller's identity instead of threading it through
every handler signature: set once in the transport, read by the handlers that
need it. In dev mode (`LOOM_AUTH_REQUIRED=false`) it stays None and handlers
fall back to an explicit `subject` in the input body.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from server.auth import namespace_labels, reach, working
from server.auth.answer_tokens import is_answer_token
from server.auth.directory import ClassificationUnavailable, directory
from server.auth.fail_closed import note_answered_unverified, refused_unverified, reset
from server.auth.reader_identity import live_accounts_subject, reader_subject
from server.core import label_scope
from server.core.ch import set_quota_key
from server.core.ch_params import chunks, none_of, one_of
from server.core.label_scope import LabelScope
from server.core.naming import NOT_RESERVED_PG, is_reserved_name, not_reserved_sql, present
from server.core.principals import COLLECTION_PREFIX
from server.core.read_envelope import principal_set_digest

if TYPE_CHECKING:
    from server.auth.authz import CachedGate
    from server.auth.fanout import Fanout
    from server.auth.jwt import AuthInfo, AuthorizationClaims
    from server.core.grant_cache import GrantMap
    from server.operations.base import Role

current_auth_var: ContextVar[AuthInfo | None] = ContextVar(
    "current_auth",
    default=None,
)


def current_auth() -> AuthInfo | None:
    return current_auth_var.get()


def current_caller() -> tuple[str, str | None]:
    """(subject, org) of the current principal; auth-off gives ("", None)."""
    auth = current_auth()
    if auth is None:
        return "", None
    return auth.subject or "", auth.org


def caller_org(auth: Any) -> str | None:
    """The org a caller acts in by default: its token's (for a `*` token the org
    of the request's host, else the self-signup org), or the single-user org with
    no auth; None when no caller can be identified."""
    from server.auth import org_host
    from server.settings import settings

    if auth is not None:
        if not auth.subject:
            return None
        if auth.org and auth.org != "*":
            return str(auth.org)
        return org_host.current() or settings.self_signup_org
    if settings.effective_identity_provider() == "single-user":
        return settings.self_signup_org
    return None


def process_caller(auth: AuthorizationClaims) -> bool:
    """Whether a program, not a person, makes `auth`'s calls: a service account's token,
    and a delegation token, which its bot (`act`) carries for the person in `subject`.
    Such a caller writes and decides as a process (`provenance.writer_actor`), so no check
    that tells a person from an agent takes a bot for the person it reads as."""
    return auth.is_service_account or bool(auth.act)


def quota_key_for(auth: AuthInfo | None) -> str:
    """The ClickHouse quota key of a verified caller, `<org>:<subject>`; '' without one."""
    if auth is None:
        return ""
    return f"{auth.org}:{auth.subject}"


def principal_of(auth: AuthInfo | None) -> str:
    """The digest of the principal set a token asks as (`principal_set_digest`): its
    org, its subject, the parties acting for it (a delegated token's creator, the bearer
    acting on behalf of the subject, the agent an end-user token names, the bot a
    delegation token reads for and the consent it reads under), the audience the request
    reads for (`reach.current()`, '' for the caller alone), its reach claim
    (the per-namespace roles, or else the namespaces) and what else in the token changes
    which rows it reads: the roles it wields, whether its principal uses it itself, the
    person it reads mirrored documents as, whether it reads that person's live accounts
    (`live_accounts_subject`), an answer token's mirror admission and whether it reads
    them as its bot (`reads_as_bot`), `read_scope`, `read_user_id` and a delegation
    token's working namespaces (`working_roles`). A part the token leaves unset adds
    nothing. It reads the token, the request's host and the auth setting, with no grant
    and no query, so a stored continuation binds who asked and the content it serves is
    checked against the caller's grants when served. Every value is empty with no caller.

    The org is the token's: a `*` token, which may act in more than one org, hashes alike
    in each. A store that keeps content under the digest also keys it by the org the
    request acts in, as the identity tuple of every row does."""
    if auth is None:
        return principal_set_digest(org="", subject="", acting_party="", audience="", reach=())
    bound = reach.current()
    return principal_set_digest(
        org=auth.org,
        subject=auth.subject,
        acting_party=_tagged(
            creator=auth.creator, delegation_id=auth.delegation_id, **acting_parties(auth)
        ),
        audience=bound.audience.wire() if bound is not None else "",
        reach=auth.ns_roles or [(ns, "") for ns in auth.namespaces],
        read_claims=_tagged(
            # what every check counts: a platform_admin the principal does not wield itself
            # counts as writer, and as org_admin on an org host
            roles=",".join(sorted({r.name.lower() for r in auth.wielded_roles})),
            # an org admin reaches past its claim only on a token its principal uses itself
            principal_own=auth.principal_own,
            reader=reader_subject(auth),
            live_accounts=bool(live_accounts_subject(auth)),
            reads_as_bot=auth.reads_as_bot,
            answer_mirrors=_answer_mirrors(auth),
            read_scope=auth.read_scope,
            read_user_id=auth.read_user_id,
            # a delegation token's roles on its bot's working namespaces (`ns_working`)
            working=",".join(f"{ns}={role}" for ns, role in sorted(auth.working_roles)),
        ),
    )


def _answer_mirrors(auth: AuthInfo) -> str:
    """Whether an answer token reads mirrored documents: only when its caller's session
    protection and its own mirror admission both hold (`source_access.prepare`); '' for
    any other token."""
    if not is_answer_token(auth):
        return ""
    return "admitted" if auth.session_protection and auth.answer_mirrors else "refused"


def _tagged(**claims: str | bool) -> str:
    """The claims that are set, as canonical JSON keyed by claim, so one value under two
    claims never hashes alike; '' when none is set."""
    held = {name: value for name, value in claims.items() if value}
    return json.dumps(held, sort_keys=True, separators=(",", ":")) if held else ""


def acting_parties(auth: AuthInfo | None) -> dict[str, str]:
    """The parties a call runs through, by claim, each only when set: the caller acting for
    the subject (`impersonated_by`: a trusted caller, or an end user's issuer), the bot a
    delegation token acts as (`act`) and the agent an end user's token names
    (`agent_principal`). Empty for a principal acting as itself, and with no token.

    A stored answer's key holds each party under its claim (`idempotency.scoped_key`),
    where a ledger row names one party for the call (`ledger.acting_party`). `creator` and
    `delegation_id` are no party of a call: who made the token, and the consent it reads
    under."""
    if auth is None:
        return {}
    claims = {
        "impersonated_by": auth.impersonated_by,
        "act": auth.act,
        "agent_principal": auth.agent_principal,
    }
    return {claim: party for claim, party in claims.items() if party}


def org_quota_key(org: str) -> str:
    """The ClickHouse quota key of a read the org's callers share, `<org>:`: it carries no
    subject, so the read is charged to the org rather than to the caller who started it."""
    return f"{org}:"


def set_current_auth(auth: AuthInfo | None) -> None:
    current_auth_var.set(auth)
    fanout_memo.set(None)
    creator_grant_memo.set({} if getattr(auth, "creator", "") else None)
    working.repository_memo.set({} if getattr(auth, "creator", "") else None)
    # Bound here, not on first use, so every task the request spawns shares one memo.
    namespace_labels.scope_memo.set(None if auth is None else (auth, {}))
    namespace_labels.reach_memo.set(None if auth is None else {})
    namespace_labels.reads_memo.set(None if auth is None else (auth, {}))
    namespace_labels.reader_memo.set({})
    namespace_labels.items_memo.set(None if auth is None else (auth, namespace_labels.ItemMemo()))
    # every ClickHouse query of this request draws the caller's own quota bucket
    set_quota_key(quota_key_for(auth))


# The fan-outs the current principal resolved (`server.auth.fanout`), by org, cap,
# kinds and the audience that narrows the request (None for the caller alone), kept
# for the rest of its request: MCP resolves one to address an unaddressed search, and
# the search's plan and sections read it again beside the knowledge fan-out.
# Each read sets a new mapping, so a task's reads stay its own. Binding a
# principal clears it.
fanout_memo: ContextVar[
    Mapping[tuple[str, int, str | None, reach.Audience | None], Fanout] | None
] = ContextVar("loom_fanout", default=None)

# A delegated token's creator grants, (org, namespace, creator) -> role, read
# once per request by `authz._check_delegated`. Binding a principal resets it.
creator_grant_memo: ContextVar[dict[tuple[str, str, str], Role | None] | None] = ContextVar(
    "loom_creator_grants", default=None
)


async def resolve_my_namespaces(
    org: str, subject: str | None = None, *, shares: list[str] | None = None
) -> list[str]:
    """Namespaces the caller may access in `org`.

    Two modes:

    * **Scoped token** (carries an `ns_roles` claim): the JWT `namespaces`
      claim is AUTHORITATIVE and ORDERED — return it verbatim, in order, with
      NO union of other grants. This is what lets a token be limited to a
      chosen subset of the caller's namespaces, and the order is the read
      priority (honored by the search fan-out). The role per namespace was
      capped to the caller's live grant at mint time.
    * **Flat / wildcard token** (no `ns_roles`): union of the JWT
      `namespaces` claim and active `loom.namespace_grants` rows (grants
      widen), returned sorted. Under Postgres the grants come from the
      cached grant maps the gate decides on; a ClickHouse-only deployment
      reads them on each request.

    A delegated token (a `creator` claim) is neither: its claim narrowed to
    the creator's live grants (`_delegated_namespaces`), then the bot's working
    namespaces, in a delegated or strict run (`working.working_namespaces`).

    Every candidate then stays only where the gate lets the token read it
    (`authz.CachedGate`), so the list never names what a read would refuse:
    a claim capped at a revoked grant (`authz.claim_cap`) drops out there. Each
    repository branch that takes a readable candidate's readers
    (`directory().inheriting_branches`) joins the list where the gate lets the token
    read it too: the scoped and delegated lists keep it after its trunk, and the flat
    list stays sorted.

    `subject` lets dev mode pass an explicit identity when no JWT is present. `shares` are
    the collections the request reads (`sharing.readable`), for a caller that read them
    already and filters by them too: the list then holds those, never a second read's.
    """
    from server.auth import sharing
    from server.auth.authz import CachedGate, may_act_in_org
    from server.core import pg

    auth = current_auth()

    # A subject string is not unique across orgs, so a caller that may not act in `org`
    # reads none of its grants (the rule check_authorized applies before any grant read).
    # A platform admin or an org-wide token may act there, and, as at the gate, the grants
    # held there under its subject name count.
    if auth is not None and not may_act_in_org(auth, org):
        return []

    gate: CachedGate | None = None
    if auth is not None:
        # One gate for the request: its checks reuse the maps the resolver reads through it.
        gate = CachedGate(auth, org)
        # Delegated token: its claim, cut down to the creator's live grants, and the
        # working namespaces of the bot whose run it is, which the gate admits at the
        # bot's own role without the audience step; the label step still applies.
        if auth.creator:
            delegated = await _with_working(auth, org, await _delegated_namespaces(auth, org, gate))
            readable = await _gate_readable(auth, org, delegated, gate)
            return await _with_branches(auth, org, readable, gate)
        # Scoped token: the ordered namespace claim is authoritative. Preserve
        # order (= read priority); do not union other grants (= subset restrict).
        if auth.has_ns_roles():
            named = await _gate_readable(auth, org, named_claims(auth, org), gate)
            return await _with_branches(auth, org, named, gate)

    jwt_namespaces: set[str] = set()
    resolved_subject: str | None = None
    if auth is not None and auth.subject:
        resolved_subject = auth.subject
        jwt_namespaces = set(named_claims(auth, org))
    if not resolved_subject:
        resolved_subject = subject

    # Collections come from their own resolver (grants of every principal of the request,
    # inherited down the tree), already decided by the gate's rule; none with auth off.
    grant_namespaces: set[str] = set()
    if pg.enabled():
        # Collections first: their batch reads the subject's map beside the other
        # principals', so a cold map is one wait.
        shared = await sharing.readable(auth, org) if shares is None else shares
        if resolved_subject:
            grant_namespaces = await _mapped_grants(org, resolved_subject, gate)
    else:
        # ClickHouse-only keeps its grant read per request by design: a grant made or
        # revoked in another process shows at the next request, not at a cache drop. The
        # spellings it reads come partly from the grant map, which `gate` then reuses.
        if resolved_subject:
            spellings = await _grant_spellings(org, resolved_subject, gate)
            grant_namespaces = await _granted_namespaces(org, spellings)
        shared = await sharing.readable(auth, org) if shares is None else shares

    candidates = jwt_namespaces | grant_namespaces
    if auth is None:
        # No gate runs to refuse a mirror or a code store here, so its name is left out by hand.
        return sorted(ns for ns in candidates if not is_reserved_name(ns))
    others = sorted(ns for ns in candidates if not sharing.is_collection(ns))
    readable = await _gate_readable(auth, org, others, gate)
    return [*sorted(await _with_branches(auth, org, readable, gate)), *shared]


def named_claims(auth: AuthInfo, org: str) -> list[str]:
    """The namespaces of `org` the token's claim names, in order, without `*`. A claim
    names namespaces of the token's own org (of every org for an org-wide token): in
    another org it names none, as a namespace there only shares a claimed name. A `-` or
    blank entry names no namespace: an org-level row is filed under `-`, which is no
    namespace a claim names."""
    if auth.org not in ("*", org):
        return []
    return list(dict.fromkeys(ns for ns in auth.namespaces if present(ns) and ns != "*"))


async def _gate_readable(
    auth: AuthInfo, org: str, namespaces: list[str], gate: CachedGate | None = None
) -> list[str]:
    """Those of `namespaces`, in order, `gate` (a new `authz.CachedGate` when not
    given) lets `auth` read."""
    from server.auth.authz import CachedGate
    from server.operations.base import Role

    gate = gate or CachedGate(auth, org)
    return [ns for ns in namespaces if await gate.admits(ns, Role.VIEWER)]


async def _with_branches(
    auth: AuthInfo, org: str, readable: list[str], gate: CachedGate | None
) -> list[str]:
    """`readable`, each followed by the branches that take its readers and are not in it
    already, where the gate lets `auth` read them."""
    branches = directory().inheriting_branches(org, readable)
    if not branches:
        return readable
    out: list[str] = []
    seen = set(readable)
    for ns in readable:
        out.append(ns)
        found = [b for b in branches.get(ns, ()) if b not in seen]
        seen.update(found)
        out += await _gate_readable(auth, org, found, gate)
    return out


async def _mapped_grants(org: str, subject: str, gate: CachedGate | None) -> set[str]:
    """Namespaces where `subject`, or the creator it inherits from, holds a live grant, from
    their grant maps, which cover every spelling of the person. The maps are read side by
    side through `gate`, whose checks then reuse them, or directly with auth off."""
    from server.auth.service_accounts import inheriting_creator
    from server.core import grant_cache

    creator = await inheriting_creator(org, subject)
    holders = [subject, *([creator] if creator else [])]
    if gate is None:
        maps = await asyncio.gather(*(grant_cache.grant_map(org, s) for s in holders))
    else:
        maps = await asyncio.gather(*(gate.grants(s) for s in holders))
    return _granted_from(maps)


async def _grant_spellings(org: str, subject: str, gate: CachedGate | None) -> list[str]:
    """The subjects whose grants count for `subject` in a ClickHouse-only read: the person's
    other spellings too, and a service account's creator's when its row says it inherits
    (the gate's rule, server/auth/service_accounts.py)."""
    from server.auth.service_accounts import inheriting_creator

    subjects = await _person_spellings(org, subject, gate)
    creator = await inheriting_creator(org, subject)
    if creator is not None:
        subjects = [*subjects, *await _person_spellings(org, creator, gate)]
    return subjects


async def _person_spellings(org: str, subject: str, gate: CachedGate | None) -> list[str]:
    """`subject`'s spellings whose grants the gate counts, as `authz.grant_role_for` takes
    them (`authz.gate_spellings`): the accounts' ties, then the others its grant map holds,
    the verified aliases that tie the person among them. The map is read through `gate`,
    whose checks then reuse it, or directly with auth off."""
    from server.auth.authz import gate_spellings
    from server.core import grant_cache

    found = await (gate.grants(subject) if gate else grant_cache.grant_map(org, subject))
    return await gate_spellings(org, subject, found)


def _granted_from(maps: Iterable[GrantMap]) -> set[str]:
    """The namespaces where one of `maps` holds a live grant."""
    return {ns for m in maps for ns, rank in m.ranks.items() if ns and rank > 0}


async def _granted_namespaces(org: str, subjects: list[str]) -> set[str]:
    """Namespaces of `org` where any of `subjects`, in any case, holds a live grant, read
    from ClickHouse: under Postgres the grants' head holds the rows, and its callers take
    the grant maps instead."""
    from server.core.ch import get_client
    from server.core.grant_sql import LIVE_GRANT

    rows = await get_client().query_all(
        """
        SELECT DISTINCT namespace
        FROM (SELECT * FROM loom.namespace_grants FINAL)
        WHERE org = {org:String} AND lower(subject) IN {subs:Array(String)} AND {live}
        """.replace("{live}", LIVE_GRANT),
        params={"org": org, "subs": [s.lower() for s in subjects]},
    )
    return {str(r["namespace"]) for r in rows if r.get("namespace")}


async def _delegated_namespaces(auth: AuthInfo, org: str, gate: CachedGate) -> list[str]:
    """A delegated token's namespaces: where its creator holds a live grant
    now, inside the token's own claim (all of them under a flat `*` claim).
    Claim order is kept; nothing when the creator's account is disabled.
    Under Postgres the creator's grants are its map, read through `gate`."""
    from server.auth.delegation import creator_account_active
    from server.core import pg

    if not await creator_account_active(org, auth.creator):
        return []
    if pg.enabled():
        granted = _granted_from([await gate.grants(auth.creator)])
    else:
        granted = await _granted_namespaces(org, await _person_spellings(org, auth.creator, gate))
    if "*" in auth.namespaces and not auth.has_ns_roles():
        return sorted(granted)
    return [ns for ns in auth.namespaces if ns in granted]


async def readable_named_claims(auth: AuthInfo | None, org: str) -> list[str]:
    """The namespaces `auth` names (no `*`), in claim order, that the whole gate
    (`authz.check_authorized`, platform reach included) lets it read. Empty with no
    token. An org-wide read hides the others (`every_namespace_scope`), and single-user
    mode's default is the first; every other default leaves platform reach out
    (`caller_home`). Grants come from the cached grant maps, so a steady-state call
    reads nothing new."""
    from server.auth.authz import may_act_in_org

    if auth is None or not may_act_in_org(auth, org):
        return []
    return await _gate_readable(auth, org, named_claims(auth, org))


async def delegated_candidates(auth: AuthInfo, org: str, gate: CachedGate) -> list[str]:
    """The namespaces a delegated token may reach at most, before the gate is asked
    about any: its named claims, in order, under a `*` claim every namespace its
    creator holds a live grant on (`gate`'s map of the creator), sorted, and then the
    working namespaces of the bot whose delegated or strict run is bound
    (`working.working_namespaces`). The subject's own grants never widen it."""
    candidates = named_claims(auth, org)
    if "*" in auth.namespaces:
        ranks = (await gate.grants(auth.creator)).ranks
        candidates += sorted(ns for ns, rank in ranks.items() if rank and ns not in candidates)
    return await _with_working(auth, org, candidates)


async def _with_working(auth: AuthInfo, org: str, names: list[str]) -> list[str]:
    """`names`, then those working namespaces of the bot whose delegated or strict run is
    bound (`working.working_namespaces`) that `names` does not list."""
    return names + [ns for ns in await working.working_namespaces(auth, org) if ns not in names]


async def restricted_namespaces_hidden_from(org: str) -> list[str]:
    """Restricted namespaces of `org` the current caller may NOT read — the
    set an org-wide rollup must exclude even for an org admin (collections are
    left out by `collection_clause`). Empty with auth disabled; `["*"]` when it
    cannot be told. One whose grant could not be read is hidden and noted
    (`identity: restricted_unverified`), naming no namespace."""
    return (await restricted_hidden(org))[0]


async def listing_hidden_from(org: str) -> list[str]:
    """What a listing of `org`'s namespaces leaves out by name for the current caller: the
    restricted namespaces hidden from it (`restricted_namespaces_hidden_from`) and the
    namespaces whose default label the request does not hold
    (`namespace_labels.hidden_names`), sorted; `["*"]` when the restricted set cannot be
    told. Raises `LabelStateUnavailable` when the label state cannot be read."""
    hidden = await restricted_namespaces_hidden_from(org)
    if hidden == ["*"]:
        return hidden
    labelled = await namespace_labels.hidden_names(current_auth(), org)
    return sorted({*hidden, *labelled}) if labelled else hidden


async def restricted_hidden(org: str) -> tuple[list[str], bool]:
    """(`restricted_namespaces_hidden_from`'s list, whether a grant among them could not
    be read), for a caller that answers differently when it could not tell."""
    from server.auth.authz import restricted_verdict
    from server.observability import degradations
    from server.operations.base import Role

    auth = current_auth()
    if auth is None:
        return [], False
    try:
        names = directory().restricted_code_namespaces(org)
        names |= set(await directory().restricted_set(org))
    except ClassificationUnavailable:
        # Cannot tell which are restricted: the rollup gets no filter it can
        # trust, so the caller must see nothing of the org's namespaces, and
        # the request that hid it all is the server's (fail_closed).
        note_answered_unverified()
        return ["*"], False
    # A listing the caller did not scope: a namespace left out does not mark the request
    # the server's, and one whose grant could not be read is noted.
    hidden, unverified = [], False
    for ns in sorted(names):
        verdict = await restricted_verdict(auth, Role.VIEWER, org, ns)
        unverified |= verdict is None
        if not verdict:
            hidden.append(ns)
    if unverified:
        degradations.partial("identity", "restricted_unverified")
    return hidden, unverified


# The terms of an org scope's ClickHouse filter over `column`, each named by its
# parameters: `OrgScopeFilter.pg_terms` renders the filters built of them alone.
def _member_sql(column: str) -> str:
    return f" AND {column} IN {{ns_list:Array(String)}}"


def _collections_sql(column: str) -> str:
    return (
        f" AND (NOT startsWith({column}, {{col_prefix:String}})"
        f" OR {column} IN {{col_readable:Array(String)}})"
    )


def _not_reserved_sql(column: str) -> str:
    return f" AND {not_reserved_sql(column)}"


def _audience_sql(column: str, allowed: Sequence[str]) -> tuple[str, dict[str, list[str]]]:
    term, bound = one_of(column, allowed, "aud_ns")
    return f" AND {term}", bound


def _hidden_sql(column: str, hidden: Sequence[str]) -> tuple[str, dict[str, list[str]]]:
    term, bound = none_of(column, hidden, "ns_hidden")
    return f" AND {term}", bound


async def readable_collections(org: str) -> list[str] | None:
    """The collections of `org` the current caller can read; None with auth disabled and
    for a platform admin, who read every collection."""
    from server.auth import sharing
    from server.operations.base import Role

    auth = current_auth()
    if auth is None or auth.has_role(Role.PLATFORM_ADMIN):
        return None
    return await sharing.readable(auth, org)


async def collection_clause(org: str, column: str = "namespace") -> tuple[str, dict[str, Any]]:
    """A WHERE fragment that leaves out every collection of `org` the current
    caller cannot read: by prefix, so it names only the readable ones. Empty
    with auth disabled and for a platform admin, who read every collection."""
    return collections_where(await readable_collections(org), column)


def collections_where(
    readable: list[str] | None, column: str = "namespace"
) -> tuple[str, dict[str, Any]]:
    """`collection_clause`'s fragment for the `readable_collections` it read."""
    if readable is None:
        return "", {}
    return (
        _collections_sql(column),
        {"col_prefix": COLLECTION_PREFIX, "col_readable": readable},
    )


@dataclass(frozen=True)
class OrgScopeFilter:
    """Resolved org-wide read scope for the current caller.

    ``accessible=False`` → the caller may read none of the org's namespaces
    (none in scope, or classification unreadable); return empty.
    Otherwise append ``where`` + ``params``; every filter `resolve_org_scope`
    returns, the widest included, leaves out the mirrors. ``names`` are the
    namespaces a member's scope lists, exactly those its filter admits, None for a
    scope that admits the org but for its exclusions. ``hidden`` are the namespaces an
    org-wide scope leaves out by name, the list its ``ns_hidden`` parameters bind.
    ``audience`` are the namespaces the request's narrowed audience reads, the list an
    org-wide scope's ``aud_ns`` parameters bind; None under no audience.

    A filter for a labelled table (``labelled=True``) holds the label scope's condition
    in place of its namespace term (`label_scope.namespaces_sql` of ``label``), and
    ``key`` the same filter over the namespace names alone (`label_scope.key_sql`),
    which reads no label column. ``key`` is None for an unlabelled filter, whose
    ``names_where`` is ``where``.
    """

    accessible: bool
    where: str
    params: dict[str, Any]
    names: tuple[str, ...] | None = None
    hidden: tuple[str, ...] = ()
    audience: tuple[str, ...] | None = None
    label: LabelScope | None = None
    key: str | None = None

    def collections(self) -> list[str]:
        """The collections the filter admits, as its collection term binds them
        (`collections_where`). A ValueError for a filter with no such term, which admits
        every collection (a platform admin, auth off) or none outside its member list."""
        if "col_prefix" not in self.params:
            raise ValueError("collections: the org scope has no collection term")
        return list(self.params["col_readable"])

    @property
    def names_where(self) -> str:
        """The filter over namespace names alone: ``key``, else ``where``."""
        return self.where if self.key is None else self.key

    def pg_terms(self, bind: Callable[[Any], str]) -> list[str]:
        """The same scope as Postgres terms over `namespace`, for a read of rows Postgres
        holds: `bind` binds a value and returns its placeholder. A ValueError unless
        `where` is exactly the ClickHouse filter of these terms over `namespace`
        (`resolve_org_scope`'s default column), so a term added to the filter, or a filter
        over another column, refuses the read rather than widening it. A labelled filter's
        namespace part is the label scope's Postgres condition over the head's `row`."""
        if "ns_list" in self.params:
            where = _member_sql("namespace")
            terms = [f"namespace = ANY({bind(self.params['ns_list'])}::text[])"]
        elif self.label is not None and self.label.targets is not None:
            where = " AND " + label_scope.namespaces_sql(self.label, {})
            terms = [label_scope.pg_namespaces(self.label, bind)]
        else:
            where, terms = "", []
            if "col_prefix" in self.params:
                where += _collections_sql("namespace")
                prefix, readable = (
                    bind(self.params["col_prefix"]),
                    bind(self.params["col_readable"]),
                )
                terms.append(
                    f"(NOT starts_with(namespace, {prefix}::text) "
                    f"OR namespace = ANY({readable}::text[]))"
                )
            if self.label is None:
                where += _not_reserved_sql("namespace")
                terms.append(NOT_RESERVED_PG)
            else:
                where += " AND " + label_scope.namespaces_sql(self.label, {})
                terms.append(label_scope.pg_namespaces(self.label, bind))
            if self.hidden:
                where += _hidden_sql("namespace", self.hidden)[0]
                terms.append(f"NOT (namespace = ANY({bind(list(self.hidden))}::text[]))")
            if self.audience is not None:
                where += _audience_sql("namespace", self.audience)[0]
                terms.append(f"namespace = ANY({bind(list(self.audience))}::text[])")
        if where != self.where:
            raise ValueError("pg_terms: the org scope's filter holds a term it does not render")
        return terms


async def rollup_member_namespaces(org: str, *, shares: list[str] | None = None) -> list[str]:
    """`resolve_my_namespaces`, sorted, for an org-wide rollup's scope, with the `shares`
    the caller read already. One that comes back empty because a read failed is the
    request's answer refused, so it marks the request the server's, as an admin's `*`
    scope does."""
    reset()
    ns_list = sorted(await resolve_my_namespaces(org, shares=shares))
    if not ns_list:
        refused_unverified()
    return ns_list


def _wildcard_claim(auth: AuthInfo, org: str) -> bool:
    """Whether `auth`'s `*` claim in `org` covers every repository it does not name, as
    the gate takes it. A delegated token's does not: the gate admits it to a repository
    only through its creator's grant or the repository's org-wide readability
    (`authz._check_delegated`)."""
    return not auth.creator and "*" in auth.namespaces and auth.org in ("*", org)


def _reads_repository_unasked(auth: AuthInfo, org: str, ns: str) -> bool:
    """Whether an org-wide read by `auth` shows the repository `ns` of `org` without the
    gate being asked: a platform admin's, whose repository reads the gate admits whatever
    its claim (`authz._standard_code_read`), and a `*` claim's of `org` where the claim
    does not also name `ns` (`_wildcard_claim`). A claim that names a namespace is capped
    at the subject's live grant there (`authz.claim_cap`), so the gate decides it."""
    from server.auth.authz import names_namespace
    from server.operations.base import Role

    if auth.has_role(Role.PLATFORM_ADMIN):
        return True
    return _wildcard_claim(auth, org) and not names_namespace(auth, org, ns)


async def repositories_hidden(auth: AuthInfo, org: str) -> list[str]:
    """The repositories of `org` an org-wide view that `auth` holds by an org admin's own
    reach leaves out, as the gate does (`authz.org_reach` covers no repository): every one
    its claim, a grant or org-wide readability does not admit. Of a `*` claim's
    (`_wildcard_claim`) only one it names whose grant is not live can be left out
    (`authz.claim_cap`, from the cached grant map), so only those are looked up in the
    registry. `["*"]` when the repository registry cannot be read."""
    from server.auth.authz import CachedGate, claim_cap
    from server.operations.base import Role

    if auth.has_role(Role.PLATFORM_ADMIN):
        return []
    try:
        if _wildcard_claim(auth, org):
            capped = [ns for ns in named_claims(auth, org) if await claim_cap(auth, org, ns) == 0]
            names = [
                ns
                for ns in capped
                if await directory().is_repository(org, ns, self_service_off_too=True)
            ]
        else:
            names = list(await directory().repositories(org))
    except ClassificationUnavailable:
        note_answered_unverified()
        return ["*"]
    gate = CachedGate(auth, org)  # a repository's answer is the token's without its reach
    return [ns for ns in sorted(names) if not await gate.admits_without_reach(ns, Role.VIEWER)]


async def org_wide_read_hidden(org: str) -> list[str]:
    """What an org-wide read by the current caller leaves out by name: the restricted
    namespaces hidden from it (`restricted_namespaces_hidden_from`), the repositories
    its reach does not cover (`repositories_hidden`) and the namespaces whose default label
    the request does not hold (`namespace_labels.hidden_names`), sorted; `["*"]` when
    either of the first two cannot be told. A user or speaker erasure's own check keeps
    the repositories: deleting a person's rows reads none of them. Raises
    `LabelStateUnavailable` when the label state cannot be read."""
    hidden = await restricted_namespaces_hidden_from(org)
    auth = current_auth()
    if hidden == ["*"] or auth is None:
        return hidden
    repositories = await repositories_hidden(auth, org)
    if repositories == ["*"]:
        return ["*"]
    return sorted({*hidden, *repositories, *await namespace_labels.hidden_names(auth, org)})


async def org_wide_read_shows(gate: CachedGate, ns: str) -> bool | None:
    """Whether an org-wide read by `gate.auth` shows `ns`, decided for that one name as
    `org_wide_read_hidden` decides the whole org: a restricted namespace only where the
    restricted gate admits a viewer, a namespace with a default label only where the
    request holds every namespace the label names, a repository only where the token
    without its own reach is admitted or it `_reads_repository_unasked`. None when a grant,
    a label namespace's reach included, or the restricted set could not be read. Inside
    any handler that calls it, a status read too, a labelled name it shows keeps its
    viewer checks for the call's stored answer (`namespace_labels.admits`). Raises
    `ClassificationUnavailable` when the repository registry cannot be read and
    `BackendUnavailableError` when a grant map or the label state cannot."""
    from server.auth import sharing
    from server.auth.authz import restricted_verdict
    from server.operations.base import Role

    org = gate.org
    try:
        restricted = await directory().is_restricted(org, ns)
        if restricted:
            verdict = await restricted_verdict(gate.auth, Role.VIEWER, org, ns)
            if not verdict:
                return verdict
    except ClassificationUnavailable:
        return None
    # A collection is erased though not read: a viewer check of its own name refuses. A
    # restricted name is kept itself, so a repeat asks its grant and claim as this read did.
    keep: namespace_labels.LabelKeep = "labels"
    if not sharing.is_collection(ns):
        keep = "namespace" if restricted else "labels_or_namespace"
    held = await namespace_labels.admits(gate.auth, org, ns, keep=keep)
    if not held:
        return held
    if _reads_repository_unasked(gate.auth, org, ns):
        return True
    if not await directory().is_repository(org, ns, self_service_off_too=True):
        return True
    return await gate.admits_without_reach(ns, Role.VIEWER)


async def every_namespace_scope(
    org: str, *, column: str = "namespace", labelled: bool = False
) -> OrgScopeFilter:
    """WHERE fragment for a caller that reads every namespace of `org`
    (`reads_every_namespace`): all of them EXCEPT the restricted namespaces
    it holds no grant + claim for, the repositories an org admin's reach
    leaves out and the namespaces whose default label the request does not hold
    (`org_wide_read_hidden`), the namespaces its claim names that the gate refuses (a
    claim capped at a revoked grant), the collections it cannot read, and every mirror,
    code store and derived shadow. A read of a labelled table (`labelled`) takes the label
    scope's org-wide condition for its namespace term."""
    hidden = await org_wide_read_hidden(org)
    if hidden == ["*"]:
        return OrgScopeFilter(accessible=False, where="", params={})
    auth = current_auth()
    if auth is not None:
        named = named_claims(auth, org)
        refused = set(named) - set(await readable_named_claims(auth, org))
        hidden = sorted(set(hidden) | refused)
    where, params = await collection_clause(org, column)
    scope = await _org_wide(org, where, params, column, hidden, labelled=labelled)
    return await _for_audience(org, scope, column)


async def _org_wide(
    org: str,
    head: str,
    params: dict[str, Any],
    column: str,
    hidden: Sequence[str],
    *,
    labelled: bool,
) -> OrgScopeFilter:
    """An org-wide filter: `head` (bound in `params`), its namespace term (the reserved
    names left out, or for a labelled table the label scope's org-wide condition), and
    the names `hidden` leaves out."""
    label = await label_scope.scope(org, None) if labelled else None
    if label is None:
        where = key = head + _not_reserved_sql(column)
    else:
        where = f"{head} AND {label_scope.namespaces_sql(label, params, column=column)}"
        key = f"{head} AND {label_scope.key_sql(label, params, column=column)}"
    if hidden:
        term, bound = _hidden_sql(column, hidden)
        where, key = where + term, key + term
        params.update(bound)
    return OrgScopeFilter(
        accessible=True,
        where=where,
        params=params,
        hidden=tuple(hidden),
        label=label,
        key=None if label is None else key,
    )


def flat_star_claim(auth: AuthInfo) -> bool:
    """Whether `auth`'s `*` claim covers every namespace of its org with its roles, as the
    gate takes it: a flat token's, not a scoped one's, whose role map the gate reads
    instead, nor a delegated one's, which the gate admits only where its creator holds a
    live grant (`authz._check_delegated`)."""
    return "*" in auth.namespaces and not auth.has_ns_roles() and not auth.creator


def reads_past_claims(auth: AuthInfo) -> bool:
    """Whether the gate admits `auth` in its own org past the namespaces its claim names
    and its grants: a platform or org admin's own reach there (`authz.own_reach`), or a
    flat `*` claim (`flat_star_claim`) in a tenant org (not blank, `-` or `*`). A
    restricted namespace and a collection keep their own gates either way, and an org
    admin's reach covers no repository. `/v1/whoami` answers it, so the dashboard opens a
    link to such a namespace."""
    from server.auth.authz import own_reach
    from server.core.cell import ORG_FREE

    return own_reach(auth, auth.org) or (flat_star_claim(auth) and auth.org not in ORG_FREE)


def reads_every_namespace(auth: AuthInfo, org: str) -> bool:
    """Whether `auth` reads `org` whole, but for the restricted namespaces it holds no
    grant for and, by an org admin's reach, the repositories it does not read
    (`every_namespace_scope`): a platform admin, an org admin whose own authority reaches
    past its claim in `org` (`authz.org_reach`), or an org admin of `org` whose claim is
    `*`, but a delegated token: whatever its claim, the gate admits it only where its
    creator holds a live grant, or to a repository readable org-wide
    (`authz._check_delegated`), so it reads as a member does.

    An org admin administers its own org; only a platform admin spans orgs. A platform
    admin and an org admin's own token read the org whole whatever their claim, as the
    gate admits them: a dashboard session lists only the person's own namespaces
    (`login._identity_from_rows`). A token scoped to namespaces reads as a member does,
    whatever its flat roles and claim, as the gate reads its role on a namespace from its
    map."""
    from server.auth.authz import org_reach
    from server.operations.base import Role

    return (
        auth.has_role(Role.PLATFORM_ADMIN)
        or org_reach(auth, org)
        or (flat_star_claim(auth) and auth.has_role(Role.ORG_ADMIN) and auth.org == org)
    )


async def resolve_org_scope(
    org: str, *, column: str = "namespace", labelled: bool = False
) -> OrgScopeFilter:
    """WHERE fragment scoping an org-wide read to the namespaces the caller
    may see. A caller that reads the org whole (`reads_every_namespace`) gets
    `every_namespace_scope`'s exclusions, the auth-off path every namespace but the
    reserved names;
    everyone else is constrained to `resolve_my_namespaces`,
    and a caller with no accessible namespaces yields ``accessible=False`` to
    short-circuit. A read of a labelled or dependent table passes `labelled`: its
    namespace term is then the label scope's condition (`label_scope.namespaces_sql`), and
    ``key`` the filter over names alone; any other table keeps the plain filter, since
    the condition names label columns only such a table holds.

    Single source of truth for the privacy filter shared by the org-wide
    rollup ops — a bug here leaks one tenant's data to another. The
    exclusion (``ns_hidden``) and the inclusion (``ns_list``) bind different
    param names, so equal lists never read as the same scope. Under the request's
    narrowed audience (`reach`) a member's list is the gate's, which keeps only what the
    audience reads, and every other scope gains the audience's inclusion term
    (``aud_ns``).
    """
    auth = current_auth()
    # Unscoped only where no context is bound; a bound one takes the role or member branch
    # below.
    if auth is None:
        unscoped = await _org_wide(org, "", {}, column, (), labelled=labelled)
        return await _for_audience(org, unscoped, column)
    if reads_every_namespace(auth, org):
        return await every_namespace_scope(org, column=column, labelled=labelled)
    ns_list = await rollup_member_namespaces(org)
    if not ns_list:
        return OrgScopeFilter(accessible=False, where="", params={})
    if not labelled:
        return OrgScopeFilter(
            accessible=True,
            where=_member_sql(column),
            params={"ns_list": ns_list},
            names=tuple(ns_list),
        )
    return await labelled_scope(org, ns_list, column=column)


async def labelled_scope(
    org: str, namespaces: Sequence[str], *, column: str = "namespace"
) -> OrgScopeFilter:
    """The labelled filter of a read bounded to `namespaces`, each one the caller was
    admitted on: the label scope's condition over them (`label_scope.namespaces_sql`) in
    place of a namespace term, and ``key`` the filter over their names alone. An empty
    list is an inaccessible scope, never an unbounded one."""
    if not namespaces:
        return OrgScopeFilter(accessible=False, where="", params={})
    label = await label_scope.scope(org, namespaces)
    params: dict[str, Any] = {}
    where = " AND " + label_scope.namespaces_sql(label, params, column=column)
    key = " AND " + label_scope.key_sql(label, params, column=column)
    return OrgScopeFilter(
        accessible=True, where=where, params=params, names=tuple(namespaces), label=label, key=key
    )


async def _for_audience(org: str, scope: OrgScopeFilter, column: str) -> OrgScopeFilter:
    """`scope`, an org-wide filter, with the request's narrowed audience's inclusion term,
    noted as a cut no one listed; inaccessible when the audience reads nothing. `scope`
    as it is under no audience."""
    bound = reach.current()
    if not scope.accessible or bound is None or not bound.narrowed:
        return scope
    allowed = sorted(await reach.audience_namespaces(org, bound.audience))
    reach.note_unlisted()
    if not allowed:
        return OrgScopeFilter(accessible=False, where="", params={})
    term, params = _audience_sql(column, allowed)
    return OrgScopeFilter(
        accessible=True,
        where=scope.where + term,
        params={**scope.params, **params},
        hidden=scope.hidden,
        audience=tuple(allowed),
        label=scope.label,
        key=None if scope.key is None else scope.key + term,
    )


async def admitted(scope: OrgScopeFilter, names: Sequence[str]) -> list[str]:
    """Those of `names` that `scope` (a `resolve_org_scope` filter on the column
    `namespace`) admits, sorted: the filter's one spelling over names alone
    (`OrgScopeFilter.names_where`) applied to the names bound as an array, one statement
    per parameter's worth of names, reading no table. For a rollup whose rows a store
    other than ClickHouse holds."""
    from server.core.ch import get_client

    if not scope.accessible:
        return []
    kept: list[str] = []
    for part in chunks(sorted(set(names))):
        rows = await get_client().query_all(
            "SELECT namespace FROM (SELECT arrayJoin({admit_names:Array(String)}) AS namespace) "
            f"WHERE 1 = 1{scope.names_where} ORDER BY namespace",
            params={**scope.params, "admit_names": part},
        )
        kept += [str(r["namespace"]) for r in rows]
    return kept


__all__ = [
    "OrgScopeFilter",
    "admitted",
    "current_auth",
    "current_auth_var",
    "delegated_candidates",
    "every_namespace_scope",
    "flat_star_claim",
    "labelled_scope",
    "listing_hidden_from",
    "named_claims",
    "org_wide_read_hidden",
    "org_wide_read_shows",
    "readable_collections",
    "readable_named_claims",
    "reads_every_namespace",
    "reads_past_claims",
    "resolve_my_namespaces",
    "resolve_org_scope",
    "restricted_hidden",
    "repositories_hidden",
    "restricted_namespaces_hidden_from",
    "rollup_member_namespaces",
    "set_current_auth",
]
