"""An org's own sign-in connections against a real Postgres (server/auth/org_connections.py,
the org_oidc_connections migration), on a database of the test's own (LOOM_PG_DSN): a row
written and read back field by field, a change that keeps a blank secret and every field it
leaves out, the two unique keys told apart by their constraint names, an enabled connection
with no admin group refused, the serving index, the delete, the credential inventory's row
of each connection until `org.sso.delete`, and `loom secrets reseal` of the sealed
secret."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from server.auth import org_connections
from server.cli import secrets
from server.core import pg
from server.core.sealed_columns import STORED_PG
from server.core.secrets_at_rest import unseal
from server.settings import settings
from tests.integration._pg_database import own_database

pytestmark = pytest.mark.asyncio

ISSUER = "https://idp.acme.example"
# A change that names none of these keeps each.
_KEPT = dict.fromkeys(("issuer", "client_id", "email_domains", "jit_role", "admin_group"))


@pytest.fixture
async def dsn(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[str]:
    async with own_database() as target:
        monkeypatch.setattr(settings, "pg_dsn", target)
        monkeypatch.setattr(settings, "storage_authority", "postgres")
        monkeypatch.setattr(settings, "cell", "")
        monkeypatch.setattr(settings, "org_host_suffix", "orgs.example.test")
        org_connections._STORE.cache.clear()
        org_connections._STORE.index._reset_for_tests(None, read_age_s=None, due_in_s=0)
        try:
            yield target
        finally:
            org_connections._STORE.cache.clear()
            org_connections._STORE.index._reset_for_tests(None, read_age_s=None, due_in_s=0)
            await pg.close_pool()


async def _write(org: str = "acme", connection_id: str = "", **kw: object) -> object:
    fields: dict[str, object] = {
        "issuer": ISSUER,
        "client_id": "acme-client",
        "client_secret": "s3cret",
        "email_domains": ["acme.example"],
        "jit_role": "writer",
        "admin_group": "acme-admins",
        "enabled": True,
    }
    return await org_connections.write(org, connection_id, **(fields | kw))  # type: ignore[arg-type]


async def test_a_connection_is_written_read_back_and_changed(dsn: str) -> None:
    written = await _write()
    assert isinstance(written, org_connections.Connection)
    (read,) = await org_connections.rows("acme")
    assert read == written
    assert (read.org, read.issuer, read.client_id, read.email_domains) == (
        "acme",
        ISSUER,
        "acme-client",
        ("acme.example",),
    )
    assert (read.jit_role, read.admin_group, read.enabled, read.version) == (
        "writer",
        "acme-admins",
        True,
        1,
    )
    assert read.client_secret_sealed != "s3cret"
    assert unseal(org_connections.SECRET_PURPOSE, read.client_secret_sealed) == "s3cret"
    assert await org_connections.serving("acme") == read
    assert await org_connections.sso_only("acme")

    changed = await _write(
        connection_id=read.connection_id, client_secret="", jit_role="viewer", enabled=False
    )
    assert isinstance(changed, org_connections.Connection)
    assert (changed.version, changed.jit_role, changed.enabled) == (2, "viewer", False)
    assert changed.client_secret_sealed == read.client_secret_sealed  # a blank one kept it
    assert await org_connections.serving("acme") is None
    assert not await org_connections.sso_only("acme")
    # Enabled again naming nothing else: every other field is as it was.
    again = await _write(connection_id=read.connection_id, client_secret="", enabled=True, **_KEPT)
    assert again == org_connections.Connection(
        **{**vars(changed), "enabled": True, "version": 3}  # type: ignore[arg-type]
    )
    assert await _write(connection_id="7d1d0a51-0000-4000-8000-000000000000") is None
    assert await _write(connection_id="not-a-uuid") is None


async def test_the_unique_keys_are_told_apart(dsn: str) -> None:
    await _write()
    with pytest.raises(org_connections.Taken) as same_issuer:
        await _write(client_id="other")
    assert same_issuer.value.issuer
    with pytest.raises(org_connections.Taken) as second_enabled:
        await _write(issuer="https://idp2.acme.example")
    assert not second_enabled.value.issuer
    # A second, disabled connection, and another org's same issuer, are fine.
    assert await _write(issuer="https://idp2.acme.example", enabled=False) is not None
    assert await _write(org="beta") is not None
    assert len(await org_connections.rows("acme")) == 2
    assert await org_connections.closed_orgs() == {"acme", "beta"}


async def test_an_enabled_connection_needs_an_admin_group(dsn: str) -> None:
    with pytest.raises(org_connections.NoAdminGroup):
        await _write(admin_group="")
    off = await _write(admin_group="", enabled=False)
    assert isinstance(off, org_connections.Connection)
    with pytest.raises(org_connections.NoAdminGroup):  # enabled later, still with none
        await _write(connection_id=off.connection_id, client_secret="", enabled=True, **_KEPT)
    on = await _write(org="beta")
    assert isinstance(on, org_connections.Connection)
    with pytest.raises(org_connections.NoAdminGroup):  # its group cleared while enabled
        await _write(
            "beta",
            on.connection_id,
            client_secret="",
            enabled=None,
            **(_KEPT | {"admin_group": ""}),
        )
    assert await org_connections.rows("acme") == (off,)
    assert await org_connections.rows("beta") == (on,)


async def test_delete_removes_the_row(dsn: str) -> None:
    written = await _write()
    assert isinstance(written, org_connections.Connection)
    # The delete answers the id as stored, the issuer and the client id of the row it removed,
    # whatever spelling of the id the call typed.
    typed = written.connection_id.replace("-", "").upper()
    removed = (written.connection_id, ISSUER, "acme-client")
    assert await org_connections.delete("acme", typed) == removed
    assert await org_connections.delete("acme", written.connection_id) is None
    assert await org_connections.delete("acme", "not-a-uuid") is None
    assert await org_connections.rows("acme") == ()
    assert await org_connections.closed_orgs() == frozenset()


async def test_each_connection_is_listed_until_it_is_deleted(
    dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """credentials.list lists each sign-in connection of the org by its issuer, an enabled
    one with its `sign_in` use and a disabled one with none, never its secret, and
    org.sso.delete takes it out of the list."""
    from server.auth.context import set_current_auth
    from server.identity.api.models_credentials import CredentialsListInput
    from server.identity.api.models_org_sso import OrgSsoDeleteInput
    from server.identity.app.credentials import handle_credentials_list
    from server.identity.app.org_sso import handle_delete

    monkeypatch.setattr(settings, "auth_required", False)
    set_current_auth(None)
    enabled = await _write()
    disabled = await _write(issuer="https://idp2.acme.example", enabled=False)
    assert isinstance(enabled, org_connections.Connection)
    assert isinstance(disabled, org_connections.Connection)

    async def listed() -> dict[str, list[tuple[str, str]]]:
        out = await handle_credentials_list(
            CredentialsListInput(org="acme", kinds=["sign_in_connection"])
        )
        text = out.model_dump_json()
        assert "s3cret" not in text
        assert enabled.client_secret_sealed[:12] not in text
        for row in out.credentials:
            assert (row.org, row.owner_scope, row.held_by, row.root) == (
                "acme",
                "org",
                "loom",
                "sealing",
            )
            assert row.age_days == 0 and row.holder is None
        return {row.scope[0]: [(u.kind, u.name) for u in row.uses] for row in out.credentials}

    assert await listed() == {
        ISSUER: [("sign_in", enabled.connection_id)],
        "https://idp2.acme.example": [],
    }
    gone = await handle_delete(OrgSsoDeleteInput(org="acme", connection_id=enabled.connection_id))
    assert gone.deleted
    assert await listed() == {"https://idp2.acme.example": []}


async def test_reseal_seals_the_secret_again_under_the_new_root(
    dsn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    written = await _write()
    assert isinstance(written, org_connections.Connection)
    monkeypatch.setattr(settings, "sealing_secret_previous", settings.sealing_secret)
    monkeypatch.setattr(settings, "sealing_secret", "replacement-sealing-root-long-enough-0123")
    key = "loom.org_oidc_connections.client_secret_sealed"
    # `reseal_postgres` answers a count for each `STORED_PG` column: none of the others
    # holds a value in this database.
    others = {f"{c.table}.{c.column}": 0 for c in STORED_PG}
    assert key in others
    assert await secrets.reseal_postgres(dry_run=False) == ({**others, key: 1}, {})
    monkeypatch.setattr(settings, "sealing_secret_previous", "")
    sealed = await pg.fetchval(
        "SELECT client_secret_sealed FROM loom.org_oidc_connections WHERE org = $1", "acme"
    )
    assert sealed != written.client_secret_sealed
    assert unseal(org_connections.SECRET_PURPOSE, sealed, warn=False) == "s3cret"
    assert await secrets.reseal_postgres(dry_run=False) == ({**others, key: 0}, {})
