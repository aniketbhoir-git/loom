"""The client credentials a mapped profile's upstream is read with: what the worker sends
to the token endpoint, when it mints again, what a refusal there ends the turn with, the
one retry after a 401, and that no secret leaves in a request, an error or a log line.
No test sends a request over the network."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import copy
import ipaddress
import json
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote_plus

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from loom_source_worker._syntax import ProfileRefused
from loom_source_worker.client_credentials import ClientCredentials, TokenSource
from loom_source_worker.readers.http_mapped import HttpSite
from loom_source_worker.service_backend import Upstream, parse_profile
from loom_source_worker.sync import SyncLimits, run_turn
from loom_source_worker.sync_types import ReaderError
from loom_source_worker.upstream_http import PinnedOrigin
from mapped_fakes import DIGEST, HTTP_MAPPING, ORIGIN, Bound, Origin, PagesApi, bound_to
from turn_fakes import Loom

TOKEN_URL = "https://login.example.com/oauth2/token"
CLIENT = "acme-reader"
SECRET = "s3cret-acme-client-value"


def _soon() -> float:
    return asyncio.get_running_loop().time() + 30


def _secret_file(directory: Path, value: str = SECRET) -> Path:
    path = directory / "client-secret"
    if path.exists():
        path.chmod(0o600)
    path.write_text(value + "\n")
    os.chmod(path, 0o400)
    return path


def _key_file(directory: Path) -> tuple[Path, ec.EllipticCurvePublicKey]:
    key = ec.generate_private_key(ec.SECP256R1())
    path = directory / "client-key.pem"
    path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    os.chmod(path, 0o400)
    return path, key.public_key()


class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


class _Login:
    """The token endpoint at `TOKEN_URL` and the upstream at `ORIGIN`, one transport.
    Each mint answers the next of `tokens` for `expires_in` seconds; `refusal`, when
    set, answers every mint instead. `api` answers the upstream's requests."""

    def __init__(self, *tokens: str, expires_in: int | str | None = 3600) -> None:
        self.tokens = list(tokens)
        self.expires_in = expires_in
        self.refusal: httpx.Response | None = None
        self.api: Callable[[httpx.Request], httpx.Response] = PagesApi(["one", "two"])
        self.site = Origin(self._answer)
        self.mints: list[httpx.Request] = []

    def _answer(self, request: httpx.Request) -> httpx.Response:
        if request.headers["host"] != "login.example.com":
            return self.api(request)
        assert request.url.path == "/oauth2/token" and request.method == "POST"
        self.mints.append(request)
        if self.refusal is not None:
            return self.refusal
        grant: dict[str, Any] = {"access_token": self.tokens.pop(0), "token_type": "Bearer"}
        if self.expires_in is not None:
            grant["expires_in"] = self.expires_in
        return httpx.Response(200, json=grant)

    def source(self, credentials: ClientCredentials, clock: _Clock | None = None) -> TokenSource:
        return TokenSource(
            credentials,
            transport=self.site,
            resolve=self.site.resolve,
            now=clock or _Clock(),
            wall=lambda: 1_800_000_000.0,
        )


def _form(request: httpx.Request) -> dict[str, str]:
    assert request.headers["content-type"] == "application/x-www-form-urlencoded"
    return {key: value for key, (value,) in parse_qs(request.content.decode()).items()}


def _basic(request: httpx.Request) -> tuple[str, str]:
    scheme, encoded = request.headers["authorization"].split(" ")
    assert scheme == "Basic"
    client, secret = base64.b64decode(encoded).decode().split(":")
    return unquote_plus(client), unquote_plus(secret)


def _secret_block(directory: Path, **changed: Any) -> dict[str, Any]:
    return {
        "kind": "client_secret",
        "token_url": TOKEN_URL,
        "client_id": CLIENT,
        "secret_file": str(_secret_file(directory)),
        "scope": "pages.read",
        **changed,
    }


async def test_a_client_secret_is_read_again_at_each_mint(tmp_path: Path) -> None:
    """Fails when the secret is not sent as the client's Basic authorization, is read
    once and kept, or the form asks for another grant or scope."""
    login = _Login("tok-1", "tok-2")
    clock = _Clock()
    tokens = login.source(ClientCredentials(**_secret_block(tmp_path)), clock)

    assert await tokens(_soon()) == "tok-1"
    _secret_file(tmp_path, "rotated-acme-value")
    clock.t += 3600
    assert await tokens(_soon()) == "tok-2"

    first, second = login.mints
    assert _form(first) == {"grant_type": "client_credentials", "scope": "pages.read"}
    assert _basic(first) == (CLIENT, SECRET)
    assert _basic(second) == (CLIENT, "rotated-acme-value")
    assert first.headers["accept"] == "application/json"


@pytest.mark.parametrize(
    ("expires_in", "kept_s"),
    [(3600, 3300), (600, 480), ("600", 480), (None, 240)],
)
async def test_a_token_is_minted_again_before_it_expires(
    tmp_path: Path, expires_in: int | str | None, kept_s: int
) -> None:
    """Fails when a token is kept past its expiry less the refresh margin, or past a
    fifth of a shorter life before its end, or is minted again while it is fresh, or when
    a life written as a decimal string, as some token endpoints write it, is refused."""
    login = _Login("tok-1", "tok-2", expires_in=expires_in)
    clock = _Clock()
    tokens = login.source(ClientCredentials(**_secret_block(tmp_path)), clock)

    assert await tokens(_soon()) == "tok-1"
    clock.t += kept_s - 1
    assert await tokens(_soon()) == "tok-1"
    clock.t += 1
    assert await tokens(_soon()) == "tok-2"
    assert len(login.mints) == 2


async def test_a_mint_that_fails_for_now_keeps_the_token_until_it_expires(tmp_path: Path) -> None:
    """Fails when a mint at the refresh point that the token endpoint fails for now ends
    the call while the token held has not expired, when the endpoint is asked again at
    each call meanwhile rather than halfway to the expiry, or when an expired token, or
    one whose client the endpoint refused, is answered."""
    login = _Login("tok-1", "tok-2", "tok-3")
    clock = _Clock()
    tokens = login.source(ClientCredentials(**_secret_block(tmp_path)), clock)
    assert await tokens(_soon()) == "tok-1"

    login.refusal = httpx.Response(503)
    clock.t += 3300
    assert await tokens(_soon()) == "tok-1"
    clock.t += 149
    assert await tokens(_soon()) == "tok-1"
    assert len(login.mints) == 2
    clock.t += 151
    with pytest.raises(ReaderError, match="^upstream_unavailable$"):
        await tokens(_soon())
    login.refusal = None
    assert await tokens(_soon()) == "tok-2"

    login.refusal = httpx.Response(401, json={"error": "invalid_client"})
    clock.t += 3300
    with pytest.raises(ReaderError, match="^reconnect_required$"):
        await tokens(_soon())


async def test_a_refresh_the_token_endpoint_never_answers_keeps_the_token(
    tmp_path: Path,
) -> None:
    """Fails when a mint at the refresh point that the token endpoint never answers spends
    the call's whole time and ends it `timeout` while the token held has not expired, or
    is tried again at the next call rather than halfway to the expiry."""
    login = _Login("tok-1", "tok-2")
    clock = _Clock()
    tokens = login.source(ClientCredentials(**_secret_block(tmp_path)), clock)
    assert await tokens(_soon()) == "tok-1"

    login.site.hangs = True
    clock.t += 3300
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 1
    assert await tokens(deadline) == "tok-1"
    assert loop.time() < deadline and len(login.site.requests) == 2

    login.site.hangs = False
    clock.t += 149
    assert await tokens(_soon()) == "tok-1"
    assert len(login.site.requests) == 2


async def test_a_token_that_expires_within_half_a_call_leaves_the_mint_the_whole_call(
    tmp_path: Path,
) -> None:
    """Fails when a mint is cut at half the call while the token held expires before that
    half ends: a token endpoint slower than half a call then never answers in time, and
    the call ends `timeout` past the expiry."""
    login = _Login("tok-1", "tok-2")
    loop = asyncio.get_running_loop()
    offset = [0.0]
    tokens = TokenSource(
        ClientCredentials(**_secret_block(tmp_path)),
        transport=login.site,
        resolve=login.site.resolve,
        now=lambda: loop.time() + offset[0],
        wall=lambda: 1_800_000_000.0,
    )
    assert await tokens(_soon()) == "tok-1"

    answer = login.site.handle_async_request

    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.6)  # past half of the call's second
        return await answer(request)

    login.site.handle_async_request = slow  # type: ignore[method-assign]
    offset[0] += 3600 - 0.2  # the token held expires within half the call
    assert await tokens(loop.time() + 1) == "tok-2"


async def test_concurrent_callers_share_one_mint(tmp_path: Path) -> None:
    login = _Login("tok-1", "tok-2")
    tokens = login.source(ClientCredentials(**_secret_block(tmp_path)))
    deadline = _soon()
    got = await asyncio.gather(*(tokens(deadline) for _ in range(8)))
    assert got == ["tok-1"] * 8 and len(login.mints) == 1


async def test_a_caller_queued_behind_a_mint_ends_by_its_own_deadline(tmp_path: Path) -> None:
    """Fails when a caller waits for another caller's mint past its own deadline."""
    login = _Login("tok-1")
    login.site.hangs = True
    tokens = login.source(ClientCredentials(**_secret_block(tmp_path)))
    loop = asyncio.get_running_loop()
    minting = asyncio.create_task(tokens(loop.time() + 30))
    await asyncio.sleep(0)  # the first caller holds the mint
    with pytest.raises(ReaderError, match="^timeout$"):
        async with asyncio.timeout(5):
            await tokens(loop.time() + 0.05)
    assert not minting.done() and len(login.site.requests) == 1
    minting.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await minting


async def test_a_signed_assertion_names_the_client_and_the_token_url(tmp_path: Path) -> None:
    """Fails when the assertion is not signed by the key file, names another issuer,
    subject or audience, lives longer than five minutes, carries no unique id, or the
    request sends a Basic authorization beside it."""
    key_file, public = _key_file(tmp_path)
    login = _Login("tok-1", "tok-2")
    credentials = ClientCredentials(
        kind="private_key_jwt",
        token_url=TOKEN_URL,
        client_id=CLIENT,
        key_file=str(key_file),
        key_id="key-2026",
        alg="ES256",
    )
    clock = _Clock()
    tokens = login.source(credentials, clock)
    await tokens(_soon())
    clock.t += 3600
    await tokens(_soon())

    forms = [_form(request) for request in login.mints]
    for request, form in zip(login.mints, forms, strict=True):
        assert "authorization" not in request.headers
        assert form["grant_type"] == "client_credentials" and form["client_id"] == CLIENT
        assert form["client_assertion_type"] == (
            "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"
        )
        assertion = form["client_assertion"]
        assert jwt.get_unverified_header(assertion)["kid"] == "key-2026"
        claims = jwt.decode(
            assertion,
            public,
            algorithms=["ES256"],
            audience=TOKEN_URL,
            issuer=CLIENT,
            options={"verify_exp": False, "verify_iat": False},
        )
        assert claims["sub"] == CLIENT and claims["exp"] - claims["iat"] == 300
    assert forms[0]["client_assertion"] != forms[1]["client_assertion"]
    first, second = (
        jwt.decode(f["client_assertion"], options={"verify_signature": False}) for f in forms
    )
    assert first["jti"] != second["jti"]


@pytest.mark.parametrize(
    ("answer", "code"),
    [
        (httpx.Response(401, json={"error": "invalid_client"}), "reconnect_required"),
        (httpx.Response(400, json={"error": "invalid_grant"}), "reconnect_required"),
        (httpx.Response(429, headers={"retry-after": "30"}), "rate_limited"),
        (httpx.Response(503, headers={"retry-after": "30"}), "rate_limited"),
        (httpx.Response(503), "upstream_unavailable"),
        (httpx.Response(302, headers={"location": "https://other.example.com/token"}), "protocol"),
        (httpx.Response(200, json={"access_token": "tok-1", "token_type": "mac"}), "protocol"),
        (
            httpx.Response(
                200, json={"access_token": "tok-1", "token_type": "bearer", "expires_in": "1e3"}
            ),
            "protocol",
        ),
        (httpx.Response(200, json={"access_token": "a b", "token_type": "bearer"}), "protocol"),
        (httpx.Response(200, text="<html>sign in</html>"), "protocol"),
        (
            httpx.Response(200, json={"access_token": "t" * 70_000, "token_type": "bearer"}),
            "protocol",
        ),
    ],
)
async def test_a_token_endpoint_answer_that_grants_none_keeps_its_class(
    tmp_path: Path, answer: httpx.Response, code: str
) -> None:
    """Fails when a refusal of the client is anything but a reconnect, a wait the
    endpoint asks for is anything but a rate limit, a redirect is followed, an answer
    with no bearer token is taken, or a refusal's code carries the endpoint's text."""
    login = _Login("tok-1")
    login.refusal = answer
    tokens = login.source(ClientCredentials(**_secret_block(tmp_path)))
    with pytest.raises(ReaderError) as refused:
        await tokens(_soon())
    assert (refused.value.code, str(refused.value)) == (code, code)
    assert refused.value.observation is None and refused.value.detail == ""
    assert len(login.mints) == 1


@pytest.mark.parametrize(
    ("address", "code"),
    [(ipaddress.IPv4Address("10.0.0.5"), "upstream_unavailable"), (None, "upstream_unavailable")],
)
async def test_a_token_endpoint_with_no_public_address_is_never_asked(
    tmp_path: Path, address: ipaddress.IPv4Address | None, code: str
) -> None:
    login = _Login("tok-1")

    async def resolve(host: str) -> ipaddress.IPv4Address | None:
        return address

    tokens = TokenSource(
        ClientCredentials(**_secret_block(tmp_path)), transport=login.site, resolve=resolve
    )
    with pytest.raises(ReaderError, match=f"^{code}$"):
        await tokens(_soon())
    assert login.site.requests == []


def _unreadable(directory: Path, fault: str) -> ClientCredentials:
    """Client credentials whose file is missing, readable by its group, or a key file
    that holds no key."""
    if fault == "empty_key":
        key_file = directory / "client-key.pem"
        key_file.write_text("-----BEGIN PRIVATE KEY-----\n...\n-----END PRIVATE KEY-----\n")
        os.chmod(key_file, 0o400)
        return ClientCredentials(
            kind="private_key_jwt", token_url=TOKEN_URL, client_id=CLIENT, key_file=str(key_file)
        )
    credentials = ClientCredentials(**_secret_block(directory))
    secret = Path(str(credentials.secret_file))
    if fault == "missing":
        secret.chmod(0o600)
        secret.unlink()
    else:
        secret.chmod(0o644)
    return credentials


@pytest.mark.parametrize("fault", ["missing", "readable", "empty_key"])
async def test_a_credential_file_that_cannot_be_read_asks_for_a_person(
    tmp_path: Path, fault: str
) -> None:
    """Fails when a missing or group-readable secret file, or a key file that holds no
    key, sends a request or ends the turn as anything but `reconnect_required`."""
    login = _Login("tok-1")
    with pytest.raises(ReaderError, match="^reconnect_required$"):
        await login.source(_unreadable(tmp_path, fault))(_soon())
    assert login.site.requests == []


def _upstream(login: _Login, **keys: Any) -> Upstream:
    """The upstream of a profile at `ORIGIN` with `keys`, sent through `login`."""
    document = {"reader": "http_mapped", "origin": ORIGIN, **keys}
    raw = json.dumps(document).encode()
    upstream = parse_profile(raw, transport=login.site, resolve=login.site.resolve).upstream
    assert upstream is not None
    return upstream


async def _page_status(login: _Login, upstream: Upstream, via: str) -> int:
    """The status of a GET of one page with `upstream`'s token: through the pinned origin
    a mapped reader asks (`origin`), or through `Upstream.get` (`get`)."""
    if via == "get":
        return (await upstream.get("/v1/pages/one", deadline=_soon())).status_code
    origin = PinnedOrigin(ORIGIN, login.site, login.site.resolve, login.site.sleep)
    answer = await origin.request(
        "GET", "/v1/pages/one", limit=10_000, deadline=_soon(), token=upstream.token
    )
    return answer.status


@pytest.mark.parametrize("via", ["origin", "get"])
async def test_an_origin_that_answers_401_is_asked_once_more_with_a_new_token(
    tmp_path: Path, via: str
) -> None:
    """Fails when a 401 is not followed by one mint and one more request with the new
    token, or when an origin that refuses the new token too is asked a third time."""
    login = _Login("tok-1", "tok-2", "tok-3", "tok-4")
    refused = {"tok-1"}
    pages = PagesApi(["one"])

    def api(request: httpx.Request) -> httpx.Response:
        if request.headers["authorization"].removeprefix("Bearer ") in refused:
            return httpx.Response(401)
        return pages(request)

    login.api = api
    upstream = _upstream(login, credential=_secret_block(tmp_path))

    assert await _page_status(login, upstream, via) == 200 and len(login.mints) == 2

    refused.add("tok-2")
    assert await _page_status(login, upstream, via) == 200 and len(login.mints) == 3
    sent = [r.headers["authorization"] for r in login.site.requests if r not in login.mints]
    assert sent == ["Bearer tok-1", "Bearer tok-2", "Bearer tok-2", "Bearer tok-3"]

    refused |= {"tok-3", "tok-4"}
    assert await _page_status(login, upstream, via) == 401 and len(login.mints) == 4
    assert len(login.site.requests) == len(sent) + 2 + 4
    await upstream.aclose()


@pytest.mark.parametrize("via", ["origin", "get"])
async def test_a_token_file_that_was_not_rotated_is_not_sent_again_after_a_401(
    tmp_path: Path, via: str
) -> None:
    """Fails when a 401 to a credential file's token is asked again with the same
    token."""
    token = tmp_path / "upstream-token"
    token.write_text("tok-file\n")
    os.chmod(token, 0o400)
    login = _Login()
    login.api = lambda request: httpx.Response(401)
    upstream = _upstream(login, credential_file=str(token))
    assert await _page_status(login, upstream, via) == 401 and len(login.site.requests) == 1
    await upstream.aclose()


@pytest.mark.parametrize("via", ["origin", "get"])
async def test_a_token_file_rotated_since_a_401_is_read_again_and_sent_once_more(
    tmp_path: Path, via: str
) -> None:
    """Fails when a 401 to a credential file's token is not asked once more with the
    token the file holds after it was rotated."""
    token = tmp_path / "upstream-token"
    token.write_text("tok-old\n")
    os.chmod(token, 0o400)
    login = _Login()
    pages = PagesApi(["one"])

    def api(request: httpx.Request) -> httpx.Response:
        if request.headers["authorization"] == "Bearer tok-new":
            return pages(request)
        # The file is rotated while the refused request is answered.
        token.chmod(0o600)
        token.write_text("tok-new\n")
        token.chmod(0o400)
        return httpx.Response(401)

    login.api = api
    upstream = _upstream(login, credential_file=str(token))
    assert await _page_status(login, upstream, via) == 200
    sent = [request.headers["authorization"] for request in login.site.requests]
    assert sent == ["Bearer tok-old", "Bearer tok-new"]
    await upstream.aclose()


def _profile(block: Any, **keys: Any) -> bytes:
    document = {
        "reader": "http_mapped",
        "origin": ORIGIN,
        "mapping": HTTP_MAPPING,
        "credential": block,
        **keys,
    }
    return json.dumps(document).encode()


@pytest.mark.parametrize("key", ["secret", "client_secret", "password", "token", "private_key"])
def test_a_credential_block_with_a_secret_in_it_is_refused(tmp_path: Path, key: str) -> None:
    """Fails when a credential block takes a secret inline, which the profile's digest
    would then cover, or the refusal repeats the value."""
    with pytest.raises(ProfileRefused) as refused:
        parse_profile(_profile({**_secret_block(tmp_path), key: SECRET}))
    assert refused.value.where == f"$.credential.{key}"
    assert SECRET not in str(refused.value) and SECRET not in repr(refused.value)


@pytest.mark.parametrize(
    ("changed", "keys", "where"),
    [
        ({"secret_file": "client-secret"}, {}, "$.credential.secret_file"),
        ({"key_file": "/run/secrets/key.pem"}, {}, "$.credential"),
        ({"key_id": "key-1"}, {}, "$.credential"),
        ({"token_url": "http://login.example.com/token"}, {}, "$.credential.token_url"),
        ({"token_url": "https://user@login.example.com/token"}, {}, "$.credential.token_url"),
        ({"kind": "password"}, {}, "$.credential.kind"),
        ({}, {"credential_file": "/run/secrets/token"}, "$.credential"),
        ({}, {"origin": "http://127.0.0.1:8080"}, "$.credential"),
    ],
)
def test_a_credential_block_names_its_files_beside_an_https_origin(
    tmp_path: Path, changed: dict[str, Any], keys: dict[str, Any], where: str
) -> None:
    """Fails when a block names a relative file, the other kind's file or key, a token
    endpoint over plain text or with a user name, or sits beside a credential file or a
    plain-text origin."""
    with pytest.raises(ProfileRefused) as refused:
        parse_profile(_profile(_secret_block(tmp_path, **changed), **keys))
    assert refused.value.where == where


async def test_no_secret_or_token_leaves_the_worker_but_to_its_origin(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fails when the client secret, the private key or a minted token reaches an op
    the server is sent, a log line, an error, or the bytes the profile's digest is
    taken of; or the token reaches any address but the origin's."""
    caplog.set_level(logging.DEBUG)
    key_file, _ = _key_file(tmp_path)
    pem = key_file.read_text()
    for block in (
        _secret_block(tmp_path),
        {
            "kind": "private_key_jwt",
            "token_url": TOKEN_URL,
            "client_id": CLIENT,
            "key_file": str(key_file),
            "alg": "ES256",
        },
    ):
        login = _Login("tok-minted-7f3a", "tok-minted-9c1b")
        raw = _profile(block)
        held = parse_profile(raw, transport=login.site, resolve=login.site.resolve)
        mapping = copy.deepcopy(HTTP_MAPPING)
        reader = HttpSite(held, **login.site.options()).reader(bound_to("http_mapped", mapping))
        loom = Loom(reader="mapped")
        report = await run_turn(
            loom,
            Bound(reader),
            readers=["mapped"],
            digests=[DIGEST],
            limits=SyncLimits(),
            now=asyncio.get_running_loop().time,
        )
        assert report.error == "" and report.counts["uploaded"] == 2

        login.refusal = httpx.Response(401, json={"error": "invalid_client", "secret": SECRET})
        assert held.upstream is not None
        with pytest.raises(ReaderError) as refused:
            await held.upstream.token(_soon(), "tok-minted-7f3a")
        shown = [repr(loom.ops), caplog.text, str(refused.value), repr(refused.value), raw.decode()]
        for value in (SECRET, pem.splitlines()[1], "tok-minted-7f3a"):
            assert all(value not in text for text in shown)
        for request in login.site.requests:
            if request.headers["host"] != "login.example.com":
                assert request.headers["authorization"] == "Bearer tok-minted-7f3a"
            else:
                assert "tok-minted" not in request.headers.get("authorization", "")
        await held.upstream.aclose()
