"""The dashboard is served at the server root without taking any API answer:
only its views' paths are pages, a browser's page load of another path outside the API is
the page with a 404, and any other request keeps the router's JSON 404."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import pytest

from tests.unit.security_headers import assert_security_headers

pytestmark = pytest.mark.skipif(
    os.environ.get("LOOM_SKIP_APP_IMPORT") == "1", reason="app import disabled"
)

_PAGE_MARK = "dashboard-test-page"


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from starlette.testclient import TestClient

    from server.identity.app import dashboard_routes
    from server.main import app
    from server.settings import settings

    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text(f"<html><head><title>{_PAGE_MARK}</title></head></html>")
    (tmp_path / "favicon.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'/>")
    (tmp_path / "assets" / "index-deadbeef.js").write_text("// js")
    monkeypatch.setattr(dashboard_routes, "_FRONTEND_DIST", tmp_path)
    monkeypatch.setattr(_assets_mount(app).app, "all_directories", [tmp_path / "assets"])
    monkeypatch.setattr(settings, "auth_required", True)
    monkeypatch.setattr(settings, "identity_provider", "gateway")
    monkeypatch.setattr(settings, "dashboard_redirect_url", "")
    return TestClient(app, base_url="http://localhost:7777")


def _assets_mount(app):
    return next(r for r in app.router.routes if getattr(r, "path", "") == "/assets")


def _state_ts_page_segments() -> set[str]:
    """`viewToPath(v)`'s first segment for every view in frontend/src/lib/state.ts."""
    src = (Path(__file__).resolve().parents[2] / "frontend/src/lib/state.ts").read_text()
    # A view's name may hold a hyphen, and such a name is a quoted key of CANONICAL_PATH.
    views = re.findall(r'"([a-z_:-]+)"', re.search(r"export type View =([^;]+);", src)[1])
    canonical = dict(
        re.findall(
            r"\"?([\w-]+)\"?: \"([a-z/_-]+)\"",
            re.search(r"CANONICAL_PATH[^{]*\{(.*?)\};", src, re.S)[1],
        )
    )
    return {canonical.get(v, v.replace(":", "/")).split("/", 1)[0] for v in views}


def test_page_segments_are_the_frontend_views() -> None:
    from server.identity.app.dashboard_routes import PAGE_SEGMENTS

    # `assistant`, `help` and `library` are no views: bookmarked addresses the dashboard
    # answers.
    assert _state_ts_page_segments() | {"assistant", "help", "library"} == set(PAGE_SEGMENTS)


def test_no_api_route_uses_a_page_segment() -> None:
    from server.identity.app.dashboard_routes import PAGE_SEGMENTS
    from server.main import app

    for route in app.router.routes:
        if (
            getattr(route, "endpoint", None) is not None
            and route.endpoint.__name__ == "dashboard_page"
        ):
            continue
        segment = str(getattr(route, "path", "")).lstrip("/").split("/", 1)[0]
        assert segment not in PAGE_SEGMENTS, route.path


@pytest.mark.parametrize(
    "path,status,body",
    [
        ("/mcp", 405, {"detail": "Method Not Allowed"}),
        ("/v1/memory.search", 405, {"detail": "Method Not Allowed"}),
        ("/v1/x", 404, {"detail": "Not Found"}),
        ("/v1", 404, {"detail": "Not Found"}),
        # OAuth is off in unit tests: the discovery probes keep their JSON 404
        ("/.well-known/openid-configuration", 404, {"detail": "Not Found"}),
        ("/.well-known/oauth-protected-resource/mcp", 404, {"detail": "Not Found"}),
        ("/oauth/authorize", 404, {"detail": "Not Found"}),
        ("/assets/missing.js", 404, None),
        # not a view: the JSON 404, never the page (an LB probing /health)
        ("/health", 404, {"detail": "Not Found"}),
        ("/metrics", 404, {"detail": "Not Found"}),
        ("/robots.txt", 404, {"detail": "Not Found"}),
        ("/memoriesx", 404, {"detail": "Not Found"}),
        ("/me/", 404, {"detail": "Not Found"}),  # `/me` alone is the sign-in landing
        ("/me/tokens", 404, {"detail": "Not Found"}),
    ],
)
def test_api_answers_are_unchanged(client, path: str, status: int, body) -> None:
    r = client.get(path, follow_redirects=False)
    assert r.status_code == status, r.text
    assert _PAGE_MARK not in r.text
    if body is not None:
        assert r.json() == body


_PAGE_LOAD = {"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"}


@pytest.mark.parametrize("path", ["/sharing", "/memoriesx", "/me/tokens", "/robots.txt/x"])
def test_a_page_load_of_an_unknown_path_is_the_dashboard_with_a_404(
    client, path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A browser that opens an address no route serves gets the dashboard, whose router says
    no page is there, with status 404, also where page loads go to an aggregator. Fails when
    it is the raw JSON 404 again, a redirect, or a 200 a crawler or a probe would take for a
    page."""
    from server.settings import settings

    for redirect in ("", "https://aggregator.example/"):
        monkeypatch.setattr(settings, "dashboard_redirect_url", redirect)
        r = client.get(path, headers=_PAGE_LOAD, follow_redirects=False)
        assert r.status_code == 404, redirect
        assert _PAGE_MARK in r.text and "window.__LOOM_AUTH_DISABLED" in r.text
        assert r.headers["cache-control"] == "no-store"
        assert "nonce-" in r.headers["content-security-policy"]


@pytest.mark.parametrize(
    ("method", "path", "headers", "status"),
    [
        # The API and its discovery keep the JSON 404 for a browser too.
        ("GET", "/v1/x", _PAGE_LOAD, 404),
        ("GET", "/v1/me/x", _PAGE_LOAD, 404),
        ("GET", "/.well-known/oauth-protected-resource/mcp", _PAGE_LOAD, 404),
        ("GET", "/mcp/x", _PAGE_LOAD, 404),
        # No page load: a client that does not accept HTML, or a write.
        ("GET", "/sharing", {"Accept": "application/json"}, 404),
        ("GET", "/sharing", {"Accept": "*/*"}, 404),
        ("POST", "/sharing", _PAGE_LOAD, 404),
        # A missing asset is no page, whatever the browser accepts.
        ("GET", "/assets/x.js", _PAGE_LOAD, 404),
    ],
)
def test_other_unknown_paths_keep_the_json_404(
    client, method: str, path: str, headers: dict[str, str], status: int
) -> None:
    r = client.request(method, path, headers=headers, follow_redirects=False)
    assert r.status_code == status, r.text
    assert _PAGE_MARK not in r.text
    assert r.headers["content-type"].startswith("application/json")


@pytest.mark.parametrize(
    "path,statuses",
    [
        ("/v1/health", (200, 503)),
        ("/v1/task/watch", (401, 422)),
        ("/v1/whoami", (200,)),
        ("/v1/.well-known/jwks.json", (200,)),
        ("/v1/knowledge.download", (401, 422)),
        ("/v1/operations", (200,)),
        ("/v1/api/openapi.json", (200,)),
        ("/openapi.json", (200,)),
    ],
)
def test_get_routes_still_answer_json(client, path: str, statuses: tuple[int, ...]) -> None:
    r = client.get(path, follow_redirects=False)
    assert r.status_code in statuses, r.text
    assert r.headers["content-type"].startswith("application/json")
    assert _PAGE_MARK not in r.text


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/me",
        "/memories",
        "/memories/",
        "/memories/m-1",
        "/clean-up",
        "/copy-rules",
        "/documents?collection=col-q3",
        # every link the server builds names it: the page moves it to /documents
        "/library?collection=col-q3",
        "/admin/review_queue",
        "/settings?tab=tokens",
        # where a source worker profile's authorization server sends the browser back
        "/worker-connect/callback?state=s&code=c",
    ],
)
def test_page_paths_serve_the_dashboard(client, path: str) -> None:
    r = client.get(path, follow_redirects=False)
    assert r.status_code == 200
    assert _PAGE_MARK in r.text and "window.__LOOM_AUTH_DISABLED" in r.text
    assert r.headers["cache-control"] == "no-store"
    [csp] = r.headers.get_list("content-security-policy")
    assert "nonce-" in csp
    # No window of another origin keeps a handle on the dashboard to navigate it.
    assert r.headers["cross-origin-opener-policy"] == "same-origin"


@pytest.mark.parametrize(
    ("path", "policy"),
    [
        ("/worker-connect/callback?state=s&code=c", "no-referrer"),
        ("/worker-connect/callback", "no-referrer"),
        ("/worker-connect/callback/", "no-referrer"),
        ("/worker-connect", "no-referrer"),
        ("/", "same-origin"),
        ("/memories", "same-origin"),
        ("/settings?tab=tokens", "same-origin"),
    ],
)
def test_only_the_worker_connect_page_sends_no_referrer(client, path: str, policy: str) -> None:
    """The address an authorization server sends the browser back to holds a code until the
    page's script takes it out, so no request that page causes carries the address. Fails
    when that page answers the default policy or two policies, or when another page stops
    answering `same-origin`."""
    r = client.get(path, follow_redirects=False)
    assert r.status_code == 200 and _PAGE_MARK in r.text
    assert r.headers.get_list("referrer-policy") == [policy]


_NAV = {"Sec-Fetch-Mode": "navigate", "Sec-Fetch-Dest": "document"}


@pytest.mark.parametrize(
    ("headers", "own"),
    [
        ({**_NAV, "Sec-Fetch-Site": "same-origin"}, True),
        ({**_NAV, "Sec-Fetch-Site": "cross-site"}, False),
        ({**_NAV, "Sec-Fetch-Site": "same-site"}, False),
        ({**_NAV, "Sec-Fetch-Site": "none"}, False),  # typed or bookmarked
        # Sec-Fetch-Site wins over a Referer that claims this origin.
        ({**_NAV, "Sec-Fetch-Site": "cross-site", "Referer": "http://localhost:7777/x"}, False),
        # A browser that sends no Sec-Fetch-Site: the Referer's origin decides.
        ({"Referer": "http://localhost:7777/settings"}, True),
        ({"Referer": "https://evil.example/localhost:7777"}, False),
        ({"Referer": "http://localhost:7777.evil.example/"}, False),
        ({}, False),
    ],
)
def test_the_page_says_whether_loom_itself_asked_for_it(client, headers, own: bool) -> None:
    """The gate starts SSO on `?sign_in=sso` only for a load a Loom page asked for."""
    r = client.get("/me?sign_in=sso", headers=headers, follow_redirects=False)
    assert r.status_code == 200
    flag = "true" if own else "false"
    assert f"window.__LOOM_OWN_ORIGIN = {flag};" in r.text


@pytest.mark.parametrize(("url", "on"), [(True, True), (False, False)])
def test_the_page_says_whether_the_assistant_chat_is_set_up(client, monkeypatch, url, on) -> None:
    from server.settings import settings

    monkeypatch.setattr(settings, "assistant_enabled", url)
    r = client.get("/memories")
    assert f"window.__LOOM_ASSISTANT = {'true' if on else 'false'};" in r.text


def test_a_signed_in_page_names_no_single_user(client) -> None:
    r = client.get("/memories")
    assert "__LOOM_AUTH_OFF_SUBJECT" not in r.text
    assert "__LOOM_AUTH_OFF_ORG" not in r.text


def test_an_auth_off_page_names_the_single_user_and_its_org(client, monkeypatch) -> None:
    """With auth off the dashboard acts as the subject and org a no-token MCP or HTTP call
    acts as, written as script-safe literals: the org is operator text."""
    from server.auth import default_namespace
    from server.settings import settings

    async def _provisioned() -> None:
        return None

    monkeypatch.setattr(default_namespace, "ensure_default_namespace_cached", _provisioned)
    monkeypatch.setattr(settings, "auth_required", False)
    monkeypatch.setattr(settings, "identity_provider", "single-user")
    monkeypatch.setattr(settings, "self_signup_org", "acme</script>")
    r = client.get("/memories")
    assert "window.__LOOM_AUTH_DISABLED = true;" in r.text
    assert 'window.__LOOM_AUTH_OFF_SUBJECT = "you";' in r.text
    assert 'window.__LOOM_AUTH_OFF_ORG = "acme<\\/script>";' in r.text


def test_a_referer_on_the_default_port_is_the_public_origin(client, monkeypatch) -> None:
    from server.settings import settings

    monkeypatch.setattr(settings, "public_base_url", "https://loom.example:443")
    r = client.get("/me?sign_in=sso", headers={"Referer": "https://loom.example/settings"})
    assert "window.__LOOM_OWN_ORIGIN = true;" in r.text


def test_the_sign_in_landing_never_follows_the_aggregator_redirect(client, monkeypatch) -> None:
    """A sign-in lands on `/me#token=…`; the browser would carry that fragment
    through a redirect, so `/me` serves the page whatever the root does."""
    from server.settings import settings

    monkeypatch.setattr(settings, "dashboard_redirect_url", "https://aggregator.example/")
    root = client.get("/", follow_redirects=False)
    assert root.status_code == 302 and root.headers["location"] == "https://aggregator.example/"
    landing = client.get("/me", follow_redirects=False)
    assert landing.status_code == 200 and _PAGE_MARK in landing.text


def test_assets_are_served_immutable(client) -> None:
    r = client.get("/assets/index-deadbeef.js")
    assert r.status_code == 200 and r.text == "// js"
    assert r.headers["cache-control"] == "public, max-age=31536000, immutable"
    assert client.get("/v1/whoami").headers.get("cache-control") != (
        "public, max-age=31536000, immutable"
    )


def test_favicon_is_an_svg(client) -> None:
    r = client.get("/favicon.svg")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("image/svg+xml")


def test_a_missing_build_answers_503_on_pages(client, tmp_path, monkeypatch) -> None:
    from server.identity.app import dashboard_routes
    from server.main import app

    monkeypatch.setattr(dashboard_routes, "_FRONTEND_DIST", tmp_path / "absent")
    monkeypatch.setattr(_assets_mount(app).app, "all_directories", [tmp_path / "absent/assets"])
    assert client.get("/memories").status_code == 503
    assert client.get("/assets/index-deadbeef.js").status_code == 404
    # With no page to serve, a browser's load of an unknown address keeps the JSON 404.
    miss = client.get("/sharing", headers=_PAGE_LOAD)
    assert miss.status_code == 404 and miss.headers["content-type"].startswith("application/json")


@pytest.mark.parametrize("path", ["/v1/whoami", "/", "/assets/index-deadbeef.js"])
def test_api_page_and_asset_answers_carry_the_browser_security_headers(client, path: str) -> None:
    r = client.get(path)
    assert r.status_code == 200
    assert_security_headers(r)


def test_hsts_max_age_zero_sends_no_hsts(client, monkeypatch: pytest.MonkeyPatch) -> None:
    from server.settings import settings

    monkeypatch.setattr(settings, "hsts_max_age_seconds", 0)
    r = client.get("/v1/whoami")
    assert "strict-transport-security" not in r.headers
    assert r.headers["x-frame-options"] == "DENY"


@pytest.mark.parametrize(
    ("over", "peer", "on"),
    [
        ({}, "127.0.0.1", True),
        ({}, "10.0.0.7", False),
        ({"public_base_url": "https://loom.example"}, "127.0.0.1", False),
        ({"identity_provider": "gateway", "auth_required": True}, "127.0.0.1", False),
    ],
)
def test_the_page_says_whether_its_user_decides_as_the_single_user(
    client, monkeypatch, over: dict[str, Any], peer: str, on: bool
) -> None:
    """Fails when the dashboard offers the single user's decisions (publish, accept,
    review) on a server others can reach, to a page loaded from another host, or with
    sign-in on; or withholds them from the local single user."""
    from starlette.testclient import TestClient

    from server.auth import default_namespace
    from server.main import app
    from tests.unit.single_user import serve

    async def provisioned() -> None:
        return None

    monkeypatch.setattr(default_namespace, "ensure_default_namespace_cached", provisioned)
    serve(monkeypatch, **over)
    page = TestClient(app, client=(peer, 50000), base_url="http://localhost:7777")
    r = page.get("/memories")
    assert r.status_code == 200, r.text
    assert f"window.__LOOM_SINGLE_USER = {'true' if on else 'false'};" in r.text
