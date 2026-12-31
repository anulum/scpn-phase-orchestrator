# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — who may use the HTTP server of a simulation, tests

"""With a key every address of the server except its health needs it.

Only the two requests that change the simulation asked for the key before, so in
production everybody who reached the port could read the state, the configuration
and the stream.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi import FastAPI
from fastapi.routing import iter_route_contexts
from fastapi.testclient import TestClient
from starlette.requests import HTTPConnection
from starlette.websockets import WebSocketDisconnect

from scpn_phase_orchestrator.runtime.http_access import MAX_SESSIONS, HttpAccess
from scpn_phase_orchestrator.runtime.server import create_app

SPEC = (
    Path(__file__).resolve().parents[1]
    / "domainpacks"
    / "minimal_domain"
    / "binding_spec.yaml"
)
KEY = "kľúč-with-more-than-ascii"
HEADER = {b"x-api-key": KEY.encode()}
OWN = "http://testserver"


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    """Return the application in production mode with a key."""
    monkeypatch.setenv("SPO_ENV", "production")
    monkeypatch.setenv("SPO_API_KEY", KEY)
    monkeypatch.setenv("SPO_MAX_STREAMS", "2")
    return create_app(SPEC)


@pytest.fixture
def stranger(app: FastAPI) -> TestClient:
    """Return a client that has no key."""
    return TestClient(app)


@pytest.fixture
def browser(app: FastAPI) -> TestClient:
    """Return a client that signed in and keeps the cookie of its session."""
    client = TestClient(app)
    assert client.post("/api/session", headers=HEADER).status_code == 204
    return client


def _addresses(app: FastAPI) -> list[tuple[str, str]]:
    """Return every method and path of the interface, those of included routers too."""
    listed = {
        (method, str(route.path))
        for route in iter_route_contexts(app.routes)
        for method in route.methods or ()
    }
    # An address that answers GET answers HEAD too, which the list leaves out.
    return sorted(
        listed | {("HEAD", path) for method, path in listed if method == "GET"}
    )


def test_every_address_except_the_health_needs_the_key(
    app: FastAPI, stranger: TestClient
) -> None:
    """The list comes from the application, so a new address is in it."""
    addresses = _addresses(app)
    assert len(addresses) >= 16

    refused = {
        address
        for address in addresses
        if stranger.request(*address).status_code == 401
    }

    assert set(addresses) - refused == {("GET", "/api/health"), ("HEAD", "/api/health")}
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert stranger.get(path).status_code == 404


def test_a_wrong_key_opens_nothing(app: FastAPI, browser: TestClient) -> None:
    """A wrong key is refused also beside a valid session."""
    wrong = {"X-API-Key": "wrong"}
    assert TestClient(app).get("/api/state", headers=wrong).status_code == 401
    assert TestClient(app).post("/api/session", headers=wrong).status_code == 401
    assert browser.get("/api/state").status_code == 200
    assert browser.get("/api/state", headers=wrong).status_code == 401


def test_a_program_uses_the_header(stranger: TestClient) -> None:
    """The key as a header opens the readings, the changes and the stream."""
    for path in ("/", "/api/state", "/api/studio-feed", "/api/config", "/api/metrics"):
        assert stranger.get(path, headers=HEADER).status_code == 200, path
    assert stranger.post("/api/step", headers=HEADER).json()["step"] == 1
    with stranger.websocket_connect("/ws/stream", headers=HEADER) as stream:
        assert stream.receive_json()["step"] == 1


def test_a_browser_signs_in_once(stranger: TestClient, browser: TestClient) -> None:
    """The page asks for the key; the session then opens the dashboard."""
    asked = stranger.get("/")
    assert asked.status_code == 401
    assert "/api/session" in asked.text
    assert "SPO Dashboard</title>" not in asked.text

    assert "SPO Dashboard</title>" in browser.get("/").text
    assert browser.get("/api/state").status_code == 200
    own = {"Origin": OWN}
    assert browser.post("/api/step", headers=own).json()["step"] == 1
    with browser.websocket_connect("/ws/stream", headers=own) as stream:
        assert stream.receive_json()["step"] == 1


def test_the_cookie_does_not_hold_the_key(app: FastAPI) -> None:
    """Scripts cannot read it, other sites do not send it, https keeps it there."""
    plain = TestClient(app).post("/api/session", headers=HEADER)
    secure = TestClient(app, base_url="https://testserver").post(
        "/api/session", headers=HEADER
    )

    cookie = plain.headers["set-cookie"]
    assert re.match(r"spo_session_[0-9a-f]{8}=[\w-]{43}; ", cookie)
    assert "HttpOnly" in cookie
    assert "SameSite=strict" in cookie
    assert "Max-Age=43200" in cookie
    assert "Secure" not in cookie
    assert "Secure" in secure.headers["set-cookie"]


@pytest.mark.parametrize(
    "origin",
    [None, "null", "http://testserver:3000", "https://attacker.example", "testserver"],
)
def test_another_page_cannot_use_the_session(
    browser: TestClient, origin: str | None
) -> None:
    """A page of another port is the same site for the cookie, not for the server."""
    headers = {} if origin is None else {"Origin": origin}

    assert browser.post("/api/step", headers=headers).status_code == 401
    with (
        pytest.raises(WebSocketDisconnect) as refused,
        browser.websocket_connect("/ws/stream", headers=headers),
    ):
        pass
    assert refused.value.code == 1008
    assert browser.get("/api/state").json()["step"] == 0


def test_a_browser_signs_out(browser: TestClient) -> None:
    """The cookie of an ended session opens nothing, even if somebody kept it."""
    kept = dict(browser.cookies)
    assert len(kept) == 1

    out = browser.delete("/api/session", headers={"Origin": OWN})

    assert out.status_code == 204
    assert not browser.cookies
    for name, value in kept.items():
        browser.cookies.set(name, value)
    assert browser.get("/api/state").status_code == 401


def test_the_streams_are_limited_and_a_closed_one_makes_room(
    stranger: TestClient,
) -> None:
    """The third stream is refused while two are open."""
    with stranger.websocket_connect("/ws/stream", headers=HEADER) as first:
        first.receive_json()
        with stranger.websocket_connect("/ws/stream", headers=HEADER) as second:
            second.receive_json()
            with (
                pytest.raises(WebSocketDisconnect) as refused,
                stranger.websocket_connect("/ws/stream", headers=HEADER),
            ):
                pass
            assert refused.value.code == 1013
        with stranger.websocket_connect("/ws/stream", headers=HEADER) as third:
            assert third.receive_json()["step"] == 0


def test_without_a_key_the_server_stays_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """Development mode asks for nothing and has nothing to sign in to."""
    for name in ("SPO_ENV", "SPO_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    client = TestClient(create_app(SPEC))

    assert client.get("/api/state").status_code == 200
    assert client.post("/api/step").status_code == 200
    assert client.get("/openapi.json").status_code == 200
    assert client.post("/api/session").status_code == 404


def _reading(access: HttpAccess, token: str, host: str = "server") -> HTTPConnection:
    """Return a request that reads with the cookie of a session."""
    cookie = f"{access.cookie}={token}".encode()
    headers = [(b"host", host.encode()), (b"cookie", cookie)]
    return HTTPConnection({"type": "http", "method": "GET", "headers": headers})


def test_a_session_ends_and_a_new_one_displaces_the_oldest() -> None:
    """Neither an old cookie nor many sign-ins keep a session for ever."""
    short = HttpAccess("a-key", session_seconds=0.0)
    assert short.identity(_reading(short, short.open_session())) is None

    access = HttpAccess("a-key")
    tokens = [access.open_session() for _ in range(MAX_SESSIONS + 1)]
    known = [access.identity(_reading(access, token)) for token in tokens]
    assert known == [None] + ["a-key"] * MAX_SESSIONS


def test_two_servers_on_one_host_do_not_share_a_cookie() -> None:
    """A browser sends the cookies of a host to all of its ports."""
    assert HttpAccess("a-key").cookie != HttpAccess("a-key").cookie


def test_a_request_without_an_address_counts_as_local() -> None:
    """A server behind a UNIX socket knows no address of the client."""
    access = HttpAccess(None)
    scope = {"type": "http", "method": "POST", "headers": []}
    assert access.identity(HTTPConnection(scope)) == "local"
    assert access.identity(HTTPConnection({**scope, "client": ("192.0.2.7", 1)})) == (
        "192.0.2.7"
    )
    assert not access.keyed
    assert not access.holds_key(HTTPConnection(scope))
