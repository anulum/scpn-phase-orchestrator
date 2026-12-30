# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Tests for Remanentia bridge bearer authentication

"""Bearer authentication of the Remanentia bridge against real HTTP endpoints.

Each endpoint is a local ``HTTPServer`` that checks ``Authorization: Bearer``
the way the Remanentia API does: an exact prefix and a constant-time
comparison of UTF-8 bytes. The tests cover where the token comes from,
the refusals, the absence of a fallback to cached values on 401 or 403, and
that the token reaches neither a redirect target, a URL, a log record, an
exception message nor the bridge's representation.
"""

from __future__ import annotations

import hmac
import json
import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from typing import TypeVar

import pytest

from scpn_phase_orchestrator.adapters.remanentia_bridge import (
    ENV_BEARER_FILE,
    ENV_BEARER_VALUE,
    RemanentiaAuthenticationError,
    RemanentiaBridge,
)

# Credentials for local test servers only.
GOOD_BEARER = "spo-test-bearer-7f3a9c"
WRONG_BEARER = "wrong-bearer-41d2"


_R = TypeVar("_R")


def _call(fn: Callable[..., _R], *args: object, **kwargs: object) -> _R:
    """Call ``fn`` with arguments mypy cannot check: deliberately invalid ones."""
    return fn(*args, **kwargs)


@dataclass
class _Endpoint:
    """A running local endpoint and what it observed."""

    url: str
    required_token: str | None
    seen_authorization: list[str | None] = field(default_factory=list)
    seen_paths: list[str] = field(default_factory=list)


def _bearer_matches(header: str | None, token: str) -> bool:
    """Check a header the way the Remanentia API's bearer check does."""
    prefix = "Bearer "
    if not header or not header.startswith(prefix):
        return False
    candidate = header[len(prefix) :]
    return bool(candidate) and hmac.compare_digest(
        candidate.encode("utf-8"), token.encode("utf-8")
    )


#: Routes the bridge calls; a redirect names one of these constants, never the raw
#: request path, so the Location header cannot carry request bytes.
_REDIRECT_PATHS = {
    "/health": "/health",
    "/status": "/status",
    "/recall": "/recall",
    "/consolidate": "/consolidate",
    "/remember": "/remember",
}


def _handler_for(
    endpoint: _Endpoint,
    *,
    refusal_code: int = 401,
    redirect_to: str | None = None,
    status_code: int | None = None,
) -> type[BaseHTTPRequestHandler]:
    """Build a handler class bound to one endpoint's record and behaviour."""

    class _Handler(BaseHTTPRequestHandler):
        def _serve(self) -> None:
            endpoint.seen_authorization.append(self.headers.get("Authorization"))
            endpoint.seen_paths.append(self.path)
            length = int(self.headers.get("Content-Length", 0) or 0)
            if length:
                self.rfile.read(length)
            if redirect_to is not None:
                self.send_response(307)
                route = _REDIRECT_PATHS.get(self.path.split("?", 1)[0], "/")
                self.send_header("Location", f"{redirect_to}{route}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            required = endpoint.required_token
            if required is not None and not _bearer_matches(
                self.headers.get("Authorization"), required
            ):
                self._respond({"detail": "unauthorised"}, refusal_code)
                return
            if status_code is not None:
                self._respond({"detail": "server error"}, status_code)
                return
            if self.path == "/health":
                self._respond({"status": "ok"})
            elif self.path == "/status":
                self._respond({"status": "ok", "entities": 5, "memories": 3})
            elif self.path == "/recall":
                self._respond({"results": [{"text": "a", "score": 0.5}]})
            elif self.path == "/consolidate":
                self._respond({"status": "ok"})
            else:
                self._respond({}, 404)

        do_GET = _serve
        do_POST = _serve

        def _respond(self, data: dict[str, object], code: int = 200) -> None:
            body = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_a: object) -> None:
            pass

    return _Handler


@pytest.fixture
def serve() -> Iterator[Callable[..., _Endpoint]]:
    """Start local endpoints on demand and stop them after the test."""
    servers: list[HTTPServer] = []

    def _start(
        required_token: str | None = GOOD_BEARER,
        *,
        refusal_code: int = 401,
        redirect_to: str | None = None,
        status_code: int | None = None,
    ) -> _Endpoint:
        endpoint = _Endpoint(url="", required_token=required_token)
        handler = _handler_for(
            endpoint,
            refusal_code=refusal_code,
            redirect_to=redirect_to,
            status_code=status_code,
        )
        server = HTTPServer(("127.0.0.1", 0), handler)
        endpoint.url = f"http://127.0.0.1:{server.server_address[1]}"
        Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return endpoint

    yield _start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture(autouse=True)
def _clean_token_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a developer's own token variables out of these tests."""
    monkeypatch.delenv(ENV_BEARER_VALUE, raising=False)
    monkeypatch.delenv(ENV_BEARER_FILE, raising=False)


def _write_token_file(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "remanentia.token"
    path.write_text(content, encoding="utf-8")
    return path


# --- where the token comes from ---------------------------------------------


def test_argument_token_is_sent_as_bearer(serve: Callable[..., _Endpoint]) -> None:
    endpoint = serve()
    bridge = RemanentiaBridge(endpoint.url, timeout=2.0, api_token=GOOD_BEARER)
    assert bridge.health_check() is True
    assert endpoint.seen_authorization == [f"Bearer {GOOD_BEARER}"]


def test_token_is_sent_on_every_call(serve: Callable[..., _Endpoint]) -> None:
    endpoint = serve()
    bridge = RemanentiaBridge(endpoint.url, timeout=2.0, api_token=GOOD_BEARER)
    bridge.health_check()
    bridge.report_coherence(R=0.9, regime="nominal")
    bridge.get_novelty_score("coupling topology")
    bridge.get_entity_count()
    bridge.trigger_consolidation()
    bridge.snapshot()
    assert len(endpoint.seen_authorization) == 7
    assert set(endpoint.seen_authorization) == {f"Bearer {GOOD_BEARER}"}


def test_environment_token_is_stripped_and_sent(
    serve: Callable[..., _Endpoint], monkeypatch: pytest.MonkeyPatch
) -> None:
    endpoint = serve()
    monkeypatch.setenv(ENV_BEARER_VALUE, f"  {GOOD_BEARER}\n")
    bridge = RemanentiaBridge(endpoint.url, timeout=2.0)
    assert bridge.health_check() is True
    assert endpoint.seen_authorization == [f"Bearer {GOOD_BEARER}"]


def test_token_file_argument_is_stripped_and_sent(
    serve: Callable[..., _Endpoint], tmp_path: Path
) -> None:
    endpoint = serve()
    path = _write_token_file(tmp_path, f"{GOOD_BEARER}\n")
    bridge = RemanentiaBridge(endpoint.url, timeout=2.0, api_token_file=path)
    assert bridge.health_check() is True
    assert endpoint.seen_authorization == [f"Bearer {GOOD_BEARER}"]


def test_token_file_environment_is_read(
    serve: Callable[..., _Endpoint],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint = serve()
    monkeypatch.setenv(ENV_BEARER_FILE, str(_write_token_file(tmp_path, GOOD_BEARER)))
    bridge = RemanentiaBridge(endpoint.url, timeout=2.0)
    assert bridge.health_check() is True
    assert endpoint.seen_authorization == [f"Bearer {GOOD_BEARER}"]


def test_argument_takes_precedence_over_environment(
    serve: Callable[..., _Endpoint], monkeypatch: pytest.MonkeyPatch
) -> None:
    endpoint = serve()
    monkeypatch.setenv(ENV_BEARER_VALUE, "an-other-token")
    bridge = RemanentiaBridge(endpoint.url, timeout=2.0, api_token=GOOD_BEARER)
    assert bridge.health_check() is True
    assert endpoint.seen_authorization == [f"Bearer {GOOD_BEARER}"]


def test_without_a_token_no_authorization_header_is_sent(
    serve: Callable[..., _Endpoint],
) -> None:
    endpoint = serve(required_token=None)
    bridge = RemanentiaBridge(endpoint.url, timeout=2.0)
    assert bridge.health_check() is True
    assert endpoint.seen_authorization == [None]


# --- refusals at construction -------------------------------------------------


def test_both_arguments_are_refused(tmp_path: Path) -> None:
    path = _write_token_file(tmp_path, GOOD_BEARER)
    with pytest.raises(ValueError, match="not both"):
        RemanentiaBridge(api_token=GOOD_BEARER, api_token_file=path)


def test_both_environment_variables_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_BEARER_VALUE, GOOD_BEARER)
    monkeypatch.setenv(ENV_BEARER_FILE, str(_write_token_file(tmp_path, GOOD_BEARER)))
    with pytest.raises(ValueError, match="not both"):
        RemanentiaBridge()


@pytest.mark.parametrize("value", ["", "   ", "\n\t"])
def test_empty_argument_token_is_refused(value: str) -> None:
    with pytest.raises(ValueError, match="is empty"):
        RemanentiaBridge(api_token=value)


@pytest.mark.parametrize("value", ["", "  \n"])
def test_empty_environment_token_is_refused(
    value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_BEARER_VALUE, value)
    with pytest.raises(ValueError, match="is empty"):
        RemanentiaBridge()


def test_empty_token_file_is_refused(tmp_path: Path) -> None:
    path = _write_token_file(tmp_path, "\n\n")
    with pytest.raises(ValueError, match="is empty"):
        RemanentiaBridge(api_token_file=path)


def test_missing_token_file_is_refused_without_naming_the_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "secret-location" / "absent.token"
    monkeypatch.setenv(ENV_BEARER_FILE, str(missing))
    with pytest.raises(ValueError, match="cannot be read") as caught:
        RemanentiaBridge()
    assert "secret-location" not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__ is True


def test_undecodable_token_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "binary.token"
    path.write_bytes(b"\xff\xfe\x00token")
    with pytest.raises(ValueError, match="cannot be read"):
        RemanentiaBridge(api_token_file=path)


@pytest.mark.parametrize(
    "value",
    [
        "two words",
        "line\nbreak",
        "tab\tinside",
        "nul\x00byte",
        "café-token",
        "del\x7fchar",
    ],
)
def test_token_with_unsafe_characters_is_refused_without_echo(value: str) -> None:
    with pytest.raises(ValueError, match="contains a space") as caught:
        RemanentiaBridge(api_token=value)
    assert value not in str(caught.value)


def test_non_string_argument_token_is_refused() -> None:
    with pytest.raises(ValueError, match="must be a string"):
        _call(RemanentiaBridge, api_token=12345)


# --- plain http only to loopback hosts ---------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8001",
        "http://127.5.6.7:8001",
        "http://localhost:8001",
        "http://LOCALHOST",
        "http://[::1]:8001",
        "https://remanentia.example.org",
        "https://10.0.0.5:8443",
    ],
)
def test_token_is_allowed_over_https_or_to_loopback(url: str) -> None:
    RemanentiaBridge(url, api_token=GOOD_BEARER)


@pytest.mark.parametrize(
    "url",
    [
        "http://remanentia.example.org",
        "http://10.0.0.5:8001",
        "http://192.168.1.20",
        "http://localhost.example.org",
        "http://127.0.0.1.nip.io",
        "http://[2001:db8::1]:8001",
        "http://0.0.0.0:8001",
    ],
)
def test_token_over_plain_http_to_a_remote_host_is_refused(url: str) -> None:
    with pytest.raises(ValueError, match="not loopback; use https") as caught:
        RemanentiaBridge(url, api_token=GOOD_BEARER)
    assert GOOD_BEARER not in str(caught.value)


def test_environment_token_over_plain_http_to_a_remote_host_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_BEARER_VALUE, GOOD_BEARER)
    with pytest.raises(ValueError, match="not loopback; use https"):
        RemanentiaBridge("http://remanentia.example.org")


def test_plain_http_to_a_remote_host_without_a_token_is_unchanged() -> None:
    RemanentiaBridge("http://remanentia.example.org")


def test_a_token_over_plain_http_goes_past_a_proxy_of_the_environment(
    serve: Callable[..., _Endpoint], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A proxy would read the token; without one the bridge uses it as before."""
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    endpoint, proxy = serve(), serve(required_token=None)
    monkeypatch.setenv("http_proxy", proxy.url)
    assert RemanentiaBridge(
        endpoint.url, timeout=60.0, api_token=GOOD_BEARER
    ).health_check()
    assert (len(endpoint.seen_paths), proxy.seen_paths) == (1, [])
    RemanentiaBridge(endpoint.url, timeout=60.0).health_check()
    assert (len(endpoint.seen_paths), len(proxy.seen_paths)) == (1, 1)
    assert proxy.seen_paths == [f"{endpoint.url}/health"]


# --- fail closed on 401 and 403 ----------------------------------------------


_CALLS: list[tuple[str, Callable[[RemanentiaBridge], object]]] = [
    ("health_check", lambda b: b.health_check()),
    ("report_coherence", lambda b: b.report_coherence(R=0.5, regime="nominal")),
    ("get_novelty_score", lambda b: b.get_novelty_score("topology")),
    ("get_entity_count", lambda b: b.get_entity_count()),
    ("trigger_consolidation", lambda b: b.trigger_consolidation()),
    ("novelty_to_coupling_delta", lambda b: b.novelty_to_coupling_delta(["q"])),
    ("snapshot", lambda b: b.snapshot()),
]


@pytest.mark.parametrize("code", [401, 403])
@pytest.mark.parametrize(("name", "call"), _CALLS, ids=[n for n, _ in _CALLS])
def test_refused_credentials_raise_instead_of_falling_back(
    serve: Callable[..., _Endpoint],
    code: int,
    name: str,
    call: Callable[[RemanentiaBridge], object],
) -> None:
    endpoint = serve(refusal_code=code)
    bridge = RemanentiaBridge(endpoint.url, timeout=2.0, api_token=WRONG_BEARER)
    with pytest.raises(RemanentiaAuthenticationError, match=f"HTTP {code}") as caught:
        call(bridge)
    assert WRONG_BEARER not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__ is True
    assert endpoint.seen_authorization, name


def test_missing_token_against_a_protected_endpoint_raises(
    serve: Callable[..., _Endpoint],
) -> None:
    endpoint = serve()
    bridge = RemanentiaBridge(endpoint.url, timeout=2.0)
    with pytest.raises(RemanentiaAuthenticationError, match="HTTP 401"):
        bridge.get_entity_count()


def test_other_http_errors_keep_the_cached_fallback(
    serve: Callable[..., _Endpoint],
) -> None:
    endpoint = serve(status_code=500)
    bridge = RemanentiaBridge(endpoint.url, timeout=2.0, api_token=GOOD_BEARER)
    assert bridge.health_check() is False
    assert bridge.get_entity_count() == 0
    assert bridge.get_novelty_score("topology") == 0.5


# --- the token does not leak ------------------------------------------------


def test_redirect_target_never_receives_the_token(
    serve: Callable[..., _Endpoint],
) -> None:
    target = serve()
    origin = serve(redirect_to=target.url)
    bridge = RemanentiaBridge(origin.url, timeout=2.0, api_token=GOOD_BEARER)
    with pytest.raises(RemanentiaAuthenticationError, match="HTTP 401"):
        bridge.get_entity_count()
    assert origin.seen_authorization == [f"Bearer {GOOD_BEARER}"]
    assert target.seen_authorization == [None]


def test_token_never_appears_in_urls_logs_errors_or_representation(
    serve: Callable[..., _Endpoint],
    caplog: pytest.LogCaptureFixture,
) -> None:
    endpoint = serve(status_code=500)
    caplog.set_level(logging.DEBUG)
    bridge = RemanentiaBridge(endpoint.url, timeout=2.0, api_token=GOOD_BEARER)
    bridge.health_check()
    bridge.get_novelty_score("topology")
    bridge.report_coherence(R=0.5, regime="nominal")
    refused = serve()
    with pytest.raises(RemanentiaAuthenticationError) as caught:
        RemanentiaBridge(refused.url, timeout=2.0, api_token=WRONG_BEARER).snapshot()
    assert all(GOOD_BEARER not in path for path in endpoint.seen_paths)
    assert GOOD_BEARER not in caplog.text
    assert WRONG_BEARER not in caplog.text
    assert WRONG_BEARER not in str(caught.value)
    assert GOOD_BEARER not in repr(bridge)
    assert GOOD_BEARER not in str(bridge)
