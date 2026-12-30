# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — HTTP-only opener tests

"""Real-socket tests of the HTTP-only opener used by the adapters and scaffold."""

from __future__ import annotations

import http.server
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from scpn_phase_orchestrator._http import (
    http_opener,
    is_loopback_host,
    refuse_secret_in_clear,
)


class _Handler(http.server.BaseHTTPRequestHandler):
    """Serves ``/ok`` with a body and ``/moved`` as a redirect to ``/ok``."""

    def do_GET(self) -> None:
        """Answer the two known paths, 404 otherwise."""
        if self.path == "/moved":
            self.send_response(302)
            self.send_header("Location", "/ok")
            self.end_headers()
            return
        if self.path != "/ok":
            self.send_error(404)
            return
        body = b"served"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        """Keep the test output free of the access log."""


@contextmanager
def _server(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Serve the handler on a loopback port without proxies; yield its base URL."""
    for name in (
        "http_proxy",
        "HTTP_PROXY",
        "https_proxy",
        "HTTPS_PROXY",
        "all_proxy",
        "ALL_PROXY",
    ):
        monkeypatch.delenv(name, raising=False)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize(
    "url", ["file:///etc/hostname", "data:,payload", "ftp://127.0.0.1/x"]
)
def test_non_http_schemes_are_unknown_url_types(url: str) -> None:
    """The opener has no file, data or FTP handler."""
    with pytest.raises(urllib.error.URLError, match="unknown url type"):
        http_opener().open(url, timeout=1)


@pytest.mark.parametrize(
    ("host", "own"),
    [
        ("localhost", True),
        ("LocalHost", True),
        ("127.0.0.1", True),
        ("127.5.6.7", True),
        ("::1", True),
        ("0.0.0.0", False),
        ("10.0.0.5", False),
        ("localhost.example.org", False),
        ("127.0.0.1.nip.io", False),
        ("", False),
    ],
)
def test_only_the_loopback_interface_is_this_computer(host: str, own: bool) -> None:
    """A name that only looks like an own address is another computer."""
    assert is_loopback_host(host) is own


@pytest.mark.parametrize(
    "url", ["https://10.0.0.5/v1", "http://127.0.0.1:8001", "http://[::1]/v1"]
)
def test_a_secret_may_go_encrypted_or_stay_on_this_computer(url: str) -> None:
    """Neither way lets another computer read it."""
    refuse_secret_in_clear(url, what="the key")


@pytest.mark.parametrize("url", ["http://10.0.0.5/v1", "http://gateway/v1", "http://"])
def test_a_secret_never_goes_over_plain_http_to_another_computer(url: str) -> None:
    """The message names the secret by its kind and leaves the address out."""
    with pytest.raises(ValueError, match="refusing to send the key over plain http"):
        refuse_secret_in_clear(url, what="the key")


def test_an_opener_without_proxies_goes_straight_to_its_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A proxy named in the environment sees nothing of the request."""
    with _server(monkeypatch) as base:
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
        with pytest.raises(urllib.error.URLError):
            http_opener().open(f"{base}/ok", timeout=60)
        with http_opener(use_proxies=False).open(f"{base}/ok", timeout=60) as answer:
            assert answer.read() == b"served"


def test_https_only_opener_refuses_plain_http(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the HTTP handler a plain ``http:`` URL is an unknown type too."""
    with (
        _server(monkeypatch) as base,
        pytest.raises(urllib.error.URLError, match="unknown url type"),
    ):
        http_opener(https_only=True).open(f"{base}/ok", timeout=5)


def test_default_opener_fetches_and_follows_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default opener reads a real response and follows a same-host redirect."""
    with _server(monkeypatch) as base:
        with http_opener().open(f"{base}/ok", timeout=5) as response:
            assert response.read() == b"served"
        with http_opener().open(f"{base}/moved", timeout=5) as response:
            assert response.read() == b"served"


def test_opener_without_redirects_reports_the_redirect_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the redirect handler a 3xx answer is an HTTPError carrying its status."""
    with _server(monkeypatch) as base, pytest.raises(urllib.error.HTTPError) as caught:
        http_opener(follow_redirects=False).open(f"{base}/moved", timeout=5)
    assert caught.value.code == 302
