# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — API keys with other than ASCII characters

"""An API key is compared by its bytes, whatever characters they stand for.

A key with other than ASCII characters, supplied or configured, was answered with
an internal error. Clients refuse to send such a key, so these requests are
written to the sockets of a real HTTP and a real gRPC server.
"""

from __future__ import annotations

import socket
import struct
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
import uvicorn

from scpn_phase_orchestrator.runtime.server import create_app
from tests.phase_stream_server import minimal_simulation, phase_stream_target

_SPEC = Path(__file__).parents[1] / "domainpacks/minimal_domain/binding_spec.yaml"
_CONFIGURED = ["plain-key", "kľúč"]
_WRONG = [b"wrong", b"\xe9", "kľúčik".encode()]
_REQUEST = (
    b"POST /api/reset HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
    b"Content-Length: 0\r\nX-API-Key: %b\r\n\r\n"
)


def _read(address: tuple[str, int], request: bytes, end: bytes = b"") -> bytes:
    """Send ``request`` and read until ``end`` or the end of the connection."""
    answer = b""
    with socket.create_connection(address, timeout=300) as connection:
        connection.sendall(request)
        while (not end or end not in answer) and (chunk := connection.recv(65536)):
            answer += chunk
    return answer


@contextmanager
def _http_server() -> Iterator[tuple[str, int]]:
    """Serve the smallest shipped domain over HTTP and yield its address."""
    server = uvicorn.Server(uvicorn.Config(create_app(_SPEC), port=0))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 300
        while not server.started:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        yield server.servers[0].sockets[0].getsockname()[:2]
    finally:
        server.should_exit = True
        thread.join(timeout=300)
        assert not thread.is_alive()


def _http2_frame(kind: int, flags: int, stream: int, body: bytes) -> bytes:
    head = struct.pack(">I", len(body))[1:] + bytes([kind, flags])
    return head + struct.pack(">I", stream) + body


def _grpc_request(key: bytes) -> bytes:
    """Return an HTTP/2 connection with one ``GetState`` call."""
    headers = {
        b":method": b"POST",
        b":scheme": b"http",
        b":path": b"/spo.PhaseOrchestrator/GetState",
        b":authority": b"localhost",
        b"content-type": b"application/grpc",
        b"te": b"trailers",
        b"x-api-key": key,
    }
    block = b"".join(
        b"\0" + bytes([len(name)]) + name + bytes([len(value)]) + value
        for name, value in headers.items()
    )
    return (
        b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n"
        + _http2_frame(4, 0, 0, b"")  # SETTINGS
        + _http2_frame(1, 4, 1, block)  # HEADERS, complete
        + _http2_frame(0, 1, 1, bytes(5))  # DATA: an empty message, the last one
    )


@pytest.mark.parametrize("configured", _CONFIGURED)
def test_http_refuses_a_wrong_key_and_accepts_the_right_one(
    monkeypatch: pytest.MonkeyPatch, configured: str
) -> None:
    monkeypatch.setenv("SPO_API_KEY", configured)

    with _http_server() as address:
        refused = [_read(address, _REQUEST % key) for key in _WRONG]
        accepted = _read(address, _REQUEST % configured.encode())

    for answer in refused:
        assert answer.startswith(b"HTTP/1.1 401 ")
        assert answer.endswith(b'{"detail":"Invalid or missing X-API-Key"}')
    assert accepted.startswith(b"HTTP/1.1 200 ")


@pytest.mark.parametrize("configured", _CONFIGURED)
def test_grpc_refuses_a_wrong_key_and_accepts_the_right_one(
    monkeypatch: pytest.MonkeyPatch, configured: str
) -> None:
    """The last header block holds name, length and digits of the status first."""
    monkeypatch.setenv("SPO_GRPC_API_KEY", configured)
    simulation = minimal_simulation()
    simulation.snapshot()  # selects the numerical backend before the first call

    with phase_stream_target(simulation) as target:
        host, _, port = target.rpartition(":")
        address = (host, int(port))
        end = b"grpc-message"
        refused = [_read(address, _grpc_request(key), end) for key in _WRONG]
        accepted = _read(address, _grpc_request(configured.encode()), end)

    for answer in refused:
        assert b"grpc-status\x0216" in answer  # UNAUTHENTICATED
    assert b"grpc-status\x010" in accepted  # OK
