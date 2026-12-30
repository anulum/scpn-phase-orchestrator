# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Visualizer Streamer tests

"""Contracts of the visualization stream with a real server and real clients."""

from __future__ import annotations

import base64
import importlib.util
import json
import logging
import os
import socket
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import numpy as np
import pytest
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import ClientConnection, connect
from websockets.typing import Origin

from scpn_phase_orchestrator.visualization import VisualizerStreamer, streamer

HOST = "127.0.0.1"
DEADLINE_S = 20.0


def _free_port() -> int:
    """Return a TCP port that nothing uses at the moment."""
    with socket.socket() as probe:
        probe.bind((HOST, 0))
        port: int = probe.getsockname()[1]
        return port


def _accepts_connections(port: int) -> bool:
    """Return whether a server listens on the port."""
    with socket.socket() as probe:
        probe.settimeout(1.0)
        return probe.connect_ex((HOST, port)) == 0


def _wait_until_closed(port: int) -> None:
    """Wait until no server listens on the port."""
    deadline = time.monotonic() + DEADLINE_S
    while _accepts_connections(port):
        assert time.monotonic() < deadline, "the server still listens"


@contextmanager
def _client(server: VisualizerStreamer) -> Iterator[ClientConnection]:
    """Connect a client and wait until the server sends it broadcasts."""
    url = f"ws://{HOST}:{server.port}"
    with connect(url, open_timeout=DEADLINE_S) as client:
        deadline = time.monotonic() + DEADLINE_S
        while True:
            assert time.monotonic() < deadline, "the client received no broadcast"
            server.broadcast({"ready": True})
            try:
                client.recv(timeout=0.1)
            except TimeoutError:
                continue
            break
        yield client


def _next(client: ClientConnection) -> object:
    """Return the next message after those that ``_client`` caused."""
    while (message := json.loads(client.recv(timeout=DEADLINE_S))) == {"ready": True}:
        pass
    received: object = message
    return received


@pytest.fixture
def server() -> Iterator[VisualizerStreamer]:
    """Yield a running streamer on a free port."""
    running = VisualizerStreamer(port=_free_port())
    running.start()
    yield running
    running.stop()


def test_default_address_is_local() -> None:
    """Without arguments only programs on the same machine can connect."""
    default = VisualizerStreamer()
    assert (default.host, default.port) == (HOST, 8765)


@pytest.mark.parametrize("host", ["", None, 1, "127.0.0.1\n", "a\x00b"])
def test_constructor_rejects_invalid_host(host: str) -> None:
    """A host is a non-empty text without control characters."""
    with pytest.raises(ValueError, match="host"):
        VisualizerStreamer(host=host)


@pytest.mark.parametrize("port", [0, -1, 65536, True, 1.5, "8765"])
def test_constructor_rejects_invalid_port(port: int) -> None:
    """A port is an integer from 1 to 65535."""
    with pytest.raises(ValueError, match="port"):
        VisualizerStreamer(port=port)


@pytest.mark.parametrize(
    "origins",
    [
        "https://viewer.example.org",
        ("https://viewer.example.org/path",),
        ("viewer.example.org",),
        ("https://user@viewer.example.org",),
        ("",),
        (None,),
    ],
)
def test_constructor_rejects_what_is_no_origin(origins: Sequence[str]) -> None:
    """An origin is a scheme and a host, with a port if it is not the usual one."""
    with pytest.raises(ValueError, match="origins must"):
        VisualizerStreamer(HOST, 8765, origins=origins)


def _status_for(server: VisualizerStreamer, origin: str) -> int:
    """Return the status of the handshake of a page with this origin."""
    url = f"ws://{HOST}:{server.port}"
    try:
        with connect(url, origin=Origin(origin), open_timeout=DEADLINE_S):
            return 101
    except InvalidStatus as refused:
        return refused.response.status_code


@pytest.mark.parametrize(
    ("origin", "status"),
    [
        ("http://localhost", 101),
        ("http://localhost:3000", 101),
        ("https://127.0.0.1:8443", 101),
        ("http://[::1]:8080", 101),
        ("https://attacker.example", 403),
        ("http://localhost.attacker.example", 403),
        ("http://127.0.0.1.attacker.example", 403),
        ("http://10.0.0.5", 403),
        ("null", 403),
    ],
)
def test_only_pages_of_this_computer_may_read_the_stream(
    server: VisualizerStreamer, origin: str, status: int
) -> None:
    """A browser names the page that connects, whatever address it uses."""
    assert _status_for(server, origin) == status


def test_the_caller_can_admit_further_pages() -> None:
    """A named page is admitted with exactly its scheme, host and port."""
    server = VisualizerStreamer(
        HOST, _free_port(), origins=["https://viewer.example.org", "null"]
    )
    server.start()
    try:
        assert _status_for(server, "https://viewer.example.org") == 101
        assert _status_for(server, "null") == 101
        assert _status_for(server, "http://viewer.example.org") == 403
        assert _status_for(server, "https://viewer.example.org:444") == 403
    finally:
        server.stop()


def test_start_returns_when_clients_can_connect(server: VisualizerStreamer) -> None:
    """A client can connect as soon as ``start`` has returned."""
    assert _accepts_connections(server.port)


def test_numpy_state_reaches_the_client_as_json(server: VisualizerStreamer) -> None:
    """Arrays, NumPy scalars, tuples and nested values become JSON values."""
    with _client(server) as client:
        server.broadcast(
            {
                "phases": np.array([0.0, 1.5, 3.0]),
                "h_munu": np.arange(4, dtype=np.int32).reshape(2, 2),
                "order": np.float32(0.5),
                "step": np.int64(7),
                "locked": np.bool_(True),
                "shape": (2, 2),
                "layers": [{"name": "L0", "R": 0.25}, None],
                "empty": [],
            }
        )
        assert _next(client) == {
            "phases": [0.0, 1.5, 3.0],
            "h_munu": [[0, 1], [2, 3]],
            "order": 0.5,
            "step": 7,
            "locked": True,
            "shape": [2, 2],
            "layers": [{"name": "L0", "R": 0.25}, None],
            "empty": [],
        }


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        np.float32("inf"),
        np.array([0.0, np.nan]),
        [{"deep": (1, float("-inf"))}],
        np.array([1j]),
        {1, 2},
        object(),
    ],
    ids=["nan", "numpy-inf", "array-nan", "nested-inf", "complex", "set", "object"],
)
def test_state_without_a_json_form_is_refused_and_logged(
    server: VisualizerStreamer, caplog: pytest.LogCaptureFixture, value: object
) -> None:
    """The client gets nothing of a refused broadcast; the log names it."""
    with (
        _client(server) as client,
        caplog.at_level(logging.WARNING, logger=streamer.__name__),
    ):
        server.broadcast({"value": value})
        server.broadcast({"value": "next"})
        assert _next(client) == {"value": "next"}
    assert [r.getMessage().split(":")[0] for r in caplog.records] == [
        "visualizer.broadcast_refused"
    ]


def test_every_client_gets_the_broadcasts_until_it_leaves(
    server: VisualizerStreamer,
) -> None:
    """A client that disconnects does not disturb the others."""
    with _client(server) as staying:
        with _client(server) as leaving:
            server.broadcast({"step": 1})
            assert _next(staying) == _next(leaving) == {"step": 1}
        server.broadcast({"step": 2})
        assert _next(staying) == {"step": 2}


def test_messages_of_a_client_change_nothing(server: VisualizerStreamer) -> None:
    """The stream is outbound only; what a client sends is not read."""
    with _client(server) as client:
        client.send('{"command": "stop"}')
        server.broadcast({"step": 1})
        assert _next(client) == {"step": 1}


def test_second_start_keeps_the_running_server(server: VisualizerStreamer) -> None:
    """Starting a running streamer keeps its connections."""
    with _client(server) as client:
        server.start()
        server.broadcast({"step": 1})
        assert _next(client) == {"step": 1}


def test_start_reports_a_port_that_is_in_use(server: VisualizerStreamer) -> None:
    """A failed start raises, and the same streamer starts on the freed port."""
    second = VisualizerStreamer(port=server.port)
    with pytest.raises(RuntimeError, match=f"cannot listen on {HOST}:{server.port}"):
        second.start()
    server.stop()
    second.start()
    try:
        with _client(second) as client:
            second.broadcast({"step": 1})
            assert _next(client) == {"step": 1}
    finally:
        second.stop()


def test_stop_closes_the_connections_and_allows_a_new_start(
    server: VisualizerStreamer,
) -> None:
    """What was broadcast before ``stop`` still arrives; then the port is free."""
    with _client(server) as client:
        server.broadcast({"last": True})
        server.stop()
        assert _next(client) == {"last": True}
        with pytest.raises(ConnectionClosed):
            client.recv(timeout=DEADLINE_S)
    assert not _accepts_connections(server.port)
    server.start()
    with _client(server) as client:
        server.broadcast({"step": 1})
        assert _next(client) == {"step": 1}


def test_calls_on_a_streamer_that_does_not_run_do_nothing() -> None:
    """Broadcasting and stopping need no running server."""
    idle = VisualizerStreamer(port=_free_port())
    idle.broadcast({"step": 1})
    idle.stop()
    assert not _accepts_connections(idle.port)


def test_broadcast_while_the_server_closes_is_dropped(
    server: VisualizerStreamer,
) -> None:
    """A client that never answers holds the server open; broadcasts go on safely."""
    key = base64.b64encode(os.urandom(16)).decode()
    request = (
        f"GET / HTTP/1.1\r\nHost: {HOST}:{server.port}\r\nUpgrade: websocket\r\n"
        f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n"
    )
    with socket.create_connection((HOST, server.port), timeout=DEADLINE_S) as silent:
        silent.sendall(request.encode())
        assert silent.recv(4096).startswith(b"HTTP/1.1 101")
        with _client(server):
            pass
        closing = threading.Thread(target=server.stop)
        closing.start()
        _wait_until_closed(server.port)
        server.broadcast({"too": "late"})
        assert closing.is_alive()
    closing.join(DEADLINE_S)
    assert not closing.is_alive()


def test_start_names_the_missing_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without ``websockets`` the module imports and ``start`` says what to install."""
    monkeypatch.setitem(sys.modules, "websockets", None)
    spec = importlib.util.spec_from_file_location(
        "without_websockets", streamer.__file__
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(RuntimeError, match="websockets required: pip install"):
        module.VisualizerStreamer().start()
