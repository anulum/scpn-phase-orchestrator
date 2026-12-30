# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — What a client may send on the QueueWaves stream

"""What a client may send on the QueueWaves stream, through a connection.

The stream only shows measurements. A client may keep its connection alive;
every other message ends the connection with code 1003, and a message of more
than 1024 bytes with code 1009. Each case sends its message to the created
application and reads the code with which the server closes.
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from scpn_phase_orchestrator.apps.queuewaves.config import (
    QueueWavesConfig,
    SecurityConfig,
    ServiceDef,
)
from scpn_phase_orchestrator.apps.queuewaves.server import create_app

TOO_LARGE = "a" * 1025


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Return a client of the application; its pipeline loop is not started."""
    service = ServiceDef(name="api", promql="up", layer="micro")
    app = create_app(
        QueueWavesConfig(
            prometheus_url="http://127.0.0.1:9",
            services=[service],
            security=SecurityConfig(mode="development"),
        )
    )
    assert isinstance(app, FastAPI)
    return TestClient(app)


def _close_code(client: TestClient, *messages: str) -> int:
    """Send ``messages`` on one connection and return the server's close code."""
    with client.websocket_connect("/ws/stream") as stream:
        for message in messages:
            stream.send_text(message)
        with pytest.raises(WebSocketDisconnect) as closed:
            stream.receive_text()
    return closed.value.code


@pytest.mark.parametrize(
    "message", ["", "ping", "pong", '{"type":"ping"}', '{"type":"pong"}']
)
def test_a_keepalive_leaves_the_connection_open(
    client: TestClient, message: str
) -> None:
    # Only the message after it ends the connection, with the code of its own fault.
    assert _close_code(client, message, message, TOO_LARGE) == 1009


@pytest.mark.parametrize(
    "message",
    [
        "not-json",
        "null",
        "[]",
        '["ping"]',
        '{"type":"tick"}',
        '{"type":true}',
        '{"type":NaN}',
        '{"type":"ping","K":1}',
        '{"type":"ping","type":"pong"}',
        '{"type":"ping","data":{"command":"reset"}}',
    ],
)
def test_every_other_message_ends_the_connection(
    client: TestClient, message: str
) -> None:
    assert _close_code(client, message) == 1003


@pytest.mark.parametrize(
    ("message", "code"),
    [("a" * 1024, 1003), ("é" * 512, 1003), (TOO_LARGE, 1009), ("é" * 513, 1009)],
)
def test_the_size_limit_counts_utf8_bytes(
    client: TestClient, message: str, code: int
) -> None:
    assert _close_code(client, message) == code
