# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Modbus/TLS adapter client paths

"""Client paths of the Modbus/TLS adapter that need no device error.

A successful register write returns quietly and reaches the client once, and
closing an adapter whose client offers no callable ``close`` is a no-op.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from scpn_phase_orchestrator.adapters.modbus_tls import SecureModbusAdapter


class _RecordingClient:
    """A connected pymodbus-like client that records register writes."""

    def __init__(self) -> None:
        """Start connected with no writes."""
        self.writes: list[tuple[int, int]] = []

    def connect(self) -> bool:
        """Report a successful connection."""
        return True

    def write_register(self, address: int, value: int) -> SimpleNamespace:
        """Record the write and return a successful response."""
        self.writes.append((address, value))
        return SimpleNamespace(isError=lambda: False)


def _adapter(tmp_path: Path, client: object) -> SecureModbusAdapter:
    """Return an adapter bound to ``client`` with the TLS context patched out."""
    cert = tmp_path / "client.pem"
    key = tmp_path / "client.key"
    cert.write_text("dummy-cert")
    key.write_text("dummy-key")
    with (
        patch(
            "scpn_phase_orchestrator.adapters.modbus_tls.ModbusTlsClient",
            return_value=client,
        ),
        patch("scpn_phase_orchestrator.adapters.modbus_tls.ssl") as mock_ssl,
    ):
        mock_ssl.SSLContext.return_value = MagicMock()
        mock_ssl.PROTOCOL_TLS_CLIENT = 2
        mock_ssl.SSLError = Exception
        return SecureModbusAdapter("localhost", 802, cert, key)


def test_successful_write_reaches_the_client_once(tmp_path: Path) -> None:
    """A write the device accepts returns without error."""
    client = _RecordingClient()
    adapter = _adapter(tmp_path, client)

    adapter.write_register(100, 99)

    assert client.writes == [(100, 99)]


class _NonCallableCloseClient(_RecordingClient):
    """A client whose ``close`` attribute is data, not a method."""

    close = 7


@pytest.mark.parametrize(
    "client",
    [_RecordingClient(), _NonCallableCloseClient()],
    ids=["no-close", "not-callable"],
)
def test_close_ignores_a_client_without_a_callable_close(
    tmp_path: Path, client: _RecordingClient
) -> None:
    """Closing is a no-op when the client's ``close`` is absent or not callable."""
    adapter = _adapter(tmp_path, client)

    adapter.close()

    assert client.writes == []
