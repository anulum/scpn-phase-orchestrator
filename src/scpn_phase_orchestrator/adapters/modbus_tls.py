# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Modbus adapter with TLS authentication

"""Secure Modbus TCP adapter with mutual TLS.

Wraps pymodbus with an ``ssl.SSLContext`` for certificate-authenticated
connections to SCADA endpoints per IEC 62443 zone/conduit requirements.
Server certificate verification is always enabled: pass ``ca_cert_path`` for a
deployment CA bundle or rely on the operating-system trust store.
"""

from __future__ import annotations

import socket
import ssl
from importlib import import_module
from pathlib import Path
from typing import Any

from scpn_phase_orchestrator.adapters._schema import (
    require_non_empty_str,
    require_register_number,
    require_tcp_port,
)

__all__ = ["SecureModbusAdapter", "HAS_PYMODBUS"]

# pymodbus is optional and ships no type information, so its client is typed as Any;
# without it the name is None and the adapter refuses to connect.
ModbusTlsClient: Any
_EXCHANGE_ERRORS: tuple[type[Exception], ...]
try:
    ModbusTlsClient = import_module("pymodbus.client").ModbusTlsClient
    _EXCHANGE_ERRORS = (OSError, import_module("pymodbus.exceptions").ModbusException)
except (ImportError, AttributeError):
    ModbusTlsClient = None
    _EXCHANGE_ERRORS = (OSError,)
    HAS_PYMODBUS = False
else:
    HAS_PYMODBUS = True


class _HostContext(ssl.SSLContext):
    """A client context that checks every certificate against one host.

    pymodbus wraps its socket without the name of the server. A context that
    verifies host names refuses such a socket, so this one supplies the name.
    """

    expected_host: str

    def wrap_socket(
        self,
        sock: socket.socket,
        server_side: bool = False,
        do_handshake_on_connect: bool = True,
        suppress_ragged_eofs: bool = True,
        server_hostname: str | bytes | None = None,
        session: ssl.SSLSession | None = None,
    ) -> ssl.SSLSocket:
        """Wrap a client socket and expect ``expected_host`` at the other end."""
        return super().wrap_socket(
            sock,
            server_side=server_side,
            do_handshake_on_connect=do_handshake_on_connect,
            suppress_ragged_eofs=suppress_ragged_eofs,
            server_hostname=self.expected_host,
            session=session,
        )


class SecureModbusAdapter:
    """Modbus TCP client with TLS mutual authentication.

    Parameters
    ----------
    host : str
        Target Modbus device hostname or IP.
    port : int
        TCP port (default Modbus/TLS: 802).
    tls_cert_path : str | Path
        Path to client certificate (PEM).
    tls_key_path : str | Path
        Path to client private key (PEM).
    ca_cert_path : str | Path | None
        Optional CA bundle (PEM) for server verification. When omitted, the
        operating-system trust store is used. Server verification is never
        disabled by this adapter.
    """

    def __init__(
        self,
        host: str,
        port: int,
        tls_cert_path: str | Path,
        tls_key_path: str | Path,
        ca_cert_path: str | Path | None = None,
    ) -> None:
        self._host = require_non_empty_str(host, field="Modbus host")
        self._port = require_tcp_port(port, field="Modbus port")
        self._cert = Path(tls_cert_path)
        self._key = Path(tls_key_path)
        self._ca = Path(ca_cert_path) if ca_cert_path is not None else None
        self._ctx = self._build_tls_context()
        self._client = self._connect()

    def _build_tls_context(self) -> ssl.SSLContext:
        # Filename only in the raised message — full paths to key material
        # must never surface in error strings that may reach logs or clients.
        """Build the mutual-TLS SSL context for the Modbus connection."""
        if not self._cert.exists():
            raise ConnectionError(f"TLS certificate not found: {self._cert.name}")
        if not self._key.exists():
            raise ConnectionError(f"TLS key not found: {self._key.name}")
        if self._ca is not None and not self._ca.exists():
            raise ConnectionError(f"TLS CA bundle not found: {self._ca.name}")
        try:
            ctx = _HostContext(ssl.PROTOCOL_TLS_CLIENT)
            ctx.expected_host = self._host
            ctx.load_cert_chain(certfile=str(self._cert), keyfile=str(self._key))
            if self._ca is not None:
                ctx.load_verify_locations(cafile=str(self._ca))
            else:
                ctx.load_default_certs(ssl.Purpose.SERVER_AUTH)
            ctx.check_hostname = True
            ctx.verify_mode = ssl.CERT_REQUIRED
            return ctx
        except ssl.SSLError:
            raise ConnectionError("TLS context creation failed") from None

    def _connect(self) -> Any:
        """Open the mutual-TLS Modbus TCP connection."""
        if ModbusTlsClient is None:
            raise ConnectionError(
                "pymodbus is required for Modbus TLS. Install: pip install pymodbus"
            )
        client = ModbusTlsClient(
            host=self._host,
            port=self._port,
            sslctx=self._ctx,
        )
        if not client.connect():
            raise ConnectionError("Modbus TLS connection failed")
        return client

    def read_register(self, address: int) -> int:
        """Read a single holding register.

        Raises ConnectionError if the read fails or returns an error frame.

        Parameters
        ----------
        address : int
            Modbus register address, 0 to 65535.

        Returns
        -------
        int
            The holding-register value.

        Raises
        ------
        ConnectionError
            If the connection fails or the device returns a Modbus error frame.
        ValueError
            If the address does not fit into 16 bits.
        """
        address = require_register_number(address, field="address")
        try:
            result = self._client.read_holding_registers(address, count=1)
        except _EXCHANGE_ERRORS:
            raise ConnectionError(f"Modbus read failed at address {address}") from None
        if result.isError():
            raise ConnectionError(f"Modbus read error at address {address}: {result}")
        return int(result.registers[0])

    def write_register(self, address: int, value: int) -> None:
        """Write a single holding register.

        Raises ConnectionError if the write fails.

        Parameters
        ----------
        address : int
            Modbus register address, 0 to 65535.
        value : int
            Register value to write, 0 to 65535.

        Raises
        ------
        ConnectionError
            If the connection fails or the device returns a Modbus error frame.
        ValueError
            If the address or the value does not fit into 16 bits.
        """
        address = require_register_number(address, field="address")
        value = require_register_number(value, field="value")
        try:
            result = self._client.write_register(address, value)
        except _EXCHANGE_ERRORS:
            raise ConnectionError(f"Modbus write failed at address {address}") from None
        if result.isError():
            raise ConnectionError(f"Modbus write error at address {address}: {result}")

    def validate_connection(self) -> bool:
        """Return True if the TLS-wrapped Modbus connection is active.

        Returns
        -------
        bool
            Return True if the TLS-wrapped Modbus connection is active.
        """
        try:
            return bool(self._client.connected)
        # Every supported pymodbus answers this from its socket field.
        except (AttributeError, OSError, RuntimeError):  # pragma: no cover
            return False

    def close(self) -> None:
        """Close the Modbus/TLS client when the pymodbus client exposes close()."""
        close = getattr(self._client, "close", None)
        # Every supported pymodbus client has this method.
        if callable(close):  # pragma: no branch
            close()

    def __enter__(self) -> SecureModbusAdapter:
        """Return self for context-manager use."""
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Close the client on context-manager exit."""
        self.close()
