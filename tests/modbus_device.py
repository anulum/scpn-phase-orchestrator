# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Modbus device for the adapter tests

"""A small Modbus server on a free local port, with or without TLS."""

from __future__ import annotations

import socket
import ssl
import struct
import threading

HOST = "127.0.0.1"
DEADLINE_S = 20.0


class Device:
    """A device with the holding registers 5 and 6.

    It answers one client at a time: function 3 reads registers and function 6
    writes one. A register that it does not have gives the error code 2. With
    ``hangs_up`` it closes the connection instead of answering.
    """

    def __init__(self, context: ssl.SSLContext | None = None) -> None:
        self.registers = {5: 4711, 6: 7}
        self.clients: list[object] = []
        self.hangs_up = False
        self._context = context
        self._listener = socket.create_server((HOST, 0))
        self._listener.settimeout(0.1)
        self.port: int = self._listener.getsockname()[1]
        self._stopping = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def __enter__(self) -> Device:
        """Return the running device."""
        return self

    def __exit__(self, *_: object) -> None:
        """Stop the device."""
        self.stop()

    def stop(self) -> None:
        """Leave the client and close the port."""
        self._stopping.set()
        self._thread.join(DEADLINE_S)
        self._listener.close()

    def _serve(self) -> None:
        """Serve one client after another; a failed handshake ends only itself."""
        while not self._stopping.is_set():
            try:
                connection, _ = self._listener.accept()
            except TimeoutError:
                continue
            connection.settimeout(DEADLINE_S)
            with connection:
                try:
                    if self._context is None:
                        self.clients.append(None)
                        self._answer(connection)
                        continue
                    with self._context.wrap_socket(connection, server_side=True) as tls:
                        self.clients.append((tls.getpeercert() or {}).get("subject"))
                        self._answer(tls)
                except OSError:
                    continue

    def _answer(self, connection: socket.socket) -> None:
        """Answer requests until the client leaves or the device stops."""
        connection.settimeout(0.1)
        while not self._stopping.is_set():
            try:
                request = connection.recv(260)
            except TimeoutError:
                continue
            if self.hangs_up or not request:
                return
            transaction, _, _, unit, function, address, value = struct.unpack(
                ">HHHBBHH", request
            )
            asked = range(address, address + (value if function == 3 else 1))
            if not self.registers.keys() >= set(asked):
                body = bytes([function | 0x80, 2])
            elif function == 3:
                values = [self.registers[number] for number in asked]
                body = struct.pack(f">BB{value}H", 3, 2 * value, *values)
            else:
                self.registers[address] = value
                body = request[7:]
            header = struct.pack(">HHHB", transaction, 0, len(body) + 1, unit)
            connection.sendall(header + body)
