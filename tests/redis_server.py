# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Redis server for tests

"""A small Redis server on a free local port, with or without TLS.

It speaks the Redis serialisation protocol with the commands that a client needs to
log in, to choose a database and to read, write and delete a string. Like a server
before Redis 6 it does not know HELLO. The tests of the store run against
``redis-server`` too where that program is installed, so the two cannot drift apart
unnoticed.
"""

from __future__ import annotations

import contextlib
import socket
import socketserver
import ssl
import threading

HOST = "127.0.0.1"
DEADLINE_S = 20.0


class LocalRedis(socketserver.ThreadingTCPServer):
    """A server with several databases that hold strings and lists.

    With a ``password`` a client must log in first. A ``silent`` server accepts
    connections and answers nothing.
    """

    daemon_threads = True
    block_on_close = False

    def __init__(
        self,
        context: ssl.SSLContext | None = None,
        password: str | None = None,
        *,
        silent: bool = False,
    ) -> None:
        super().__init__((HOST, 0), _Client)
        self.context = context
        self.password = password
        self.silent = silent
        self.values: dict[tuple[int, bytes], bytes | list[bytes]] = {}
        self.connections: list[socket.socket] = []
        self.port: int = self.socket.getsockname()[1]
        self._thread = threading.Thread(target=self.serve_forever, args=(0.05,))
        self._thread.start()

    def __exit__(self, *_: object) -> None:
        """Stop the server and leave every client."""
        self.stop()

    def stop(self) -> None:
        """Close the port and every connection."""
        self.shutdown()
        self._thread.join(DEADLINE_S)
        self.server_close()
        for connection in self.connections:
            # The thread of the client still holds the socket, so a close is not enough.
            with contextlib.suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)


class _Client(socketserver.StreamRequestHandler):
    """The conversation with one client."""

    server: LocalRedis
    timeout = DEADLINE_S

    def handle(self) -> None:
        """Answer commands until the client leaves or the connection breaks."""
        context = self.server.context
        try:
            peer = self.request
            if context is not None:
                peer = context.wrap_socket(peer, server_side=True)
            self.server.connections.append(peer)
            with peer.makefile("rb") as stream:
                database, trusted = 0, self.server.password is None
                while header := stream.readline():
                    words = [
                        stream.read(int(stream.readline()[1:]) + 2)[:-2]
                        for _ in range(int(header[1:]))
                    ]
                    if self.server.silent:
                        continue
                    if words[0].upper() == b"AUTH":
                        trusted = words[-1].decode() == self.server.password
                        answer = b"+OK" if trusted else b"-WRONGPASS wrong password"
                    elif words[0].upper() == b"HELLO":
                        answer = b"-ERR unknown command"
                    elif not trusted:
                        answer = b"-NOAUTH Authentication required."
                    elif words[0].upper() == b"SELECT":
                        database, answer = int(words[1]), b"+OK"
                    else:
                        answer = self._run(database, *words)
                    peer.sendall(answer + b"\r\n")
        except (OSError, ValueError):
            return

    def _run(self, database: int, name: bytes, key: bytes = b"", *rest: bytes) -> bytes:
        """Return the answer to a command on the values."""
        values, place = self.server.values, (database, key)
        match name.upper():
            case b"SET":
                values[place] = rest[0]
                return b"+OK"
            case b"LPUSH":
                values[place] = list(rest)
                return b":%d" % len(rest)
            case b"DEL":
                return b":%d" % (values.pop(place, None) is not None)
            case b"GET":
                value = values.get(place)
                if value is None:
                    return b"$-1"
                if isinstance(value, list):
                    return b"-WRONGTYPE Operation against another kind of value"
                return b"$%d\r\n%s" % (len(value), value)
        return b"-ERR unknown command"
