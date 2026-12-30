# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — who may use the HTTP server of a simulation

"""Who may use the HTTP server of a simulation.

With a configured key every request needs it, as the header ``X-API-Key``. A
browser cannot add a header to a page or a WebSocket, so it signs in once with
the key and gets a session cookie. The cookie holds a random token, never the
key, and ends with the server process.

A browser also sends the cookie for a page of another server on the same host.
A session therefore opens a stream or changes the simulation only when the
``Origin`` header names the address that the request asked for.

The module needs FastAPI; ``runtime.server`` imports it once FastAPI is there.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from secrets import token_hex, token_urlsafe

from fastapi import FastAPI, HTTPException, Response, WebSocket
from fastapi.requests import HTTPConnection

from scpn_phase_orchestrator.runtime.network_security import http_api_key_matches

__all__ = [
    "MAX_SESSIONS",
    "SESSION_SECONDS",
    "SIGN_IN_HTML",
    "HttpAccess",
    "add_access",
]

_REFUSAL = "Invalid or missing X-API-Key"

#: How long a browser stays signed in.
SESSION_SECONDS = 12 * 3600
#: Sessions held at once; a further sign-in ends the oldest one.
MAX_SESSIONS = 64

SIGN_IN_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>SPO Dashboard: sign in</title>
<style>
body { font-family: monospace; background: #1a1a2e; color: #e0e0e0; margin: 2em; }
h1 { color: #7b2ff7; }
input, button { font-family: monospace; padding: 8px 16px; margin-right: 8px; }
</style>
</head>
<body>
<h1>SCPN Phase Orchestrator</h1>
<form id="sign-in">
  <label for="key">API key</label>
  <input id="key" type="password" autocomplete="current-password" required>
  <button>Sign in</button>
</form>
<p id="answer" role="status"></p>
<script>
document.getElementById('sign-in').addEventListener('submit', async event => {
  event.preventDefault();
  const bytes = new TextEncoder().encode(document.getElementById('key').value);
  const answer = await fetch('/api/session', {
    method: 'POST', headers: {'X-API-Key': String.fromCharCode(...bytes)}});
  if (answer.ok) { location.reload(); return; }
  document.getElementById('answer').textContent = 'The key was not accepted.';
});
</script>
</body>
</html>"""


class HttpAccess:
    """Decide whose request it is, by the key or by a browser session.

    Parameters
    ----------
    api_key : str | None
        The key that every request needs, or ``None`` for a server that is open
        to whoever reaches its address.
    max_streams : int
        Number of WebSocket streams that may be open at once.
    session_seconds : float
        How long a browser stays signed in.
    """

    def __init__(
        self,
        api_key: str | None,
        *,
        max_streams: int = 32,
        session_seconds: float = SESSION_SECONDS,
    ) -> None:
        self._api_key = api_key
        self._max_streams = max_streams
        self._streams = 0
        self._session_seconds = session_seconds
        self._sessions: dict[str, float] = {}
        # Cookies are shared by all ports of a host: each server has its own name.
        self.cookie = f"spo_session_{token_hex(4)}"

    @property
    def keyed(self) -> bool:
        """Return whether requests need the key."""
        return self._api_key is not None

    def identity(self, connection: HTTPConnection) -> str | None:
        """Return whose allowance the request uses, or ``None`` to refuse it.

        A header with a wrong key is refused, also beside a valid session.

        Parameters
        ----------
        connection : HTTPConnection
            The request, or the handshake of a websocket.

        Returns
        -------
        str or None
            What the rate limit counts the request under: the key, or the address of
            the caller where no key is configured.
        """
        if self._api_key is None:
            return connection.client.host if connection.client is not None else "local"
        supplied = connection.headers.get("x-api-key")
        if supplied is None:
            return self._api_key if self._signed_in(connection) else None
        return self._api_key if self.holds_key(connection) else None

    def holds_key(self, connection: HTTPConnection) -> bool:
        """Return whether the request itself carries the configured key.

        Parameters
        ----------
        connection : HTTPConnection
            The request, or the handshake of a websocket.

        Returns
        -------
        bool
            ``False`` also where no key is configured.
        """
        return self._api_key is not None and http_api_key_matches(
            connection.headers.get("x-api-key"), self._api_key
        )

    @asynccontextmanager
    async def stream(self, websocket: WebSocket) -> AsyncIterator[bool]:
        """Accept a stream and count it while the block runs.

        Parameters
        ----------
        websocket : WebSocket
            The stream that asks to be accepted.

        Returns
        -------
        AsyncIterator[bool]
            Whether the stream was accepted. A refused one is closed already.
        """
        if self.identity(websocket) is None:
            await websocket.close(code=1008, reason=_REFUSAL)
            yield False
            return
        if self._streams >= self._max_streams:
            await websocket.close(code=1013, reason="Too many streams")
            yield False
            return
        self._streams += 1
        try:
            await websocket.accept()
            yield True
        finally:
            self._streams -= 1

    def open_session(self) -> str:
        """Open a session and forget the ended ones.

        Returns
        -------
        str
            The token that the cookie of the browser holds.
        """
        now = time.monotonic()
        live = {token: end for token, end in self._sessions.items() if end > now}
        while len(live) >= MAX_SESSIONS:
            del live[next(iter(live))]
        token = token_urlsafe(32)
        live[token] = now + self._session_seconds
        self._sessions = live
        return token

    def close_session(self, connection: HTTPConnection) -> None:
        """End the session of the request, if it has one.

        Parameters
        ----------
        connection : HTTPConnection
            The request, or the handshake of a websocket.
        """
        self._sessions.pop(connection.cookies.get(self.cookie, ""), None)

    def _signed_in(self, connection: HTTPConnection) -> bool:
        """Return whether the request belongs to a session that has not ended."""
        end = self._sessions.get(connection.cookies.get(self.cookie, ""), 0.0)
        if end <= time.monotonic():
            return False
        if connection.scope.get("method") in {"GET", "HEAD"}:
            return True
        origin = connection.headers.get("origin", "")
        host = connection.headers.get("host", "")
        return bool(host) and origin.partition("://")[2].lower() == host.lower()


def add_access(
    app: FastAPI, access: HttpAccess
) -> Callable[[HTTPConnection], Awaitable[str]]:
    """Add the sign-in of a browser to an application.

    Parameters
    ----------
    app : FastAPI
        The application. Without a key it gets no address to sign in.
    access : HttpAccess
        Who may use the application.

    Returns
    -------
    Callable[[HTTPConnection], Awaitable[str]]
        The dependency of every address that needs the key. It returns whose
        allowance the request uses, and answers 401 to a request without access.

    Raises
    ------
    HTTPException
        From the dependency and the added addresses, with status 401, for a request
        without access.
    """

    async def require_access(connection: HTTPConnection) -> str:
        """Return whose request it is, else refuse it."""
        identity = access.identity(connection)
        if identity is None:
            raise HTTPException(status_code=401, detail=_REFUSAL)
        return identity

    async def sign_in(connection: HTTPConnection) -> Response:
        """Handle POST /api/session: give a browser with the key a session."""
        if not access.holds_key(connection):
            raise HTTPException(status_code=401, detail=_REFUSAL)
        answer = Response(status_code=204)
        answer.set_cookie(
            access.cookie,
            access.open_session(),
            max_age=SESSION_SECONDS,
            httponly=True,
            samesite="strict",
            secure=connection.url.scheme == "https",
        )
        return answer

    async def sign_out(connection: HTTPConnection) -> Response:
        """Handle DELETE /api/session: end the session of the browser."""
        await require_access(connection)
        access.close_session(connection)
        answer = Response(status_code=204)
        answer.delete_cookie(access.cookie)
        return answer

    if access.keyed:
        app.post("/api/session", status_code=204)(sign_in)
        app.delete("/api/session", status_code=204)(sign_out)
    return require_access
