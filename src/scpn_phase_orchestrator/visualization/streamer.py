# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — WebXR Manifold Streamer

"""Optional WebSocket streamer for visualization-only manifold broadcasts.

``VisualizerStreamer`` owns its event loop, background thread, client set, and
host/port validation for WebXR or Three.js consumers. Broadcast payloads are
converted into JSON-safe Python values before being sent to connected clients.
The streamer is an outbound visualization adapter only; it does not ingest
commands, mutate simulation state, or provide a control-plane API.

A browser lets every page that is open in it connect to a server on the same
computer and only names the page in the ``Origin`` header. The streamer
therefore accepts pages that this computer serves and those that the caller
names, and refuses the handshake of every other page. A client that is no
browser sends no origin and is accepted.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import threading
from collections.abc import Sequence
from concurrent.futures import Future
from typing import Any, NamedTuple

import numpy as np

try:
    import websockets

    HAS_WEBSOCKETS = True
except ImportError:
    # type ignore: optional websockets dependency uses a None sentinel fallback.
    websockets = None  # type: ignore[assignment]
    HAS_WEBSOCKETS = False

__all__ = ["VisualizerStreamer"]
logger = logging.getLogger(__name__)

_OWN_PAGES = re.compile(
    r"https?://(?:localhost|127(?:\.[0-9]{1,3}){3}|\[::1\])(?::[0-9]{1,5})?"
)
_ORIGIN = re.compile(r"null|[a-z][a-z0-9+.-]*://[^\s/?#@]+")


def _validate_host(host: str) -> str:
    """Return the host as a validated non-empty string, else raise."""
    if not isinstance(host, str) or not host:
        raise ValueError("host must be a non-empty string")
    if any(ord(char) < 32 for char in host):
        raise ValueError("host must not contain control characters")
    return host


def _validate_port(port: int) -> int:
    """Return the port as a validated TCP port integer, else raise."""
    if not isinstance(port, int) or isinstance(port, bool):
        raise ValueError("port must be an integer in [1, 65535]")
    if port < 1 or port > 65535:
        raise ValueError("port must be an integer in [1, 65535]")
    return port


def _validate_origins(origins: Sequence[str]) -> tuple[str, ...]:
    """Return the further origins as a validated tuple, else raise."""
    if isinstance(origins, str):
        raise ValueError("origins must be a sequence of origins, not one string")
    for origin in origins:
        if not isinstance(origin, str) or not _ORIGIN.fullmatch(origin):
            raise ValueError(
                "origins must hold scheme://host[:port] without a path, or null"
            )
    return tuple(origins)


class _Server(NamedTuple):
    """The parts of a running server that other threads use."""

    thread: threading.Thread
    loop: asyncio.AbstractEventLoop
    stopping: asyncio.Event


class VisualizerStreamer:
    """Real-time Manifold Streamer for WebXR / Three.js visualization.

    Broadcasts phase states, metric tensors (h_munu), and topological
    metrics via WebSockets at high frequency (60Hz target).
    Enables holographic 3D visualization of the synchronization manifold.

    Parameters
    ----------
    host : str
        Address to listen on.
    port : int
        TCP port to listen on.
    origins : Sequence[str]
        Pages that may read the stream beside those that this computer serves,
        each as ``scheme://host[:port]``. ``null`` admits a page opened from a
        file, and with it every page that hides its origin.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        *,
        origins: Sequence[str] = (),
    ):
        self.host = _validate_host(host)
        self.port = _validate_port(port)
        self.origins = _validate_origins(origins)
        self._clients: set[Any] = set()
        self._server: _Server | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        """Start the WebSocket server in a background thread.

        The call returns when the server accepts clients. It does nothing if
        the server runs already.

        Raises
        ------
        RuntimeError
            If ``websockets`` is not installed or the server cannot listen on
            the configured host and port.
        """
        if not HAS_WEBSOCKETS:
            msg = "websockets required: pip install scpn-phase-orchestrator[queuewaves]"
            raise RuntimeError(msg)
        with self._lock:
            if self._server is not None:
                return
            started: Future[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = Future()
            thread = threading.Thread(target=self._run, args=(started,), daemon=True)
            thread.start()
            try:
                self._server = _Server(thread, *started.result())
            except Exception as exc:
                msg = f"visualizer cannot listen on {self.host}:{self.port}"
                raise RuntimeError(msg) from exc

    def stop(self) -> None:
        """Close the server and its connections and wait until they are closed.

        Broadcasts made before this call are still sent. The streamer can be
        started again. A client that does not answer the closing handshake
        delays the return by the closing time limit of ``websockets``.
        """
        with self._lock:
            server, self._server = self._server, None
            if server is None:
                return
            server.loop.call_soon_threadsafe(server.stopping.set)
        server.thread.join()

    def _run(
        self, started: Future[tuple[asyncio.AbstractEventLoop, asyncio.Event]]
    ) -> None:
        """Run the server in this thread; hand a failed start to the caller."""
        try:
            asyncio.run(self._serve(started))
        except Exception as exc:
            started.set_exception(exc)

    async def _serve(
        self, started: Future[tuple[asyncio.AbstractEventLoop, asyncio.Event]]
    ) -> None:
        """Accept clients until ``stop`` sets the event."""
        stopping = asyncio.Event()
        named = [re.compile(re.escape(origin)) for origin in self.origins]
        async with websockets.serve(
            self._handler,
            self.host,
            self.port,
            origins=[None, _OWN_PAGES, *named],
        ):
            started.set_result((asyncio.get_running_loop(), stopping))
            await stopping.wait()

    async def _handler(self, websocket: Any) -> None:
        """Keep one client registered for broadcasts until it disconnects."""
        self._clients.add(websocket)
        try:
            await websocket.wait_closed()
        finally:
            self._clients.discard(websocket)

    def broadcast(self, data: dict[str, Any]) -> None:
        """Send simulation state to all connected visualization clients.

        The call does not wait for the clients. Data that JSON cannot express,
        for example a value that is not finite, is not sent and leaves a
        warning in the log.

        Parameters
        ----------
        data : dict[str, Any]
            Payload of JSON values, NumPy arrays and NumPy scalars.
        """
        if not self._clients:
            return
        try:
            message = json.dumps(self._json_safe(data), allow_nan=False)
        except (TypeError, ValueError) as exc:
            logger.warning("visualizer.broadcast_refused: %s", exc)
            return
        with self._lock:
            if self._server is not None:
                self._server.loop.call_soon_threadsafe(self._send, message)

    def _send(self, message: str) -> None:
        """Send a message to the clients connected now; runs in the event loop."""
        websockets.broadcast(self._clients, message)

    def _json_safe(self, data: Any) -> Any:
        """Return ``value`` as a JSON-safe payload, else raise."""
        if isinstance(data, dict):
            return {k: self._json_safe(v) for k, v in data.items()}
        if isinstance(data, list):
            return [self._json_safe(v) for v in data]
        if isinstance(data, tuple):
            return [self._json_safe(v) for v in data]
        if isinstance(data, np.ndarray):
            if np.issubdtype(data.dtype, np.floating) and not np.all(np.isfinite(data)):
                raise ValueError("array values must be finite")
            return data.tolist()
        if isinstance(data, np.generic):
            return self._json_safe(data.item())
        if isinstance(data, float) and not math.isfinite(data):
            raise ValueError("float values must be finite")
        if isinstance(data, (str, int, float, bool)) or data is None:
            return data
        raise TypeError(f"Object of type {type(data)!r} is not JSON serializable")
