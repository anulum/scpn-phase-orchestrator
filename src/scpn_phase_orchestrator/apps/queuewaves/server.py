# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — QueueWaves FastAPI server

"""FastAPI assembly for QueueWaves read-only monitoring surfaces.

``create_app`` wires configured collection, phase computation, anomaly
detection, alert dispatch, REST endpoints, and a read-only WebSocket stream into
one ASGI app. Production mode requires an API key and rate limits requests
before exposing state. Incoming WebSocket messages must be explicit keepalives;
the server does not accept remote actuation commands.
"""

import asyncio
import json
import logging
import os
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast

from scpn_phase_orchestrator._json_input import decode_json
from scpn_phase_orchestrator.apps.queuewaves.alerter import WebhookAlerter
from scpn_phase_orchestrator.apps.queuewaves.collector import PrometheusCollector
from scpn_phase_orchestrator.apps.queuewaves.config import QueueWavesConfig, load_config
from scpn_phase_orchestrator.apps.queuewaves.detector import AnomalyDetector
from scpn_phase_orchestrator.apps.queuewaves.oneshot import (
    MissingDataError,
    check_once,
)
from scpn_phase_orchestrator.apps.queuewaves.pipeline import (
    PhaseComputePipeline,
    PipelineSnapshot,
)
from scpn_phase_orchestrator.runtime.network_security import (
    FixedWindowRateLimiter,
    http_api_key_matches,
)

if TYPE_CHECKING:
    from fastapi import FastAPI, WebSocket

_HTTPError: type[Exception]
try:
    from httpx import HTTPError as _HTTPXError
except ImportError:  # pragma: no cover
    # httpx is optional; without it a base I/O error stands in for its HTTPError.
    _HTTPError = OSError
else:
    _HTTPError = _HTTPXError

_IO_ERRORS: tuple[type[BaseException], ...] = (
    ConnectionError,
    RuntimeError,
    OSError,
    _HTTPError,
)

__all__ = ["create_app"]

logger = logging.getLogger(__name__)

_MAX_HISTORY = 500
_MAX_WEBSOCKET_MESSAGE_BYTES = 1024
_MAX_WAITING_MESSAGES = 64
_KEEPALIVE_TYPES = frozenset({"ping", "pong"})

_T = TypeVar("_T")


def create_app(cfg: QueueWavesConfig) -> object:
    """Build a FastAPI application wired to the given config.

    Parameters
    ----------
    cfg : QueueWavesConfig
        The configuration object.

    Returns
    -------
    object
        A FastAPI application wired to the given config.

    Raises
    ------
    ValueError
        If the inputs are invalid or inconsistent.
    RuntimeError
        If the operation fails.
    HTTPException
        If the request is invalid.
    """
    from fastapi import (
        Depends,
        FastAPI,
        Header,
        HTTPException,
        Request,
        WebSocket,
        WebSocketDisconnect,
    )
    from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
    from fastapi.staticfiles import StaticFiles

    queries = {svc.name: svc.promql for svc in cfg.services}
    collector = PrometheusCollector(cfg.prometheus_url, queries, cfg.buffer_length)
    pipeline = PhaseComputePipeline(cfg)
    detector = AnomalyDetector(cfg.thresholds)
    alerter = WebhookAlerter(cfg.alert_sinks, cfg.thresholds.cooldown_seconds)

    history: deque[PipelineSnapshot] = deque(maxlen=_MAX_HISTORY)
    active_anomalies: list[Any] = []
    streams: set[asyncio.Queue[str]] = set()
    mode = cfg.security.mode.strip().lower()
    if mode not in ("development", "production"):
        raise ValueError("QueueWaves security.mode must be development or production")
    api_key = os.environ.get(cfg.security.api_key_env)
    if mode == "production" and not api_key:
        raise RuntimeError(
            f"{cfg.security.api_key_env} is required when QueueWaves runs in "
            "production, the mode of a configuration that names none; set the key, or "
            "security.mode: development for a server that only this computer reaches"
        )
    rate_limit = cfg.security.rate_limit_per_minute if mode == "production" else 0
    if rate_limit < 0:
        raise ValueError("QueueWaves rate_limit_per_minute must be non-negative")
    limiter = FixedWindowRateLimiter(rate_limit) if rate_limit > 0 else None

    async def _require_network_access(
        request: Request,
        x_api_key: str | None = Header(None),
    ) -> None:
        """Assert network access is permitted, else raise."""
        if api_key is None:
            identity = request.client.host if request.client is not None else "local"
        elif not http_api_key_matches(x_api_key, api_key):
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")
        else:
            identity = api_key
        if limiter is not None and not limiter.allow(identity):
            raise HTTPException(status_code=429, detail="Rate limit exceeded")

    def _broadcast(msg: dict[str, Any]) -> None:
        """Queue a message for every websocket client without waiting for any."""
        payload = json.dumps(msg, allow_nan=False)
        for waiting in streams:
            if waiting.full():
                waiting.get_nowait()
            waiting.put_nowait(payload)

    watch: asyncio.Task[None] | None = None

    async def _pipeline_loop() -> None:
        """Run the detection pipeline loop until cancelled."""
        nonlocal active_anomalies
        while True:
            try:
                await collector.scrape()
            except _IO_ERRORS:
                logger.warning("scrape cycle failed", exc_info=True)

            signals = collector.get_signal_arrays()
            if not signals:
                await asyncio.sleep(cfg.scrape_interval_s)
                continue

            snap = pipeline.tick(signals)
            history.append(snap)

            anomalies = detector.detect(snap)
            active_anomalies = anomalies

            tick_msg = {"type": "tick", "data": snap.to_dict()}
            _broadcast(tick_msg)

            for a in anomalies:
                _broadcast(
                    {
                        "type": "anomaly",
                        "data": {
                            "type": a.type,
                            "severity": a.severity,
                            "service": a.service,
                            "message": a.message,
                            "value": a.value,
                            "tick": a.tick,
                        },
                    }
                )

            if anomalies:
                try:
                    await alerter.send(anomalies)
                except _IO_ERRORS:
                    logger.warning("alert send failed", exc_info=True)

            await asyncio.sleep(cfg.scrape_interval_s)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        """Manage the server application lifespan (startup and shutdown)."""
        nonlocal watch
        watch = asyncio.create_task(_pipeline_loop())
        watch.add_done_callback(_log_end)
        yield
        watch.cancel()
        await asyncio.wait({watch})
        await collector.close()

    app = FastAPI(title="QueueWaves", version="0.1.0", lifespan=_lifespan)

    static_dir = Path(__file__).parent / "static"
    if static_dir.is_dir():
        app.mount(
            "/static",
            StaticFiles(directory=str(static_dir), html=True),
            name="static",
        )

    # --- REST endpoints ---

    @app.get("/api/v1/health", dependencies=[Depends(_require_network_access)])
    async def health() -> Any:
        """Handle GET /api/v1/health — liveness check with tick counter."""
        stopped = _has_ended(watch)
        return JSONResponse(
            {"status": "stopped" if stopped else "ok", "tick": pipeline.tick_count},
            status_code=503 if stopped else 200,
        )

    @app.get("/api/v1/state", dependencies=[Depends(_require_network_access)])
    async def state() -> Any:
        """Handle GET /api/v1/state — return latest pipeline snapshot."""
        if not history:
            return JSONResponse({"error": "no data yet"}, status_code=503)
        return history[-1].to_dict()

    @app.get("/api/v1/state/history", dependencies=[Depends(_require_network_access)])
    async def state_history(n: int = 100) -> list[dict[str, Any]]:
        """Handle GET /api/v1/state/history — return last n snapshots."""
        return [s.to_dict() for s in _tail_page(list(history), n)]

    @app.get("/api/v1/anomalies", dependencies=[Depends(_require_network_access)])
    async def anomalies() -> list[dict[str, Any]]:
        """Handle GET /api/v1/anomalies — return active anomaly list."""
        return [
            {
                "type": a.type,
                "severity": a.severity,
                "service": a.service,
                "value": a.value,
                "message": a.message,
                "tick": a.tick,
            }
            for a in active_anomalies
        ]

    @app.get("/api/v1/services", dependencies=[Depends(_require_network_access)])
    async def services() -> list[dict[str, Any]]:
        """Handle GET /api/v1/services — return per-service phase state."""
        if not history:
            return []
        snap = history[-1]
        return [
            {
                "name": s.name,
                "layer": s.layer,
                "phase": s.phase,
                "omega": s.omega,
                "imprint": s.imprint,
                "coherence": s.coherence,
            }
            for s in snap.services
        ]

    @app.get("/api/v1/plv", dependencies=[Depends(_require_network_access)])
    async def plv() -> dict[str, Any]:
        """Handle GET /api/v1/plv — return cross-layer PLV matrix."""
        if not history:
            return {"matrix": []}
        return {"matrix": history[-1].plv_matrix}

    @app.get(
        "/api/v1/metrics/prometheus", dependencies=[Depends(_require_network_access)]
    )
    async def prom_metrics() -> PlainTextResponse:
        """Handle GET /api/v1/metrics/prometheus — export Prometheus text metrics."""
        lines: list[str] = []
        if history:
            snap = history[-1]
            lines.append(f"queuewaves_r_good {snap.r_good:.6f}")
            lines.append(f"queuewaves_r_bad {snap.r_bad:.6f}")
            lines.append(f"queuewaves_r_bad_limit {snap.r_bad_limit:.6f}")
            lines.append(f'queuewaves_regime{{name="{snap.regime}"}} 1')
            lines.append(f"queuewaves_tick {snap.tick}")
            for svc in snap.services:
                lines.append(
                    f'queuewaves_phase{{service="{svc.name}"}} {svc.phase:.6f}'
                )
                lines.append(
                    f'queuewaves_imprint{{service="{svc.name}"}} {svc.imprint:.6f}'
                )
        return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain")

    @app.post("/api/v1/check", dependencies=[Depends(_require_network_access)])
    async def check() -> Any:
        """Handle POST /api/v1/check — analyse one window apart from the watch."""
        try:
            result = await check_once(cfg)
        except MissingDataError:
            return JSONResponse({"error": "not enough data"}, status_code=503)
        snap = result.snapshot
        return {
            "r_good": snap.r_good,
            "r_bad": snap.r_bad,
            "regime": snap.regime,
            "anomalies": [
                {"type": a.type, "severity": a.severity, "message": a.message}
                for a in result.anomalies
            ],
        }

    @app.get("/")
    async def root() -> Any:
        """Handle GET / — serve dashboard index or fallback text."""
        index = static_dir / "index.html"
        if index.exists():
            return FileResponse(str(index))
        msg = "QueueWaves is running. No dashboard found."  # pragma: no cover
        return PlainTextResponse(msg)  # pragma: no cover

    # --- WebSocket ---

    @app.websocket("/ws/stream")
    async def ws_stream(websocket: WebSocket) -> None:
        """Read-only observer stream with keepalive-only inbound messages."""
        ws_key = websocket.headers.get("x-api-key")
        if api_key is not None and not http_api_key_matches(ws_key, api_key):
            await websocket.close(code=1008, reason="Invalid or missing X-API-Key")
            return
        if limiter is not None:
            identity = api_key or "websocket"
            if not limiter.allow(identity):
                await websocket.close(code=1013, reason="Rate limit exceeded")
                return
        await websocket.accept()
        waiting: asyncio.Queue[str] = asyncio.Queue(_MAX_WAITING_MESSAGES)
        streams.add(waiting)
        sender = asyncio.create_task(_send_waiting(websocket, waiting))
        try:
            while True:
                msg = await websocket.receive_text()
                if _websocket_message_exceeds_limit(msg):
                    await websocket.close(code=1009, reason="Message too large")
                    break
                if not _is_keepalive_message(msg):
                    await websocket.close(code=1003, reason="Unsupported message")
                    break
        except WebSocketDisconnect:
            pass
        finally:
            streams.discard(waiting)
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)

    return app


async def _send_waiting(websocket: "WebSocket", waiting: asyncio.Queue[str]) -> None:
    """Send one client its waiting messages at the pace at which it reads."""
    while True:
        await websocket.send_text(await waiting.get())


def _has_ended(watch: asyncio.Task[None] | None) -> bool:
    """Return whether the pipeline loop was started and runs no more."""
    return watch is not None and watch.done()


def _log_end(watch: asyncio.Task[None]) -> None:
    """Log the error that ended the pipeline loop, unless the server stopped it."""
    if not watch.cancelled():
        logger.error("the pipeline loop ended", exc_info=watch.exception())


def _reject_json_constant(token: str) -> None:
    """Raise if the JSON value is a forbidden constant."""
    raise ValueError(f"non-finite JSON constant is not allowed: {token}")


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Return a JSON object with unique keys, else raise."""
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON object key is not allowed: {key}")
        obj[key] = value
    return obj


def _websocket_message_exceeds_limit(msg: str) -> bool:
    """Return whether a websocket message exceeds the size limit."""
    return len(msg.encode("utf-8")) > _MAX_WEBSOCKET_MESSAGE_BYTES


def _tail_page(items: list[_T], n: int) -> list[_T]:
    """Return the last ``n`` items, or an empty page for non-positive ``n``.

    Parameters
    ----------
    items : list[_T]
        Ordered sequence, oldest first.
    n : int
        Number of most-recent items requested.

    Returns
    -------
    list[_T]
        The last ``n`` items. ``items[-n:]`` returns the whole list for
        ``n == 0`` (``[-0:]`` is ``[0:]``) and an arbitrary tail for ``n < 0``,
        so any non-positive ``n`` yields ``[]`` — the correct "last n" answer.
    """
    return items[-n:] if n > 0 else []


def _is_keepalive_message(msg: str) -> bool:
    """Return whether a websocket message is a keepalive."""
    if msg in {"", "ping", "pong"}:
        return True
    try:
        payload = decode_json(
            msg,
            object_pairs_hook=_unique_json_object,
            parse_constant=_reject_json_constant,
        )
    except (json.JSONDecodeError, ValueError):
        return False
    if not isinstance(payload, dict):
        return False
    if set(payload) != {"type"}:
        return False
    msg_type = payload["type"]
    return isinstance(msg_type, str) and msg_type in _KEEPALIVE_TYPES


def run_server(
    config_path: str, host: str | None = None, port: int | None = None
) -> None:
    """Load a configuration and serve it until the process is stopped.

    Parameters
    ----------
    config_path : str
        Filesystem path to the configuration file.
    host : str | None
        Host interface to bind instead of ``server.host`` of the file.
    port : int | None
        Port to bind instead of ``server.port`` of the file.
    """
    import uvicorn

    cfg = load_config(Path(config_path))
    app = create_app(cfg)
    # With uvloop 0.24.0 a client that reads slowly received cut messages.
    uvicorn.run(
        cast("FastAPI", app),
        host=cfg.server.host if host is None else host,
        port=cfg.server.port if port is None else port,
        log_level="info",
        loop="asyncio",
    )
