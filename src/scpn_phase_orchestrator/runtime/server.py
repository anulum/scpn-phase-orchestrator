# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Web dashboard server

"""FastAPI server for real-time simulation monitoring.

Usage:
    from scpn_phase_orchestrator.runtime.server import create_app
    app = create_app("domainpacks/minimal_domain/binding_spec.yaml")

    Save that object in an ASGI module, then run it with an ASGI server such as
    ``uvicorn app:app --host 127.0.0.1 --port 8080``.

    # Production profile requires API key authentication and rate limiting:
    SPO_ENV=production SPO_API_KEY=<strong-api-key> uvicorn app:app
    # With SPO_API_KEY set, every endpoint except /api/health needs the key as
    # the X-API-Key header, or the session of a browser that signed in with it.
    # Development mode remains local by default; do not deploy it externally.

Endpoints:
    GET  /             HTML dashboard, or the page to sign in
    GET  /api/state    Current UPDE state (JSON)
    GET  /api/studio-feed  Live STUDIO feed envelope (JSON)
    POST /api/step     Advance one step
    POST /api/reset    Reset simulation
    GET  /api/config   Binding spec summary
    GET  /api/metrics  Prometheus metrics
    GET  /api/health   Health of the simulation, never behind the key
    POST /api/session  Sign a browser in; DELETE signs it out (with a key only)
    WS   /ws/stream    Real-time WebSocket stream (read-only observer),
                       at most SPO_MAX_STREAMS at once (32)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias
from urllib.parse import quote

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator import __version__
from scpn_phase_orchestrator.binding.loader import load_binding_spec
from scpn_phase_orchestrator.binding.types import BindingSpec
from scpn_phase_orchestrator.coupling.geometry_constraints import (
    GeometryConstraint,
    NonNegativeConstraint,
    SymmetryConstraint,
    project_knm,
)
from scpn_phase_orchestrator.coupling.knm import CouplingBuilder
from scpn_phase_orchestrator.imprint.state import ImprintState
from scpn_phase_orchestrator.imprint.update import ImprintModel
from scpn_phase_orchestrator.monitor.boundaries import BoundaryObserver
from scpn_phase_orchestrator.oscillators.init_phases import extract_initial_phases
from scpn_phase_orchestrator.runtime.kernel import verify_kernel
from scpn_phase_orchestrator.runtime.observability import (
    RuntimeMetricSnapshot,
    RuntimeObservability,
)
from scpn_phase_orchestrator.runtime.simulation import (
    _driver_psi,
    _spec_drive,
    _StepObserver,
)
from scpn_phase_orchestrator.studio.live_feed import build_studio_control_feed
from scpn_phase_orchestrator.supervisor.events import EventBus
from scpn_phase_orchestrator.supervisor.regimes import RegimeManager
from scpn_phase_orchestrator.upde.engine import UPDEEngine
from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState
from scpn_phase_orchestrator.upde.order_params import compute_order_parameter
from scpn_phase_orchestrator.upde.stuart_landau import StuartLandauEngine

if TYPE_CHECKING:
    from fastapi import FastAPI

try:
    from fastapi import Request as FastAPIRequest
    from fastapi import (
        Response,
        WebSocket,
        WebSocketDisconnect,  # pragma: no cover
    )
except ImportError:  # pragma: no cover
    # type ignore: FastAPI is optional; sentinels keep module importable without it.
    Response = None  # type: ignore[assignment,misc]  # pragma: no cover
    # type ignore: FastAPI is optional; sentinels keep module importable without it.
    WebSocket = None  # type: ignore[assignment,misc]  # pragma: no cover
    # type ignore: FastAPI is optional; sentinels keep module importable without it.
    WebSocketDisconnect = None  # type: ignore[assignment,misc]  # pragma: no cover

__all__ = ["create_app", "SimulationState"]

logger = logging.getLogger(__name__)

TWO_PI = 2.0 * np.pi
FloatArray: TypeAlias = NDArray[np.float64]
HEALTH_CHECK_EXCEPTIONS = (
    RuntimeError,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    FloatingPointError,
)


class SimulationState:
    """Mutable simulation state shared across API endpoints."""

    def __init__(self, spec: BindingSpec) -> None:
        self.spec = spec
        # threading.Lock so FastAPI async handlers and the gRPC servicer
        # (thread-pool worker) serialise against the *same* mutex. An
        # asyncio.Lock would only protect the event loop and leave gRPC
        # threads free to race on the shared engine state.
        self._lock = threading.Lock()
        self.n_osc = sum(len(ly.oscillator_ids) for ly in spec.layers)
        self.coupling = CouplingBuilder().build(
            self.n_osc,
            spec.coupling.base_strength,
            spec.coupling.decay_alpha,
        )
        self.omegas = np.array(spec.get_omegas(), dtype=np.float64)
        self.phases = extract_initial_phases(spec, self.omegas)
        self.engine = UPDEEngine(self.n_osc, dt=spec.sample_period_s)
        self.event_bus = EventBus()
        self.boundary_observer = BoundaryObserver(spec.boundaries)
        self.boundary_observer.set_event_bus(self.event_bus)
        # Measures each step as simulate() does, so a boundary of the spec
        # names the same variables with the same values as in ``spo run``.
        self._step_observer = _StepObserver(spec, self.boundary_observer)
        self.pac_max: float | None = None
        self.regime_manager = RegimeManager(event_bus=self.event_bus)
        self.step_count = 0
        # The spec's drive, resolved exactly as simulate() does, so this live
        # loop integrates the same driven dynamics as ``spo run``.
        self.zeta, self.psi_target, self.psi_driver = _spec_drive(spec)
        self.amplitude_mode = spec.amplitude is not None
        self.sl_engine: StuartLandauEngine | None = None
        self.sl_state: FloatArray | None = None
        self.mu: FloatArray | None = None

        self.imprint_model: ImprintModel | None = None
        self.imprint_state: ImprintState | None = None
        if spec.imprint_model is not None:
            self.imprint_model = ImprintModel(
                spec.imprint_model.decay_rate,
                spec.imprint_model.saturation,
                spec.imprint_model.modulates,
            )
            self.imprint_state = ImprintState(m_k=np.zeros(self.n_osc), last_update=0.0)

        self.geo_constraints: list[GeometryConstraint] = []
        if spec.geometry_prior is not None:
            ct = spec.geometry_prior.constraint_type.lower()
            if "symmetric" in ct:
                self.geo_constraints.append(SymmetryConstraint())
            if "non_negative" in ct or "nonneg" in ct:
                self.geo_constraints.append(NonNegativeConstraint())

        if self.amplitude_mode and spec.amplitude is not None:
            amp = spec.amplitude
            self.sl_engine = StuartLandauEngine(
                self.n_osc,
                dt=spec.sample_period_s,
            )
            self.mu = np.full(self.n_osc, amp.mu)
            self.coupling = CouplingBuilder().build_with_amplitude(
                self.n_osc,
                spec.coupling.base_strength,
                spec.coupling.decay_alpha,
                amp.amp_coupling_strength,
                amp.amp_coupling_decay,
            )
            self.sl_state = np.concatenate(
                [
                    self.phases,
                    np.sqrt(np.maximum(self.mu, 0.0)),
                ]
            )

    def step(self) -> dict[str, Any]:
        """Advance one timestep, return state snapshot.

        Returns
        -------
        dict[str, Any]
            Advance one timestep, return state snapshot.
        """
        eff_knm = self.coupling.knm
        eff_alpha = self.coupling.alpha
        if self.imprint_model is not None and self.imprint_state is not None:
            eff_knm = self.imprint_model.modulate_coupling(eff_knm, self.imprint_state)
            eff_alpha = self.imprint_model.modulate_lag(eff_alpha, self.imprint_state)
        if self.geo_constraints:
            eff_knm = project_knm(eff_knm, self.geo_constraints)
        eff_mu = self.mu
        if (
            eff_mu is not None
            and self.imprint_model is not None
            and self.imprint_state is not None
        ):
            eff_mu = self.imprint_model.modulate_mu(eff_mu, self.imprint_state)
        psi = (
            _driver_psi(self.psi_driver, self.step_count, self.spec.sample_period_s)
            if self.psi_driver is not None
            else self.psi_target
        )

        if (
            self.amplitude_mode
            and self.sl_engine is not None
            and eff_mu is not None
            and self.sl_state is not None
            and self.coupling.knm_r is not None
            and self.spec.amplitude is not None
        ):
            self.sl_state = self.sl_engine.step(
                self.sl_state,
                self.omegas,
                eff_mu,
                eff_knm,
                self.coupling.knm_r,
                self.zeta,
                psi,
                eff_alpha,
                epsilon=self.spec.amplitude.epsilon,
            )
            self.phases = self.sl_state[: self.n_osc]
        else:
            self.phases = self.engine.step(
                self.phases,
                self.omegas,
                eff_knm,
                self.zeta,
                psi,
                eff_alpha,
            )
        self.step_count += 1

        observation = self._step_observer.observe(
            self.phases,
            None if self.sl_state is None else self.sl_state[self.n_osc :],
            step=self.step_count,
            regime_id=self.regime_manager.current_regime.value,
            imprint=self.imprint_state,
        )
        self.pac_max = observation.upde_state.pac_max
        if self.imprint_model is not None and self.imprint_state is not None:
            exposure = np.array(
                [
                    layer_state.R
                    for layer_state, layer in zip(
                        observation.raw_layers, self.spec.layers, strict=True
                    )
                    for _ in layer.oscillator_ids
                ]
            )
            self.imprint_state = self.imprint_model.update(
                self.imprint_state, exposure, self.spec.sample_period_s
            )

        proposed = self.regime_manager.evaluate(
            observation.upde_state, observation.boundary_state
        )
        self.regime_manager.transition(proposed)

        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        """Return the current state as a JSON-serialisable dict.

        Returns
        -------
        dict[str, Any]
            Return the current state as a JSON-serialisable dict.
        """
        layer_map = {}
        idx = 0
        for layer in self.spec.layers:
            n = len(layer.oscillator_ids)
            layer_map[layer.name] = list(range(idx, idx + n))
            idx += n

        layers = []
        for layer in self.spec.layers:
            ids = layer_map[layer.name]
            r, psi = compute_order_parameter(self.phases[ids])
            layers.append(
                {
                    "name": layer.name,
                    "R": round(float(r), 4),
                    "psi": round(float(psi), 4),
                }
            )

        r_global, _ = compute_order_parameter(self.phases)
        result = {
            "step": self.step_count,
            "R_global": round(float(r_global), 4),
            "regime": self.regime_manager.current_regime.value,
            "layers": layers,
            "n_oscillators": self.n_osc,
            "amplitude_mode": self.amplitude_mode,
        }

        if self.amplitude_mode and self.sl_state is not None:
            amps = self.sl_state[self.n_osc :]
            result["mean_amplitude"] = round(float(np.mean(amps)), 4)

        return result

    def studio_feed(self) -> dict[str, object]:
        """Return the live STUDIO feed for the current simulation snapshot.

        Returns
        -------
        dict[str, object]
            ``studio.control-feed.v1`` envelope plus SPO runtime snapshot.
        """
        return build_studio_control_feed(
            self.snapshot(),
            studio_version=__version__,
        )

    def reset(self) -> dict[str, Any]:
        """Reset to initial state.

        Returns
        -------
        dict[str, Any]
            Reset to initial state.
        """
        self.phases = extract_initial_phases(self.spec, self.omegas)
        if self.amplitude_mode and self.mu is not None:
            self.sl_state = np.concatenate(
                [
                    self.phases,
                    np.sqrt(np.maximum(self.mu, 0.0)),
                ]
            )
        self.step_count = 0
        self.event_bus.clear()
        self._step_observer = _StepObserver(self.spec, self.boundary_observer)
        self.pac_max = None
        self.regime_manager = RegimeManager(event_bus=self.event_bus)
        if self.imprint_model is not None:
            self.imprint_state = ImprintState(m_k=np.zeros(self.n_osc), last_update=0.0)
        return self.snapshot()


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>SPO Dashboard</title>
<style>
body { font-family: monospace; background: #1a1a2e; color: #e0e0e0; margin: 2em; }
h1 { color: #7b2ff7; }
.stat { display: inline-block; margin: 0.5em 1em; padding: 0.5em 1em;
  background: #16213e; border-radius: 6px; min-width: 120px; text-align: center; }
.stat .value { font-size: 2em; color: #7b2ff7; }
.stat .label { font-size: 0.8em; color: #888; }
.layers { margin-top: 1em; }
.layer-bar { margin: 4px 0; }
.bar { display: inline-block; height: 16px; background: #7b2ff7; border-radius: 3px; }
#controls { margin: 1em 0; }
button { background: #7b2ff7; color: white; border: none; padding: 8px 16px;
  border-radius: 4px; cursor: pointer; margin-right: 8px; font-family: monospace; }
button:hover { background: #5a1fb0; }
</style>
</head>
<body>
<h1>SCPN Phase Orchestrator</h1>
<div id="stats"></div>
<div id="controls">
  <button onclick="step()">Step</button>
  <button onclick="run()">Run 100</button>
  <button onclick="reset()">Reset</button>
  <button onclick="toggleStream()">Stream</button>
</div>
<div id="layers" class="layers"></div>
<script>
let streaming = false, ws = null;

async function fetchState() {
  const r = await fetch('/api/state');
  return r.json();
}

function render(s) {
  document.getElementById('stats').innerHTML = [
    stat('Step', s.step),
    stat('R_global', s.R_global),
    stat('Regime', s.regime),
    s.amplitude_mode ? stat('Amplitude', s.mean_amplitude || '-') : '',
  ].join('');
  let h = '';
  s.layers.forEach(function(l) {
    let w = Math.round(l.R * 300);
    h += '<div class="layer-bar">';
    h += '<span style="width:80px;display:inline-block">';
    h += text(l.name) + '</span>';
    h += '<span class="bar" style="width:' + w + 'px">';
    h += '</span> ' + l.R + '</div>';
  });
  document.getElementById('layers').innerHTML = h;
}

function text(value) {
  const shown = document.createElement('span');
  shown.textContent = value;
  return shown.innerHTML;
}

function stat(label, value) {
  return '<div class="stat">'
    + '<div class="value">' + text(value) + '</div>'
    + '<div class="label">' + label + '</div></div>';
}

async function step() {
  let r = await fetch('/api/step', {method:'POST'});
  render(await r.json());
}
async function run() {
  for(let i = 0; i < 100; i++) await step();
}
async function reset() {
  let r = await fetch('/api/reset', {method:'POST'});
  render(await r.json());
}

function toggleStream() {
  if (streaming && ws) { ws.close(); streaming = false; return; }
  const scheme = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${scheme}://${location.host}/ws/stream`);
  ws.onmessage = e => render(JSON.parse(e.data));
  streaming = true;
}

fetchState().then(render);
</script>
</body>
</html>"""


def create_app(spec_path: str | Path, *, require_kernel: bool = False) -> FastAPI:
    """Create FastAPI app for the given binding spec.

    Parameters
    ----------
    spec_path : str | Path
        Filesystem path to the binding-spec file.
    require_kernel : bool, default False
        Require native phase and amplitude verification and native dispatch
        in the configured simulation before accepting requests.

    Returns
    -------
    fastapi.FastAPI
        The configured FastAPI application.

    Raises
    ------
    RuntimeError
        If the configured simulation selects NumPy when native execution is
        required, or native verification fails.
    ImportError
        If a required optional dependency is not installed.
    HTTPException
        If the request is invalid.
    """
    try:
        from collections.abc import AsyncIterator
        from contextlib import asynccontextmanager

        from fastapi import Depends, FastAPI, HTTPException
        from fastapi.responses import HTMLResponse
    except ImportError as exc:
        msg = "fastapi not installed. pip install fastapi uvicorn"
        raise ImportError(msg) from exc

    from scpn_phase_orchestrator.runtime.http_access import (
        SIGN_IN_HTML,
        HttpAccess,
        add_access,
    )
    from scpn_phase_orchestrator.runtime.network_security import (
        FixedWindowRateLimiter,
        env_int,
        is_production_mode,
    )

    spec = load_binding_spec(spec_path)
    sim = SimulationState(spec)
    kernel_report = None
    if require_kernel:
        selected_engine = sim.sl_engine if sim.amplitude_mode else sim.engine
        if selected_engine is None or selected_engine.backend != "rust":
            raise RuntimeError("spo-kernel required: simulation selected NumPy")
        kernel_report = verify_kernel()

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        """Release engine resources when the process shuts down.

        The simulation state itself is held in-process (numpy arrays), but
        future integrations (gRPC channels, database handles, external
        adapters) register cleanup here so a graceful shutdown never
        leaks a descriptor.
        """
        logger.info(
            "spo server startup: spec=%s n_osc=%d amplitude_mode=%s",
            spec.name,
            sim.n_osc,
            sim.amplitude_mode,
        )
        try:
            yield
        finally:
            logger.info("spo server shutdown: spec=%s", spec.name)
            with sim._lock:
                sim.event_bus.clear()

    _api_key = os.environ.get("SPO_API_KEY")
    _production = is_production_mode("SPO")
    if _production and not _api_key:
        raise RuntimeError("SPO_API_KEY is required when SPO_ENV=production")
    access = HttpAccess(_api_key, max_streams=env_int("SPO_MAX_STREAMS", 32))
    # The pages that describe the interface know no key, so they go with it.
    app = FastAPI(
        title="SPO Dashboard",
        version=__version__,
        lifespan=_lifespan,
        openapi_url=None if access.keyed else "/openapi.json",
    )

    @app.middleware("http")
    async def _log_http_request(
        request: FastAPIRequest,
        call_next: Callable[[FastAPIRequest], Awaitable[Response]],
    ) -> Response:
        """Log an HTTP request to the audit stream."""
        start = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            duration_ms = (time.perf_counter() - start) * 1000.0
            # Percent-encoded: a control character would act in a terminal that
            # shows the log, and ``request.url`` drops line breaks and tabs.
            path = quote(request.scope["path"], safe="/!$&'()*+,;=:@")
            logger.info(
                "http.request: method=%s path=%s status_code=%d duration_ms=%.3f",
                request.method,
                path,
                status_code,
                duration_ms,
                extra={
                    "http_method": request.method,
                    "http_path": path,
                    "status_code": status_code,
                    "duration_ms": duration_ms,
                },
            )

    _rate_limit = env_int("SPO_RATE_LIMIT_PER_MINUTE", 120 if _production else 0)
    _limiter = FixedWindowRateLimiter(_rate_limit) if _rate_limit > 0 else None
    _require_access = add_access(app, access)

    async def _require_allowance(identity: str = Depends(_require_access)) -> None:
        """Refuse a change of the simulation beyond the rate limit."""
        if _limiter is not None and not _limiter.allow(identity):
            raise HTTPException(status_code=429, detail="Rate limit exceeded")

    @app.get("/", response_class=HTMLResponse, response_model=None)
    async def dashboard(request: FastAPIRequest) -> HTMLResponse:
        """Handle GET / — serve the HTML dashboard, or the page to sign in."""
        if access.identity(request) is None:
            return HTMLResponse(SIGN_IN_HTML, status_code=401)
        return HTMLResponse(DASHBOARD_HTML)

    @app.get("/api/state", dependencies=[Depends(_require_access)])
    async def get_state() -> dict[str, Any]:
        """Handle GET /api/state — return current simulation snapshot."""
        with sim._lock:
            return sim.snapshot()

    @app.get("/api/studio-feed", dependencies=[Depends(_require_access)])
    async def get_studio_feed() -> dict[str, object]:
        """Handle GET /api/studio-feed — return live STUDIO feed envelope."""
        with sim._lock:
            return sim.studio_feed()

    @app.post("/api/step", dependencies=[Depends(_require_allowance)])
    async def post_step() -> dict[str, Any]:
        """Handle POST /api/step — advance simulation one tick."""
        with sim._lock:
            snap = sim.step()
        logger.debug(
            "api.step: step=%d R_global=%.4f regime=%s",
            snap.get("step", -1),
            snap.get("R_global", float("nan")),
            snap.get("regime", ""),
        )
        return snap

    @app.post("/api/reset", dependencies=[Depends(_require_allowance)])
    async def post_reset() -> dict[str, Any]:
        """Handle POST /api/reset — reset simulation to initial state."""
        with sim._lock:
            snap = sim.reset()
        logger.info(
            "api.reset: step=%d regime=%s",
            snap.get("step", 0),
            snap.get("regime", ""),
        )
        return snap

    @app.get("/api/config", dependencies=[Depends(_require_access)])
    async def get_config() -> dict[str, Any]:
        """Handle GET /api/config — return engine configuration."""
        return {
            "name": spec.name,
            "n_oscillators": sim.n_osc,
            "n_layers": len(spec.layers),
            "amplitude_mode": sim.amplitude_mode,
            "sample_period_s": spec.sample_period_s,
            "control_period_s": spec.control_period_s,
            "backend": (
                sim.sl_engine.backend
                if sim.sl_engine is not None
                else sim.engine.backend
            ),
            "kernel_required": require_kernel,
            "kernel": (
                {
                    "version": kernel_report.version,
                    "sha256": kernel_report.sha256,
                }
                if kernel_report is not None
                else None
            ),
        }

    @app.get("/api/metrics", dependencies=[Depends(_require_access)])
    async def get_metrics() -> Response:
        """Handle GET /api/metrics — export Prometheus-format metrics."""
        from fastapi.responses import PlainTextResponse

        with sim._lock:
            snap = sim.snapshot()
            pac_max = sim.pac_max
        upde_state = UPDEState(
            layers=[
                LayerState(R=ly["R"], psi=ly.get("psi", 0.0)) for ly in snap["layers"]
            ],
            cross_layer_alignment=np.eye(len(snap["layers"])),
            stability_proxy=snap["R_global"],
            regime_id=snap["regime"],
            pac_max=pac_max,
        )
        observability = RuntimeObservability()
        text = observability.prometheus_text(
            RuntimeMetricSnapshot(
                upde_state=upde_state,
                regime=snap["regime"],
                latency_ms=0.0,
                step_idx=snap.get("step"),
            )
        )
        return PlainTextResponse(text, media_type="text/plain")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        """Deep health check — verifies engine, monitor, and regime subsystems."""
        checks: dict[str, str] = {}
        try:
            with sim._lock:
                snap = sim.snapshot()
            checks["engine"] = "ok" if snap.get("step", -1) >= 0 else "degraded"
            r_val = snap.get("R_global", float("nan"))
            checks["R_finite"] = "ok" if np.isfinite(r_val) else "error"
            checks["regime"] = "ok" if snap.get("regime") else "unknown"
        except HEALTH_CHECK_EXCEPTIONS as exc:
            # Log the detail server-side; do not leak the exception text into the
            # health response (CodeQL py/stack-trace-exposure — information
            # exposure through an exception).
            logger.warning("health-check engine probe failed: %s", exc)
            checks["engine"] = "error"

        healthy = all(v == "ok" for v in checks.values())
        return {"status": "healthy" if healthy else "degraded", "checks": checks}

    @app.websocket("/ws/stream")
    async def ws_stream(websocket: WebSocket) -> None:
        """Read-only observer: streams snapshots without advancing simulation."""
        try:
            async with access.stream(websocket) as opened:
                while opened:
                    with sim._lock:
                        state = sim.snapshot()
                    await websocket.send_text(json.dumps(state, allow_nan=False))
                    await asyncio.sleep(spec.sample_period_s)
        except WebSocketDisconnect:
            pass

    return app
