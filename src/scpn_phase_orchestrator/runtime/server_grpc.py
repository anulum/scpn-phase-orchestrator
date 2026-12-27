# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — gRPC PhaseOrchestrator service

"""gRPC service implementing the full PhaseOrchestrator API.

Install grpcio to run a live server::

    pip install grpcio grpcio-tools

Without grpcio the servicer still answers in-process calls that pass no
context.
"""

from __future__ import annotations

import hmac
import logging
import os
import threading
from collections.abc import Callable, Iterator
from functools import wraps
from math import isfinite
from typing import Any, NoReturn, TypeVar

from scpn_phase_orchestrator.exceptions import SPOError
from scpn_phase_orchestrator.runtime.grpc_gen import (
    ConfigResponse,
    LayerState,
    PhaseOrchestratorServicer,
    StateResponse,
)
from scpn_phase_orchestrator.runtime.network_security import (
    FixedWindowRateLimiter,
    env_int,
    is_production_mode,
)
from scpn_phase_orchestrator.runtime.server import SimulationState

logger = logging.getLogger(__name__)

__all__ = ["GrpcRequestRefusalError", "PhaseStreamServicer", "HAS_GRPC"]

_INTERNAL_ERROR_DETAIL = "internal error"


class GrpcRequestRefusalError(SPOError, ValueError):
    """A deliberately authored request refusal whose text may reach the caller.

    The servicer answers this type with ``INVALID_ARGUMENT`` and its message.
    Any other exception raised while serving a call is logged and answered
    with ``INTERNAL`` and a fixed detail, because gRPC would otherwise send
    ``"Exception calling application: <exception text>"`` to the client.
    """


class _RpcAbortedError(PermissionError):
    """Raised once the servicer has aborted a call with a chosen status."""


try:
    # type ignore: grpcio ships without complete typing in the supported range.
    import grpc  # type: ignore[import-untyped]  # pragma: no cover

    HAS_GRPC = True  # pragma: no cover
except ModuleNotFoundError:  # pragma: no cover
    grpc = None  # pragma: no cover
    HAS_GRPC = False  # pragma: no cover


def _snap_to_response(snap: dict[str, Any]) -> StateResponse:
    """Convert a SimulationState.snapshot() dict to a StateResponse."""
    layers = [
        LayerState(
            name=ly.get("name", ""),
            R=ly.get("R", 0.0),
            psi=ly.get("psi", 0.0),
        )
        for ly in snap.get("layers", [])
    ]
    return StateResponse(
        step=snap.get("step", 0),
        R_global=snap.get("R_global", 0.0),
        regime=snap.get("regime", ""),
        amplitude_mode=snap.get("amplitude_mode", False),
        mean_amplitude=snap.get("mean_amplitude", 0.0),
        layers=layers,
    )


def _peer_identity(context: Any) -> str:
    """Return the caller's host, or ``"local"`` for a call without a transport.

    gRPC names a network peer ``ipv4:<host>:<port>`` or, with the brackets quoted,
    ``ipv6:%5B<host>%5D:<port>``. Every connection has a port of its own, so the
    port must not tell callers apart. Any other peer, such as ``unix:``, is
    returned as it is.
    """
    peer = context.peer() if context is not None and hasattr(context, "peer") else ""
    if not isinstance(peer, str) or not peer:
        return "local"
    if peer.startswith(("ipv4:", "ipv6:")):
        return peer.rpartition(":")[0]
    return peer


def _end_of_call(context: Any) -> threading.Event:
    """Return an event that is set as soon as the call has ended.

    A call ends when the client cancels it, its deadline passes, its connection
    breaks or the server stops. A caller without a transport passes no context,
    and its event is never set.
    """
    ended = threading.Event()
    if (
        context is not None
        and hasattr(context, "add_callback")
        and not context.add_callback(ended.set)
    ):
        ended.set()
    return ended


def _normalise_metadata(raw_metadata: Any) -> dict[str, str]:
    """Return the normalised gRPC request metadata."""
    metadata: dict[str, str] = {}
    if raw_metadata is None:
        return metadata
    iterable = raw_metadata.items() if isinstance(raw_metadata, dict) else raw_metadata
    for pair in iterable:
        if not isinstance(pair, tuple) or len(pair) != 2:
            continue
        key, value = pair
        try:
            if isinstance(key, bytes):
                key = key.decode("utf-8", errors="strict")
            if isinstance(value, bytes):
                value = value.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            # Binary ("-bin") metadata carries arbitrary bytes by the gRPC
            # specification; no text header read here can be binary.
            continue
        metadata[str(key).lower()] = str(value)
    return metadata


def _validate_positive_int(value: Any, field: str) -> int:
    """Return ``value`` as a positive integer, else raise the authored refusal."""
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise GrpcRequestRefusalError(f"{field} must be a positive integer")
    return value


def _validate_non_negative_real(value: Any, field: str) -> float:
    """Return ``value`` as a non-negative finite real, else raise."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise GrpcRequestRefusalError(f"{field} must be a non-negative real")
    value_f = float(value)
    if not isfinite(value_f) or value_f < 0.0:
        raise GrpcRequestRefusalError(f"{field} must be a non-negative real")
    return value_f


def _resolve_stream_max_steps(request: Any) -> int:
    """Resolve the maximum step count for a streaming RPC."""
    raw_max_steps = getattr(request, "max_steps", None)
    if raw_max_steps is None:
        return 100
    if not isinstance(raw_max_steps, int) or isinstance(raw_max_steps, bool):
        raise GrpcRequestRefusalError("max_steps must be a positive integer")
    if raw_max_steps < 0:
        raise GrpcRequestRefusalError("max_steps must be a positive integer")
    if raw_max_steps == 0:
        list_fields = getattr(request, "ListFields", None)
        if callable(list_fields):
            populated = list_fields()
            for descriptor, _value in populated:
                if getattr(descriptor, "name", None) == "max_steps":
                    raise GrpcRequestRefusalError(
                        "max_steps must be a positive integer"
                    )
            return 100
        raise GrpcRequestRefusalError("max_steps must be a positive integer")
    return raw_max_steps


def _log_state_rpc(
    rpc: str,
    response: StateResponse,
    *,
    level: int = logging.INFO,
    n_steps: int | None = None,
) -> None:
    """Log a state RPC call to the audit stream."""
    extra = {
        "rpc": rpc,
        "step": response.step,
        "R_global": response.R_global,
        "regime": response.regime,
        "status": "ok",
    }
    if n_steps is not None:
        extra["n_steps"] = n_steps
    logger.log(
        level,
        "grpc.%s: step=%d R_global=%.4f regime=%s",
        rpc,
        response.step,
        response.R_global,
        response.regime,
        extra=extra,
    )


_Response = TypeVar("_Response")


def _guard_unary(
    rpc: str,
) -> Callable[
    [Callable[[PhaseStreamServicer, Any, Any], _Response]],
    Callable[[PhaseStreamServicer, Any, Any], _Response],
]:
    """Answer an unexpected unary-RPC failure with a fixed ``INTERNAL`` detail."""

    def decorate(
        method: Callable[[PhaseStreamServicer, Any, Any], _Response],
    ) -> Callable[[PhaseStreamServicer, Any, Any], _Response]:
        """Wrap one unary RPC method with the unexpected-failure guard."""

        @wraps(method)
        def guarded(self: PhaseStreamServicer, request: Any, context: Any) -> _Response:
            """Run the RPC; keep a chosen abort status, else answer ``INTERNAL``."""
            try:
                return method(self, request, context)
            except _RpcAbortedError:
                raise
            except Exception as exc:
                self._fail_internally(context, rpc, exc)

        return guarded

    return decorate


def _guard_stream(
    rpc: str,
) -> Callable[
    [Callable[[PhaseStreamServicer, Any, Any], Iterator[_Response]]],
    Callable[[PhaseStreamServicer, Any, Any], Iterator[_Response]],
]:
    """Answer an unexpected streaming-RPC failure with a fixed ``INTERNAL`` detail."""

    def decorate(
        method: Callable[[PhaseStreamServicer, Any, Any], Iterator[_Response]],
    ) -> Callable[[PhaseStreamServicer, Any, Any], Iterator[_Response]]:
        """Wrap one streaming RPC method with the unexpected-failure guard."""

        @wraps(method)
        def guarded(
            self: PhaseStreamServicer, request: Any, context: Any
        ) -> Iterator[_Response]:
            """Stream the RPC; keep a chosen abort status, else answer ``INTERNAL``."""
            try:
                yield from method(self, request, context)
            except _RpcAbortedError:
                raise
            except Exception as exc:
                self._fail_internally(context, rpc, exc)

        return guarded

    return decorate


class PhaseStreamServicer(PhaseOrchestratorServicer):
    """gRPC servicer that exposes state, step, reset, streaming, and config.

    Wraps a ``SimulationState`` (from server.py) and translates its
    dict snapshots into proto-compatible ``StateResponse`` messages.
    """

    def __init__(self, sim: SimulationState) -> None:
        self._sim = sim
        # Share the SimulationState mutex so gRPC threads and FastAPI async
        # handlers serialise against the same lock. A servicer-local lock
        # would leave the HTTP side free to race on shared engine state.
        self._lock = sim._lock
        self._api_key = os.environ.get("SPO_GRPC_API_KEY") or os.environ.get(
            "SPO_API_KEY"
        )
        self._production = is_production_mode("SPO_GRPC") or is_production_mode("SPO")
        if self._production and not self._api_key:
            raise RuntimeError(
                "SPO_GRPC_API_KEY or SPO_API_KEY is required in production"
            )
        rate_limit = env_int(
            "SPO_GRPC_RATE_LIMIT_PER_MINUTE", 120 if self._production else 0
        )
        self._limiter = FixedWindowRateLimiter(rate_limit) if rate_limit > 0 else None

    def _abort(self, context: Any, code: Any, detail: str) -> NoReturn:
        """Abort a gRPC call with the given status and message.

        Raises
        ------
        PermissionError
            Always, as ``_RpcAbortedError``, so the call body stops and the
            unexpected-failure guard leaves the chosen status untouched.
        """
        if context is not None and hasattr(context, "abort"):
            try:
                context.abort(code, detail)
            except Exception as exc:
                raise _RpcAbortedError(detail) from exc
        raise _RpcAbortedError(detail)

    def _fail_internally(self, context: Any, rpc: str, exc: Exception) -> NoReturn:
        """Log an unexpected failure and abort with a fixed ``INTERNAL`` detail."""
        logger.error(
            "grpc.%s: unexpected failure",
            rpc,
            exc_info=exc,
            extra={"rpc": rpc, "status": "internal_error"},
        )
        code = grpc.StatusCode.INTERNAL if grpc is not None else None
        self._abort(context, code, _INTERNAL_ERROR_DETAIL)

    def _authorise(self, context: Any) -> None:
        """Authorise a gRPC request, raising on failure."""
        metadata = {}
        if context is not None and hasattr(context, "invocation_metadata"):
            metadata = _normalise_metadata(context.invocation_metadata())
        supplied = metadata.get("x-api-key")
        # As bytes: compare_digest refuses text with other than ASCII characters.
        if self._api_key is not None and (
            supplied is None
            or not hmac.compare_digest(
                supplied.encode("utf-8", "surrogatepass"), os.fsencode(self._api_key)
            )
        ):
            code = grpc.StatusCode.UNAUTHENTICATED if grpc is not None else None
            self._abort(context, code, "Invalid or missing x-api-key")
        # Without a configured key the metadata value is whatever the client
        # sends, so keying the limiter on it let every request pick a fresh
        # bucket. Rate-limit an unauthenticated caller by its host, as the HTTP
        # server does.
        if self._api_key is not None and supplied is not None:
            identity = supplied
        else:
            identity = _peer_identity(context)
        if self._limiter is not None and not self._limiter.allow(identity):
            code = grpc.StatusCode.RESOURCE_EXHAUSTED if grpc is not None else None
            self._abort(context, code, "Rate limit exceeded")

    # -- unary RPCs -----------------------------------------------------------

    @_guard_unary("GetState")
    def GetState(self, request: Any, context: Any) -> StateResponse:
        """GRPC unary RPC: return current simulation state.

        Parameters
        ----------
        request : Any
            The gRPC request message.
        context : Any
            The gRPC servicer context.

        Returns
        -------
        StateResponse
            The current simulation-state response.
        """
        self._authorise(context)
        with self._lock:
            response = _snap_to_response(self._sim.snapshot())
        _log_state_rpc("GetState", response)
        return response

    @_guard_unary("Step")
    def Step(self, request: Any, context: Any) -> StateResponse:
        """GRPC unary RPC: advance simulation by n_steps and return state.

        The simulation stays locked for the whole batch. The batch stops early
        when the call ends, for example at the client's deadline, and the steps
        made until then stay in the simulation.

        Parameters
        ----------
        request : Any
            The gRPC request message.
        context : Any
            The gRPC servicer context.

        Returns
        -------
        StateResponse
            The simulation-state response after advancing.
        """
        self._authorise(context)
        raw_n_steps = getattr(request, "n_steps", 1)
        if raw_n_steps == 0:
            raw_n_steps = 1
        try:
            n = _validate_positive_int(raw_n_steps, "n_steps")
        except GrpcRequestRefusalError as exc:
            code = grpc.StatusCode.INVALID_ARGUMENT if grpc is not None else None
            self._abort(context, code, str(exc))
        ended = _end_of_call(context)
        made = 0
        with self._lock:
            while made < n and not ended.is_set():
                self._sim.step()
                made += 1
            response = _snap_to_response(self._sim.snapshot())
        if made < n:
            logger.warning(
                "grpc.Step: the call ended after %d of %d steps",
                made,
                n,
                extra={"rpc": "Step", "n_steps": made, "status": "call_ended"},
            )
        else:
            _log_state_rpc("Step", response, n_steps=n)
        return response

    @_guard_unary("Reset")
    def Reset(self, request: Any, context: Any) -> StateResponse:
        """GRPC unary RPC: reset simulation and return fresh state.

        Parameters
        ----------
        request : Any
            The gRPC request message.
        context : Any
            The gRPC servicer context.

        Returns
        -------
        StateResponse
            The fresh simulation-state response after reset.
        """
        self._authorise(context)
        with self._lock:
            self._sim.reset()
            response = _snap_to_response(self._sim.snapshot())
        _log_state_rpc("Reset", response)
        return response

    @_guard_unary("GetConfig")
    def GetConfig(self, request: Any, context: Any) -> ConfigResponse:
        """GRPC unary RPC: return engine configuration.

        Parameters
        ----------
        request : Any
            The gRPC request message.
        context : Any
            The gRPC servicer context.

        Returns
        -------
        ConfigResponse
            The engine-configuration response.
        """
        self._authorise(context)
        spec = self._sim.spec
        response = ConfigResponse(
            name=spec.name,
            n_oscillators=self._sim.n_osc,
            n_layers=len(spec.layers),
            amplitude_mode=self._sim.amplitude_mode,
            sample_period_s=spec.sample_period_s,
            control_period_s=spec.control_period_s,
        )
        logger.info(
            "grpc.GetConfig: name=%s n_oscillators=%d n_layers=%d",
            response.name,
            response.n_oscillators,
            response.n_layers,
            extra={
                "rpc": "GetConfig",
                "config_name": response.name,
                "n_oscillators": response.n_oscillators,
                "n_layers": response.n_layers,
                "status": "ok",
            },
        )
        return response

    # -- server-streaming RPC -------------------------------------------------

    @_guard_stream("StreamPhases")
    def StreamPhases(self, request: Any, context: Any) -> Iterator[StateResponse]:
        """Read-only observer: streams snapshots without advancing simulation.

        The pause between two snapshots ends with the call, so a client that
        leaves gives its worker thread back at once.

        Parameters
        ----------
        request : Any
            The gRPC request message.
        context : Any
            The gRPC servicer context.

        Returns
        -------
        Iterator[StateResponse]
            An iterator of state-response snapshots.
        """
        self._authorise(context)
        try:
            max_steps = _resolve_stream_max_steps(request)
            max_steps = _validate_positive_int(max_steps, "max_steps")
        except GrpcRequestRefusalError as exc:
            code = grpc.StatusCode.INVALID_ARGUMENT if grpc is not None else None
            self._abort(context, code, str(exc))
        interval = getattr(request, "interval_s", 0.05)
        try:
            interval = _validate_non_negative_real(interval, "interval_s")
        except GrpcRequestRefusalError as exc:
            code = grpc.StatusCode.INVALID_ARGUMENT if grpc is not None else None
            self._abort(context, code, str(exc))
        logger.info(
            "grpc.StreamPhases.start: max_steps=%d interval_s=%.4f",
            max_steps,
            interval,
            extra={
                "rpc": "StreamPhases",
                "stream_event": "start",
                "max_steps": max_steps,
                "interval_s": interval,
                "status": "ok",
            },
        )
        ended = _end_of_call(context)
        pause = 0.0
        for emitted in range(max_steps):
            if ended.wait(pause):
                logger.info(
                    "grpc.StreamPhases.stop: emitted=%d reason=inactive_context",
                    emitted,
                    extra={
                        "rpc": "StreamPhases",
                        "stream_event": "stop",
                        "emitted": emitted,
                        "reason": "inactive_context",
                        "status": "ok",
                    },
                )
                return
            with self._lock:
                snap = self._sim.snapshot()
            yield _snap_to_response(snap)
            pause = min(interval, threading.TIMEOUT_MAX)
        logger.info(
            "grpc.StreamPhases.stop: emitted=%d reason=max_steps",
            max_steps,
            extra={
                "rpc": "StreamPhases",
                "stream_event": "stop",
                "emitted": max_steps,
                "reason": "max_steps",
                "status": "ok",
            },
        )
