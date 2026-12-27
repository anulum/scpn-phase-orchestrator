# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — a gRPC server with the phase service on loopback

"""A real gRPC server with the production servicer, and a client stub for it."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent import futures
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from typing import Any

from scpn_phase_orchestrator.binding.loader import load_binding_spec
from scpn_phase_orchestrator.runtime.grpc_gen.spo_pb2_grpc import (
    PhaseOrchestratorStub,
    add_PhaseOrchestratorServicer_to_server,
)
from scpn_phase_orchestrator.runtime.server import SimulationState
from scpn_phase_orchestrator.runtime.server_grpc import PhaseStreamServicer

# grpcio ships without types; the attributes of a module found by name are ``Any``.
grpc = import_module("grpc")

_SPEC = Path(__file__).parents[1] / "domainpacks/minimal_domain/binding_spec.yaml"

# The generated module is untyped; these aliases give its two names a type.
_register: Callable[[PhaseStreamServicer, object], None] = (
    add_PhaseOrchestratorServicer_to_server
)
_open_stub: Callable[[object], PhaseOrchestratorStub] = PhaseOrchestratorStub


def minimal_simulation() -> SimulationState:
    """Return a simulation of the smallest shipped domain."""
    return SimulationState(load_binding_spec(_SPEC))


@contextmanager
def phase_stream_target(
    simulation: SimulationState,
    *,
    address: str = "127.0.0.1:0",
    workers: int = 2,
    interceptors: tuple[object, ...] = (),
) -> Iterator[str]:
    """Serve ``simulation`` and yield the target to which a channel connects.

    A port of 0 becomes a free one; the path of a ``unix:`` address stays.
    """
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=workers), interceptors=interceptors
    )
    _register(PhaseStreamServicer(simulation), server)
    port = server.add_insecure_port(address)
    server.start()
    try:
        yield address[:-1] + str(port) if address.endswith(":0") else address
    finally:
        server.stop(None).wait()


@contextmanager
def phase_stream_client(target: str) -> Iterator[PhaseOrchestratorStub]:
    """Yield a stub whose channel shares its connection with no other channel."""
    options = (("grpc.use_local_subchannel_pool", 1),)
    with grpc.insecure_channel(target, options=options) as channel:
        yield _open_stub(channel)


@contextmanager
def phase_stream_server(
    simulation: SimulationState,
    *,
    workers: int = 2,
    interceptors: tuple[object, ...] = (),
) -> Iterator[PhaseOrchestratorStub]:
    """Serve ``simulation`` on a free loopback port and yield a connected stub."""
    with (
        phase_stream_target(
            simulation, workers=workers, interceptors=interceptors
        ) as target,
        phase_stream_client(target) as stub,
    ):
        yield stub


def refusal(call: Callable[[], object]) -> tuple[Any, str]:
    """Return the status code and the detail with which the server refuses a call."""
    try:
        call()
    except grpc.RpcError as error:
        return error.code(), error.details()
    raise AssertionError("the server accepted the call")
