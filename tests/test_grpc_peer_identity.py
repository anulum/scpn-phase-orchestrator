# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — the caller of a gRPC connection is its host

"""The gRPC rate limit counts a caller without a key by its host.

The identity held the port of the connection as well, so each new connection of
the same host brought a full allowance. Calls go through real servers and
channels on loopback, each channel with a connection of its own.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from concurrent import futures
from pathlib import Path

import pytest

from scpn_phase_orchestrator.runtime.grpc_gen import (
    StateRequest,
    add_PhaseOrchestratorServicer_to_server,
)
from scpn_phase_orchestrator.runtime.grpc_gen.spo_pb2_grpc import (
    PhaseOrchestratorStub,
)
from scpn_phase_orchestrator.runtime.server_grpc import PhaseStreamServicer
from tests.phase_stream_server import (
    grpc,
    minimal_simulation,
    phase_stream_client,
    phase_stream_target,
)

# The generated module is untyped; this alias gives its function a type.
_register_servicer: Callable[[PhaseStreamServicer, object], None] = (
    add_PhaseOrchestratorServicer_to_server
)

_ADDRESSES = ["127.0.0.1:0", "[::1]:0"]
if sys.platform != "win32":  # gRPC has no unix sockets there
    _ADDRESSES.append("unix:spo.sock")


def _limit_to_one_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """Configure a server without a key that allows one call a minute."""
    for name in ("SPO_GRPC_API_KEY", "SPO_API_KEY", "SPO_GRPC_ENV", "SPO_ENV"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SPO_GRPC_RATE_LIMIT_PER_MINUTE", "1")


def _answer(stub: PhaseOrchestratorStub) -> object:
    """Return the status code of one call."""
    try:
        stub.GetState(StateRequest(), timeout=300)
    except grpc.RpcError as error:
        return error.code()
    return grpc.StatusCode.OK


@pytest.mark.parametrize("address", _ADDRESSES)
def test_a_new_connection_does_not_reset_the_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, address: str
) -> None:
    """The port of the connection was part of the identity of its caller."""
    _limit_to_one_call(monkeypatch)
    monkeypatch.chdir(tmp_path)  # a socket path holds about 100 characters only
    simulation = minimal_simulation()
    simulation.snapshot()  # selects the numerical backend before the first call
    answers = []

    with phase_stream_target(simulation, address=address) as target:
        for _ in range(3):
            with phase_stream_client(target) as stub:
                answers.append(_answer(stub))

    refused = grpc.StatusCode.RESOURCE_EXHAUSTED
    assert answers == [grpc.StatusCode.OK, refused, refused]


def test_two_hosts_have_an_allowance_each(monkeypatch: pytest.MonkeyPatch) -> None:
    _limit_to_one_call(monkeypatch)
    simulation = minimal_simulation()
    simulation.snapshot()  # selects the numerical backend before the first call
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    _register_servicer(PhaseStreamServicer(simulation), server)
    targets = [
        f"{host}:{server.add_insecure_port(f'{host}:0')}"
        for host in ("127.0.0.1", "[::1]")
    ]
    server.start()
    answers = []

    try:
        for target in targets * 2:
            with phase_stream_client(target) as stub:
                answers.append(_answer(stub))
    finally:
        server.stop(None).wait()

    accepted, refused = grpc.StatusCode.OK, grpc.StatusCode.RESOURCE_EXHAUSTED
    assert answers == [accepted, accepted, refused, refused]
