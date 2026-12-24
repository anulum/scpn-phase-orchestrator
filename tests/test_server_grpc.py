# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — gRPC phase stream and step contracts

"""The gRPC service as a client meets it: a real server and channel on loopback.

The last tests call the servicer in process and without a context, which is the
documented use without grpcio.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from google.protobuf import (
    descriptor_pb2,
    descriptor_pool,
    json_format,
    message_factory,
)

from scpn_phase_orchestrator.runtime.grpc_gen import (
    StateRequest,
    StepRequest,
    StreamRequest,
)
from scpn_phase_orchestrator.runtime.grpc_gen import _spo_pb2_fallback as fallback
from scpn_phase_orchestrator.runtime.grpc_gen.spo_pb2_grpc import (
    PhaseOrchestratorStub,
)
from scpn_phase_orchestrator.runtime.server import SimulationState
from scpn_phase_orchestrator.runtime.server_grpc import PhaseStreamServicer
from tests.phase_stream_server import (
    grpc,
    minimal_simulation,
    phase_stream_server,
    refusal,
)

_LOGGER = "scpn_phase_orchestrator.runtime.server_grpc"


@pytest.fixture
def simulation() -> SimulationState:
    return minimal_simulation()


@pytest.fixture
def stub(simulation: SimulationState) -> Iterator[PhaseOrchestratorStub]:
    """A client of a server with a single worker thread."""
    with phase_stream_server(simulation, workers=1) as client:
        yield client


def _wait_for(caplog: pytest.LogCaptureFixture, text: str) -> None:
    """Wait until the server has logged ``text``."""
    deadline = time.monotonic() + 30
    while text not in caplog.text:
        assert time.monotonic() < deadline, caplog.text
        time.sleep(0.01)


def test_stream_sends_the_requested_number_of_snapshots(
    stub: PhaseOrchestratorStub,
) -> None:
    snapshots = list(
        stub.StreamPhases(StreamRequest(max_steps=5, interval_s=0.001), timeout=30)
    )

    assert [snapshot.step for snapshot in snapshots] == [0] * 5
    assert all(snapshot.regime for snapshot in snapshots)
    assert all(layer.name for layer in snapshots[0].layers)
    assert len(snapshots[0].layers) >= 2


@pytest.mark.parametrize(
    "request_message", [StreamRequest(), StreamRequest(interval_s=0.001)]
)
def test_stream_without_a_count_sends_one_hundred_snapshots(
    stub: PhaseOrchestratorStub, request_message: StreamRequest
) -> None:
    assert len(list(stub.StreamPhases(request_message, timeout=30))) == 100


def test_stream_ends_with_its_last_snapshot(stub: PhaseOrchestratorStub) -> None:
    """The pause belongs between two snapshots, not after the last one."""
    request = StreamRequest(max_steps=1, interval_s=1e6)

    assert len(list(stub.StreamPhases(request, timeout=30))) == 1


@pytest.mark.parametrize("interval", [1e6, 1e12])
def test_a_client_that_leaves_a_slow_stream_frees_its_worker(
    stub: PhaseOrchestratorStub, interval: float
) -> None:
    """The worker slept through the whole interval, so two such calls stopped a server.

    An interval beyond the range of the platform's clock failed instead.
    """
    call = stub.StreamPhases(StreamRequest(max_steps=5, interval_s=interval))
    next(call)

    call.cancel()

    assert stub.GetState(StateRequest(), timeout=30).step == 0


def test_a_batch_of_steps_ends_at_the_deadline_of_its_call(
    stub: PhaseOrchestratorStub,
    simulation: SimulationState,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The batch went on without its client and kept the simulation locked."""
    caplog.set_level(logging.INFO, logger=_LOGGER)
    request = StepRequest(n_steps=2**31 - 1)

    code, _detail = refusal(lambda: stub.Step(request, timeout=0.5))

    assert code == grpc.StatusCode.DEADLINE_EXCEEDED
    _wait_for(caplog, f"of {2**31 - 1} steps")
    made = stub.GetState(StateRequest(), timeout=30).step
    assert f"grpc.Step: the call ended after {made} of" in caplog.text
    assert stub.Step(StepRequest(n_steps=2), timeout=30).step == made + 2
    assert simulation.snapshot()["step"] == made + 2


def test_a_call_that_ended_while_it_waited_makes_no_step(
    simulation: SimulationState, caplog: pytest.LogCaptureFixture
) -> None:
    """Its worker may get the simulation only after the client has left."""
    caplog.set_level(logging.INFO, logger=_LOGGER)
    with phase_stream_server(simulation) as stub:
        first = stub.Step.future(StepRequest(n_steps=2**31 - 1))
        deadline = time.monotonic() + 30
        while simulation.snapshot()["step"] == 0:
            assert time.monotonic() < deadline
        code, _detail = refusal(lambda: stub.Step(StepRequest(n_steps=3), timeout=0.5))
        first.cancel()
        _wait_for(caplog, "the call ended after 0 of 3 steps")

    assert code == grpc.StatusCode.DEADLINE_EXCEEDED


class _HandOverAfterTheEnd:
    """A server interceptor that hands a call on only when the call has ended."""

    def intercept_service(
        self, continuation: Callable[[object], Any], details: object
    ) -> object:
        handler = continuation(details)
        method = handler.unary_stream or handler.unary_unary
        wrap = (
            grpc.unary_stream_rpc_method_handler
            if handler.response_streaming
            else grpc.unary_unary_rpc_method_handler
        )

        def late(request: object, context: Any) -> object:
            while context.is_active():
                time.sleep(0.01)
            return method(request, context)

        return wrap(
            late,
            request_deserializer=handler.request_deserializer,
            response_serializer=handler.response_serializer,
        )


def test_a_call_that_ended_before_its_method_ran_does_nothing(
    simulation: SimulationState, caplog: pytest.LogCaptureFixture
) -> None:
    """gRPC takes no callback for the end of a call that has already ended."""
    caplog.set_level(logging.INFO, logger=_LOGGER)
    interceptors = (_HandOverAfterTheEnd(),)
    with phase_stream_server(simulation, interceptors=interceptors) as stub:
        step = refusal(lambda: stub.Step(StepRequest(n_steps=3), timeout=0.2))
        stream = refusal(lambda: list(stub.StreamPhases(StreamRequest(), timeout=0.2)))
        _wait_for(caplog, "the call ended after 0 of 3 steps")
        _wait_for(caplog, "StreamPhases.stop: emitted=0 reason=inactive_context")

    assert [step[0], stream[0]] == [grpc.StatusCode.DEADLINE_EXCEEDED] * 2
    assert simulation.snapshot()["step"] == 0


@pytest.mark.parametrize("name", ["SPO_GRPC_ENV", "SPO_ENV"])
def test_production_needs_a_key(
    simulation: SimulationState, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv(name, "production")
    monkeypatch.delenv("SPO_GRPC_API_KEY", raising=False)
    monkeypatch.delenv("SPO_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="SPO_GRPC_API_KEY"):
        PhaseStreamServicer(simulation)


def test_production_asks_every_caller_for_the_key_and_limits_its_calls(
    simulation: SimulationState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The general key serves both transports when no gRPC key is set."""
    monkeypatch.setenv("SPO_GRPC_ENV", "production")
    monkeypatch.delenv("SPO_GRPC_API_KEY", raising=False)
    monkeypatch.setenv("SPO_API_KEY", "test-key")
    monkeypatch.setenv("SPO_GRPC_RATE_LIMIT_PER_MINUTE", "1")
    unauthenticated = (
        grpc.StatusCode.UNAUTHENTICATED,
        "Invalid or missing x-api-key",
    )

    with phase_stream_server(simulation) as client:

        def ask(*metadata: tuple[str, str]) -> object:
            return client.GetState(StateRequest(), metadata=metadata, timeout=30)

        assert refusal(ask) == unauthenticated
        assert refusal(lambda: ask(("x-api-key", "other-key"))) == unauthenticated
        ask(("x-api-key", "test-key"))
        assert refusal(lambda: ask(("x-api-key", "test-key"))) == (
            grpc.StatusCode.RESOURCE_EXHAUSTED,
            "Rate limit exceeded",
        )


def test_servicer_reuses_simulation_state_lock(simulation: SimulationState) -> None:
    """HTTP and gRPC serialise against the same mutex.

    A separate lock would leave the shared engine open to concurrent changes.
    """
    assert PhaseStreamServicer(simulation)._lock is simulation._lock


def test_simulation_state_lock_is_thread_safe(simulation: SimulationState) -> None:
    """The lock is a threading primitive, so a gRPC worker thread can hold it."""
    acquired = threading.Event()

    def worker() -> None:
        with simulation._lock:
            acquired.set()

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(timeout=30)

    assert acquired.is_set()


@pytest.mark.parametrize("count", [0, -1, True, "5"])
def test_in_process_stream_refuses_a_count_that_is_no_positive_integer(
    simulation: SimulationState, count: object
) -> None:
    """The fallback message checks its fields only when it is made."""
    request = fallback.StreamRequest()
    vars(request)["max_steps"] = count

    with pytest.raises(PermissionError, match="^max_steps must be a positive integer$"):
        list(PhaseStreamServicer(simulation).StreamPhases(request, None))


@pytest.mark.parametrize("interval", [True, "0.1", float("nan"), -0.5])
def test_in_process_stream_refuses_an_interval_that_is_no_duration(
    simulation: SimulationState, interval: object
) -> None:
    request = fallback.StreamRequest()
    vars(request)["interval_s"] = interval

    with pytest.raises(PermissionError, match="^interval_s must be a non-negative"):
        list(PhaseStreamServicer(simulation).StreamPhases(request, None))


def test_in_process_stream_without_a_count_sends_one_hundred_snapshots(
    simulation: SimulationState,
) -> None:
    request = fallback.StreamRequest(interval_s=0.0)
    vars(request)["max_steps"] = None

    snapshots = list(PhaseStreamServicer(simulation).StreamPhases(request, None))

    assert len(snapshots) == 100


def test_a_zero_count_that_the_message_marks_as_set_is_refused(
    simulation: SimulationState,
) -> None:
    """A schema with field presence tells an explicit zero from a missing count."""
    schema = descriptor_pb2.FileDescriptorProto(
        name="phase_stream_with_presence.proto", syntax="proto3"
    )
    message = schema.message_type.add(name="StreamRequest")
    message.oneof_decl.add(name="_max_steps")
    message.field.add(
        name="max_steps",
        number=1,
        type=descriptor_pb2.FieldDescriptorProto.TYPE_INT32,
        label=descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL,
        proto3_optional=True,
        oneof_index=0,
    )
    pool = descriptor_pool.DescriptorPool()
    pool.Add(schema)
    request_type = message_factory.GetMessageClass(
        pool.FindMessageTypeByName("StreamRequest")
    )
    request = json_format.ParseDict({"maxSteps": 0}, request_type())

    with pytest.raises(PermissionError, match="^max_steps must be a positive integer$"):
        list(PhaseStreamServicer(simulation).StreamPhases(request, None))
