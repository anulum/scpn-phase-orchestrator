# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Full gRPC service tests

from __future__ import annotations

from collections.abc import Callable, Iterator

import pytest

from scpn_phase_orchestrator.runtime.grpc_gen import (
    ConfigRequest,
    ConfigResponse,
    LayerState,
    PhaseOrchestratorServicer,
    ResetRequest,
    StateRequest,
    StateResponse,
    StepRequest,
    StreamRequest,
)
from scpn_phase_orchestrator.runtime.grpc_gen._spo_pb2_fallback import (
    ConfigResponse as _FBConfigResponse,
)
from scpn_phase_orchestrator.runtime.grpc_gen._spo_pb2_fallback import (
    StateRequest as _FBStateRequest,
)
from scpn_phase_orchestrator.runtime.grpc_gen._spo_pb2_fallback import (
    StateResponse as _FBStateResponse,
)
from scpn_phase_orchestrator.runtime.grpc_gen._spo_pb2_fallback import (
    StepRequest as _FBStepRequest,
)
from scpn_phase_orchestrator.runtime.grpc_gen._spo_pb2_fallback import (
    StreamRequest as _FBStreamRequest,
)
from scpn_phase_orchestrator.runtime.grpc_gen._spo_pb2_grpc_fallback import (
    PhaseOrchestratorServicer as _FBServicer,
)
from scpn_phase_orchestrator.runtime.grpc_gen.spo_pb2_grpc import (
    PhaseOrchestratorStub,
)
from scpn_phase_orchestrator.runtime.server import SimulationState
from scpn_phase_orchestrator.runtime.server_grpc import PhaseStreamServicer
from tests.phase_stream_server import minimal_simulation, phase_stream_server


@pytest.fixture
def sim() -> SimulationState:
    return minimal_simulation()


@pytest.fixture
def stub(sim: SimulationState) -> Iterator[PhaseOrchestratorStub]:
    """A client of the production servicer behind a real gRPC server."""
    with phase_stream_server(sim) as client:
        yield client


class TestGetState:
    def test_reads_the_state_without_a_step(
        self, stub: PhaseOrchestratorStub, sim: SimulationState
    ) -> None:
        resp = stub.GetState(StateRequest(), timeout=30)
        snapshot = sim.snapshot()
        assert isinstance(resp, StateResponse)
        assert resp.step == 0
        assert resp.R_global == snapshot["R_global"]
        assert resp.regime == snapshot["regime"]

    def test_layers_carry_their_name_and_order(
        self, stub: PhaseOrchestratorStub, sim: SimulationState
    ) -> None:
        resp = stub.GetState(StateRequest(), timeout=30)
        assert [layer.name for layer in resp.layers] == [
            layer.name for layer in sim.spec.layers
        ]
        for layer in resp.layers:
            assert isinstance(layer, LayerState)
            assert 0.0 <= layer.R <= 1.0


class TestStep:
    @pytest.mark.parametrize(
        ("request_message", "steps"),
        [
            (StepRequest(), 1),
            (StepRequest(n_steps=1), 1),
            (StepRequest(n_steps=5), 5),
        ],
    )
    def test_advances_by_the_requested_steps(
        self, stub: PhaseOrchestratorStub, request_message: StepRequest, steps: int
    ) -> None:
        assert stub.Step(request_message, timeout=30).step == steps

    def test_equals_the_same_steps_of_the_simulation(
        self, stub: PhaseOrchestratorStub
    ) -> None:
        reference = minimal_simulation()
        for _ in range(20):
            reference.step()
        resp = stub.Step(StepRequest(n_steps=20), timeout=30)
        assert resp.R_global == reference.snapshot()["R_global"]


class TestReset:
    def test_returns_to_the_initial_state(self, stub: PhaseOrchestratorStub) -> None:
        initial = stub.GetState(StateRequest(), timeout=30)
        stub.Step(StepRequest(n_steps=10), timeout=30)
        resp = stub.Reset(ResetRequest(), timeout=30)
        assert resp.step == 0
        assert resp.R_global == initial.R_global
        assert len(resp.layers) == len(initial.layers)


class TestGetConfig:
    def test_returns_config_response(
        self, stub: PhaseOrchestratorStub, sim: SimulationState
    ) -> None:
        resp = stub.GetConfig(ConfigRequest(), timeout=30)
        assert isinstance(resp, ConfigResponse)
        assert resp.name == sim.spec.name == "minimal_domain"
        assert resp.n_oscillators == sim.n_osc
        assert resp.n_layers == len(sim.spec.layers)
        assert resp.amplitude_mode == sim.amplitude_mode
        assert resp.sample_period_s == sim.spec.sample_period_s
        assert resp.control_period_s == sim.spec.control_period_s


class TestServicerBase:
    def test_servicer_is_subclass(self) -> None:
        assert issubclass(PhaseStreamServicer, PhaseOrchestratorServicer)


class TestMessageDataclasses:
    def test_layer_state_defaults(self) -> None:
        ls = LayerState()
        assert ls.name == ""
        assert ls.R == 0.0
        assert ls.psi == 0.0

    def test_state_response_defaults(self) -> None:
        sr = StateResponse()
        assert sr.step == 0
        assert sr.layers == []

    def test_fallback_modules_importable(self) -> None:
        assert _FBStateRequest is not None
        assert _FBServicer is not None

    def test_step_request_default(self) -> None:
        sr = StepRequest()
        # proto3: scalar defaults are 0; servicer handles via `or 1`
        assert sr.n_steps in (0, 1)

    def test_stream_request_defaults(self) -> None:
        sr = StreamRequest()
        # proto3: scalar defaults are 0/0.0; servicer handles via `or` fallback
        assert sr.max_steps in (0, 100)
        assert sr.interval_s in (0.0, 0.05)

    def test_config_response_defaults(self) -> None:
        cr = ConfigResponse()
        assert cr.name == ""
        assert cr.n_oscillators == 0

    def test_step_request_rejects_non_positive_or_bool_steps(self) -> None:
        with pytest.raises(ValueError, match="n_steps"):
            _FBStepRequest(n_steps=0)
        with pytest.raises(ValueError, match="n_steps"):
            _FBStepRequest(n_steps=True)

    def test_stream_request_rejects_invalid_constructor_contract(self) -> None:
        with pytest.raises(ValueError, match="max_steps"):
            _FBStreamRequest(max_steps=0)
        with pytest.raises(ValueError, match="interval_s"):
            _FBStreamRequest(interval_s=-0.1)

    def test_state_response_rejects_non_layer_entries(self) -> None:
        with pytest.raises(ValueError, match="layers"):
            # A non-layer entry is deliberately invalid, so it is unchecked.
            response_unchecked: Callable[..., object] = _FBStateResponse
            response_unchecked(layers=[object()])

    def test_config_response_rejects_negative_counts(self) -> None:
        with pytest.raises(ValueError, match="n_oscillators"):
            _FBConfigResponse(n_oscillators=-1)
        with pytest.raises(ValueError, match="n_layers"):
            _FBConfigResponse(n_layers=-1)
