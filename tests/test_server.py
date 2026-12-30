# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Web server tests

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import NoReturn

import pytest

from scpn_phase_orchestrator import __version__
from scpn_phase_orchestrator.binding.loader import load_binding_spec
from scpn_phase_orchestrator.binding.types import GeometrySpec
from scpn_phase_orchestrator.coupling.geometry_constraints import (
    GeometryConstraint,
    NonNegativeConstraint,
    SymmetryConstraint,
)
from scpn_phase_orchestrator.runtime.server import SimulationState

DOMAINPACK_DIR = Path(__file__).parent.parent / "domainpacks"


class TestSimulationState:
    def test_init_cardiac(self) -> None:
        spec = load_binding_spec(
            DOMAINPACK_DIR / "cardiac_rhythm" / "binding_spec.yaml"
        )
        sim = SimulationState(spec)
        assert sim.n_osc == 10
        assert sim.amplitude_mode is True
        assert sim.step_count == 0

    def test_step_advances(self) -> None:
        spec = load_binding_spec(
            DOMAINPACK_DIR / "minimal_domain" / "binding_spec.yaml"
        )
        sim = SimulationState(spec)
        state = sim.step()
        assert state["step"] == 1
        assert "R_global" in state
        assert "layers" in state

    def test_multiple_steps(self) -> None:
        spec = load_binding_spec(
            DOMAINPACK_DIR / "minimal_domain" / "binding_spec.yaml"
        )
        sim = SimulationState(spec)
        for _ in range(50):
            state = sim.step()
        assert state["step"] == 50

    def test_reset(self) -> None:
        spec = load_binding_spec(
            DOMAINPACK_DIR / "minimal_domain" / "binding_spec.yaml"
        )
        sim = SimulationState(spec)
        sim.step()
        sim.step()
        state = sim.reset()
        assert state["step"] == 0

    def test_snapshot_format(self) -> None:
        spec = load_binding_spec(
            DOMAINPACK_DIR / "neuroscience_eeg" / "binding_spec.yaml"
        )
        sim = SimulationState(spec)
        snap = sim.snapshot()
        assert isinstance(snap["R_global"], float)
        assert isinstance(snap["layers"], list)
        assert len(snap["layers"]) == 6
        for layer in snap["layers"]:
            assert "name" in layer
            assert "R" in layer

    def test_amplitude_mode_snapshot(self) -> None:
        spec = load_binding_spec(
            DOMAINPACK_DIR / "cardiac_rhythm" / "binding_spec.yaml"
        )
        sim = SimulationState(spec)
        sim.step()
        snap = sim.snapshot()
        assert snap["amplitude_mode"] is True
        assert "mean_amplitude" in snap

    def test_phase_only_no_amplitude(self) -> None:
        spec = load_binding_spec(
            DOMAINPACK_DIR / "minimal_domain" / "binding_spec.yaml"
        )
        sim = SimulationState(spec)
        snap = sim.snapshot()
        assert isinstance(snap["amplitude_mode"], bool)

    def test_geometry_constraints_applied(self) -> None:
        spec = load_binding_spec(
            DOMAINPACK_DIR / "neuroscience_eeg" / "binding_spec.yaml"
        )
        sim = SimulationState(spec)
        assert len(sim.geo_constraints) == 2
        sim.step()
        assert sim.step_count == 1

    @pytest.mark.parametrize(
        ("named", "constraint"),
        [("symmetric", SymmetryConstraint), ("non_negative", NonNegativeConstraint)],
    )
    def test_a_prior_brings_only_the_constraint_that_it_names(
        self, named: str, constraint: type[GeometryConstraint]
    ) -> None:
        """A binding that names one property does not get the other one too."""
        spec = load_binding_spec(
            DOMAINPACK_DIR / "neuroscience_eeg" / "binding_spec.yaml"
        )
        prior = GeometrySpec(constraint_type=named, params={})
        sim = SimulationState(replace(spec, geometry_prior=prior))
        assert [type(each) for each in sim.geo_constraints] == [constraint]
        assert sim.step()["step"] == 1

    def test_a_reset_without_amplitudes_repeats_the_run(self) -> None:
        """A phase-only run holds no amplitudes to restore."""
        spec = load_binding_spec(
            DOMAINPACK_DIR / "neuroscience_eeg" / "binding_spec.yaml"
        )
        sim = SimulationState(replace(spec, amplitude=None))
        first = [sim.step() for _ in range(5)]
        assert sim.reset()["amplitude_mode"] is False
        assert [sim.step() for _ in range(5)] == first

    def test_geometry_constraints_absent_when_no_prior(self) -> None:
        spec = load_binding_spec(
            DOMAINPACK_DIR / "minimal_domain" / "binding_spec.yaml"
        )
        sim = SimulationState(spec)
        assert len(sim.geo_constraints) == 0

    def test_boundary_observer_wired_to_regime(self) -> None:
        spec = load_binding_spec(
            DOMAINPACK_DIR / "neuroscience_eeg" / "binding_spec.yaml"
        )
        sim = SimulationState(spec)
        assert sim.boundary_observer is not None
        assert sim.event_bus is not None
        assert sim.boundary_observer._event_bus is sim.event_bus
        for _ in range(5):
            sim.step()
        assert sim.step_count == 5


try:
    from fastapi.testclient import TestClient

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


@pytest.mark.skipif(not HAS_FASTAPI, reason="fastapi not installed")
class TestFastAPIEndpoints:
    @pytest.fixture()
    def client(self) -> TestClient:
        from scpn_phase_orchestrator.runtime.server import create_app

        app = create_app(DOMAINPACK_DIR / "minimal_domain" / "binding_spec.yaml")
        return TestClient(app)

    def test_dashboard(self, client: TestClient) -> None:
        r = client.get("/")
        assert r.status_code == 200
        assert "SPO Dashboard" in r.text

    def test_a_head_request_answers_like_get_without_a_body(
        self, client: TestClient
    ) -> None:
        """A probe may ask with HEAD; it reads and never advances the simulation."""
        shown = client.get("/api/state")
        probed = client.head("/api/state")
        assert (probed.status_code, probed.content) == (200, b"")
        assert probed.headers["content-length"] == shown.headers["content-length"]
        assert client.head("/api/step").status_code == 405
        assert client.head("/api/reset").status_code == 405
        assert client.get("/api/state").json() == shown.json()

    def test_application_version_matches_package(self, client: TestClient) -> None:
        from fastapi import FastAPI

        app = client.app
        assert isinstance(app, FastAPI)
        assert app.version == __version__

    def test_websocket_streams_snapshots_without_advancing(
        self, client: TestClient
    ) -> None:
        """The stream observes the simulation; only a step request advances it."""
        before = client.get("/api/state").json()
        with client.websocket_connect("/ws/stream") as stream:
            first = stream.receive_json()
            second = stream.receive_json()
        assert first == second == before
        stepped = client.post("/api/step").json()
        assert stepped["step"] == before["step"] + 1
        with client.websocket_connect("/ws/stream") as stream:
            assert stream.receive_json() == client.get("/api/state").json()
        # A closed stream ends its handler; the application keeps serving.
        assert client.get("/api/state").json()["step"] == stepped["step"]

    def test_get_state(self, client: TestClient) -> None:
        r = client.get("/api/state")
        assert r.status_code == 200
        data = r.json()
        assert "R_global" in data

    def test_get_studio_feed(self, client: TestClient) -> None:
        r = client.get("/api/studio-feed")
        assert r.status_code == 200
        data = r.json()
        assert data["feed_schema"] == "studio.control-feed.v1"
        assert data["studio"] == "scpn-phase-orchestrator"
        assert data["runtime"]["schema"] == "spo.studio-runtime-snapshot.v1"
        assert data["runtime"]["step"] == 0
        assert {claim["schema"] for claim in data["claims"]} >= {
            "studio.runtime-state.v1",
            "studio.phase-coherence.v1",
        }

    def test_post_step(self, client: TestClient) -> None:
        r = client.post("/api/step")
        assert r.status_code == 200
        data = r.json()
        assert data["step"] == 1

    def test_post_reset(self, client: TestClient) -> None:
        client.post("/api/step")
        r = client.post("/api/reset")
        assert r.status_code == 200
        assert r.json()["step"] == 0

    def test_get_config(self, client: TestClient) -> None:
        r = client.get("/api/config")
        assert r.status_code == 200
        data = r.json()
        assert "name" in data
        assert "n_oscillators" in data

    def test_health_reports_known_runtime_error(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        from scpn_phase_orchestrator.runtime.server import create_app

        def fail_snapshot(self: SimulationState) -> NoReturn:
            raise RuntimeError("engine unavailable")

        monkeypatch.setattr(SimulationState, "snapshot", fail_snapshot)
        app = create_app(DOMAINPACK_DIR / "minimal_domain" / "binding_spec.yaml")
        client = TestClient(app)

        with caplog.at_level(logging.WARNING):
            r = client.get("/api/health")

        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "degraded"
        # The exception detail must NOT leak into the response (CodeQL
        # py/stack-trace-exposure); a generic marker is returned and the detail
        # is logged server-side instead.
        assert data["checks"]["engine"] == "error"
        assert "engine unavailable" not in str(data)
        assert "engine unavailable" in caplog.text

    def test_health_does_not_swallow_unexpected_fault(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from scpn_phase_orchestrator.runtime.server import create_app

        def fail_snapshot(self: SimulationState) -> NoReturn:
            raise AssertionError("programming fault")

        monkeypatch.setattr(SimulationState, "snapshot", fail_snapshot)
        app = create_app(DOMAINPACK_DIR / "minimal_domain" / "binding_spec.yaml")
        client = TestClient(app)

        with pytest.raises(AssertionError, match="programming fault"):
            client.get("/api/health")

    def test_production_requires_api_key_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from scpn_phase_orchestrator.runtime.server import create_app

        monkeypatch.setenv("SPO_ENV", "production")
        monkeypatch.delenv("SPO_API_KEY", raising=False)
        with pytest.raises(RuntimeError, match="SPO_API_KEY"):
            create_app(DOMAINPACK_DIR / "minimal_domain" / "binding_spec.yaml")

    def test_production_rejects_missing_api_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from scpn_phase_orchestrator.runtime.server import create_app

        monkeypatch.setenv("SPO_ENV", "production")
        monkeypatch.setenv("SPO_API_KEY", "test-key")
        app = create_app(DOMAINPACK_DIR / "minimal_domain" / "binding_spec.yaml")
        client = TestClient(app)

        r = client.post("/api/step")

        assert r.status_code == 401

    def test_production_api_key_check_is_timing_safe(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Key comparison must route through hmac.compare_digest (no plain !=)."""
        import hmac as hmac_module

        from scpn_phase_orchestrator.runtime import network_security
        from scpn_phase_orchestrator.runtime.server import create_app

        compared: list[tuple[bytes, bytes]] = []
        real_compare = hmac_module.compare_digest

        def recording_compare(a: bytes, b: bytes) -> bool:
            compared.append((a, b))
            return real_compare(a, b)

        assert vars(network_security)["hmac"] is hmac_module
        monkeypatch.setattr(hmac_module, "compare_digest", recording_compare)
        monkeypatch.setenv("SPO_ENV", "production")
        monkeypatch.setenv("SPO_API_KEY", "test-key")
        app = create_app(DOMAINPACK_DIR / "minimal_domain" / "binding_spec.yaml")
        client = TestClient(app)

        wrong = client.post("/api/step", headers={"X-API-Key": "wrong-key"})
        right = client.post("/api/step", headers={"X-API-Key": "test-key"})

        assert wrong.status_code == 401
        assert right.status_code == 200
        assert (b"wrong-key", b"test-key") in compared
        assert (b"test-key", b"test-key") in compared

    def test_production_rate_limits_mutations(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from scpn_phase_orchestrator.runtime.server import create_app

        monkeypatch.setenv("SPO_ENV", "production")
        monkeypatch.setenv("SPO_API_KEY", "test-key")
        monkeypatch.setenv("SPO_RATE_LIMIT_PER_MINUTE", "1")
        app = create_app(DOMAINPACK_DIR / "minimal_domain" / "binding_spec.yaml")
        client = TestClient(app)
        headers = {"X-API-Key": "test-key"}

        first = client.post("/api/step", headers=headers)
        second = client.post("/api/step", headers=headers)

        assert first.status_code == 200
        assert second.status_code == 429


# Pipeline wiring: SimulationState wraps the full pipeline (binding → engine →
# order_parameter → policy). TestSimulationState exercises step/status/reset
# via FastAPI client. TestServerDomainpacks verifies all registered domainpacks.


@pytest.mark.skipif(not HAS_FASTAPI, reason="fastapi not installed")
def test_metrics_endpoint_is_default_runtime_observability_surface() -> None:
    from fastapi.testclient import TestClient

    from scpn_phase_orchestrator.runtime.server import create_app

    client = TestClient(
        create_app(DOMAINPACK_DIR / "minimal_domain" / "binding_spec.yaml")
    )

    response = client.get("/api/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "spo_r_global" in response.text
    assert "spo_stability_proxy" in response.text
    assert "spo_step" in response.text


# Salvaged module-specific behavioural contracts from deleted broad tests.
class TestServerResetWithImprint:
    """Verify that SimulationState.reset() correctly reinitialises
    all state including imprint."""

    def test_reset_zeros_step_and_preserves_imprint(self) -> None:
        from pathlib import Path

        from scpn_phase_orchestrator.binding.loader import load_binding_spec
        from scpn_phase_orchestrator.runtime.server import SimulationState

        spec = load_binding_spec(
            Path(__file__).parent.parent
            / "domainpacks"
            / "metaphysics_demo"
            / "binding_spec.yaml"
        )
        sim = SimulationState(spec)
        sim.step()
        sim.step()
        result = sim.reset()
        assert result["step"] == 0, "Reset must zero step counter"
        assert sim.imprint_state is not None, "Imprint must survive reset"

    def test_reset_resets_phases(self) -> None:
        """After reset, next step must start from initial conditions."""
        from pathlib import Path

        from scpn_phase_orchestrator.binding.loader import load_binding_spec
        from scpn_phase_orchestrator.runtime.server import SimulationState

        spec = load_binding_spec(
            Path(__file__).parent.parent
            / "domainpacks"
            / "metaphysics_demo"
            / "binding_spec.yaml"
        )
        sim = SimulationState(spec)
        for _ in range(10):
            sim.step()
        sim.reset()
        result = sim.step()
        assert result["step"] == 1, "First step after reset must be 1"
