# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Fusion-Core bridge tests

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from scpn_phase_orchestrator.adapters.fusion_core_bridge import (
    BETA_N_LIMIT,
    FusionCoreBridge,
)

TWO_PI = 2.0 * np.pi


class _UncoercibleArray:
    def __array__(self, *_args: object, **_kwargs: object) -> np.ndarray:
        raise TypeError("not array coercible")


class TestObservablesToPhases:
    def test_nominal_output_range(self) -> None:
        bridge = FusionCoreBridge(n_layers=6)
        snapshot = {
            "q_profile": 2.0,
            "q_min": 1.0,
            "q_max": 5.0,
            "beta_n": 1.4,
            "tau_e": 1.5,
            "sawtooth_count": 0,
            "elm_count": 0,
            "mhd_amplitude": 0.3,
        }
        phases = bridge.observables_to_phases(snapshot)
        assert phases.shape == (6,)
        assert np.all(phases >= 0.0)
        assert np.all(phases <= TWO_PI)

    def test_sawtooth_kick(self) -> None:
        bridge = FusionCoreBridge(n_layers=6)
        snap_0 = {"sawtooth_count": 0}
        snap_1 = {"sawtooth_count": 1}
        p0 = bridge.observables_to_phases(snap_0)
        p1 = bridge.observables_to_phases(snap_1)
        assert p1[3] == pytest.approx(np.pi)
        assert p0[3] == pytest.approx(0.0)

    def test_elm_kick(self) -> None:
        bridge = FusionCoreBridge(n_layers=6)
        snap = {"elm_count": 3}
        phases = bridge.observables_to_phases(snap)
        expected = (3 * np.pi) % TWO_PI
        assert phases[4] == pytest.approx(expected)

    def test_beta_n_at_limit(self) -> None:
        bridge = FusionCoreBridge(n_layers=6)
        snap = {"beta_n": BETA_N_LIMIT}
        phases = bridge.observables_to_phases(snap)
        assert phases[1] == pytest.approx(TWO_PI)

    def test_clamps_above_limit(self) -> None:
        bridge = FusionCoreBridge(n_layers=6)
        snap = {"beta_n": 5.0}
        phases = bridge.observables_to_phases(snap)
        assert phases[1] == pytest.approx(TWO_PI)

    @pytest.mark.parametrize(
        ("snapshot", "field"),
        [
            ({"q_profile": np.nan}, "q_profile"),
            ({"q_profile": -0.1}, "q_profile"),
            ({"q_min": 0.0}, "q_min"),
            ({"q_min": 2.0, "q_max": 1.0}, "q_max"),
            ({"beta_n": -0.1}, "beta_n"),
            ({"tau_e": -0.1}, "tau_e"),
            ({"sawtooth_count": -1}, "sawtooth_count"),
            ({"elm_count": True}, "elm_count"),
            ({"mhd_amplitude": -0.1}, "mhd_amplitude"),
            ("not-a-dict", "snapshot"),
        ],
    )
    def test_rejects_invalid_observable_snapshot(
        self, snapshot: object, field: str
    ) -> None:
        bridge = FusionCoreBridge(n_layers=6)
        to_phases_any: Callable[..., object] = bridge.observables_to_phases
        with pytest.raises(ValueError, match=field):
            to_phases_any(snapshot)


class TestPhasesToFeedback:
    @pytest.mark.parametrize(
        "phases",
        [
            _UncoercibleArray(),
            np.array([True]),
            np.array(["not-numeric"], dtype=object),
        ],
    )
    def test_rejects_non_numeric_phase_payloads(self, phases: object) -> None:
        bridge = FusionCoreBridge(n_layers=1)

        feedback_any: Callable[..., object] = bridge.phases_to_feedback

        with pytest.raises(ValueError, match="phases"):
            feedback_any(phases, np.array([1.0]))

    def test_output_format(self) -> None:
        bridge = FusionCoreBridge(n_layers=6)
        phases = np.zeros(6)
        omegas = np.ones(6)
        fb = bridge.phases_to_feedback(phases, omegas)
        assert "R_global" in fb
        assert "mean_phase" in fb
        assert "mean_omega" in fb
        assert fb["n_oscillators"] == 6
        assert fb["R_global"] == pytest.approx(1.0)

    def test_mean_phase_just_below_zero_is_zero(self) -> None:
        """Rounding of a symmetric population does not give a full turn."""
        feedback = FusionCoreBridge(n_layers=2).phases_to_feedback(
            np.full(2, -1e-17), np.ones(2)
        )
        assert feedback["mean_phase"] == 0.0

    @pytest.mark.parametrize(
        ("phases", "omegas", "field"),
        [
            (np.ones((2, 2)), np.ones(4), "phases"),
            (np.array([], dtype=np.float64), np.ones(1), "phases"),
            (np.array([0.0, np.nan]), np.ones(2), "phases"),
            (np.ones(2), np.ones((1, 2)), "omegas"),
            (np.ones(2), np.array([1.0, np.inf]), "omegas"),
            (np.ones(3), np.ones(2), "omegas"),
        ],
    )
    def test_rejects_invalid_feedback_vectors(
        self,
        phases: object,
        omegas: object,
        field: str,
    ) -> None:
        bridge = FusionCoreBridge(n_layers=3)
        feedback_any: Callable[..., object] = bridge.phases_to_feedback
        with pytest.raises(ValueError, match=field):
            feedback_any(phases, omegas)


class TestConstructorValidation:
    @pytest.mark.parametrize("n_layers", [True, 1.5, "2", 0, 7])
    def test_invalid_n_layers_raise(self, n_layers: object) -> None:
        bridge_any: Callable[..., FusionCoreBridge] = FusionCoreBridge
        with pytest.raises(ValueError, match="n_layers"):
            bridge_any(n_layers=n_layers)

    def test_supported_subset_layer_count(self) -> None:
        bridge = FusionCoreBridge(n_layers=3)
        phases = bridge.observables_to_phases({})
        assert phases.shape == (3,)


class TestQProfileImport:
    def test_dict_import(self) -> None:
        bridge = FusionCoreBridge()
        q_data = {
            "q_min": 0.9,
            "q_max": 4.0,
            "q_axis": 0.95,
            "q_edge": 3.8,
        }
        result = bridge.import_q_profile(q_data)
        assert result["q_min"] == pytest.approx(0.9)
        assert result["q_edge"] == pytest.approx(3.8)

    def test_missing_keys_use_defaults(self) -> None:
        bridge = FusionCoreBridge()
        result = bridge.import_q_profile({})
        assert result["q_min"] == pytest.approx(1.0)
        assert result["q_max"] == pytest.approx(5.0)

    def test_object_import_via_getattr(self) -> None:
        bridge = FusionCoreBridge()

        class QProfile:
            q_min = 0.8
            q_max = 4.5
            q_axis = 0.85
            q_edge = 4.2

        result = bridge.import_q_profile(QProfile())
        assert result["q_min"] == pytest.approx(0.8)
        assert result["q_edge"] == pytest.approx(4.2)

    @pytest.mark.parametrize(
        "q_data",
        [
            {"q_min": np.nan},
            {"q_min": 0.0},
            {"q_min": 4.0, "q_max": 3.0},
            {"q_min": 1.0, "q_max": 5.0, "q_axis": 6.0},
            {"q_min": 1.0, "q_max": 5.0, "q_edge": 0.5},
        ],
    )
    def test_rejects_invalid_q_profile(self, q_data: dict[str, float]) -> None:
        bridge = FusionCoreBridge()
        with pytest.raises(ValueError, match="q_"):
            bridge.import_q_profile(q_data)


class TestStabilityChecks:
    def test_nominal_no_violations(self) -> None:
        bridge = FusionCoreBridge()
        violations = bridge.check_stability(
            {
                "q_min": 1.5,
                "beta_n": 2.0,
                "tau_e_ratio": 0.8,
            }
        )
        assert violations == []

    def test_q_min_violation(self) -> None:
        bridge = FusionCoreBridge()
        violations = bridge.check_stability({"q_min": 0.7})
        assert len(violations) == 1
        assert violations[0]["variable"] == "q_min"

    def test_beta_n_violation(self) -> None:
        bridge = FusionCoreBridge()
        violations = bridge.check_stability({"beta_n": 3.5})
        assert len(violations) == 1
        assert violations[0]["variable"] == "beta_n"

    def test_tau_e_ratio_soft_violation(self) -> None:
        bridge = FusionCoreBridge()
        violations = bridge.check_stability({"tau_e_ratio": 0.3})
        assert len(violations) == 1
        assert violations[0]["severity"] == "soft"

    def test_q_profile_fallback_for_q_min(self) -> None:
        bridge = FusionCoreBridge()
        violations = bridge.check_stability({"q_profile": 0.8})
        assert len(violations) == 1
        assert violations[0]["variable"] == "q_min"

    @pytest.mark.parametrize(
        "observables",
        [
            {"q_min": np.nan},
            {"beta_n": "high"},
            {"beta_n": -0.1},
            {"tau_e_ratio": True},
            {"tau_e_ratio": -0.1},
            "not-a-dict",
        ],
    )
    def test_rejects_invalid_stability_payload(self, observables: object) -> None:
        bridge = FusionCoreBridge()
        stability_any: Callable[..., object] = bridge.check_stability
        with pytest.raises(ValueError, match="stability"):
            stability_any(observables)


class TestEquilibriumImport:
    def test_import_equilibrium(self) -> None:
        bridge = FusionCoreBridge()
        result = bridge.import_equilibrium(
            {
                "q_profile": 2.0,
                "beta_n": 1.5,
                "tau_e": 2.0,
                "sawtooth_count": 3,
                "elm_count": 1,
                "mhd_amplitude": 0.2,
            }
        )
        assert result["q_profile"] == pytest.approx(2.0)
        assert result["sawtooth_count"] == 3

    @pytest.mark.parametrize(
        ("kernel_result", "field"),
        [
            ({"q_profile": np.nan}, "q_profile"),
            ({"q_profile": -0.1}, "q_profile"),
            ({"beta_n": -0.1}, "beta_n"),
            ({"tau_e": -0.1}, "tau_e"),
            ({"sawtooth_count": -1}, "sawtooth_count"),
            ({"elm_count": True}, "elm_count"),
            ({"mhd_amplitude": -0.1}, "mhd_amplitude"),
            ("not-a-dict", "kernel_result"),
        ],
    )
    def test_import_equilibrium_rejects_invalid_payload(
        self,
        kernel_result: object,
        field: str,
    ) -> None:
        bridge = FusionCoreBridge()
        equilibrium_any: Callable[..., object] = bridge.import_equilibrium
        with pytest.raises(ValueError, match=field):
            equilibrium_any(kernel_result)


class TestFusionDomainpack:
    def test_binding_spec_loads(self) -> None:
        from pathlib import Path

        from scpn_phase_orchestrator.binding.loader import load_binding_spec

        _root = Path(__file__).parent.parent
        spec_path = _root / "domainpacks" / "fusion_equilibrium" / "binding_spec.yaml"
        spec = load_binding_spec(spec_path)
        assert spec.name == "fusion_equilibrium"
        assert len(spec.layers) == 6
        n_osc = sum(len(ly.oscillator_ids) for ly in spec.layers)
        assert n_osc == 12

    def test_binding_spec_validates(self) -> None:
        from pathlib import Path

        from scpn_phase_orchestrator.binding import validate_binding_spec
        from scpn_phase_orchestrator.binding.loader import load_binding_spec

        _root = Path(__file__).parent.parent
        spec_path = _root / "domainpacks" / "fusion_equilibrium" / "binding_spec.yaml"
        spec = load_binding_spec(spec_path)
        errors = validate_binding_spec(spec)
        assert errors == [], f"Validation errors: {errors}"


class TestFusionCorePipelineWiring:
    """Pipeline: FusionCoreBridge → K_nm → engine → R."""

    def test_fusion_observables_to_engine(self) -> None:
        """FusionCoreBridge.observables_to_phases → engine → R∈[0,1].
        Proves tokamak observables feed simulation core."""
        from scpn_phase_orchestrator.upde.engine import UPDEEngine
        from scpn_phase_orchestrator.upde.order_params import (
            compute_order_parameter,
        )

        bridge = FusionCoreBridge(n_layers=4)
        snapshot = {
            "ne": [1e19, 1.2e19, 0.9e19, 1.1e19],
            "Te": [3.0, 2.8, 3.2, 2.5],
            "q": [1.0, 1.5, 2.0, 3.0],
        }
        phases = bridge.observables_to_phases(snapshot)
        n = len(phases)
        assert n == 4

        eng = UPDEEngine(n, dt=0.01)
        omegas = np.ones(n)
        knm = 0.5 * np.ones((n, n))
        np.fill_diagonal(knm, 0.0)
        alpha = np.zeros((n, n))
        for _ in range(100):
            phases = eng.step(
                phases,
                omegas,
                knm,
                0.0,
                0.0,
                alpha,
            )
        r, _ = compute_order_parameter(phases)
        assert 0.0 <= r <= 1.0
