# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Plasma-control bridge tests

from __future__ import annotations

import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import numpy as np
import pytest

from scpn_phase_orchestrator.adapters.plasma_control_bridge import (
    PlasmaControlBridge,
)

TWO_PI = 2.0 * np.pi

_R = TypeVar("_R")


def _call(fn: Callable[..., _R], *args: object, **kwargs: object) -> _R:
    """Call ``fn`` with arguments that are deliberately outside its types."""
    return fn(*args, **kwargs)


class _UncoercibleArray:
    def __array__(self, *_args: object, **_kwargs: object) -> np.ndarray:
        raise TypeError("not array coercible")


class TestConstructorValidation:
    @pytest.mark.parametrize("n_layers", [True, 1.5, "2", 0, 9])
    def test_invalid_n_layers_raise(self, n_layers: object) -> None:
        with pytest.raises(ValueError, match="n_layers"):
            _call(PlasmaControlBridge, n_layers=n_layers)

    def test_supported_subset_layer_count(self) -> None:
        bridge = PlasmaControlBridge(n_layers=3)
        assert len(bridge.import_plasma_omega()) == 3


class TestKnmSpecImport:
    @pytest.mark.parametrize(
        "matrix",
        [_UncoercibleArray(), np.array(["not-numeric"], dtype=object)],
    )
    def test_rejects_non_numeric_coupling_payloads(self, matrix: object) -> None:
        bridge = PlasmaControlBridge(n_layers=2)

        with pytest.raises(ValueError, match="Layer Knm"):
            bridge.import_knm_spec(matrix)

    def test_kronecker_expansion_shape(self) -> None:
        bridge = PlasmaControlBridge(n_layers=4)
        layer_knm = np.array(
            [
                [0.0, 0.5, 0.2, 0.1],
                [0.5, 0.0, 0.4, 0.15],
                [0.2, 0.4, 0.0, 0.3],
                [0.1, 0.15, 0.3, 0.0],
            ]
        )
        spec = {"matrix": layer_knm.tolist(), "n_osc_per_layer": 3}
        coupling = bridge.import_knm_spec(spec)
        assert coupling.knm.shape == (12, 12)
        assert coupling.alpha.shape == (12, 12)
        assert np.all(np.diag(coupling.knm) == 0.0)

    def test_kronecker_expansion_preserves_structure(self) -> None:
        bridge = PlasmaControlBridge(n_layers=2)
        layer_knm = np.array([[0.0, 0.8], [0.8, 0.0]])
        coupling = bridge.import_knm_spec(layer_knm)
        # n_osc_per_layer defaults to 2 → shape (4,4)
        assert coupling.knm.shape == (4, 4)
        # Off-diagonal blocks should carry the 0.8 coupling
        assert coupling.knm[0, 2] == pytest.approx(0.8)
        assert coupling.knm[2, 0] == pytest.approx(0.8)

    def test_rejects_non_square(self) -> None:
        bridge = PlasmaControlBridge(n_layers=4)
        with pytest.raises(ValueError, match="square"):
            bridge.import_knm_spec(np.zeros((3, 4)))

    def test_rejects_wrong_layer_knm_size(self) -> None:
        bridge = PlasmaControlBridge(n_layers=4)
        with pytest.raises(ValueError, match="n_layers"):
            bridge.import_knm_spec(np.zeros((3, 3)))

    def test_rejects_nonfinite_layer_knm(self) -> None:
        bridge = PlasmaControlBridge(n_layers=2)
        with pytest.raises(ValueError, match="finite"):
            bridge.import_knm_spec(np.array([[0.0, np.nan], [0.0, 0.0]]))

    def test_rejects_boolean_layer_knm_alias(self) -> None:
        bridge = PlasmaControlBridge(n_layers=2)
        with pytest.raises(ValueError, match="Layer Knm"):
            bridge.import_knm_spec(np.array([[False, True], [True, False]]))

    def test_rejects_nonzero_layer_self_coupling(self) -> None:
        bridge = PlasmaControlBridge(n_layers=2)
        with pytest.raises(ValueError, match="self-coupling"):
            bridge.import_knm_spec(np.array([[0.1, 0.8], [0.8, 0.0]]))

    def test_import_knm_spec_copies_input_matrix(self) -> None:
        bridge = PlasmaControlBridge(n_layers=2)
        layer_knm = np.array([[0.0, 0.8], [0.8, 0.0]])
        coupling = bridge.import_knm_spec(layer_knm)
        layer_knm[0, 1] = 99.0

        assert coupling.knm[0, 2] == pytest.approx(0.8)

    @pytest.mark.parametrize("n_osc_per_layer", [True, 0, -1, 1.5, "2"])
    def test_rejects_invalid_n_osc_per_layer(self, n_osc_per_layer: object) -> None:
        bridge = PlasmaControlBridge(n_layers=2)
        with pytest.raises(ValueError, match="n_osc_per_layer"):
            bridge.import_knm_spec(
                {"matrix": np.eye(2).tolist(), "n_osc_per_layer": n_osc_per_layer}
            )


class TestSnapshotImport:
    def test_rejects_non_mapping_tick_result(self) -> None:
        bridge = PlasmaControlBridge()

        with pytest.raises(ValueError, match="dict"):
            _call(bridge.import_snapshot, [])

    def test_snapshot_to_upde_state(self) -> None:
        bridge = PlasmaControlBridge(n_layers=4)
        phases = np.linspace(0, TWO_PI, 8, endpoint=False)
        snapshot = {
            "phases": phases.tolist(),
            "regime": "DEGRADED",
            "layer_sizes": [2, 2, 2, 2],
            "stability": 0.65,
        }
        state = bridge.import_snapshot(snapshot)
        assert state.regime_id == "DEGRADED"
        assert state.stability_proxy == pytest.approx(0.65)
        assert len(state.layers) == 4
        for ls in state.layers:
            assert 0.0 <= ls.R <= 1.0

    def test_snapshot_default_layer_sizes(self) -> None:
        bridge = PlasmaControlBridge(n_layers=4)
        snapshot = {"phases": [0.0] * 8}
        state = bridge.import_snapshot(snapshot)
        assert len(state.layers) == 4

    def test_snapshot_without_stability_takes_the_mean_order_parameter(self) -> None:
        """One locked layer and one of opposite phases have a mean of one half."""
        phases = [1.0, 1.0, 0.0, np.pi]
        state = PlasmaControlBridge(n_layers=2).import_snapshot({"phases": phases})
        assert state.stability_proxy == pytest.approx(0.5)
        locked = PlasmaControlBridge(n_layers=2).import_snapshot({"phases": [1.0] * 4})
        assert locked.stability_proxy == pytest.approx(1.0)

    def test_snapshot_refuses_phases_that_no_equal_layers_hold(self) -> None:
        """Without the sizes the last phases would belong to no layer."""
        with pytest.raises(ValueError, match="23 phases do not divide into 8"):
            PlasmaControlBridge(n_layers=8).import_snapshot({"phases": [0.0] * 23})

    def test_snapshot_without_phases_says_where_they_are(self) -> None:
        """The keys are those of a scpn-control tick."""
        tick = {"tick": 1, "R_layer": [0.5] * 8, "guard_score": 0.5}
        with pytest.raises(ValueError, match="theta_layers"):
            PlasmaControlBridge().import_snapshot(tick)

    def test_snapshot_mean_phase_just_below_zero_is_zero(self) -> None:
        """The mean phase stays below a full turn."""
        state = PlasmaControlBridge(n_layers=1).import_snapshot({"phases": [-1e-17]})
        assert state.layers[0].psi == 0.0

    def test_snapshot_empty_layer_group(self) -> None:
        bridge = PlasmaControlBridge(n_layers=3)
        snapshot = {"phases": [0.1, 0.2], "layer_sizes": [1, 1, 0]}
        state = bridge.import_snapshot(snapshot)
        assert len(state.layers) == 3
        assert pytest.approx(0.0) == state.layers[2].R

    @pytest.mark.parametrize(
        ("snapshot", "field"),
        [
            ({"phases": []}, "phases"),
            ({"phases": [True, False]}, "phases"),
            ({"phases": [0.0, np.nan]}, "phases"),
            ({"phases": [[0.0, 1.0]]}, "phases"),
            ({"phases": [0.0, 1.0], "layer_sizes": [1]}, "layer_sizes"),
            ({"phases": [0.0, 1.0], "layer_sizes": [1, True]}, "layer_sizes"),
            ({"phases": [0.0, 1.0], "layer_sizes": [1, 2]}, "layer_sizes"),
            ({"phases": [0.0, 1.0], "stability": np.inf}, "stability"),
            ({"phases": [0.0, 1.0], "regime": ""}, "regime"),
        ],
    )
    def test_snapshot_rejects_invalid_payload(
        self, snapshot: dict[str, object], field: str
    ) -> None:
        bridge = PlasmaControlBridge(n_layers=2)
        with pytest.raises(ValueError, match=field):
            _call(bridge.import_snapshot, snapshot)


class TestLyapunovVerdict:
    def test_stable_verdict(self) -> None:
        bridge = PlasmaControlBridge()
        result = bridge.import_lyapunov_verdict({"score": 0.8})
        assert result["lyapunov_score"] == pytest.approx(0.8)
        assert result["stable"] is True

    def test_unstable_verdict(self) -> None:
        bridge = PlasmaControlBridge()
        result = bridge.import_lyapunov_verdict({"score": 0.1})
        assert result["stable"] is False

    def test_verdict_from_object(self) -> None:
        from types import SimpleNamespace

        bridge = PlasmaControlBridge()
        verdict = SimpleNamespace(score=0.6)
        result = bridge.import_lyapunov_verdict(verdict)
        assert result["lyapunov_score"] == pytest.approx(0.6)
        assert result["stable"] is True

    @pytest.mark.parametrize(
        ("growth", "score", "approved", "stable"),
        [
            (-0.05, 0.6224593312018546, True, True),
            (0.0, 0.5, True, True),
            (0.01, 0.47502081252106, False, False),
            (0.08, 0.31002551887238755, False, False),
            (0.2, 0.11920292202211755, False, False),
        ],
    )
    def test_growing_deviation_is_not_stable(
        self, growth: float, score: float, approved: bool, stable: bool
    ) -> None:
        """Verdicts of scpn-control's guard on ``0.01 exp(growth t)`` over 20 s."""
        bridge = PlasmaControlBridge()
        verdict = {"score": score, "approved": approved}
        assert bridge.import_lyapunov_verdict(verdict)["stable"] is stable
        alone = bridge.import_lyapunov_verdict({"score": score})
        assert alone["stable"] is (growth <= 0.0)

    def test_refusal_of_the_guard_outweighs_the_score(self) -> None:
        verdict = {"score": 0.9, "approved": False}
        assert PlasmaControlBridge().import_lyapunov_verdict(verdict)["stable"] is False

    @pytest.mark.parametrize(
        ("verdict", "field"),
        [({}, "score"), ({"guard_score": 0.8}, "score"), (object(), "score")]
        + [({"score": 0.8, "approved": value}, "approved") for value in (1, "yes")],
    )
    def test_incomplete_verdict_is_refused(self, verdict: object, field: str) -> None:
        with pytest.raises(ValueError, match=field):
            PlasmaControlBridge().import_lyapunov_verdict(verdict)

    @pytest.mark.parametrize("score", [-0.1, 1.1, np.nan, True])
    def test_rejects_invalid_lyapunov_score(self, score: object) -> None:
        bridge = PlasmaControlBridge()
        with pytest.raises(ValueError, match="score"):
            bridge.import_lyapunov_verdict({"score": score})


class TestPhysicsInvariants:
    def test_nominal_no_violations(self) -> None:
        bridge = PlasmaControlBridge()
        violations = bridge.check_physics_invariants(
            {
                "q_min": 1.5,
                "beta_n": 2.0,
                "greenwald": 0.8,
            }
        )
        assert violations == []

    def test_q_min_violation(self) -> None:
        bridge = PlasmaControlBridge()
        violations = bridge.check_physics_invariants({"q_min": 0.7})
        assert len(violations) == 1
        assert violations[0]["variable"] == "q_min"
        assert violations[0]["severity"] == "hard"

    def test_beta_n_violation(self) -> None:
        bridge = PlasmaControlBridge()
        violations = bridge.check_physics_invariants({"beta_n": 3.5})
        assert len(violations) == 1
        assert violations[0]["variable"] == "beta_n"

    def test_multiple_violations(self) -> None:
        bridge = PlasmaControlBridge()
        violations = bridge.check_physics_invariants(
            {
                "q_min": 0.5,
                "beta_n": 3.5,
                "greenwald": 1.5,
            }
        )
        assert len(violations) == 3

    def test_missing_values_no_crash(self) -> None:
        bridge = PlasmaControlBridge()
        violations = bridge.check_physics_invariants({})
        assert violations == []


class TestExportActions:
    def test_export_actions(self) -> None:
        bridge = PlasmaControlBridge()
        result = bridge.export_control_actions(
            [
                {"knob": "K", "scope": "global", "value": 0.5},
                {"knob": "zeta", "scope": "layer_0", "value": 0.1},
            ]
        )
        assert len(result["actions"]) == 2
        assert result["actions"][0]["knob"] == "K"

    @pytest.mark.parametrize(
        "actions",
        [
            [{"knob": "", "scope": "global", "value": 0.5}],
            [{"knob": "K", "scope": "", "value": 0.5}],
            [{"knob": "K", "scope": "global", "value": np.nan}],
            [{"knob": True, "scope": "global", "value": 0.5}],
            ["not-a-dict"],
            "not-a-list",
        ],
    )
    def test_export_actions_rejects_invalid_payload(self, actions: object) -> None:
        bridge = PlasmaControlBridge()
        with pytest.raises(ValueError, match="actions|knob|scope|value"):
            _call(bridge.export_control_actions, actions)


class TestPhysicsInvariantValidation:
    @pytest.mark.parametrize(
        "values",
        [
            {"q_min": np.nan},
            {"q_min": -0.1},
            {"beta_n": "high"},
            {"beta_n": -0.1},
            {"greenwald": True},
            {"greenwald": -0.1},
            "not-a-dict",
        ],
    )
    def test_physics_invariants_reject_invalid_values(self, values: object) -> None:
        bridge = PlasmaControlBridge()
        with pytest.raises(ValueError, match="physics invariant"):
            _call(bridge.check_physics_invariants, values)


class TestPlasmaOmega:
    def test_omega_length(self) -> None:
        bridge = PlasmaControlBridge(n_layers=8)
        omegas = bridge.import_plasma_omega(n_osc_per_layer=2)
        assert len(omegas) == 16
        assert np.all(omegas > 0)

    def test_omega_single_oscillator(self) -> None:
        bridge = PlasmaControlBridge(n_layers=4)
        omegas = bridge.import_plasma_omega(n_osc_per_layer=1)
        assert len(omegas) == 4

    @pytest.mark.parametrize("n_osc_per_layer", [True, 0, -1, 1.5, "2"])
    def test_omega_rejects_invalid_oscillator_count(
        self, n_osc_per_layer: object
    ) -> None:
        bridge = PlasmaControlBridge(n_layers=4)
        with pytest.raises(ValueError, match="n_osc_per_layer"):
            _call(bridge.import_plasma_omega, n_osc_per_layer=n_osc_per_layer)


class TestPlasmaDomainpack:
    def test_binding_spec_loads(self) -> None:
        from scpn_phase_orchestrator.binding.loader import load_binding_spec

        _root = Path(__file__).parent.parent
        spec_path = _root / "domainpacks" / "plasma_control" / "binding_spec.yaml"
        spec = load_binding_spec(spec_path)
        assert spec.name == "plasma_control"
        assert len(spec.layers) == 8
        n_osc = sum(len(ly.oscillator_ids) for ly in spec.layers)
        assert n_osc == 16

    def test_binding_spec_validates(self) -> None:
        from scpn_phase_orchestrator.binding import validate_binding_spec
        from scpn_phase_orchestrator.binding.loader import load_binding_spec

        _root = Path(__file__).parent.parent
        spec_path = _root / "domainpacks" / "plasma_control" / "binding_spec.yaml"
        spec = load_binding_spec(spec_path)
        errors = validate_binding_spec(spec)
        assert errors == [], f"Validation errors: {errors}"


class TestPlasmaControlPipelineWiring:
    """Pipeline: PlasmaControlBridge → K_nm + omegas → engine → R."""

    def test_plasma_bridge_drives_engine(self) -> None:
        """import_knm_spec + import_plasma_omega → engine → R∈[0,1].
        Proves plasma control bridge feeds simulation."""
        from scpn_phase_orchestrator.upde.engine import UPDEEngine
        from scpn_phase_orchestrator.upde.order_params import (
            compute_order_parameter,
        )

        n_layers = 4
        bridge = PlasmaControlBridge(n_layers=n_layers)
        layer_knm = np.ones((n_layers, n_layers)) * 0.3
        np.fill_diagonal(layer_knm, 0.0)
        cs = bridge.import_knm_spec(
            {"matrix": layer_knm.tolist(), "n_osc_per_layer": 1},
        )
        omegas = bridge.import_plasma_omega(n_osc_per_layer=1)
        n = len(omegas)

        eng = UPDEEngine(n, dt=0.01)
        rng = np.random.default_rng(0)
        phases = rng.uniform(0, 2 * np.pi, n)
        for _ in range(200):
            phases = eng.step(
                phases,
                omegas,
                cs.knm,
                0.0,
                0.0,
                cs.alpha,
            )
        r, _ = compute_order_parameter(phases)
        assert 0.0 <= r <= 1.0


def test_no_extra_installs_the_package_that_requires_this_one() -> None:
    """SCPN Control requires this package; an extra with it would close a circle."""
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    extras = project["project"]["optional-dependencies"]
    locked = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))["package"]

    assert "plasma" not in extras
    assert [r for extra in extras.values() for r in extra if "scpn-control" in r] == []
    assert "scpn-control" not in {package["name"] for package in locked}
