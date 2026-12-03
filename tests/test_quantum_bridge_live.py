# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Live quantum-control bridge tests

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Callable, Mapping
from hashlib import sha256
from types import ModuleType
from typing import Any, TypeVar

import numpy as np
import pytest

from scpn_phase_orchestrator.adapters.quantum_control_bridge import (
    QuantumControlBridge,
)
from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState

HAS_QC = importlib.util.find_spec("scpn_quantum_control") is not None

_R = TypeVar("_R")


def _call(fn: Callable[..., _R], *args: object, **kwargs: object) -> _R:
    """Call ``fn`` with arguments that are deliberately outside its types."""
    return fn(*args, **kwargs)


def _items(value: object) -> list[object]:
    """Narrow a manifest list section to a list."""
    assert isinstance(value, list | tuple)
    return list(value)


def _mapping(value: object) -> dict[str, object]:
    """Narrow a manifest section to a mapping."""
    assert isinstance(value, dict)
    return value


def _make_state() -> UPDEState:
    return UPDEState(
        layers=[
            LayerState(R=0.9, psi=0.5),
            LayerState(R=0.7, psi=1.2),
        ],
        cross_layer_alignment=np.eye(2),
        stability_proxy=0.8,
        regime_id="nominal",
    )


def _install_fake_binding(
    monkeypatch: pytest.MonkeyPatch, captured: dict[str, object]
) -> None:
    """Install a fake quantum module whose specification uses the IDs a, b and c."""

    def fake_orchestrator_to_quantum_phases(
        payload: Mapping[str, object],
    ) -> np.ndarray:
        """Record the bound phases and return two reduced phases."""
        captured["payload"] = dict(payload)
        return np.array([0.1, 0.2], dtype=np.float64)

    def fake_quantum_to_orchestrator_phases(theta: object) -> dict[str, float]:
        """Return the specification's IDs, as the real inverse mapping does."""
        values = np.asarray(theta, dtype=np.float64)
        return {"a": float(values[0]), "b": float(values[1]), "c": float(values[0])}

    _install_fake_quantum_module(
        monkeypatch,
        orchestrator_to_quantum_phases=fake_orchestrator_to_quantum_phases,
        quantum_to_orchestrator_phases=fake_quantum_to_orchestrator_phases,
    )


def _install_fake_quantum_module(
    monkeypatch: pytest.MonkeyPatch,
    *,
    orchestrator_to_quantum_phases: Callable[..., object] | None = None,
    quantum_to_orchestrator_phases: Callable[..., object] | None = None,
) -> None:
    for module_name in (
        "scpn_quantum_control.bridge",
        "scpn_quantum_control.bridge.knm_hamiltonian",
        "scpn_quantum_control.phase",
        "scpn_quantum_control.phase.xy_kuramoto",
    ):
        monkeypatch.delitem(sys.modules, module_name, raising=False)
    module = ModuleType("scpn_quantum_control")
    attrs: Any = module
    if orchestrator_to_quantum_phases is not None:
        attrs.orchestrator_to_quantum_phases = orchestrator_to_quantum_phases
    if quantum_to_orchestrator_phases is not None:
        attrs.quantum_to_orchestrator_phases = quantum_to_orchestrator_phases
    monkeypatch.setitem(sys.modules, "scpn_quantum_control", module)


def _install_fake_quantum_bridge_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    knm_to_hamiltonian: Callable[..., object],
) -> None:
    base_module = ModuleType("scpn_quantum_control")
    bridge_module = ModuleType("scpn_quantum_control.bridge")
    hamiltonian_module = ModuleType("scpn_quantum_control.bridge.knm_hamiltonian")
    base_attrs: Any = base_module
    bridge_attrs: Any = bridge_module
    hamiltonian_attrs: Any = hamiltonian_module
    bridge_attrs.__path__ = []
    hamiltonian_attrs.knm_to_hamiltonian = knm_to_hamiltonian
    bridge_attrs.knm_hamiltonian = hamiltonian_module
    base_attrs.bridge = bridge_module
    base_attrs.__path__ = []
    monkeypatch.setitem(sys.modules, "scpn_quantum_control", base_module)
    monkeypatch.setitem(sys.modules, "scpn_quantum_control.bridge", bridge_module)
    monkeypatch.setitem(
        sys.modules,
        "scpn_quantum_control.bridge.knm_hamiltonian",
        hamiltonian_module,
    )


def _install_fake_quantum_solver_module(
    monkeypatch: pytest.MonkeyPatch,
    *,
    solver_type: type,
) -> None:
    base_module = ModuleType("scpn_quantum_control")
    phase_module = ModuleType("scpn_quantum_control.phase")
    phase_xy_module = ModuleType("scpn_quantum_control.phase.xy_kuramoto")
    base_attrs: Any = base_module
    phase_attrs: Any = phase_module
    phase_xy_attrs: Any = phase_xy_module
    phase_attrs.__path__ = []
    phase_xy_attrs.QuantumKuramotoSolver = solver_type
    phase_attrs.xy_kuramoto = phase_xy_module
    base_attrs.phase = phase_module
    base_attrs.__path__ = []
    monkeypatch.setitem(sys.modules, "scpn_quantum_control", base_module)
    monkeypatch.setitem(sys.modules, "scpn_quantum_control.phase", phase_module)
    monkeypatch.setitem(
        sys.modules,
        "scpn_quantum_control.phase.xy_kuramoto",
        phase_xy_module,
    )


# The tests below exercise the adapter paths that do NOT require the
# scpn_quantum_control dependency — import_knm, import_artifact,
# export_artifact. They were previously gated on ``HAS_QC`` for the
# whole module, which skipped useful coverage when the optional
# dependency was absent. Only the orchestrator_to_quantum /
# quantum_to_orchestrator / solve_q_upde paths need HAS_QC.


class TestQuantumBridgeAdapterLocal:
    """Paths that do not reach into the scpn-quantum-control library."""

    def test_export_artifact_populates_all_fields(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=4)
        state = _make_state()
        d = bridge.export_artifact(state)
        assert set(d) >= {"regime", "fidelity", "layers", "cross_alignment"}
        assert d["fidelity"] == 0.8
        assert len(d["layers"]) == 2

    def test_export_import_roundtrip_local(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=4)
        state = _make_state()
        bridge.export_artifact(state)
        imported = bridge.import_artifact(
            {"phases": np.array([0.5, 1.2, 0.8, 0.3]), "fidelity": 0.95}
        )
        assert len(imported.layers) == 2
        assert imported.stability_proxy == 0.95

    def test_import_knm_preserves_values(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=4)
        knm = np.array(
            [
                [0.0, 0.3, 0.1, 0.05],
                [0.3, 0.0, 0.2, 0.1],
                [0.1, 0.2, 0.0, 0.15],
                [0.05, 0.1, 0.15, 0.0],
            ]
        )
        coupling = bridge.import_knm(knm)
        assert coupling.knm.shape == (4, 4)
        np.testing.assert_allclose(coupling.knm, knm)

    def test_import_knm_initialises_zero_alpha(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=3)
        knm = np.array([[0.0, 0.4, 0.1], [0.4, 0.0, 0.2], [0.1, 0.2, 0.0]])
        coupling = bridge.import_knm(knm)
        assert np.all(coupling.alpha == 0.0)

    def test_import_knm_rejects_non_square(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=3)
        with pytest.raises(ValueError, match="Knm must be square"):
            bridge.import_knm(np.zeros((2, 4)))

    def test_import_artifact_defaults_when_fields_missing(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        state = bridge.import_artifact({"phases": [0.0, np.pi]})
        assert state.stability_proxy == 0.0
        assert state.regime_id == "NOMINAL"

    def test_export_artifact_rejects_non_upde_state(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        with pytest.raises(ValueError, match="state must be a UPDEState"):
            _call(bridge.export_artifact, object())

    def test_export_artifact_rejects_non_finite_layer_metrics(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        state = UPDEState(
            layers=[
                LayerState(R=float("nan"), psi=0.2),
            ],
            cross_layer_alignment=np.eye(1),
            stability_proxy=0.4,
            regime_id="NOMINAL",
        )
        with pytest.raises(ValueError, match="layers\\[0\\]\\.R must be finite"):
            bridge.export_artifact(state)

    def test_export_artifact_rejects_non_finite_cross_alignment(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=3)
        state = UPDEState(
            layers=[LayerState(R=1.0, psi=0.0)],
            cross_layer_alignment=np.array([[float("nan")]]),
            stability_proxy=0.4,
            regime_id="NOMINAL",
        )
        with pytest.raises(ValueError, match="must contain finite values"):
            bridge.export_artifact(state)

    def test_export_artifact_rejects_cross_layer_shape_mismatch(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=3)
        state = UPDEState(
            layers=[
                LayerState(R=1.0, psi=0.0),
                LayerState(R=1.0, psi=1.0),
            ],
            cross_layer_alignment=np.eye(3),
            stability_proxy=0.4,
            regime_id="NOMINAL",
        )
        with pytest.raises(ValueError, match="shape must match number of layers"):
            bridge.export_artifact(state)

    def test_build_quantum_compiler_manifest_has_reproducible_handoff_metadata(
        self,
    ) -> None:
        bridge = QuantumControlBridge(n_oscillators=3)
        knm = np.array(
            [[0.0, 0.1, 0.0], [0.1, 0.0, 0.05], [0.0, 0.05, 0.0]],
            dtype=np.float64,
        )
        omegas = np.array([0.4, 0.5, 0.6], dtype=np.float64)
        manifest = bridge.build_quantum_compiler_manifest(knm, omegas, dt=0.2)
        assert manifest["manifest_kind"] == "quantum_compiler_manifest"
        assert manifest["schema_version"] == 2
        assert manifest["n_qubits"] == 3
        assert manifest["status"] == "co_simulation_parity_passed"
        assert manifest["qpu_execution_permitted"] is False
        assert manifest["actuation_permitted"] is False
        assert manifest["target_backends"] == ["qiskit_openqasm3", "pennylane_qasm"]
        assert _mapping(manifest["co_simulation_parity"])["term_count"] == len(
            _items(manifest["frequency_terms"]) + _items(manifest["coupling_terms"])
        )
        openqasm = manifest["openqasm"]
        assert isinstance(openqasm, str)
        assert openqasm.startswith("OPENQASM 3.0;")
        parity_projection = json.dumps(
            {key: value for key, value in manifest.items() if key != "manifest_sha256"},
            sort_keys=True,
            separators=(",", ":"),
        )
        assert (
            manifest["manifest_sha256"]
            == sha256(parity_projection.encode("utf-8")).hexdigest()
        )


class TestQuantumBridgeDependencyShim:
    def test_orchestrator_to_quantum_honours_contract_with_fake_dependency(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured: dict[str, object] = {}
        _install_fake_binding(monkeypatch, captured)

        bridge = QuantumControlBridge(n_oscillators=4)
        phases = bridge.orchestrator_to_quantum(
            _make_state(), binding={"a": 0, "b": 1, "c": 0}
        )
        np.testing.assert_allclose(phases, np.array([0.1, 0.2], dtype=np.float64))
        assert captured["payload"] == {"a": 0.5, "b": 1.2, "c": 0.5}

    def test_orchestrator_to_quantum_refuses_without_a_binding(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=4)
        with pytest.raises(ValueError, match="needs an explicit binding"):
            bridge.orchestrator_to_quantum(_make_state())

    @pytest.mark.parametrize("binding", [["a"], ("a", 0), "a"])
    def test_orchestrator_to_quantum_refuses_a_binding_that_is_no_mapping(
        self, binding: Any
    ) -> None:
        bridge = QuantumControlBridge(n_oscillators=4)
        with pytest.raises(ValueError, match="binding must be a mapping"):
            bridge.orchestrator_to_quantum(_make_state(), binding=binding)

    @pytest.mark.parametrize(
        "binding", [{1: 0}, {"a": 0, 1: 0}, {"": 0}, {"  ": 0}, {"a\x01": 0}]
    )
    def test_orchestrator_to_quantum_refuses_a_key_that_is_no_identifier(
        self, binding: Any
    ) -> None:
        bridge = QuantumControlBridge(n_oscillators=4)
        with pytest.raises(ValueError, match="binding key must"):
            bridge.orchestrator_to_quantum(_make_state(), binding=binding)

    @pytest.mark.parametrize("layer", [2, -1, True])
    def test_orchestrator_to_quantum_refuses_a_binding_to_no_layer(
        self, layer: int
    ) -> None:
        bridge = QuantumControlBridge(n_oscillators=4)
        with pytest.raises(ValueError, match="names no layer"):
            bridge.orchestrator_to_quantum(_make_state(), binding={"a": layer})

    @pytest.mark.parametrize(
        ("binding", "message"),
        [
            ({"a": 0, "b": 1}, r"missing \['c'\], not in the specification \[\]"),
            (
                {"a": 0, "b": 1, "c": 0, "d": 1},
                r"missing \[\], not in the specification \['d'\]",
            ),
        ],
    )
    def test_orchestrator_to_quantum_refuses_an_incomplete_or_foreign_binding(
        self,
        monkeypatch: pytest.MonkeyPatch,
        binding: dict[str, int],
        message: str,
    ) -> None:
        _install_fake_binding(monkeypatch, {})
        bridge = QuantumControlBridge(n_oscillators=4)
        with pytest.raises(ValueError, match=message):
            bridge.orchestrator_to_quantum(_make_state(), binding=binding)

    def test_orchestrator_to_quantum_contract_import_fails_if_contract_missing(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _install_fake_quantum_module(monkeypatch)
        bridge = QuantumControlBridge(n_oscillators=4)
        with pytest.raises(ImportError, match="orchestrator_to_quantum_phases"):
            bridge.orchestrator_to_quantum(_make_state(), binding={"a": 0})

    def test_quantum_to_orchestrator_honours_contract_with_fake_dependency(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured: dict[str, object] = {}

        def fake_quantum_to_orchestrator_phases(payload: object) -> dict[str, object]:
            captured["payload"] = payload
            return {"phases": list(np.asarray(payload, dtype=np.float64))}

        _install_fake_quantum_module(
            monkeypatch,
            quantum_to_orchestrator_phases=fake_quantum_to_orchestrator_phases,
        )

        bridge = QuantumControlBridge(n_oscillators=2)
        payload = bridge.quantum_to_orchestrator(
            np.array([0.8, 1.1], dtype=np.float64),
        )
        assert payload["phases"] == [0.8, 1.1]
        received = captured["payload"]
        assert isinstance(received, np.ndarray)
        np.testing.assert_allclose(received, np.array([0.8, 1.1]))

    def test_quantum_to_orchestrator_contract_import_fails_if_contract_missing(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _install_fake_quantum_module(monkeypatch)
        bridge = QuantumControlBridge(n_oscillators=2)
        with pytest.raises(ImportError, match="quantum_to_orchestrator_phases"):
            bridge.quantum_to_orchestrator(np.array([0.8, 1.1]))

    def test_quantum_to_orchestrator_rejects_invalid_payload_shape(self) -> None:
        bridge = QuantumControlBridge(3)
        with pytest.raises(ValueError, match="quantum_theta shape"):
            bridge.quantum_to_orchestrator(np.array([0.0, 0.1]))

    def test_quantum_to_orchestrator_rejects_non_finite_phases(self) -> None:
        bridge = QuantumControlBridge(2)
        with pytest.raises(
            ValueError, match="quantum_theta must contain finite values"
        ):
            bridge.quantum_to_orchestrator(np.array([0.0, float("nan")]))

    def test_build_hamiltonian_rejects_invalid_shapes_without_dependency(self) -> None:
        bridge = QuantumControlBridge(3)
        with pytest.raises(ValueError, match="does not match n_oscillators=3"):
            bridge.build_hamiltonian(np.ones((2, 2)), np.ones(3))

    def test_build_hamiltonian_uses_fake_quantum_control_dependency(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured: dict[str, object] = {}

        def fake_knm_to_hamiltonian(
            knm: np.ndarray,
            omegas: np.ndarray,
        ) -> object:
            captured["knm"] = knm
            captured["omegas"] = omegas
            return {"kind": "hamiltonian"}

        _install_fake_quantum_bridge_modules(
            monkeypatch,
            knm_to_hamiltonian=fake_knm_to_hamiltonian,
        )
        bridge = QuantumControlBridge(2)
        knm = np.array([[0.0, 0.2], [0.3, 0.0]])
        omegas = np.array([0.1, 0.2])
        result = bridge.build_hamiltonian(knm, omegas)
        assert isinstance(result, dict)
        assert result["kind"] == "hamiltonian"
        received_knm = captured["knm"]
        received_omegas = captured["omegas"]
        assert isinstance(received_knm, np.ndarray)
        assert isinstance(received_omegas, np.ndarray)
        np.testing.assert_allclose(received_knm, np.array([[0.0, 0.2], [0.3, 0.0]]))
        np.testing.assert_allclose(received_omegas, omegas)

    def test_build_hamiltonian_fails_if_dependency_contract_missing(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _install_fake_quantum_module(monkeypatch)
        bridge = QuantumControlBridge(2)
        with pytest.raises(ImportError):
            bridge.build_hamiltonian(np.ones((2, 2)), np.ones(2))

    def test_solve_q_upde_rejects_invalid_t_max_before_dependency_import(self) -> None:
        bridge = QuantumControlBridge(2)
        with pytest.raises(ValueError, match="t_max must be finite and positive"):
            bridge.solve_q_upde(np.ones((2, 2)), np.ones(2), t_max=0.0)

    def test_solve_q_upde_uses_fake_quantum_control_dependency(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured: dict[str, object] = {}

        class FakeSolver:
            def __init__(
                self,
                *,
                n_oscillators: int,
                K_coupling: np.ndarray,
                omega_natural: np.ndarray,
                trotter_order: int,
            ) -> None:
                captured["n_oscillators"] = n_oscillators
                captured["trotter_order"] = trotter_order
                captured["K_coupling"] = K_coupling
                captured["omega_natural"] = omega_natural

            def run(
                self,
                *,
                t_max: float,
                dt: float,
                trotter_per_step: int,
            ) -> dict[str, object]:
                captured["t_max"] = t_max
                captured["dt"] = dt
                captured["trotter_per_step"] = trotter_per_step
                return {"ok": True}

        _install_fake_quantum_solver_module(monkeypatch, solver_type=FakeSolver)
        bridge = QuantumControlBridge(2, trotter_order=3)
        result = bridge.solve_q_upde(
            knm=np.array([[0.0, 0.2], [0.2, 0.0]]),
            omegas=np.array([0.1, 0.4]),
            t_max=0.7,
            dt=0.2,
            trotter_per_step=6,
        )
        assert result == {"ok": True}
        assert captured["n_oscillators"] == 2
        assert captured["trotter_order"] == 3
        assert captured["t_max"] == 0.7
        assert captured["dt"] == 0.2
        assert captured["trotter_per_step"] == 6

    def test_solve_q_upde_fails_if_solver_contract_is_missing(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _install_fake_quantum_module(monkeypatch)
        bridge = QuantumControlBridge(2)
        with pytest.raises(ImportError):
            bridge.solve_q_upde(np.ones((2, 2)), np.ones(2))


@pytest.mark.skipif(not HAS_QC, reason="scpn-quantum-control not installed")
class TestQuantumBridgeLive:
    """Paths that dispatch into the scpn_quantum_control library."""

    def test_orchestrator_to_quantum_roundtrip(self) -> None:
        from scpn_quantum_control import quantum_to_orchestrator_phases

        bridge = QuantumControlBridge(n_oscillators=4)
        state = _make_state()
        identifiers = sorted(quantum_to_orchestrator_phases(np.zeros(18)))
        binding = {
            oscillator_id: index % 2 for index, oscillator_id in enumerate(identifiers)
        }

        q_phases = bridge.orchestrator_to_quantum(state, binding=binding)
        rotated = UPDEState(
            layers=[
                LayerState(R=layer.R, psi=layer.psi + 0.625) for layer in state.layers
            ],
            cross_layer_alignment=state.cross_layer_alignment,
            stability_proxy=state.stability_proxy,
            regime_id=state.regime_id,
        )
        turned = bridge.orchestrator_to_quantum(rotated, binding=binding)
        assert q_phases.shape == (18,)
        assert not np.allclose(q_phases, 0.0)
        np.testing.assert_allclose(
            np.angle(np.exp(1j * (turned - q_phases))), 0.625, atol=1e-12
        )

        result = QuantumControlBridge(n_oscillators=18).quantum_to_orchestrator(
            q_phases
        )
        assert set(result) == set(identifiers)

    def test_orchestrator_to_quantum_refuses_an_incomplete_binding(self) -> None:
        from scpn_quantum_control import quantum_to_orchestrator_phases

        bridge = QuantumControlBridge(n_oscillators=4)
        identifiers = sorted(quantum_to_orchestrator_phases(np.zeros(18)))
        binding = dict.fromkeys(identifiers[1:], 0)
        with pytest.raises(ValueError, match="missing"):
            bridge.orchestrator_to_quantum(_make_state(), binding=binding)

    def test_build_hamiltonian_returns_object(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=3)
        knm = np.eye(3) * 0.0 + 0.2  # uniform non-zero off-diagonal
        np.fill_diagonal(knm, 0.0)
        omegas = np.ones(3)
        ham = bridge.build_hamiltonian(knm, omegas)
        assert ham is not None


# Pipeline wiring: the adapter-local tests above cover every code path
# that does not cross into scpn_quantum_control, so the file still
# contributes coverage in minimal CI environments. The live suite
# activates only when the optional dependency is present.
