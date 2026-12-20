# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Quantum-control bridge tests

from __future__ import annotations

import builtins
import importlib.util
import json
import re
import sys
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from typing import Any, TypeVar

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_phase_orchestrator.coupling.knm import CouplingState
from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState

_R = TypeVar("_R")


def _call(fn: Callable[..., _R], *args: object, **kwargs: object) -> _R:
    """Call ``fn`` with arguments that are deliberately outside its types."""
    return fn(*args, **kwargs)


_BRIDGE_PATH = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "scpn_phase_orchestrator"
    / "adapters"
    / "quantum_control_bridge.py"
)
_BRIDGE_SPEC = importlib.util.spec_from_file_location(
    "scpn_phase_orchestrator.adapters.quantum_control_bridge",
    _BRIDGE_PATH,
)
assert _BRIDGE_SPEC is not None
assert _BRIDGE_SPEC.loader is not None
_BRIDGE_MODULE = importlib.util.module_from_spec(_BRIDGE_SPEC)
_BRIDGE_SPEC.loader.exec_module(_BRIDGE_MODULE)
QuantumControlBridge = _BRIDGE_MODULE.QuantumControlBridge
read_scpn_upde_import_v2 = _BRIDGE_MODULE.read_scpn_upde_import_v2
encode_scpn_upde_import_v2 = _BRIDGE_MODULE.encode_scpn_upde_import_v2

TWO_PI = 2.0 * np.pi


def _canonical_digest(payload: dict[str, object]) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(text.encode("utf-8")).hexdigest()


def _numeric_digest(value: object, *, name: str) -> str:
    return _canonical_digest({"name": name, "value": value})


def _scpn_upde_edge_payload() -> dict[str, object]:
    knm = [[0.0, 0.25], [0.25, 0.0]]
    omega = [1.0, -0.5]
    payload: dict[str, object] = {
        "schema": "knm.scpn-upde.v1",
        "producer": "scpn-quantum-control",
        "consumer": "scpn-phase-orchestrator",
        "scope_envelope": "computational-agreement",
        "claim_boundary": "Paper-27 provisional; computational agreement only.",
        "n_oscillators": 2,
        "K_nm": knm,
        "omega": omega,
        "trotter": {"time": 0.1, "steps": 1, "order": 1, "dt": 0.1},
        "compiler": {
            "kind": "qiskit-pauli-evolution",
            "num_qubits": 2,
            "depth": 1,
            "operation_counts": {"PauliEvolution": 1},
        },
        "permissions": {
            "qpu_execution_permitted": False,
            "actuation_permitted": False,
        },
        "digests": {
            "K_nm_sha256": _numeric_digest(knm, name="K_nm"),
            "omega_sha256": _numeric_digest(omega, name="omega"),
        },
    }
    payload["edge_sha256"] = _canonical_digest(payload)
    return payload


class TestConstructorValidation:
    def test_n_oscillators_zero_raises(self) -> None:
        with pytest.raises(ValueError, match="n_oscillators"):
            QuantumControlBridge(n_oscillators=0)

    @pytest.mark.parametrize("n_oscillators", [True, 1.5])
    def test_n_oscillators_must_be_positive_integer(
        self, n_oscillators: object
    ) -> None:
        with pytest.raises(ValueError, match="n_oscillators"):
            _call(QuantumControlBridge, n_oscillators=n_oscillators)

    @pytest.mark.parametrize("trotter_order", [True, 0, 1.5])
    def test_trotter_order_must_be_positive_integer(
        self, trotter_order: object
    ) -> None:
        with pytest.raises(ValueError, match="trotter_order must be an integer >= 1"):
            _call(QuantumControlBridge, n_oscillators=2, trotter_order=trotter_order)


class TestQuantumControlBridge:
    def test_import_artifact_empty_layer_group(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=4)
        artifact = {
            "phases": [0.1, 0.2, 0.3, 0.4],
            "fidelity": 0.7,
            "layer_assignments": [[0, 1, 2, 3], []],
        }
        state = bridge.import_artifact(artifact)
        assert len(state.layers) == 2
        assert pytest.approx(0.0) == state.layers[1].R

    @pytest.mark.parametrize(
        ("artifact", "field"),
        [
            ({"phases": [0.0, np.nan], "fidelity": 0.7}, "phases"),
            ({"phases": [[0.0, 0.1]], "fidelity": 0.7}, "phases"),
            ({"phases": [0.0], "fidelity": 0.7}, "phases"),
            ({"phases": [0.0, 0.1], "fidelity": np.inf}, "fidelity"),
            (
                {
                    "phases": [0.0, 0.1],
                    "fidelity": 0.7,
                    "layer_assignments": [[0, 2]],
                },
                "layer_assignments",
            ),
            (
                {
                    "phases": [0.0, 0.1],
                    "fidelity": 0.7,
                    "layer_assignments": [[True]],
                },
                "layer_assignments",
            ),
            (
                {
                    "phases": [0.0, 0.1],
                    "fidelity": 0.7,
                    "layer_assignments": [[0], [0]],
                },
                "layer_assignments",
            ),
        ],
    )
    def test_import_artifact_rejects_invalid_payload(
        self, artifact: dict[str, Any], field: str
    ) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        with pytest.raises(ValueError, match=field):
            bridge.import_artifact(artifact)

    def test_import_export_roundtrip(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=8)
        phases = np.linspace(0, TWO_PI, 8, endpoint=False)
        artifact = {
            "phases": phases.tolist(),
            "fidelity": 0.95,
            "regime": "NOMINAL",
            "layer_assignments": [[0, 1, 2, 3], [4, 5, 6, 7]],
        }
        state = bridge.import_artifact(artifact)
        assert len(state.layers) == 2
        assert state.stability_proxy == pytest.approx(0.95)
        assert state.regime_id == "NOMINAL"

        exported = bridge.export_artifact(state)
        assert exported["fidelity"] == pytest.approx(0.95)
        assert exported["regime"] == "NOMINAL"
        assert len(exported["layers"]) == 2

    def test_import_default_layer_split(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=4)
        artifact = {"phases": [0.0, 0.1, 0.2, 0.3], "fidelity": 0.8}
        state = bridge.import_artifact(artifact)
        assert len(state.layers) == 2
        assert 0.0 <= state.layers[0].R <= 1.0
        assert 0.0 <= state.layers[1].R <= 1.0

    def test_import_knm(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=4)
        knm = np.eye(4) * 0.5
        np.fill_diagonal(knm, 0.0)
        coupling = bridge.import_knm(knm)
        assert coupling.active_template == "quantum_import"
        assert coupling.knm.shape == (4, 4)
        assert coupling.alpha.shape == (4, 4)

    def test_import_knm_rejects_non_square(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=4)
        with pytest.raises(ValueError, match="square"):
            bridge.import_knm(np.zeros((3, 4)))

    def test_import_knm_rejects_size_mismatch_and_nonfinite_values(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=4)
        with pytest.raises(ValueError, match="n_oscillators"):
            bridge.import_knm(np.zeros((3, 3)))
        with pytest.raises(ValueError, match="finite"):
            bridge.import_knm(np.array([[0.0, np.nan], [0.0, 0.0]]))

    def test_import_knm_copies_input_matrix(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        knm = np.array([[0.0, 0.5], [0.5, 0.0]])
        coupling = bridge.import_knm(knm)
        knm[0, 1] = 99.0

        assert coupling.knm[0, 1] == 0.5

    def test_phases_wrapped_to_two_pi(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=4)
        artifact = {"phases": [7.0, -1.0, 0.0, 3.0], "fidelity": 0.5}
        state = bridge.import_artifact(artifact)
        for ls in state.layers:
            assert 0.0 <= ls.psi < TWO_PI

    def test_import_knm_square(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=4)
        knm = np.diag([0.0, 0.0, 0.0, 0.0]) + 0.1
        np.fill_diagonal(knm, 0.0)
        cs = bridge.import_knm(knm)
        assert cs.knm.shape == (4, 4)
        assert cs.active_template == "quantum_import"

    def test_import_knm_non_square_error(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=4)
        with pytest.raises(ValueError, match="square"):
            bridge.import_knm(np.ones((3, 4)))

    def test_quantum_compiler_manifest_emits_qasm_with_parity_evidence(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=2, trotter_order=2)
        knm = np.array([[0.0, 0.25], [0.5, 0.0]])
        omegas = np.array([1.0, -0.5])

        manifest = bridge.build_quantum_compiler_manifest(knm, omegas, dt=0.125)
        repeated = bridge.build_quantum_compiler_manifest(knm, omegas, dt=0.125)

        assert manifest == repeated
        assert manifest["manifest_kind"] == "quantum_compiler_manifest"
        assert manifest["schema_version"] == 2
        # Order 2 is asked; one first-order step is emitted: an inspection only.
        assert manifest["status"] == "single_step_inspection"
        assert manifest["requested_evolution"] == {
            "trotter_order": 2,
            "steps": 1,
            "time": 0.125,
        }
        assert manifest["emitted_evolution"] == {
            "trotter_order": 1,
            "steps": 1,
            "time": 0.125,
        }
        assert manifest["emitted_trotter_order"] == 1
        assert "H = -sum_{i<j} K_sym[i,j]" in str(manifest["hamiltonian_convention"])
        assert manifest["target_backends"] == ["qiskit_openqasm3", "pennylane_qasm"]
        assert manifest["n_qubits"] == 2
        assert manifest["trotter_order"] == 2
        assert manifest["qpu_execution_permitted"] is False
        assert manifest["actuation_permitted"] is False
        assert len(manifest["qasm_sha256"]) == 64
        assert "OPENQASM 3.0;" in manifest["openqasm"]
        assert "qubit[2] q;" in manifest["openqasm"]
        assert "rz(-0.25) q[0];" in manifest["openqasm"]
        assert "rz(0.125) q[1];" in manifest["openqasm"]
        assert "rz(-0.09375) q[1];" in manifest["openqasm"]
        assert "rxx" not in manifest["openqasm"]
        assert "ryy" not in manifest["openqasm"]
        parity = manifest["co_simulation_parity"]
        assert isinstance(parity, dict)
        assert parity["engine"] == "emitted_program_operator_check"
        assert parity["coefficient_engine"] == "deterministic_xy_term_reconstruction"
        assert parity["max_abs_frequency_error"] == 0.0
        assert parity["max_abs_coupling_error"] == 0.0
        assert parity["term_count"] == 3
        assert parity["qasm_parse_ok"] is True
        assert parity["gate_skeleton_matches"] is True
        assert parity["max_abs_angle_error"] == 0.0
        assert parity["operator_simulated"] is True
        assert parity["operator_error"] <= 1e-9
        assert parity["operator_parity_passed"] is True
        conformance = manifest["openqasm_conformance"]
        assert conformance["conformant"] is True
        assert conformance["qasm_version"] == "3.0"
        assert conformance["qubit_registers"] == [{"name": "q", "size": 2}]
        assert conformance["stdgates_used"] == ["cx", "h", "rz", "s", "sdg"]
        assert conformance["extension_gates_used"] == []
        assert conformance["uses_non_stdgates_extensions"] is False
        assert conformance["issues"] == []
        assert conformance["gate_call_count"] == 2 + 7 + 11
        assert manifest["operator_commands"] == [
            "review quantum_compiler_manifest.json",
            "run Qiskit or PennyLane simulator parity before QPU handoff",
        ]

    def test_quantum_compiler_manifest_rejects_invalid_inputs(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)

        with pytest.raises(ValueError, match="knm shape"):
            bridge.build_quantum_compiler_manifest(
                np.zeros((3, 3)),
                np.ones(2),
                dt=0.1,
            )
        with pytest.raises(ValueError, match="finite"):
            bridge.build_quantum_compiler_manifest(
                np.array([[0.0, np.nan], [0.0, 0.0]]),
                np.ones(2),
                dt=0.1,
            )
        with pytest.raises(ValueError, match="dt must be finite and positive"):
            bridge.build_quantum_compiler_manifest(
                np.zeros((2, 2)),
                np.ones(2),
                dt=0.0,
            )

    def test_quantum_compiler_manifest_rejects_omega_shape_and_nonfinite_values(
        self,
    ) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)

        with pytest.raises(ValueError, match="omegas shape"):
            bridge.build_quantum_compiler_manifest(
                np.zeros((2, 2)),
                np.ones(3),
                dt=0.1,
            )
        with pytest.raises(ValueError, match="omegas must contain finite values"):
            bridge.build_quantum_compiler_manifest(
                np.zeros((2, 2)),
                np.array([1.0, np.inf]),
                dt=0.1,
            )

    def test_quantum_compiler_manifest_does_not_mutate_numeric_inputs(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        knm = np.array([[0.0, 0.25], [0.5, 0.0]])
        omegas = np.array([1.0, -0.5])
        expected_knm = knm.copy()
        expected_omegas = omegas.copy()

        manifest = bridge.build_quantum_compiler_manifest(knm, omegas, dt=0.125)

        np.testing.assert_allclose(knm, expected_knm)
        np.testing.assert_allclose(omegas, expected_omegas)
        assert manifest["qpu_execution_permitted"] is False
        assert manifest["actuation_permitted"] is False

    def test_build_hamiltonian_rejects_invalid_inputs_before_backend_import(
        self,
    ) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        with pytest.raises(ValueError, match="knm shape"):
            bridge.build_hamiltonian(np.zeros((3, 3)), np.ones(2))

    @pytest.mark.parametrize(
        ("kwargs", "field"),
        [
            ({"t_max": 0.0, "dt": 0.1, "trotter_per_step": 1}, "t_max"),
            ({"t_max": 1.0, "dt": 0.0, "trotter_per_step": 1}, "dt"),
            ({"t_max": 1.0, "dt": 0.1, "trotter_per_step": 0}, "trotter_per_step"),
            ({"t_max": 1.0, "dt": 0.1, "trotter_per_step": True}, "trotter_per_step"),
        ],
    )
    def test_solve_q_upde_rejects_invalid_runtime_config_before_backend_import(
        self,
        kwargs: dict[str, object],
        field: str,
    ) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        with pytest.raises(ValueError, match=field):
            _call(bridge.solve_q_upde, np.zeros((2, 2)), np.ones(2), **kwargs)

    def test_quantum_compiler_manifest_omits_zero_and_cancelling_couplings(
        self,
    ) -> None:
        bridge = QuantumControlBridge(n_oscillators=3)
        knm = np.array(
            [
                [0.0, 0.0, 0.2],
                [0.0, 0.0, 0.3],
                [-0.2, 0.5, 0.0],
            ],
            dtype=np.float64,
        )

        manifest = bridge.build_quantum_compiler_manifest(knm, np.zeros(3), dt=0.25)

        assert manifest["coupling_terms"] == [
            {
                "source": 1,
                "target": 2,
                "forward_coupling": 0.3,
                "reverse_coupling": 0.5,
                "symmetric_coupling": 0.4,
                "xx_angle": pytest.approx(-0.2),
                "yy_angle": pytest.approx(-0.2),
            }
        ]
        assert "q[0], q[1]" not in manifest["openqasm"]
        assert "q[0], q[2]" not in manifest["openqasm"]
        assert "cx q[1], q[2];" in manifest["openqasm"]
        assert "rz(-0.2) q[2];" in manifest["openqasm"]

    def test_compiler_term_validation_rejects_nonnumeric_qasm_angle(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=1)

        with pytest.raises(ValueError, match="QASM angle must be numeric"):
            bridge._render_openqasm([{"angle": object(), "qubit": 0}], [])

    def test_compiler_parity_rejects_noninteger_frequency_qubit(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)

        with pytest.raises(ValueError, match="qubit must be an integer"):
            bridge._quantum_compiler_parity(
                np.zeros(2),
                [{"qubit": True, "omega": 0.0}],
                np.zeros((2, 2)),
                [],
            )

    def test_compiler_parity_rejects_nonnumeric_coupling_field(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)

        with pytest.raises(ValueError, match="symmetric_coupling must be numeric"):
            bridge._quantum_compiler_parity(
                np.zeros(2),
                [{"qubit": 0, "omega": 0.0}, {"qubit": 1, "omega": 0.0}],
                np.zeros((2, 2)),
                [{"source": 0, "target": 1, "symmetric_coupling": False}],
            )

    def test_manifest_reports_failed_parity_when_terms_are_mutated(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        knm = np.array([[0.0, 0.4], [0.2, 0.0]])
        omegas = np.array([1.0, -0.5])

        def tampered_coupling_terms(*, dt: float) -> list[dict[str, object]]:
            return [
                {
                    "source": 0,
                    "target": 1,
                    "forward_coupling": 0.0,
                    "reverse_coupling": 0.0,
                    "symmetric_coupling": 0.0,
                    "xx_angle": 0.4 * dt,
                    "yy_angle": 0.4 * dt,
                }
            ]

        monkeypatch.setattr(
            bridge,
            "_quantum_coupling_terms",
            lambda knm, dt: tampered_coupling_terms(dt=dt),
        )

        manifest = bridge.build_quantum_compiler_manifest(
            knm,
            omegas,
            dt=0.1,
        )

        assert manifest["status"] == "co_simulation_parity_failed"
        assert manifest["co_simulation_parity"]["max_abs_coupling_error"] > 0.0
        assert manifest["co_simulation_parity"]["term_count"] == 3

    def test_qpu_target_readiness_passes_only_when_preconditions_met(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        manifest = bridge.build_quantum_compiler_manifest(
            np.array([[0.0, 0.4], [0.0, 0.0]]),
            np.array([1.0, -0.5]),
            dt=0.1,
        )

        ready = bridge.audit_qpu_target_readiness(
            manifest,
            target_backend="qiskit_openqasm3",
            provider="local",
            credentials_configured=True,
            operator_approved=True,
        )

        assert ready["status"] == "ready_not_executed"
        assert ready["blocked_reasons"] == []
        assert ready["qpu_execution_permitted"] is False
        assert ready["actuation_permitted"] is False
        assert ready["operator_approved"] is True
        assert ready["credentials_configured"] is True
        assert len(ready["readiness_sha256"]) == 64

    def test_audit_qpu_target_readiness_reports_blocking_reasons(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        manifest = bridge.build_quantum_compiler_manifest(
            np.array([[0.0, 0.4], [0.0, 0.0]]),
            np.array([1.0, -0.5]),
            dt=0.1,
        )

        manifest["status"] = "co_simulation_parity_failed"

        with pytest.raises(ValueError, match="does not hash to its manifest_sha256"):
            bridge.audit_qpu_target_readiness(
                manifest,
                target_backend="qiskit_openqasm3",
                provider="local",
            )
        manifest = bridge.build_quantum_compiler_manifest(
            np.array([[0.0, 0.4], [0.0, 0.0]]),
            np.array([1.0, -0.5]),
            dt=0.1,
            requested_steps=4,
        )
        assert manifest["status"] == "single_step_inspection"

        blocked = bridge.audit_qpu_target_readiness(
            manifest,
            target_backend="qiskit_openqasm3",
            provider="local",
            credentials_configured=False,
            operator_approved=False,
        )

        assert blocked["status"] == "blocked"
        assert set(blocked["blocked_reasons"]) == {
            "co_simulation_parity_not_passed",
            "credentials_not_configured",
            "operator_approval_missing",
        }

    def test_audit_qpu_target_readiness_rejects_manifest_validation_errors(
        self,
    ) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        manifest = {
            "manifest_kind": "quantum_compiler_manifest",
            "status": "co_simulation_parity_passed",
            "target_backends": "qiskit_openqasm3",
            "qpu_execution_permitted": False,
            "actuation_permitted": False,
            "manifest_sha256": "a" * 64,
        }

        with pytest.raises(ValueError, match="target_backends must be a list"):
            bridge.audit_qpu_target_readiness(
                manifest,
                target_backend="qiskit_openqasm3",
                provider="local",
            )

        with pytest.raises(ValueError, match="target_backend"):
            bridge.audit_qpu_target_readiness(
                {
                    "manifest_kind": "quantum_compiler_manifest",
                    "status": "co_simulation_parity_passed",
                    "target_backends": ["qiskit_openqasm3"],
                    "qpu_execution_permitted": False,
                    "actuation_permitted": False,
                    "manifest_sha256": "a" * 64,
                },
                target_backend="missing_backend",
                provider="local",
                credentials_configured=True,
                operator_approved=True,
            )

    def test_import_scpn_upde_edge_accepts_computational_agreement_payload(
        self,
    ) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        payload = _scpn_upde_edge_payload()

        record = bridge.import_scpn_upde_edge(payload)

        assert record["schema"] == "spo.quantum-control.scpn-upde-import.v1"
        assert record["status"] == "accepted_computational_agreement"
        assert record["accepted_schema"] == "knm.scpn-upde.v1"
        assert record["scope_envelope"] == "computational-agreement"
        assert record["edge_sha256"] == payload["edge_sha256"]
        assert record["qpu_execution_permitted"] is False
        assert record["actuation_permitted"] is False
        assert isinstance(record["import_sha256"], str)
        assert len(record["import_sha256"]) == 64
        coupling = record["coupling_state"]
        assert isinstance(coupling, CouplingState)
        assert coupling.active_template == "quantum_import"
        np.testing.assert_allclose(coupling.knm, np.array(payload["K_nm"]))
        manifest = record["compiler_manifest"]
        assert isinstance(manifest, dict)
        assert manifest["manifest_kind"] == "quantum_compiler_manifest"
        assert manifest["status"] == "co_simulation_parity_passed"
        assert manifest["qpu_execution_permitted"] is False
        assert manifest["actuation_permitted"] is False

    def test_import_scpn_upde_edge_rejects_broader_scope(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        payload = _scpn_upde_edge_payload()
        payload["scope_envelope"] = "physical-validation"

        with pytest.raises(ValueError, match="scope_envelope"):
            bridge.import_scpn_upde_edge(payload)

    def test_import_scpn_upde_edge_rejects_execution_permission(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        payload = _scpn_upde_edge_payload()
        permissions = payload["permissions"]
        assert isinstance(permissions, dict)
        permissions["actuation_permitted"] = True

        with pytest.raises(ValueError, match="actuation_permitted"):
            bridge.import_scpn_upde_edge(payload)

    def test_import_scpn_upde_edge_rejects_tampered_knm_digest(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        payload = _scpn_upde_edge_payload()
        knm_rows = payload["K_nm"]
        assert isinstance(knm_rows, list)
        knm_rows[0][1] += 0.01

        with pytest.raises(ValueError, match="K_nm_sha256"):
            bridge.import_scpn_upde_edge(payload)

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("K_nm", [[0.0, 0.25, 0.1], [0.25, 0.0, 0.1]], "K_nm shape must match"),
            ("omega", [1.0, -0.5, 0.2], "omega shape must match"),
        ],
    )
    def test_import_scpn_upde_edge_rejects_misshaped_arrays(
        self, field: str, value: object, match: str
    ) -> None:
        """Coupling and frequency arrays must match the declared oscillators."""
        payload = _scpn_upde_edge_payload()
        payload[field] = value
        with pytest.raises(ValueError, match=match):
            QuantumControlBridge(n_oscillators=2).import_scpn_upde_edge(payload)

    def test_import_scpn_upde_edge_rejects_tampered_omega_digest(self) -> None:
        """A changed frequency vector cannot reuse its old digest."""
        payload = _scpn_upde_edge_payload()
        payload["omega"] = [1.0, -0.25]
        with pytest.raises(ValueError, match="omega_sha256 does not match omega"):
            QuantumControlBridge(n_oscillators=2).import_scpn_upde_edge(payload)

    def test_import_scpn_upde_edge_rejects_a_stale_edge_digest(self) -> None:
        """Any payload change after signing breaks the edge digest."""
        payload = _scpn_upde_edge_payload()
        payload["claim_boundary"] = "Paper-27 provisional; widened after signing."
        with pytest.raises(ValueError, match="edge_sha256 does not match payload"):
            QuantumControlBridge(n_oscillators=2).import_scpn_upde_edge(payload)

    def test_import_scpn_upde_edge_rejects_bridge_size_mismatch(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=3)

        with pytest.raises(ValueError, match="n_oscillators"):
            bridge.import_scpn_upde_edge(_scpn_upde_edge_payload())


class TestExportArtifactValidation:
    def test_rejects_non_upde_state(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        with pytest.raises(ValueError, match="state must be a UPDEState"):
            _call(bridge.export_artifact, {"layers": []})

    def test_rejects_non_list_layers(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=1)
        state = _call(
            UPDEState,
            layers=(LayerState(R=1.0, psi=0.0),),
            cross_layer_alignment=np.eye(1, dtype=np.float64),
            stability_proxy=0.2,
            regime_id="SINGLET",
        )
        with pytest.raises(ValueError, match="UPDEState.layers must be a list"):
            bridge.export_artifact(state)

    def test_rejects_non_layer_state_entry(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=1)
        state = _call(
            UPDEState,
            layers=[{"R": 0.5, "psi": 0.0}],
            cross_layer_alignment=np.eye(1, dtype=np.float64),
            stability_proxy=0.2,
            regime_id="SINGLET",
        )
        expected_error = "UPDEState.layers[0] must be a LayerState"
        with pytest.raises(ValueError, match=re.escape(expected_error)):
            bridge.export_artifact(state)

    def test_rejects_non_square_cross_layer_alignment(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=1)
        state = UPDEState(
            layers=[LayerState(R=0.5, psi=0.0)],
            cross_layer_alignment=np.array([1.0]),
            stability_proxy=0.2,
            regime_id="SINGLET",
        )
        with pytest.raises(
            ValueError, match="cross_layer_alignment must be a square matrix"
        ):
            bridge.export_artifact(state)

    def test_rejects_cross_layer_alignment_shape_mismatch(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        state = UPDEState(
            layers=[LayerState(R=0.5, psi=0.0), LayerState(R=0.6, psi=1.0)],
            cross_layer_alignment=np.eye(1, dtype=np.float64),
            stability_proxy=0.2,
            regime_id="BILAYER",
        )
        with pytest.raises(
            ValueError,
            match="cross_layer_alignment shape must match number of layers",
        ):
            bridge.export_artifact(state)

    def test_rejects_out_of_range_stability_proxy_as_exported_fidelity(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=1)
        state = UPDEState(
            layers=[LayerState(R=0.5, psi=0.0)],
            cross_layer_alignment=np.eye(1, dtype=np.float64),
            stability_proxy=1.5,
            regime_id="SINGLET",
        )

        with pytest.raises(ValueError, match="state.stability_proxy"):
            bridge.export_artifact(state)

    def test_live_phase_export_validates_state_before_optional_backend_import(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        state = UPDEState(
            layers=[LayerState(R=0.5, psi=0.0), LayerState(R=0.6, psi=1.0)],
            cross_layer_alignment=np.eye(1, dtype=np.float64),
            stability_proxy=0.2,
            regime_id="BILAYER",
        )
        real_import = builtins.__import__

        def guarded_import(name: str, *args: Any, **kwargs: Any) -> ModuleType:
            if name.startswith("scpn_quantum_control"):
                raise AssertionError("optional backend import attempted")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", guarded_import)

        with pytest.raises(ValueError, match="cross_layer_alignment shape"):
            bridge.orchestrator_to_quantum(state)

    def test_live_phase_import_validates_quantum_theta_before_optional_backend_import(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        real_import = builtins.__import__

        def guarded_import(name: str, *args: Any, **kwargs: Any) -> ModuleType:
            if name.startswith("scpn_quantum_control"):
                raise AssertionError("optional backend import attempted")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", guarded_import)

        with pytest.raises(ValueError, match="quantum_theta must contain finite"):
            bridge.quantum_to_orchestrator(np.array([0.0, np.nan]))

        with pytest.raises(ValueError, match="quantum_theta shape"):
            bridge.quantum_to_orchestrator(np.array([0.0, 1.0, 2.0]))


class TestOptionalQuantumControlBackend:
    def test_build_hamiltonian_delegates_to_optional_backend(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = ModuleType("scpn_quantum_control")
        bridge_pkg = ModuleType("scpn_quantum_control.bridge")
        hamiltonian_mod = ModuleType("scpn_quantum_control.bridge.knm_hamiltonian")
        attrs: Any = hamiltonian_mod
        calls: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []

        def knm_to_hamiltonian(
            knm: NDArray[np.float64], omegas: NDArray[np.float64]
        ) -> dict[str, object]:
            calls.append((knm.copy(), omegas.copy()))
            return {"hamiltonian": "xy", "n": len(omegas)}

        attrs.knm_to_hamiltonian = knm_to_hamiltonian
        monkeypatch.setitem(sys.modules, "scpn_quantum_control", root)
        monkeypatch.setitem(sys.modules, "scpn_quantum_control.bridge", bridge_pkg)
        monkeypatch.setitem(
            sys.modules,
            "scpn_quantum_control.bridge.knm_hamiltonian",
            hamiltonian_mod,
        )
        bridge = QuantumControlBridge(n_oscillators=2)
        knm = np.array([[0.0, 0.4], [0.4, 0.0]])
        omegas = np.array([1.0, -1.0])

        hamiltonian = bridge.build_hamiltonian(knm, omegas)

        assert hamiltonian == {"hamiltonian": "xy", "n": 2}
        assert len(calls) == 1
        np.testing.assert_allclose(calls[0][0], knm)
        np.testing.assert_allclose(calls[0][1], omegas)

    def test_solve_q_upde_passes_physical_payload_to_optional_solver(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = ModuleType("scpn_quantum_control")
        phase_pkg = ModuleType("scpn_quantum_control.phase")
        solver_mod = ModuleType("scpn_quantum_control.phase.xy_kuramoto")
        attrs: Any = solver_mod
        calls: dict[str, dict[str, Any]] = {}

        class QuantumKuramotoSolver:
            def __init__(
                self,
                *,
                n_oscillators: int,
                K_coupling: NDArray[np.float64],
                omega_natural: NDArray[np.float64],
                trotter_order: int,
            ) -> None:
                calls["init"] = {
                    "n_oscillators": n_oscillators,
                    "K_coupling": K_coupling.copy(),
                    "omega_natural": omega_natural.copy(),
                    "trotter_order": trotter_order,
                }

            def run(
                self, *, t_max: float, dt: float, trotter_per_step: int
            ) -> dict[str, object]:
                calls["run"] = {
                    "t_max": t_max,
                    "dt": dt,
                    "trotter_per_step": trotter_per_step,
                }
                return {"phases": [0.0, 0.5], "fidelity": 0.99}

        attrs.QuantumKuramotoSolver = QuantumKuramotoSolver
        monkeypatch.setitem(sys.modules, "scpn_quantum_control", root)
        monkeypatch.setitem(sys.modules, "scpn_quantum_control.phase", phase_pkg)
        monkeypatch.setitem(
            sys.modules,
            "scpn_quantum_control.phase.xy_kuramoto",
            solver_mod,
        )
        bridge = QuantumControlBridge(n_oscillators=2, trotter_order=3)
        knm = np.array([[0.0, 0.25], [0.25, 0.0]])
        omegas = np.array([0.5, -0.25])

        result = bridge.solve_q_upde(
            knm,
            omegas,
            t_max=2.0,
            dt=0.2,
            trotter_per_step=7,
        )

        assert result == {"phases": [0.0, 0.5], "fidelity": 0.99}
        assert calls["init"]["n_oscillators"] == 2
        assert calls["init"]["trotter_order"] == 3
        np.testing.assert_allclose(calls["init"]["K_coupling"], knm)
        np.testing.assert_allclose(calls["init"]["omega_natural"], omegas)
        assert calls["run"] == {"t_max": 2.0, "dt": 0.2, "trotter_per_step": 7}

    def test_phase_payload_converters_delegate_to_optional_backend(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = ModuleType("scpn_quantum_control")
        attrs: Any = root
        calls: dict[str, Any] = {}

        def orchestrator_to_quantum_phases(
            layer_phases: dict[str, float],
        ) -> NDArray[np.float64]:
            calls["to_quantum"] = dict(layer_phases)
            return np.array([layer_phases["first"], layer_phases["second"]])

        def quantum_to_orchestrator_phases(
            theta: NDArray[np.float64],
        ) -> dict[str, float]:
            calls["to_orchestrator"] = theta.copy()
            return {"first": float(theta[0]), "second": float(theta[1])}

        attrs.orchestrator_to_quantum_phases = orchestrator_to_quantum_phases
        attrs.quantum_to_orchestrator_phases = quantum_to_orchestrator_phases
        monkeypatch.setitem(sys.modules, "scpn_quantum_control", root)
        bridge = QuantumControlBridge(n_oscillators=2)
        state = bridge.import_artifact(
            {
                "phases": [0.25, 1.25],
                "fidelity": 0.8,
                "layer_assignments": [[0], [1]],
            }
        )

        quantum_theta = bridge.orchestrator_to_quantum(
            state, binding={"first": 0, "second": 1}
        )
        roundtrip = bridge.quantum_to_orchestrator(quantum_theta)

        assert calls["to_quantum"] == {
            "first": pytest.approx(0.25),
            "second": pytest.approx(1.25),
        }
        np.testing.assert_allclose(calls["to_orchestrator"], quantum_theta)
        np.testing.assert_allclose(quantum_theta, [0.25, 1.25])
        assert roundtrip == {"first": 0.25, "second": 1.25}

    def test_phase_converters_require_optional_quantum_backend(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = ModuleType("scpn_quantum_control")
        monkeypatch.setitem(sys.modules, "scpn_quantum_control", root)
        bridge = QuantumControlBridge(n_oscillators=2)
        state = bridge.import_artifact({"phases": [0.25, 1.25], "fidelity": 0.5})

        with pytest.raises(ImportError, match="orchestrator_to_quantum_phases"):
            bridge.orchestrator_to_quantum(state, binding={"first": 0})

        with pytest.raises(ImportError, match="quantum_to_orchestrator_phases"):
            bridge.quantum_to_orchestrator(np.array([0.25, 1.25]))


class TestQuantumDomainpack:
    def test_binding_spec_loads(self) -> None:
        from pathlib import Path

        from scpn_phase_orchestrator.binding.loader import load_binding_spec

        _root = Path(__file__).parent.parent
        spec_path = _root / "domainpacks" / "quantum_simulation" / "binding_spec.yaml"
        spec = load_binding_spec(spec_path)
        assert spec.name == "quantum_simulation"
        assert len(spec.layers) == 2
        n_osc = sum(len(ly.oscillator_ids) for ly in spec.layers)
        assert n_osc == 8

    def test_binding_spec_validates(self) -> None:
        from pathlib import Path

        from scpn_phase_orchestrator.binding import validate_binding_spec
        from scpn_phase_orchestrator.binding.loader import load_binding_spec

        _root = Path(__file__).parent.parent
        spec_path = _root / "domainpacks" / "quantum_simulation" / "binding_spec.yaml"
        spec = load_binding_spec(spec_path)
        errors = validate_binding_spec(spec)
        assert errors == [], f"Validation errors: {errors}"


class TestQuantumBridgePipelineWiring:
    """Pipeline: QuantumControlBridge → K_nm → engine → R."""

    def test_quantum_imported_knm_drives_engine(self) -> None:
        """import_knm → CouplingState → engine → R∈[0,1]."""
        from scpn_phase_orchestrator.upde.engine import UPDEEngine
        from scpn_phase_orchestrator.upde.order_params import (
            compute_order_parameter,
        )

        n = 4
        bridge = QuantumControlBridge(n_oscillators=n)
        knm = np.ones((n, n)) * 0.5
        np.fill_diagonal(knm, 0.0)
        cs = bridge.import_knm(knm)

        eng = UPDEEngine(n, dt=0.01)
        rng = np.random.default_rng(0)
        phases = rng.uniform(0, 2 * np.pi, n)
        omegas = np.ones(n)
        for _ in range(100):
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


# Salvaged module-specific behavioural contracts from deleted mixed tests.
class TestQuantumControlBridgeImportExportContracts:
    def test_import_export_roundtrip(self) -> None:
        bridge = QuantumControlBridge(4)
        artifact = {"phases": [0.1, 0.2, 0.3, 0.4], "fidelity": 0.9}
        state = bridge.import_artifact(artifact)
        exported = bridge.export_artifact(state)
        assert exported["fidelity"] == state.stability_proxy

    def test_import_knm_non_square_error(self) -> None:
        bridge = QuantumControlBridge(4)
        with pytest.raises(ValueError, match="square"):
            bridge.import_knm(np.ones((3, 4)))


# ──────────────────────────────────────────────────────────────────────
# audit/logger.py: phases without omegas raises ValueError
# ──────────────────────────────────────────────────────────────────────


def test_require_positive_real_rejects_boolean() -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        _BRIDGE_MODULE._require_positive_real(True, name="dt")


def test_require_finite_real_rejects_boolean_and_non_finite() -> None:
    with pytest.raises(ValueError, match="must be finite"):
        _BRIDGE_MODULE._require_finite_real(True, name="R")
    with pytest.raises(ValueError, match="must be finite"):
        _BRIDGE_MODULE._require_finite_real(float("inf"), name="R")


def test_finite_array_rejects_non_numeric_values() -> None:
    with pytest.raises(ValueError, match="must be numeric"):
        _BRIDGE_MODULE._finite_array(np.array(["a", "b"], dtype=object), name="knm")


def test_require_sha256_rejects_non_digest() -> None:
    with pytest.raises(ValueError, match="lowercase SHA-256 hex digest"):
        _BRIDGE_MODULE._require_sha256("not-a-digest", name="edge_sha256")


def test_validate_layer_assignments_rejects_non_list_group() -> None:
    with pytest.raises(ValueError, match="must contain list groups"):
        _BRIDGE_MODULE._validate_layer_assignments([5], n_phases=1)


def test_validate_upde_state_rejects_non_square_alignment() -> None:
    state = UPDEState(
        layers=[LayerState(R=0.5, psi=0.1), LayerState(R=0.6, psi=0.2)],
        cross_layer_alignment=np.zeros((2, 3), dtype=np.float64),
        stability_proxy=0.0,
        regime_id="probe",
    )
    with pytest.raises(ValueError, match="must be a square matrix"):
        _BRIDGE_MODULE._validate_upde_state(state)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("schema", "wrong", "edge schema must be"),
        ("producer", "wrong", "edge producer must be"),
        ("consumer", "wrong", "edge consumer must be"),
    ],
)
def test_validate_scpn_upde_edge_rejects_bad_headers(
    field: str, value: str, match: str
) -> None:
    bridge = QuantumControlBridge(n_oscillators=2)
    edge = _scpn_upde_edge_payload()
    edge[field] = value
    with pytest.raises(ValueError, match=match):
        bridge._validate_scpn_upde_edge(edge)


def test_validate_scpn_upde_edge_rejects_permitted_qpu_execution() -> None:
    bridge = QuantumControlBridge(n_oscillators=2)
    edge = _scpn_upde_edge_payload()
    edge["permissions"] = {
        "qpu_execution_permitted": True,
        "actuation_permitted": False,
    }
    with pytest.raises(ValueError, match="qpu_execution_permitted must be false"):
        bridge._validate_scpn_upde_edge(edge)


class TestScpnUpdeImportV2AndReadinessRederivation:
    """The v2 import record, and readiness re-derived from the manifest itself."""

    def test_v1_record_stays_as_released(self) -> None:
        record = QuantumControlBridge(n_oscillators=2).import_scpn_upde_edge(
            _scpn_upde_edge_payload()
        )
        assert record["schema"] == "spo.quantum-control.scpn-upde-import.v1"
        assert record["status"] == "accepted_computational_agreement"
        assert "compiler_status" not in record

    def test_v2_record_states_what_was_established_and_reads_back(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        record = bridge.import_scpn_upde_edge_v2(_scpn_upde_edge_payload())
        manifest = record["compiler_manifest"]
        assert isinstance(manifest, dict)
        assert record["schema"] == "spo.quantum-control.scpn-upde-import.v2"
        assert record["status"] == "input_admitted"
        assert record["compiler_status"] == manifest["status"]
        assert record["compiler_manifest_sha256"] == manifest["manifest_sha256"]
        read = read_scpn_upde_import_v2(record)
        assert read["compiler_status"] == "co_simulation_parity_passed"
        assert read["import_sha256"] == record["import_sha256"]

    def test_v2_record_bound_to_another_imports_manifest_is_refused(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        record = bridge.import_scpn_upde_edge_v2(_scpn_upde_edge_payload())
        other = bridge.build_quantum_compiler_manifest(
            np.array([[0.0, 0.3], [0.3, 0.0]]), np.array([1.0, -0.5]), dt=0.1
        )
        crossed = dict(record, compiler_manifest=other)
        with pytest.raises(ValueError, match="does not re-derive from its own inputs"):
            read_scpn_upde_import_v2(crossed)
        rebound = dict(record, compiler_manifest_sha256="0" * 64)
        with pytest.raises(ValueError, match="bound to a different compiler manifest"):
            read_scpn_upde_import_v2(rebound)

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("schema", "spo.quantum-control.scpn-upde-import.v1", "not the v2 schema"),
            ("status", "accepted_computational_agreement", "must be input_admitted"),
            ("qpu_execution_permitted", True, "permissions must remain false"),
            ("actuation_permitted", True, "permissions must remain false"),
            (
                "compiler_status",
                "co_simulation_parity_passed_x",
                "compiler_status differs",
            ),
            ("edge_sha256", "0" * 64, "does not hash to its import_sha256"),
        ],
    )
    def test_v2_record_with_a_changed_field_is_refused(
        self, field: str, value: object, match: str
    ) -> None:
        record = QuantumControlBridge(n_oscillators=2).import_scpn_upde_edge_v2(
            _scpn_upde_edge_payload()
        )
        with pytest.raises(ValueError, match=match):
            read_scpn_upde_import_v2(dict(record, **{field: value}))

    def test_v2_record_with_an_edited_manifest_is_refused(self) -> None:
        record = QuantumControlBridge(n_oscillators=2).import_scpn_upde_edge_v2(
            _scpn_upde_edge_payload()
        )
        held = record["compiler_manifest"]
        assert isinstance(held, dict)
        manifest = dict(held)
        manifest["status"] = "co_simulation_parity_failed"
        with pytest.raises(ValueError, match="does not hash to its manifest_sha256"):
            read_scpn_upde_import_v2(dict(record, compiler_manifest=manifest))

    def test_readiness_refuses_a_rehashed_manifest_that_does_not_rederive(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        manifest = bridge.build_quantum_compiler_manifest(
            np.array([[0.0, 0.4], [0.4, 0.0]]),
            np.array([1.0, -0.5]),
            dt=0.1,
            requested_steps=4,
        )
        assert manifest["status"] == "single_step_inspection"
        forged = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
        forged["status"] = "co_simulation_parity_passed"
        forged["manifest_sha256"] = _canonical_digest(forged)
        with pytest.raises(
            ValueError, match="does not re-derive from its own inputs and program"
        ):
            bridge.audit_qpu_target_readiness(
                forged,
                target_backend="qiskit_openqasm3",
                provider="local",
                credentials_configured=True,
                operator_approved=True,
            )

    def test_readiness_refuses_a_manifest_missing_its_inputs(self) -> None:
        bridge = QuantumControlBridge(n_oscillators=2)
        manifest = bridge.build_quantum_compiler_manifest(
            np.array([[0.0, 0.4], [0.4, 0.0]]), np.array([1.0, -0.5]), dt=0.1
        )
        broken = {
            k: v
            for k, v in manifest.items()
            if k not in {"manifest_sha256", "frequency_terms"}
        }
        broken["manifest_sha256"] = _canonical_digest(broken)
        with pytest.raises(ValueError, match="does not re-derive from its own inputs"):
            bridge.audit_qpu_target_readiness(
                broken, target_backend="qiskit_openqasm3", provider="local"
            )
        listless = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
        listless["coupling_terms"] = "none"
        listless["manifest_sha256"] = _canonical_digest(listless)
        with pytest.raises(ValueError, match="manifest terms must be lists"):
            bridge.audit_qpu_target_readiness(
                listless, target_backend="qiskit_openqasm3", provider="local"
            )

    def test_readiness_of_a_genuine_manifest_uses_the_rederived_evidence(self) -> None:
        manifest = QuantumControlBridge(
            n_oscillators=2
        ).build_quantum_compiler_manifest(
            np.array([[0.0, 0.4], [0.35, 0.0]]), np.array([1.0, -0.5]), dt=0.1
        )
        ready = QuantumControlBridge(n_oscillators=3).audit_qpu_target_readiness(
            manifest,
            target_backend="qiskit_openqasm3",
            provider="local",
            credentials_configured=True,
            operator_approved=True,
        )
        assert ready["status"] == "ready_not_executed"
        assert ready["manifest_sha256"] == manifest["manifest_sha256"]


def _rehash_v2(record: dict[str, object]) -> dict[str, object]:
    """Recompute a v2 record's import digest over its digest body, as a forger would."""
    body = {
        key: value
        for key, value in record.items()
        if key not in {"coupling_state", "compiler_manifest", "import_sha256"}
    }
    return dict(record, import_sha256=_canonical_digest(body))


def _rehash_manifest(manifest: dict[str, object]) -> dict[str, object]:
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    return dict(body, manifest_sha256=_canonical_digest(body))


class TestScpnUpdeImportV2ForgeryRefusals:
    """Self-consistent hashes confer no authority on a v2 record."""

    def _record(self) -> dict[str, object]:
        record = QuantumControlBridge(n_oscillators=2).import_scpn_upde_edge_v2(
            _scpn_upde_edge_payload()
        )
        assert isinstance(record, dict)
        return record

    def test_a_rehashed_parity_upgrade_is_refused(self) -> None:
        payload = _scpn_upde_edge_payload()
        trotter = payload["trotter"]
        assert isinstance(trotter, dict)
        record = self._record()
        held = record["compiler_manifest"]
        assert isinstance(held, dict)
        forged = dict(held)
        forged["status"] = "single_step_inspection"
        forged = _rehash_manifest(forged)
        upgraded = _rehash_v2(
            dict(
                record,
                compiler_manifest=forged,
                compiler_manifest_sha256=forged["manifest_sha256"],
                compiler_status=forged["status"],
            )
        )
        with pytest.raises(
            ValueError, match="does not re-derive from its own inputs and program"
        ):
            read_scpn_upde_import_v2(upgraded)

    def test_a_fabricated_manifest_with_a_spoofed_envelope_is_refused(self) -> None:
        fake = _rehash_manifest(
            {
                "status": "co_simulation_parity_passed",
                "qpu_execution_permitted": True,
                "actuation_permitted": True,
            }
        )
        record = _rehash_v2(
            dict(
                self._record(),
                compiler_manifest=fake,
                compiler_manifest_sha256=fake["manifest_sha256"],
                compiler_status="co_simulation_parity_passed",
            )
        )
        with pytest.raises(ValueError, match="does not re-derive from its own inputs"):
            read_scpn_upde_import_v2(record)

    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("accepted_schema", "evil.schema.v99", "accepted_schema is not"),
            ("scope_envelope", "full-authority", "scope_envelope is not"),
            ("edge_sha256", "not-even-a-sha256", "edge_sha256"),
            ("n_oscillators", 3, "coupling_knm must have n_oscillators rows"),
        ],
    )
    def test_a_rehashed_envelope_change_is_refused(
        self, field: str, value: object, match: str
    ) -> None:
        record = _rehash_v2(dict(self._record(), **{field: value}))
        with pytest.raises(ValueError, match=match):
            read_scpn_upde_import_v2(record)

    def test_a_missing_or_extra_field_is_refused_as_a_value_error(self) -> None:
        record = self._record()
        missing = {key: value for key, value in record.items() if key != "edge_sha256"}
        with pytest.raises(ValueError, match=r"missing \['edge_sha256'\]"):
            read_scpn_upde_import_v2(missing)
        with pytest.raises(ValueError, match=r"unexpected \['authority'\]"):
            read_scpn_upde_import_v2(dict(record, authority="granted"))

    def test_a_record_without_live_objects_still_reads(self) -> None:
        record = self._record()
        stored = {
            key: value for key, value in record.items() if key != "coupling_state"
        }
        assert read_scpn_upde_import_v2(stored)["status"] == "input_admitted"

    def test_a_non_canonical_value_is_refused_as_a_value_error(self) -> None:
        record = self._record()
        held = record["compiler_manifest"]
        assert isinstance(held, dict)
        with pytest.raises(ValueError, match="is not canonical JSON"):
            read_scpn_upde_import_v2(
                dict(record, compiler_manifest=dict(held, extra=object()))
            )


class TestReadinessRebuildIsBoundedByItsData:
    def _audit(self, manifest: dict[str, object]) -> None:
        QuantumControlBridge(n_oscillators=2).audit_qpu_target_readiness(
            manifest, target_backend="qiskit_openqasm3", provider="local"
        )

    def _genuine(self) -> dict[str, object]:
        manifest = QuantumControlBridge(
            n_oscillators=2
        ).build_quantum_compiler_manifest(
            np.array([[0.0, 0.4], [0.4, 0.0]]), np.array([1.0, -0.5]), dt=0.1
        )
        assert isinstance(manifest, dict)
        return manifest

    def test_a_huge_register_with_no_data_is_refused_before_allocating(self) -> None:
        forged = _rehash_manifest(
            dict(
                self._genuine(),
                n_qubits=10_000_000,
                frequency_terms=[],
                coupling_terms=[],
            )
        )
        with pytest.raises(
            ValueError, match="frequency_terms length differs from n_qubits"
        ):
            self._audit(forged)

    def test_more_coupling_terms_than_pairs_are_refused(self) -> None:
        manifest = self._genuine()
        terms = manifest["coupling_terms"]
        assert isinstance(terms, list)
        forged = _rehash_manifest(dict(manifest, coupling_terms=terms * 2))
        with pytest.raises(ValueError, match="exceed the pairs of n_qubits"):
            self._audit(forged)

    @pytest.mark.parametrize(("source", "target"), [(1, 0), (-1, 1), (0, 2), (0, 0)])
    def test_coupling_indices_out_of_order_or_range_are_refused(
        self, source: int, target: int
    ) -> None:
        manifest = self._genuine()
        terms = manifest["coupling_terms"]
        assert isinstance(terms, list)
        term = dict(terms[0], source=source, target=target)
        forged = _rehash_manifest(dict(manifest, coupling_terms=[term]))
        with pytest.raises(ValueError, match="indices are out of order or range"):
            self._audit(forged)


class TestScpnUpdeImportV2CouplingCustody:
    """The admitted K travels as data; a live coupling object is never trusted."""

    def _record(self) -> dict[str, object]:
        record = QuantumControlBridge(n_oscillators=2).import_scpn_upde_edge_v2(
            _scpn_upde_edge_payload()
        )
        assert isinstance(record, dict)
        return record

    def test_the_reader_rehydrates_the_coupling_from_the_admitted_k(self) -> None:
        record = self._record()
        read = read_scpn_upde_import_v2(record)
        coupling = read["coupling_state"]
        assert isinstance(coupling, CouplingState)
        np.testing.assert_array_equal(
            coupling.knm, np.array(_scpn_upde_edge_payload()["K_nm"])
        )
        assert coupling.active_template == "quantum_import"

    def test_portable_bytes_carry_no_live_object_and_read_back(self) -> None:
        record = self._record()
        wire = encode_scpn_upde_import_v2(record)
        assert b"coupling_state" not in wire
        decoded = json.loads(wire)
        read = read_scpn_upde_import_v2(decoded)
        assert read["import_sha256"] == record["import_sha256"]
        held = record["coupling_state"]
        assert isinstance(held, CouplingState)
        rehydrated = read["coupling_state"]
        assert isinstance(rehydrated, CouplingState)
        np.testing.assert_array_equal(rehydrated.knm, held.knm)

    def test_a_swapped_coupling_object_is_refused(self) -> None:
        record = self._record()
        swapped = CouplingState(
            knm=np.array([[0.0, 9.0], [9.0, 0.0]]),
            alpha=np.zeros((2, 2)),
            active_template="quantum_import",
        )
        with pytest.raises(
            ValueError, match="coupling_state differs from its admitted K"
        ):
            read_scpn_upde_import_v2(dict(record, coupling_state=swapped))
        with pytest.raises(
            ValueError, match="coupling_state differs from its admitted K"
        ):
            read_scpn_upde_import_v2(dict(record, coupling_state="not a state"))

    @pytest.mark.parametrize(
        "alter",
        [
            lambda state: replace(state, knm_r=np.ones((2, 2))),
            lambda state: replace(state, alpha=np.full((2, 2), 0.5)),
            lambda state: replace(state, active_template="other"),
            lambda state: replace(state, knm=state.knm.astype(np.float32)),
        ],
        ids=["amplitude-coupling", "alpha", "template", "dtype"],
    )
    def test_a_carried_state_differing_in_any_field_is_refused(
        self, alter: Callable[[CouplingState], CouplingState]
    ) -> None:
        record = self._record()
        carried = record["coupling_state"]
        assert isinstance(carried, CouplingState)
        altered = alter(carried)
        for reader in (read_scpn_upde_import_v2, encode_scpn_upde_import_v2):
            with pytest.raises(
                ValueError, match="coupling_state differs from its admitted K"
            ):
                reader(dict(record, coupling_state=altered))

    def test_a_coupling_state_subclass_is_refused(self) -> None:
        @dataclass(frozen=True)
        class Annotated(CouplingState):
            note: str = ""

        record = self._record()
        carried = record["coupling_state"]
        assert isinstance(carried, CouplingState)
        twin = Annotated(
            knm=carried.knm.copy(),
            alpha=carried.alpha.copy(),
            active_template=carried.active_template,
            note="extra state",
        )
        with pytest.raises(
            ValueError, match="coupling_state differs from its admitted K"
        ):
            read_scpn_upde_import_v2(dict(record, coupling_state=twin))

    def test_an_identical_carried_state_is_accepted(self) -> None:
        record = self._record()
        carried = record["coupling_state"]
        assert isinstance(carried, CouplingState)
        twin = CouplingState(
            knm=carried.knm.copy(),
            alpha=carried.alpha.copy(),
            active_template=carried.active_template,
        )
        read = read_scpn_upde_import_v2(dict(record, coupling_state=twin))
        assert read["import_sha256"] == record["import_sha256"]

    def test_an_edited_admitted_k_does_not_rederive(self) -> None:
        record = _rehash_v2(dict(self._record(), coupling_knm=[[0.0, 0.3], [0.3, 0.0]]))
        with pytest.raises(
            ValueError, match="does not re-derive from its own inputs and program"
        ):
            read_scpn_upde_import_v2(record)

    @pytest.mark.parametrize(
        ("knm", "match"),
        [
            ("none", "must have n_oscillators rows"),
            ([[0.0, 0.25]], "must have n_oscillators rows"),
            ([[0.0, 0.25], [0.25]], "must be square"),
            ([[0.0, 0.25], [0.25, 0]], "entries must be floats"),
            ([[0.0, 0.25], [0.25, float("nan")]], "must be finite"),
        ],
    )
    def test_a_malformed_admitted_k_is_refused(self, knm: object, match: str) -> None:
        record = dict(self._record(), coupling_knm=knm)
        with pytest.raises(ValueError, match=match):
            read_scpn_upde_import_v2(record)

    def test_the_encoder_refuses_an_unverified_record(self) -> None:
        with pytest.raises(ValueError, match="does not hash to its import_sha256"):
            encode_scpn_upde_import_v2(dict(self._record(), edge_sha256="1" * 64))


class TestRefusalPathsOfTheReceiversAndTheParityCheck:
    """Each refusal the receivers and the operator parity check can reach."""

    def _bilayer_state(self) -> UPDEState:
        state = QuantumControlBridge(n_oscillators=2).import_artifact(
            {"phases": [0.25, 1.25], "fidelity": 0.5}
        )
        assert isinstance(state, UPDEState)
        return state

    def _stub_backend(
        self, monkeypatch: pytest.MonkeyPatch, oscillator_ids: tuple[str, ...]
    ) -> None:
        """Install a phase backend whose specification names ``oscillator_ids``."""
        root = ModuleType("scpn_quantum_control")
        attrs: Any = root

        def orchestrator_to_quantum_phases(
            layer_phases: dict[str, float],
        ) -> NDArray[np.float64]:
            return np.array([layer_phases.get(name, 0.0) for name in oscillator_ids])

        def quantum_to_orchestrator_phases(
            theta: NDArray[np.float64],
        ) -> dict[str, float]:
            return {
                name: float(value)
                for name, value in zip(oscillator_ids, theta, strict=True)
            }

        attrs.orchestrator_to_quantum_phases = orchestrator_to_quantum_phases
        attrs.quantum_to_orchestrator_phases = quantum_to_orchestrator_phases
        monkeypatch.setitem(sys.modules, "scpn_quantum_control", root)

    def test_orchestrator_to_quantum_requires_a_binding(self) -> None:
        with pytest.raises(ValueError, match="needs an explicit binding"):
            QuantumControlBridge(n_oscillators=2).orchestrator_to_quantum(
                self._bilayer_state()
            )

    @pytest.mark.parametrize(
        "layer", [True, 2, -1, "0"], ids=["bool", "past", "neg", "str"]
    )
    def test_a_binding_that_names_no_layer_is_refused(self, layer: object) -> None:
        with pytest.raises(ValueError, match="names no layer of the state"):
            QuantumControlBridge(n_oscillators=2).orchestrator_to_quantum(
                self._bilayer_state(), binding=_call(dict, first=layer)
            )

    @pytest.mark.parametrize(
        ("binding", "match"),
        [
            ({"first": 0}, r"missing \['second'\], not in the specification \[\]"),
            (
                {"first": 0, "second": 1, "third": 1},
                r"missing \[\], not in the specification \['third'\]",
            ),
        ],
        ids=["missing", "extra"],
    )
    def test_a_binding_must_cover_exactly_the_specification(
        self, monkeypatch: pytest.MonkeyPatch, binding: dict[str, int], match: str
    ) -> None:
        self._stub_backend(monkeypatch, ("first", "second"))
        with pytest.raises(ValueError, match=match):
            QuantumControlBridge(n_oscillators=2).orchestrator_to_quantum(
                self._bilayer_state(), binding=binding
            )

    def test_an_import_override_returning_no_coupling_state_is_refused(self) -> None:
        def import_without_coupling(
            self: Any, edge_payload: dict[str, object]
        ) -> dict[str, object]:
            admitted = QuantumControlBridge.import_scpn_upde_edge(self, edge_payload)
            return dict(admitted, coupling_state=None)

        # A subclass that overrides the v1 import must not slip a v2 record past
        # the CouplingState check.
        DetachedCoupling: Any = type(
            "DetachedCoupling",
            (QuantumControlBridge,),
            {"import_scpn_upde_edge": import_without_coupling},
        )
        with pytest.raises(TypeError, match="returned no CouplingState"):
            DetachedCoupling(n_oscillators=2).import_scpn_upde_edge_v2(
                _scpn_upde_edge_payload()
            )

    def test_a_manifest_of_another_register_size_is_refused_against_the_admitted_k(
        self,
    ) -> None:
        record = QuantumControlBridge(n_oscillators=2).import_scpn_upde_edge_v2(
            _scpn_upde_edge_payload()
        )
        three = QuantumControlBridge(n_oscillators=3).build_quantum_compiler_manifest(
            np.array([[0.0, 0.3, 0.1], [0.3, 0.0, 0.2], [0.1, 0.2, 0.0]]),
            np.array([1.0, -0.5, 0.25]),
            dt=0.1,
        )
        with pytest.raises(ValueError, match="admitted K does not match n_qubits"):
            read_scpn_upde_import_v2(dict(record, compiler_manifest=three))

    def _program(self) -> tuple[list[str], NDArray[np.float64], NDArray[np.float64]]:
        knm = np.array([[0.0, 0.3], [0.3, 0.0]])
        omegas = np.array([1.0, -0.5])
        manifest = QuantumControlBridge(
            n_oscillators=2
        ).build_quantum_compiler_manifest(knm, omegas, dt=0.1)
        openqasm = manifest["openqasm"]
        assert isinstance(openqasm, str)
        return openqasm.strip().splitlines(), knm, omegas

    def test_the_emitted_program_passes_operator_parity(self) -> None:
        lines, knm, omegas = self._program()
        parity = _BRIDGE_MODULE._operator_parity("\n".join(lines), knm, omegas, dt=0.1)
        assert parity["gate_skeleton_matches"] is True
        assert parity["operator_parity_passed"] is True

    def test_an_unparsable_gate_line_is_refused(self) -> None:
        with pytest.raises(ValueError, match="unexpected OpenQASM gate line"):
            _BRIDGE_MODULE._parse_gate_line("rz(pi/2) q[0];")

    @pytest.mark.parametrize(
        "edit",
        ["drop-last", "unparsable", "swapped-qubits", "missing-angle"],
    )
    def test_a_program_off_the_expected_skeleton_fails_parity(self, edit: str) -> None:
        lines, knm, omegas = self._program()
        header, body = lines[:3], lines[3:]
        cx = body.index("cx q[0], q[1];")
        rz = body.index("rz(-0.2) q[0];")
        if edit == "drop-last":
            body = body[:-1]
        elif edit == "unparsable":
            body[cx] = "rz(pi/2) q[0];"
        elif edit == "swapped-qubits":
            body[cx] = "cx q[1], q[0];"
        else:
            body[rz] = "h q[0];"
        parity = _BRIDGE_MODULE._operator_parity(
            "\n".join(header + body), knm, omegas, dt=0.1
        )
        assert parity["gate_skeleton_matches"] is False
        assert parity["max_abs_angle_error"] is None
        assert parity["operator_error"] is None
        assert parity["operator_simulated"] is False
        assert parity["operator_parity_passed"] is False


class TestQuantumControlProviderFloor:
    """The phase paths name the provider floor; the extras declare it."""

    @staticmethod
    def _bilayer_state() -> UPDEState:
        return UPDEState(
            layers=[LayerState(R=0.5, psi=0.0), LayerState(R=0.6, psi=1.0)],
            cross_layer_alignment=np.eye(2, dtype=np.float64),
            stability_proxy=0.2,
            regime_id="BILAYER",
        )

    @staticmethod
    def _install_provider_without_phase_entry_points(
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Install a provider root shaped like a release before the floor."""
        root = ModuleType("scpn_quantum_control")
        bridge_pkg = ModuleType("scpn_quantum_control.bridge")
        hamiltonian_mod = ModuleType("scpn_quantum_control.bridge.knm_hamiltonian")
        attrs: Any = hamiltonian_mod
        attrs.knm_to_hamiltonian = lambda knm, omegas: {"n": len(omegas)}
        monkeypatch.setitem(sys.modules, "scpn_quantum_control", root)
        monkeypatch.setitem(sys.modules, "scpn_quantum_control.bridge", bridge_pkg)
        monkeypatch.setitem(
            sys.modules,
            "scpn_quantum_control.bridge.knm_hamiltonian",
            hamiltonian_mod,
        )

    def test_an_older_provider_is_named_as_too_old_on_both_phase_paths(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._install_provider_without_phase_entry_points(monkeypatch)
        floor = _BRIDGE_MODULE.QUANTUM_CONTROL_PHASE_FLOOR
        message = re.escape(f"scpn-quantum-control>={floor}")
        bridge = QuantumControlBridge(n_oscillators=2)

        with pytest.raises(ImportError, match=message) as export_error:
            bridge.orchestrator_to_quantum(self._bilayer_state(), binding={"a": 0})
        assert not isinstance(export_error.value, ModuleNotFoundError)
        with pytest.raises(ImportError, match=message) as import_error:
            bridge.quantum_to_orchestrator(np.array([0.0, 1.0]))
        assert not isinstance(import_error.value, ModuleNotFoundError)

    def test_an_older_provider_keeps_its_hamiltonian_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._install_provider_without_phase_entry_points(monkeypatch)
        bridge = QuantumControlBridge(n_oscillators=2)

        hamiltonian = bridge.build_hamiltonian(
            np.array([[0.0, 0.4], [0.4, 0.0]]), np.array([1.0, -1.0])
        )

        assert hamiltonian == {"n": 2}

    def test_an_absent_provider_stays_a_module_not_found_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "scpn_quantum_control", None)
        bridge = QuantumControlBridge(n_oscillators=2)

        with pytest.raises(ModuleNotFoundError):
            bridge.orchestrator_to_quantum(self._bilayer_state(), binding={"a": 0})
        with pytest.raises(ModuleNotFoundError):
            bridge.quantum_to_orchestrator(np.array([0.0, 1.0]))

    def test_both_extras_and_the_lock_declare_the_floor(self) -> None:
        root = Path(__file__).resolve().parents[1]
        floor = _BRIDGE_MODULE.QUANTUM_CONTROL_PHASE_FLOOR
        requirement = f"scpn-quantum-control>={floor}"
        project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        extras = project["project"]["optional-dependencies"]
        declared = [
            item for item in extras["quantum"] if item.startswith("scpn-quantum-")
        ]
        assert declared == [requirement]
        # scpn-all composes the quantum extra, so it carries the same floor.
        assert extras["scpn-all"] == [
            "scpn-phase-orchestrator[rust,quantum,plasma,fusion]"
        ]
        lock = (root / "uv.lock").read_text(encoding="utf-8")
        entry = (
            '{ name = "scpn-quantum-control", '
            f'marker = "extra == \'quantum\'", specifier = ">={floor}" }}'
        )
        assert lock.count(entry) == 1
        assert (
            lock.count(
                '{ name = "scpn-phase-orchestrator", '
                'extras = ["rust", "quantum", "plasma", "fusion"], '
                "marker = \"extra == 'scpn-all'\" }"
            )
            == 1
        )
