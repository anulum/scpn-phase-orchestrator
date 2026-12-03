# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — operator-level tests of the quantum edge compiler
"""The emitted OpenQASM program implements exp(-i H dt), term by term.

The Quantum convention is
H = -sum_{i<j} K_sym[i, j] (X_i X_j + Y_i Y_j) - sum_i omega_i Z_i
with K_sym = (K + K^T) / 2, and the standard gates are rz(t) = exp(-i t Z / 2).
The reference operators here are built independently of the bridge, and the
emitted program text is simulated by this file's own interpreter, with qubit 0
as the least significant bit.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from scpn_phase_orchestrator.adapters.quantum_control_bridge import QuantumControlBridge

Matrix = npt.NDArray[np.complex128]

_I = np.eye(2, dtype=np.complex128)
_X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
_Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
_Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
_H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2.0)
_S = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
_P0 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
_P1 = np.array([[0, 0], [0, 1]], dtype=np.complex128)
_LINE = re.compile(
    r"^(?P<gate>[a-z]+)(?:\((?P<angle>[^)]*)\))?"
    r" q\[(?P<a>\d+)\](?:, q\[(?P<b>\d+)\])?;$"
)


def _on(n: int, factors: dict[int, Matrix]) -> Matrix:
    """Return the full operator of single-qubit factors (qubit 0 least significant)."""
    out = np.array([[1.0 + 0.0j]])
    for qubit in reversed(range(n)):
        out = np.kron(out, factors.get(qubit, _I))
    return out


def _rz(angle: float) -> Matrix:
    """Return rz(angle) = exp(-i angle Z / 2)."""
    return np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)]).astype(np.complex128)


def _evolve(h: Matrix, dt: float) -> Matrix:
    """Return exp(-i h dt) for a Hermitian h."""
    values, vectors = np.linalg.eigh(h)
    return (vectors * np.exp(-1j * values * dt)) @ vectors.conj().T


def _terms(
    knm: npt.NDArray[np.float64], omega: npt.NDArray[np.float64]
) -> list[Matrix]:
    """Return the Hamiltonian terms in emission order: fields, then XX and YY."""
    n = omega.size
    terms = [-float(omega[q]) * _on(n, {q: _Z}) for q in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            coupling = 0.5 * (float(knm[i, j]) + float(knm[j, i]))
            if coupling != 0.0:
                terms.append(-coupling * _on(n, {i: _X, j: _X}))
                terms.append(-coupling * _on(n, {i: _Y, j: _Y}))
    return terms


def _trotter(
    knm: npt.NDArray[np.float64], omega: npt.NDArray[np.float64], dt: float
) -> Matrix:
    """Return the first-order product of exact term exponentials, in emission order."""
    n = omega.size
    unitary = np.eye(2**n, dtype=np.complex128)
    for term in _terms(knm, omega):
        unitary = _evolve(term, dt) @ unitary
    return unitary


def _simulate(program: str, n: int) -> Matrix:
    """Return the unitary of an emitted program, by this file's own interpreter."""
    lines = program.strip().splitlines()
    assert lines[:3] == ["OPENQASM 3.0;", 'include "stdgates.inc";', f"qubit[{n}] q;"]
    unitary = np.eye(2**n, dtype=np.complex128)
    single = {"h": _H, "s": _S, "sdg": _S.conj().T}
    for line in lines[3:]:
        match = _LINE.match(line)
        assert match is not None, line
        gate, a = match["gate"], int(match["a"])
        if gate == "rz":
            step = _on(n, {a: _rz(float(match["angle"]))})
        elif gate == "cx":
            b = int(match["b"])
            step = _on(n, {a: _P0}) + _on(n, {a: _P1, b: _X})
        else:
            step = _on(n, {a: single[gate]})
        unitary = step @ unitary
    return unitary


def _distance(u: Matrix, v: Matrix) -> float:
    """Return the spectral-norm distance after aligning the global phase."""
    phase = np.angle(np.trace(v.conj().T @ u))
    return float(np.linalg.norm(u - np.exp(1j * phase) * v, 2))


CASES = {
    "field": (np.zeros((2, 2)), np.array([0.7, 0.0]), 0.2),
    "exchange": (np.array([[0.0, 0.4], [0.4, 0.0]]), np.zeros(2), 0.1),
    "noncommuting": (np.array([[0.0, 0.4], [0.4, 0.0]]), np.array([0.7, -0.2]), 0.1),
    "asymmetric_three": (
        np.array([[0.0, 0.3, -0.1], [0.5, 0.0, 0.2], [0.0, 0.4, 0.0]]),
        np.array([1.0, -0.5, 0.25]),
        0.05,
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_emitted_program_is_the_trotter_product_of_the_quantum_hamiltonian(
    case: str,
) -> None:
    """Each emitted gate block equals exp(-i h_k dt) of its term, in order."""
    knm, omega, dt = CASES[case]
    manifest = QuantumControlBridge(
        n_oscillators=omega.size
    ).build_quantum_compiler_manifest(knm, omega, dt=dt)
    program = str(manifest["openqasm"])
    assert _distance(_simulate(program, omega.size), _trotter(knm, omega, dt)) < 1e-11


def test_field_only_program_is_exactly_the_evolution() -> None:
    """Commuting terms: the program is exp(-i H dt) itself (the 0.2096 case)."""
    knm, omega, dt = CASES["field"]
    manifest = QuantumControlBridge(n_oscillators=2).build_quantum_compiler_manifest(
        knm, omega, dt=dt
    )
    exact = _evolve(sum(_terms(knm, omega), np.zeros((4, 4), dtype=np.complex128)), dt)
    assert _distance(_simulate(str(manifest["openqasm"]), 2), exact) < 1e-11


def test_exchange_amplitude_has_the_reference_sign_and_size() -> None:
    """The one-excitation transfer amplitude equals the reference, not -1/2 of it."""
    knm, omega, dt = CASES["exchange"]
    manifest = QuantumControlBridge(n_oscillators=2).build_quantum_compiler_manifest(
        knm, omega, dt=dt
    )
    program = _simulate(str(manifest["openqasm"]), 2)
    exact = _evolve(sum(_terms(knm, omega), np.zeros((4, 4), dtype=np.complex128)), dt)
    assert abs(program[2, 1] - exact[2, 1]) < 1e-11
    assert abs(exact[2, 1]) > 0.07


def test_emitted_program_needs_only_stdgates() -> None:
    """No gate outside stdgates.inc, so OpenQASM 3 importers accept the program."""
    knm, omega, dt = CASES["asymmetric_three"]
    manifest = QuantumControlBridge(n_oscillators=3).build_quantum_compiler_manifest(
        knm, omega, dt=dt
    )
    conformance = manifest["openqasm_conformance"]
    assert isinstance(conformance, dict)
    assert conformance["conformant"] is True
    assert conformance["extension_gates_used"] == []
    assert conformance["uses_non_stdgates_extensions"] is False
    assert set(conformance["stdgates_used"]) <= {"rz", "h", "s", "sdg", "cx"}


@pytest.mark.parametrize("n", [2, 10])
def test_parity_status_is_decided_on_the_emitted_operator(
    n: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A flipped angle fails the parity, for simulated and for large registers."""
    knm = np.full((n, n), 0.3) - np.diag(np.full(n, 0.3))
    omega = np.linspace(-1.0, 1.0, n)
    bridge = QuantumControlBridge(n_oscillators=n)
    honest = bridge.build_quantum_compiler_manifest(knm, omega, dt=0.05)
    simulated = n <= 8
    assert honest["status"] == (
        "co_simulation_parity_passed" if simulated else "structural_parity_passed"
    )
    render = bridge._render_openqasm

    def flipped(
        frequency_terms: list[dict[str, object]],
        coupling_terms: list[dict[str, object]],
    ) -> str:
        """Return the honest program with one rotation's sign flipped."""
        return render(frequency_terms, coupling_terms).replace("rz(-", "rz(", 1)

    monkeypatch.setattr(bridge, "_render_openqasm", flipped)
    tampered = bridge.build_quantum_compiler_manifest(knm, omega, dt=0.05)
    assert tampered["status"] == "co_simulation_parity_failed"


@pytest.mark.parametrize(
    ("order", "steps", "time", "status"),
    [
        (None, 1, None, "co_simulation_parity_passed"),
        (2, 1, None, "single_step_inspection"),
        (None, 4, None, "single_step_inspection"),
        (None, 1, 0.2, "single_step_inspection"),
    ],
)
def test_requested_evolution_must_match_the_emitted_step(
    order: int | None, steps: int, time: float | None, status: str
) -> None:
    """More order, steps or time than the one emitted step is only an inspection."""
    knm, omega, dt = CASES["noncommuting"]
    bridge = QuantumControlBridge(n_oscillators=2)
    manifest = bridge.build_quantum_compiler_manifest(
        knm,
        omega,
        dt=dt,
        requested_order=order,
        requested_steps=steps,
        requested_time=time,
    )
    assert manifest["status"] == status
    assert manifest["emitted_evolution"] == {"trotter_order": 1, "steps": 1, "time": dt}


def test_tiny_angles_round_trip_exactly_and_never_as_negative_zero() -> None:
    """A 4e-13 coupling keeps its exact angles in the program text."""
    knm = np.array([[0.0, 4e-13], [4e-13, 0.0]])
    omega = np.array([-0.0, 0.0])
    manifest = QuantumControlBridge(n_oscillators=2).build_quantum_compiler_manifest(
        knm, omega, dt=0.2
    )
    program = str(manifest["openqasm"])
    angle = -2.0 * 4e-13 * 0.2
    assert f"rz({angle!r}) q[1];" in program
    assert float(repr(angle)) == angle
    assert "rz(-0.0)" not in program
    assert "rz(0.0) q[0];" in program
    parity = manifest["co_simulation_parity"]
    assert isinstance(parity, dict)
    assert parity["max_abs_angle_error"] == 0.0


_ORDER_OR_STEPS = "must be an integer >= 1"
_TIME = "must be finite and positive"


@pytest.mark.parametrize("value", [True, False, 1.9, 1.0, 0, -1, "2"])
def test_a_requested_order_that_is_not_a_positive_integer_is_refused(
    value: Any,
) -> None:
    """A boolean, float or non-positive order never reaches the parity status."""
    knm, omega, dt = CASES["noncommuting"]
    bridge = QuantumControlBridge(n_oscillators=2, trotter_order=2)
    with pytest.raises(ValueError, match=f"requested_order {_ORDER_OR_STEPS}"):
        bridge.build_quantum_compiler_manifest(knm, omega, dt=dt, requested_order=value)


@pytest.mark.parametrize("value", [True, 1.9, 1.0, 0, -3, "1"])
def test_a_requested_step_count_that_is_not_a_positive_integer_is_refused(
    value: Any,
) -> None:
    """A boolean, float or non-positive step count is refused."""
    knm, omega, dt = CASES["noncommuting"]
    bridge = QuantumControlBridge(n_oscillators=2)
    with pytest.raises(ValueError, match=f"requested_steps {_ORDER_OR_STEPS}"):
        bridge.build_quantum_compiler_manifest(knm, omega, dt=dt, requested_steps=value)


@pytest.mark.parametrize(
    "value", [True, float("nan"), float("inf"), float("-inf"), -0.1, 0.0, "0.1"]
)
def test_a_requested_time_that_is_not_finite_and_positive_is_refused(
    value: Any,
) -> None:
    """No NaN, infinity or non-positive time enters the hashed manifest."""
    knm, omega, dt = CASES["noncommuting"]
    bridge = QuantumControlBridge(n_oscillators=2)
    with pytest.raises(ValueError, match=f"requested_time {_TIME}"):
        bridge.build_quantum_compiler_manifest(knm, omega, dt=dt, requested_time=value)


def test_an_integral_request_keeps_the_parity_status() -> None:
    """Order 1, one step and time dt, given explicitly, still pass parity."""
    knm, omega, dt = CASES["noncommuting"]
    bridge = QuantumControlBridge(n_oscillators=2, trotter_order=2)
    manifest = bridge.build_quantum_compiler_manifest(
        knm, omega, dt=dt, requested_order=1, requested_steps=1, requested_time=dt
    )
    assert manifest["status"] == "co_simulation_parity_passed"
    assert manifest["requested_evolution"] == {
        "trotter_order": 1,
        "steps": 1,
        "time": dt,
    }


def test_an_angle_bound_that_overflows_is_refused_before_any_program() -> None:
    """omega * dt beyond the float range never becomes an infinite angle."""
    bridge = QuantumControlBridge(n_oscillators=2)
    with pytest.raises(ValueError, match="must give finite rotation angles"):
        bridge.build_quantum_compiler_manifest(
            np.zeros((2, 2)), np.array([1e308, 0.0]), dt=10.0
        )


def test_a_symmetric_coupling_that_overflows_never_reaches_the_program_text() -> None:
    """K + K^T beyond the float range is refused as a non-finite QASM angle."""
    knm = np.array([[0.0, 1.5e308], [1.5e308, 0.0]])
    bridge = QuantumControlBridge(n_oscillators=2)
    with pytest.raises(ValueError, match="QASM angle must be finite"):
        bridge.build_quantum_compiler_manifest(knm, np.zeros(2), dt=1e-9)
