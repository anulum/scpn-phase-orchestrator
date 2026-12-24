# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — the barrier condition on the state after the step

"""The admitted control keeps the barrier condition of the state it leads to.

The filter used to replace the barrier by its tangent at the present state. For
a barrier that bends, the tangent admitted steps out of the safe set although
the certificate of the filter was verified. The solver artefact of a decision
stated the same tangent, with rounded numbers that an exact solver refused for
about half of the constrained actions.
"""

from __future__ import annotations

import re
from fractions import Fraction

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_phase_orchestrator.actuation.control_barrier import (
    BarrierCertificate,
    BarrierConstraint,
    ControlBarrierFilter,
    NeuralBarrier,
)
from scpn_phase_orchestrator.actuation.foundation_model_governor import (
    FoundationModelGovernor,
)
from scpn_phase_orchestrator.actuation.mapper import ControlAction
from scpn_phase_orchestrator.monitor.boundaries import BoundaryState
from scpn_phase_orchestrator.supervisor.cbf_admission import (
    PolicyCBFAdmissionGate,
    PolicyCBFAdmissionRecord,
    PolicyCBFChannel,
)
from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState


def _vector(*values: float) -> NDArray[np.float64]:
    return np.array(values, dtype=np.float64)


def _bent_filter() -> ControlBarrierFilter:
    """h(x) = x up to 0.3 and rises ten times slower above it; safe for x >= 0."""
    barrier = NeuralBarrier(
        weights=(np.array([[1.0], [-1.0], [1.0]]), np.array([[1.0, -1.0, -0.9]])),
        biases=(_vector(0.0, 0.0, -0.3), _vector(0.0)),
    )
    return ControlBarrierFilter(barrier, 0.5, -1.0, 1.0, _vector(1.0))


def _linear_filter(
    slope: float = 1.0, gamma: float = 0.5, effect: float = 1.0
) -> ControlBarrierFilter:
    """h(x) = slope·x; safe for x >= 0."""
    barrier = NeuralBarrier((np.array([[slope]]),), (_vector(0.0),))
    return ControlBarrierFilter(barrier, gamma, 0.0, 1.0, _vector(effect))


def _certificate(filt: ControlBarrierFilter, drift: float) -> BarrierCertificate:
    certificate = filt.verify_forward_invariance(
        _vector(-1.0), _vector(1.0), _vector(-drift), _vector(drift)
    )
    assert certificate.verified
    return certificate


def _random_filter(rng: np.random.Generator) -> ControlBarrierFilter:
    """Return a filter whose barrier has two hidden layers and random weights."""
    barrier = NeuralBarrier(
        weights=(
            rng.standard_normal((6, 3)),
            rng.standard_normal((5, 6)),
            rng.standard_normal((1, 5)),
        ),
        biases=(
            rng.standard_normal(6),
            rng.standard_normal(5),
            rng.standard_normal(1),
        ),
    )
    return ControlBarrierFilter(
        barrier, rng.uniform(0.1, 1.0), -2.0, 3.0, rng.standard_normal(3)
    )


def test_a_verified_filter_keeps_a_bent_barrier_non_negative() -> None:
    """No proposal leads out of the safe set; the tangent let one in eight out."""
    filt = _bent_filter()
    _certificate(filt, 0.0)
    rng = np.random.default_rng(0)
    for _ in range(500):
        state = _vector(rng.uniform(0.0, 1.0))
        control, _ = filt.filter(rng.uniform(-1.0, 1.0), state, _vector(0.0))
        after = filt.barrier.value(state + control)
        assert after >= 0.5 * filt.barrier.value(state) - 1e-12


@pytest.mark.parametrize("seed", range(40))
def test_the_filter_finds_the_nearest_control_of_a_random_network(seed: int) -> None:
    """A dense search over the range finds no closer control that is admissible."""
    rng = np.random.default_rng(seed)
    filt = _random_filter(rng)
    state, drift = rng.standard_normal(3), 0.3 * rng.standard_normal(3)
    nominal = rng.uniform(-2.0, 3.0)
    target = (1.0 - filt.gamma) * filt.barrier.value(state)

    def after(control: float) -> float:
        return filt.barrier.value(state + drift + control * filt.control_effect)

    control, _ = filt.filter(nominal, state, drift)
    grid = np.linspace(-2.0, 3.0, 2001)
    values = np.array([after(value) for value in grid])
    if filt.constraint(state, drift).feasible:
        assert after(control) >= target - 1e-9
        admissible = grid[values >= target]
        nearest = np.min(np.abs(admissible - nominal), initial=np.inf)
        assert abs(control - nominal) <= nearest + 1e-9
    else:
        assert np.all(values < target)
        assert after(control) >= values.max() - 1e-9


@pytest.mark.parametrize("seed", range(10))
def test_the_barrier_is_linear_between_the_points_of_a_line(seed: int) -> None:
    """Interpolating the returned points gives the network at every control."""
    rng = np.random.default_rng(seed)
    barrier = _random_filter(rng).barrier
    origin, direction = rng.standard_normal(3), rng.standard_normal(3)
    points, values = barrier.along_line(origin, direction, -4.0, 4.0)
    assert (points[0], points[-1]) == (-4.0, 4.0)
    assert np.all(np.diff(points) > 0.0)
    controls = np.linspace(-4.0, 4.0, 333)
    expected = [barrier.value(origin + u * direction) for u in controls]
    np.testing.assert_allclose(np.interp(controls, points, values), expected, atol=1e-9)


def test_a_range_of_one_control() -> None:
    """With equal actuator bounds the only control is returned."""
    filt = _linear_filter()
    single = ControlBarrierFilter(filt.barrier, 0.5, 0.25, 0.25, _vector(1.0))
    assert single.filter(0.9, _vector(0.5), _vector(0.0)) == (0.25, False)
    constraint = single.constraint(_vector(0.5), _vector(0.0))
    assert constraint.feasible
    assert constraint.half_space(0.25) == (0.25, 0.25, Fraction(0), Fraction(-0.5))


def test_a_control_without_effect_stays_as_proposed() -> None:
    """When no control changes the barrier, the proposal is not replaced."""
    filt = _linear_filter(effect=0.0)
    assert filt.filter(0.4, _vector(0.1), _vector(-0.5)) == (0.4, False)
    assert not filt.constraint(_vector(0.1), _vector(-0.5)).feasible


@pytest.mark.parametrize(
    ("lower", "upper", "match"),
    [(1.0, 0.0, "lower 1.0 must be <= upper 0.0"), (np.nan, 1.0, "lower")],
)
def test_a_malformed_line_is_refused(lower: float, upper: float, match: str) -> None:
    """The range of a line is checked like every other input."""
    with pytest.raises(ValueError, match=match):
        _linear_filter().barrier.along_line(_vector(0.0), _vector(1.0), lower, upper)


def test_a_barrier_that_overflows_admits_nothing() -> None:
    """A barrier without a finite value is refused instead of compared."""
    filt = _linear_filter(slope=1e308)
    with pytest.raises(ValueError, match="barrier must be finite"):
        filt.filter(0.5, _vector(100.0), _vector(0.0))


@pytest.mark.parametrize(
    ("controls", "values", "target", "match"),
    [
        ((0.0,), (1.0,), 0.0, "at least two"),
        ((0.0, 1.0), (1.0,), 0.0, "must pair"),
        ((0.0, 1.0), (1.0, np.nan), 0.0, "must be finite"),
        ((0.0, 1.0), (1.0, 2.0), np.inf, "must be finite"),
        ((1.0, 0.0), (1.0, 2.0), 0.0, "ascending"),
    ],
)
def test_a_malformed_constraint_is_refused(
    controls: tuple[float, ...], values: tuple[float, ...], target: float, match: str
) -> None:
    """A constraint built by hand is checked as well."""
    with pytest.raises(ValueError, match=match):
        BarrierConstraint(controls, values, target)


def test_a_half_space_is_only_given_within_the_bounds() -> None:
    """Outside the actuator bounds the barrier has not been evaluated."""
    constraint = _linear_filter().constraint(_vector(0.5), _vector(0.0))
    with pytest.raises(ValueError, match="within the actuator bounds"):
        constraint.half_space(1.5)


def test_the_governor_rejects_when_no_control_is_safe() -> None:
    """The largest control does not hold against this drift; it was 'constrained'."""
    filt = _linear_filter()
    governor = FoundationModelGovernor(
        control_lo=0.0,
        control_hi=1.0,
        max_rate=1.0,
        barrier_filter=filt,
        barrier_certificate=_certificate(filt, 0.5),
    )
    decision = governor.govern(0.2, _vector(0.1), _vector(-2.0), previous_action=0.3)
    assert decision.status == "rejected"
    assert decision.violations == ("barrier: no control within the bounds is safe",)
    assert decision.admitted_action == 0.3


@pytest.mark.parametrize(("lower", "upper"), [(0.0, 0.5), (0.1, 1.0)])
def test_the_governor_refuses_a_filter_with_wider_bounds(
    lower: float, upper: float
) -> None:
    """Such a filter could return a control that the actuator bounds exclude."""
    filt = _linear_filter()
    certificate = _certificate(filt, 0.5)
    with pytest.raises(ValueError, match="bounds must lie within the control bounds"):
        FoundationModelGovernor(
            control_lo=lower,
            control_hi=upper,
            max_rate=1.0,
            barrier_filter=filt,
            barrier_certificate=certificate,
        )


def _admit(
    filt: ControlBarrierFilter, order: float, drift: float, value: float
) -> PolicyCBFAdmissionRecord:
    """Return the record of one proposal at order parameter ``order``."""
    channel = PolicyCBFChannel(
        knob="zeta",
        scope="global",
        barrier_filter=filt,
        barrier_certificate=_certificate(filt, 0.0),
        state_metrics=("R_min",),
        drift_bounds=(drift,),
        max_rate=2.0,
    )
    state = UPDEState(
        layers=[LayerState(R=order, psi=0.0)],
        cross_layer_alignment=np.eye(1),
        stability_proxy=order,
        regime_id="nominal",
    )
    action = ControlAction("zeta", "global", value, 5.0, "proposal")
    gate = PolicyCBFAdmissionGate((channel,))
    return gate.admit_actions((action,), state, BoundaryState()).records[0]


def _satisfiable(artefact: str) -> bool:
    """Decide the artefact exactly: it fixes ``u`` and bounds it linearly."""
    number = r"(\(- [0-9.]+\)|[0-9.]+)"

    def read(text: str) -> Fraction:
        return Fraction(text.strip("()").replace(" ", ""))

    fixed = re.findall(rf"^\(assert \(= u {number}\)\)$", artefact, re.MULTILINE)
    lower = re.findall(rf"^\(assert \(>= u {number}\)\)$", artefact, re.MULTILINE)
    upper = re.findall(rf"^\(assert \(<= u {number}\)\)$", artefact, re.MULTILINE)
    slope = re.findall(
        rf"^\(assert \(>= \(\* {number} u\) {number}\)\)$", artefact, re.MULTILINE
    )
    assert (len(fixed), len(lower), len(upper), len(slope)) == (1, 2, 2, 1)
    assert artefact.count("(assert ") == 6
    control = read(fixed[0])
    return (
        all(control >= read(bound) for bound in lower)
        and all(control <= read(bound) for bound in upper)
        and read(slope[0][0]) * control >= read(slope[0][1])
    )


def test_the_artefact_of_every_safe_decision_is_satisfiable() -> None:
    """The numbers of the artefact are exact, so rounding refutes no decision."""
    rng = np.random.default_rng(2)
    statuses = set()
    for _ in range(200):
        filt = _linear_filter(rng.uniform(0.5, 2.0), rng.uniform(0.2, 0.9), 1.0)
        record = _admit(filt, rng.uniform(0.1, 0.3), -0.2, rng.uniform(0.0, 0.3))
        statuses.add(record.status)
        assert _satisfiable(record.smt_artifact.text)
    assert statuses == {"admitted", "constrained"}


def test_the_artefact_states_the_piece_of_a_bent_barrier() -> None:
    """The artefact holds the slope around the action, not at the present state."""
    record = _admit(_bent_filter(), 0.5, 0.0, -1.0)
    assert record.status == "constrained"
    assert record.admitted_value == pytest.approx(-0.34)
    assert _satisfiable(record.smt_artifact.text)


def test_the_artefact_refutes_a_held_action_that_is_not_safe() -> None:
    """A rejected decision holds the previous action, which misses the condition."""
    record = _admit(_linear_filter(), 0.1, -2.0, 0.2)
    assert record.status == "rejected"
    assert not _satisfiable(record.smt_artifact.text)
