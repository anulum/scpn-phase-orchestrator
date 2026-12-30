# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — phase-amplitude coupling over whole turns tests

"""The coupling of a run is measured over a whole turn of the phase, or not at all.

It was taken from the last 20 steps. In most packs a phase moves by less than half a
radian in that time, so all amplitudes fell into one or two of 18 parts of the circle
and the index read 1, with a constant amplitude too.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_phase_orchestrator.upde.pac import modulation_index
from scpn_phase_orchestrator.upde.pac_turns import WholeTurnCoupling

Array = NDArray[np.float64]


def _follow(phase: Array, amplitude: Array) -> list[float | None]:
    """Return the answer after each step for one oscillator."""
    tracker = WholeTurnCoupling(1)
    return [
        tracker.update(np.array([p]), np.array([a]))
        for p, a in zip(phase, amplitude, strict=True)
    ]


def test_a_constant_amplitude_has_no_coupling() -> None:
    """The former window said 1 for the same signal."""
    phase = 0.01 * np.arange(1500.0)
    amplitude = np.ones(1500)
    assert modulation_index(phase[:20], amplitude[:20]) == pytest.approx(1.0)

    answers = _follow(phase, amplitude)

    turn = int(np.ceil(2.0 * np.pi / 0.01))
    assert answers[:turn] == [None] * turn
    assert answers[turn:] == [pytest.approx(0.0, abs=1e-12)] * (1500 - turn)


@pytest.mark.parametrize("step", [0.003, 0.05, 0.9, 2.9, -0.05])
def test_the_index_is_that_of_the_whole_turn(step: float) -> None:
    """Slow, fast and backward phases give the index of all samples of the turn."""
    phase = 1.0 + step * np.arange(5000.0)
    amplitude = 1.0 + 0.8 * np.cos(phase)

    answers = _follow(phase, amplitude)

    first = next(k for k, answer in enumerate(answers) if answer is not None)
    assert abs(step) * first >= 2.0 * np.pi
    whole = modulation_index(phase[: first + 1], amplitude[: first + 1])
    assert answers[first] == pytest.approx(whole, abs=1e-9)
    assert whole > 0.02


def test_a_phase_that_never_goes_round_is_never_measured() -> None:
    """Moving to and fro leaves parts of the circle without a sample."""
    phase = 1.5 * np.sin(0.1 * np.arange(3000.0))

    assert set(_follow(phase, 1.0 + phase**2)) == {None}


def test_the_value_of_a_phase_that_stopped_runs_out() -> None:
    """It says nothing about the present after twice the time that it took."""
    turning = 0.1 * np.arange(200.0)
    phase = np.concatenate([turning, np.full(400, turning[-1])])
    answers = _follow(phase, np.ones(600))

    last = max(k for k, answer in enumerate(answers) if answer is not None)

    assert 200 < last < 400
    assert answers[last + 1 :] == [None] * (599 - last)


def test_the_largest_known_index_counts() -> None:
    """An oscillator without a whole turn is left out, whatever its amplitude does."""
    tracker = WholeTurnCoupling(3)
    speed = np.array([0.1, 0.1, 0.0001])
    answer = None
    for k in range(80):
        phases = speed * k
        amplitudes = np.array([1.0, 1.0 + 0.9 * np.cos(phases[1]), float(k)])
        answer = tracker.update(phases, amplitudes)

    alone = _follow(0.1 * np.arange(80.0), 1.0 + 0.9 * np.cos(0.1 * np.arange(80.0)))
    assert answer == pytest.approx(alone[-1])
    assert answer is not None
    assert answer < 0.5


@pytest.mark.parametrize(("oscillators", "bins"), [(0, 18), (1, 1)])
def test_a_tracker_needs_an_oscillator_and_two_parts(
    oscillators: int, bins: int
) -> None:
    """With one part of the circle there is nothing to compare."""
    with pytest.raises(ValueError, match="at least one oscillator and two bins"):
        WholeTurnCoupling(oscillators, bins)
