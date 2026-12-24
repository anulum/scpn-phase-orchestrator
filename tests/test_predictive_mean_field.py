# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — the forward model of the predictive supervisor

"""The predicted order parameter follows the engine it is a model of.

The forward model received the mean coupling of one pair, although the engine
adds the coupling of all neighbours. It therefore predicted a loss of coherence
for networks that synchronise, and it ignored the phase lags.
"""

from __future__ import annotations

import re
import runpy
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_phase_orchestrator.supervisor.predictive import PredictiveSupervisor
from scpn_phase_orchestrator.upde.engine import UPDEEngine
from scpn_phase_orchestrator.upde.order_params import compute_order_parameter

FloatArray = NDArray[np.float64]
_N, _DT, _STEPS = 200, 0.01, 100


def _uniform(value: float, count: int = _N) -> FloatArray:
    """Return a matrix with one value off the diagonal."""
    matrix = np.full((count, count), value)
    np.fill_diagonal(matrix, 0.0)
    return matrix


def _population(seed: int) -> tuple[FloatArray, FloatArray]:
    """Return phases around one direction and Lorentzian frequencies."""
    rng = np.random.default_rng(seed)
    quantiles = (np.arange(_N) + 0.5) / _N
    omegas = np.clip(1.0 + 0.3 * np.tan(np.pi * (quantiles - 0.5)), -30.0, 30.0)
    rng.shuffle(omegas)
    return rng.vonmises(0.0, 2.0, _N) % (2.0 * np.pi), omegas


def _predicted(
    phases: FloatArray, omegas: FloatArray, knm: FloatArray, alpha: FloatArray
) -> list[float]:
    """Return the prediction, without the check that discards large changes."""
    supervisor = PredictiveSupervisor(
        phases.size, _DT, _STEPS, divergence_threshold=2.0
    )
    return supervisor.predict(phases, omegas, knm, alpha).R_predicted


@pytest.mark.parametrize("lag", [0.0, 1.2])
@pytest.mark.parametrize("total", [0.5, 1.0, 2.0, 4.0])
def test_the_prediction_follows_the_engine(total: float, lag: float) -> None:
    """After one second the mean error of R is below 0.07; it was up to 0.42."""
    knm, alpha = _uniform(total / _N), _uniform(lag)
    errors = []
    for seed in range(4):
        phases, omegas = _population(seed)
        predicted = _predicted(phases, omegas, knm, alpha)[-1]
        engine = UPDEEngine(_N, dt=_DT, method="rk4")
        for _ in range(_STEPS):
            phases = engine.step(phases, omegas, knm, 0.0, 0.0, alpha)
        errors.append(abs(predicted - compute_order_parameter(phases)[0]))
    assert np.mean(errors) < 0.07


def test_only_the_sum_of_the_coupling_counts() -> None:
    """Self-coupling is without effect, and half of the pairs at twice the value."""
    phases, omegas = _population(0)
    lags = np.zeros((_N, _N))
    knm = _uniform(0.01)
    expected = _predicted(phases, omegas, knm, lags)
    assert _predicted(phases, omegas, knm + np.eye(_N), lags) == pytest.approx(expected)
    half = np.triu(knm, 1) * 2.0
    assert _predicted(phases, omegas, half, lags) == pytest.approx(expected)


def test_a_negative_coupling_lowers_the_prediction() -> None:
    """Repulsion was ignored: only positive entries entered the mean."""
    phases, omegas = _population(0)
    lags = np.zeros((_N, _N))
    free = _predicted(phases, omegas, np.zeros((_N, _N)), lags)
    repelled = _predicted(phases, omegas, _uniform(-0.01), lags)
    opposed = _predicted(phases, omegas, _uniform(0.01), _uniform(np.pi))
    assert repelled[-1] < free[-1]
    assert opposed == pytest.approx(repelled)


def test_one_oscillator_has_no_coupling() -> None:
    """A single oscillator is not coupled to itself."""
    one = np.array([[5.0]])
    phases, omegas = np.array([0.3]), np.array([1.0])
    coupled = _predicted(phases, omegas, one, np.zeros((1, 1)))
    assert coupled == _predicted(phases, omegas, one * 0.0, np.zeros((1, 1)))


def test_the_examples_of_the_control_guide_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Both examples used calls that never existed."""
    guide = Path(__file__).parents[1] / "docs" / "guide" / "control_systems.md"
    blocks = re.findall(
        r"^```python\n(.*?)^```$", guide.read_text(encoding="utf-8"), re.M | re.S
    )
    assert len(blocks) == 2
    script = tmp_path / "control_systems.py"
    script.write_text("\n".join(blocks), encoding="utf-8")
    names = runpy.run_path(str(script))
    assert "MPC: R predicted to degrade" in capsys.readouterr().out
    assert names["fired"].name == "degrade"
    assert names["marking"].tokens == {"critical": 1}
