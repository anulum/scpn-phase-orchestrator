# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — LIF neuron in time steps

"""The stepwise neuron against its closed form and against real simulators."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from scpn_phase_orchestrator.adapters.lif_step_model import LIFStepModel
from scpn_phase_orchestrator.adapters.snn_bridge import SNNControllerBridge

_BRIDGE = SNNControllerBridge()
_MODEL = LIFStepModel(_BRIDGE.tau_rc, _BRIDGE.tau_ref)


def _rate(current: float, tau_rc: float, tau_ref: float) -> float:
    """Return the rate of Abbott (1999, Eq. 1) for a current above threshold."""
    return 1.0 / (tau_ref - tau_rc * math.log(1.0 - 1.0 / current))


def test_the_decay_is_the_exact_solution_over_one_step() -> None:
    assert _MODEL.decay == pytest.approx(1.0 - math.exp(-0.1 / 20.0), rel=1e-12)
    assert _MODEL.refractory_steps == 20


@pytest.mark.parametrize("step", [0.0, -1e-4, 9e-6, math.nan, math.inf])
def test_a_step_below_the_shortest_is_refused(step: float) -> None:
    with pytest.raises(ValueError, match="at least 0.01 ms"):
        LIFStepModel(0.02, 0.002, step)


def test_a_step_that_hides_the_refractory_time_is_refused() -> None:
    with pytest.raises(ValueError, match="too long for the refractory time"):
        LIFStepModel(0.02, 0.002, 0.005)


def test_the_interval_is_the_refractory_time_and_the_charging_steps() -> None:
    """The voltage after ``k`` steps from rest is ``J * (1 - (1 - d) ** k)``."""
    currents = np.array([1.001, 1.2, 1.8, 40.0])
    first, second = _MODEL.first_two_spikes(currents, steps=10_000)

    charging = [
        next(k for k in range(1, 10_000) if j * (1.0 - (1.0 - _MODEL.decay) ** k) > 1.0)
        for j in currents
    ]
    assert list(first + 1) == charging
    assert list(second - first) == [20 + k for k in charging]


def test_a_neuron_below_threshold_never_fires() -> None:
    spikes = _MODEL.first_two_spikes(np.array([-3.0, 0.0, 0.9, 1.0]), steps=10_000)

    assert (spikes == -1).all()


def test_the_rates_are_those_of_lava() -> None:
    """Lava 0.10.0 ran the exported parameters for 10,000 steps on 2026-12-23.

    ``LIFRefractory`` in floating point fired with 26.3852 Hz and 54.6448 Hz.
    """
    currents = np.array([0.6, 0.9, 1.2, 1.8])
    parity = _MODEL.parity_with_rates(currents, _BRIDGE.lif_rate_estimate(currents))

    assert parity["simulated_rates_hz"] == pytest.approx(
        [0.0, 0.0, 26.3852, 54.6448], abs=1e-4
    )
    assert parity["passed"] is True
    assert parity["simulated_ms"] == pytest.approx(1000.0)
    assert parity["sample_count"] == 4


@settings(max_examples=40, deadline=None)
@given(
    current=st.floats(0.0, 100.0),
    tau_rc=st.floats(0.005, 0.1),
    tau_ref=st.floats(0.0005, 0.01),
)
def test_the_simulation_agrees_with_the_closed_form(
    current: float, tau_rc: float, tau_ref: float
) -> None:
    bridge = SNNControllerBridge(tau_rc=tau_rc, tau_ref=tau_ref)
    currents = np.array([current])

    parity = LIFStepModel(tau_rc, tau_ref).parity_with_rates(
        currents, bridge.lif_rate_estimate(currents)
    )

    assert parity["passed"] is True


@pytest.mark.parametrize(
    ("current", "rate"),
    [
        pytest.param(1.2, 0.0, id="fires, but the rate says silence"),
        pytest.param(0.9, 26.4, id="silent, but the rate says spikes"),
        pytest.param(1.2, _rate(1.2, 0.02, 1e-9), id="no refractory time"),
        pytest.param(1.2, _rate(1.2, 0.022, 0.002), id="another time constant"),
    ],
)
def test_rates_of_another_neuron_do_not_pass(current: float, rate: float) -> None:
    parity = _MODEL.parity_with_rates(np.array([current]), np.array([rate]))

    assert parity["passed"] is False
    assert parity["max_abs_rate_error_hz"] != 0.0


def test_a_single_spike_agrees_with_a_slow_rate_but_not_with_silence() -> None:
    """The neuron needs 0.7 s to its first spike and 1.4 s to its second."""
    model = LIFStepModel(1.0, 0.002, 1e-3)
    current = np.array([2.0])
    slow = np.array([_rate(2.0, 1.0, 0.002)])

    assert model.first_two_spikes(current, steps=1000)[1, 0] == -1
    assert model.parity_with_rates(current, slow)["passed"] is True
    assert model.parity_with_rates(current, np.zeros(1))["passed"] is False


def test_no_neuron_has_nothing_to_disagree_with() -> None:
    parity = _MODEL.parity_with_rates(np.zeros(0), np.zeros(0))

    assert parity["passed"] is True
    assert parity["max_abs_rate_error_hz"] == 0.0
    assert parity["simulated_rates_hz"] == []


def test_lava_gets_decays_per_step_and_the_current_as_bias() -> None:
    parameters = _MODEL.lava_parameters(1.8)

    assert parameters == {
        "du": 1.0,
        "dv": _MODEL.decay,
        "vth": 1.0,
        "bias_mant": 1.8 * _MODEL.decay,
        "refractory_period": 20,
    }
    assert 0.0 < parameters["dv"] < 1.0


def test_pynn_gets_the_same_neuron_in_electrical_units() -> None:
    """The current that just reaches the threshold is the normalised current 1."""
    cell = _MODEL.pynn_parameters(1.0)

    steady_state = cell["v_rest"] + cell["i_offset"] * cell["tau_m"] / cell["cm"]
    assert steady_state == pytest.approx(cell["v_thresh"])
    assert cell["v_reset"] == cell["v_rest"]
    assert cell["tau_m"] == pytest.approx(20.0)
    assert cell["tau_refrac"] == pytest.approx(2.0)
    assert _MODEL.pynn_parameters(1.8)["i_offset"] == pytest.approx(1.35)
