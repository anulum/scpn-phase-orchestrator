# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — LIF neuron in time steps for simulator handoff

"""The leaky integrate-and-fire neuron of the SNN bridge in time steps.

The bridge estimates firing rates with the closed form of Abbott (1999, Eq. 1).
A spiking simulator needs the same neuron as a recurrence over steps. This
module holds that recurrence, translates it into the parameters of Lava and
PyNN, and compares its firing with the closed form.

Voltage and current are normalised: rest and reset are 0 and the threshold is 1.
Between two spikes the membrane follows ``tau_rc * dv/dt = J - v``. Its exact
solution over a step of length ``dt`` is ``v * (1 - d) + J * d`` with
``d = 1 - exp(-dt / tau_rc)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import expm1, isfinite
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

__all__ = ["LIFStepModel"]

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]

_SHORTEST_STEP_S = 1e-5
_SIMULATED_S = 1.0
# The threshold is crossed inside a step (up to one step late), and the
# refractory time is rounded to whole steps (up to half a step).
_INTERVAL_TOLERANCE_STEPS = 1.5

# PyNN's IF_curr_exp has electrical units. A linear scale maps the normalised
# neuron onto them without a change of its spike times, so any choice serves;
# these are the defaults of the cell.
_CAPACITANCE_NF = 1.0
_REST_MV = -65.0
_THRESHOLD_MV = -50.0


@dataclass(frozen=True)
class LIFStepModel:
    """A normalised LIF neuron that advances in steps of ``time_step_s``.

    Parameters
    ----------
    tau_rc : float
        Membrane time constant in seconds.
    tau_ref : float
        Refractory time in seconds.
    time_step_s : float
        Length of a step in seconds, at least 0.01 ms.

    Raises
    ------
    ValueError
        If the step is shorter than 0.01 ms or too long to resolve ``tau_ref``.
    """

    tau_rc: float
    tau_ref: float
    time_step_s: float = 1e-4

    def __post_init__(self) -> None:
        """Refuse a step in which the neuron cannot be represented."""
        if not isfinite(self.time_step_s) or self.time_step_s < _SHORTEST_STEP_S:
            raise ValueError("the time step must be at least 0.01 ms")
        if self.refractory_steps < 1:
            raise ValueError("the time step is too long for the refractory time")

    @property
    def decay(self) -> float:
        """Fraction of the way to the input current that the voltage makes per step.

        Returns
        -------
        float
            ``1 - exp(-time_step_s / tau_rc)``, between 0 and 1.
        """
        return -expm1(-self.time_step_s / self.tau_rc)

    @property
    def refractory_steps(self) -> int:
        """Refractory time in whole steps.

        Returns
        -------
        int
            ``tau_ref`` divided by the step, rounded to the nearest integer.
        """
        return round(self.tau_ref / self.time_step_s)

    def first_two_spikes(self, currents: FloatArray, *, steps: int) -> IntArray:
        """Simulate one neuron per current and return its first two spikes.

        The neuron starts at rest and its input is constant, so the interval
        between these two spikes repeats for ever.

        Parameters
        ----------
        currents : FloatArray
            Normalised input current of every neuron.
        steps : int
            Number of steps after which the simulation ends.

        Returns
        -------
        IntArray
            Two rows with the step of the first and of the second spike, and
            -1 for a spike that did not come.
        """
        voltage = np.zeros(currents.size)
        open_from = np.zeros(currents.size, dtype=np.int64)
        spikes = np.full((2, currents.size), -1, dtype=np.int64)
        decay = self.decay
        for step in range(steps):
            integrates = open_from <= step
            voltage[integrates] = (
                voltage[integrates] * (1.0 - decay) + currents[integrates] * decay
            )
            fires = voltage > 1.0
            if fires.any():
                voltage[fires] = 0.0
                open_from[fires] = step + 1 + self.refractory_steps
                spikes[1, fires & (spikes[0] >= 0) & (spikes[1] < 0)] = step
                spikes[0, fires & (spikes[0] < 0)] = step
                if (spikes[1] >= 0).all():
                    break
        return spikes

    def parity_with_rates(
        self, currents: FloatArray, rates_hz: FloatArray
    ) -> dict[str, object]:
        """Compare one second of this neuron with firing rates in closed form.

        Two rates agree if their intervals differ by at most 1.5 steps. A neuron
        that fires fewer than two times agrees with a rate too low for a second
        spike in the simulated time, and without any spike with the rate 0.

        Parameters
        ----------
        currents : FloatArray
            Normalised input current of every neuron.
        rates_hz : FloatArray
            Rates in Hz to compare with, one per current.

        Returns
        -------
        dict[str, object]
            The simulated rates, the largest deviation and the verdict.
        """
        steps = round(_SIMULATED_S / self.time_step_s)
        first, second = self.first_two_spikes(currents, steps=steps)
        twice = second >= 0
        interval = np.where(twice, second - first, np.inf)
        simulated = 1.0 / (interval * self.time_step_s)
        with np.errstate(divide="ignore"):
            expected = 1.0 / (rates_hz * self.time_step_s)
        too_slow = (2.0 * expected > steps - 2.0 * _INTERVAL_TOLERANCE_STEPS) & (
            (rates_hz > 0.0) | (first < 0)
        )
        near = np.abs(second - first - expected) <= _INTERVAL_TOLERANCE_STEPS
        return {
            "engine": "numpy_lif_steps",
            "reference": "abbott_1999_rate",
            "passed": bool(np.where(twice, near, too_slow).all()),
            "simulated_rates_hz": [float(rate) for rate in simulated],
            "max_abs_rate_error_hz": float(
                np.max(np.abs(simulated - rates_hz), initial=0.0)
            ),
            "interval_tolerance_steps": _INTERVAL_TOLERANCE_STEPS,
            "simulated_ms": steps * self.time_step_s * 1000.0,
            "sample_count": int(currents.size),
        }

    def lava_parameters(self, current: float) -> dict[str, float | int]:
        """Return the arguments of ``lava.proc.lif.process.LIFRefractory``.

        Parameters
        ----------
        current : float
            Normalised constant input current.

        Returns
        -------
        dict[str, float | int]
            Decays per step, threshold, bias and refractory period in steps.
        """
        return {
            # A synaptic input acts in its own step only: the model has no synapse.
            "du": 1.0,
            "dv": self.decay,
            "vth": 1.0,
            "bias_mant": current * self.decay,
            "refractory_period": self.refractory_steps,
        }

    def pynn_parameters(self, current: float) -> dict[str, float]:
        """Return the arguments of PyNN's ``IF_curr_exp`` cell.

        Parameters
        ----------
        current : float
            Normalised constant input current.

        Returns
        -------
        dict[str, float]
            Times in ms, voltages in mV, capacitance in nF and current in nA.
        """
        tau_m = self.tau_rc * 1000.0
        rheobase = (_THRESHOLD_MV - _REST_MV) * _CAPACITANCE_NF / tau_m
        return {
            "cm": _CAPACITANCE_NF,
            "tau_m": tau_m,
            "tau_refrac": self.tau_ref * 1000.0,
            "v_rest": _REST_MV,
            "v_reset": _REST_MV,
            "v_thresh": _THRESHOLD_MV,
            "i_offset": current * rheobase,
        }
