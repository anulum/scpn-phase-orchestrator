# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — QueueWaves coherence of measured signals

"""Phase coherence of service signals over one window, and its chance level.

Two services that have nothing to do with each other still agree by chance, the
more so the fewer samples there are and the slower their signals change. The
coherence of a group therefore comes with the size that it reaches by chance,
taken from the memory of the signals themselves (Bartlett's formula for the
variance of the correlation of two independent series).

The coherence of a group is the mean correlation of its pairs. Unlike the order
parameter of a single moment it does not grow when the group is small: it is zero
on average for independent services, whether there are two or twenty.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator.upde._phase_wrap import wrap_phases

__all__ = [
    "GroupCoherence",
    "group_coherence",
    "group_field",
    "locking_value",
    "remove_trend",
    "signal_phases",
    "unit_phasors",
]

FloatArray: TypeAlias = NDArray[np.float64]
ComplexArray: TypeAlias = NDArray[np.complex128]

_FLAT = 1e-9
"""A signal that varies by less than this share of its size carries no phase."""


@dataclass(frozen=True)
class GroupCoherence:
    """How far the signals of a group move together over one window.

    ``value`` is the root of the mean correlation of all pairs, zero for a group
    that disagrees or has fewer than two moving signals. ``deviation`` is the
    standard deviation of that mean correlation for independent signals with the
    same memory. ``members`` holds the same root for each signal against the rest
    of its group.
    """

    value: float
    deviation: float
    members: FloatArray

    def limit(self, sigma: float) -> float:
        """Return the value that chance exceeds at ``sigma`` standard deviations.

        Parameters
        ----------
        sigma : float
            Number of standard deviations, at least zero.

        Returns
        -------
        float
            The limit on the scale of ``value``. It is above one when the window
            is too short to tell agreement from chance.
        """
        return float(np.sqrt(sigma * self.deviation))


def remove_trend(signals: FloatArray) -> FloatArray:
    """Return the signals without their mean and straight trend.

    Parameters
    ----------
    signals : FloatArray
        Signals on one time axis, shape ``(n, samples)``.

    Returns
    -------
    FloatArray
        The remainders. A signal that varies by rounding only becomes zero.

    Raises
    ------
    ValueError
        If the samples are too large for their mean to be finite.
    """
    time = np.arange(signals.shape[1], dtype=np.float64)
    time -= time.mean()
    with np.errstate(over="ignore", invalid="ignore"):
        rest = signals - signals.mean(axis=1, keepdims=True)
        rest = rest - np.outer(rest @ time / (time @ time), time)
        size = np.abs(signals).max(axis=1)
        flat = np.abs(rest).max(axis=1) <= _FLAT * size
    if not np.all(np.isfinite(rest)):
        raise ValueError("signal must have a finite mean; reduce signal magnitude")
    rest[flat] = 0.0
    return np.asarray(rest, dtype=np.float64)


def signal_phases(rest: FloatArray) -> FloatArray:
    """Return the instantaneous phase of each signal at each sample.

    Parameters
    ----------
    rest : FloatArray
        Signals without mean and trend, shape ``(n, samples)``.

    Returns
    -------
    FloatArray
        Phases in radians in ``[0, 2π)`` from the analytic signal.
    """
    from scipy.signal import hilbert

    return wrap_phases(np.angle(hilbert(rest, axis=1)))


def unit_phasors(phases: FloatArray, moving: NDArray[np.bool_]) -> ComplexArray:
    """Return the phases as phasors with mean zero and mean square one.

    Services that are idle but for rare spikes spend many samples near one phase.
    Without the mean removed they would agree at rest.

    Parameters
    ----------
    phases : FloatArray
        Phases in radians, shape ``(n, samples)``.
    moving : NDArray[np.bool_]
        Which rows carry a phase, shape ``(n,)``. The others become zero.

    Returns
    -------
    ComplexArray
        Phasors, shape ``(n, samples)``.
    """
    phasors = np.exp(1j * phases)
    phasors -= phasors.mean(axis=1, keepdims=True)
    size = np.sqrt(np.mean(np.abs(phasors) ** 2, axis=1))
    usable = moving & (size > _FLAT)
    phasors[~usable] = 0.0
    phasors[usable] /= size[usable, None]
    return phasors


def group_coherence(phasors: ComplexArray) -> GroupCoherence:
    """Return how far the signals of one group move together.

    Parameters
    ----------
    phasors : ComplexArray
        Phasors of the group from :func:`unit_phasors`, shape ``(n, samples)``.

    Returns
    -------
    GroupCoherence
        The coherence, its deviation by chance and the share of each signal.
    """
    n, samples = phasors.shape
    moving = np.any(phasors != 0.0, axis=1)
    count = int(moving.sum())
    members = np.zeros(n, dtype=np.float64)
    if count < 2:
        return GroupCoherence(0.0, 0.0, members)
    field = phasors.sum(axis=0)
    own = np.mean((phasors[moving] * np.conj(field)).real, axis=1)
    pairs = (own - 1.0) / (count - 1)
    members[moving] = np.sqrt(np.clip(pairs, 0.0, 1.0))
    mean = float(np.clip(pairs.mean(), 0.0, 1.0))
    memory = _memory(phasors[moving])
    weight = _inverse_overlap(samples)
    shared = np.abs(memory.sum(axis=0)) ** 2 - np.sum(np.abs(memory) ** 2, axis=0)
    variance = max(float(np.sum(shared * weight)), 0.0) / (4.0 * samples**2)
    deviation = float(np.sqrt(variance)) / (count * (count - 1) / 2.0)
    return GroupCoherence(float(np.sqrt(mean)), deviation, members)


def group_field(phasors: ComplexArray) -> ComplexArray:
    """Return the phasors of the mean field of a group, shape ``(samples,)``.

    Parameters
    ----------
    phasors : ComplexArray
        Phasors of the group from :func:`unit_phasors`, shape ``(n, samples)``.

    Returns
    -------
    ComplexArray
        Phasors with mean zero and mean square one, or zeros for a group in which
        no signal moves.
    """
    field = phasors.sum(axis=0, keepdims=True)
    moving = np.any(field != 0.0, axis=1)
    return np.asarray(unit_phasors(np.angle(field), moving)[0])


def locking_value(first: ComplexArray, second: ComplexArray) -> float:
    """Return the phase-locking value of two groups.

    Parameters
    ----------
    first, second : ComplexArray
        Mean fields from :func:`group_field`, shape ``(samples,)``.

    Returns
    -------
    float
        The size of the mean phase relation in ``[0, 1]``. A lag that stays the
        same does not lower it, so two groups that swing with one period are
        always locked.
    """
    return min(float(np.abs(np.mean(first * np.conj(second)))), 1.0)


def _memory(phasors: ComplexArray) -> ComplexArray:
    """Return the sums of ``z(t + k) z*(t)`` for every lag that the window has."""
    samples = phasors.shape[1]
    power = np.abs(np.fft.fft(phasors, 2 * samples, axis=1)) ** 2
    sums = np.fft.ifft(power, axis=1)
    return np.concatenate([sums[:, samples + 1 :], sums[:, :samples]], axis=1)


def _inverse_overlap(samples: int) -> FloatArray:
    """Return one over the number of sample pairs behind each lag."""
    lags = np.arange(1 - samples, samples, dtype=np.float64)
    return np.asarray(1.0 / (samples - np.abs(lags)))
