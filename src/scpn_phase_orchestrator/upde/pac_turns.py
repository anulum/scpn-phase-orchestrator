# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — phase-amplitude coupling over whole turns

"""Phase-amplitude coupling of running oscillators, measured over whole turns.

The modulation index compares the mean amplitude in each part of the phase circle
(Tort et al. 2010, J. Neurophysiol. 104, 1195). Over a short window a phase covers a
few parts only, the empty ones count as amplitude zero, and the index comes out near
1 whatever the signal does. The tracker therefore gives an index only after a phase
went round the whole circle and left a sample in every part, however many steps that
takes, and says that it knows nothing before.
"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator.upde.pac import modulation_index

__all__ = ["WholeTurnCoupling"]

FloatArray: TypeAlias = NDArray[np.float64]

_TWO_PI = 2.0 * np.pi


class WholeTurnCoupling:
    """Coupling between the phase and the amplitude of each oscillator.

    An index counts until the oscillator has finished the next measurement, or has
    needed more than twice as many steps for it as for the last one: a phase that
    stopped says nothing about the present any more.

    Parameters
    ----------
    n_oscillators : int
        Number of oscillators, at least one.
    n_bins : int
        Number of equal parts of the phase circle, at least two.
    """

    def __init__(self, n_oscillators: int, n_bins: int = 18) -> None:
        if n_oscillators < 1 or n_bins < 2:
            raise ValueError("at least one oscillator and two bins are needed")
        shape = (n_oscillators, n_bins)
        self._n_bins = n_bins
        self._centres = (np.arange(n_bins) + 0.5) * _TWO_PI / n_bins
        self._sums = np.zeros(shape)
        self._counts = np.zeros(shape, dtype=np.int64)
        self._turned = np.zeros(n_oscillators)
        self._steps = np.zeros(n_oscillators, dtype=np.int64)
        self._valid_for = np.zeros(n_oscillators, dtype=np.int64)
        self._index = np.zeros(n_oscillators)
        self._last: FloatArray | None = None

    def update(self, phases: FloatArray, amplitudes: FloatArray) -> float | None:
        """Take one step and return the largest known index.

        Parameters
        ----------
        phases : FloatArray
            Phase of each oscillator in radians. Between two steps it has to move by
            less than half a turn.
        amplitudes : FloatArray
            Amplitude of each oscillator, not negative.

        Returns
        -------
        float | None
            The largest modulation index among the oscillators with a known one, in
            ``[0, 1]``, or ``None`` if there is none.
        """
        phases = np.mod(phases, _TWO_PI)
        if self._last is not None:
            self._turned += np.mod(phases - self._last + np.pi, _TWO_PI) - np.pi
        self._last = phases
        bins = np.minimum(
            (phases * self._n_bins / _TWO_PI).astype(np.int64), self._n_bins - 1
        )
        each = np.arange(phases.size)
        self._sums[each, bins] += amplitudes
        self._counts[each, bins] += 1
        self._steps += 1
        round_once = np.abs(self._turned) >= _TWO_PI
        for one in np.flatnonzero(round_once & np.all(self._counts > 0, axis=1)):
            self._finish(int(one))
        known = self._steps <= self._valid_for
        return float(np.max(self._index[known])) if np.any(known) else None

    def _finish(self, one: int) -> None:
        """Compute the index of one oscillator and begin its next measurement."""
        means = self._sums[one] / self._counts[one]
        self._index[one] = modulation_index(self._centres, means, self._n_bins)
        self._valid_for[one] = 2 * self._steps[one]
        self._sums[one] = 0.0
        self._counts[one] = 0
        self._turned[one] = 0.0
        self._steps[one] = 0
