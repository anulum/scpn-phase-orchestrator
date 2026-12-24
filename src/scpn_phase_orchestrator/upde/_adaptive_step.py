# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Step-size control of the adaptive integrator

"""Cover one outer time step with error-controlled Dormand-Prince substeps.

The dense, sparse and Stuart-Landau engines and the reference kernel share this
control. The caller supplies one trial of the embedded pair; the function here
chooses the substeps so that together they last exactly one outer step.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

__all__ = ["MAX_TRIALS", "cover_interval"]

FloatArray: TypeAlias = NDArray[np.float64]
EmbeddedTrial: TypeAlias = Callable[[FloatArray, float], tuple[FloatArray, FloatArray]]

MAX_TRIALS = 100_000


def cover_interval(
    trial: EmbeddedTrial,
    state: FloatArray,
    interval: float,
    proposal: float,
    atol: float,
    rtol: float,
) -> tuple[FloatArray, float]:
    """Advance ``state`` by exactly ``interval``.

    Parameters
    ----------
    trial : Callable[[FloatArray, float], tuple[FloatArray, FloatArray]]
        Returns the fifth-order and the fourth-order state after one substep
        of the given length from the given state.
    state : FloatArray
        State at the start of the outer step. It is not changed.
    interval : float
        Positive length of the outer step.
    proposal : float
        Positive length of the first substep, as an earlier call returned it.
    atol, rtol : float
        Positive absolute and relative error tolerances.

    Returns
    -------
    tuple[FloatArray, float]
        The state at the end of the outer step and the proposed length of the
        next substep, which is never longer than ``interval``.

    Raises
    ------
    ValueError
        If a trial is not finite, or if the tolerance cannot be met with
        ``MAX_TRIALS`` substeps, or only by one too short to advance the time.
    """
    size = proposal
    remaining = interval
    for _ in range(MAX_TRIALS):
        step = min(size, remaining)
        with np.errstate(over="ignore", invalid="ignore"):
            fifth, fourth = trial(state, step)
            scale = atol + rtol * np.maximum(np.abs(state), np.abs(fifth))
            error = float(np.max(np.abs(fifth - fourth) / scale))
        if not math.isfinite(error):
            raise ValueError("adaptive step produced NaN/Inf")
        if error > 1.0:
            size = step * max(0.2, 0.9 * error**-0.25)
            if remaining - size == remaining:
                break
            continue
        state = fifth
        remaining -= step
        grown = step * (min(5.0, 0.9 * error**-0.2) if error > 0.0 else 5.0)
        # The end of the interval may have cut this substep: keep the longer proposal.
        size = min(max(size, grown) if step < size else grown, interval)
        if remaining <= 0.0:
            return state, size
    raise ValueError("adaptive step cannot meet the tolerance")
