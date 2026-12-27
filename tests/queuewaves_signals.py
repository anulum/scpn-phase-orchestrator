# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — signals of healthy and failing services

"""Seeded service signals for the tests of QueueWaves."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def slow_noise(
    rng: np.random.Generator, n: int, samples: int, memory: float
) -> FloatArray:
    """Return independent noise in which each sample keeps a share of the last one."""
    noise = rng.normal(size=(n, samples + 200))
    for step in range(1, noise.shape[1]):
        noise[:, step] += memory * noise[:, step - 1]
    return np.asarray(noise[:, 200:] * np.sqrt(1.0 - memory**2))


def common_bursts(rng: np.random.Generator, n: int, samples: int) -> FloatArray:
    """Return error rates that rise fourfold together, about once in 12 samples.

    Each value is the mean of four scrapes, as ``rate(errors[1m])`` gives it.
    """
    burst = rng.random(samples + 3) < 1.0 / 12.0
    active = np.convolve(burst, np.ones(3), "full")[: samples + 3] > 0
    counts = rng.poisson(np.where(active, 8.0, 2.0), (n, samples + 3))
    window = np.ones(4) / 4.0
    return np.array([np.convolve(row, window, "valid") for row in counts])
