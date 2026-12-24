# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — phase of a rhythm at the newest sample

"""Phase of one rhythm at the end of a window of samples.

The discrete Hilbert transform treats a window as periodic. The jump between its
last and first sample distorts the phase most where a live signal needs it, at
the newest sample. The endpoint-corrected transform multiplies the spectrum of the
analytic signal by a causal band-pass filter, which moves the distortion to the
start of the window (Schreglmann et al. 2021, Nature Communications 12, 363).
The band also removes the offset and the noise outside the rhythm.
"""

from __future__ import annotations

import math
from numbers import Real

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, freqz

__all__ = ["MIN_PERIODS", "endpoint_phase", "validate_band"]

FloatArray = NDArray[np.float64]

#: Periods of the lowest frequency of the band that a window must hold.
MIN_PERIODS = 2.0

_FILTER_ORDER = 1


def validate_band(band_hz: tuple[float, float]) -> tuple[float, float]:
    """Return the band as two frequencies in hertz.

    Parameters
    ----------
    band_hz : tuple[float, float]
        Lowest and highest frequency of the rhythm.

    Returns
    -------
    tuple[float, float]
        The same frequencies as Python floats.

    Raises
    ------
    ValueError
        If the band is not a pair of finite numbers with ``0 < low < high``.
    """
    if (
        not isinstance(band_hz, tuple)
        or len(band_hz) != 2
        or any(isinstance(edge, bool) or not isinstance(edge, Real) for edge in band_hz)
    ):
        raise ValueError("band_hz must be a pair of frequencies")
    low, high = (float(edge) for edge in band_hz)
    if not (math.isfinite(high) and 0.0 < low < high):
        raise ValueError("band_hz must be finite with 0 < low < high")
    return low, high


def endpoint_phase(
    signal: FloatArray, sample_rate_hz: float, band_hz: tuple[float, float]
) -> float:
    """Return the phase of the rhythm at the last sample.

    The phase is that of a cosine: zero at a maximum of the rhythm. The filter shifts
    a rhythm away from the centre of the band. For a clean rhythm and bands up to an
    octave wide the measured error is at most 0.3 rad at the geometric centre of the
    band and 1.3 rad at its edges, so choose a band around the expected rhythm.

    Parameters
    ----------
    signal : NDArray[np.float64]
        Samples at equal intervals, the newest last.
    sample_rate_hz : float
        Samples per second.
    band_hz : tuple[float, float]
        Lowest and highest frequency of the rhythm, below half the sample rate.

    Returns
    -------
    float
        Phase in ``[0, 2 * pi)``.

    Raises
    ------
    ValueError
        If the signal is not one-dimensional and finite, the window holds fewer than
        ``MIN_PERIODS`` periods of the lowest frequency, the band does not fit the
        sample rate, or the signal has nothing measurable in the band.
    """
    low, high = validate_band(band_hz)
    if not (math.isfinite(sample_rate_hz) and high < sample_rate_hz / 2.0):
        raise ValueError("band_hz must lie below half of the sample rate")
    samples = np.asarray(signal, dtype=np.float64)
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("signal must be one-dimensional and finite")
    if samples.size * low < MIN_PERIODS * sample_rate_hz:
        raise ValueError(
            f"signal must hold {MIN_PERIODS:g} periods of the lowest frequency"
        )
    frequencies = np.fft.fftfreq(samples.size, 1.0 / sample_rate_hz)
    numerator, denominator = butter(
        _FILTER_ORDER, (low, high), btype="bandpass", fs=sample_rate_hz
    )
    _, response = freqz(numerator, denominator, worN=frequencies, fs=sample_rate_hz)
    positive = np.where(frequencies > 0.0, 2.0, 0.0)
    end = np.fft.ifft(np.fft.fft(samples) * positive * response)[-1]
    rounding = np.finfo(np.float64).eps * samples.size * np.abs(samples).max()
    if not rounding < abs(end) < math.inf:
        raise ValueError("signal has nothing measurable in the band")
    phase = float(np.angle(end)) % (2.0 * math.pi)
    return phase if phase < 2.0 * math.pi else 0.0
