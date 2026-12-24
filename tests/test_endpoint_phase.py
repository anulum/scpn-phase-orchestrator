# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — phase of a rhythm at the newest sample

"""The phase at the end of a window against rhythms of known phase."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from scipy.signal import hilbert

from scpn_phase_orchestrator.oscillators.endpoint_phase import (
    MIN_PERIODS,
    endpoint_phase,
    validate_band,
)

_RATE = 250.0
_ALPHA = (8.0, 12.0)
_CENTRE = math.sqrt(8.0 * 12.0)


def _rhythm(hertz: float, phase: float, size: int = 500) -> NDArray[np.float64]:
    """Return a cosine that has the phase at its last sample."""
    seconds = (np.arange(size) - (size - 1)) / _RATE
    return np.cos(2.0 * np.pi * hertz * seconds + phase)


def _error(measured: float, phase: float) -> float:
    """Return the distance of two phases on the circle."""
    return abs(math.remainder(measured - phase, 2.0 * math.pi))


@given(phase=st.floats(0.0, 2.0 * math.pi), offset=st.floats(-50.0, 50.0))
@settings(max_examples=60, deadline=None)
def test_a_rhythm_in_the_centre_has_its_phase_despite_an_offset(
    phase: float, offset: float
) -> None:
    measured = endpoint_phase(offset + _rhythm(_CENTRE, phase), _RATE, _ALPHA)

    assert 0.0 <= measured < 2.0 * math.pi
    assert _error(measured, phase) < 0.2


@pytest.mark.parametrize("band", [(4.0, 8.0), (8.0, 12.0), (30.0, 45.0)])
def test_the_error_keeps_to_the_documented_limits(band: tuple[float, float]) -> None:
    """0.3 rad at the geometric centre of the band and 1.3 rad at its edges."""
    centre = math.sqrt(band[0] * band[1])
    limits = {band[0]: 1.3, centre: 0.3, band[1]: 1.3}
    shortest = math.ceil(MIN_PERIODS * _RATE / band[0])
    for size in range(shortest, 3 * shortest, max(1, shortest // 5)):
        for hertz, limit in limits.items():
            for phase in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False):
                measured = endpoint_phase(_rhythm(hertz, phase, size), _RATE, band)
                assert _error(measured, phase) < limit


def test_mains_hum_and_noise_disturb_it_less_than_the_plain_transform() -> None:
    generator = np.random.default_rng(3)
    corrected, plain = [], []
    for phase in np.linspace(0.0, 2.0 * np.pi, 200, endpoint=False):
        signal = 1.0 + _rhythm(10.3, phase) + _rhythm(50.0, 1.0)
        signal += 0.7 * generator.standard_normal(signal.size)
        corrected.append(_error(endpoint_phase(signal, _RATE, _ALPHA), phase))
        plain.append(_error(float(np.angle(hilbert(signal)[-1])), phase))

    assert np.sqrt(np.mean(np.square(corrected))) < 0.45
    assert np.sqrt(np.mean(np.square(plain))) > 1.0


def test_two_periods_of_the_lowest_frequency_are_enough() -> None:
    size = math.ceil(MIN_PERIODS * _RATE / _ALPHA[0])

    measured = endpoint_phase(_rhythm(_CENTRE, 1.0, size), _RATE, _ALPHA)
    assert _error(measured, 1.0) < 0.3
    with pytest.raises(ValueError, match="2 periods"):
        endpoint_phase(_rhythm(_CENTRE, 1.0, size - 1), _RATE, _ALPHA)


@pytest.mark.parametrize(
    "signal",
    [
        pytest.param(np.zeros(500), id="silence"),
        pytest.param(np.full(500, 4.2e4), id="an offset alone"),
        pytest.param(np.full(500, 1e308), id="overflow"),
    ],
)
@pytest.mark.filterwarnings("ignore:.*encountered in:RuntimeWarning")
def test_a_signal_without_the_rhythm_has_no_phase(signal: NDArray[np.float64]) -> None:
    with pytest.raises(ValueError, match="nothing measurable in the band"):
        endpoint_phase(signal, _RATE, _ALPHA)


@pytest.mark.parametrize(
    "signal", [np.zeros((2, 500)), np.append(np.zeros(499), np.nan)]
)
def test_a_signal_that_is_not_a_finite_series_is_refused(
    signal: NDArray[np.float64],
) -> None:
    with pytest.raises(ValueError, match="one-dimensional and finite"):
        endpoint_phase(signal, _RATE, _ALPHA)


@pytest.mark.parametrize("rate", [24.0, 0.0, -250.0, math.nan, math.inf])
def test_a_band_that_the_rate_cannot_carry_is_refused(rate: float) -> None:
    with pytest.raises(ValueError, match="half of the sample rate"):
        endpoint_phase(_rhythm(10.0, 0.0), rate, _ALPHA)


def test_a_band_is_returned_as_floats() -> None:
    assert validate_band((8, 12)) == (8.0, 12.0)


@pytest.mark.parametrize(
    "band", [(12.0, 8.0), (8.0, 8.0), (0.0, 8.0), (8.0, math.inf), (math.nan, 8.0)]
)
def test_a_band_without_a_width_is_refused(band: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="0 < low < high"):
        validate_band(band)


@pytest.mark.parametrize("band", ["ab", (8.0,), [8.0, 12.0], (False, 12.0), ("8", 12)])
def test_a_band_that_is_not_a_pair_of_numbers_is_refused(
    band: tuple[float, float],
) -> None:
    with pytest.raises(ValueError, match="pair of frequencies"):
        validate_band(band)
