# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — tests for the QueueWaves coherence measures

"""Coherence of a window and the agreement that independent signals reach."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_phase_orchestrator.apps.queuewaves.coherence import (
    GroupCoherence,
    group_coherence,
    group_field,
    locking_value,
    remove_trend,
    signal_phases,
    unit_phasors,
)
from tests.queuewaves_signals import slow_noise

FloatArray = NDArray[np.float64]


def _phasors(signals: FloatArray) -> NDArray[np.complex128]:
    rest = remove_trend(signals)
    return unit_phasors(signal_phases(rest), np.any(rest != 0.0, axis=1))


def _coherence(signals: FloatArray) -> GroupCoherence:
    return group_coherence(_phasors(signals))


def test_the_trend_and_the_mean_are_removed() -> None:
    time = np.arange(32.0)
    wave = np.sin(time)
    rest = remove_trend(np.stack([wave, wave + 7.0 - 3.0 * time]))
    np.testing.assert_allclose(rest[0], rest[1], atol=1e-12)
    assert abs(rest[0].mean()) < 1e-12
    assert abs(rest[0] @ time) < 1e-9


@pytest.mark.parametrize("size", [1e-12, 1.0, 1e12])
def test_a_line_carries_no_phase(size: float) -> None:
    """What rounding leaves of a constant or a line is no signal."""
    time = np.arange(32.0)
    lines = size * np.stack([np.full(32, 0.1), 0.1 + 0.3 * time])
    np.testing.assert_array_equal(remove_trend(lines), np.zeros((2, 32)))


def test_samples_without_a_finite_mean_are_refused() -> None:
    with pytest.raises(ValueError, match="signal must have a finite mean"):
        remove_trend(np.full((1, 16), 1.7e308))


def test_phases_of_a_wave_advance_with_its_frequency() -> None:
    time = np.arange(64.0)
    phases = signal_phases(np.cos(2.0 * np.pi * time / 16.0)[None, :])
    assert np.all((phases >= 0.0) & (phases < 2.0 * np.pi))
    np.testing.assert_allclose(np.diff(np.unwrap(phases[0])), np.pi / 8.0, atol=1e-9)


def test_phasors_have_mean_zero_and_mean_square_one() -> None:
    rng = np.random.default_rng(1)
    phases = rng.normal(np.pi, 0.4, (3, 40))
    phasors = unit_phasors(phases, np.array([True, False, True]))
    np.testing.assert_allclose(phasors.mean(axis=1), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.mean(np.abs(phasors) ** 2, axis=1), [1.0, 0.0, 1.0])


def test_a_phase_that_stands_still_gives_no_phasor() -> None:
    phasors = unit_phasors(np.full((1, 20), 2.0), np.array([True]))
    np.testing.assert_array_equal(phasors, 0.0)


@pytest.mark.parametrize("n", [2, 3, 7])
def test_one_common_signal_is_complete_coherence(n: int) -> None:
    rng = np.random.default_rng(n)
    common = slow_noise(rng, 1, 64, 0.5)
    result = _coherence(np.arange(1.0, n + 1.0)[:, None] * common + 3.0)
    assert result.value == pytest.approx(1.0)
    np.testing.assert_allclose(result.members, 1.0)


def test_opposite_signals_are_no_coherence() -> None:
    signal = slow_noise(np.random.default_rng(2), 1, 64, 0.5)
    result = _coherence(np.concatenate([signal, -signal]))
    assert result.value == 0.0
    np.testing.assert_array_equal(result.members, 0.0)


def test_the_value_is_the_mean_correlation_of_the_pairs() -> None:
    phasors = _phasors(slow_noise(np.random.default_rng(3), 5, 64, 0.9))
    phasors[:] += 0.8 * phasors[0]
    phasors /= np.sqrt(np.mean(np.abs(phasors) ** 2, axis=1, keepdims=True))
    result = group_coherence(phasors)
    pairs = (phasors @ phasors.conj().T).real / 64.0
    others = ~np.eye(5, dtype=bool)
    assert result.value**2 == pytest.approx(pairs[others].mean())
    shares = [pairs[i][others[i]].mean() for i in range(5)]
    np.testing.assert_allclose(result.members**2, np.clip(shares, 0.0, 1.0))


@pytest.mark.parametrize("moving", [0, 1])
def test_a_group_with_less_than_two_moving_signals_has_none(moving: int) -> None:
    signals = np.ones((3, 32))
    signals[:moving] = slow_noise(np.random.default_rng(4), moving, 32, 0.0)
    result = _coherence(signals)
    assert (result.value, result.deviation) == (0.0, 0.0)
    np.testing.assert_array_equal(result.members, np.zeros(3))
    np.testing.assert_array_equal(
        group_coherence(np.zeros((0, 32), complex)).members, []
    )


def test_idle_services_do_not_agree_at_rest() -> None:
    """Rare spikes leave independent services near one phase for many samples."""
    rng = np.random.default_rng(8)
    raw, centred = [], []
    for _ in range(600):
        rest = remove_trend(rng.poisson(0.05, (2, 64)).astype(np.float64))
        if np.all(np.any(rest != 0.0, axis=1)):
            phases = signal_phases(rest)
            turns = np.exp(1j * phases)
            phasors = unit_phasors(phases, np.array([True, True]))
            raw.append(np.mean(turns[0] * turns[1].conj()).real)
            centred.append(np.mean(phasors[0] * phasors[1].conj()).real)
    assert len(raw) > 500
    assert np.mean(raw) > 0.2
    assert abs(np.mean(centred)) < 0.05


@pytest.mark.parametrize("memory", [0.0, 0.8])
@pytest.mark.parametrize("n", [2, 4])
def test_the_deviation_is_the_spread_of_independent_signals(
    n: int, memory: float
) -> None:
    """The formula agrees with the spread over many windows within a quarter."""
    rng = np.random.default_rng(5)
    means, deviations = [], []
    for _ in range(1500):
        phasors = _phasors(slow_noise(rng, n, 64, memory))
        field = np.mean(np.abs(phasors.sum(axis=0)) ** 2)
        means.append((field - n) / (n * (n - 1)))
        deviations.append(group_coherence(phasors).deviation)
    assert abs(np.mean(means)) < 0.03
    assert np.sqrt(np.mean(np.square(deviations))) == pytest.approx(
        np.std(means), rel=0.25
    )


def test_the_limit_grows_with_the_number_of_deviations() -> None:
    result = GroupCoherence(0.5, 0.09, np.zeros(2))
    assert result.limit(0.0) == 0.0
    assert result.limit(4.0) == pytest.approx(0.6)


def test_locking_ignores_a_constant_lag() -> None:
    signal = slow_noise(np.random.default_rng(6), 1, 66, 0.9)
    lagged = np.concatenate([signal[:, 2:], signal[:, :-2]])
    phasors = _phasors(lagged)
    fields = [group_field(row[None, :]) for row in phasors]
    assert locking_value(fields[0], fields[0]) == pytest.approx(1.0)
    turned = locking_value(fields[0], fields[0] * np.exp(0.7j))
    assert turned == pytest.approx(1.0)
    assert 0.3 < locking_value(fields[0], fields[1]) < 1.0


def test_a_field_without_a_moving_signal_locks_with_nothing() -> None:
    still = group_field(np.zeros((2, 32), dtype=np.complex128))
    moving = group_field(_phasors(slow_noise(np.random.default_rng(7), 2, 32, 0.0)))
    np.testing.assert_array_equal(still, 0.0)
    assert locking_value(still, moving) == 0.0
