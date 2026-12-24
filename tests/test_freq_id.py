# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Frequency ID tests

from __future__ import annotations

import numpy as np
import pytest

from scpn_phase_orchestrator.autotune.freq_id import (
    FrequencyResult,
    identify_frequencies,
)


def _multi_sine(freqs: list[float], fs: float, duration: float) -> np.ndarray:
    t = np.arange(0, duration, 1.0 / fs)
    return np.array([np.sin(2 * np.pi * f * t) for f in freqs])


class TestIdentifyFrequencies:
    def test_returns_result(self) -> None:
        data = _multi_sine([5.0, 10.0, 20.0], fs=200.0, duration=1.0)
        result = identify_frequencies(data, fs=200.0)
        assert isinstance(result, FrequencyResult)

    def test_frequencies_shape(self) -> None:
        data = _multi_sine([5.0, 10.0], fs=200.0, duration=1.0)
        result = identify_frequencies(data, fs=200.0)
        assert len(result.frequencies) > 0

    def test_layer_assignment_length(self) -> None:
        data = _multi_sine([5.0, 10.0, 15.0], fs=200.0, duration=1.0)
        result = identify_frequencies(data, fs=200.0)
        assert len(result.layer_assignment) == 3

    def test_too_short_raises(self) -> None:
        with pytest.raises(ValueError, match="3 time samples"):
            identify_frequencies(np.ones((2, 2)), fs=100.0)

    def test_n_modes_override(self) -> None:
        data = _multi_sine([5.0, 10.0], fs=200.0, duration=1.0)
        result = identify_frequencies(data, fs=200.0, n_modes=1)
        assert len(result.frequencies) == 1

    def test_amplitudes_positive(self) -> None:
        data = _multi_sine([5.0, 10.0], fs=200.0, duration=1.0)
        result = identify_frequencies(data, fs=200.0)
        assert np.all(result.amplitudes >= 0)

    def test_single_channel(self) -> None:
        t = np.arange(0, 1.0, 1.0 / 200.0)
        data = np.sin(2 * np.pi * 10.0 * t).reshape(1, -1)
        result = identify_frequencies(data, fs=200.0)
        assert len(result.layer_assignment) == 1


def _worst_error(
    freqs: list[float], fs: float, samples: int, noise: float, seed: int
) -> float:
    """Return the largest error of the frequency assigned to a channel."""
    rng = np.random.default_rng(seed)
    t = np.arange(samples) / fs
    data = np.array(
        [
            np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
            + noise * rng.normal(size=samples)
            for f in freqs
        ]
    )
    result = identify_frequencies(data, fs)
    assigned = result.frequencies[result.layer_assignment]
    return float(np.max(np.abs(assigned - freqs)))


class TestIdentifiedValues:
    """The values are the frequencies of the channels, not only finite numbers."""

    @pytest.mark.parametrize(
        ("freqs", "fs", "samples"),
        [
            ([10.0], 200.0, 200),
            ([5.0, 10.0, 20.0], 200.0, 200),
            ([9.0, 10.0, 11.0], 256.0, 1024),
        ],
    )
    def test_one_sine_in_each_channel(
        self, freqs: list[float], fs: float, samples: int
    ) -> None:
        """A sine without its cosine has a frequency; 0 Hz came out before."""
        assert _worst_error(freqs, fs, samples, noise=0.0, seed=0) < 1e-6

    @pytest.mark.parametrize("seed", range(5))
    def test_noise_moves_the_frequencies_little(self, seed: int) -> None:
        """Noise of half the amplitude moves them by less than half a resolution."""
        fs, samples = 256.0, 1024
        error = _worst_error([9.0, 10.0, 11.0], fs, samples, noise=0.5, seed=seed)
        assert error < 0.5 * fs / samples

    def test_offset_and_unit_of_a_channel_do_not_matter(self) -> None:
        """Every channel counts alike, whatever its offset and its unit are."""
        data = _multi_sine([9.0, 10.0, 20.0], fs=256.0, duration=4.0)
        moved = data * np.array([[1.0], [1e-9], [1e200]]) + np.array(
            [[1e3], [0.0], [1e201]]
        )
        result = identify_frequencies(moved, fs=256.0)
        assigned = result.frequencies[result.layer_assignment]
        np.testing.assert_allclose(assigned, [9.0, 10.0, 20.0], atol=1e-6)

    def test_a_constant_channel_adds_no_mode(self) -> None:
        """A sensor that stands still leaves the frequency of the others alone."""
        data = np.vstack([_multi_sine([10.0], 200.0, 1.0), np.full(200, 0.1)])
        result = identify_frequencies(data, fs=200.0)
        np.testing.assert_allclose(result.frequencies, [10.0, 10.0], atol=1e-6)

    def test_two_tones_in_one_channel_take_four_modes(self) -> None:
        """By default the stronger tone is kept, with four modes both are."""
        t = np.arange(1024) / 256.0
        data = np.sin(2 * np.pi * 10 * t) + 0.7 * np.sin(2 * np.pi * 40 * t)
        one = identify_frequencies(data, fs=256.0)
        both = identify_frequencies(data, fs=256.0, n_modes=4)
        np.testing.assert_allclose(one.frequencies, [10.0, 10.0], atol=0.1)
        found = np.sort(both.frequencies)
        np.testing.assert_allclose(found, [10.0, 10.0, 40.0, 40.0], atol=1e-6)

    def test_a_decaying_oscillation_has_its_growth_factor(self) -> None:
        """The amplitude is the factor by which a mode changes in one sample."""
        t = np.arange(400) / 200.0
        data = np.exp(-3.0 * t) * np.cos(2 * np.pi * 10 * t)
        result = identify_frequencies(data, fs=200.0, n_delays=2)
        np.testing.assert_allclose(result.frequencies, [10.0, 10.0], atol=0.02)
        np.testing.assert_allclose(result.amplitudes, np.exp(-3.0 / 200.0), atol=1e-3)

    def test_more_modes_than_the_data_have_are_not_made_up(self) -> None:
        """The number of modes ends at the numerical rank of the samples."""
        data = _multi_sine([5.0, 10.0], fs=200.0, duration=1.0)
        result = identify_frequencies(data, fs=200.0, n_modes=50)
        found = np.sort(result.frequencies)
        np.testing.assert_allclose(found, [5.0, 5.0, 10.0, 10.0], atol=1e-6)

    @pytest.mark.parametrize("n_delays", [0, -1, 200])
    def test_impossible_numbers_of_delays_are_refused(self, n_delays: int) -> None:
        """A state needs a sample, and one more sample to move to."""
        data = _multi_sine([10.0], fs=200.0, duration=1.0)
        with pytest.raises(ValueError, match="n_delays"):
            identify_frequencies(data, fs=200.0, n_delays=n_delays)


class TestFreqIdPipelineEndToEnd:
    """Full pipeline: signal → identify_frequencies → omegas → Engine → R → Regime."""

    def test_identified_freqs_drive_engine_regime(self) -> None:
        """identify_frequencies → omegas → UPDEEngine → R → RegimeManager."""
        from scpn_phase_orchestrator.monitor.boundaries import BoundaryState
        from scpn_phase_orchestrator.supervisor.regimes import RegimeManager
        from scpn_phase_orchestrator.upde.engine import UPDEEngine
        from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState
        from scpn_phase_orchestrator.upde.order_params import compute_order_parameter

        signal = _multi_sine([5.0, 10.0, 20.0], fs=200.0, duration=2.0)
        result = identify_frequencies(signal, fs=200.0)
        n = len(result.frequencies)
        assert n >= 1
        omegas = np.array(result.frequencies) * 2 * np.pi
        eng = UPDEEngine(n, dt=0.01, method="rk4")
        rng = np.random.default_rng(0)
        phases = rng.uniform(0, 2 * np.pi, n)
        knm = 0.5 * np.ones((n, n))
        np.fill_diagonal(knm, 0.0)
        alpha = np.zeros((n, n))
        phases = eng.run(phases, omegas, knm, 0.0, 0.0, alpha, n_steps=200)
        r, psi = compute_order_parameter(phases)
        assert 0.0 <= r <= 1.0
        layer = LayerState(R=r, psi=psi)
        state = UPDEState(
            layers=[layer],
            cross_layer_alignment=np.array([r]),
            stability_proxy=r,
            regime_id="nominal",
        )
        rm = RegimeManager(hysteresis=0.05)
        regime = rm.evaluate(state, BoundaryState())
        assert regime.name in {"NOMINAL", "DEGRADED", "CRITICAL", "RECOVERY"}

    def test_performance_identify_2s_200hz_under_50ms(self) -> None:
        """identify_frequencies(2s @ 200Hz) < 50ms."""
        import time

        signal = _multi_sine([5.0, 10.0], fs=200.0, duration=2.0)
        identify_frequencies(signal, fs=200.0)  # warm-up
        t0 = time.perf_counter()
        for _ in range(20):
            identify_frequencies(signal, fs=200.0)
        elapsed = (time.perf_counter() - t0) / 20
        assert elapsed < 0.05, f"identify_frequencies took {elapsed * 1e3:.1f}ms"


# Pipeline wiring: identify_frequencies → omegas → UPDEEngine(RK4)
# → compute_order_parameter → RegimeManager. Performance: freq_id(2s@200Hz)<50ms.
