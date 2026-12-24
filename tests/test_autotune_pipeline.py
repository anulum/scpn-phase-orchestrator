# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Auto-tune pipeline tests

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar, cast, get_type_hints

import numpy as np
import pytest

from scpn_phase_orchestrator.autotune.freq_id import (
    FrequencyResult,
    identify_frequencies,
)
from scpn_phase_orchestrator.autotune.phase_extract import PhaseResult, extract_phases
from scpn_phase_orchestrator.autotune.pipeline import (
    AutoTuneResult,
    _real_time_series,
    identify_binding_spec,
)
from tests.typing_contracts import assert_precise_ndarray_hint

_R_CALL = TypeVar("_R_CALL")


def _call(fn: Callable[..., _R_CALL], *args: object, **kwargs: object) -> _R_CALL:
    """Call ``fn`` with arguments mypy cannot check: invalid or dynamic kwargs."""
    return fn(*args, **kwargs)


def _multi_sine(freqs: list[float], fs: float, duration: float) -> np.ndarray:
    t = np.arange(0, duration, 1.0 / fs)
    return np.array([np.sin(2 * np.pi * f * t) for f in freqs])


def _network_signals(coupling: np.ndarray, fs: float, samples: int) -> np.ndarray:
    """Return the cosines of a noisy Kuramoto network with the given coupling."""
    rng = np.random.default_rng(69)
    omegas = 2.0 * np.pi * np.array([1.0, 1.3, 1.7])
    phases = rng.uniform(0.0, 2.0 * np.pi, 3)
    steps = 5
    dt = 1.0 / fs / steps
    recorded = np.empty((3, samples))
    for sample in range(samples):
        recorded[:, sample] = np.cos(phases)
        for _ in range(steps):
            pull = np.sum(coupling * np.sin(phases - phases[:, None]), axis=1)
            phases = phases + dt * (omegas + pull)
            phases += 0.3 * np.sqrt(dt) * rng.normal(size=3)
    return recorded


class TestAutoTunePipeline:
    def test_returns_result(self) -> None:
        data = _multi_sine([5.0, 10.0, 20.0], fs=200.0, duration=1.0)
        result = identify_binding_spec(data, fs=200.0)
        assert isinstance(result, AutoTuneResult)

    def test_omegas_length(self) -> None:
        data = _multi_sine([5.0, 10.0], fs=200.0, duration=1.0)
        result = identify_binding_spec(data, fs=200.0)
        assert len(result.omegas) == 2

    def test_knm_shape(self) -> None:
        data = _multi_sine([5.0, 10.0, 15.0], fs=200.0, duration=1.0)
        result = identify_binding_spec(data, fs=200.0)
        assert result.knm.shape == (3, 3)

    def test_knm_non_negative(self) -> None:
        data = _multi_sine([5.0, 10.0], fs=200.0, duration=1.0)
        result = identify_binding_spec(data, fs=200.0)
        assert np.all(result.knm >= 0)

    def test_knm_zero_diagonal(self) -> None:
        data = _multi_sine([5.0, 10.0], fs=200.0, duration=1.0)
        result = identify_binding_spec(data, fs=200.0)
        np.testing.assert_array_equal(np.diag(result.knm), 0.0)

    def test_dominant_freqs(self) -> None:
        data = _multi_sine([5.0, 20.0], fs=200.0, duration=1.0)
        result = identify_binding_spec(data, fs=200.0)
        assert len(result.dominant_freqs) == 2
        assert abs(result.dominant_freqs[0] - 5.0) < 2.0

    def test_kc_estimate(self) -> None:
        data = _multi_sine([5.0, 10.0, 15.0], fs=200.0, duration=1.0)
        result = identify_binding_spec(data, fs=200.0)
        assert result.K_c_estimate >= 0

    def test_n_layers_override(self) -> None:
        data = _multi_sine([5.0, 10.0], fs=200.0, duration=1.0)
        result = identify_binding_spec(data, fs=200.0, n_layers=cast(int, np.int64(4)))
        assert result.n_layers == 4
        assert isinstance(result.n_layers, int)
        assert len(result.omegas) == 2
        assert result.K_c_estimate >= 0

    def test_n_layers_override_rejects_invalid_values(self) -> None:
        data = _multi_sine([5.0, 10.0], fs=200.0, duration=1.0)
        with pytest.raises(ValueError, match="n_layers must be a positive integer"):
            identify_binding_spec(data, fs=200.0, n_layers=0)
        with pytest.raises(TypeError, match="n_layers must be an integer"):
            identify_binding_spec(data, fs=200.0, n_layers=True)

    def test_alpha_zero(self) -> None:
        data = _multi_sine([5.0, 10.0], fs=200.0, duration=1.0)
        result = identify_binding_spec(data, fs=200.0)
        np.testing.assert_array_equal(result.alpha, np.zeros((2, 2)))

    @pytest.mark.parametrize(
        ("time_series", "match"),
        [
            ([[False, True, False, True]], "boolean"),
            ([[0.0, 1.0 + 0.0j, 0.0, -1.0]], "real-valued"),
            ([[0.0, np.inf, 0.0, -1.0]], "finite"),
            ([[0.1, 0.2, 0.3]], "needs >= 4 samples"),
        ],
    )
    def test_rejects_non_physical_time_series_payloads(
        self,
        time_series: object,
        match: str,
    ) -> None:
        with pytest.raises(ValueError, match=match):
            _call(identify_binding_spec, time_series, fs=200.0)

    def test_real_time_series_rejects_non_float_convertible_object_array(self) -> None:
        payload = np.array(["x", "y", "z", "w"], dtype=object)

        with pytest.raises(ValueError, match="time_series must be real-valued"):
            _real_time_series(payload)

    @pytest.mark.parametrize("fs", [True, 0.0, -1.0, np.inf])
    def test_rejects_invalid_sample_rates(self, fs: object) -> None:
        data = _multi_sine([5.0, 10.0], fs=200.0, duration=1.0)
        with pytest.raises(ValueError, match="fs"):
            _call(identify_binding_spec, data, fs=fs)

    @pytest.mark.parametrize(
        "channel", [np.ones(32), 300.0 + 0.1 * np.arange(32), np.zeros(32)]
    )
    def test_rejects_no_temporal_dynamics(self, channel: np.ndarray) -> None:
        """A constant, a drift and silence hold no oscillation."""
        with pytest.raises(ValueError, match="non-zero temporal dynamics"):
            identify_binding_spec(np.array([channel, channel]), fs=200.0)

    def test_rejects_values_whose_trend_is_not_finite(self) -> None:
        data = np.array([[1.7e308, -1.7e308] * 16])
        with pytest.raises(ValueError, match="too large"):
            identify_binding_spec(data, fs=200.0)

    @pytest.mark.parametrize("disturbance", ["none", "offset", "drift"])
    def test_coupling_of_a_known_network_is_found(self, disturbance: str) -> None:
        """A sensor's offset and drift must not decide the coupling."""
        coupling = np.array([[0.0, 0.8, 0.0], [0.3, 0.0, 0.6], [0.0, 0.9, 0.0]])
        signals = _network_signals(coupling, fs=50.0, samples=3000)
        if disturbance == "offset":
            signals += np.array([[300.0], [-5.0], [1.0]])
        elif disturbance == "drift":
            signals += np.array([[0.002], [-0.01], [0.03]]) * np.arange(3000)
        found = identify_binding_spec(signals, fs=50.0).knm
        beside = ~np.eye(3, dtype=bool)
        error = np.sqrt(np.mean((found - coupling)[beside] ** 2))
        assert error < 0.2
        assert np.sqrt(np.mean(coupling[beside] ** 2)) > 0.5


class TestAutoTunePipelineWiring:
    """Pipeline: raw signal → identify_binding_spec → engine simulation."""

    def test_identified_spec_drives_engine(self) -> None:
        """identify_binding_spec → K_nm + omegas → engine → R∈[0,1]."""
        from scpn_phase_orchestrator.upde.engine import UPDEEngine
        from scpn_phase_orchestrator.upde.order_params import (
            compute_order_parameter,
        )

        data = _multi_sine([5.0, 10.0, 20.0], fs=200.0, duration=2.0)
        result = identify_binding_spec(data, fs=200.0)

        n = len(result.omegas)
        eng = UPDEEngine(n, dt=0.01)
        rng = np.random.default_rng(0)
        phases = rng.uniform(0, 2 * np.pi, n)
        omegas = np.array(result.omegas)
        for _ in range(100):
            phases = eng.step(
                phases,
                omegas,
                result.knm,
                0.0,
                0.0,
                result.alpha,
            )
        r, _ = compute_order_parameter(phases)
        assert 0.0 <= r <= 1.0


class TestAutoTuneTypeHints:
    """Guard the V2 typed-array contract for public autotune helpers."""

    def test_public_array_inputs_use_parameterised_ndarray_aliases(self) -> None:
        for fn, param in [
            (extract_phases, "signal"),
            (identify_frequencies, "data"),
            (identify_binding_spec, "time_series"),
        ]:
            hint = get_type_hints(fn)[param]
            assert_precise_ndarray_hint(hint)
            assert "float64" in str(hint)

    def test_public_result_arrays_use_parameterised_ndarray_aliases(self) -> None:
        for cls, fields in [
            (PhaseResult, ["phases", "amplitudes", "instantaneous_freq"]),
            (FrequencyResult, ["frequencies", "amplitudes"]),
            (AutoTuneResult, ["knm", "alpha"]),
        ]:
            hints = get_type_hints(cls)
            for field in fields:
                hint = hints[field]
                assert_precise_ndarray_hint(hint)
                assert "float64" in str(hint)
