# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Tests for financial market Kuramoto module

from __future__ import annotations

import numpy as np
import pytest

from scpn_phase_orchestrator.upde import market as m_mod
from scpn_phase_orchestrator.upde.market import (
    detect_regimes,
    extract_phase,
    market_order_parameter,
    market_plv,
    sync_warning,
)

T = 200
N_ASSETS = 5


@pytest.fixture()
def synced_returns() -> np.ndarray:
    """All assets move together (high R)."""
    t = np.linspace(0, 4 * np.pi, T)
    base = np.sin(t)
    rng = np.random.default_rng(32)
    return np.column_stack(
        [base + 0.01 * rng.standard_normal(T) for _ in range(N_ASSETS)]
    )


@pytest.fixture()
def random_returns() -> np.ndarray:
    """Independent random walks (low R)."""
    rng = np.random.default_rng(42)
    return rng.standard_normal((T, N_ASSETS))


class TestExtractPhase:
    def test_output_shape_1d(self) -> None:
        series = np.sin(np.linspace(0, 4 * np.pi, 100))
        phase = extract_phase(series)
        assert phase.shape == (100,)

    def test_output_shape_2d(self, synced_returns: np.ndarray) -> None:
        phase = extract_phase(synced_returns)
        assert phase.shape == (T, N_ASSETS)

    def test_phase_range(self, synced_returns: np.ndarray) -> None:
        phase = extract_phase(synced_returns)
        assert np.all(phase >= 0.0)
        assert np.all(phase < 2.0 * np.pi)

    def test_invalid_series_shape_rejected(self) -> None:
        with pytest.raises(ValueError, match="one- or two-dimensional"):
            extract_phase(np.zeros((2, 2, 2), dtype=np.float64))


class TestMarketOrderParameter:
    def test_output_shape(self, synced_returns: np.ndarray) -> None:
        phases = extract_phase(synced_returns)
        R = market_order_parameter(phases)
        assert R.shape == (T,)

    def test_synced_high_R(self, synced_returns: np.ndarray) -> None:
        phases = extract_phase(synced_returns)
        R = market_order_parameter(phases)
        assert np.mean(R) > 0.7

    def test_random_low_R(self, random_returns: np.ndarray) -> None:
        phases = extract_phase(random_returns)
        R = market_order_parameter(phases)
        assert np.mean(R) < 0.7

    def test_range(self, synced_returns: np.ndarray) -> None:
        phases = extract_phase(synced_returns)
        R = market_order_parameter(phases)
        assert np.all(R >= 0.0)
        assert np.all(R <= 1.0 + 1e-10)


class TestMarketPLV:
    def test_output_shape(self, synced_returns: np.ndarray) -> None:
        phases = extract_phase(synced_returns)
        plv = market_plv(phases, window=50)
        assert plv.shape == (T - 50 + 1, N_ASSETS, N_ASSETS)

    def test_diagonal_ones(self, synced_returns: np.ndarray) -> None:
        phases = extract_phase(synced_returns)
        plv = market_plv(phases, window=50)
        for t in range(plv.shape[0]):
            np.testing.assert_allclose(np.diag(plv[t]), 1.0, atol=0.01)

    def test_range(self, synced_returns: np.ndarray) -> None:
        phases = extract_phase(synced_returns)
        plv = market_plv(phases, window=50)
        assert np.all(plv >= -0.01)
        assert np.all(plv <= 1.01)

    def test_too_long_window_returns_empty(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(m_mod, "ACTIVE_BACKEND", "python")
        phases = np.zeros((10, 3), dtype=np.float64)
        plv = market_plv(phases, window=20)
        assert plv.shape == (0, 3, 3)


class TestDetectRegimes:
    def test_output_shape(self) -> None:
        R = np.random.default_rng(100).random(100)
        regimes = detect_regimes(R)
        assert regimes.shape == (100,)

    def test_high_R_synchronized(self) -> None:
        R = np.ones(50) * 0.9
        regimes = detect_regimes(R)
        assert np.all(regimes == 2)

    def test_low_R_desynchronized(self) -> None:
        R = np.ones(50) * 0.1
        regimes = detect_regimes(R)
        assert np.all(regimes == 0)

    def test_mid_R_transition(self) -> None:
        R = np.ones(50) * 0.5
        regimes = detect_regimes(R)
        assert np.all(regimes == 1)

    def test_threshold_order_rejected(self) -> None:
        with pytest.raises(
            ValueError, match="sync_threshold must be greater than or equal"
        ):
            detect_regimes(np.ones(10), sync_threshold=0.2, desync_threshold=0.7)


class TestSyncWarning:
    def test_output_shape(self) -> None:
        R = np.random.default_rng(100).random(100)
        w = sync_warning(R)
        assert w.shape == (100,)

    def test_detects_crossing(self) -> None:
        R = np.concatenate([np.ones(50) * 0.3, np.ones(50) * 0.9])
        w = sync_warning(R, threshold=0.7, lookback=1)
        assert np.any(w)

    def test_no_warning_when_stable(self) -> None:
        R = np.ones(100) * 0.5
        w = sync_warning(R, threshold=0.7, lookback=1)
        assert not np.any(w)

    def test_invalid_lookback_rejected(self) -> None:
        with pytest.raises(ValueError, match="lookback"):
            sync_warning(np.ones(10), lookback=0)

    @pytest.mark.parametrize("lookback", [1, 2, 5, 10, 20])
    def test_warning_comes_when_the_past_mean_crosses(self, lookback: int) -> None:
        """After a step the mean needs more than two thirds of new samples."""
        R = np.r_[np.full(50, 0.3), np.full(50, 0.9)]
        new_samples = int(np.floor(lookback * 0.4 / 0.6)) + 1
        warned = np.flatnonzero(sync_warning(R, threshold=0.7, lookback=lookback))
        assert warned.tolist() == [50 + new_samples - 1]

    def test_later_samples_never_change_an_earlier_warning(self) -> None:
        """A monitor that sees only the past gives the same marks."""
        R = np.random.default_rng(7).random(120)
        full = sync_warning(R, threshold=0.5, lookback=6)
        assert full.any()
        for end in range(1, R.size + 1):
            seen = sync_warning(R[:end], threshold=0.5, lookback=6)
            assert np.array_equal(seen, full[:end])

    @pytest.mark.parametrize("level", [0.7, 0.9])
    @pytest.mark.parametrize("lookback", [1, 3, 7, 10, 99, 100, 101])
    def test_constant_series_never_crosses(self, level: float, lookback: int) -> None:
        """Neither the start nor rounding at the threshold is a crossing."""
        R = np.full(100, level)
        assert not sync_warning(R, threshold=0.7, lookback=lookback).any()


class TestMarketPipelineWiring:
    """Pipeline: market returns → extract_phase → R → regime detection."""

    def test_returns_to_sync_regime(self) -> None:
        """extract_phase → market_order_parameter → detect_regimes:
        proves the market module processes real-like data end-to-end."""
        rng = np.random.default_rng(42)
        T, N = 200, 5
        # Correlated returns (sync regime)
        base = np.sin(np.linspace(0, 4 * np.pi, T))
        returns = np.column_stack(
            [base + 0.05 * rng.standard_normal(T) for _ in range(N)]
        )

        phases = np.column_stack([extract_phase(returns[:, i]) for i in range(N)])
        R = market_order_parameter(phases)
        assert R.shape == (T,)
        assert np.all(R >= 0.0) and np.all(R <= 1.0)

        regimes = detect_regimes(R)
        assert len(regimes) == T
        # detect_regimes returns integer labels
        assert all(isinstance(r, (int, np.integer)) for r in regimes)


class TestMarketDispatchSurface:
    def test_resolve_backends_prefers_first_available(self) -> None:
        """Resolution lists exactly the owners whose real loaders work, in order."""
        loadable = []
        for name in ("rust", "mojo", "julia", "go"):
            try:
                m_mod._LOADERS[name]()
            except (ImportError, RuntimeError, OSError, KeyError):
                continue
            loadable.append(name)

        active, available = m_mod._resolve_backends()

        assert available == [*loadable, "python"]
        assert active == available[0]

    def test_resolve_backends_falls_back_to_python_only(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def loader_a() -> tuple[object, object]:
            raise ImportError("rust unavailable")

        def loader_b() -> tuple[object, object]:
            raise RuntimeError("go unavailable")

        monkeypatch.setattr(m_mod, "_BACKEND_CACHE", {})
        monkeypatch.setattr(
            m_mod,
            "_LOADERS",
            {
                "rust": loader_a,
                "mojo": loader_b,
                "julia": loader_b,
                "go": loader_b,
            },
        )
        backend, available = m_mod._resolve_backends()
        assert backend == "python"
        assert available == ["python"]

    def test_dispatch_returns_python_when_every_listed_owner_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With no Python entry and every native loader failing, auto uses NumPy."""

        def broken_loader() -> tuple[object, object]:
            """Fail like a missing shared library."""
            raise OSError("libmarket.so missing")

        monkeypatch.setattr(m_mod, "ACTIVE_BACKEND", "go")
        monkeypatch.setattr(m_mod, "AVAILABLE_BACKENDS", ["go"])
        monkeypatch.setattr(m_mod, "_BACKEND_CACHE", {})
        monkeypatch.setitem(m_mod._LOADERS, "go", broken_loader)
        assert m_mod._dispatch() == ("python", None)

    def test_dispatch_returns_none_for_python_backend(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(m_mod, "ACTIVE_BACKEND", "python")
        assert m_mod._dispatch() == ("python", None)
