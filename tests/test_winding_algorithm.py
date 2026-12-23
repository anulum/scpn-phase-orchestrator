# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Algorithmic tests for phase winding numbers

"""Algorithmic properties of :func:`winding_numbers`.

Covered: analytic identity for constant-ω rotators, sign convention
(positive = counterclockwise), stationary oscillator → zero, sign
flip under time reversal, edge cases (T=1, N=0, empty), Hypothesis
property coverage for bounded output.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from typing import ParamSpec, TypeVar

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from scpn_phase_orchestrator.monitor import winding as w_mod
from scpn_phase_orchestrator.monitor.winding import (
    winding_numbers,
    winding_vector,
)

TWO_PI = 2.0 * math.pi


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _python(func: Callable[_P, _R]) -> Callable[_P, _R]:
    """Run ``func`` with the pure-Python backend forced."""

    @functools.wraps(func)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        prev = w_mod.ACTIVE_BACKEND
        w_mod.ACTIVE_BACKEND = "python"
        try:
            return func(*args, **kwargs)
        finally:
            w_mod.ACTIVE_BACKEND = prev

    return wrapper


def _rotator(omegas: np.ndarray, t: int, dt: float) -> np.ndarray:
    """Build a constant-ω rotator history wrapped to [0, 2π)."""
    history: np.ndarray = (
        omegas[np.newaxis, :] * np.arange(t)[:, np.newaxis] * dt
    ) % TWO_PI
    return history


class TestAnalyticIdentity:
    @_python
    def test_constant_omega_matches_floor_integral(self) -> None:
        """Constant ω: ``w_i = floor(ω_i · T · dt / 2π)`` up to
        ± 1 boundary rounding. Uses 2π-wrapped phases."""
        omegas = np.array([0.5, -0.3, 2.5, -1.2])
        t, dt = 200, 0.05
        traj = _rotator(omegas, t, dt)
        w = winding_numbers(traj)
        expected = np.floor(omegas * (t - 1) * dt / TWO_PI).astype(np.int64)
        assert np.max(np.abs(w - expected)) <= 1

    @_python
    def test_stationary_oscillator_zero(self) -> None:
        omegas = np.zeros(5)
        traj = _rotator(omegas, 100, 0.01)
        w = winding_numbers(traj)
        assert np.all(w == 0)


class TestHalfTurnBoundary:
    """The wrap interval is (-π, π]: an exact forward half-turn (+π)
    counts forward, not backward (Nyquist boundary convention)."""

    @_python
    def test_exact_forward_half_turns_count_forward(self) -> None:
        # Four increments of exactly +π → +4π → 2 forward windings.
        # The spurious [-π, π) wrap would alias each +π to -π → -2.
        traj = np.asarray((np.arange(5) * np.pi).reshape(5, 1), dtype=np.float64)
        w = winding_numbers(traj)
        assert w.tolist() == [2]

    @_python
    def test_exact_backward_half_turns_alias_forward(self) -> None:
        # Exact -π increments are indistinguishable from +π after wrapping
        # to (-π, π]; both map to +π, so the count is forward.
        traj = np.asarray((-np.arange(5) * np.pi).reshape(5, 1), dtype=np.float64)
        w = winding_numbers(traj)
        assert w.tolist() == [2]

    @_python
    def test_just_below_half_turn_unaffected(self) -> None:
        # Increments just under +π still count forward and match the
        # interior behaviour shared by both wrap conventions.
        step = np.pi - 1e-6
        traj = np.asarray((np.arange(5) * step).reshape(5, 1), dtype=np.float64)
        w = winding_numbers(traj)
        expected = int(np.floor(4 * step / TWO_PI))
        assert w.tolist() == [expected]


class TestSignConvention:
    @_python
    def test_positive_omega_positive_winding(self) -> None:
        omegas = np.array([1.0, 2.0, 3.0])
        traj = _rotator(omegas, 300, 0.05)
        w = winding_numbers(traj)
        assert np.all(w >= 0)
        assert np.any(w > 0)

    @_python
    def test_negative_omega_negative_winding(self) -> None:
        omegas = np.array([-1.0, -2.0, -3.0])
        traj = _rotator(omegas, 300, 0.05)
        w = winding_numbers(traj)
        assert np.all(w <= 0)
        assert np.any(w < 0)


class TestEdgeCases:
    @_python
    def test_single_timestep_returns_zeros(self) -> None:
        traj = np.zeros((1, 5))
        w = winding_numbers(traj)
        assert w.shape == (5,)
        assert np.all(w == 0)

    @pytest.mark.parametrize("history", [np.zeros(5), np.linspace(0, 4 * np.pi, 50)])
    def test_non_2d_history_is_rejected(self, history: np.ndarray) -> None:
        """A 1-D history is ambiguous and used to return an empty result."""
        with pytest.raises(ValueError, match=r"two-dimensional \(T, N\)"):
            winding_numbers(history)

    def test_zero_dimensional_history_is_rejected(self) -> None:
        with pytest.raises(ValueError, match=r"two-dimensional \(T, N\)"):
            winding_numbers(np.array(1.0))

    @pytest.mark.parametrize(
        "history",
        [
            np.array([[0, 1], [60_000, 2]], dtype="timedelta64[ms]"),
            np.array([["2026-09-24"], ["2026-09-25"]], dtype="datetime64[D]"),
        ],
    )
    def test_time_unit_history_is_rejected(self, history: np.ndarray) -> None:
        with pytest.raises(ValueError, match="plain radians"):
            winding_numbers(history)

    def test_floor_convention_is_asymmetric_under_reversal(self) -> None:
        """Documented behaviour: floor counts any net negative drift as -1."""
        forward = np.column_stack(
            [np.linspace(0.0, 0.01, 100), np.linspace(0.0, 2 * np.pi - 0.01, 100)]
        )
        backward = forward[::-1].copy()
        np.testing.assert_array_equal(winding_numbers(forward), [0, 0])
        np.testing.assert_array_equal(winding_numbers(backward), [-1, -1])

    @_python
    def test_winding_vector_alias(self) -> None:
        omegas = np.array([1.0, -1.0])
        traj = _rotator(omegas, 150, 0.05)
        assert np.array_equal(winding_vector(traj), winding_numbers(traj))

    @_python
    def test_rejects_boolean_phase_history(self) -> None:
        with pytest.raises(ValueError, match="phases_history"):
            winding_numbers(np.array([[True, False], [False, True]]))


class TestHypothesis:
    @_python
    @given(
        t=st.integers(min_value=2, max_value=200),
        n=st.integers(min_value=1, max_value=8),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        max_examples=10,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_bounded_by_trajectory_length(self, t: int, n: int, seed: int) -> None:
        """|w_i| ≤ T — each step contributes at most one full
        wrap, so cumulative winding cannot exceed T in magnitude."""
        rng = np.random.default_rng(seed)
        traj = rng.uniform(0, TWO_PI, (t, n))
        w = winding_numbers(traj)
        assert w.shape == (n,)
        assert w.dtype == np.int64
        assert np.all(np.abs(w) <= t)


class TestDispatcherSurface:
    def test_available_non_empty(self) -> None:
        assert w_mod.AVAILABLE_BACKENDS
        assert "python" in w_mod.AVAILABLE_BACKENDS

    def test_active_is_first(self) -> None:
        assert w_mod.AVAILABLE_BACKENDS[0] == w_mod.ACTIVE_BACKEND
