# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Stochastic self-consistency contracts

"""
Numerical contracts for Kuramoto stochastic self-consistency and optimal-noise
search.
"""

from __future__ import annotations

from math import inf, nan, nextafter, sqrt

import numpy as np
import pytest

from scpn_phase_orchestrator.upde.engine import UPDEEngine
from scpn_phase_orchestrator.upde.stochastic import (
    find_optimal_noise,
    optimal_D,
    self_consistency_R,
)


def _mean_cosine(x: float) -> float:
    """Return the mean of cos over the stationary density exp(x cos), by sum."""
    angle = np.linspace(0.0, 2.0 * np.pi, 4096, endpoint=False)
    weight = np.exp(x * (np.cos(angle) - 1.0))
    return float(np.sum(weight * np.cos(angle)) / np.sum(weight))


class TestNoisyOrderParameter:
    """The solution of R = I1(KR/D)/I0(KR/D) over the whole range of noise."""

    @pytest.mark.parametrize("noise", [0.05, 0.5, 0.9, 0.97, 0.99, 0.999])
    def test_equals_the_mean_field_of_its_own_stationary_density(
        self, noise: float
    ) -> None:
        coherence = self_consistency_R(2.0, noise)
        assert coherence > 0.0
        assert coherence == pytest.approx(
            _mean_cosine(2.0 * coherence / noise), abs=1e-12
        )

    @pytest.mark.parametrize("noise", [1.0, 1.01, 1.1, 3.0, 1e308])
    def test_is_zero_from_the_critical_noise_on(self, noise: float) -> None:
        assert self_consistency_R(2.0, noise) == 0.0

    def test_vanishes_as_a_square_root_at_the_critical_noise(self) -> None:
        for distance in (1e-4, 1e-8, 1e-12):
            leading = sqrt(2.0 * distance)
            assert self_consistency_R(2.0, 1.0 - distance) == pytest.approx(
                leading, rel=1e-3
            )

    def test_one_rounding_step_above_the_critical_coupling(self) -> None:
        coherence = self_consistency_R(nextafter(2.0, 3.0), 1.0)
        assert 0.0 < coherence < 1e-7

    @pytest.mark.parametrize(
        ("coupling", "noise"), [(1.0, 0.0), (1e-300, 0.0), (1e300, 1e-300)]
    )
    def test_is_one_without_noticeable_noise(
        self, coupling: float, noise: float
    ) -> None:
        assert self_consistency_R(coupling, noise) == 1.0

    def test_strong_coupling_follows_the_asymptotic_series(self) -> None:
        assert self_consistency_R(1e6, 1.0) == pytest.approx(1.0 - 0.5e-6, abs=1e-12)

    def test_is_zero_without_coupling(self) -> None:
        assert self_consistency_R(0.0, 0.0) == 0.0

    @pytest.mark.parametrize("value", [-1.0, nan, inf, True, "2"])
    def test_refuses_what_is_no_finite_non_negative_number(self, value: float) -> None:
        with pytest.raises(ValueError, match="K must be a finite non-negative real"):
            self_consistency_R(value, 1.0)
        with pytest.raises(ValueError, match="D must be a finite non-negative real"):
            self_consistency_R(1.0, value)
        with pytest.raises(ValueError, match="K must be a finite non-negative real"):
            optimal_D(value, 0.5)

    def test_optimal_noise_refuses_a_coherence_above_one(self) -> None:
        with pytest.raises(
            ValueError, match=r"R_det must be a finite real in \[0, 1\]"
        ):
            optimal_D(1.0, 1.5)


class TestStochasticSelfConsistency:
    """Verify the Kuramoto self-consistency equation R = f(K/D)
    and optimal noise search."""

    def test_self_consistency_r_bounded(self) -> None:
        """R from self-consistency must be in (0, 1) for finite K/D."""
        R = self_consistency_R(2.1, 1.0)
        assert 0.0 < R < 1.0

    def test_higher_coupling_higher_r(self) -> None:
        """Stronger coupling → higher R (monotonicity)."""
        R_weak = self_consistency_R(1.5, 1.0)
        R_strong = self_consistency_R(5.0, 1.0)
        assert R_strong > R_weak, f"K↑ → R↑: weak={R_weak:.3f}, strong={R_strong:.3f}"

    def test_find_optimal_noise_returns_nonnegative_d(self) -> None:
        n = 4
        engine = UPDEEngine(n, dt=0.01)
        phases = np.array([0.0, 0.5, 1.0, 1.5])
        omegas = np.ones(n)
        knm = np.full((n, n), 0.5)
        np.fill_diagonal(knm, 0.0)
        alpha = np.zeros((n, n))
        result = find_optimal_noise(
            engine,
            phases,
            omegas,
            knm,
            alpha,
            D_range=None,
            n_steps=20,
        )
        assert result.D >= 0.0
        assert hasattr(result, "R_achieved")
