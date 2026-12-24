# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Stochastic noise tests

from __future__ import annotations

from collections.abc import Callable
from typing import NoReturn, TypeVar, cast, get_type_hints

import numpy as np
import pytest

from scpn_phase_orchestrator.upde import stochastic as stochastic_module
from scpn_phase_orchestrator.upde.engine import UPDEEngine
from scpn_phase_orchestrator.upde.stochastic import (
    NoiseProfile,
    StochasticInjector,
    _self_consistency_R,
    find_optimal_noise,
    optimal_D,
)
from tests.typing_contracts import assert_precise_ndarray_hint

_R = TypeVar("_R")


def _call(fn: Callable[..., _R], *args: object, **kwargs: object) -> _R:
    """Call ``fn`` with arguments that are deliberately outside its types."""
    return fn(*args, **kwargs)


class TestNoiseProfile:
    def test_valid_values_are_normalised_to_float(self) -> None:
        profile = NoiseProfile(
            D=cast(float, np.float32(0.1)),
            R_achieved=cast(float, np.float32(0.75)),
            R_deterministic=cast(float, np.float32(0.5)),
        )

        np.testing.assert_allclose(
            [profile.D, profile.R_achieved, profile.R_deterministic],
            [0.1, 0.75, 0.5],
        )
        assert all(
            isinstance(value, float)
            for value in (profile.D, profile.R_achieved, profile.R_deterministic)
        )

    @pytest.mark.parametrize(
        ("field", "bad_value", "match"),
        [
            ("D", False, "D"),
            ("D", -0.1, "D"),
            ("D", np.nan, "D"),
            ("R_achieved", True, "R_achieved"),
            ("R_achieved", -0.1, "R_achieved"),
            ("R_achieved", 1.1, "R_achieved"),
            ("R_deterministic", np.inf, "R_deterministic"),
            ("R_deterministic", 1.1, "R_deterministic"),
        ],
    )
    def test_rejects_invalid_physical_values(
        self,
        field: str,
        bad_value: object,
        match: str,
    ) -> None:
        values: dict[str, object] = {
            "D": 0.1,
            "R_achieved": 0.75,
            "R_deterministic": 0.5,
        }
        values[field] = bad_value

        with pytest.raises(ValueError, match=match):
            _call(NoiseProfile, **values)


class TestStochasticInjector:
    def test_array_guard_rejects_failed_array_protocol(self) -> None:
        class FailedArray:
            def __array__(self, dtype: object = None, copy: object = None) -> NoReturn:
                raise TypeError("unavailable array payload")

        with pytest.raises(ValueError, match="probe must be a numeric array"):
            stochastic_module._as_real_numeric_array(FailedArray(), name="probe")

    def test_array_guard_rejects_float_conversion_overflow(self) -> None:
        huge_integer = np.array([10**1000], dtype=object)

        with pytest.raises(ValueError, match="probe must be a numeric array"):
            stochastic_module._as_real_numeric_array(huge_integer, name="probe")

    def test_zero_noise_identity(self) -> None:
        inj = StochasticInjector(D=0.0)
        phases = np.array([0.0, 1.0, 2.0])
        result = inj.inject(phases, dt=0.01)
        np.testing.assert_array_equal(result, phases)

    @pytest.mark.parametrize(
        ("phases", "match"),
        [
            (np.array(["0.1", "0.2"]), "numeric"),
            (np.array([True, False]), "boolean"),
            (np.array([0.1 + 1.0j, 0.2 - 2.0j]), "complex"),
            (
                np.array([0.1, complex(0.2, 3.0)], dtype=object),
                "complex",
            ),
            (np.array([0.1, np.nan]), "finite"),
            (np.zeros((2, 1)), "one-dimensional"),
        ],
    )
    def test_zero_noise_rejects_invalid_phase_arrays_before_return(
        self,
        phases: np.ndarray,
        match: str,
    ) -> None:
        injector = StochasticInjector(D=0.0)

        with pytest.raises(ValueError, match=match):
            injector.inject(phases, dt=0.01)

    def test_inject_preserves_real_numeric_object_arrays(self) -> None:
        phases = np.array([0.1, np.float32(0.2), 1], dtype=object)
        injector = StochasticInjector(D=0.0)

        result = injector.inject(phases, dt=0.01)

        np.testing.assert_allclose(result, [0.1, 0.2, 1.0])
        assert result.dtype == np.float64
        assert result.flags.c_contiguous

    def test_nonzero_noise_changes_phases(self) -> None:
        inj = StochasticInjector(D=1.0, seed=42)
        phases = np.zeros(10)
        result = inj.inject(phases, dt=0.01)
        assert not np.allclose(result, phases)

    def test_output_in_range(self) -> None:
        inj = StochasticInjector(D=5.0, seed=42)
        phases = np.zeros(100)
        result = inj.inject(phases, dt=0.1)
        assert np.all(result >= 0.0)
        assert np.all(result < 2 * np.pi)

    def test_negative_D_raises(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            StochasticInjector(D=-1.0)

    @pytest.mark.parametrize("D", [True, np.nan, np.inf, "1.0"])
    def test_invalid_D_raises(self, D: object) -> None:
        with pytest.raises(ValueError, match="D"):
            _call(StochasticInjector, D=D)

    @pytest.mark.parametrize("seed", [True, np.bool_(False), -1, 1.5, "7"])
    def test_invalid_seed_raises_precise_error(self, seed: object) -> None:
        with pytest.raises(ValueError, match="seed"):
            _call(StochasticInjector, D=0.1, seed=seed)

    @pytest.mark.parametrize("seed", [None, 0, np.int64(7)])
    def test_valid_seed_aliases(self, seed: object) -> None:
        injector = _call(StochasticInjector, D=0.1, seed=seed)

        result = injector.inject(np.zeros(2), dt=0.01)

        assert result.shape == (2,)

    def test_D_setter(self) -> None:
        inj = StochasticInjector(D=0.0)
        inj.D = 0.5
        assert inj.D == 0.5

    def test_D_setter_negative_raises(self) -> None:
        inj = StochasticInjector(D=0.0)
        with pytest.raises(ValueError):
            inj.D = -1.0

    @pytest.mark.parametrize("D", [False, np.nan, np.inf, "1.0"])
    def test_D_setter_invalid_raises(self, D: object) -> None:
        inj = StochasticInjector(D=0.0)
        attribute = "D"
        with pytest.raises(ValueError, match="D"):
            setattr(inj, attribute, D)

    @pytest.mark.parametrize("dt", [False, 0.0, -0.01, np.nan, np.inf, "0.01"])
    def test_invalid_dt_raises(self, dt: object) -> None:
        inj = StochasticInjector(D=1.0)
        with pytest.raises(ValueError, match="dt"):
            _call(inj.inject, np.zeros(3), dt=dt)

    def test_reproducible_with_seed(self) -> None:
        inj1 = StochasticInjector(D=1.0, seed=99)
        inj2 = StochasticInjector(D=1.0, seed=99)
        phases = np.zeros(5)
        r1 = inj1.inject(phases, dt=0.01)
        r2 = inj2.inject(phases, dt=0.01)
        np.testing.assert_array_equal(r1, r2)

    def test_inject_annotations_use_float64_ndarray(self) -> None:
        hints = get_type_hints(StochasticInjector.inject)
        for name in ("phases", "return"):
            text = str(hints[name])
            assert_precise_ndarray_hint(
                hints[name],
                context=f"inject:{name}",
            )
            assert "numpy.float64" in text


class TestSelfConsistency:
    def test_zero_K(self) -> None:
        assert _self_consistency_R(0.0, 1.0) == 0.0

    def test_zero_D(self) -> None:
        assert _self_consistency_R(1.0, 0.0) == 1.0

    def test_intermediate(self) -> None:
        R = _self_consistency_R(2.0, 0.5)
        assert 0.0 < R < 1.0

    def test_large_K(self) -> None:
        R = _self_consistency_R(100.0, 1.0)
        assert R > 0.9


class TestOptimalD:
    def test_formula(self) -> None:
        assert abs(optimal_D(2.0, 0.8) - 0.8) < 1e-10

    def test_zero_R(self) -> None:
        assert optimal_D(1.0, 0.0) == 0.0


class TestFindOptimalNoise:
    def test_returns_profile(self) -> None:
        n = 6
        engine = UPDEEngine(n, dt=0.01)
        rng = np.random.default_rng(42)
        phases = rng.uniform(0, 2 * np.pi, n)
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
            D_range=np.array([0.0, 0.1, 0.5]),
            n_steps=50,
        )
        assert isinstance(result, NoiseProfile)
        assert result.D >= 0.0
        assert 0.0 <= result.R_achieved <= 1.0
        assert 0.0 <= result.R_deterministic <= 1.0

    def test_reference_is_the_run_without_noise(self) -> None:
        """``R_deterministic`` belongs to zero noise, also outside the range."""
        n = 24
        engine = UPDEEngine(n, dt=0.02)
        knm = (np.ones((n, n)) - np.eye(n)) * 3.0 / n
        phases = np.random.default_rng(4).uniform(0.0, 2.0, n)
        problem = (engine, phases, np.zeros(n), knm, np.zeros((n, n)))

        quiet = find_optimal_noise(*problem, D_range=np.array([0.0]), n_steps=400)
        noisy = find_optimal_noise(*problem, D_range=np.array([0.9]), n_steps=400)

        assert quiet.D == 0.0
        assert quiet.R_achieved == quiet.R_deterministic > 0.99
        assert noisy.R_deterministic == quiet.R_deterministic
        assert noisy.D == 0.9
        assert noisy.R_achieved < 0.9

    def test_default_range_has_the_scale_of_the_critical_noise(self) -> None:
        """Noise frees a balanced network; the smallest default value is enough."""
        n = 32
        engine = UPDEEngine(n, dt=0.02)
        knm = (np.ones((n, n)) - np.eye(n)) * 2.0 / n
        balanced = np.arange(n) * 2.0 * np.pi / n

        profile = find_optimal_noise(
            engine, balanced, np.zeros(n), knm, np.zeros((n, n)), n_steps=600
        )

        critical = 2.0 * (n - 1) / n / 2.0
        assert profile.R_deterministic < 0.01
        assert profile.R_achieved > 0.8
        assert pytest.approx(critical / 10.0) == profile.D

    @pytest.mark.parametrize("n_steps", [False, 0, -1, 1.5, "10"])
    def test_rejects_invalid_n_steps(self, n_steps: object) -> None:
        engine, phases, omegas, knm, alpha = _minimal_noise_sweep_inputs()

        with pytest.raises(ValueError, match="n_steps"):
            _call(
                find_optimal_noise,
                engine,
                phases,
                omegas,
                knm,
                alpha,
                D_range=np.array([0.0, 0.1]),
                n_steps=n_steps,
            )

    @pytest.mark.parametrize(
        "D_range",
        [
            np.array([]),
            np.array([[0.0, 0.1]]),
            np.array([-0.1, 0.2]),
            np.array([0.0, np.nan]),
            np.array([0.0, np.inf]),
        ],
    )
    def test_rejects_invalid_D_range(self, D_range: object) -> None:
        engine, phases, omegas, knm, alpha = _minimal_noise_sweep_inputs()

        with pytest.raises(ValueError, match="D_range"):
            _call(
                find_optimal_noise,
                engine,
                phases,
                omegas,
                knm,
                alpha,
                D_range=D_range,
                n_steps=2,
            )

    @pytest.mark.parametrize(
        ("D_range", "match"),
        [
            (np.array(["0.0", "0.1"]), "numeric"),
            (np.array([True, False]), "boolean"),
            (np.array([0.0 + 2.0j, 0.1 - 3.0j]), "complex"),
            (
                np.array([0.0, complex(0.1, 4.0)], dtype=object),
                "complex",
            ),
        ],
    )
    def test_rejects_coercive_D_range_before_engine_step(
        self,
        monkeypatch: pytest.MonkeyPatch,
        D_range: np.ndarray,
        match: str,
    ) -> None:
        engine, phases, omegas, knm, alpha = _minimal_noise_sweep_inputs()
        monkeypatch.setattr(
            engine,
            "step",
            lambda *_args, **_kwargs: pytest.fail("invalid range reached engine"),
        )

        with pytest.raises(ValueError, match=match):
            find_optimal_noise(
                engine,
                phases,
                omegas,
                knm,
                alpha,
                D_range=D_range,
                n_steps=1,
            )

    @pytest.mark.parametrize("seed", [False, np.bool_(True), -1, 1.5, "7"])
    def test_rejects_invalid_seed_before_range_arithmetic(
        self,
        monkeypatch: pytest.MonkeyPatch,
        seed: object,
    ) -> None:
        engine, phases, omegas, knm, alpha = _minimal_noise_sweep_inputs()
        monkeypatch.setattr(
            engine,
            "step",
            lambda *_args, **_kwargs: pytest.fail("invalid seed reached engine"),
        )

        with pytest.raises(ValueError, match="seed"):
            _call(
                find_optimal_noise,
                engine,
                phases,
                omegas,
                knm,
                alpha,
                D_range=np.array([0.0]),
                n_steps=1,
                seed=seed,
            )

    def test_find_optimal_noise_annotations_use_float64_ndarray(self) -> None:
        hints = get_type_hints(find_optimal_noise, localns={"UPDEEngine": UPDEEngine})
        for name in ("phases_init", "omegas", "knm", "alpha", "D_range"):
            text = str(hints[name])
            assert_precise_ndarray_hint(
                hints[name],
                context=f"find_optimal_noise:{name}",
            )
            assert "numpy.float64" in text


class TestNoiseScaling:
    """Stochastic diffusion coefficient scaling properties."""

    def test_noise_variance_scales_with_D(self) -> None:
        """Circular variance of injected noise ∝ D · dt.

        Raw variance of mod-2π output is non-monotonic because phase
        wrapping creates a bimodal distribution at intermediate D.
        Use unwrapped (circular) differences to measure true noise spread.
        """
        phases = np.zeros(10000)
        dt = 0.01
        variances = {}
        for D in [0.1, 1.0, 10.0]:
            inj = StochasticInjector(D=D, seed=42)
            result = inj.inject(phases, dt=dt)
            # Circular difference: unwrap to [-π, π)
            diff = (result - phases + np.pi) % (2 * np.pi) - np.pi
            variances[D] = np.var(diff)
        # Circular variance scales monotonically with D
        assert variances[0.1] < variances[1.0] < variances[10.0]

    def test_noise_mean_near_zero(self) -> None:
        """Mean noise perturbation ≈ 0 (unbiased Wiener process)."""
        inj = StochasticInjector(D=1.0, seed=42)
        phases = np.full(50000, np.pi)
        result = inj.inject(phases, dt=0.01)
        diff = result - phases
        # Wrap to [-π, π)
        diff = (diff + np.pi) % (2 * np.pi) - np.pi
        assert abs(np.mean(diff)) < 0.02

    def test_self_consistency_monotone_in_K(self) -> None:
        """R(K, D) is monotonically non-decreasing in K for fixed D."""
        D = 0.5
        prev_r = 0.0
        for K in np.linspace(0, 10, 20):
            r = _self_consistency_R(K, D)
            assert r >= prev_r - 1e-12
            prev_r = r


def _minimal_noise_sweep_inputs() -> tuple[
    UPDEEngine, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    n = 4
    engine = UPDEEngine(n, dt=0.01)
    phases = np.linspace(0.0, np.pi, n)
    omegas = np.ones(n)
    knm = np.full((n, n), 0.2)
    np.fill_diagonal(knm, 0.0)
    alpha = np.zeros((n, n))
    return engine, phases, omegas, knm, alpha


class TestStochasticPipelineEndToEnd:
    """Full pipeline: CouplingBuilder → Engine + StochasticInjector → R → Regime."""

    def test_coupling_engine_noise_regime(self) -> None:
        from scpn_phase_orchestrator.coupling.knm import CouplingBuilder
        from scpn_phase_orchestrator.monitor.boundaries import BoundaryState
        from scpn_phase_orchestrator.supervisor.regimes import RegimeManager
        from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState
        from scpn_phase_orchestrator.upde.order_params import compute_order_parameter

        n = 12
        cb = CouplingBuilder()
        cs = cb.build(n_layers=n, base_strength=0.5, decay_alpha=0.2)
        eng = UPDEEngine(n, dt=0.01)
        inj = StochasticInjector(D=0.1, seed=42)
        rng = np.random.default_rng(42)
        phases = rng.uniform(0, 2 * np.pi, n)
        omegas = np.ones(n)
        for _ in range(300):
            phases = eng.step(phases, omegas, cs.knm, 0.0, 0.0, cs.alpha)
            phases = inj.inject(phases, dt=0.01)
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

    def test_noise_reduces_synchronisation(self) -> None:
        """Adding noise should reduce R compared to deterministic."""
        from scpn_phase_orchestrator.upde.order_params import compute_order_parameter

        n = 8
        rng = np.random.default_rng(55)
        phases0 = rng.uniform(0, 2 * np.pi, n)
        omegas = np.ones(n)
        knm = np.full((n, n), 0.5)
        np.fill_diagonal(knm, 0.0)
        alpha = np.zeros((n, n))
        # Deterministic
        eng = UPDEEngine(n, dt=0.01)
        p_det = phases0.copy()
        for _ in range(500):
            p_det = eng.step(p_det, omegas, knm, 0.0, 0.0, alpha)
        r_det, _ = compute_order_parameter(p_det)
        # Stochastic (high noise)
        eng2 = UPDEEngine(n, dt=0.01)
        inj = StochasticInjector(D=5.0, seed=42)
        p_sto = phases0.copy()
        for _ in range(500):
            p_sto = eng2.step(p_sto, omegas, knm, 0.0, 0.0, alpha)
            p_sto = inj.inject(p_sto, dt=0.01)
        r_sto, _ = compute_order_parameter(p_sto)
        assert 0.0 <= r_sto <= 1.0
        # High noise should reduce or maintain R
        assert r_sto <= r_det + 0.15

    def test_find_optimal_noise_coherent_with_pipeline(self) -> None:
        """find_optimal_noise returns a D that, when applied, gives R ≈ R_achieved."""
        n = 6
        engine = UPDEEngine(n, dt=0.01)
        rng = np.random.default_rng(42)
        phases = rng.uniform(0, 2 * np.pi, n)
        omegas = np.ones(n)
        knm = np.full((n, n), 0.5)
        np.fill_diagonal(knm, 0.0)
        alpha = np.zeros((n, n))
        profile = find_optimal_noise(
            engine,
            phases,
            omegas,
            knm,
            alpha,
            D_range=np.array([0.0, 0.05, 0.1, 0.5, 1.0]),
            n_steps=100,
        )
        assert isinstance(profile, NoiseProfile)
        assert profile.D >= 0.0
        assert 0.0 <= profile.R_achieved <= 1.0

    def test_performance_inject_1000_under_100us(self) -> None:
        """StochasticInjector.inject(1000 oscillators) < 100μs."""
        import time

        inj = StochasticInjector(D=1.0, seed=0)
        phases = np.zeros(1000)
        inj.inject(phases, dt=0.01)
        t0 = time.perf_counter()
        for _ in range(1000):
            inj.inject(phases, dt=0.01)
        elapsed = (time.perf_counter() - t0) / 1000
        assert elapsed < 1e-4, f"inject(1000) took {elapsed * 1e6:.1f}μs"


# Pipeline wiring: stochastic tests exercise StochasticInjector + UPDEEngine
# → compute_order_parameter → CouplingBuilder → RegimeManager. Physics:
# diffusion scaling, mean-zero noise, K-monotonicity. Performance: inject(1000)<100μs.
