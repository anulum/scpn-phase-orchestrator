# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Bayesian UPDE uncertainty tests

from __future__ import annotations

import json

import numpy as np
import pytest

from scpn_phase_orchestrator.upde import (
    BayesianUPDEConfig,
    GaussianArrayDistribution,
    audit_bayesian_backend_status,
    bayesian_upde_run,
    fit_gaussian_upde_posterior,
)
from scpn_phase_orchestrator.upde.engine import upde_run


def _base_problem() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    phases = np.array([0.0, 0.4, 1.1, 1.9], dtype=np.float64)
    omegas = np.array([0.9, 1.0, 1.08, 1.16], dtype=np.float64)
    knm = np.full((4, 4), 0.18, dtype=np.float64)
    np.fill_diagonal(knm, 0.0)
    alpha = np.zeros((4, 4), dtype=np.float64)
    return phases, omegas, knm, alpha


def test_bayesian_upde_reports_reproducible_r_uncertainty() -> None:
    phases, omegas, knm, alpha = _base_problem()

    config = BayesianUPDEConfig(
        n_samples=96,
        seed=1234,
        dt=0.01,
        n_steps=12,
        method="rk4",
        credible_interval=0.90,
    )
    omega_dist = GaussianArrayDistribution(
        mean=omegas,
        std=np.full_like(omegas, 0.015),
    )
    knm_dist = GaussianArrayDistribution(
        mean=knm,
        std=np.full_like(knm, 0.01),
        non_negative=True,
        zero_diagonal=True,
    )

    result = bayesian_upde_run(
        phases,
        omega=omega_dist,
        knm=knm_dist,
        alpha=alpha,
        zeta=0.02,
        psi=0.1,
        config=config,
    )
    repeated = bayesian_upde_run(
        phases,
        omega=omega_dist,
        knm=knm_dist,
        alpha=alpha,
        zeta=0.02,
        psi=0.1,
        config=config,
    )

    assert result.backend == "numpy"
    assert result.r_samples.shape == (96,)
    assert result.final_phase_samples.shape == (96, 4)
    assert 0.0 <= result.r_mean <= 1.0
    assert result.r_sigma > 0.0
    assert result.r_lower <= result.r_mean <= result.r_upper
    assert result.r_plus_minus == (result.r_mean, result.r_sigma)
    np.testing.assert_allclose(result.r_samples, repeated.r_samples)
    np.testing.assert_allclose(result.final_phase_samples, repeated.final_phase_samples)


def test_bayesian_upde_collapses_to_zero_sigma_for_deterministic_inputs() -> None:
    phases, omegas, knm, alpha = _base_problem()

    result = bayesian_upde_run(
        phases,
        omega=omegas,
        knm=knm,
        alpha=alpha,
        zeta=0.0,
        psi=0.0,
        config=BayesianUPDEConfig(n_samples=8, seed=1, dt=0.01, n_steps=4),
    )

    assert result.r_sigma == pytest.approx(0.0, abs=1e-15)
    assert result.r_lower == pytest.approx(result.r_mean)
    assert result.r_upper == pytest.approx(result.r_mean)
    assert result.omega_mean.shape == (4,)
    assert result.knm_mean.shape == (4, 4)


def test_mean_phases_are_directions_on_the_circle() -> None:
    """Samples on both sides of phase zero average to a phase near zero."""
    result = bayesian_upde_run(
        np.zeros(4),
        omega=GaussianArrayDistribution(np.zeros(4), np.ones(4)),
        knm=np.zeros((4, 4)),
        alpha=np.zeros((4, 4)),
        zeta=0.0,
        psi=0.0,
        config=BayesianUPDEConfig(n_samples=400, seed=1, n_steps=20),
    )
    record = result.to_audit_record()

    assert np.ptp(result.final_phase_samples) > 6.0
    assert np.cos(result.psi_mean) > 0.999
    assert np.all(np.cos(record["final_phase_mean"]) > 0.999)
    assert 0.0 <= result.psi_mean < 2 * np.pi


def test_bayesian_upde_audit_record_is_json_safe() -> None:
    phases, omegas, knm, alpha = _base_problem()

    result = bayesian_upde_run(
        phases,
        omega=GaussianArrayDistribution(omegas, np.full_like(omegas, 0.01)),
        knm=knm,
        alpha=alpha,
        zeta=0.0,
        psi=0.0,
        config=BayesianUPDEConfig(n_samples=16, seed=22, dt=0.02, n_steps=5),
    )
    record = result.to_audit_record()
    encoded = json.dumps(record, sort_keys=True)

    assert "bayesian_upde" in encoded
    assert record["sample_count"] == 16
    assert record["r_summary"]["sigma"] == result.r_sigma
    assert record["diagnostics"]["finite_samples"] is True


def test_bayesian_upde_rejects_invalid_distributions_and_backends() -> None:
    phases, omegas, knm, alpha = _base_problem()

    with pytest.raises(ValueError, match="std must have shape"):
        GaussianArrayDistribution(omegas, np.ones((2, 2)))
    with pytest.raises(ValueError, match="boolean"):
        GaussianArrayDistribution([1.0, True, 1.2], np.ones(3))
    with pytest.raises(ValueError, match="n_samples"):
        BayesianUPDEConfig(n_samples=1)
    with pytest.raises(NotImplementedError, match="numpyro"):
        bayesian_upde_run(
            phases,
            omega=omegas,
            knm=knm,
            alpha=alpha,
            zeta=0.0,
            psi=0.0,
            config=BayesianUPDEConfig(backend="numpyro"),
        )


def test_bayesian_config_rejects_non_integral_controls() -> None:
    with pytest.raises(ValueError, match="n_samples"):
        BayesianUPDEConfig(n_samples=8.0)
    with pytest.raises(ValueError, match="n_steps"):
        BayesianUPDEConfig(n_steps=1.5)
    with pytest.raises(ValueError, match="n_substeps"):
        BayesianUPDEConfig(n_substeps=True)
    with pytest.raises(ValueError, match="seed"):
        BayesianUPDEConfig(seed=True)
    with pytest.raises(ValueError, match="credible_interval"):
        BayesianUPDEConfig(credible_interval="0.9")


def test_bayesian_config_rejects_invalid_backend_controls() -> None:
    with pytest.raises(ValueError, match="method"):
        BayesianUPDEConfig(method="bogus")
    with pytest.raises(ValueError, match="backend"):
        BayesianUPDEConfig(backend="stan")
    with pytest.raises(ValueError, match="dt"):
        BayesianUPDEConfig(dt="bad")
    with pytest.raises(ValueError, match="credible_interval"):
        BayesianUPDEConfig(credible_interval=float("nan"))


def test_gaussian_distribution_sample_rejects_invalid_sample_boundary() -> None:
    phases, omegas, _, _ = _base_problem()
    distribution = GaussianArrayDistribution(omegas, np.full_like(omegas, 0.01))
    rng = np.random.default_rng(17)

    with pytest.raises(ValueError, match="n_samples"):
        distribution.sample(rng, 0)
    with pytest.raises(ValueError, match="n_samples"):
        distribution.sample(rng, 2.5)
    with pytest.raises(TypeError, match="Generator"):
        distribution.sample(object(), 2)

    samples = distribution.sample(rng, 3)
    assert samples.shape == (3, phases.size)
    assert np.all(np.isfinite(samples))


def test_gaussian_distribution_rejects_invalid_public_inputs() -> None:
    phases, omegas, _, _ = _base_problem()

    with pytest.raises(ValueError, match="non-negative"):
        GaussianArrayDistribution(omegas, -np.ones_like(omegas))
    with pytest.raises(ValueError, match="square matrix"):
        GaussianArrayDistribution(omegas, np.ones_like(omegas), zero_diagonal=True)
    with pytest.raises(ValueError, match="finite numeric array"):
        GaussianArrayDistribution(["bad"], [1.0])
    with pytest.raises(ValueError, match="array, not a scalar"):
        GaussianArrayDistribution(1.0, 0.1)
    with pytest.raises(ValueError, match="finite numeric array"):
        GaussianArrayDistribution(_UncastableArray(), np.ones(phases.size))
    with pytest.raises(ValueError, match="finite numeric array"):
        GaussianArrayDistribution(
            np.array([10**1000], dtype=object),
            np.ones(1, dtype=np.float64),
        )


def test_bayesian_backend_status_audits_reserved_fail_closed_names() -> None:
    phases, omegas, knm, alpha = _base_problem()

    statuses = audit_bayesian_backend_status(
        phases,
        omega=omegas,
        knm=knm,
        alpha=alpha,
        zeta=0.0,
        psi=0.0,
        config=BayesianUPDEConfig(n_samples=8, seed=19, n_steps=2),
    )
    records = {status.backend: status for status in statuses}

    assert set(records) == {"numpy", "numpyro", "blackjax"}
    assert records["numpy"].available is True
    assert records["numpy"].fail_closed is False
    assert records["numpy"].sample_count == 8
    for backend in ("numpyro", "blackjax"):
        assert records[backend].available is False
        assert records[backend].fail_closed is True
        assert records[backend].sample_count == 0
        assert backend in records[backend].reason
        json.dumps(records[backend].to_audit_record(), allow_nan=False)


class _UncastableArray:
    def __array__(self, dtype: object | None = None) -> np.ndarray:
        raise TypeError("cannot expose an array")


class _ContractDistribution:
    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        finite: bool = True,
        shape_offset: int = 0,
    ) -> None:
        self.shape = shape
        self._finite = finite
        self._shape_offset = shape_offset

    def sample(self, rng: np.random.Generator, n_samples: int) -> np.ndarray:
        del rng
        value = 1.0 if self._finite else np.nan
        return np.full(
            (n_samples + self._shape_offset, *self.shape),
            value,
            dtype=np.float64,
        )


class _AliasDistribution:
    def __init__(self, shape: tuple[int, ...], value: object) -> None:
        self.shape = shape
        self._value = value

    def sample(self, rng: np.random.Generator, n_samples: int) -> np.ndarray:
        del rng
        return np.full((n_samples, *self.shape), self._value)


def test_bayesian_upde_rejects_invalid_public_run_inputs() -> None:
    phases, omegas, knm, alpha = _base_problem()
    config = BayesianUPDEConfig(n_samples=4, seed=7, n_steps=1)

    with pytest.raises(ValueError, match="phases must be 1-D"):
        bayesian_upde_run(
            phases.reshape(2, 2),
            omega=omegas,
            knm=knm,
            alpha=alpha,
            zeta=0.0,
            psi=0.0,
            config=config,
        )
    with pytest.raises(ValueError, match="alpha must have shape"):
        bayesian_upde_run(
            phases,
            omega=omegas,
            knm=knm,
            alpha=np.zeros((3, 3), dtype=np.float64),
            zeta=0.0,
            psi=0.0,
            config=config,
        )
    with pytest.raises(ValueError, match="zeta"):
        bayesian_upde_run(
            phases,
            omega=omegas,
            knm=knm,
            alpha=alpha,
            zeta=float("inf"),
            psi=0.0,
            config=config,
        )
    with pytest.raises(ValueError, match="omega must have shape"):
        bayesian_upde_run(
            phases,
            omega=np.ones(3, dtype=np.float64),
            knm=knm,
            alpha=alpha,
            zeta=0.0,
            psi=0.0,
            config=config,
        )


def test_bayesian_upde_rejects_invalid_distribution_contracts() -> None:
    phases, _, knm, alpha = _base_problem()
    config = BayesianUPDEConfig(n_samples=4, seed=7, n_steps=1)

    with pytest.raises(ValueError, match="omega distribution must have shape"):
        bayesian_upde_run(
            phases,
            omega=_ContractDistribution((3,)),
            knm=knm,
            alpha=alpha,
            zeta=0.0,
            psi=0.0,
            config=config,
        )
    with pytest.raises(ValueError, match="omega samples must have shape"):
        bayesian_upde_run(
            phases,
            omega=_ContractDistribution((4,), shape_offset=1),
            knm=knm,
            alpha=alpha,
            zeta=0.0,
            psi=0.0,
            config=config,
        )
    with pytest.raises(ValueError, match="omega samples must be finite"):
        bayesian_upde_run(
            phases,
            omega=_ContractDistribution((4,), finite=False),
            knm=knm,
            alpha=alpha,
            zeta=0.0,
            psi=0.0,
            config=config,
        )


@pytest.mark.parametrize("field", ["mean", "std"])
@pytest.mark.parametrize("alias", [["0.1", "0.2"], [0.1 + 0.2j, 0.2 + 0.1j]])
def test_gaussian_distribution_rejects_coercive_array_aliases(
    field: str,
    alias: list[object],
) -> None:
    kwargs: dict[str, object] = {
        "mean": np.array([0.1, 0.2], dtype=np.float64),
        "std": np.array([0.01, 0.02], dtype=np.float64),
    }
    kwargs[field] = alias

    with pytest.raises(ValueError, match=field):
        GaussianArrayDistribution(**kwargs)


@pytest.mark.parametrize("field", ["phases", "omega", "knm", "alpha"])
@pytest.mark.parametrize("alias_kind", ["string", "complex"])
def test_bayesian_run_rejects_coercive_array_aliases(
    field: str,
    alias_kind: str,
) -> None:
    phases, omegas, knm, alpha = _base_problem()
    payload: dict[str, object] = {
        "phases": phases,
        "omega": omegas,
        "knm": knm,
        "alpha": alpha,
    }
    source = np.asarray(payload[field])
    payload[field] = (
        source.astype(str)
        if alias_kind == "string"
        else source.astype(np.complex128) + 0.1j
    )

    with pytest.raises(ValueError, match=field):
        bayesian_upde_run(
            payload.pop("phases"),
            omega=payload["omega"],
            knm=payload["knm"],
            alpha=payload["alpha"],
            zeta=0.0,
            psi=0.0,
            config=BayesianUPDEConfig(n_samples=2, seed=3, n_steps=1),
        )


@pytest.mark.parametrize("field", ["zeta", "psi"])
@pytest.mark.parametrize("alias", [False, "0.1", 0.1 + 0.2j])
def test_bayesian_run_rejects_coercive_drive_scalars(
    field: str,
    alias: object,
) -> None:
    phases, omegas, knm, alpha = _base_problem()
    controls: dict[str, object] = {"zeta": 0.0, "psi": 0.0}
    controls[field] = alias

    with pytest.raises(ValueError, match=field):
        bayesian_upde_run(
            phases,
            omega=omegas,
            knm=knm,
            alpha=alpha,
            zeta=controls["zeta"],
            psi=controls["psi"],
            config=BayesianUPDEConfig(n_samples=2, seed=3, n_steps=1),
        )


@pytest.mark.parametrize("field", ["omega", "knm"])
@pytest.mark.parametrize("alias", [False, "0.1", 0.1 + 0.2j])
def test_bayesian_run_rejects_coercive_distribution_samples(
    field: str,
    alias: object,
) -> None:
    phases, omegas, knm, alpha = _base_problem()
    sampled: dict[str, object] = {"omega": omegas, "knm": knm}
    sampled[field] = _AliasDistribution(np.asarray(sampled[field]).shape, alias)

    with pytest.raises(ValueError, match=f"{field} samples"):
        bayesian_upde_run(
            phases,
            omega=sampled["omega"],
            knm=sampled["knm"],
            alpha=alpha,
            zeta=0.0,
            psi=0.0,
            config=BayesianUPDEConfig(n_samples=2, seed=3, n_steps=1),
        )


def test_bayesian_boundaries_preserve_real_numeric_object_arrays() -> None:
    phases, omegas, knm, alpha = _base_problem()
    result = bayesian_upde_run(
        phases.astype(object),
        omega=omegas.astype(object),
        knm=knm.astype(object),
        alpha=alpha.astype(object),
        zeta=np.float64(0.0),
        psi=np.float64(0.0),
        config=BayesianUPDEConfig(n_samples=2, seed=3, n_steps=1),
    )

    assert result.sample_count == 2
    assert np.all(np.isfinite(result.final_phase_samples))


def _posterior_fit_trajectory(
    *,
    n_steps: int = 72,
    dt: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    phases = np.array([0.0, 0.4, 1.1], dtype=np.float64)
    omegas = np.array([0.92, 1.03, 1.11], dtype=np.float64)
    knm = np.array(
        [
            [0.0, 0.11, 0.04],
            [0.18, 0.0, 0.07],
            [0.09, 0.14, 0.0],
        ],
        dtype=np.float64,
    )
    alpha = np.zeros((3, 3), dtype=np.float64)
    rows = [phases.copy()]
    current = phases
    for _ in range(n_steps):
        current = upde_run(
            current,
            omegas,
            knm,
            alpha,
            0.0,
            0.0,
            dt,
            1,
            method="rk4",
        )
        rows.append(current.copy())
    return np.asarray(rows, dtype=np.float64), omegas, knm, alpha


def test_fit_gaussian_upde_posterior_recovers_deterministic_trajectory() -> None:
    trajectory, omegas, knm, alpha = _posterior_fit_trajectory()

    fit = fit_gaussian_upde_posterior(trajectory, dt=0.02, alpha=alpha)

    assert fit.backend == "numpy_lstsq"
    assert fit.sample_count == trajectory.shape[0]
    assert fit.residual_rmse < 1e-3
    np.testing.assert_allclose(fit.omega.mean, omegas, atol=3e-2)
    np.testing.assert_allclose(fit.knm.mean, knm, atol=6e-2)
    assert np.all(np.asarray(fit.omega.std) > 0.0)
    assert np.allclose(np.diag(np.asarray(fit.knm.mean)), 0.0)
    assert np.allclose(np.diag(np.asarray(fit.knm.std)), 0.0)


def test_fit_gaussian_upde_posterior_feeds_bayesian_rollout() -> None:
    trajectory, _, _, alpha = _posterior_fit_trajectory()
    fit = fit_gaussian_upde_posterior(trajectory, dt=0.02, alpha=alpha)

    result = bayesian_upde_run(
        trajectory[-1],
        omega=fit.omega,
        knm=fit.knm,
        alpha=alpha,
        zeta=0.0,
        psi=0.0,
        config=BayesianUPDEConfig(n_samples=32, seed=5, dt=0.02, n_steps=4),
    )

    assert result.sample_count == 32
    assert result.r_sigma >= 0.0
    assert result.r_lower <= result.r_mean <= result.r_upper
    assert result.to_audit_record()["diagnostics"]["finite_samples"] is True


def test_fit_reports_the_residual_of_the_bounded_couplings() -> None:
    """A repelling edge is not representable and shows up in the residual."""
    knm = np.array([[0.0, -0.8, 0.4], [0.5, 0.0, 0.3], [0.2, 0.6, 0.0]])
    omegas = np.array([1.0, 1.7, 2.6])
    dt = 0.01
    rows = [np.array([0.3, 1.9, 4.4])]
    for _ in range(1500):
        rows.append(
            upde_run(
                rows[-1], omegas, knm, np.zeros((3, 3)), 0.0, 0.0, dt, 1, method="euler"
            )
        )
    trajectory = np.asarray(rows)
    fit = fit_gaussian_upde_posterior(trajectory, dt=dt)

    mean = np.asarray(fit.knm.mean)
    assert mean[0, 1] == 0.0
    np.testing.assert_allclose(mean[1:], knm[1:], atol=1e-3)
    theta = trajectory[:-1]
    observed = np.diff(np.unwrap(trajectory, axis=0), axis=0) / dt
    difference = theta[:, np.newaxis, :] - theta[:, :, np.newaxis]
    predicted = np.asarray(fit.omega.mean) + np.sum(mean * np.sin(difference), axis=2)
    rmse = float(np.sqrt(np.mean((observed - predicted) ** 2)))
    assert fit.residual_rmse == pytest.approx(rmse, rel=1e-6)
    assert fit.residual_rmse > 0.1
    clipped = np.maximum(knm, 0.0)
    of_clipped = omegas + np.sum(clipped * np.sin(difference), axis=2)
    assert rmse < float(np.sqrt(np.mean((observed - of_clipped) ** 2)))


def test_fit_gaussian_upde_posterior_audit_record_is_json_safe() -> None:
    trajectory, _, _, alpha = _posterior_fit_trajectory()

    fit = fit_gaussian_upde_posterior(trajectory, dt=0.02, alpha=alpha)
    record = fit.to_audit_record()

    assert record["kind"] == "gaussian_upde_posterior_fit"
    assert record["diagnostics"]["finite"] is True
    assert record["diagnostics"]["zero_diagonal"] is True
    json.dumps(record, allow_nan=False, sort_keys=True)


@pytest.mark.parametrize(
    ("trajectory", "match"),
    [
        (np.array([0.0, 1.0]), "2-D"),
        (np.array([[0.0, 0.1], [0.2, 0.3]]), "at least three"),
        (np.array([[0.0, np.nan], [0.2, 0.3], [0.4, 0.5]]), "finite"),
    ],
)
def test_fit_gaussian_upde_posterior_rejects_invalid_trajectories(
    trajectory: np.ndarray,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        fit_gaussian_upde_posterior(trajectory, dt=0.02)


def test_fit_gaussian_upde_posterior_rejects_invalid_config() -> None:
    trajectory, _, _, alpha = _posterior_fit_trajectory()

    with pytest.raises(ValueError, match="dt"):
        fit_gaussian_upde_posterior(trajectory, dt=0.0, alpha=alpha)
    with pytest.raises(ValueError, match="ridge"):
        fit_gaussian_upde_posterior(trajectory, dt=0.02, alpha=alpha, ridge=-1.0)
    with pytest.raises(ValueError, match="coupling_std_floor"):
        fit_gaussian_upde_posterior(
            trajectory,
            dt=0.02,
            alpha=alpha,
            coupling_std_floor=True,
        )
    with pytest.raises(ValueError, match="alpha"):
        fit_gaussian_upde_posterior(trajectory, dt=0.02, alpha=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="boolean"):
        fit_gaussian_upde_posterior(trajectory, dt=0.02, alpha=np.eye(3, dtype=bool))
    with pytest.raises(ValueError, match="boolean"):
        bool_trajectory = trajectory.copy().astype(object)
        bool_trajectory[1, 1] = True
        fit_gaussian_upde_posterior(bool_trajectory, dt=0.02, alpha=alpha)
