# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Cross-backend parity for coupling.spectral

"""Cross-backend parity for ``coupling.spectral``.

Tolerance notes
---------------
LAPACK-based backends (Rust, Julia, Mojo, Python) agree to
``~1e-15`` on eigenvalues. Go uses ``gonum.EigenSym`` — a
pure-Go symmetric solver — which drifts by up to ``~1e-13``
on well-conditioned Laplacians.

Eigenvectors carry a ``±sign`` ambiguity inherent to
eigendecomposition. Parity is checked on ``|v|`` element-wise
or via the eigen-equation residual ``||L·v − λ·v||`` rather
than on raw values.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from typing import get_type_hints

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from scpn_phase_orchestrator.coupling import (
    _spectral_validation as spectral_validation,
)
from scpn_phase_orchestrator.coupling import spectral as s_mod
from scpn_phase_orchestrator.coupling.spectral import (
    fiedler_value,
    fiedler_vector,
    graph_laplacian,
    spectral_eig,
    spectral_gap,
)
from scpn_phase_orchestrator.experimental.accelerators.coupling._spectral_go import (
    spectral_eig_go,
)
from scpn_phase_orchestrator.experimental.accelerators.coupling._spectral_julia import (
    spectral_eig_julia,
)
from scpn_phase_orchestrator.experimental.accelerators.coupling._spectral_mojo import (
    spectral_eig_mojo,
)
from tests.typing_contracts import assert_precise_ndarray_hint

TOL_LAPACK = 1e-12
TOL_LAPACK_RESIDUAL = 5e-12  # ||L·v − λ·v||max is looser than eigenvalue parity
TOL_GONUM = 1e-11  # gonum EigenSym vs LAPACK
TOL_MOJO = 1e-10  # subprocess text round-trip on top of LAPACK
SpectralDirectBackend = Callable[[np.ndarray, object], tuple[np.ndarray, np.ndarray]]


def test__spectral_validation_helper_is_directly_linked_to_backend_tests() -> None:
    assert callable(spectral_validation.validate_spectral_backend_inputs)
    assert callable(spectral_validation.validate_spectral_backend_output)


@contextlib.contextmanager
def _force(name: str) -> Iterator[None]:
    prev = s_mod.ACTIVE_BACKEND
    s_mod.ACTIVE_BACKEND = name
    s_mod._PRIM_CACHE.clear()
    s_mod._RUST_CACHE = None
    try:
        yield
    finally:
        s_mod.ACTIVE_BACKEND = prev
        s_mod._PRIM_CACHE.clear()
        s_mod._RUST_CACHE = None


def _problem(seed: int, n: int = 6) -> np.ndarray:
    rng = np.random.default_rng(seed)
    W = rng.uniform(0, 1, (n, n))
    W = (W + W.T) / 2
    np.fill_diagonal(W, 0.0)
    return W


def _asymmetric_problem() -> np.ndarray:
    return np.array(
        [
            [0.0, 2.0, 0.0],
            [6.0, 0.0, 4.0],
            [8.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )


class TestDirectBackendBoundaryContracts:
    """Direct optional spectral backends validate before runtime loading."""

    @pytest.mark.parametrize(
        "backend",
        [
            spectral_eig_go,
            spectral_eig_julia,
            spectral_eig_mojo,
        ],
    )
    @pytest.mark.parametrize(
        ("knm_flat", "n", "error", "match"),
        [
            (np.array([True, False, False, True]), 2, ValueError, "boolean"),
            (np.array([0.0, np.nan, 0.0, 0.0]), 2, ValueError, "finite"),
            (
                np.array([0.0, 1.0 + 0.0j, 0.0, 0.0]),
                2,
                ValueError,
                "real-valued",
            ),
            (
                np.array([0.0, 1.0 + 1.0j, 0.0, 0.0], dtype=object),
                2,
                ValueError,
                "real-valued",
            ),
            (
                np.array(["0.0", "0.4", "0.4", "0.0"], dtype=object),
                2,
                ValueError,
                "numeric-string",
            ),
            (np.zeros((2, 2)), 2, ValueError, "one-dimensional"),
            (np.zeros(3), 2, ValueError, "n\\*n"),
            (np.zeros(4), True, ValueError, "n"),
            (np.zeros(4), "2", ValueError, "numeric-string"),
            (np.zeros(4), -1, ValueError, "n"),
        ],
    )
    def test_validation_precedes_runtime_load(
        self,
        backend: SpectralDirectBackend,
        knm_flat: np.ndarray,
        n: object,
        error: type[Exception],
        match: str,
    ) -> None:
        with pytest.raises(error, match=match):
            backend(knm_flat, n)

    @pytest.mark.parametrize(
        "backend",
        [
            spectral_eig_go,
            spectral_eig_julia,
            spectral_eig_mojo,
        ],
    )
    def test_empty_spectral_problem_returns_empty_vectors_before_runtime_load(
        self,
        backend: SpectralDirectBackend,
    ) -> None:
        eigvals, fiedler = backend(np.array([], dtype=np.float64), 0)
        assert eigvals.dtype == np.float64
        assert fiedler.dtype == np.float64
        assert eigvals.shape == fiedler.shape == (0,)


def _run_backend(
    backend: str, seed: int, n: int = 6
) -> tuple[float, np.ndarray, float, np.ndarray]:
    if backend not in s_mod.AVAILABLE_BACKENDS:
        pytest.skip(f"backend {backend!r} unavailable")
    W = _problem(seed, n)
    with _force(backend):
        lam2 = fiedler_value(W)
        v2 = fiedler_vector(W)
        gap = spectral_gap(W)
        eigvals, _ = spectral_eig(W)
    return lam2, v2, gap, eigvals


class TestEigenvalueParity:
    def test_rust(self) -> None:
        _, _, _, ref = _run_backend("python", 0)
        _, _, _, got = _run_backend("rust", 0)
        assert np.max(np.abs(got - ref)) < TOL_LAPACK

    def test_julia(self) -> None:
        _, _, _, ref = _run_backend("python", 1)
        _, _, _, got = _run_backend("julia", 1)
        assert np.max(np.abs(got - ref)) < TOL_LAPACK

    def test_go(self) -> None:
        _, _, _, ref = _run_backend("python", 2)
        _, _, _, got = _run_backend("go", 2)
        assert np.max(np.abs(got - ref)) < TOL_GONUM

    def test_mojo(self) -> None:
        _, _, _, ref = _run_backend("python", 3, n=5)
        _, _, _, got = _run_backend("mojo", 3, n=5)
        assert np.max(np.abs(got - ref)) < TOL_MOJO


class TestAsymmetricReciprocalCouplingParity:
    """Backend contract for asymmetric measured coupling: every backend
    must reduce reciprocal magnitudes before Laplacian degree construction."""

    def _check(self, backend: str, tol: float) -> None:
        if backend not in s_mod.AVAILABLE_BACKENDS:
            pytest.skip(f"backend {backend!r} unavailable")
        W = _asymmetric_problem()
        with _force("python"):
            ref, _ = spectral_eig(W)
        with _force(backend):
            got, _ = spectral_eig(W)
        np.testing.assert_allclose(got, ref, atol=tol)

    def test_rust(self) -> None:
        self._check("rust", TOL_LAPACK)

    def test_julia(self) -> None:
        self._check("julia", TOL_LAPACK)

    def test_go(self) -> None:
        self._check("go", TOL_GONUM)

    def test_mojo(self) -> None:
        self._check("mojo", TOL_MOJO)


class TestFiedlerValueParity:
    """``λ₂`` is a specific eigenvalue — sign-stable, so
    absolute difference works directly."""

    def test_rust(self) -> None:
        ref, *_ = _run_backend("python", 4)
        got, *_ = _run_backend("rust", 4)
        assert abs(got - ref) < TOL_LAPACK

    def test_julia(self) -> None:
        ref, *_ = _run_backend("python", 5)
        got, *_ = _run_backend("julia", 5)
        assert abs(got - ref) < TOL_LAPACK

    def test_go(self) -> None:
        ref, *_ = _run_backend("python", 6)
        got, *_ = _run_backend("go", 6)
        assert abs(got - ref) < TOL_GONUM

    def test_mojo(self) -> None:
        ref, *_ = _run_backend("python", 7, n=5)
        got, *_ = _run_backend("mojo", 7, n=5)
        assert abs(got - ref) < TOL_MOJO


class TestFiedlerVectorResidual:
    """Verify the eigen-equation ``L·v₂ = λ₂·v₂`` rather than
    comparing raw eigenvector values — the ``±sign`` ambiguity
    makes element-wise comparison unreliable across backends."""

    def _check(self, backend: str, seed: int, n: int, tol: float) -> None:
        if backend not in s_mod.AVAILABLE_BACKENDS:
            pytest.skip(f"backend {backend!r} unavailable")
        W = _problem(seed, n)
        L = graph_laplacian(W)
        with _force(backend):
            lam2 = fiedler_value(W)
            v2 = fiedler_vector(W)
        residual = L @ v2 - lam2 * v2
        assert np.max(np.abs(residual)) < tol

    def test_rust(self) -> None:
        self._check("rust", 10, 6, TOL_LAPACK_RESIDUAL)

    def test_julia(self) -> None:
        self._check("julia", 11, 6, TOL_LAPACK_RESIDUAL)

    def test_go(self) -> None:
        self._check("go", 12, 6, TOL_GONUM)

    def test_mojo(self) -> None:
        self._check("mojo", 13, 5, TOL_MOJO)


class TestHypothesisParity:
    @given(
        n=st.integers(min_value=3, max_value=8),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        max_examples=6,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_rust_hypothesis(self, n: int, seed: int) -> None:
        if "rust" not in s_mod.AVAILABLE_BACKENDS:
            pytest.skip("rust unavailable")
        _, _, _, ref = _run_backend("python", seed, n=n)
        _, _, _, got = _run_backend("rust", seed, n=n)
        assert np.max(np.abs(got - ref)) < TOL_LAPACK

    @given(
        n=st.integers(min_value=3, max_value=8),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        max_examples=6,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_go_hypothesis(self, n: int, seed: int) -> None:
        if "go" not in s_mod.AVAILABLE_BACKENDS:
            pytest.skip("go unavailable")
        _, _, _, ref = _run_backend("python", seed, n=n)
        _, _, _, got = _run_backend("go", seed, n=n)
        assert np.max(np.abs(got - ref)) < TOL_GONUM


class TestBackendTypingContracts:
    @pytest.mark.parametrize(
        ("fn", "label"),
        [
            (spectral_eig_go, "go"),
            (spectral_eig_julia, "julia"),
            (spectral_eig_mojo, "mojo"),
        ],
    )
    def test_backend_annotations_use_float64_ndarray(
        self, fn: Callable[..., object], label: str
    ) -> None:
        hints = get_type_hints(fn)
        for name in ("knm_flat", "return"):
            text = str(hints[name])
            assert_precise_ndarray_hint(
                hints[name],
                context=f"{label}:{name}",
            )
            assert "numpy.float64" in text, f"{label}:{name} missing float64 annotation"
