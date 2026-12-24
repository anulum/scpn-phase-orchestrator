# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Simplicial (higher-order) Kuramoto coupling

"""Pairwise + all-to-all 3-body (simplicial) Kuramoto with a 5-backend chain.

Model
-----
    dθ_i/dt = ω_i
              + (σ₁/N) · Σ_j A_ij · sin(θ_j − θ_i)
              + (σ₂/N²) · Σ_{j,k} sin(θ_j + θ_k − 2θ_i)
              + ζ · sin(ψ − θ_i)

σ₂ > 0 drives **explosive (first-order) transitions** and shrinks
basins of attraction while improving the locking stability of
already-synchronous states (Gambuzza et al. 2023; Tang et al. 2025).

Closed form for the 3-body sum
------------------------------
Expanding ``sin(θ_j + θ_k − 2θ_i) = sin((θ_j − θ_i) + (θ_k − θ_i))``
and separating the cross terms gives

    Σ_{j,k} sin(θ_j + θ_k − 2θ_i) = 2 · S_i · C_i

with

    S_i = Σ_j sin(θ_j − θ_i) = (Σ sin θ)·cos θ_i − (Σ cos θ)·sin θ_i
    C_i = Σ_j cos(θ_j − θ_i) = (Σ cos θ)·cos θ_i + (Σ sin θ)·sin θ_i

So the 3-body contribution is evaluated in **O(N²)** (not O(N³))
using two global sums plus the per-node sincos expansion. All five
backends use this identity; the pairwise path matches the Rust
kernel's sincos expansion on the alpha-zero branch and the direct
``sin(diff)`` form otherwise, giving bit-exact parity.
"""

from __future__ import annotations

from collections.abc import Callable
from numbers import Integral, Real

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator._array_types import require_real_values
from scpn_phase_orchestrator.upde import (
    _simplicial_validation,
)
from scpn_phase_orchestrator.upde._julia_runtime import require_juliacall_main
from scpn_phase_orchestrator.upde._phase_wrap import wrap_phases

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


__all__ = [
    "ACTIVE_BACKEND",
    "AVAILABLE_BACKENDS",
    "SimplicialEngine",
]


_BACKEND_NAMES = ("rust", "mojo", "julia", "go", "python")


def _load_rust_fn() -> Callable[..., FloatArray]:
    """Load the Rust simplicial backend callable."""
    from spo_kernel import simplicial_run_rust

    def _rust(
        phases: FloatArray,
        omegas: FloatArray,
        knm_flat: FloatArray,
        alpha_flat: FloatArray,
        n: int,
        zeta: float,
        psi: float,
        sigma2: float,
        dt: float,
        n_steps: int,
    ) -> FloatArray:
        """Call the Rust simplicial (3-body) Kuramoto step kernel."""
        return _simplicial_validation.validate_simplicial_output(
            simplicial_run_rust(
                np.ascontiguousarray(phases, dtype=np.float64),
                np.ascontiguousarray(omegas, dtype=np.float64),
                np.ascontiguousarray(knm_flat, dtype=np.float64),
                np.ascontiguousarray(alpha_flat, dtype=np.float64),
                int(n),
                float(zeta),
                float(psi),
                float(sigma2),
                float(dt),
                int(n_steps),
            ),
            n=int(n),
        )

    return _rust


def _load_mojo_fn() -> Callable[..., FloatArray]:
    # pragma: no cover — toolchain
    """Load the Mojo simplicial backend callable."""
    from ..experimental.accelerators.upde._simplicial_mojo import (
        _ensure_exe,
        simplicial_run_mojo,
    )

    _ensure_exe()
    return simplicial_run_mojo


def _load_julia_fn() -> Callable[..., FloatArray]:
    # pragma: no cover — toolchain
    """Load the Julia simplicial backend callable."""
    require_juliacall_main()

    from ..experimental.accelerators.upde._simplicial_julia import (
        simplicial_run_julia,
    )

    return simplicial_run_julia


def _load_go_fn() -> Callable[..., FloatArray]:
    # pragma: no cover — toolchain
    """Load the Go simplicial backend callable."""
    from ..experimental.accelerators.upde._simplicial_go import (
        _load_lib,
        simplicial_run_go,
    )

    _load_lib()
    return simplicial_run_go


_LOADERS: dict[str, Callable[[], Callable[..., FloatArray]]] = {
    "rust": _load_rust_fn,
    "mojo": _load_mojo_fn,
    "julia": _load_julia_fn,
    "go": _load_go_fn,
}
_BACKEND_CACHE: dict[str, Callable[..., FloatArray]] = {}
__spo_caches__: tuple[str, ...] = ("_BACKEND_CACHE",)


def _load_backend(name: str) -> Callable[..., FloatArray]:
    """Load and cache the named backend callable."""
    cached = _BACKEND_CACHE.get(name)
    if cached is not None:
        return cached
    loaded = _LOADERS[name]()
    _BACKEND_CACHE[name] = loaded
    return loaded


def _resolve_backends() -> tuple[str, list[str]]:
    """Resolve the active and available backends, fastest-first."""
    available: list[str] = []
    for name in _BACKEND_NAMES[:-1]:
        try:
            _load_backend(name)
        except (ImportError, RuntimeError, OSError, KeyError):
            continue
        available.append(name)
    available.append("python")
    return available[0], available


ACTIVE_BACKEND, AVAILABLE_BACKENDS = _resolve_backends()


def _dispatch() -> Callable[..., FloatArray] | None:
    """Return the fastest available backend callable, or ``None`` for Python."""
    ordered_backends = [ACTIVE_BACKEND] + list(AVAILABLE_BACKENDS)
    deduped: list[str] = []
    for backend in ordered_backends:
        if backend in deduped:
            continue
        deduped.append(backend)
    for backend in deduped:
        if backend == "python":
            return None
        try:
            return _load_backend(backend)
        except (ImportError, RuntimeError, OSError, KeyError):
            continue
    return None


def _validate_positive_int(value: object, *, name: str) -> int:
    """Return ``value`` as a positive integer, else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be >= 1 as a non-boolean integer, got {value!r}")
    return int(value)


def _validate_nonnegative_int(value: object, *, name: str) -> int:
    """Return ``value`` as a non-negative integer, else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be >= 0 as a non-boolean integer, got {value!r}")
    return int(value)


def _validate_positive_float(value: object, *, name: str) -> float:
    """Return ``value`` as a strictly positive finite float, else raise."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be positive finite real, got {value!r}")
    coerced = float(value)
    if not np.isfinite(coerced) or coerced <= 0.0:
        raise ValueError(f"{name} must be positive finite real, got {value!r}")
    return coerced


def _validate_nonnegative_float(value: object, *, name: str) -> float:
    """Return ``value`` as a non-negative finite float, else raise."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be non-negative finite real, got {value!r}")
    coerced = float(value)
    if not np.isfinite(coerced) or coerced < 0.0:
        raise ValueError(f"{name} must be non-negative finite real, got {value!r}")
    return coerced


def _validate_finite_float(value: object, *, name: str) -> float:
    """Return ``value`` as a finite float, else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be finite real, got {value!r}")
    coerced = float(value)
    if not np.isfinite(coerced):
        raise ValueError(f"{name} must be finite real, got {value!r}")
    return coerced


def _validate_state_array(
    value: object,
    *,
    name: str,
    shape: tuple[int, ...],
) -> FloatArray:
    """Return the state as a validated finite array, else raise."""
    arr = value if isinstance(value, np.ndarray) else np.asarray(value)
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
    ):
        raise ValueError(f"{name} must contain finite reals, got {arr.dtype}")
    try:
        require_real_values(value, name=name, allow_object=True)
        require_real_values(value, name=name)
        arr = arr.astype(np.float64, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite float array") from exc
    if arr.shape != shape:
        raise ValueError(f"{name} shape {arr.shape} does not match {shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _validate_backend_result(
    value: object,
    *,
    name: str,
    n: int,
) -> FloatArray:
    """Return validated backend torus phases, else raise ``ValueError``."""
    try:
        return _simplicial_validation.validate_simplicial_output(value, n=n)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from exc


def _python_run(
    phases: FloatArray,
    omegas: FloatArray,
    knm_flat: FloatArray,
    alpha_flat: FloatArray,
    n: int,
    zeta: float,
    psi: float,
    sigma2: float,
    dt: float,
    n_steps: int,
) -> FloatArray:
    """Python reference aligned to the Rust kernel exactly.

    Uses the sincos expansion for the pairwise alpha-zero fast
    path and the closed-form ``2·S_i·C_i`` identity (with global
    sin/cos sums) for the 3-body term.
    """
    p = np.asarray(phases, dtype=np.float64).copy()
    om = np.asarray(omegas, dtype=np.float64)
    knm = knm_flat.reshape(n, n)
    alpha = alpha_flat.reshape(n, n)
    alpha_zero = bool(np.all(alpha == 0.0))
    use3 = sigma2 != 0.0 and n >= 3
    inv_n2 = sigma2 / (n * n) if n > 0 else 0.0

    for _ in range(n_steps):
        s = np.sin(p)
        c = np.cos(p)
        if alpha_zero:
            sin_diff = (
                s[np.newaxis, :] * c[:, np.newaxis]
                - c[np.newaxis, :] * s[:, np.newaxis]
            )
            pairwise = np.sum(knm * sin_diff, axis=1)
        else:
            diff = p[np.newaxis, :] - p[:, np.newaxis] - alpha
            pairwise = np.sum(knm * np.sin(diff), axis=1)
        deriv = om + pairwise
        if use3:
            gs = float(np.sum(s))
            gc = float(np.sum(c))
            # S_i = gs·c_i − gc·s_i,  C_i = gc·c_i + gs·s_i
            S_i = gs * c - gc * s
            C_i = gc * c + gs * s
            deriv = deriv + 2.0 * S_i * C_i * inv_n2
        if zeta != 0.0:
            deriv = deriv + zeta * np.sin(psi - p)
        p = wrap_phases(p + dt * deriv)
    return p


class SimplicialEngine:
    """Pairwise + simplicial (3-body, all-to-all) Kuramoto stepper.

    The engine's geometry is ``(n, dt, σ₂)``; the step itself is
    stateless: ``(phases, omegas, K, α, ζ, ψ) → new_phases``.
    """

    def __init__(self, n_oscillators: int, dt: float, sigma2: float = 0.0):
        """Initialise the simplicial Kuramoto stepper.

        Parameters
        ----------
        n_oscillators : int
            Number of oscillators in the fixed engine geometry.
        dt : float
            Positive Euler timestep in seconds.
        sigma2 : float, default=0.0
            Non-negative all-to-all triadic coupling strength.
        """
        self._n = _validate_positive_int(n_oscillators, name="n_oscillators")
        self._dt = _validate_positive_float(dt, name="dt")
        self._sigma2 = _validate_nonnegative_float(sigma2, name="sigma2")

    @property
    def sigma2(self) -> float:
        """Return the configured all-to-all triadic coupling strength.

        Returns
        -------
        float
            Return the configured all-to-all triadic coupling strength.
        """
        return self._sigma2

    @sigma2.setter
    def sigma2(self, value: float) -> None:
        """Update triadic coupling strength after finite non-negative validation.

        Parameters
        ----------
        value : float
            The new value to set.
        """
        self._sigma2 = _validate_nonnegative_float(value, name="sigma2")

    def step(
        self,
        phases: FloatArray,
        omegas: FloatArray,
        knm: FloatArray,
        zeta: float,
        psi: float,
        alpha: FloatArray,
    ) -> FloatArray:
        """Advance one pairwise-plus-simplicial Kuramoto timestep.

        Parameters
        ----------
        phases : FloatArray
            Oscillator phases in radians, shape ``(N,)``.
        omegas : FloatArray
            Natural frequencies in rad/s, shape ``(N,)``.
        knm : FloatArray
            Coupling matrix ``K_nm``, shape ``(N, N)``.
        zeta : float
            External drive strength ``ζ``.
        psi : float
            External drive reference phase ``Ψ`` in radians.
        alpha : FloatArray
            Phase-lag matrix in radians, shape ``(N, N)``, or ``None`` for no lag.

        Returns
        -------
        FloatArray
            The phases after one pairwise-plus-simplicial step.
        """
        return self.run(phases, omegas, knm, zeta, psi, alpha, n_steps=1)

    def run(
        self,
        phases: FloatArray,
        omegas: FloatArray,
        knm: FloatArray,
        zeta: float,
        psi: float,
        alpha: FloatArray,
        n_steps: int,
    ) -> FloatArray:
        """Integrate pairwise-plus-simplicial Kuramoto dynamics.

        Parameters
        ----------
        phases : FloatArray
            Oscillator phases in radians, shape ``(N,)``.
        omegas : FloatArray
            Natural frequencies in rad/s, shape ``(N,)``.
        knm : FloatArray
            Coupling matrix ``K_nm``, shape ``(N, N)``.
        zeta : float
            External drive strength ``ζ``.
        psi : float
            External drive reference phase ``Ψ`` in radians.
        alpha : FloatArray
            Phase-lag matrix in radians, shape ``(N, N)``, or ``None`` for no lag.
        n_steps : int
            Number of integration steps to run.

        Returns
        -------
        FloatArray
            The final phases after ``n_steps`` simplicial steps.

        Raises
        ------
        ValueError
            If ``n_steps`` is negative or the state arrays are invalid.
        """
        n_steps = _validate_nonnegative_int(n_steps, name="n_steps")
        phases64 = _validate_state_array(phases, name="phases", shape=(self._n,))
        omegas64 = _validate_state_array(omegas, name="omegas", shape=(self._n,))
        knm64 = _validate_state_array(knm, name="knm", shape=(self._n, self._n))
        if np.any(np.diag(knm64) != 0.0):
            raise ValueError("knm diagonal must be exactly zero")
        alpha64 = _validate_state_array(alpha, name="alpha", shape=(self._n, self._n))
        zeta = _validate_finite_float(zeta, name="zeta")
        psi = _validate_finite_float(psi, name="psi")
        if n_steps == 0:
            return np.asarray(phases64, dtype=np.float64).copy()
        knm_flat = knm64.ravel()
        alpha_flat = alpha64.ravel()
        backend_fn = _dispatch()
        if backend_fn is not None:
            try:
                backend_out = backend_fn(
                    phases64,
                    omegas64,
                    knm_flat,
                    alpha_flat,
                    self._n,
                    zeta,
                    psi,
                    float(self._sigma2),
                    float(self._dt),
                    int(n_steps),
                )
            except (ImportError, RuntimeError, OSError, KeyError):
                return _validate_backend_result(
                    _python_run(
                        phases64,
                        omegas64,
                        knm_flat,
                        alpha_flat,
                        self._n,
                        zeta,
                        psi,
                        float(self._sigma2),
                        float(self._dt),
                        int(n_steps),
                    ),
                    name="backend output",
                    n=self._n,
                )
            return _validate_backend_result(
                backend_out,
                name="backend output",
                n=self._n,
            )
        return _validate_backend_result(
            _python_run(
                phases64,
                omegas64,
                knm_flat,
                alpha_flat,
                self._n,
                zeta,
                psi,
                float(self._sigma2),
                float(self._dt),
                int(n_steps),
            ),
            name="backend output",
            n=self._n,
        )

    def order_parameter(self, phases: FloatArray) -> float:
        """Compute the standard Kuramoto R = |<exp(iθ)>|.

        Parameters
        ----------
        phases : FloatArray
            Oscillator phases in radians, shape ``(N,)``.

        Returns
        -------
        float
            The Kuramoto order parameter ``R``.
        """
        phases64 = _validate_state_array(
            phases,
            name="phases",
            shape=(self._n,),
        )
        return float(np.abs(np.mean(np.exp(1j * phases64))))
