# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Ott-Antonsen mean-field reduction

"""Exact mean-field (Ott-Antonsen) reduction for globally-coupled Kuramoto.

Uses a Lorentzian ``g(ω)`` and a 5-backend fallback chain.

Dynamics
--------
On the Ott-Antonsen manifold the full N-oscillator Kuramoto system
reduces to a single complex-scalar ODE:

    dz/dt = −(Δ + iω₀)·z + (K/2)·(z − |z|²·z)

with ``z = R·e^{iψ}`` the mean-field order parameter, ``Δ`` the
half-width of the Lorentzian ``g(ω)``, ``ω₀`` its centre, and
``K`` the coupling strength.

Steady-state ``R_ss = √(1 − 2Δ/K)`` for ``K > K_c = 2Δ`` and
``R_ss = 0`` below. Reference: Ott & Antonsen 2008, *Chaos*
18(3):037113.

Numerics
--------
``run(z0, n_steps)`` is the compute-kernel path: a tight RK4 loop
on the real/imaginary components of ``z``. This is dispatched
across Rust / Mojo / Julia / Go / Python with bit-exact parity
(scalar ODE, no reduction identities, no global sums — the only
differences between backends are the rounding order of the
``k1..k4`` accumulation, which matches exactly).

The scalar-output helpers ``K_c``, ``steady_state_R`` and
``predict_from_oscillators`` stay native Python + optional Rust —
they are O(1) arithmetic or O(N) percentile work and do not
benefit from multi-language chains.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from numbers import Complex, Integral, Real
from threading import Lock
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator.upde import (
    _reduction_validation,
)
from scpn_phase_orchestrator.upde._julia_runtime import require_juliacall_main

try:
    from spo_kernel import (
        fit_lorentzian_rust as _rust_fit_lorentzian,
    )
    from spo_kernel import (
        steady_state_r_oa_rust as _rust_steady_state_r,
    )

    _HAS_RUST_SCALAR = True
except ImportError:
    _HAS_RUST_SCALAR = False

FloatArray: TypeAlias = NDArray[np.float64]
ACTIVE_BACKEND: str
AVAILABLE_BACKENDS: list[str]

__all__ = [
    "ACTIVE_BACKEND",
    "AVAILABLE_BACKENDS",
    "OAState",
    "OttAntonsenReduction",
    "reduction_backend",
]


if "OAState" not in globals():

    @dataclass
    class OAState:
        """Ott-Antonsen mean-field state: order parameter and critical coupling."""

        z: complex
        R: float
        psi: float
        K_c: float

        def __post_init__(self) -> None:
            z = _validate_finite_complex(self.z, name="z")
            r = _validate_unit_interval(self.R, name="R")
            psi = _validate_finite_real(self.psi, name="psi")
            k_c = _validate_finite_real(self.K_c, name="K_c")
            if k_c < 0.0:
                raise ValueError(f"K_c must be non-negative, got {k_c}")
            object.__setattr__(self, "z", z)
            object.__setattr__(self, "R", r)
            object.__setattr__(self, "psi", psi)
            object.__setattr__(self, "K_c", k_c)


_BACKEND_NAMES = ("rust", "mojo", "julia", "go", "python")


def _load_rust_fn() -> Callable[..., tuple[float, float, float, float]]:
    """Load the Rust Ott-Antonsen backend callable."""
    from spo_kernel import oa_run_rust

    def _rust(
        z_re: float,
        z_im: float,
        omega_0: float,
        delta: float,
        k_coupling: float,
        dt: float,
        n_steps: int,
    ) -> tuple[float, float, float, float]:
        """Call the Rust Ott-Antonsen reduction step kernel."""
        z_re, z_im, omega_0, delta, k_coupling, dt, n_steps = (
            _reduction_validation.validate_oa_inputs(
                z_re,
                z_im,
                omega_0,
                delta,
                k_coupling,
                dt,
                n_steps,
            )
        )
        re, im, r, psi = oa_run_rust(
            float(z_re),
            float(z_im),
            float(omega_0),
            float(delta),
            float(k_coupling),
            float(dt),
            int(n_steps),
        )
        return _reduction_validation.validate_oa_output(re, im, r, psi)

    return _rust


def _load_mojo_fn() -> Callable[..., tuple[float, float, float, float]]:
    # pragma: no cover — toolchain
    """Load the Mojo Ott-Antonsen backend callable."""
    from ..experimental.accelerators.upde._reduction_mojo import (
        _ensure_exe,
        oa_run_mojo,
    )

    _ensure_exe()
    return oa_run_mojo


def _load_julia_fn() -> Callable[..., tuple[float, float, float, float]]:
    # pragma: no cover — toolchain
    """Load the Julia Ott-Antonsen backend callable."""
    require_juliacall_main()

    from ..experimental.accelerators.upde._reduction_julia import (
        oa_run_julia,
    )

    return oa_run_julia


def _load_go_fn() -> Callable[..., tuple[float, float, float, float]]:
    # pragma: no cover — toolchain
    """Load the Go Ott-Antonsen backend callable."""
    from ..experimental.accelerators.upde._reduction_go import (
        _load_lib,
        oa_run_go,
    )

    _load_lib()
    return oa_run_go


_LOADERS: dict[str, Callable[[], Callable[..., tuple[float, float, float, float]]]] = {
    "rust": _load_rust_fn,
    "mojo": _load_mojo_fn,
    "julia": _load_julia_fn,
    "go": _load_go_fn,
}
_BACKEND_CACHE: dict[str, Callable[..., tuple[float, float, float, float]]] = {}
__spo_caches__: tuple[str, ...] = ("_BACKEND_CACHE",)


def _load_backend(name: str) -> Callable[..., tuple[float, float, float, float]]:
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


_BACKEND_STATE_LOCK = Lock()


def _backend_state() -> tuple[str, list[str]]:
    """Resolve backend availability once, on first computation or inspection."""
    active = globals().get("ACTIVE_BACKEND")
    available = globals().get("AVAILABLE_BACKENDS")
    if isinstance(active, str) and isinstance(available, list):
        return active, available
    with _BACKEND_STATE_LOCK:
        active = globals().get("ACTIVE_BACKEND")
        available = globals().get("AVAILABLE_BACKENDS")
        if not isinstance(active, str) or not isinstance(available, list):
            active, available = _resolve_backends()
            globals()["ACTIVE_BACKEND"] = active
            globals()["AVAILABLE_BACKENDS"] = available
    return active, available


def __getattr__(name: str) -> object:
    """Resolve public backend status only when a caller requests it."""
    if name in {"ACTIVE_BACKEND", "AVAILABLE_BACKENDS"}:
        active, available = _backend_state()
        return {"ACTIVE_BACKEND": active, "AVAILABLE_BACKENDS": available}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_NATIVE_FAILURES = (ImportError, RuntimeError, OSError, KeyError)


def _require_known_backend(backend: str) -> None:
    """Refuse an unknown owner name before any computation."""
    if backend not in (*_BACKEND_NAMES, "auto"):
        raise ValueError(f"unknown reduction backend: {backend!r}")


def _dispatch(
    backend: str = "auto",
) -> tuple[str, Callable[..., tuple[float, float, float, float]] | None]:
    """Resolve the owner of the OA integration and its callable.

    Parameters
    ----------
    backend : str
        ``"auto"`` or one of ``rust``, ``mojo``, ``julia``, ``go``, ``python``.

    Returns
    -------
    tuple[str, Callable[..., tuple[float, float, float, float]] | None]
        The owner name and its callable, or ``("python", None)``.

    Raises
    ------
    ValueError
        If ``backend`` is not a known owner.
    RuntimeError
        If an explicitly requested owner is unavailable.
    """
    _require_known_backend(backend)
    if backend == "auto":
        active, available = _backend_state()
        ordered = [active, *available]
    else:
        ordered = [backend]
    seen: set[str] = set()
    for name in ordered:
        if name in seen:
            continue
        seen.add(name)
        if name == "python":
            return "python", None
        try:
            return name, _load_backend(name)
        except _NATIVE_FAILURES as exc:
            if backend != "auto":
                raise RuntimeError(f"reduction backend {name!r} unavailable") from exc
    return "python", None


def reduction_backend(backend: str = "auto") -> str:
    """Return the owner that integrates the Ott-Antonsen ODE.

    Parameters
    ----------
    backend : str
        ``"auto"`` or an explicit owner name.

    Returns
    -------
    str
        ``rust``, ``mojo``, ``julia``, ``go`` or ``python``.

    Raises
    ------
    ValueError
        If ``backend`` is not a known owner.
    RuntimeError
        If an explicitly requested owner is unavailable.
    """
    owner, _ = _dispatch(backend)
    return owner


def _scalar_owner(backend: str) -> str:
    """Return the owner of the steady-state and Lorentzian-fit helpers.

    Only Rust and Python provide them: ``"auto"`` takes Rust when installed,
    ``"rust"`` requires it, and every other owner uses Python.
    """
    if backend == "rust" and not _HAS_RUST_SCALAR:
        raise RuntimeError("reduction backend 'rust' unavailable")
    if backend in ("auto", "rust") and _HAS_RUST_SCALAR:
        return "rust"
    return "python"


def _fit_lorentzian_python(omegas: FloatArray) -> tuple[float, float]:
    """Return ``(median, IQR / 2)`` with the nearest-rank quartiles of the Rust kernel.

    The quartiles are ``sorted[n // 4]`` and ``sorted[3n // 4]``, exactly as in
    ``fit_lorentzian_rust``, so both owners fit the same Lorentzian. A
    collapsed spread gives ``Δ = 0.01``.
    """
    ordered = np.sort(omegas)
    n = int(ordered.size)
    half = n // 2
    omega_0 = (
        float((ordered[half - 1] + ordered[half]) / 2.0)
        if n % 2 == 0
        else float(ordered[half])
    )
    q25 = float(ordered[n // 4])
    q75 = float(ordered[3 * n // 4])
    delta = (q75 - q25) / 2.0 if q75 > q25 else 0.01
    return omega_0, delta


def _validate_finite_real(value: object, *, name: str) -> float:
    """Return ``value`` as a finite real float, else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real, got {value!r}")
    coerced = float(value)
    if not np.isfinite(coerced):
        raise ValueError(f"{name} must be a finite real, got {value!r}")
    return coerced


def _validate_positive_int(value: object, *, name: str) -> int:
    """Return ``value`` as a positive integer, else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _validate_finite_complex(value: object, *, name: str) -> complex:
    """Return ``value`` as a finite complex number, else raise."""
    if isinstance(value, bool) or not isinstance(value, Complex):
        raise ValueError(f"{name} must be a finite complex scalar, got {value!r}")
    coerced = complex(value)
    if not np.isfinite(coerced.real) or not np.isfinite(coerced.imag):
        raise ValueError(f"{name} must be a finite complex scalar, got {value!r}")
    if abs(coerced) > 1.0 + 1e-12:
        raise ValueError(f"{name} must lie on the OA unit disk, got {value!r}")
    return coerced


def _validate_unit_interval(value: object, *, name: str) -> float:
    """Return ``value`` as a float in [0, 1], else raise ``ValueError``."""
    coerced = _validate_finite_real(value, name=name)
    if coerced < 0.0 or coerced > 1.0 + 1e-12:
        raise ValueError(f"{name} must lie in [0, 1], got {value!r}")
    return min(1.0, coerced)


def _oa_deriv(
    re: float,
    im: float,
    omega_0: float,
    delta: float,
    half_k: float,
) -> tuple[float, float]:
    """Return the Ott-Antonsen order-parameter derivative."""
    abs_sq = re * re + im * im
    lin_re = -delta * re + omega_0 * im
    lin_im = -delta * im - omega_0 * re
    cubic_factor = half_k * (1.0 - abs_sq)
    return (lin_re + cubic_factor * re, lin_im + cubic_factor * im)


def _python_oa_run(
    z_re: float,
    z_im: float,
    omega_0: float,
    delta: float,
    k_coupling: float,
    dt: float,
    n_steps: int,
) -> tuple[float, float, float, float]:
    """Python reference matching the Rust kernel exactly.

    Uses scalar-by-scalar RK4 on (re, im) with the same operation
    order and ``half_k = K/2`` factoring as
    ``spo-engine/src/reduction.rs``.
    """
    re, im = z_re, z_im
    half_k = k_coupling / 2.0
    for _ in range(n_steps):
        k1r, k1i = _oa_deriv(re, im, omega_0, delta, half_k)
        k2r, k2i = _oa_deriv(
            re + 0.5 * dt * k1r,
            im + 0.5 * dt * k1i,
            omega_0,
            delta,
            half_k,
        )
        k3r, k3i = _oa_deriv(
            re + 0.5 * dt * k2r,
            im + 0.5 * dt * k2i,
            omega_0,
            delta,
            half_k,
        )
        k4r, k4i = _oa_deriv(
            re + dt * k3r,
            im + dt * k3i,
            omega_0,
            delta,
            half_k,
        )
        re += (dt / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
        im += (dt / 6.0) * (k1i + 2.0 * k2i + 2.0 * k3i + k4i)
    r = (re * re + im * im) ** 0.5
    import math

    psi = math.atan2(im, re)
    return re, im, r, psi


class OttAntonsenReduction:
    """Ott-Antonsen mean-field reduction for globally-coupled Kuramoto.

    The class stores ``(ω₀, Δ, K, dt)`` and exposes ``K_c``,
    ``steady_state_R()``, ``step(z)``, ``run(z0, n_steps)`` and
    ``predict_from_oscillators(omegas, K)``. ``run`` is dispatched
    across the 5-backend chain; the scalar helpers stay Python +
    optional Rust.
    """

    def __init__(
        self,
        omega_0: float,
        delta: float,
        K: float,
        dt: float = 0.01,
        backend: str = "auto",
    ):
        """Validate the Lorentzian, coupling, step and owner of the reduction.

        Parameters
        ----------
        omega_0 : float
            Lorentzian centre frequency.
        delta : float
            Lorentzian half-width, non-negative.
        K : float
            Global coupling strength.
        dt : float
            RK4 step, positive.
        backend : str
            Owner of the integration (``"auto"`` or ``rust``, ``mojo``,
            ``julia``, ``go``, ``python``). The steady-state and fit helpers
            use Rust when it owns the call or ``"auto"`` finds it installed,
            and Python otherwise. A named owner that is absent raises
            ``RuntimeError`` when used.

        Raises
        ------
        ValueError
            If a parameter or the backend name is invalid.
        """
        _require_known_backend(backend)
        omega_0 = _validate_finite_real(omega_0, name="omega_0")
        delta = _validate_finite_real(delta, name="delta")
        K = _validate_finite_real(K, name="K")
        dt = _validate_finite_real(dt, name="dt")
        if delta < 0:
            raise ValueError(f"delta (half-width) must be non-negative, got {delta}")
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        self._omega_0 = omega_0
        self._delta = delta
        self._K = K
        self._dt = dt
        self._backend = backend

    @property
    def K_c(self) -> float:
        """Critical coupling ``K_c = 2Δ``.

        Returns
        -------
        float
            Critical coupling ``K_c = 2Δ``.
        """
        return 2.0 * self._delta

    def steady_state_R(self) -> float:
        """Return the analytical steady-state ``R_ss = √(1 − 2Δ/K)`` for ``K > K_c``.

        Returns
        -------
        float
            Return the analytical steady-state ``R_ss = √(1 − 2Δ/K)`` for ``K > K_c``.
        """
        if _scalar_owner(self._backend) == "rust":
            value = _rust_steady_state_r(self._delta, self._K)
        elif self.K_c >= self._K:
            value = 0.0
        else:
            value = (1.0 - 2.0 * self._delta / self._K) ** 0.5
        return _reduction_validation.validate_oa_steady_state_output(value)

    def step(self, z: complex) -> complex:
        """Single RK4 step on the OA ODE.

        Parameters
        ----------
        z : complex
            Complex Ott-Antonsen order parameter.

        Returns
        -------
        complex
            The complex order parameter after one RK4 step.
        """
        z = _validate_finite_complex(z, name="z")
        re, im, _, _ = self._run_scalar(z.real, z.imag, n_steps=1)
        return complex(re, im)

    def run(self, z0: complex, n_steps: int) -> OAState:
        """Integrate ``n_steps`` RK4 steps; return the final ``OAState``.

        Parameters
        ----------
        z0 : complex
            Initial complex Ott-Antonsen order parameter.
        n_steps : int
            Number of integration steps to run.

        Returns
        -------
        OAState
            The final ``OAState`` after ``n_steps`` RK4 steps.
        """
        z0 = _validate_finite_complex(z0, name="z0")
        n_steps = _validate_positive_int(n_steps, name="n_steps")
        re, im, r, psi = self._run_scalar(z0.real, z0.imag, n_steps)
        return OAState(z=complex(re, im), R=r, psi=psi, K_c=self.K_c)

    def _run_scalar(
        self,
        z_re: float,
        z_im: float,
        n_steps: int,
    ) -> tuple[float, float, float, float]:
        """Run the scalar Ott-Antonsen reduction and return the trajectory."""
        n_steps = _validate_positive_int(n_steps, name="n_steps")
        _, backend_fn = _dispatch(self._backend)
        if backend_fn is not None:
            return _reduction_validation.validate_oa_output(
                *backend_fn(
                    z_re,
                    z_im,
                    self._omega_0,
                    self._delta,
                    self._K,
                    self._dt,
                    int(n_steps),
                )
            )
        return _python_oa_run(
            z_re,
            z_im,
            self._omega_0,
            self._delta,
            self._K,
            self._dt,
            int(n_steps),
        )

    def predict_from_oscillators(
        self,
        omegas: FloatArray,
        K: float,
    ) -> OAState:
        """Fit a Lorentzian to ``omegas`` and return the relaxed ``OAState``.

        Parameters
        ----------
        omegas : FloatArray
            Natural frequencies in rad/s, shape ``(N,)``.
        K : float
            Global coupling strength.

        Returns
        -------
        OAState
            The relaxed ``OAState`` for the fitted Lorentzian.
        """
        omegas64 = _reduction_validation.validate_oa_frequency_sample(
            omegas,
            name="omegas",
        )
        K = _validate_finite_real(K, name="K")
        if _scalar_owner(self._backend) == "rust":
            omega_0, delta = _rust_fit_lorentzian(omegas64)
        else:
            omega_0, delta = _fit_lorentzian_python(omegas64)
        reducer = OttAntonsenReduction(
            omega_0, delta, K, dt=self._dt, backend=self._backend
        )
        return reducer.run(complex(0.01, 0.0), n_steps=int(10.0 / self._dt))
