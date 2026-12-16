# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Lyapunov stability monitor

"""Lyapunov stability monitor with a 5-backend fallback chain.

Two public surfaces:

* :class:`LyapunovGuard` — stateful observer that tracks the Lyapunov
  function ``V(θ) = -(K/2N) Σ_ij A_ij cos(θ_i − θ_j)``, its numerical
  time derivative, and basin-of-attraction membership (van Hemmen &
  Wreszinski 1993). Single-backend NumPy; inexpensive per call.
* :func:`lyapunov_spectrum` — full Lyapunov spectrum via periodic QR
  reorthogonalisation (Benettin 1980 / Shimada-Nagashima 1979). Multi-
  backend; the heavy kernel is dispatched to Rust → Mojo → Julia → Go
  → Python in order of availability.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from numbers import Integral, Real
from typing import TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator._array_types import require_real_values
from scpn_phase_orchestrator.monitor._julia_runtime import require_juliacall_main

__all__ = [
    "ACTIVE_BACKEND",
    "AVAILABLE_BACKENDS",
    "LyapunovGuard",
    "LyapunovState",
    "lyapunov_backend",
    "lyapunov_spectrum",
]

FloatArray: TypeAlias = NDArray[np.float64]
LyapunovBackendFn: TypeAlias = Callable[
    [FloatArray, FloatArray, FloatArray, FloatArray, float, int, int, float, float],
    FloatArray,
]


_BACKEND_NAMES = ("rust", "mojo", "julia", "go", "python")


def _load_rust_fn() -> LyapunovBackendFn:
    """Load the Rust Lyapunov backend callable."""
    kernel = import_module("spo_kernel")
    return cast("LyapunovBackendFn", vars(kernel)["lyapunov_spectrum_rust"])


def _load_mojo_fn() -> LyapunovBackendFn:
    """Load the Mojo Lyapunov backend callable."""
    from ..experimental.accelerators.monitor._lyapunov_mojo import (
        _ensure_exe,
        lyapunov_spectrum_mojo,
    )

    _ensure_exe()
    return cast("LyapunovBackendFn", lyapunov_spectrum_mojo)


def _load_julia_fn() -> LyapunovBackendFn:
    """Load the Julia Lyapunov backend callable."""
    require_juliacall_main()
    from ..experimental.accelerators.monitor._lyapunov_julia import (
        lyapunov_spectrum_julia,
    )

    return cast("LyapunovBackendFn", lyapunov_spectrum_julia)


def _load_go_fn() -> LyapunovBackendFn:
    """Load the Go Lyapunov backend callable."""
    from ..experimental.accelerators.monitor._lyapunov_go import (
        _load_lib,
        lyapunov_spectrum_go,
    )

    _load_lib()
    return cast("LyapunovBackendFn", lyapunov_spectrum_go)


_LOADERS: dict[str, Callable[[], LyapunovBackendFn]] = {
    "rust": _load_rust_fn,
    "mojo": _load_mojo_fn,
    "julia": _load_julia_fn,
    "go": _load_go_fn,
}
_BACKEND_CACHE: dict[str, LyapunovBackendFn] = {}
__spo_caches__: tuple[str, ...] = ("_BACKEND_CACHE",)


def _load_backend(name: str) -> LyapunovBackendFn:
    """Load and cache the named backend callable."""
    cached = _BACKEND_CACHE.get(name)
    if cached is not None:
        return cached
    loaded = _LOADERS[name]()
    _BACKEND_CACHE[name] = loaded
    return loaded


def _resolve_backends() -> tuple[str, list[str]]:
    """Resolve the active and available backends, fastest-first."""
    _BACKEND_CACHE.clear()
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


_NATIVE_FAILURES = (ImportError, RuntimeError, OSError, KeyError)


def _require_known_backend(backend: str) -> None:
    """Refuse an unknown owner name before any computation."""
    if backend not in (*_BACKEND_NAMES, "auto"):
        raise ValueError(f"unknown Lyapunov backend: {backend!r}")


def _dispatch(backend: str = "auto") -> tuple[str, LyapunovBackendFn | None]:
    """Resolve the spectrum owner and its callable.

    Parameters
    ----------
    backend : str
        ``"auto"`` or one of ``rust``, ``mojo``, ``julia``, ``go``, ``python``.

    Returns
    -------
    tuple[str, LyapunovBackendFn | None]
        The owner name and its callable, or ``("python", None)``.

    Raises
    ------
    ValueError
        If ``backend`` is not a known owner.
    RuntimeError
        If an explicitly requested owner is unavailable.
    """
    _require_known_backend(backend)
    ordered = [ACTIVE_BACKEND, *AVAILABLE_BACKENDS] if backend == "auto" else [backend]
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
                raise RuntimeError(f"Lyapunov backend {name!r} unavailable") from exc
    return "python", None


def lyapunov_backend(backend: str = "auto") -> str:
    """Return the owner that :func:`lyapunov_spectrum` would use.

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


def _contains_boolean_alias(value: object) -> bool:
    """Return whether the value contains any boolean alias."""
    if isinstance(value, np.ndarray) and value.dtype.kind in "iuf":
        return False
    try:
        array = np.asarray(value, dtype=object)
    except (TypeError, ValueError):
        return False
    return any(isinstance(item, (bool, np.bool_)) for item in array.flat)


def _contains_complex_alias(value: object) -> bool:
    """Return whether the value contains any complex-number alias."""
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError):
        return False
    if np.iscomplexobj(raw):
        return True
    if isinstance(value, np.ndarray) and raw.dtype != object:
        return False
    try:
        array = np.asarray(value, dtype=object)
    except (TypeError, ValueError):
        return False
    return any(isinstance(item, (complex, np.complexfloating)) for item in array.flat)


def _contains_numeric_string_alias(value: object) -> bool:
    """Return whether the value contains a parseable numeric string alias."""
    if isinstance(value, np.ndarray) and value.dtype.kind in "iuf":
        return False
    try:
        array = np.asarray(value, dtype=object)
    except (TypeError, ValueError):
        return False
    contains_alias = False
    for item in array.flat:
        if not isinstance(item, (str, bytes, np.str_, np.bytes_)):
            continue
        try:
            float(item)
        except (TypeError, ValueError):
            return False
        contains_alias = True
    return contains_alias


def _validate_finite_real(value: object, *, name: str) -> float:
    """Return ``value`` as a finite real float, else raise ``ValueError``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real, got {value!r}")
    require_real_values(value, name=name)
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _validate_positive_real(value: object, *, name: str) -> float:
    """Return ``value`` as a strictly positive finite real, else raise."""
    result = _validate_finite_real(value, name=name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive, got {result}")
    return result


def _validate_non_negative_real(value: object, *, name: str) -> float:
    """Return ``value`` as a non-negative finite real, else raise."""
    result = _validate_finite_real(value, name=name)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative, got {result}")
    return result


def _validate_int_at_least(value: object, *, name: str, minimum: int) -> int:
    """Return ``value`` as an integer at least the minimum, else raise."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    require_real_values(value, name=name)
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result}")
    return result


def _validate_vector(value: object, *, name: str) -> FloatArray:
    """Return the value as a validated 1-D finite array, else raise."""
    raw = np.asarray(value)
    if _contains_boolean_alias(value):
        raise ValueError(f"{name} must not contain boolean values")
    if _contains_numeric_string_alias(value):
        raise ValueError(f"{name} must contain only real numbers")
    if np.iscomplexobj(raw) or _contains_complex_alias(value):
        raise ValueError(f"{name} must be a finite real-valued vector")
    try:
        require_real_values(value, name=name, allow_object=True)
        array = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite one-dimensional array") from exc
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return np.ascontiguousarray(array, dtype=np.float64)


def _validate_matrix(
    value: object,
    *,
    name: str,
    expected_shape: tuple[int, int],
) -> FloatArray:
    """Return the value as a validated finite matrix, else raise."""
    raw = np.asarray(value)
    if _contains_boolean_alias(value):
        raise ValueError(f"{name} must not contain boolean values")
    if _contains_numeric_string_alias(value):
        raise ValueError(f"{name} must contain only real numbers")
    if np.iscomplexobj(raw) or _contains_complex_alias(value):
        raise ValueError(f"{name} must be a finite real-valued matrix")
    try:
        require_real_values(value, name=name, allow_object=True)
        array = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite matrix") from exc
    if array.shape != expected_shape:
        raise ValueError(f"{name} shape {array.shape} does not match {expected_shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return np.ascontiguousarray(array, dtype=np.float64)


def _validate_zero_diagonal(matrix: FloatArray, *, name: str) -> None:
    """Return the matrix if its diagonal is all zero, else raise."""
    diagonal = np.diag(matrix)
    if np.any(np.abs(diagonal) > 1e-12):
        raise ValueError(
            f"{name} diagonal must be zero; Kuramoto self-coupling is not a "
            "physical pair interaction"
        )


@dataclass
class LyapunovState:
    """Lyapunov function V, dV/dt, basin membership, and max phase diff."""

    V: float
    dV_dt: float
    in_basin: bool
    max_phase_diff: float

    def __post_init__(self) -> None:
        """Normalize scalar aliases and reject invalid state fields."""
        v_value = _validate_finite_real(self.V, name="V")
        dv_dt_value = _validate_finite_real(self.dV_dt, name="dV_dt")
        if not isinstance(self.in_basin, bool):
            raise ValueError(f"in_basin must be a boolean flag, got {self.in_basin!r}")
        max_phase_diff = _validate_non_negative_real(
            self.max_phase_diff,
            name="max_phase_diff",
        )
        if max_phase_diff > np.pi:
            raise ValueError(
                f"max_phase_diff must be <= pi for geodesic phase distance, "
                f"got {self.max_phase_diff!r}"
            )

        self.V = v_value
        self.dV_dt = dv_dt_value
        self.max_phase_diff = max_phase_diff


class LyapunovGuard:
    """Lyapunov stability monitor for Kuramoto networks.

    V(θ) = -(K/2N) Σ_{i,j} A_ij cos(θ_i - θ_j)

    dV/dt ≤ 0 for gradient flow (Kuramoto is gradient on V).
    Basin of attraction: max|θ_i - θ_j| < π/2 for connected pairs.

    van Hemmen & Wreszinski 1993, J. Stat. Phys. 72:145-166.
    """

    def __init__(self, basin_threshold: object = np.pi / 2):
        """Create a guard with a validated geodesic basin threshold."""
        basin_threshold = _validate_positive_real(
            basin_threshold,
            name="basin_threshold",
        )
        if basin_threshold > np.pi:
            raise ValueError(
                f"basin_threshold must be <= pi for geodesic phase distance, "
                f"got {basin_threshold!r}"
            )
        self._basin_threshold = basin_threshold
        self._prev_V: float | None = None

    def evaluate(self, phases: object, knm: object) -> LyapunovState:
        """Compute Lyapunov function, its time derivative, and basin check.

        Parameters
        ----------
        phases : object
            Plain real oscillator phases in radians, shape ``(N,)``.
            Real numeric objects are accepted; temporal aliases are rejected.
        knm : object
            Finite real zero-diagonal coupling matrix, shape ``(N, N)``.
            Real numeric objects are accepted; temporal aliases are rejected.

        Returns
        -------
        LyapunovState
            The Lyapunov value, its derivative, and the basin-check result.
        """
        phase_values = _validate_vector(phases, name="phases")
        n = len(phase_values)
        coupling_matrix = _validate_matrix(knm, name="knm", expected_shape=(n, n))
        _validate_zero_diagonal(coupling_matrix, name="knm")
        if n == 0:
            return LyapunovState(V=0.0, dV_dt=0.0, in_basin=True, max_phase_diff=0.0)

        diff = phase_values[:, np.newaxis] - phase_values[np.newaxis, :]
        cos_diff = np.cos(diff)

        # Lyapunov fn for Kuramoto gradient system
        # V(θ) = -(1/2N) Σ K_ij cos(θ_i - θ_j)
        # van Hemmen & Wreszinski 1993, Eq. 2.3
        V = -0.5 * float(np.sum(coupling_matrix * cos_diff)) / n

        # Numerical dV/dt from consecutive calls
        dV_dt = 0.0
        if self._prev_V is not None:
            dV_dt = V - self._prev_V
        self._prev_V = V

        # Basin of attraction: all connected pairs within π/2 of each other
        # (sufficient condition for gradient convergence)
        connected = coupling_matrix > 0
        if np.any(connected):
            abs_diff = np.abs(diff)
            # Geodesic distance on S¹: min(|Δ|, 2π-|Δ|)
            abs_diff = np.minimum(abs_diff, 2 * np.pi - abs_diff)
            max_diff = float(np.max(abs_diff[connected]))
        else:
            max_diff = 0.0

        in_basin = max_diff < self._basin_threshold

        return LyapunovState(
            V=V,
            dV_dt=dV_dt,
            in_basin=in_basin,
            max_phase_diff=max_diff,
        )

    def reset(self) -> None:
        """Clear cached previous V, so next evaluate() reports dV/dt = 0."""
        self._prev_V = None


def _kuramoto_rhs(
    phases: FloatArray,
    omegas: FloatArray,
    knm: FloatArray,
    alpha: FloatArray,
    zeta: float,
    psi: float,
) -> FloatArray:
    """Kuramoto RHS with Sakaguchi phase lag and optional external driver."""
    diff = phases[np.newaxis, :] - phases[:, np.newaxis] - alpha
    coupling = np.sum(knm * np.sin(diff), axis=1)
    driving = zeta * np.sin(psi - phases) if zeta != 0.0 else 0.0
    return np.asarray(omegas + coupling + driving, dtype=np.float64)


def _kuramoto_jacobian(
    phases: FloatArray,
    knm: FloatArray,
    alpha: FloatArray,
    zeta: float,
    psi: float,
) -> FloatArray:
    """Jacobian of the Kuramoto RHS.

    J_ij = K_ij cos(θ_j − θ_i − α_ij)                    for i ≠ j
    J_ii = −Σ_{j≠i} K_ij cos(θ_j − θ_i − α_ij)
           − ζ cos(Ψ − θ_i)                              (driver diagonal)
    """
    diff = phases[np.newaxis, :] - phases[:, np.newaxis] - alpha
    J: FloatArray = knm * np.cos(diff)
    np.fill_diagonal(J, 0.0)
    diag = -J.sum(axis=1)
    if zeta != 0.0:
        diag = diag - zeta * np.cos(psi - phases)
    np.fill_diagonal(J, diag)
    return J


def _rk4_step(
    phases: FloatArray,
    Q: FloatArray,
    omegas: FloatArray,
    knm: FloatArray,
    alpha: FloatArray,
    dt: float,
    zeta: float,
    psi: float,
) -> tuple[FloatArray, FloatArray]:
    """One classical RK4 step on the joint (phases, Q) state."""

    def rhs(p: FloatArray, q: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Evaluate the variational ODE right-hand side at a state."""
        return (
            _kuramoto_rhs(p, omegas, knm, alpha, zeta, psi),
            _kuramoto_jacobian(p, knm, alpha, zeta, psi) @ q,
        )

    k1p, k1q = rhs(phases, Q)
    k2p, k2q = rhs(phases + 0.5 * dt * k1p, Q + 0.5 * dt * k1q)
    k3p, k3q = rhs(phases + 0.5 * dt * k2p, Q + 0.5 * dt * k2q)
    k4p, k4q = rhs(phases + dt * k3p, Q + dt * k3q)
    new_phases = (phases + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)) % (
        2.0 * np.pi
    )
    new_Q = Q + (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
    return new_phases, new_Q


def _column_qr_log_diag(Q: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Two-pass modified Gram-Schmidt QR matching the Rust kernel exactly.

    Finite-horizon Lyapunov spectra are sensitive to the tangent basis produced
    by each QR step. NumPy's Householder QR is mathematically valid, but it does
    not produce the same intermediate basis as the production Rust kernel. The
    Python reference therefore uses the same column-oriented two-pass modified
    Gram-Schmidt routine as Rust and accumulates the pre-normalisation column
    norms as the diagonal of ``R``.
    """
    Q_new = np.array(Q, dtype=np.float64, copy=True, order="C")
    n = Q_new.shape[1]
    diag = np.zeros(n, dtype=np.float64)
    for column in range(n):
        for _ in range(2):
            for previous in range(column):
                projection = float(np.dot(Q_new[:, previous], Q_new[:, column]))
                Q_new[:, column] -= projection * Q_new[:, previous]
        norm = float(np.linalg.norm(Q_new[:, column]))
        diag[column] = norm
        if norm > 1e-300:
            Q_new[:, column] /= norm
    diag = np.maximum(diag, 1e-300)
    return Q_new, np.log(diag)


def _initial_tangent_basis(n: int, zeta: float) -> FloatArray:
    """Return an orthonormal tangent basis for Lyapunov integration.

    Autonomous Kuramoto systems are invariant under uniform phase shifts, so
    the vector ``(1, ..., 1) / sqrt(n)`` is an exact neutral tangent direction.
    Seeding it as the first QR column prevents finite-horizon spectra from
    burying the neutral mode behind arbitrary identity-basis transients. Driven
    systems keep the identity basis because the external driver breaks that
    symmetry.
    """
    Q: FloatArray = np.eye(n, dtype=np.float64)
    if zeta == 0.0:
        Q[:, 0] = 1.0 / np.sqrt(float(n))
        Q = np.linalg.qr(Q)[0]
    return Q


def _lyapunov_spectrum_python(
    phases_init: FloatArray,
    omegas: FloatArray,
    knm: FloatArray,
    alpha: FloatArray,
    dt: float,
    n_steps: int,
    qr_interval: int,
    zeta: float,
    psi: float,
) -> FloatArray:
    """Benettin 1980 Lyapunov spectrum via RK4 + column-oriented QR.

    Matches the Rust kernel line-for-line: RK4 on the joint
    ``(phases, Q)`` state, phases wrapped to ``[0, 2π)`` after each
    step, and the driver ``−ζ cos(Ψ − θ_i)`` enters the Jacobian
    diagonal. Perturbation vectors are columns because the variational
    equation is ``dQ/dt = J(θ) Q``.
    """
    n = len(phases_init)
    phases = phases_init.copy()
    Q = _initial_tangent_basis(n, zeta)
    exponents: FloatArray = np.zeros(n, dtype=np.float64)
    n_qr = 0
    total_time = 0.0
    for step in range(n_steps):
        phases, Q = _rk4_step(phases, Q, omegas, knm, alpha, dt, zeta, psi)
        total_time += dt
        if (step + 1) % qr_interval == 0:
            Q, log_diag = _column_qr_log_diag(Q)
            exponents += log_diag
            n_qr += 1
    if n_qr > 0:
        exponents /= total_time
    return np.sort(exponents)[::-1]


def _validate_spectrum_output(value: object, *, n: int) -> FloatArray:
    """Return the backend Lyapunov spectrum matching the reference."""
    raw = np.asarray(value)
    if _contains_boolean_alias(value):
        raise ValueError("Lyapunov spectrum output must not contain boolean values")
    if _contains_numeric_string_alias(value):
        raise ValueError("Lyapunov spectrum output must contain only real numbers")
    if np.iscomplexobj(raw) or _contains_complex_alias(value):
        raise ValueError("Lyapunov spectrum output must be real-valued")
    try:
        require_real_values(value, name="Lyapunov spectrum output", allow_object=True)
        spectrum = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Lyapunov spectrum output must be numeric") from exc
    if spectrum.shape != (n,):
        raise ValueError(f"Lyapunov spectrum shape {spectrum.shape} must be ({n},)")
    if not np.all(np.isfinite(spectrum)):
        raise ValueError("Lyapunov spectrum output must contain only finite values")
    if np.any(np.diff(spectrum) > 1e-12):
        raise ValueError("Lyapunov spectrum output must be sorted descending")
    return np.ascontiguousarray(spectrum, dtype=np.float64)


def lyapunov_spectrum(
    phases_init: object,
    omegas: object,
    knm: object,
    alpha: object,
    dt: object = 0.01,
    n_steps: object = 1000,
    qr_interval: object = 10,
    zeta: object = 0.0,
    psi: object = 0.0,
    backend: str = "auto",
) -> FloatArray:
    """Full Lyapunov spectrum (all N exponents) via QR decomposition.

    Evolves N perturbation vectors alongside the Kuramoto ODE. Every
    ``qr_interval`` steps, QR-reorthogonalises and accumulates growth
    rates from the diagonal of R.

    Benettin et al. 1980, Meccanica 15:9-20.
    Shimada & Nagashima 1979, Prog. Theor. Phys. 61:1605-1616.

    Dispatches to the first available backend per the SPO fallback
    chain (Rust → Mojo → Julia → Go → Python). All five produce the
    same exponents up to floating-point rounding; the dispatcher's
    choice only affects wall-clock cost.

    Parameters
    ----------
    phases_init : object
        (N,) plain real initial phases in radians; temporal aliases rejected.
    omegas : object
        (N,) plain real natural frequencies in radians per second.
    knm : object
        (N, N) plain real coupling matrix with zero diagonal.
    alpha : object
        (N, N) plain real phase-lag matrix in radians.
    dt : object
        integration timestep.
    n_steps : object
        total integration steps.
    qr_interval : object
        steps between QR reorthogonalisations.
    zeta : object
        driver strength.
    psi : object
        target driver phase.
    backend : str
        ``"auto"`` (fastest owner, NumPy if a native owner fails) or an
        explicit owner: ``rust``, ``mojo``, ``julia``, ``go``, ``python``.

    Returns
    -------
    FloatArray
        (N,) array of Lyapunov exponents, sorted descending.

    Raises
    ------
    ValueError
        If the integration parameters or the backend name are invalid.
    RuntimeError
        If an explicitly requested owner is unavailable or fails.
    """
    _require_known_backend(backend)
    p = _validate_vector(phases_init, name="phases_init")
    n = int(p.size)
    if n < 1:
        raise ValueError("phases_init must contain at least one oscillator")
    o = _validate_vector(omegas, name="omegas")
    if o.shape != p.shape:
        raise ValueError(f"omegas shape {o.shape} does not match {p.shape}")
    k = _validate_matrix(knm, name="knm", expected_shape=(n, n))
    _validate_zero_diagonal(k, name="knm")
    a = _validate_matrix(alpha, name="alpha", expected_shape=(n, n))
    dt = _validate_positive_real(dt, name="dt")
    n_steps = _validate_int_at_least(n_steps, name="n_steps", minimum=0)
    qr_interval = _validate_int_at_least(
        qr_interval,
        name="qr_interval",
        minimum=1,
    )
    zeta = _validate_non_negative_real(zeta, name="zeta")
    psi = _validate_finite_real(psi, name="psi")
    owner, backend_fn = _dispatch(backend)
    if backend_fn is not None:
        # The Rust PyO3 binding takes flat (N*N,) row-major k and alpha; the
        # other owners accept the 2-D forms.
        flat = owner == "rust"
        try:
            return _validate_spectrum_output(
                backend_fn(
                    p,
                    o,
                    k.ravel() if flat else k,
                    a.ravel() if flat else a,
                    float(dt),
                    int(n_steps),
                    int(qr_interval),
                    float(zeta),
                    float(psi),
                ),
                n=n,
            )
        except _NATIVE_FAILURES as exc:
            if backend != "auto":
                raise RuntimeError(f"Lyapunov backend {owner!r} failed") from exc
    return _validate_spectrum_output(
        _lyapunov_spectrum_python(
            p,
            o,
            k,
            a,
            float(dt),
            int(n_steps),
            int(qr_interval),
            float(zeta),
            float(psi),
        ),
        n=n,
    )
