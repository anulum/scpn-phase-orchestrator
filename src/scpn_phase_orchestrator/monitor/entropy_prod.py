# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Thermodynamic entropy production rate

"""Overdamped-Kuramoto thermodynamic dissipation rate with a 5-backend chain.

    Σ = Σ_i (dθ_i/dt)² · dt
    dθ_i/dt = ω_i + (α / N) · Σ_j K_ij · sin(θ_j − θ_i)

Zero at frequency-locked fixed points; positive otherwise.

``backend="auto"`` takes the fastest available owner and falls back to the
NumPy law if a native owner fails. An explicitly named owner must run the
computation: if it is absent or fails, the call raises ``RuntimeError``.
:func:`entropy_production_backend` names the owner a call would use.

Measurements and controls must be plain real values before conversion. Boolean,
text, complex and temporal aliases are refused; real numeric object arrays remain
supported.
Reference: Acebrón et al. 2005, Rev. Mod. Phys. 77:137–185.
"""

from __future__ import annotations

from collections.abc import Callable
from numbers import Real
from typing import TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator._array_types import require_real_values
from scpn_phase_orchestrator.monitor._julia_runtime import require_juliacall_main

FloatArray: TypeAlias = NDArray[np.float64]

__all__ = [
    "ACTIVE_BACKEND",
    "AVAILABLE_BACKENDS",
    "entropy_production_backend",
    "entropy_production_rate",
]


_BACKEND_NAMES = ("rust", "mojo", "julia", "go", "python")


def _load_rust_fn() -> Callable[..., float]:
    """Load the Rust entropy-production-rate backend callable."""
    from spo_kernel import entropy_production_rate as _rust_ep

    def _rust(
        phases: FloatArray,
        omegas: FloatArray,
        knm: FloatArray,
        alpha: float,
        dt: float,
    ) -> float:
        """Call the Rust entropy-production kernel with contiguous float arrays."""
        return float(
            _rust_ep(
                np.ascontiguousarray(phases.ravel(), dtype=np.float64),
                np.ascontiguousarray(omegas.ravel(), dtype=np.float64),
                np.ascontiguousarray(knm.ravel(), dtype=np.float64),
                float(alpha),
                float(dt),
            )
        )

    return cast("Callable[..., float]", _rust)


def _load_mojo_fn() -> Callable[..., float]:
    """Load the Mojo entropy-production-rate backend callable."""
    from ..experimental.accelerators.monitor._entropy_prod_mojo import (
        _ensure_exe,
        entropy_production_rate_mojo,
    )

    _ensure_exe()
    return entropy_production_rate_mojo


def _load_julia_fn() -> Callable[..., float]:
    """Load the Julia entropy-production-rate backend callable."""
    require_juliacall_main()
    from ..experimental.accelerators.monitor._entropy_prod_julia import (
        entropy_production_rate_julia,
    )

    return entropy_production_rate_julia


def _load_go_fn() -> Callable[..., float]:
    """Load the Go entropy-production-rate backend callable."""
    from ..experimental.accelerators.monitor._entropy_prod_go import (
        _load_lib,
        entropy_production_rate_go,
    )

    _load_lib()
    return entropy_production_rate_go


_LOADERS: dict[str, Callable[[], Callable[..., float]]] = {
    "rust": _load_rust_fn,
    "mojo": _load_mojo_fn,
    "julia": _load_julia_fn,
    "go": _load_go_fn,
}
_BACKEND_CACHE: dict[str, Callable[..., float]] = {}
__spo_caches__: tuple[str, ...] = ("_BACKEND_CACHE",)


def _load_backend(name: str) -> Callable[..., float]:
    """Load and cache the named backend callable."""
    cached = _BACKEND_CACHE.get(name)
    if cached is not None:
        return cached
    loaded = _LOADERS[name]()
    _BACKEND_CACHE[name] = loaded
    return loaded


def _resolve_backends() -> tuple[str, list[str]]:
    """Resolve the active and available backends, fastest-first..."""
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
        raise ValueError(f"unknown entropy production backend: {backend!r}")


def _dispatch(backend: str = "auto") -> tuple[str, Callable[..., float] | None]:
    """Resolve the owner and its callable; an explicit owner must be present.

    Parameters
    ----------
    backend : str
        ``"auto"`` or one of ``rust``, ``mojo``, ``julia``, ``go``, ``python``.

    Returns
    -------
    tuple[str, Callable[..., float] | None]
        The owner name and its callable, or ``("python", None)`` for the
        NumPy law.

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
                raise RuntimeError(
                    f"entropy production backend {name!r} unavailable"
                ) from exc
    return "python", None


def entropy_production_backend(backend: str = "auto") -> str:
    """Return the owner that :func:`entropy_production_rate` would use.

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
    try:
        array = np.asarray(value, dtype=object)
    except (TypeError, ValueError):
        return False
    return any(isinstance(item, (bool, np.bool_)) for item in array.flat)


def _contains_complex_alias(value: object) -> bool:
    """Return whether the value contains any complex-number alias."""
    try:
        array = np.asarray(value, dtype=object)
    except (TypeError, ValueError):
        return False
    return any(isinstance(item, (complex, np.complexfloating)) for item in array.flat)


def _is_string_like(value: object) -> bool:
    """Return whether ``value`` is a Python or NumPy string scalar."""
    return isinstance(value, (str, bytes, np.str_, np.bytes_))


def _is_numeric_string_alias(value: object) -> bool:
    """Return whether ``value`` is a string scalar parsable as a float."""
    if not _is_string_like(value):
        return False
    try:
        float(cast("str | bytes", value))
    except (TypeError, ValueError):
        return False
    return True


def _contains_numeric_string_alias(value: object) -> bool:
    """Return whether the value contains numeric-string aliases."""
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError):
        return False
    if raw.dtype.kind not in {"O", "S", "U"}:
        return False
    saw_string = False
    for item in raw.astype(object, copy=False).flat:
        if not _is_string_like(item):
            continue
        saw_string = True
        if not _is_numeric_string_alias(item):
            return False
    return saw_string


def _has_complex_payload(value: object) -> bool:
    """Return whether the value carries a complex-number payload."""
    try:
        array = np.asarray(value)
    except (TypeError, ValueError):
        return _contains_complex_alias(value)
    return bool(np.iscomplexobj(array) or _contains_complex_alias(value))


def _validate_finite_float(value: object, *, name: str) -> float:
    """Return ``value`` as a finite real float, rejecting bool/complex, else raise."""
    if isinstance(value, (bool, np.bool_)) or _contains_boolean_alias(value):
        raise ValueError(f"{name} must not be a boolean value")
    if _has_complex_payload(value):
        raise ValueError(f"{name} must be a finite real-valued scalar")
    if _is_numeric_string_alias(value):
        raise ValueError(f"{name} must not be a numeric-string alias")
    if not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real, got {value!r}")
    require_real_values(value, name=name, allow_object=True)
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _validate_vector(value: object, *, name: str) -> FloatArray:
    """Return ``value`` as a 1-D contiguous finite float array, else raise."""
    raw = np.asarray(value)
    if _contains_boolean_alias(value):
        raise ValueError(f"{name} must not contain boolean values")
    if _has_complex_payload(value):
        raise ValueError(f"{name} must contain real-valued samples")
    if _contains_numeric_string_alias(value):
        raise ValueError(f"{name} must not contain numeric-string aliases")
    try:
        require_real_values(value, name=name, allow_object=True)
        array = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a one-dimensional float array") from exc
    if array.ndim != 1:
        raise ValueError(f"{name} shape {array.shape} must be one-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return np.ascontiguousarray(array, dtype=np.float64)


def _validate_matrix(
    value: object,
    *,
    name: str,
    expected_shape: tuple[int, int],
) -> FloatArray:
    """Return ``value`` as a finite float matrix of ``expected_shape``, else raise."""
    raw = np.asarray(value)
    if _contains_boolean_alias(value):
        raise ValueError(f"{name} must not contain boolean values")
    if _has_complex_payload(value):
        raise ValueError(f"{name} must contain real-valued couplings")
    if _contains_numeric_string_alias(value):
        raise ValueError(f"{name} must not contain numeric-string aliases")
    try:
        require_real_values(value, name=name, allow_object=True)
        array = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a two-dimensional float array") from exc
    if array.shape != expected_shape:
        raise ValueError(f"{name} shape {array.shape} does not match {expected_shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return np.ascontiguousarray(array, dtype=np.float64)


def _validate_entropy_rate(value: object, *, name: str = "entropy rate") -> float:
    """Return ``value`` as a non-negative entropy rate (tiny negatives clamped)."""
    rate = _validate_finite_float(value, name=name)
    if rate < -1e-12:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return max(rate, 0.0)


def entropy_production_rate(
    phases: object,
    omegas: object,
    knm: object,
    alpha: object,
    dt: object,
    backend: str = "auto",
) -> float:
    """Thermodynamic dissipation rate ``Σ (dθ/dt)² · dt``.

    ``dθ_i/dt = ω_i + (α / N) Σ_j K_ij sin(θ_j − θ_i)``. Zero at
    frequency-locked fixed points; positive otherwise.

    Acebrón et al. 2005, Rev. Mod. Phys. **77**:137–185.

    Parameters
    ----------
    phases : object
        ``(N,)`` instantaneous phases in radians.
    omegas : object
        ``(N,)`` natural frequencies.
    knm : object
        ``(N, N)`` coupling matrix.
    alpha : object
        global coupling strength.
    dt : object
        integration timestep for the ``· dt`` factor.
    backend : str
        ``"auto"`` (fastest available owner, NumPy law if a native owner
        fails) or an explicit owner: ``rust``, ``mojo``, ``julia``, ``go``,
        ``python``.

    Returns
    -------
    float
        Non-negative dissipation scalar.

    Raises
    ------
    ValueError
        If the inputs are non-finite or mismatched, the backend name is
        unknown, or a backend returns a negative or non-finite rate.
    RuntimeError
        If an explicitly requested backend is unavailable or fails.
    """
    owner, backend_fn = _dispatch(backend)
    phases = _validate_vector(phases, name="phases")
    n = int(phases.size)
    omegas = _validate_vector(omegas, name="omegas")
    if omegas.shape != phases.shape:
        raise ValueError(f"omegas shape {omegas.shape} does not match {phases.shape}")
    knm = _validate_matrix(knm, name="knm", expected_shape=(n, n))
    alpha = _validate_finite_float(alpha, name="alpha")
    dt = _validate_finite_float(dt, name="dt")
    if dt < 0.0:
        raise ValueError(f"dt must be non-negative, got {dt!r}")
    if n == 0 or dt == 0.0:
        return 0.0
    if backend_fn is not None:
        try:
            backend_rate = backend_fn(phases, omegas, knm, alpha, dt)
        except _NATIVE_FAILURES as exc:
            if backend != "auto":
                raise RuntimeError(
                    f"entropy production backend {owner!r} failed"
                ) from exc
        else:
            return _validate_entropy_rate(
                backend_rate,
                name="backend entropy rate",
            )

    diff = phases[np.newaxis, :] - phases[:, np.newaxis]
    coupling = np.sum(knm * np.sin(diff), axis=1)
    dtheta_dt = omegas + (alpha / n) * coupling
    return _validate_entropy_rate(np.sum(dtheta_dt**2) * dt)
