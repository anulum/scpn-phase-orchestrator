# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Psychedelic simulation protocol
#
# Carhart-Harris et al. 2014, Front. Hum. Neurosci. 8:20
# ("The entropic brain: a theory of conscious states informed by
# neuroimaging research with psychedelic drugs")

"""Psychedelic phase-dispersion simulation utilities for research diagnostics.

The helpers model coupling reduction, phase entropy, and trajectory evolution
through an optional backend chain while keeping a deterministic Python fallback.
Inputs are constrained to finite phase vectors, finite square coupling matrices,
and unit-interval coupling factors before simulation begins. The module is a
research simulation surface only; it does not provide clinical guidance,
actuation, dosage advice, or patient-state decisions.
"""

from __future__ import annotations

from collections.abc import Callable
from numbers import Integral, Real
from typing import Any, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator._array_types import require_real_values
from scpn_phase_orchestrator.monitor._julia_runtime import require_juliacall_main
from scpn_phase_orchestrator.monitor.chimera import detect_chimera
from scpn_phase_orchestrator.upde.engine import UPDEEngine

FloatArray: TypeAlias = NDArray[np.float64]

try:
    from spo_kernel import (
        reduce_coupling_rust as _rust_reduce,
    )

    _HAS_RUST_REDUCE = True
except ImportError:
    _HAS_RUST_REDUCE = False

__all__ = [
    "ACTIVE_BACKEND",
    "AVAILABLE_BACKENDS",
    "entropy_from_phases",
    "reduce_coupling",
    "simulate_psychedelic_trajectory",
]


_BACKEND_NAMES = ("rust", "mojo", "julia", "go", "python")


def _load_rust_fn() -> Callable[..., float]:
    """Load the Rust psychedelic phase-dispersion backend callable."""
    from spo_kernel import entropy_from_phases_rust

    def _rust(phases: FloatArray, n_bins: int) -> object:
        """Call the Rust phase-dispersion kernel with contiguous float arrays."""
        return entropy_from_phases_rust(
            np.ascontiguousarray(phases.ravel(), dtype=np.float64),
            int(n_bins),
        )

    return cast("Callable[..., float]", _rust)


def _load_mojo_fn() -> Callable[..., float]:
    """Load the Mojo psychedelic phase-dispersion backend callable."""
    from ..experimental.accelerators.monitor._psychedelic_mojo import (
        _ensure_exe,
        entropy_from_phases_mojo,
    )

    _ensure_exe()
    return entropy_from_phases_mojo


def _load_julia_fn() -> Callable[..., float]:
    """Load the Julia psychedelic phase-dispersion backend callable."""
    require_juliacall_main()
    from ..experimental.accelerators.monitor._psychedelic_julia import (
        entropy_from_phases_julia,
    )

    return entropy_from_phases_julia


def _load_go_fn() -> Callable[..., float]:
    """Load the Go psychedelic phase-dispersion backend callable."""
    from ..experimental.accelerators.monitor._psychedelic_go import (
        _load_lib,
        entropy_from_phases_go,
    )

    _load_lib()
    return entropy_from_phases_go


_LOADERS: dict[str, Callable[[], Callable[..., float]]] = {
    "rust": _load_rust_fn,
    "mojo": _load_mojo_fn,
    "julia": _load_julia_fn,
    "go": _load_go_fn,
}
_BACKEND_FN_CACHE: dict[str, Callable[..., float]] = {}
__spo_caches__: tuple[str, ...] = ("_BACKEND_FN_CACHE",)


def _load_backend(name: str) -> Callable[..., float]:
    """Load and cache the named backend callable."""
    cached = _BACKEND_FN_CACHE.get(name)
    if cached is not None:
        return cached
    loaded = _LOADERS[name]()
    _BACKEND_FN_CACHE[name] = loaded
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


def _dispatch() -> Callable[..., float] | None:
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
            loaded_fn = _load_backend(backend)
        except (ImportError, RuntimeError, OSError, KeyError):
            continue
        return loaded_fn
    return None


def _contains_boolean_alias(value: object) -> bool:
    """Return whether the value contains any boolean alias."""
    try:
        raw = np.asarray(value, dtype=object)
    except (TypeError, ValueError):
        return False
    return any(isinstance(item, (bool, np.bool_)) for item in raw.flat)


def _contains_complex_alias(value: object) -> bool:
    """Return whether the value contains any complex-number alias."""
    try:
        raw = np.asarray(value, dtype=object)
    except (TypeError, ValueError):
        return False
    return any(isinstance(item, (complex, np.complexfloating)) for item in raw.flat)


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
        raw = np.asarray(value)
    except (TypeError, ValueError):
        return _contains_complex_alias(value)
    return bool(np.iscomplexobj(raw) or _contains_complex_alias(value))


def _validate_phase_vector(value: object, *, name: str) -> FloatArray:
    """Return the phase vector as a validated 1-D finite array, else raise."""
    if _contains_boolean_alias(value):
        raise ValueError(f"{name} must not contain boolean values")
    raw = np.asarray(value)
    if _has_complex_payload(value):
        raise ValueError(f"{name} must contain real-valued phases")
    if _contains_numeric_string_alias(raw):
        raise ValueError(f"{name} must not contain numeric-string aliases")
    try:
        require_real_values(value, name=name, allow_object=True)
        phases = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite 1-D phase vector") from exc
    if phases.ndim != 1:
        raise ValueError(f"{name} must be a finite 1-D phase vector")
    if not np.all(np.isfinite(phases)):
        raise ValueError(f"{name} must contain only finite values")
    return phases


def _validate_coupling_matrix(
    value: object, *, name: str, expected_n: int | None = None
) -> FloatArray:
    """Return the coupling as a validated finite square matrix, else raise."""
    if _contains_boolean_alias(value):
        raise ValueError(f"{name} must not contain boolean values")
    raw = np.asarray(value)
    if _has_complex_payload(value):
        raise ValueError(f"{name} must contain real-valued couplings")
    if _contains_numeric_string_alias(raw):
        raise ValueError(f"{name} must not contain numeric-string aliases")
    try:
        require_real_values(value, name=name, allow_object=True)
        matrix = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite 2-D matrix") from exc
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a finite 2-D matrix")
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be square, got shape {matrix.shape}")
    if expected_n is not None and matrix.shape != (expected_n, expected_n):
        raise ValueError(
            f"{name} must have shape ({expected_n}, {expected_n}), got {matrix.shape}"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values")
    return matrix


def _validate_unit_interval(value: object, *, name: str) -> float:
    """Return ``value`` as a float in [0, 1], else raise ``ValueError``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite real value in [0, 1]")
    scalar = float(value)
    if not np.isfinite(scalar) or scalar < 0.0 or scalar > 1.0:
        raise ValueError(f"{name} must be a finite real value in [0, 1]")
    return scalar


def _validate_n_bins(value: object) -> int:
    """Return ``n_bins`` as an integer at least 2, else raise ``ValueError``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError("n_bins must be an integer greater than or equal to 2")
    if value < 2:
        raise ValueError("n_bins must be greater than or equal to 2")
    return int(value)


def _validate_step_count(value: object, *, name: str) -> int:
    """Return the step count as a positive integer, else raise ``ValueError``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be a non-negative integer")
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return int(value)


def _validate_reduction_schedule(values: object) -> list[float]:
    """Return the validated coupling-reduction schedule, else raise."""
    if isinstance(values, (bool, np.bool_)):
        raise TypeError("reduction_schedule must be a 1-D sequence of values in [0, 1]")
    try:
        raw = np.asarray(values, dtype=object)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            "reduction_schedule must be a 1-D sequence of values in [0, 1]"
        ) from exc
    if raw.ndim != 1:
        raise ValueError(
            "reduction_schedule must be a 1-D sequence of values in [0, 1]"
        )
    return [
        _validate_unit_interval(value, name="reduction_schedule")
        for value in raw.tolist()
    ]


def _validate_reduced_coupling(
    value: object, *, expected_shape: tuple[int, int]
) -> FloatArray:
    """Return the backend reduced-coupling matrix matching the reference."""
    if _contains_boolean_alias(value):
        raise ValueError("reduced coupling matrix must not contain boolean values")
    raw = np.asarray(value)
    if _has_complex_payload(value):
        raise ValueError("reduced coupling matrix must contain real values")
    if _contains_numeric_string_alias(raw):
        raise ValueError(
            "reduced coupling matrix must not contain numeric-string aliases"
        )
    try:
        require_real_values(value, name="value", allow_object=True)
        reduced = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("reduced coupling matrix must be numeric") from exc
    if reduced.ndim == 1 and reduced.size == expected_shape[0] * expected_shape[1]:
        reduced = reduced.reshape(expected_shape)
    if reduced.shape != expected_shape:
        raise ValueError(
            f"reduced coupling matrix shape {reduced.shape} does not match "
            f"{expected_shape}"
        )
    if not np.all(np.isfinite(reduced)):
        raise ValueError("reduced coupling matrix must contain only finite values")
    return np.ascontiguousarray(reduced, dtype=np.float64)


def _validate_entropy_value(value: object, *, n_bins: int) -> float:
    """Return the backend phase-dispersion entropy in [0, 1], else raise."""
    if _contains_boolean_alias(value):
        raise ValueError("entropy output must not be a boolean value")
    raw = np.asarray(value)
    if _has_complex_payload(value):
        raise ValueError("entropy output must contain real values")
    if _contains_numeric_string_alias(raw):
        raise ValueError("entropy output must not contain numeric-string aliases")
    try:
        require_real_values(value, name="value", allow_object=True)
        scalar = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("entropy output must be numeric") from exc
    if scalar.shape != ():
        raise ValueError("entropy output must be scalar")
    entropy = float(scalar)
    if not np.isfinite(entropy) or entropy < 0.0:
        raise ValueError("entropy output must be finite and non-negative")
    upper = float(np.log(n_bins))
    if entropy > upper + 1e-12:
        raise ValueError("entropy output exceeds log(n_bins)")
    return min(entropy, upper)


def reduce_coupling(knm: FloatArray, reduction_factor: float) -> FloatArray:
    """Scale coupling matrix by ``(1 − reduction_factor)``.

    Parameters
    ----------
    knm : FloatArray
        ``(n, n)`` coupling matrix.
    reduction_factor : float
        fraction to reduce, in ``[0, 1]``.

    Returns
    -------
    FloatArray
        Scaled copy. Zero when ``reduction_factor == 1``.
    """
    k = _validate_coupling_matrix(knm, name="knm")
    factor = _validate_unit_interval(reduction_factor, name="reduction_factor")
    if _HAS_RUST_REDUCE:
        flat = np.ascontiguousarray(k.ravel())
        return _validate_reduced_coupling(
            _rust_reduce(flat, factor), expected_shape=k.shape
        )
    return _validate_reduced_coupling(k * (1.0 - factor), expected_shape=k.shape)


def entropy_from_phases(phases: FloatArray, n_bins: int = 36) -> float:
    """Circular Shannon entropy of a phase distribution.

    Wraps phases to ``[0, 2π)``, bins into ``n_bins`` equal-width
    intervals (default 36 = 10° resolution), returns entropy in
    nats.

    Carhart-Harris et al. 2014, Front. Hum. Neurosci. **8**:20
    ("The entropic brain").

    Parameters
    ----------
    phases : FloatArray
        Oscillator phases in radians, shape ``(N,)``.
    n_bins : int
        Number of histogram bins.

    Returns
    -------
    float
        The circular Shannon entropy of the phase distribution.
    """
    bin_count = _validate_n_bins(n_bins)
    phase_values = _validate_phase_vector(phases, name="phases")
    if phase_values.size == 0:
        return 0.0
    backend_fn = _dispatch()
    if backend_fn is not None:
        try:
            return _validate_entropy_value(
                backend_fn(phase_values, bin_count),
                n_bins=bin_count,
            )
        except (ImportError, RuntimeError, OSError, KeyError):
            backend_fn = None

    wrapped = phase_values % (2.0 * np.pi)
    counts, _ = np.histogram(
        wrapped,
        bins=bin_count,
        range=(0, 2.0 * np.pi),
    )
    total = counts.sum()
    if total == 0:
        return 0.0
    probs = counts / total
    probs = probs[probs > 0]
    return _validate_entropy_value(-np.sum(probs * np.log(probs)), n_bins=bin_count)


def simulate_psychedelic_trajectory(
    engine: UPDEEngine,
    phases: FloatArray,
    omegas: FloatArray,
    knm: FloatArray,
    alpha: FloatArray,
    reduction_schedule: list[float],
    n_steps_per_level: int = 100,
) -> list[dict[str, Any]]:
    """Progressively reduce coupling, recording observables at each level.

    Models the entropic brain hypothesis: reduced serotonergic gating
    (coupling reduction) increases neural entropy and breaks coherent
    states into chimera-like patterns.

    Parameters
    ----------
    engine : UPDEEngine
        UPDE integrator instance.
    phases : FloatArray
        initial oscillator phases, shape (n,).
    omegas : FloatArray
        natural frequencies, shape (n,).
    knm : FloatArray
        baseline coupling matrix, shape (n, n).
    alpha : FloatArray
        phase-lag matrix, shape (n, n).
    reduction_schedule : list[float]
        list of reduction_factor values (0 to 1).
    n_steps_per_level : int
        integration steps at each coupling level.

    Returns
    -------
    list[dict[str, Any]]
        List of dicts, one per level, with keys: reduction_factor, R, entropy,
        chimera_index, phases.

    Raises
    ------
    ValueError
        If the reduction schedule or state arrays are invalid.
    """
    p = _validate_phase_vector(phases, name="phases").copy()
    n = int(p.size)
    if n == 0:
        raise ValueError("phases must contain at least one oscillator")
    omega_values = _validate_phase_vector(omegas, name="omegas")
    if omega_values.shape != (n,):
        raise ValueError(f"omegas must have shape ({n},), got {omega_values.shape}")
    k_base = _validate_coupling_matrix(knm, name="knm", expected_n=n)
    alpha_values = _validate_coupling_matrix(alpha, name="alpha", expected_n=n)
    schedule = _validate_reduction_schedule(reduction_schedule)
    step_count = _validate_step_count(n_steps_per_level, name="n_steps_per_level")
    results: list[dict[str, Any]] = []

    for rf in schedule:
        k_reduced = reduce_coupling(k_base, rf)
        p = engine.run(
            p,
            omega_values,
            k_reduced,
            zeta=0.0,
            psi=0.0,
            alpha=alpha_values,
            n_steps=step_count,
        )
        r_val, _ = engine.compute_order_parameter(p)
        ent = entropy_from_phases(p)
        chimera = detect_chimera(p, k_reduced)

        results.append(
            {
                "reduction_factor": rf,
                "R": r_val,
                "entropy": ent,
                "chimera_index": chimera.chimera_index,
                "phases": p.copy(),
            }
        )

    return results
