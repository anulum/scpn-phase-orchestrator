# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Fractal dimension estimates

"""Fractal dimension estimation with a 5-backend fallback chain.

Implements:

* :func:`correlation_integral` — Grassberger-Procaccia 1983 ``C(ε)``.
* :func:`correlation_dimension` — ``D2`` via log-log slope on ``C(ε)``.
* :func:`kaplan_yorke_dimension` — ``D_KY`` from a Lyapunov spectrum
  (Kaplan & Yorke 1979).

For parity across backends the RNG that picks subsampled pairs is
owned by the Python dispatcher and its seeded indices are passed to
every non-Rust backend. Rust retains its legacy internal RNG. Full-pairs
paths use identical point pairs and a stable float64 reference check.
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
from scpn_phase_orchestrator.monitor._dimension_numerics import (
    kaplan_yorke_reference,
    row_distances,
)
from scpn_phase_orchestrator.monitor._julia_runtime import require_juliacall_main

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]

__all__ = [
    "ACTIVE_BACKEND",
    "AVAILABLE_BACKENDS",
    "CorrelationDimensionResult",
    "correlation_integral",
    "correlation_dimension",
    "kaplan_yorke_dimension",
]


_BACKEND_NAMES = ("rust", "mojo", "julia", "go", "python")


def _load_rust_fns() -> dict[str, object]:
    """Load the Rust fractal-dimension backend callables."""
    module = import_module("spo_kernel")
    ci: object = getattr(module, "correlation_integral_rust", None)
    ky: object = getattr(module, "kaplan_yorke_dimension_rust", None)
    if not callable(ci) or not callable(ky):
        raise ImportError("spo_kernel lacks callable dimension CI/KY exports")
    return {"ci": ci, "ky": ky}


def _load_mojo_fns() -> dict[str, object]:
    """Load the Mojo fractal-dimension backend callables."""
    from ..experimental.accelerators.monitor._dimension_mojo import (
        _ensure_exe,
        correlation_integral_mojo,
        kaplan_yorke_dimension_mojo,
    )

    _ensure_exe()
    return {"ci": correlation_integral_mojo, "ky": kaplan_yorke_dimension_mojo}


def _load_julia_fns() -> dict[str, object]:
    """Load the Julia fractal-dimension backend callables."""
    require_juliacall_main()
    from ..experimental.accelerators.monitor._dimension_julia import (
        _ensure,
        correlation_integral_julia,
        kaplan_yorke_dimension_julia,
    )

    _ensure()
    return {
        "ci": correlation_integral_julia,
        "ky": kaplan_yorke_dimension_julia,
    }


def _load_go_fns() -> dict[str, object]:
    """Load the Go fractal-dimension backend callables."""
    from ..experimental.accelerators.monitor._dimension_go import (
        _load_lib,
        correlation_integral_go,
        kaplan_yorke_dimension_go,
    )

    _load_lib()
    return {"ci": correlation_integral_go, "ky": kaplan_yorke_dimension_go}


_LOADERS: dict[str, Callable[[], dict[str, object]]] = {
    "rust": _load_rust_fns,
    "mojo": _load_mojo_fns,
    "julia": _load_julia_fns,
    "go": _load_go_fns,
}
_BACKEND_FN_CACHE: dict[str, dict[str, object]] = {}
__spo_caches__: tuple[str, ...] = ("_BACKEND_FN_CACHE",)


def _load_backend(name: str) -> dict[str, object]:
    """Load and cache the named backend callables."""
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


def _dispatch(fn_name: str, backend: str = "auto") -> tuple[str, object | None]:
    """Resolve a callable together with its ABI owner; require explicit owners."""
    if backend not in (*_BACKEND_NAMES, "auto"):
        raise ValueError(f"unknown dimension backend: {backend!r}")
    required = backend != "auto"
    ordered_backends = (
        [ACTIVE_BACKEND] + list(AVAILABLE_BACKENDS) if backend == "auto" else [backend]
    )
    deduped: list[str] = []
    for backend in ordered_backends:
        if backend in deduped:
            continue
        deduped.append(backend)
    for backend in deduped:
        if backend == "python":
            return "python", None
        try:
            backend_cache = _load_backend(backend)
        except (ImportError, RuntimeError, OSError, KeyError) as exc:
            if required:
                raise RuntimeError(
                    f"dimension backend {backend!r} unavailable"
                ) from exc
            continue
        fn = backend_cache.get(fn_name)
        if not callable(fn):
            if required:
                raise RuntimeError(f"dimension backend {backend!r} lacks {fn_name}")
            continue
        return backend, fn
    return "python", None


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


def _is_numeric_string_alias(value: object) -> bool:
    """Return whether ``value`` is a string-like scalar parsable as a float."""
    if not isinstance(value, (str, bytes, np.str_, np.bytes_)):
        return False
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def _contains_numeric_string_alias(value: object) -> bool:
    """Return whether the value contains a numeric string alias."""
    try:
        array = np.asarray(value, dtype=object)
    except (TypeError, ValueError):
        return False
    return any(_is_numeric_string_alias(item) for item in array.flat)


def _has_complex_payload(value: object) -> bool:
    """Return whether the value carries a complex-number payload."""
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError):
        return _contains_complex_alias(value)
    return bool(np.iscomplexobj(raw) or _contains_complex_alias(value))


def _validate_trajectory(trajectory: object) -> FloatArray:
    """Return the trajectory as a validated 2-D finite array, else raise."""
    raw = np.asarray(trajectory)
    if _contains_boolean_alias(trajectory):
        raise ValueError("trajectory must not contain boolean values")
    if _contains_numeric_string_alias(trajectory):
        raise ValueError("trajectory must not contain numeric-string aliases")
    if _has_complex_payload(trajectory):
        raise ValueError("trajectory must contain real-valued phase-space samples")
    try:
        require_real_values(trajectory, name="trajectory", allow_object=True)
        traj = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("trajectory must be a finite 1D or 2D float array") from exc
    if traj.ndim == 1:
        traj = traj[:, np.newaxis]
    elif traj.ndim != 2:
        raise ValueError(f"trajectory must be 1D or 2D, got shape {traj.shape}")
    if traj.shape[1] == 0:
        raise ValueError("trajectory must have a positive coordinate dimension")
    if not np.all(np.isfinite(traj)):
        raise ValueError("trajectory must contain only finite values")
    return np.ascontiguousarray(traj, dtype=np.float64)


def _validate_epsilons(epsilons: object) -> FloatArray:
    """Return the epsilon radii as a validated positive finite array, else raise."""
    raw = np.asarray(epsilons)
    if _contains_boolean_alias(epsilons):
        raise ValueError("epsilons must not contain boolean values")
    if _contains_numeric_string_alias(epsilons):
        raise ValueError("epsilons must not contain numeric-string aliases")
    if _has_complex_payload(epsilons):
        raise ValueError("epsilons must contain real-valued distance thresholds")
    try:
        require_real_values(epsilons, name="epsilons", allow_object=True)
        eps = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("epsilons must be a finite one-dimensional array") from exc
    if eps.ndim != 1:
        raise ValueError(f"epsilons must be one-dimensional, got shape {eps.shape}")
    if not np.all(np.isfinite(eps)) or np.any(eps < 0.0):
        raise ValueError("epsilons must contain only finite non-negative values")
    return np.ascontiguousarray(np.sort(eps), dtype=np.float64)


def _validate_dimension_result_epsilons(epsilons: object) -> FloatArray:
    """Return the backend result epsilons matching the request, else raise."""
    eps = _validate_epsilons(epsilons)
    if np.any(eps <= 0.0):
        raise ValueError("epsilons must be positive for log-log scaling")
    if eps.size > 1 and np.any(np.diff(eps) <= 0.0):
        raise ValueError("epsilons must be strictly increasing for log-log scaling")
    return eps


def _validate_int_at_least(value: object, *, name: str, minimum: int) -> int:
    """Return ``value`` as an integer at least the minimum, else raise."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result}")
    return result


def _validate_sampling_controls(max_pairs: object, seed: object) -> tuple[int, int]:
    """Validate shared native ranges before selecting any numerical owner.

    Parameters
    ----------
    max_pairs : object
        Positive pair budget fitting the platform's native unsigned integer.
    seed : object
        Non-negative unsigned 64-bit random seed.

    Returns
    -------
    tuple[int, int]
        Plain integer pair budget and seed admitted by every public owner.

    Raises
    ------
    ValueError
        If either control has an invalid source type or exceeds its range.
    """
    count = _validate_int_at_least(max_pairs, name="max_pairs", minimum=1)
    random_seed = _validate_int_at_least(seed, name="seed", minimum=0)
    if count > int(np.iinfo(np.uintp).max):
        raise ValueError("max_pairs must fit a native unsigned integer")
    if random_seed > 2**64 - 1:
        raise ValueError("seed must fit an unsigned 64-bit integer")
    return count, random_seed


def _validate_spectrum(lyapunov_exponents: object) -> FloatArray:
    """Return the Lyapunov spectrum as a validated finite vector, else raise."""
    raw = np.asarray(lyapunov_exponents)
    if _contains_boolean_alias(lyapunov_exponents):
        raise ValueError("lyapunov_exponents must not contain boolean values")
    if _contains_numeric_string_alias(lyapunov_exponents):
        raise ValueError("lyapunov_exponents must not contain numeric-string aliases")
    if _has_complex_payload(lyapunov_exponents):
        raise ValueError("lyapunov_exponents must contain real-valued exponents")
    try:
        require_real_values(
            lyapunov_exponents, name="lyapunov_exponents", allow_object=True
        )
        le = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("lyapunov_exponents must be a finite 1D float array") from exc
    if le.ndim != 1:
        raise ValueError(
            f"lyapunov_exponents must be one-dimensional, got shape {le.shape}"
        )
    if not np.all(np.isfinite(le)):
        raise ValueError("lyapunov_exponents must contain only finite values")
    return np.ascontiguousarray(le, dtype=np.float64)


def _validate_non_negative_float(value: object, *, name: str) -> float:
    """Return ``value`` as a non-negative finite float, else raise."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite non-negative real, got {value!r}")
    result = float(value)
    if not np.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    return result


def _validate_ci_values(value: object, *, expected_size: int) -> FloatArray:
    """Return backend correlation-integral values matching the reference."""
    if _contains_boolean_alias(value):
        raise ValueError("correlation integral output must not contain boolean values")
    if _contains_numeric_string_alias(value):
        raise ValueError(
            "correlation integral output must not contain numeric-string aliases"
        )
    raw = np.asarray(value)
    if _has_complex_payload(value):
        raise ValueError("correlation integral output must contain real values")
    try:
        require_real_values(value, name="value", allow_object=True)
        ci = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("correlation integral output must be numeric") from exc
    if ci.shape != (expected_size,):
        raise ValueError(
            f"correlation integral output shape {ci.shape} does not match "
            f"({expected_size},)"
        )
    if not np.all(np.isfinite(ci)):
        raise ValueError("correlation integral output must contain only finite values")
    if np.any((ci < -1e-12) | (ci > 1.0 + 1e-12)):
        raise ValueError("correlation integral output must lie in [0, 1]")
    if ci.size > 1 and np.any(np.diff(ci) < -1e-12):
        raise ValueError("correlation integral output must be monotonic in epsilon")
    return np.ascontiguousarray(np.clip(ci, 0.0, 1.0), dtype=np.float64)


def _validate_ci_exact_reference(
    value: object,
    *,
    expected: FloatArray,
    atol: float,
) -> FloatArray:
    """Return the exact correlation-integral reference over the radii."""
    result = _validate_ci_values(value, expected_size=int(expected.size))
    if not np.allclose(result, expected, rtol=0.0, atol=atol):
        raise ValueError(
            "correlation integral backend output diverged from exact reference"
        )
    return result


def _validate_ky_dimension(
    value: object,
    *,
    n_exponents: int,
    expected: float | None = None,
    atol: float = 1e-12,
) -> float:
    """Return the backend Kaplan-Yorke dimension matching the reference."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("kaplan_yorke_dimension must not be a boolean value")
    if _has_complex_payload(value):
        raise ValueError("kaplan_yorke_dimension must be real-valued")
    dimension = _validate_non_negative_float(value, name="kaplan_yorke_dimension")
    if dimension > n_exponents + 1e-12:
        raise ValueError("kaplan_yorke_dimension must not exceed spectrum length")
    clipped = min(dimension, float(n_exponents))
    if expected is not None and abs(clipped - expected) > atol:
        raise ValueError(
            "kaplan_yorke_dimension backend output diverged from exact reference"
        )
    return clipped


@dataclass
class CorrelationDimensionResult:
    """Result of correlation dimension estimation.

    Attributes
    ----------
        D2: Estimated correlation dimension.
        epsilons: (K,) array of distance thresholds used.
        C_eps: (K,) correlation integral values C(ε).
        slope: (K-1,) local log-log slopes.
        scaling_range: (ε_lo, ε_hi) range where power law holds.
    """

    D2: float
    epsilons: FloatArray
    C_eps: FloatArray
    slope: FloatArray
    scaling_range: tuple[float, float]

    def __post_init__(self) -> None:
        d2 = _validate_non_negative_float(self.D2, name="D2")
        epsilons = _validate_dimension_result_epsilons(self.epsilons)
        try:
            c_eps = _validate_ci_values(self.C_eps, expected_size=int(epsilons.size))
        except ValueError as exc:
            raise ValueError(f"C_eps {exc}") from exc
        if _contains_boolean_alias(self.slope):
            raise ValueError("slope must not contain boolean values")
        if _contains_numeric_string_alias(self.slope):
            raise ValueError("slope must not contain numeric-string aliases")
        if _has_complex_payload(self.slope):
            raise ValueError("slope must contain real values")
        try:
            slope = np.asarray(self.slope, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("slope must be a finite one-dimensional array") from exc
        if slope.ndim != 1:
            raise ValueError("slope must be one-dimensional")
        if not np.all(np.isfinite(slope)):
            raise ValueError("slope must contain only finite values")
        if slope.size not in {max(int(epsilons.size) - 1, 0), 1}:
            raise ValueError("slope length must match epsilon intervals")
        if not isinstance(self.scaling_range, tuple) or len(self.scaling_range) != 2:
            raise ValueError("scaling_range must contain two finite values")
        lo = _validate_non_negative_float(self.scaling_range[0], name="scaling_range")
        hi = _validate_non_negative_float(self.scaling_range[1], name="scaling_range")
        if hi < lo:
            raise ValueError("scaling_range upper bound must be >= lower bound")

        self.D2 = d2
        self.epsilons = epsilons
        self.C_eps = c_eps
        self.slope = np.array(slope, dtype=np.float64, order="C", copy=True)
        self.scaling_range = (lo, hi)


def _prepare_pair_indices(
    total_t: int,
    max_pairs: int,
    seed: int,
) -> tuple[IntArray, IntArray] | None:
    """Pre-select pair indices for non-Rust correlation-integral paths.

    Returns ``(idx_i, idx_j)`` — either the full upper-triangle or a
    seed-deterministic subsample — or ``None`` when the trajectory is
    too short for any pair to exist.
    """
    if total_t <= 1:
        return None
    total_pairs = total_t * (total_t - 1) // 2
    if total_pairs <= max_pairs:
        idx_i, idx_j = np.triu_indices(total_t, k=1)
        return (
            np.ascontiguousarray(idx_i, dtype=np.int64),
            np.ascontiguousarray(idx_j, dtype=np.int64),
        )
    rng = np.random.default_rng(seed)
    idx_i = rng.integers(0, total_t, max_pairs).astype(np.int64)
    idx_j = rng.integers(0, total_t, max_pairs).astype(np.int64)
    mask = idx_i != idx_j
    return idx_i[mask], idx_j[mask]


def _correlation_integral_exact_reference(
    trajectory: FloatArray,
    idx_i: IntArray,
    idx_j: IntArray,
    epsilons: FloatArray,
) -> FloatArray:
    """Return the exact correlation-integral reference (NumPy floor)."""
    if idx_i.size == 0:
        return np.zeros(epsilons.size, dtype=np.float64)
    dists = row_distances(trajectory[idx_i], trajectory[idx_j])
    return _validate_ci_values(
        np.array([np.sum(dists < eps) / dists.size for eps in epsilons]),
        expected_size=int(epsilons.size),
    )


def _kaplan_yorke_exact_reference(lyapunov_exponents: FloatArray) -> float:
    """Return the exact Kaplan-Yorke dimension from a Lyapunov spectrum."""
    return kaplan_yorke_reference(lyapunov_exponents)


def correlation_integral(
    trajectory: object,
    epsilons: object,
    max_pairs: object = 50000,
    seed: object = 42,
    *,
    backend: str = "auto",
) -> FloatArray:
    """Correlation integral ``C(ε) = fraction of pairs within ε``.

    Grassberger-Procaccia 1983: ``C(ε) ∝ ε^{D₂}`` in the scaling
    region.

    Dispatches to the active backend. For ``T · (T−1)/2 ≤ max_pairs``
    all pairs are evaluated against a stable float64 reference. When
    subsampling is needed the Python dispatcher owns
    the RNG and passes deterministic indices to every non-Rust
    backend, while the Rust path keeps its in-kernel RNG for API
    stability.

    Parameters
    ----------
    trajectory : object
        ``(T, d)`` embedded trajectory.
    epsilons : object
        ``(K,)`` distance thresholds.
    max_pairs : object
        Positive native-width unsigned pair budget.
    seed : object
        Unsigned 64-bit seed for pair subsampling.
    backend : str
        Required runtime, or ``"auto"`` for the legacy fallback policy.

    Returns
    -------
    FloatArray
        ``(K,)`` array of ``C(ε)`` values.

    Raises
    ------
    ValueError
        If an input is malformed or out of range, or ``backend`` is unknown.
    RuntimeError
        If an explicitly named ``backend`` is unavailable, lacks the kernel,
        or fails.
    """
    traj = _validate_trajectory(trajectory)
    t, d = int(traj.shape[0]), int(traj.shape[1])
    eps_sorted = _validate_epsilons(epsilons)
    max_pairs, seed = _validate_sampling_controls(max_pairs, seed)
    owner, backend_fn = _dispatch("ci", backend)
    pair_result = _prepare_pair_indices(t, max_pairs, seed)
    if pair_result is None:
        return np.zeros(eps_sorted.size, dtype=np.float64)
    idx_i, idx_j = pair_result
    expected = _correlation_integral_exact_reference(traj, idx_i, idx_j, eps_sorted)
    full_pairs = idx_i.size == t * (t - 1) // 2

    if backend_fn is not None and owner == "rust":
        fn_rust = cast(
            "Callable[[FloatArray, int, int, FloatArray, int, int], FloatArray]",
            backend_fn,
        )
        try:
            rust_output = fn_rust(
                np.ascontiguousarray(traj.ravel(), dtype=np.float64),
                t,
                d,
                eps_sorted,
                max_pairs,
                seed,
            )
            if full_pairs:
                return _validate_ci_exact_reference(
                    rust_output,
                    expected=expected,
                    atol=1e-12,
                )
            return _validate_ci_values(
                rust_output,
                expected_size=int(eps_sorted.size),
            )
        except (ImportError, RuntimeError, OSError, KeyError) as exc:
            if backend != "auto":
                raise RuntimeError(f"dimension backend {owner!r} failed") from exc
            backend_fn = None

    if backend_fn is not None:
        fn = cast(
            "Callable[[FloatArray, int, int, IntArray, IntArray, FloatArray], "
            "FloatArray]",
            backend_fn,
        )
        try:
            return _validate_ci_exact_reference(
                fn(
                    np.ascontiguousarray(traj.ravel(), dtype=np.float64),
                    t,
                    d,
                    idx_i,
                    idx_j,
                    eps_sorted,
                ),
                expected=expected,
                atol=1e-9 if owner == "mojo" else 1e-12,
            )
        except (ImportError, RuntimeError, OSError, KeyError) as exc:
            if backend != "auto":
                raise RuntimeError(f"dimension backend {owner!r} failed") from exc
            backend_fn = None

    return expected


def correlation_dimension(
    trajectory: object,
    n_epsilons: object = 30,
    max_pairs: object = 50000,
    seed: object = 42,
    *,
    backend: str = "auto",
) -> CorrelationDimensionResult:
    """Estimate ``D₂`` via a log-log plateau over ``C(ε)``.

    Parameters
    ----------
    trajectory : object
        Phase-space trajectory, shape ``(T, d)``.
    n_epsilons : object
        Number of radii, at least two and fitting native float64 array capacity.
    max_pairs : object
        Positive native-width unsigned pair budget. A budget covering
        ``T * (T - 1) // 2`` evaluates all pairs.
    seed : object
        Unsigned 64-bit seed for the selected owner's sampling law.
    backend : str
        Required integral runtime, or ``"auto"`` for legacy fallback.

    Returns
    -------
    CorrelationDimensionResult
        The estimated correlation dimension ``D₂`` result.

    Raises
    ------
    ValueError
        If an input is malformed or out of range, or ``backend`` is unknown.
    RuntimeError
        If an explicitly named ``backend`` is unavailable, lacks the kernel,
        or fails.
    """
    traj = _validate_trajectory(trajectory)
    n_epsilons = _validate_int_at_least(
        n_epsilons,
        name="n_epsilons",
        minimum=2,
    )
    if n_epsilons > int(np.iinfo(np.intp).max) // np.dtype(np.float64).itemsize:
        raise ValueError("n_epsilons must fit native float64 array capacity")
    max_pairs, seed = _validate_sampling_controls(max_pairs, seed)
    _dispatch("ci", backend)
    diam = _attractor_diameter(traj)
    if diam == 0:
        epsilons = np.array([1.0], dtype=np.float64)
        return CorrelationDimensionResult(
            D2=0.0,
            epsilons=epsilons,
            C_eps=correlation_integral(
                traj, epsilons, max_pairs, seed, backend=backend
            ),
            slope=np.array([0.0]),
            scaling_range=(1.0, 1.0),
        )
    upper_epsilon = diam * (1.0 - 8.0 * np.finfo(np.float64).eps)
    if not np.isfinite(diam) or diam * 0.01 == 0.0:
        raise ValueError("trajectory diameter cannot produce finite positive radii")
    epsilons = np.logspace(
        np.log10(diam * 0.01),
        np.log10(upper_epsilon),
        n_epsilons,
    )
    _validate_dimension_result_epsilons(epsilons)
    C_eps = correlation_integral(traj, epsilons, max_pairs, seed, backend=backend)

    valid = C_eps > 0
    if valid.sum() < 3:
        return CorrelationDimensionResult(
            D2=0.0,
            epsilons=epsilons,
            C_eps=C_eps,
            slope=np.zeros(len(epsilons) - 1),
            scaling_range=(float(epsilons[0]), float(epsilons[-1])),
        )

    valid_indices = np.flatnonzero(valid)
    first_valid = int(valid_indices[0])
    log_eps = np.log(epsilons[valid])
    log_C = np.log(C_eps[valid])
    slopes = np.diff(log_C) / np.diff(log_eps)
    full_slopes: FloatArray = np.zeros(len(epsilons) - 1, dtype=np.float64)
    full_slopes[first_valid : first_valid + len(slopes)] = slopes

    window = min(5, len(slopes))
    best_var = float(np.inf)
    best_start = 0
    for i in range(len(slopes) - window + 1):
        v = float(np.var(slopes[i : i + window]))
        if v < best_var:
            best_var = v
            best_start = i

    D2 = max(0.0, float(np.mean(slopes[best_start : best_start + window])))
    eps_valid = epsilons[valid]
    scaling_lo = float(eps_valid[best_start])
    scaling_hi = float(eps_valid[min(best_start + window, len(eps_valid) - 1)])

    return CorrelationDimensionResult(
        D2=D2,
        epsilons=epsilons,
        C_eps=C_eps,
        slope=full_slopes,
        scaling_range=(scaling_lo, scaling_hi),
    )


def _attractor_diameter(trajectory: FloatArray) -> float:
    """Estimate attractor diameter as max distance between sampled points."""
    t = trajectory.shape[0]
    if t <= 1:
        return 0.0
    if t > 200:
        rng = np.random.default_rng(0)
        idx = rng.choice(t, 200, replace=False)
        sample = trajectory[idx]
    else:
        sample = trajectory
    maxd = 0.0
    for i in range(len(sample)):
        dists = row_distances(sample[i], sample)
        d = float(np.max(dists))
        if d > maxd:
            maxd = d
    return maxd


def kaplan_yorke_dimension(
    lyapunov_exponents: object, *, backend: str = "auto"
) -> float:
    """Kaplan-Yorke dimension estimate from a Lyapunov spectrum.

    ``D_KY = j + (Σ_{i=1}^{j} λ_i) / |λ_{j+1}|`` where ``j`` is the
    largest index such that the cumulative sum of the first ``j``
    exponents is non-negative.

    Kaplan & Yorke 1979. This computes the spectrum formula; it does not
    validate dynamical hypotheses identifying it with information dimension.

    Parameters
    ----------
    lyapunov_exponents : object
        ``(N,)`` Lyapunov exponents.
    backend : str
        Required runtime, or ``"auto"`` for the legacy fallback policy.

    Returns
    -------
    float
        ``D_KY``. Returns ``0.0`` if the largest exponent is negative (stable fixed
        point, zero-dimensional attractor).

    Raises
    ------
    ValueError
        If an input is malformed or out of range, or ``backend`` is unknown.
    RuntimeError
        If an explicitly named ``backend`` is unavailable, lacks the kernel,
        or fails.
    """
    le = _validate_spectrum(lyapunov_exponents)
    owner, backend_fn = _dispatch("ky", backend)
    if le.size == 0:
        return 0.0
    expected = _kaplan_yorke_exact_reference(le)
    if backend_fn is not None:
        fn = cast("Callable[[FloatArray], float]", backend_fn)
        le_sorted = np.sort(le)[::-1]
        try:
            return _validate_ky_dimension(
                fn(np.ascontiguousarray(le_sorted, dtype=np.float64)),
                n_exponents=int(le_sorted.size),
                expected=expected,
                atol=1e-9 if owner == "mojo" else 1e-12,
            )
        except (ImportError, RuntimeError, OSError, KeyError) as exc:
            if backend != "auto":
                raise RuntimeError(f"dimension backend {owner!r} failed") from exc
            backend_fn = None

    return expected
