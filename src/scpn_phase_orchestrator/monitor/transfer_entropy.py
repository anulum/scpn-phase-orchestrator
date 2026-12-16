# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Phase Transfer Entropy

"""Phase transfer entropy via binned histograms with a 5-backend chain.

Two compute kernels:

* ``phase_transfer_entropy`` — scalar ``TE(X → Y)`` on a pair of
  equal-length phase series.
* ``transfer_entropy_matrix`` — ``(N, N)`` pairwise TE matrix over
  ``N`` oscillator trajectories.

Estimator: 1-step Markov-order conditional entropy difference

    TE(X → Y) = H(Y_{t+1} | Y_t) − H(Y_{t+1} | Y_t, X_t)

with phases wrapped to ``[0, 2π)`` and binned into ``n_bins``
equal-width intervals. Higher TE indicates stronger directional
coupling from source to target.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from numbers import Integral, Real
from typing import TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator._array_types import require_real_values
from scpn_phase_orchestrator.monitor._julia_runtime import require_juliacall_main

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]

__all__ = [
    "ACTIVE_BACKEND",
    "AVAILABLE_BACKENDS",
    "phase_transfer_entropy",
    "transfer_entropy_backend",
    "transfer_entropy_matrix",
]


_BACKEND_NAMES = ("rust", "mojo", "julia", "go", "python")


def _load_rust_fns() -> dict[str, object]:
    """Load the Rust phase-transfer-entropy backend callables."""
    kernel = import_module("spo_kernel")
    phase_transfer_entropy_rust = vars(kernel)["phase_transfer_entropy_rust"]
    transfer_entropy_matrix_rust = vars(kernel)["transfer_entropy_matrix_rust"]

    return {
        "phase_te": phase_transfer_entropy_rust,
        "te_matrix": transfer_entropy_matrix_rust,
    }


def _load_mojo_fns() -> dict[str, object]:
    """Load the Mojo phase-transfer-entropy backend callables."""
    from ..experimental.accelerators.monitor._te_mojo import (
        _ensure_exe,
        phase_te_mojo,
        te_matrix_mojo,
    )

    _ensure_exe()
    return {"phase_te": phase_te_mojo, "te_matrix": te_matrix_mojo}


def _load_julia_fns() -> dict[str, object]:
    """Load the Julia phase-transfer-entropy backend callables."""
    require_juliacall_main()
    from ..experimental.accelerators.monitor._te_julia import (
        phase_te_julia,
        te_matrix_julia,
    )

    return {"phase_te": phase_te_julia, "te_matrix": te_matrix_julia}


def _load_go_fns() -> dict[str, object]:
    """Load the Go phase-transfer-entropy backend callables."""
    from ..experimental.accelerators.monitor._te_go import (
        _load_lib,
        phase_te_go,
        te_matrix_go,
    )

    _load_lib()
    return {"phase_te": phase_te_go, "te_matrix": te_matrix_go}


_LOADERS: dict[str, Callable[[], dict[str, object]]] = {
    "rust": _load_rust_fns,
    "mojo": _load_mojo_fns,
    "julia": _load_julia_fns,
    "go": _load_go_fns,
}
_BACKEND_CACHE: dict[str, dict[str, object]] = {}
__spo_caches__: tuple[str, ...] = ("_BACKEND_CACHE",)


def _load_backend(name: str) -> dict[str, object]:
    """Load and cache the named backend callables."""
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
_SLOTS = ("phase_te", "te_matrix")


def _require_known_backend(backend: str) -> None:
    """Refuse an unknown owner name before any computation."""
    if backend not in (*_BACKEND_NAMES, "auto"):
        raise ValueError(f"unknown transfer-entropy backend: {backend!r}")


def _dispatch(fn_name: str, backend: str = "auto") -> tuple[str, object | None]:
    """Resolve the owner of ``fn_name`` and its callable.

    Parameters
    ----------
    fn_name : str
        ``"phase_te"`` or ``"te_matrix"``.
    backend : str
        ``"auto"`` or one of ``rust``, ``mojo``, ``julia``, ``go``, ``python``.

    Returns
    -------
    tuple[str, object | None]
        The owner name and its callable, or ``("python", None)``.

    Raises
    ------
    ValueError
        If ``backend`` is not a known owner.
    RuntimeError
        If an explicitly requested owner is unavailable or lacks the kernel.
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
            fn = _load_backend(name).get(fn_name)
        except _NATIVE_FAILURES as exc:
            if backend != "auto":
                raise RuntimeError(
                    f"transfer-entropy backend {name!r} unavailable"
                ) from exc
            continue
        if fn is None:
            if backend != "auto":
                raise RuntimeError(f"transfer-entropy backend {name!r} lacks {fn_name}")
            continue
        return name, fn
    return "python", None


def transfer_entropy_backend(slot: str, backend: str = "auto") -> str:
    """Return the owner that serves one transfer-entropy operation.

    Parameters
    ----------
    slot : str
        ``"phase_te"`` or ``"te_matrix"``.
    backend : str
        ``"auto"`` or an explicit owner name.

    Returns
    -------
    str
        ``rust``, ``mojo``, ``julia``, ``go`` or ``python``.

    Raises
    ------
    ValueError
        If ``slot`` or ``backend`` is unknown.
    RuntimeError
        If an explicitly requested owner is unavailable or lacks the kernel.
    """
    if slot not in _SLOTS:
        raise ValueError(f"unknown transfer-entropy operation: {slot!r}")
    owner, _ = _dispatch(slot, backend)
    return owner


def _contains_boolean_alias(value: object) -> bool:
    """Return whether the array contains any boolean alias."""
    try:
        array = np.asarray(value, dtype=object)
    except (TypeError, ValueError):
        return False
    return any(isinstance(item, (bool, np.bool_)) for item in array.flat)


def _is_string_scalar(value: object) -> bool:
    """Return whether ``value`` is a Python or NumPy string scalar."""
    return isinstance(value, (str, bytes, np.str_, np.bytes_))


def _is_numeric_string_alias(value: object) -> bool:
    """Return whether ``value`` is a string scalar accepted by ``float``."""
    if not _is_string_scalar(value):
        return False
    try:
        float(cast("str | bytes", value))
    except (TypeError, ValueError):
        return False
    return True


def _contains_numeric_string_alias(value: object) -> bool:
    """Return whether ``value`` contains string scalars that parse as floats."""
    try:
        array = np.asarray(value, dtype=object)
    except (TypeError, ValueError):
        return False
    saw_string = False
    for item in array.flat:
        if not _is_string_scalar(item):
            continue
        saw_string = True
        if not _is_numeric_string_alias(item):
            return False
    return saw_string


def _validate_phase_vector(value: object, *, name: str) -> FloatArray:
    """Return the value as a 1-D contiguous finite phase vector, else raise."""
    raw = np.asarray(value)
    if _contains_boolean_alias(value):
        raise ValueError(f"{name} must not contain boolean values")
    if _contains_numeric_string_alias(value):
        raise ValueError(f"{name} must not contain numeric-string aliases")
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be a finite real-valued 1-D phase vector")
    if raw.dtype.kind in "mM":
        raise ValueError(
            f"{name} must be plain radians; datetime64 and timedelta64 values "
            "are rejected"
        )
    try:
        require_real_values(value, name=name, allow_object=True)
        phases = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite 1-D phase vector") from exc
    if phases.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {phases.shape}")
    if not np.all(np.isfinite(phases)):
        raise ValueError(f"{name} must contain only finite values")
    return phases


def _validate_phase_series(value: object, *, name: str) -> FloatArray:
    """Return the value as a validated 2-D finite phase series, else raise."""
    raw = np.asarray(value)
    if _contains_boolean_alias(value):
        raise ValueError(f"{name} must not contain boolean values")
    if _contains_numeric_string_alias(value):
        raise ValueError(f"{name} must not contain numeric-string aliases")
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be a finite real-valued 2-D phase series")
    if raw.dtype.kind in "mM":
        raise ValueError(
            f"{name} must be plain radians; datetime64 and timedelta64 values "
            "are rejected"
        )
    try:
        require_real_values(value, name=name, allow_object=True)
        series = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite 2-D phase series") from exc
    if series.ndim != 2:
        raise ValueError(
            f"{name} must be 2-D (oscillators, timesteps), got shape {series.shape}"
        )
    if series.shape[0] == 0 or series.shape[1] == 0:
        raise ValueError(
            f"{name} must contain at least one oscillator and one timestep, "
            f"got shape {series.shape}"
        )
    if not np.all(np.isfinite(series)):
        raise ValueError(f"{name} must contain only finite values")
    return series


def _validate_n_bins(value: object) -> int:
    """Return ``n_bins`` as an integer at least 2, else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("n_bins must be an integer greater than or equal to 2")
    if value < 2:
        raise ValueError("n_bins must be greater than or equal to 2")
    return int(value)


def _validate_te_scalar(
    value: object,
    *,
    name: str = "transfer entropy",
    max_entropy: float | None = None,
) -> float:
    """Return a backend transfer-entropy scalar matching the reference, else raise."""
    if _contains_boolean_alias(value):
        raise ValueError(f"{name} must not be a boolean value")
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite non-negative scalar")
    try:
        require_real_values(value, name=name, allow_object=True)
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite non-negative scalar") from exc
    if not np.isfinite(result) or result < -1e-12:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    if max_entropy is not None and result > max_entropy + 1e-12:
        raise ValueError(f"{name} must not exceed log(n_bins)")
    return max(result, 0.0)


def _validate_te_matrix(
    value: object,
    *,
    n_osc: int,
    max_entropy: float,
    expected: FloatArray,
    atol: float = 1e-12,
) -> FloatArray:
    """Return a backend transfer-entropy matrix matching the reference, else raise."""
    if _contains_boolean_alias(value):
        raise ValueError("transfer entropy matrix must not contain boolean values")
    if _contains_numeric_string_alias(value):
        raise ValueError(
            "transfer entropy matrix must not contain numeric-string aliases"
        )
    try:
        require_real_values(value, name="transfer entropy matrix", allow_object=True)
        matrix = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("transfer entropy matrix must be numeric") from exc
    if matrix.size != n_osc * n_osc:
        raise ValueError(
            "transfer entropy matrix size must match oscillator count squared"
        )
    matrix = matrix.reshape(n_osc, n_osc)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("transfer entropy matrix must contain only finite values")
    if np.any(matrix < -1e-12):
        raise ValueError("transfer entropy matrix must be non-negative")
    if np.any(matrix > max_entropy + 1e-12):
        raise ValueError("transfer entropy matrix entries must not exceed log(n_bins)")
    if not np.allclose(np.diag(matrix), 0.0, rtol=0.0, atol=1e-12):
        raise ValueError("transfer entropy matrix diagonal must be zero")
    matrix = np.maximum(matrix, 0.0)
    np.fill_diagonal(matrix, 0.0)
    reference = np.asarray(expected, dtype=np.float64).reshape(n_osc, n_osc)
    if not np.allclose(matrix, reference, rtol=0.0, atol=atol):
        raise ValueError("transfer entropy matrix diverged from exact reference")
    return np.ascontiguousarray(matrix, dtype=np.float64)


def _conditional_entropy(
    target: IntArray, condition: IntArray, n_cond_bins: int
) -> float:
    """``H(target | condition)`` via histogram."""
    n = len(target)
    h = 0.0
    for c in range(n_cond_bins):
        mask = condition == c
        count = int(np.sum(mask))
        if count < 2:
            continue
        vals = target[mask]
        _, counts = np.unique(vals, return_counts=True)
        probs = counts / count
        h -= (count / n) * float(np.sum(probs * np.log(probs + 1e-30)))
    return h


def _phase_te_reference(
    source_values: FloatArray,
    target_values: FloatArray,
    bin_count: int,
) -> float:
    """Return the reference pairwise phase transfer entropy (NumPy floor)."""
    n_samples = min(len(source_values), len(target_values))
    if n_samples < 3:
        return 0.0
    source_values = source_values[:n_samples]
    target_values = target_values[:n_samples]
    n = n_samples - 1
    bins = np.linspace(0, 2 * np.pi, bin_count + 1)
    src_binned: IntArray = np.clip(
        np.digitize(source_values[:n] % (2 * np.pi), bins) - 1,
        0,
        bin_count - 1,
    ).astype(np.int64)
    tgt_binned: IntArray = np.clip(
        np.digitize(target_values[:n] % (2 * np.pi), bins) - 1,
        0,
        bin_count - 1,
    ).astype(np.int64)
    tgt_next: IntArray = np.clip(
        np.digitize(target_values[1 : n + 1] % (2 * np.pi), bins) - 1,
        0,
        bin_count - 1,
    ).astype(np.int64)
    h_y_yt = _conditional_entropy(tgt_next, tgt_binned, bin_count)
    joint_cond: IntArray = (tgt_binned * bin_count + src_binned).astype(np.int64)
    h_y_yt_x = _conditional_entropy(tgt_next, joint_cond, bin_count * bin_count)
    return _validate_te_scalar(
        h_y_yt - h_y_yt_x,
        max_entropy=float(np.log(bin_count)),
    )


def _te_matrix_reference(series: FloatArray, bin_count: int) -> FloatArray:
    """Return the reference transfer-entropy matrix over all channel pairs."""
    n_osc, _n_time = series.shape
    te: FloatArray = np.zeros((n_osc, n_osc), dtype=np.float64)
    for i in range(n_osc):
        for j in range(n_osc):
            if i != j:
                te[i, j] = _phase_te_reference(series[i], series[j], bin_count)
    return te


def phase_transfer_entropy(
    source: FloatArray, target: FloatArray, n_bins: int = 16, backend: str = "auto"
) -> float:
    """Transfer entropy ``TE(X → Y)`` on binned phase series.

    Parameters
    ----------
    source : FloatArray
        Source phase series, shape ``(T,)``.
    target : FloatArray
        Target phase series, shape ``(T,)``.
    n_bins : int
        Number of histogram bins.
    backend : str
        ``"auto"`` (NumPy if a native owner fails) or an explicit owner.

    Returns
    -------
    float
        The transfer entropy ``TE(X → Y)``.

    Raises
    ------
    ValueError
        If the source or target series contain boolean aliases, numeric-string
        aliases, complex values, time-unit values, non-finite values, or
        non-vector shapes, if their lengths differ, or if the backend name is
        unknown.
    RuntimeError
        If an explicitly requested owner is unavailable or fails.
    """
    _require_known_backend(backend)
    bin_count = _validate_n_bins(n_bins)
    source_values = _validate_phase_vector(source, name="source")
    target_values = _validate_phase_vector(target, name="target")
    if len(source_values) != len(target_values):
        raise ValueError(
            "source and target must have the same length, got "
            f"{len(source_values)} and {len(target_values)}"
        )
    if len(source_values) < 3:
        return 0.0
    expected = _phase_te_reference(source_values, target_values, bin_count)
    owner, backend_fn = _dispatch("phase_te", backend)
    if backend_fn is not None:
        fn = cast("Callable[[FloatArray, FloatArray, int], float]", backend_fn)
        try:
            result = fn(
                np.ascontiguousarray(source_values, dtype=np.float64),
                np.ascontiguousarray(target_values, dtype=np.float64),
                bin_count,
            )
            result = _validate_te_scalar(
                result,
                name="backend transfer entropy",
                max_entropy=float(np.log(bin_count)),
            )
            if not np.isclose(
                result,
                expected,
                rtol=0.0,
                atol=1e-9 if owner == "mojo" else 1e-12,
            ):
                raise ValueError(
                    "backend transfer entropy diverged from exact reference"
                )
            return result
        except _NATIVE_FAILURES as exc:
            if backend != "auto":
                raise RuntimeError(
                    f"transfer-entropy backend {owner!r} failed"
                ) from exc

    return expected


def transfer_entropy_matrix(
    phase_series: FloatArray, n_bins: int = 16, backend: str = "auto"
) -> FloatArray:
    """Return the pairwise TE matrix ``[i, j] = TE(i → j)`` with zero diagonal.

    Parameters
    ----------
    phase_series : FloatArray
        Phase time series, shape ``(N, T)``: one row per oscillator.
    n_bins : int
        Number of histogram bins.
    backend : str
        ``"auto"`` (NumPy if a native owner fails) or an explicit owner.

    Returns
    -------
    FloatArray
        The pairwise TE matrix with zero diagonal.

    Raises
    ------
    ValueError
        If ``phase_series`` contains boolean aliases, numeric-string aliases,
        complex values, time-unit values, non-finite values, or a non-matrix
        shape, or if the backend name is unknown.
    RuntimeError
        If an explicitly requested owner is unavailable or fails.
    """
    _require_known_backend(backend)
    bin_count = _validate_n_bins(n_bins)
    series = _validate_phase_series(phase_series, name="phase_series")
    n_osc, n_time = series.shape
    expected = _te_matrix_reference(series, bin_count)
    owner, backend_fn = _dispatch("te_matrix", backend)
    if backend_fn is not None:
        fn = cast("Callable[[FloatArray, int, int, int], FloatArray]", backend_fn)
        try:
            flat = fn(
                np.ascontiguousarray(series.ravel(), dtype=np.float64),
                n_osc,
                n_time,
                bin_count,
            )
            return _validate_te_matrix(
                flat,
                n_osc=n_osc,
                max_entropy=float(np.log(bin_count)),
                expected=expected,
                atol=1e-9 if owner == "mojo" else 1e-12,
            )
        except _NATIVE_FAILURES as exc:
            if backend != "auto":
                raise RuntimeError(
                    f"transfer-entropy backend {owner!r} failed"
                ) from exc

    return expected
