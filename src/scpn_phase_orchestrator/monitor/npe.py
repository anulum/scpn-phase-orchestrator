# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Normalised Persistent Entropy (NPE)

"""Normalised persistent entropy of the circular phase-distance matrix.

Computed from the H₀ persistence diagram with a 5-backend fallback chain.

* ``phase_distance_matrix`` — pairwise circular distance in ``[0, π]``.
* ``compute_npe`` — normalised H₀ persistent entropy via single-
  linkage clustering on the distance matrix.

Reference: *Scientific Reports* 2025 — NPE outperforms Kuramoto R
for synchronisation detection. The single-linkage shortcut replaces
a full Vietoris–Rips persistence (ripser) with O(N²) union-find.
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
ArrayPayload: TypeAlias = NDArray[np.generic]

__all__ = [
    "ACTIVE_BACKEND",
    "AVAILABLE_BACKENDS",
    "compute_npe",
    "npe_backend",
    "phase_distance_matrix",
]


_BACKEND_NAMES = ("rust", "mojo", "julia", "go", "python")


def _load_rust_fns() -> dict[str, object]:
    """Load the Rust NPE backend callables."""
    from spo_kernel import compute_npe as rust_npe
    from spo_kernel import phase_distance_matrix as rust_pdm

    return {"phase_distance_matrix": rust_pdm, "compute_npe": rust_npe}


def _load_mojo_fns() -> dict[str, object]:
    """Load the Mojo NPE backend callables."""
    from ..experimental.accelerators.monitor._npe_mojo import (
        _ensure_exe,
        compute_npe_mojo,
        phase_distance_matrix_mojo,
    )

    _ensure_exe()
    return {
        "phase_distance_matrix": phase_distance_matrix_mojo,
        "compute_npe": compute_npe_mojo,
    }


def _load_julia_fns() -> dict[str, object]:
    """Load the Julia NPE backend callables."""
    require_juliacall_main()
    from ..experimental.accelerators.monitor._npe_julia import (
        compute_npe_julia,
        phase_distance_matrix_julia,
    )

    return {
        "phase_distance_matrix": phase_distance_matrix_julia,
        "compute_npe": compute_npe_julia,
    }


def _load_go_fns() -> dict[str, object]:
    """Load the Go NPE backend callables."""
    from ..experimental.accelerators.monitor._npe_go import (
        _load_lib,
        compute_npe_go,
        phase_distance_matrix_go,
    )

    _load_lib()
    return {
        "phase_distance_matrix": phase_distance_matrix_go,
        "compute_npe": compute_npe_go,
    }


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
_SLOTS = ("phase_distance_matrix", "compute_npe")


def _require_known_backend(backend: str) -> None:
    """Refuse an unknown owner name before any computation."""
    if backend not in (*_BACKEND_NAMES, "auto"):
        raise ValueError(f"unknown NPE backend: {backend!r}")


def _dispatch(fn_name: str, backend: str = "auto") -> tuple[str, object | None]:
    """Resolve the owner of ``fn_name`` and its callable.

    Parameters
    ----------
    fn_name : str
        ``"phase_distance_matrix"`` or ``"compute_npe"``.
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
                raise RuntimeError(f"NPE backend {name!r} unavailable") from exc
            continue
        if fn is None:
            if backend != "auto":
                raise RuntimeError(f"NPE backend {name!r} lacks {fn_name}")
            continue
        return name, fn
    return "python", None


def npe_backend(slot: str, backend: str = "auto") -> str:
    """Return the owner that serves one NPE operation.

    Parameters
    ----------
    slot : str
        ``"phase_distance_matrix"`` or ``"compute_npe"``.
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
        raise ValueError(f"unknown NPE operation: {slot!r}")
    owner, _ = _dispatch(slot, backend)
    return owner


def _contains_boolean_alias(raw: ArrayPayload) -> bool:
    """Return whether the array contains any boolean alias."""
    if raw.dtype == np.bool_:
        return True
    if raw.dtype != object:
        return False
    return any(isinstance(value, (bool, np.bool_)) for value in raw.flat)


def _contains_complex_alias(raw: ArrayPayload) -> bool:
    """Return whether the array contains any complex-number alias."""
    if np.iscomplexobj(raw):
        return True
    if raw.dtype != object:
        return False
    return any(isinstance(value, complex | np.complexfloating) for value in raw.flat)


def _is_numeric_string_alias(value: object) -> bool:
    """Return whether ``value`` is a string-like scalar parsable as a float."""
    if not isinstance(value, (str, bytes, np.str_, np.bytes_)):
        return False
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def _contains_numeric_string_alias(raw: ArrayPayload) -> bool:
    """Return whether the array contains a numeric string alias."""
    if raw.dtype.kind not in {"O", "S", "U"}:
        return False
    object_array = raw.astype(object, copy=False)
    return any(_is_numeric_string_alias(value) for value in object_array.flat)


def _validate_phases(phases: object) -> FloatArray:
    """Return ``phases`` as a 1-D contiguous finite float array, else raise."""
    raw = np.asarray(phases)
    if _contains_boolean_alias(raw):
        raise ValueError("phases must not contain boolean values")
    if _contains_numeric_string_alias(raw):
        raise ValueError("phases must not contain numeric-string aliases")
    if _contains_complex_alias(raw):
        raise ValueError("phases must contain real-valued phase samples")
    try:
        require_real_values(phases, name="phases", allow_object=True)
        array = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("phases must be a one-dimensional float array") from exc
    if array.ndim != 1:
        raise ValueError(f"phases shape {array.shape} must be one-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError("phases must contain only finite values")
    return np.ascontiguousarray(array, dtype=np.float64)


def _validate_distance_matrix(
    value: object,
    *,
    n_phases: int,
    expected: FloatArray | None = None,
    atol: float = 1.0e-10,
) -> FloatArray:
    """Return a validated square circular phase-distance matrix, else raise."""
    raw = np.asarray(value)
    if _contains_boolean_alias(raw):
        raise ValueError("phase distance matrix must not contain boolean values")
    if _contains_numeric_string_alias(raw):
        raise ValueError(
            "phase distance matrix must not contain numeric-string aliases"
        )
    if _contains_complex_alias(raw):
        raise ValueError("phase distance matrix must contain real values")
    try:
        require_real_values(value, name="value", allow_object=True)
        matrix = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("phase distance matrix must be numeric") from exc
    if matrix.shape == (n_phases * n_phases,):
        matrix = matrix.reshape(n_phases, n_phases)
    if matrix.shape != (n_phases, n_phases):
        raise ValueError(
            f"phase distance matrix shape {matrix.shape} does not match "
            f"({n_phases}, {n_phases})"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("phase distance matrix must contain only finite values")
    tolerance = 1e-12
    if np.any(matrix < -tolerance) or np.any(matrix > np.pi + tolerance):
        raise ValueError("phase distance matrix entries must lie in [0, pi]")
    if not np.allclose(matrix, matrix.T, rtol=0.0, atol=1e-10):
        raise ValueError("phase distance matrix must be symmetric")
    if not np.allclose(np.diag(matrix), 0.0, rtol=0.0, atol=1e-10):
        raise ValueError("phase distance matrix diagonal must be zero")
    matrix = np.clip(matrix, 0.0, np.pi)
    np.fill_diagonal(matrix, 0.0)
    if expected is not None:
        if expected.shape != (n_phases, n_phases):
            raise ValueError(
                "phase distance matrix expected output shape must match "
                f"({n_phases}, {n_phases})"
            )
        if not np.allclose(matrix, expected, rtol=0.0, atol=atol):
            raise ValueError(
                "phase distance matrix must match exact circular phase distances"
            )
    return np.ascontiguousarray(matrix, dtype=np.float64)


def _validate_max_radius(max_radius: float | None) -> float:
    """Return ``max_radius`` as a finite value in [0, pi], else raise."""
    if max_radius is None:
        return float(np.pi)
    if isinstance(max_radius, (bool, np.bool_)) or not isinstance(max_radius, Real):
        raise ValueError(
            f"max_radius must be a finite non-negative real, got {max_radius!r}"
        )
    radius = float(max_radius)
    if not np.isfinite(radius) or radius < 0.0:
        raise ValueError(
            f"max_radius must be finite and non-negative, got {max_radius!r}"
        )
    if radius > np.pi + 1e-12:
        raise ValueError(f"max_radius must not exceed pi, got {max_radius!r}")
    return radius


def _validate_npe_value(
    value: object,
    *,
    expected: float | None = None,
    atol: float = 1.0e-9,
) -> float:
    """Return ``value`` as a normalised persistent entropy in [0, 1], else raise."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"NPE must be a finite real scalar in [0, 1], got {value!r}")
    score = float(value)
    if not np.isfinite(score):
        raise ValueError(f"NPE must be finite, got {value!r}")
    tolerance = 1e-12
    if score < -tolerance or score > 1.0 + tolerance:
        raise ValueError(f"NPE must lie in [0, 1], got {value!r}")
    score = min(1.0, max(0.0, score))
    if expected is not None and abs(score - expected) > atol:
        raise ValueError("NPE must match exact persistent-entropy reference")
    return score


def _phase_distance_reference(phases: FloatArray) -> FloatArray:
    """Return the reference pairwise circular phase-distance matrix (NumPy floor)."""
    diff = phases[:, np.newaxis] - phases[np.newaxis, :]
    matrix = np.abs(np.arctan2(np.sin(diff), np.cos(diff)))
    np.fill_diagonal(matrix, 0.0)
    return np.ascontiguousarray(matrix, dtype=np.float64)


def _npe_from_distance_matrix(dist: FloatArray, radius: float) -> float:
    """Return the single-linkage H0 persistent entropy of a distance matrix."""
    n = int(dist.shape[0])
    if n < 2:
        return 0.0

    triu_idx = np.triu_indices(n, k=1)
    edges = dist[triu_idx]
    sorted_idx = np.argsort(edges)

    parent = list(range(n))
    rank = [0] * n

    def find(x: int) -> int:
        """Return the union-find root of ``node`` with path compression."""
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    lifetimes: list[float] = []
    for idx in sorted_idx:
        i, j = int(triu_idx[0][idx]), int(triu_idx[1][idx])
        d = float(edges[idx])
        if d > radius:
            break
        ri, rj = find(i), find(j)
        if ri != rj:
            lifetimes.append(d)
            if rank[ri] < rank[rj]:
                parent[ri] = rj
            elif rank[ri] > rank[rj]:
                parent[rj] = ri
            else:
                parent[rj] = ri
                rank[ri] += 1

    if not lifetimes:
        return 0.0
    total = sum(lifetimes)
    if total < 1e-15:
        return 0.0
    probs = np.array(lifetimes, dtype=np.float64) / total
    probs = probs[probs > 0]
    entropy = -float(np.sum(probs * np.log(probs)))
    max_entropy = np.log(len(probs)) if len(probs) > 1 else 1.0
    if max_entropy < 1e-15:
        return 0.0
    return _validate_npe_value(entropy / max_entropy)


def _compute_npe_reference(phases: FloatArray, radius: float) -> float:
    """Return the reference normalised persistent entropy of the phases."""
    return _npe_from_distance_matrix(_phase_distance_reference(phases), radius)


def phase_distance_matrix(phases: FloatArray, backend: str = "auto") -> FloatArray:
    """Pairwise circular distance matrix ``d[i, j] ∈ [0, π]``.

    Parameters
    ----------
    phases : FloatArray
        Oscillator phases in radians, shape ``(N,)``.
    backend : str
        ``"auto"`` (NumPy if a native owner fails) or an explicit owner.

    Returns
    -------
    FloatArray
        The pairwise circular distance matrix, shape ``(N, N)``.

    Raises
    ------
    ValueError
        If the phases or the backend name are invalid, or a backend result
        differs from the NumPy reference.
    RuntimeError
        If an explicitly requested owner is unavailable or fails.
    """
    _require_known_backend(backend)
    phases = _validate_phases(phases)
    n = phases.size
    expected = _phase_distance_reference(phases)
    owner, backend_fn = _dispatch("phase_distance_matrix", backend)
    if backend_fn is not None:
        fn = cast("Callable[[FloatArray], FloatArray]", backend_fn)
        try:
            flat = fn(np.ascontiguousarray(phases.ravel(), dtype=np.float64))
            return _validate_distance_matrix(flat, n_phases=n, expected=expected)
        except _NATIVE_FAILURES as exc:
            if backend != "auto":
                raise RuntimeError(f"NPE backend {owner!r} failed") from exc

    return expected


def compute_npe(
    phases: FloatArray, max_radius: float | None = None, backend: str = "auto"
) -> float:
    """Normalised Persistent Entropy from H₀ persistence diagram.

    ``NPE = H(p) / log(|p|)`` where ``p_i = lifetime_i / Σ lifetimes``
    are the normalised birth-to-death lifetimes of the ``N − 1``
    components in the H₀ barcode. Returns values in ``[0, 1]``:
    ``~0`` means one dominant cluster (synchronised); ``~1`` means
    uniform lifetime distribution (incoherent).

    Parameters
    ----------
    phases : FloatArray
        Oscillator phases in radians, shape ``(N,)``.
    max_radius : float | None
        Maximum radius for the persistence filtration, or ``None``.
    backend : str
        ``"auto"`` (NumPy if a native owner fails) or an explicit owner.

    Returns
    -------
    float
        The normalised persistent entropy.

    Raises
    ------
    ValueError
        If an input or the backend name is invalid, or a backend result
        differs from the reference.
    RuntimeError
        If an explicitly requested owner is unavailable or fails.
    """
    _require_known_backend(backend)
    phases = _validate_phases(phases)
    n = phases.size
    radius = _validate_max_radius(max_radius)
    if n < 2:
        return 0.0
    expected = _compute_npe_reference(phases, radius)

    owner, backend_fn = _dispatch("compute_npe", backend)
    if backend_fn is not None:
        fn = cast("Callable[[FloatArray, float], float]", backend_fn)
        try:
            return _validate_npe_value(
                fn(
                    np.ascontiguousarray(phases.ravel(), dtype=np.float64),
                    radius,
                ),
                expected=expected,
            )
        except _NATIVE_FAILURES as exc:
            if backend != "auto":
                raise RuntimeError(f"NPE backend {owner!r} failed") from exc

    return expected
