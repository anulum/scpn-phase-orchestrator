# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Recurrence analysis for phase dynamics

"""Recurrence analysis with a 5-backend fallback chain.

Compute surface:

* :func:`recurrence_matrix` — ``R_ij = Θ(ε − ‖x_i − x_j‖)``.
* :func:`cross_recurrence_matrix` — cross-recurrence of two
  trajectories.
* :func:`rqa` — full Recurrence Quantification Analysis using the
  dispatched matrix; line-length histograms + RQA statistics stay
  Python-side for uniformity.
* :func:`cross_rqa` — cross-RQA; same pattern.

References: Eckmann, Kamphorst & Ruelle 1987, Europhys. Lett.
**4**:973–977; Zbilut & Webber 1992, Phys. Lett. A **171**:199–203;
Marwan et al. 2007, Phys. Reports **438**:237–329.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral, Real
from typing import TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator._array_types import require_real_values
from scpn_phase_orchestrator.monitor._julia_runtime import require_juliacall_main

FloatArray: TypeAlias = NDArray[np.float64]
BoolArray: TypeAlias = NDArray[np.bool_]
ByteArray: TypeAlias = NDArray[np.uint8]

__all__ = [
    "ACTIVE_BACKEND",
    "AVAILABLE_BACKENDS",
    "RQAResult",
    "cross_recurrence_matrix",
    "cross_rqa",
    "recurrence_backend",
    "recurrence_matrix",
    "rqa",
]


_BACKEND_NAMES = ("rust", "mojo", "julia", "go", "python")


def _load_rust_fns() -> dict[str, object]:
    """Load the Rust recurrence-analysis backend callables."""
    from spo_kernel import (
        cross_recurrence_matrix_rust,
        recurrence_matrix_rust,
    )

    def _rust_rm(
        traj_flat: FloatArray,
        t: int,
        d: int,
        epsilon: float,
        angular: bool,
    ) -> ByteArray:
        """Call the Rust recurrence-matrix kernel."""
        return np.asarray(
            recurrence_matrix_rust(traj_flat, t, d, epsilon, angular),
            dtype=np.uint8,
        )

    def _rust_cross(
        a_flat: FloatArray,
        b_flat: FloatArray,
        t: int,
        d: int,
        epsilon: float,
        angular: bool,
    ) -> ByteArray:
        """Call the Rust cross-recurrence-matrix kernel."""
        return np.asarray(
            cross_recurrence_matrix_rust(
                a_flat,
                b_flat,
                t,
                d,
                epsilon,
                angular,
            ),
            dtype=np.uint8,
        )

    return {"rm": _rust_rm, "cross_rm": _rust_cross}


def _load_mojo_fns() -> dict[str, object]:
    """Load the Mojo recurrence-analysis backend callables."""
    from ..experimental.accelerators.monitor._recurrence_mojo import (
        _ensure_exe,
        cross_recurrence_matrix_mojo,
        recurrence_matrix_mojo,
    )

    _ensure_exe()
    return {
        "rm": recurrence_matrix_mojo,
        "cross_rm": cross_recurrence_matrix_mojo,
    }


def _load_julia_fns() -> dict[str, object]:
    """Load the Julia recurrence-analysis backend callables."""
    require_juliacall_main()
    from ..experimental.accelerators.monitor._recurrence_julia import (
        cross_recurrence_matrix_julia,
        recurrence_matrix_julia,
    )

    return {
        "rm": recurrence_matrix_julia,
        "cross_rm": cross_recurrence_matrix_julia,
    }


def _load_go_fns() -> dict[str, object]:
    """Load the Go recurrence-analysis backend callables."""
    from ..experimental.accelerators.monitor._recurrence_go import (
        _load_lib,
        cross_recurrence_matrix_go,
        recurrence_matrix_go,
    )

    _load_lib()
    return {
        "rm": recurrence_matrix_go,
        "cross_rm": cross_recurrence_matrix_go,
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
_SLOTS = ("rm", "cross_rm")


def _require_known_backend(backend: str) -> None:
    """Refuse an unknown owner name before any computation."""
    if backend not in (*_BACKEND_NAMES, "auto"):
        raise ValueError(f"unknown recurrence backend: {backend!r}")


def _dispatch(fn_name: str, backend: str = "auto") -> tuple[str, object | None]:
    """Resolve the owner of ``fn_name`` and its callable.

    Parameters
    ----------
    fn_name : str
        ``"rm"`` or ``"cross_rm"``.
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
                raise RuntimeError(f"recurrence backend {name!r} unavailable") from exc
            continue
        if fn is None:
            if backend != "auto":
                raise RuntimeError(f"recurrence backend {name!r} lacks {fn_name}")
            continue
        return name, fn
    return "python", None


def recurrence_backend(slot: str, backend: str = "auto") -> str:
    """Return the owner that serves one recurrence operation.

    Parameters
    ----------
    slot : str
        ``"rm"`` (recurrence matrix) or ``"cross_rm"`` (cross-recurrence).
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
        raise ValueError(f"unknown recurrence operation: {slot!r}")
    owner, _ = _dispatch(slot, backend)
    return owner


def _contains_boolean_alias(value: object) -> bool:
    """Return whether the value contains any boolean alias."""
    try:
        array = np.asarray(value, dtype=object)
    except (TypeError, ValueError):
        return False
    return any(isinstance(item, (bool, np.bool_)) for item in array.flat)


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
    """Return whether ``value`` contains only numeric string aliases."""
    try:
        array = np.asarray(value, dtype=object)
    except (TypeError, ValueError):
        return False

    saw_string = False
    for item in array.flat:
        if not _is_string_like(item):
            continue
        saw_string = True
        if not _is_numeric_string_alias(item):
            return False
    return saw_string


def _validate_trajectory(value: object, *, name: str) -> FloatArray:
    """Return the trajectory as a validated 2-D finite array, else raise."""
    raw = np.asarray(value)
    if _contains_boolean_alias(value):
        raise ValueError(f"{name} must not contain boolean values")
    if _contains_numeric_string_alias(value):
        raise ValueError(f"{name} must not contain numeric-string aliases")
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must contain real-valued trajectory samples")
    try:
        require_real_values(value, name=name, allow_object=True)
        trajectory = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite 1D or 2D float array") from exc
    if trajectory.ndim == 1:
        trajectory = trajectory[:, np.newaxis]
    elif trajectory.ndim != 2:
        raise ValueError(f"{name} must be 1D or 2D, got shape {trajectory.shape}")
    if not np.all(np.isfinite(trajectory)):
        raise ValueError(f"{name} must contain only finite values")
    return np.ascontiguousarray(trajectory, dtype=np.float64)


def _validate_epsilon(epsilon: object) -> float:
    """Return the recurrence threshold as a non-negative finite float, else raise."""
    if isinstance(epsilon, bool) or not isinstance(epsilon, Real):
        raise ValueError(f"epsilon must be a finite non-negative real, got {epsilon!r}")
    result = float(epsilon)
    if not np.isfinite(result) or result < 0.0:
        raise ValueError(f"epsilon must be finite and non-negative, got {epsilon!r}")
    return result


def _validate_metric(metric: object) -> bool:
    """Return the supported distance-metric name, else raise ``ValueError``."""
    if metric not in {"euclidean", "angular"}:
        raise ValueError("metric must be 'euclidean' or 'angular'")
    return metric == "angular"


def _validate_line_min(value: object, *, name: str) -> int:
    """Return the minimum line length as an integer at least 2, else raise."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be >= 1, got {result}")
    return result


def _validate_unit_interval(value: object, *, name: str) -> float:
    """Return ``value`` as a float in [0, 1], else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real in [0, 1], got {value!r}")
    result = float(value)
    if not np.isfinite(result) or result < 0.0 or result > 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    return result


def _validate_non_negative_float(value: object, *, name: str) -> float:
    """Return ``value`` as a non-negative finite float, else raise."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite non-negative real, got {value!r}")
    result = float(value)
    if not np.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    return result


def _validate_non_negative_int(value: object, *, name: str) -> int:
    """Return ``value`` as a non-negative integer, else raise."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be non-negative, got {result}")
    return result


def _expected_recurrence_matrix(
    traj_a: FloatArray,
    traj_b: FloatArray,
    *,
    epsilon: float,
    angular: bool,
) -> BoolArray:
    """Return the reference recurrence matrix for the trajectory."""
    diff = traj_a[:, np.newaxis, :] - traj_b[np.newaxis, :, :]
    if angular:
        dist = np.sqrt(np.sum(4.0 * np.sin(diff / 2.0) ** 2, axis=2))
    else:
        dist = np.sqrt(np.sum(diff**2, axis=2))
    result: BoolArray = dist <= epsilon
    return result


def _backend_recurrence_matrix(
    value: object,
    *,
    t: int,
    name: str,
    expected: BoolArray,
) -> BoolArray:
    """Return the backend recurrence matrix matching the reference."""
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} backend output must be array-like") from exc
    if array.size != t * t:
        raise ValueError(
            f"{name} backend output size must be {t * t}, got {array.size}"
        )
    if _contains_numeric_string_alias(value):
        raise ValueError(
            f"{name} backend output must not contain numeric-string aliases"
        )
    try:
        if array.dtype.kind != "b":
            require_real_values(value, name=name, allow_object=True)
        numeric = array.astype(np.float64, copy=False).ravel()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} backend output must be numeric") from exc
    if not np.all(np.isfinite(numeric)):
        raise ValueError(f"{name} backend output must contain only finite values")
    if not np.all((numeric == 0.0) | (numeric == 1.0)):
        raise ValueError(f"{name} backend output must contain only 0/1 values")
    matrix = numeric.reshape(t, t).astype(bool)
    if name == "recurrence_matrix":
        if not np.all(np.diag(matrix)):
            raise ValueError("recurrence_matrix backend output must have true diagonal")
        if not np.array_equal(matrix, matrix.T):
            raise ValueError("recurrence_matrix backend output must be symmetric")
    if expected.shape != (t, t):
        raise ValueError(f"{name} expected output shape must be {(t, t)}")
    if not np.array_equal(matrix, expected):
        raise ValueError(f"{name} backend output must match exact recurrence threshold")
    return matrix


@dataclass
class RQAResult:
    """Standard RQA measures from Marwan et al. 2007."""

    recurrence_rate: float
    determinism: float
    avg_diagonal: float
    max_diagonal: int
    entropy_diagonal: float
    laminarity: float
    trapping_time: float
    max_vertical: int

    def __post_init__(self) -> None:
        self.recurrence_rate = _validate_unit_interval(
            self.recurrence_rate,
            name="recurrence_rate",
        )
        self.determinism = _validate_unit_interval(
            self.determinism,
            name="determinism",
        )
        self.avg_diagonal = _validate_non_negative_float(
            self.avg_diagonal,
            name="avg_diagonal",
        )
        self.max_diagonal = _validate_non_negative_int(
            self.max_diagonal,
            name="max_diagonal",
        )
        self.entropy_diagonal = _validate_non_negative_float(
            self.entropy_diagonal,
            name="entropy_diagonal",
        )
        self.laminarity = _validate_unit_interval(
            self.laminarity,
            name="laminarity",
        )
        self.trapping_time = _validate_non_negative_float(
            self.trapping_time,
            name="trapping_time",
        )
        self.max_vertical = _validate_non_negative_int(
            self.max_vertical,
            name="max_vertical",
        )
        if self.avg_diagonal > self.max_diagonal + 1e-12:
            raise ValueError("avg_diagonal must not exceed max_diagonal")
        if self.max_diagonal == 0 and self.entropy_diagonal > 0.0:
            raise ValueError("entropy_diagonal requires at least one diagonal line")
        if self.trapping_time > self.max_vertical + 1e-12:
            raise ValueError("trapping_time must not exceed max_vertical")


def recurrence_matrix(
    trajectory: FloatArray,
    epsilon: float,
    metric: str = "euclidean",
    backend: str = "auto",
) -> BoolArray:
    """Binary recurrence matrix ``R_ij = ‖x_i − x_j‖ ≤ ε``.

    Parameters
    ----------
    trajectory : FloatArray
        ``(T, d)`` or ``(T,)`` state-space trajectory.
    epsilon : float
        recurrence threshold.
    metric : str
        ``"euclidean"`` or ``"angular"`` (chord distance on ``S¹``).
    backend : str
        ``"auto"`` (NumPy if a native owner fails) or an explicit owner.

    Returns
    -------
    BoolArray
        ``(T, T)`` boolean array.

    Raises
    ------
    ValueError
        If an input or the backend name is invalid, or a backend result
        differs from the exact threshold.
    RuntimeError
        If an explicitly requested owner is unavailable or fails.
    """
    _require_known_backend(backend)
    traj = _validate_trajectory(trajectory, name="trajectory")
    epsilon = _validate_epsilon(epsilon)
    t, d = int(traj.shape[0]), int(traj.shape[1])
    angular = _validate_metric(metric)
    if t == 0:
        return np.zeros((0, 0), dtype=bool)
    flat = traj.ravel()
    expected = _expected_recurrence_matrix(
        traj,
        traj,
        epsilon=epsilon,
        angular=angular,
    )

    owner, backend_fn = _dispatch("rm", backend)
    if backend_fn is not None:
        fn = cast(
            "Callable[[FloatArray, int, int, float, bool], ByteArray]",
            backend_fn,
        )
        try:
            return _backend_recurrence_matrix(
                fn(flat, t, d, epsilon, angular),
                t=t,
                name="recurrence_matrix",
                expected=expected,
            )
        except _NATIVE_FAILURES as exc:
            if backend != "auto":
                raise RuntimeError(f"recurrence backend {owner!r} failed") from exc

    return expected


def cross_recurrence_matrix(
    traj_a: FloatArray,
    traj_b: FloatArray,
    epsilon: float,
    metric: str = "euclidean",
    backend: str = "auto",
) -> BoolArray:
    """Cross-recurrence matrix ``CR_ij = ‖x_i − y_j‖ ≤ ε``.

    ``traj_a`` and ``traj_b`` must have the same length and
    dimensionality.

    Parameters
    ----------
    traj_a : FloatArray
        First trajectory, shape ``(T, d)``.
    traj_b : FloatArray
        Second trajectory, shape ``(T, d)``.
    epsilon : float
        Recurrence threshold.
    metric : str
        Distance metric name.
    backend : str
        ``"auto"`` (NumPy if a native owner fails) or an explicit owner.

    Returns
    -------
    BoolArray
        The binary cross-recurrence matrix.

    Raises
    ------
    ValueError
        If the two trajectories are incompatible or the backend name is
        unknown.
    RuntimeError
        If an explicitly requested owner is unavailable or fails.
    """
    _require_known_backend(backend)
    a = _validate_trajectory(traj_a, name="traj_a")
    b = _validate_trajectory(traj_b, name="traj_b")
    epsilon = _validate_epsilon(epsilon)
    t, d = int(a.shape[0]), int(a.shape[1])
    if b.shape != a.shape:
        raise ValueError(f"trajectories must match: a={a.shape} b={b.shape}")
    angular = _validate_metric(metric)
    if t == 0:
        return np.zeros((0, 0), dtype=bool)
    a_flat = a.ravel()
    b_flat = b.ravel()
    expected = _expected_recurrence_matrix(
        a,
        b,
        epsilon=epsilon,
        angular=angular,
    )

    owner, backend_fn = _dispatch("cross_rm", backend)
    if backend_fn is not None:
        fn = cast(
            "Callable[[FloatArray, FloatArray, int, int, float, bool], ByteArray]",
            backend_fn,
        )
        try:
            return _backend_recurrence_matrix(
                fn(a_flat, b_flat, t, d, epsilon, angular),
                t=t,
                name="cross_recurrence_matrix",
                expected=expected,
            )
        except _NATIVE_FAILURES as exc:
            if backend != "auto":
                raise RuntimeError(f"recurrence backend {owner!r} failed") from exc

    return expected


def _diagonal_lines(R: BoolArray, l_min: int = 2) -> list[int]:
    """Diagonal line lengths, excluding the main diagonal."""
    t = R.shape[0]
    lengths: list[int] = []
    for k in range(1, t):
        count = 0
        for val in np.diag(R, k):
            if val:
                count += 1
            else:
                if count >= l_min:
                    lengths.append(count)
                count = 0
        if count >= l_min:
            lengths.append(count)
    return lengths


def _vertical_lines(R: BoolArray, v_min: int = 2) -> list[int]:
    """Vertical line lengths."""
    t = R.shape[0]
    lengths: list[int] = []
    for col in range(t):
        count = 0
        for row in range(t):
            if R[row, col]:
                count += 1
            else:
                if count >= v_min:
                    lengths.append(count)
                count = 0
        if count >= v_min:
            lengths.append(count)
    return lengths


def _rqa_from_matrix(
    R: BoolArray,
    l_min: int,
    v_min: int,
    exclude_main_diag: bool,
) -> RQAResult:
    """Run the shared line-analysis path for :func:`rqa` and :func:`cross_rqa`."""
    l_min = _validate_line_min(l_min, name="l_min")
    v_min = _validate_line_min(v_min, name="v_min")
    t = R.shape[0]
    if exclude_main_diag:
        R = R.copy()
        np.fill_diagonal(R, False)
        off_diag_total = t * t - t
    else:
        off_diag_total = t * t
    n_recurrent = int(np.sum(R))
    rr = n_recurrent / off_diag_total if off_diag_total > 0 else 0.0

    diag_lengths = _diagonal_lines(R, l_min)
    if diag_lengths:
        det = sum(diag_lengths) / n_recurrent if n_recurrent > 0 else 0.0
        avg_diag = float(np.mean(diag_lengths))
        max_diag = max(diag_lengths)
        counts = np.bincount(diag_lengths)
        counts = counts[counts > 0]
        probs = counts / counts.sum()
        ent_diag = float(-np.sum(probs * np.log(probs)))
    else:
        det = 0.0
        avg_diag = 0.0
        max_diag = 0
        ent_diag = 0.0

    vert_lengths = _vertical_lines(R, v_min)
    if vert_lengths:
        lam = sum(vert_lengths) / n_recurrent if n_recurrent > 0 else 0.0
        trap_time = float(np.mean(vert_lengths))
        max_vert = max(vert_lengths)
    else:
        lam = 0.0
        trap_time = 0.0
        max_vert = 0

    return RQAResult(
        recurrence_rate=rr,
        determinism=det,
        avg_diagonal=avg_diag,
        max_diagonal=max_diag,
        entropy_diagonal=ent_diag,
        laminarity=lam,
        trapping_time=trap_time,
        max_vertical=max_vert,
    )


def rqa(
    trajectory: FloatArray,
    epsilon: float,
    l_min: int = 2,
    v_min: int = 2,
    metric: str = "euclidean",
) -> RQAResult:
    """Full Recurrence Quantification Analysis.

    The recurrence matrix is computed via the 5-backend dispatcher;
    line-length histograms and RQA statistics are computed in
    Python for uniformity across backends.

    Parameters
    ----------
    trajectory : FloatArray
        Phase-space trajectory, shape ``(T, d)``.
    epsilon : float
        Recurrence threshold.
    l_min : int
        Minimum diagonal-line length counted by RQA.
    v_min : int
        Minimum vertical-line length counted by RQA.
    metric : str
        Distance metric name.

    Returns
    -------
    RQAResult
        The recurrence quantification analysis result.
    """
    R = recurrence_matrix(trajectory, epsilon, metric)
    return _rqa_from_matrix(R, l_min, v_min, exclude_main_diag=True)


def cross_rqa(
    traj_a: FloatArray,
    traj_b: FloatArray,
    epsilon: float,
    l_min: int = 2,
    metric: str = "euclidean",
) -> RQAResult:
    """Cross-Recurrence Quantification Analysis between two trajectories.

    Parameters
    ----------
    traj_a : FloatArray
        First trajectory, shape ``(T, d)``.
    traj_b : FloatArray
        Second trajectory, shape ``(T, d)``.
    epsilon : float
        Recurrence threshold.
    l_min : int
        Minimum diagonal-line length counted by RQA.
    metric : str
        Distance metric name.

    Returns
    -------
    RQAResult
        The cross-recurrence quantification analysis result.
    """
    CR = cross_recurrence_matrix(traj_a, traj_b, epsilon, metric)
    return _rqa_from_matrix(CR, l_min, l_min, exclude_main_diag=False)
