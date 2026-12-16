# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Koopman EDMD-with-control linear predictor

"""Extended Dynamic Mode Decomposition with control — a data-driven linear predictor.

Koopman operator theory lifts a nonlinear controlled system ``x_{k+1} = f(x_k,
u_k)`` into a higher-dimensional space of observables ``ψ(x)`` where the
evolution is approximately *linear*. Extended Dynamic Mode Decomposition (EDMD)
fits that lifted linear model from data; with the control extension of
Korda & Mezić (2018) the fitted model is a linear controlled system

    z_{k+1} = A z_k + B u_k,        x̂_k = C z_k,        z_0 = ψ(x_0),

with ``A ∈ ℝ^{N×N}``, ``B ∈ ℝ^{N×m}``, ``C ∈ ℝ^{n×N}`` and ``N`` the dictionary
size. Given snapshot triples ``(x_i, u_i, y_i)`` with ``y_i = f(x_i, u_i)`` the
matrices are the (regularised) least-squares solutions

    [A, B] = argmin Σ_i ‖ψ(y_i) − A ψ(x_i) − B u_i‖²              (Korda eq. 17)
    C      = argmin Σ_i ‖x_i − C ψ(x_i)‖²                          (Korda eq. 20)

solved in closed form through the lifted data matrices (Korda eq. 22). When the
dictionary contains the state coordinates themselves, ``C`` reduces to the
selection ``[I, 0]`` and the recovery is exact on the training data; we still
fit ``C`` so the predictor degrades gracefully for partial dictionaries.

The lifted predictor is the model layer of the grid-forming (dVOC) oscillation
pack: it feeds the convex Koopman-MPC controller (``actuation.koopman_mpc``)
whose quadratic programme is built directly from ``(A, B, C)`` and whose online
cost is independent of the lift dimension ``N``.

The heavy step is the least-squares solve over the lifted matrices; it runs on
the standard five-backend chain (Rust → Mojo → Julia → Go → Python). The
dictionary lift and the predictor roll-out are control flow over that kernel and
stay Python-side.

References
----------
* Korda & Mezić 2018, *Automatica* 93, 149-160 (arXiv:1611.03537) — linear
  predictors for nonlinear dynamical systems: Koopman operator meets MPC.
* Williams, Kevrekidis & Rowley 2015, *J. Nonlinear Sci.* 25, 1307 — a
  data-driven approximation of the Koopman operator (EDMD).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from numbers import Integral, Real
from threading import Lock
from typing import Protocol, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator.monitor._julia_runtime import require_juliacall_main

FloatArray: TypeAlias = NDArray[np.float64]
ACTIVE_BACKEND: str
AVAILABLE_BACKENDS: list[str]

__all__ = [
    "ACTIVE_BACKEND",
    "AVAILABLE_BACKENDS",
    "KoopmanDictionary",
    "KoopmanObservables",
    "KoopmanPredictor",
    "fit_koopman_predictor",
    "lift_states",
]


class KoopmanObservables(Protocol):
    """The observable-map interface consumed by the EDMD fit and predictor.

    A Koopman observable map declares its original state dimension ``n`` and
    lifts a batch of states ``(K, n)`` to observables ``(K, N)``. Both the
    analytic :class:`KoopmanDictionary` and the learned
    ``monitor.phase_koopman.LearnedKoopmanDictionary`` satisfy it, so the EDMD
    fit and the rolled-out predictor are agnostic to how the lift is produced.
    """

    @property
    def state_dim(self) -> int:
        """The original state dimension ``n``.

        Returns
        -------
        int
            The original state dimension ``n``.
        """
        ...

    def lift(self, states: FloatArray) -> FloatArray:
        """Lift a batch of states ``(K, n)`` to observables ``(K, N)``.

        Parameters
        ----------
        states : numpy.ndarray
            The state batch of shape ``(K, n)``.

        Returns
        -------
        numpy.ndarray
            The lifted batch of shape ``(K, N)``.
        """
        ...


_BACKEND_NAMES = ("rust", "mojo", "julia", "go", "python")

_DICTIONARY_KINDS = ("identity", "polynomial", "rbf", "phase")


# --------------------------------------------------------------------------- #
# Backend chain                                                               #
# --------------------------------------------------------------------------- #
def _load_rust_fns() -> dict[str, object]:
    """Load the Rust EDMD backend callables."""
    from spo_kernel import koopman_edmd_solve_rust

    def _solve(
        x_lift: FloatArray,
        inputs: FloatArray,
        y_lift: FloatArray,
        states: FloatArray,
        regularisation: float,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Call the Rust EDMD least-squares solve kernel."""
        samples, n_lift = x_lift.shape
        n_input = inputs.shape[1]
        n_state = states.shape[1]
        a, b, c = koopman_edmd_solve_rust(
            np.ascontiguousarray(x_lift.ravel(), dtype=np.float64),
            np.ascontiguousarray(inputs.ravel(), dtype=np.float64),
            np.ascontiguousarray(y_lift.ravel(), dtype=np.float64),
            np.ascontiguousarray(states.ravel(), dtype=np.float64),
            int(samples),
            int(n_lift),
            int(n_input),
            int(n_state),
            float(regularisation),
        )
        return (
            np.asarray(a, dtype=np.float64).reshape(n_lift, n_lift),
            np.asarray(b, dtype=np.float64).reshape(n_lift, n_input),
            np.asarray(c, dtype=np.float64).reshape(n_state, n_lift),
        )

    return {"edmd_solve": _solve}


def _load_mojo_fns() -> dict[str, object]:
    """Load the Mojo EDMD backend callables."""
    from ..experimental.accelerators.monitor._koopman_edmd_mojo import (
        _ensure_exe,
        koopman_edmd_solve_mojo,
    )

    _ensure_exe()
    return {"edmd_solve": koopman_edmd_solve_mojo}


def _load_julia_fns() -> dict[str, object]:
    """Load the Julia EDMD backend callables."""
    require_juliacall_main()
    from ..experimental.accelerators.monitor._koopman_edmd_julia import (
        koopman_edmd_solve_julia,
    )

    return {"edmd_solve": koopman_edmd_solve_julia}


def _load_go_fns() -> dict[str, object]:
    """Load the Go EDMD backend callables."""
    from ..experimental.accelerators.monitor._koopman_edmd_go import (
        _load_lib,
        koopman_edmd_solve_go,
    )

    _load_lib()
    return {"edmd_solve": koopman_edmd_solve_go}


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


def _dispatch(fn_name: str) -> object | None:
    """Return the fastest available backend function, or ``None`` for Python.

    The chain is walked active-first; a backend that lacks ``fn_name`` or fails
    to load is skipped so the dispatch never crashes or silently diverges.
    """
    active, available = _backend_state()
    ordered_backends = [active, *available]
    seen: set[str] = set()
    for name in ordered_backends:
        if name in seen:
            continue
        seen.add(name)
        if name == "python":
            return None
        try:
            fn = _load_backend(name)[fn_name]
        except (ImportError, RuntimeError, OSError, KeyError):
            continue
        if fn is not None:
            return fn
    return None


# --------------------------------------------------------------------------- #
# Validation                                                                  #
# --------------------------------------------------------------------------- #
def _contains_boolean_alias(value: object) -> bool:
    """Return whether the value contains any boolean alias."""
    try:
        raw = np.asarray(value, dtype=object)
    except (TypeError, ValueError):
        return False
    return any(isinstance(item, (bool, np.bool_)) for item in raw.flat)


def _contains_complex_alias(value: object) -> bool:
    """Return whether the value contains any complex numeric alias."""
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError):
        return False
    if np.iscomplexobj(raw):
        return True
    if raw.dtype != object:
        return False
    return any(
        isinstance(item, (complex, np.complexfloating))
        for item in np.asarray(value, dtype=object).flat
    )


def _contains_only_real_numbers(value: object) -> bool:
    """Return whether an object payload contains only non-boolean real numbers."""
    raw = np.asarray(value, dtype=object)
    return all(
        isinstance(item, Real) and not isinstance(item, (bool, np.bool_))
        for item in raw.flat
    )


def _as_real_numeric_array(value: object, *, name: str) -> NDArray[np.float64]:
    """Return a copied float array after rejecting coercive source aliases."""
    if _contains_boolean_alias(value):
        raise ValueError(f"{name} must not contain boolean values")
    if _contains_complex_alias(value):
        raise ValueError(f"{name} must be real-valued")
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain only real numbers") from exc
    if raw.dtype == object:
        if not _contains_only_real_numbers(value):
            raise ValueError(f"{name} must contain only real numbers")
    elif raw.dtype.kind not in {"f", "i", "u"}:
        raise ValueError(f"{name} must contain only real numbers")
    return np.array(raw, dtype=np.float64, copy=True)


def _validate_matrix(value: object, *, name: str) -> FloatArray:
    """Return the value as a validated finite matrix, else raise."""
    array = _as_real_numeric_array(value, name=name)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array, got shape {array.shape}")
    if array.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return np.ascontiguousarray(array, dtype=np.float64)


def _validate_vector(value: object, *, name: str) -> FloatArray:
    """Return the value as a validated 1-D finite array, else raise."""
    array = _as_real_numeric_array(value, name=name).ravel()
    if array.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return np.ascontiguousarray(array, dtype=np.float64)


def _validate_int_at_least(value: object, *, name: str, minimum: int) -> int:
    """Return ``value`` as an integer at least the minimum, else raise."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    parsed = int(value)
    if parsed < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return parsed


def _validate_non_negative_real(value: object, *, name: str) -> float:
    """Return ``value`` as a non-negative finite real, else raise."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    parsed = float(value)
    if not np.isfinite(parsed) or parsed < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return parsed


# --------------------------------------------------------------------------- #
# Observable dictionary                                                       #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class KoopmanDictionary:
    """A dictionary of observables ``ψ : ℝ^n → ℝ^N`` for the lift.

    Parameters
    ----------
    kind : str
        One of ``"identity"``, ``"polynomial"``, ``"rbf"`` or ``"phase"``.
    state_dim : int
        The state dimension ``n``.
    degree : int
        Polynomial degree (``"polynomial"`` only); monomials up to and
        including this total degree are appended to the state.
    centres : numpy.ndarray | None
        RBF centres of shape ``(n_centres, n)`` (``"rbf"`` only).
    width : float
        Gaussian RBF width ``σ`` (``"rbf"`` only).
    include_constant : bool
        Whether to prepend the constant observable ``1``.

    Notes
    -----
    The ``"phase"`` dictionary is tuned for phase oscillators: it appends the
    first-harmonic Fourier features ``cos θ_i``, ``sin θ_i`` and the global
    Kuramoto order-parameter components ``R cos Ψ``, ``R sin Ψ``, which render
    the Sakaguchi–Kuramoto vector field close to linear in the lifted space.
    """

    kind: str
    state_dim: int
    degree: int = 2
    centres: FloatArray | None = None
    width: float = 1.0
    include_constant: bool = True
    output_dim: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        """Validate and normalise immutable dictionary configuration."""
        if not isinstance(self.kind, str):
            raise TypeError("kind must be a string")
        if self.kind not in _DICTIONARY_KINDS:
            raise ValueError("kind must be one of: " + ", ".join(_DICTIONARY_KINDS))
        if not isinstance(self.include_constant, bool):
            raise TypeError("include_constant must be a boolean")
        state_dim = _validate_int_at_least(self.state_dim, name="state_dim", minimum=1)
        object.__setattr__(self, "state_dim", state_dim)
        degree = _validate_int_at_least(self.degree, name="degree", minimum=1)
        object.__setattr__(self, "degree", degree)
        object.__setattr__(
            self, "width", _validate_non_negative_real(self.width, name="width")
        )
        if self.kind == "rbf":
            if self.centres is None:
                raise ValueError("rbf dictionary requires centres")
            centres = _validate_matrix(self.centres, name="centres")
            if centres.shape[1] != state_dim:
                raise ValueError(
                    f"centres must have {state_dim} columns, got {centres.shape[1]}"
                )
            if self.width <= 0.0:
                raise ValueError("rbf dictionary requires a positive width")
            centres.setflags(write=False)
            object.__setattr__(self, "centres", centres)
        elif self.centres is not None:
            centres = _validate_matrix(self.centres, name="centres")
            centres.setflags(write=False)
            object.__setattr__(self, "centres", centres)
        object.__setattr__(self, "output_dim", self._compute_output_dim())

    def _compute_output_dim(self) -> int:
        """Return the lifted-feature output dimension for the configuration."""
        constant = 1 if self.include_constant else 0
        if self.kind == "identity":
            return constant + self.state_dim
        if self.kind == "polynomial":
            return constant + self._polynomial_feature_count()
        if self.kind == "rbf":
            centres = cast("FloatArray", self.centres)
            return constant + self.state_dim + int(centres.shape[0])
        # phase: state + (cos, sin) per oscillator + 2 order-parameter terms
        return constant + self.state_dim + 2 * self.state_dim + 2

    def _polynomial_feature_count(self) -> int:
        """Return the polynomial feature count for the degree and inputs."""
        from math import comb

        # Number of monomials of total degree 1..degree in state_dim variables.
        return sum(comb(self.state_dim + d - 1, d) for d in range(1, self.degree + 1))

    def lift(self, states: FloatArray) -> FloatArray:
        """Lift a batch of states ``(K, n)`` to observables ``(K, N)``.

        Parameters
        ----------
        states : numpy.ndarray
            State batch of shape ``(K, n)``.

        Returns
        -------
        numpy.ndarray
            The lifted batch of shape ``(K, output_dim)``.

        Raises
        ------
        ValueError
            If ``states`` is not a finite ``(K, state_dim)`` array.
        """
        matrix = _validate_matrix(states, name="states")
        if matrix.shape[1] != self.state_dim:
            raise ValueError(
                f"states must have {self.state_dim} columns, got {matrix.shape[1]}"
            )
        if self.kind == "identity":
            features = matrix
        elif self.kind == "polynomial":
            features = self._lift_polynomial(matrix)
        elif self.kind == "rbf":
            features = self._lift_rbf(matrix)
        else:
            features = self._lift_phase(matrix)
        if self.include_constant:
            constant = np.ones((matrix.shape[0], 1), dtype=np.float64)
            features = np.hstack((constant, features))
        return np.ascontiguousarray(features, dtype=np.float64)

    def _lift_polynomial(self, states: FloatArray) -> FloatArray:
        """Return the polynomial feature lift of the state."""
        from itertools import combinations_with_replacement

        columns: list[FloatArray] = []
        n = self.state_dim
        for total_degree in range(1, self.degree + 1):
            for combo in combinations_with_replacement(range(n), total_degree):
                term = np.ones(states.shape[0], dtype=np.float64)
                for index in combo:
                    term = term * states[:, index]
                columns.append(term)
        return np.column_stack(columns)

    def _lift_rbf(self, states: FloatArray) -> FloatArray:
        """Return the radial-basis-function feature lift of the state."""
        centres = cast("FloatArray", self.centres)
        # squared distances (K, n_centres) without forming the full 3-tensor
        sq = (
            np.sum(states**2, axis=1)[:, None]
            - 2.0 * states @ centres.T
            + np.sum(centres**2, axis=1)[None, :]
        )
        rbf = np.exp(-np.maximum(sq, 0.0) / (2.0 * self.width**2))
        return np.hstack((states, rbf))

    def _lift_phase(self, states: FloatArray) -> FloatArray:
        """Return the phase (sin/cos) feature lift of the state."""
        cos = np.cos(states)
        sin = np.sin(states)
        order = np.mean(np.exp(1j * states), axis=1)
        order_real = np.real(order)[:, None]
        order_imag = np.imag(order)[:, None]
        return np.hstack((states, cos, sin, order_real, order_imag))


def lift_states(dictionary: KoopmanDictionary, states: FloatArray) -> FloatArray:
    """Lift ``states`` through ``dictionary`` — a free-function alias of ``lift``.

    Parameters
    ----------
    dictionary : KoopmanDictionary
        The observable dictionary.
    states : numpy.ndarray
        State batch of shape ``(K, n)``.

    Returns
    -------
    numpy.ndarray
        The lifted batch of shape ``(K, output_dim)``.
    """
    return dictionary.lift(states)


# --------------------------------------------------------------------------- #
# EDMD solve (the dispatched kernel)                                          #
# --------------------------------------------------------------------------- #
def _edmd_solve_reference(
    x_lift: FloatArray,
    inputs: FloatArray,
    y_lift: FloatArray,
    states: FloatArray,
    regularisation: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Closed-form Tikhonov-regularised EDMD-with-control least squares.

    Solves ``[A, B] = Y_lift Φ^T (Φ Φ^T + ρ I)^{-1}`` with ``Φ = [X_lift; U]``
    (Korda eq. 22) and ``C = X X_lift^T (X_lift X_lift^T + ρ I)^{-1}``, using the
    row-snapshot convention (``X_lift`` is ``(K, N)``).
    """
    n_lift = x_lift.shape[1]
    phi = np.hstack((x_lift, inputs))  # (K, N + m)
    gram = phi.T @ phi
    gram[np.diag_indices_from(gram)] += regularisation
    cross = y_lift.T @ phi  # (N, N + m)
    ab = np.linalg.solve(gram, cross.T).T  # (N, N + m)
    a = np.ascontiguousarray(ab[:, :n_lift], dtype=np.float64)
    b = np.ascontiguousarray(ab[:, n_lift:], dtype=np.float64)

    lift_gram = x_lift.T @ x_lift
    lift_gram[np.diag_indices_from(lift_gram)] += regularisation
    c = np.linalg.solve(lift_gram, (states.T @ x_lift).T).T
    return a, b, np.ascontiguousarray(c, dtype=np.float64)


def _edmd_solve(
    x_lift: FloatArray,
    inputs: FloatArray,
    y_lift: FloatArray,
    states: FloatArray,
    regularisation: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return the reference EDMD Koopman operator via least squares."""
    backend = _dispatch("edmd_solve")
    if backend is None:
        return _edmd_solve_reference(x_lift, inputs, y_lift, states, regularisation)
    solver = cast(
        "Callable[[FloatArray, FloatArray, FloatArray, FloatArray, float], "
        "tuple[FloatArray, FloatArray, FloatArray]]",
        backend,
    )
    return solver(x_lift, inputs, y_lift, states, regularisation)


# --------------------------------------------------------------------------- #
# Predictor                                                                   #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class KoopmanPredictor:
    """A fitted Koopman linear predictor ``z_{k+1}=Az_k+Bu_k``, ``x̂=Cz_k``.

    Parameters
    ----------
    state_matrix : numpy.ndarray
        ``A`` of shape ``(N, N)``.
    input_matrix : numpy.ndarray
        ``B`` of shape ``(N, m)``.
    output_matrix : numpy.ndarray
        ``C`` of shape ``(n, N)``.
    dictionary : KoopmanDictionary
        The observable dictionary used for the lift.
    fit_residual : float
        Root-mean-square one-step lift residual on the training snapshots.
    """

    state_matrix: FloatArray
    input_matrix: FloatArray
    output_matrix: FloatArray
    dictionary: KoopmanObservables
    fit_residual: float

    def __post_init__(self) -> None:
        """Validate, copy, and freeze the fitted predictor evidence."""
        state_matrix = _validate_matrix(self.state_matrix, name="state_matrix")
        input_matrix = _validate_matrix(self.input_matrix, name="input_matrix")
        output_matrix = _validate_matrix(self.output_matrix, name="output_matrix")
        if state_matrix.shape[0] != state_matrix.shape[1]:
            raise ValueError("state_matrix must be square")
        lift_dim = int(state_matrix.shape[0])
        if input_matrix.shape[0] != lift_dim:
            raise ValueError(f"input_matrix must have {lift_dim} rows")
        if output_matrix.shape[1] != lift_dim:
            raise ValueError(f"output_matrix must have {lift_dim} columns")

        try:
            dictionary_state_dim = self.dictionary.state_dim
            dictionary_lift = self.dictionary.lift
        except AttributeError as exc:
            raise TypeError("dictionary must implement KoopmanObservables") from exc
        if not callable(dictionary_lift):
            raise TypeError("dictionary must implement KoopmanObservables")
        state_dim = _validate_int_at_least(
            dictionary_state_dim, name="dictionary.state_dim", minimum=1
        )
        if output_matrix.shape[0] != state_dim:
            raise ValueError(
                f"output_matrix must have {state_dim} rows to match the dictionary"
            )
        try:
            probe = _validate_matrix(
                dictionary_lift(np.zeros((1, state_dim), dtype=np.float64)),
                name="dictionary lift output",
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "dictionary must produce a finite real lift matrix"
            ) from exc
        if probe.shape != (1, lift_dim):
            raise ValueError(
                "dictionary lift output must have shape "
                f"(1, {lift_dim}), got {probe.shape}"
            )

        residual = _validate_non_negative_real(self.fit_residual, name="fit_residual")
        for matrix in (state_matrix, input_matrix, output_matrix):
            matrix.setflags(write=False)
        object.__setattr__(self, "state_matrix", state_matrix)
        object.__setattr__(self, "input_matrix", input_matrix)
        object.__setattr__(self, "output_matrix", output_matrix)
        object.__setattr__(self, "fit_residual", residual)

    @property
    def lift_dim(self) -> int:
        """The lifted-state dimension ``N``."""
        return int(self.state_matrix.shape[0])

    @property
    def input_dim(self) -> int:
        """The control dimension ``m``."""
        return int(self.input_matrix.shape[1])

    @property
    def state_dim(self) -> int:
        """The original state dimension ``n``."""
        return int(self.output_matrix.shape[0])

    def lift(self, state: FloatArray) -> FloatArray:
        """Lift a single state ``(n,)`` to its observable ``z = ψ(x)`` ``(N,)``.

        Parameters
        ----------
        state : numpy.ndarray
            The state vector of shape ``(n,)``.

        Returns
        -------
        numpy.ndarray
            The lifted observable ``z = ψ(x)`` of shape ``(N,)``.

        Raises
        ------
        ValueError
            If ``state`` is not a finite vector of length ``state_dim``.
        """
        vector = _validate_vector(state, name="state")
        if vector.shape[0] != self.state_dim:
            raise ValueError(
                f"state must have {self.state_dim} entries, got {vector.shape[0]}"
            )
        return cast("FloatArray", self.dictionary.lift(vector[None, :])[0])

    def predict(
        self, initial_state: FloatArray, input_sequence: FloatArray
    ) -> FloatArray:
        """Roll the linear predictor forward over an input sequence.

        Parameters
        ----------
        initial_state : numpy.ndarray
            The initial state ``x_0`` of shape ``(n,)``.
        input_sequence : numpy.ndarray
            The control sequence of shape ``(T, m)``.

        Returns
        -------
        numpy.ndarray
            Predicted states ``x̂_0 … x̂_T`` of shape ``(T + 1, n)``; the first
            row is the reconstruction ``C ψ(x_0)``. An empty input sequence
            ``(0, m)`` yields the single-row reconstruction.

        Raises
        ------
        ValueError
            If ``input_sequence`` is not a finite ``(T, m)`` array.
        """
        raw = np.asarray(input_sequence)
        if raw.ndim == 2 and raw.shape == (0, self.input_dim):
            reconstruction = self.output_matrix @ self.lift(initial_state)
            return np.ascontiguousarray(reconstruction[None, :], dtype=np.float64)
        inputs = _validate_matrix(input_sequence, name="input_sequence")
        if inputs.shape[1] != self.input_dim:
            raise ValueError(
                f"input_sequence must have {self.input_dim} columns, "
                f"got {inputs.shape[1]}"
            )
        z = self.lift(initial_state)
        horizon = inputs.shape[0]
        states = np.empty((horizon + 1, self.state_dim), dtype=np.float64)
        states[0] = self.output_matrix @ z
        for step in range(horizon):
            z = self.state_matrix @ z + self.input_matrix @ inputs[step]
            states[step + 1] = self.output_matrix @ z
        return states


def fit_koopman_predictor(
    states: FloatArray,
    next_states: FloatArray,
    inputs: FloatArray,
    *,
    dictionary: KoopmanObservables,
    regularisation: float = 1.0e-8,
) -> KoopmanPredictor:
    """Fit an EDMD-with-control linear predictor from snapshot triples.

    Parameters
    ----------
    states : numpy.ndarray
        Snapshot states ``x_i`` of shape ``(K, n)``.
    next_states : numpy.ndarray
        Successor states ``y_i = f(x_i, u_i)`` of shape ``(K, n)``.
    inputs : numpy.ndarray
        Applied controls ``u_i`` of shape ``(K, m)``.
    dictionary : KoopmanDictionary
        The observable dictionary defining the lift ``ψ``.
    regularisation : float
        Tikhonov ridge ``ρ ≥ 0`` added to the normal-equation Gram matrices for
        a well-posed solve.

    Returns
    -------
    KoopmanPredictor
        The fitted predictor with matrices ``(A, B, C)`` and the RMS one-step
        lift residual.

    Raises
    ------
    ValueError
        If the snapshot shapes are inconsistent or the dictionary state
        dimension does not match the data.
    """
    state_matrix = _validate_matrix(states, name="states")
    next_matrix = _validate_matrix(next_states, name="next_states")
    input_matrix = _validate_matrix(inputs, name="inputs")
    regulariser = _validate_non_negative_real(regularisation, name="regularisation")
    if state_matrix.shape != next_matrix.shape:
        raise ValueError(
            f"states {state_matrix.shape} and next_states {next_matrix.shape} "
            "must have the same shape"
        )
    if input_matrix.shape[0] != state_matrix.shape[0]:
        raise ValueError(
            f"inputs must have {state_matrix.shape[0]} rows, "
            f"got {input_matrix.shape[0]}"
        )
    if state_matrix.shape[1] != dictionary.state_dim:
        raise ValueError(
            f"states must have {dictionary.state_dim} columns to match the "
            f"dictionary, got {state_matrix.shape[1]}"
        )

    x_lift = dictionary.lift(state_matrix)
    y_lift = dictionary.lift(next_matrix)
    a, b, c = _edmd_solve(x_lift, input_matrix, y_lift, state_matrix, regulariser)
    predicted_lift = x_lift @ a.T + input_matrix @ b.T
    residual = float(
        np.sqrt(np.mean((predicted_lift - y_lift) ** 2)) if y_lift.size else 0.0
    )
    return KoopmanPredictor(
        state_matrix=a,
        input_matrix=b,
        output_matrix=c,
        dictionary=dictionary,
        fit_residual=residual,
    )
