# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Plasma-control bridge adapter

"""Plasma-control bridge for telemetry import, coupling expansion, and review.

The bridge converts plasma-layer coupling matrices, phase snapshots, natural
frequencies, Lyapunov verdicts, and proposed control action dictionaries into
SPO-compatible data structures under strict finite-shape validation. It also
checks local plasma invariants for review. The adapter performs no live plasma
actuation and does not require ``scpn-control`` to be installed.

``import_layer_coupling`` carries scpn-control's layer mean-field model over to
an oscillator matrix with the same phase velocities, so the UPDE engine can run
a ``KnmSpec`` without scpn-control.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator._array_types import require_real_values
from scpn_phase_orchestrator.coupling.knm import CouplingState
from scpn_phase_orchestrator.upde._phase_wrap import wrap_phase
from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState

__all__ = ["LayerCouplingImport", "PlasmaControlBridge"]

TWO_PI = 2.0 * np.pi

# Physics thresholds (fallback when scpn-control is unavailable)
Q_MIN_STABLE = 1.0  # Kruskal-Shafranov limit
BETA_N_LIMIT = 2.8  # Troyon no-wall limit
GREENWALD_LIMIT = 1.2  # Greenwald density fraction
_PLASMA_LAYER_COUNT = 8
# The score of scpn-control is 0.5 where the deviation neither grows nor decays.
# The margin covers its rounding and stands for a growth of 4e-10 per second.
_STEADY_SCORE = 0.5 - 1e-9
FloatArray: TypeAlias = NDArray[np.float64]


def _validate_positive_int(value: object, *, name: str) -> int:
    """Return ``value`` as a positive integer, else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _finite_array(value: object, *, name: str) -> FloatArray:
    """Return ``value`` as a validated finite array, else raise."""
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if raw.dtype.kind == "b":
        raise ValueError(f"{name} must be numeric, not boolean")
    try:
        require_real_values(value, name=name, allow_object=True)
        array = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite values")
    return array


def _finite_real(value: object, *, name: str) -> float:
    """Return ``value`` as a finite real float, else raise ``ValueError``."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite real value")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{name} must be a finite real value")
    return result


def _finite_positive_real(value: object, *, name: str) -> float:
    """Return ``value`` as a strictly positive finite real, else raise."""
    result = _finite_real(value, name=name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _finite_non_negative_real(value: object, *, name: str) -> float:
    """Return ``value`` as a non-negative finite real, else raise."""
    result = _finite_real(value, name=name)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _unit_interval(value: object, *, name: str) -> float:
    """Return ``value`` as a float in [0, 1], else raise ``ValueError``."""
    result = _finite_real(value, name=name)
    if result < 0.0 or result > 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    return result


def _label(value: object, *, name: str) -> str:
    """Return ``value`` as a validated non-empty label, else raise."""
    if not isinstance(value, str) or not value or any(ord(ch) < 32 for ch in value):
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _validate_layer_sizes(value: object, *, n_phases: int, n_layers: int) -> list[int]:
    """Return the validated per-layer sizes, else raise."""
    if not isinstance(value, list) or len(value) != n_layers:
        raise ValueError("layer_sizes must contain one size per configured layer")
    sizes = [_validate_positive_or_zero_int(size, name="layer_sizes") for size in value]
    if sum(sizes) != n_phases:
        raise ValueError("layer_sizes must sum to phase count")
    return sizes


def _validate_positive_or_zero_int(value: object, *, name: str) -> int:
    """Return ``value`` as a non-negative integer, else raise."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must contain non-negative integers")
    return int(value)


def _oscillators_per_layer(value: object, *, n_layers: int) -> list[int]:
    """Return one positive oscillator count per layer, else raise."""
    if isinstance(value, Integral):
        return [_validate_positive_int(value, name="n_osc_per_layer")] * n_layers
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != n_layers
    ):
        raise ValueError(
            "n_osc_per_layer must be a positive integer or a sequence with one "
            f"size for each of the {n_layers} layers"
        )
    return [_validate_positive_int(size, name="n_osc_per_layer") for size in value]


def _uniform_driver_gain(value: object, *, n_layers: int) -> float:
    """Return the one driver gain shared by every layer, else raise."""
    zeta = _finite_array(value, name="zeta")
    if zeta.shape not in {(), (n_layers,)}:
        raise ValueError(f"zeta must be a scalar or have shape ({n_layers},)")
    gains = np.unique(zeta)
    if gains.size != 1:
        raise ValueError("zeta must be uniform: the engine drives every layer alike")
    return _finite_non_negative_real(float(gains[0]), name="zeta")


@dataclass(frozen=True, eq=False)
class LayerCouplingImport:
    """A layer mean-field model expressed for the UPDE engine.

    Two imports compare equal only when they are the same object; compare their
    arrays to compare models.

    Attributes
    ----------
    coupling : CouplingState
        Oscillator coupling and phase lags, both with a zero diagonal.
    omega : FloatArray
        Natural frequencies to pass to the engine, in oscillator order. They
        already contain ``omega_offset``.
    omega_offset : FloatArray
        The constant drift each oscillator receives from its own term in the
        layer mean field, ``omega`` minus the caller's frequencies.
    zeta : float
        Uniform global-driver gain to pass to the engine.
    """

    coupling: CouplingState
    omega: FloatArray
    omega_offset: FloatArray
    zeta: float


class PlasmaControlBridge:
    """Adapter between scpn-control plasma telemetry and phase-orchestrator types.

    All methods work without scpn-control installed (pure numpy + dict).
    """

    _n_layers: int

    def __init__(self, n_layers: int = 8):
        n_layers = _validate_positive_int(n_layers, name="n_layers")
        if n_layers > _PLASMA_LAYER_COUNT:
            raise ValueError(
                f"n_layers must be <= {_PLASMA_LAYER_COUNT}, got {n_layers!r}"
            )
        self._n_layers = n_layers

    def import_knm_spec(self, knm_spec_or_dict: object) -> CouplingState:
        """Expand an (L, L) layer-coupling matrix to (N, N) via Kronecker replication.

        Accepts a dict with 'matrix' key (list of lists or ndarray) and optional
        'n_osc_per_layer' (int, default 2), or a raw ndarray of shape (L, L).

        Parameters
        ----------
        knm_spec_or_dict : object
            A layer-coupling matrix as an object or dict.

        Returns
        -------
        CouplingState
            The expanded ``(N, N)`` coupling state.

        Raises
        ------
        ValueError
            If the coupling spec is malformed.
        """
        if isinstance(knm_spec_or_dict, dict):
            layer_knm = _finite_array(knm_spec_or_dict["matrix"], name="Layer Knm")
            n_per = _validate_positive_int(
                knm_spec_or_dict.get("n_osc_per_layer", 2),
                name="n_osc_per_layer",
            )
        else:
            layer_knm = _finite_array(knm_spec_or_dict, name="Layer Knm")
            n_per = 2

        if layer_knm.ndim != 2 or layer_knm.shape[0] != layer_knm.shape[1]:
            raise ValueError(f"Layer Knm must be square, got shape {layer_knm.shape}")
        if layer_knm.shape != (self._n_layers, self._n_layers):
            raise ValueError(
                f"Layer Knm shape {layer_knm.shape} must match "
                f"n_layers={self._n_layers}"
            )
        if not np.allclose(np.diag(layer_knm), 0.0, rtol=0.0, atol=1e-12):
            raise ValueError("Layer Knm self-coupling diagonal must be zero")

        # Kronecker expansion: each layer block shares the inter-layer coupling
        n_total = layer_knm.shape[0] * n_per
        knm = np.kron(layer_knm, np.ones((n_per, n_per), dtype=np.float64)).astype(
            np.float64
        )
        np.fill_diagonal(knm, 0.0)

        return CouplingState(
            knm=knm,
            alpha=np.zeros((n_total, n_total), dtype=np.float64),
            active_template="plasma_import",
        )

    @staticmethod
    def import_layer_coupling(
        layer_coupling: object,
        *,
        n_osc_per_layer: int | Sequence[int] | NDArray[np.integer[Any]],
        omega: object,
        alpha: object | None = None,
        gain: float = 1.0,
        zeta: object | None = None,
    ) -> LayerCouplingImport:
        """Express scpn-control's layer mean-field model for the UPDE engine.

        scpn-control couples layers through their order parameters
        ``R_n exp(i psi_n)``. Oscillator ``i`` of layer ``m`` moves with
        ``omega_i + gain * sum_n K[n, m] R_n sin(psi_n - theta_i - alpha[n, m])
        + zeta sin(Psi - theta_i)``, where ``K[n, m]`` couples source layer
        ``n`` to target layer ``m`` and ``K[m, m]`` synchronises the layer
        itself. An order parameter is the mean over the ``N_n`` oscillators of
        its layer, so the same velocity is a sum over oscillators ``j`` with
        ``knm[i, j] = gain * K[n, m] / N_n`` and lag ``alpha[n, m]``.

        The term ``j = i`` is the constant
        ``-gain * K[m, m] * sin(alpha[m, m]) / N_m``. The engine requires a zero
        coupling diagonal, so that constant is added to the natural frequency
        instead.

        Two scpn-control options have no equivalent here. Phase-amplitude gating
        (``pac_gamma``) makes the coupling depend on the running order
        parameters, so the result matches a step with ``pac_gamma = 0`` only.
        Different driver gains per layer are refused, because the engine has one
        gain. The driver phase ``Psi`` is the engine's ``psi`` argument. With
        scpn-control's ``psi_mode="global_mean_field"`` it changes at every
        step: compute ``Psi = angle(sum_n R_n exp(i psi_n))`` again from the
        current phases before each engine step.

        Parameters
        ----------
        layer_coupling : object
            Non-negative ``(L, L)`` matrix indexed ``[source, target]``. The
            layer count is taken from it and is not limited by ``n_layers``.
        n_osc_per_layer : int, sequence of int or integer array
            Oscillators in every layer, or one positive size per layer.
        omega : object
            Natural frequencies of all oscillators, layer after layer.
        alpha : object, optional
            ``(L, L)`` phase lags in radians indexed as ``layer_coupling``;
            zero when omitted.
        gain : float
            Factor on every coupling term, scpn-control's ``actuation_gain``; it
            may be negative.
        zeta : object, optional
            Global-driver gain, a scalar or one equal value per layer; zero when
            omitted.

        Returns
        -------
        LayerCouplingImport
            The oscillator coupling, adjusted frequencies and driver gain.

        Raises
        ------
        ValueError
            If a shape, size or value is invalid, the layers have different
            driver gains, or the scaled coupling or an adjusted frequency is
            not finite.
        """
        matrix = _finite_array(layer_coupling, name="layer coupling")
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
            raise ValueError(
                f"layer coupling must be a non-empty square matrix, got {matrix.shape}"
            )
        if np.any(matrix < 0.0):
            raise ValueError("layer coupling must be non-negative")
        n_layers = matrix.shape[0]
        sizes = _oscillators_per_layer(n_osc_per_layer, n_layers=n_layers)
        lags = np.zeros_like(matrix)
        if alpha is not None:
            lags = _finite_array(alpha, name="alpha")
            if lags.shape != matrix.shape:
                raise ValueError(f"alpha shape {lags.shape} must be {matrix.shape}")
        frequencies = _finite_array(omega, name="omega")
        if frequencies.shape != (sum(sizes),):
            raise ValueError(
                f"omega shape {frequencies.shape} must be ({sum(sizes)},), one "
                "frequency per oscillator"
            )
        driver_gain = (
            0.0 if zeta is None else _uniform_driver_gain(zeta, n_layers=n_layers)
        )

        with np.errstate(over="ignore"):
            per_source = _finite_real(gain, name="gain") * matrix.T / np.array(sizes)
        if not np.all(np.isfinite(per_source)):
            raise ValueError("gain times layer coupling must be finite")
        layer = np.repeat(np.arange(n_layers), sizes)
        block = np.ix_(layer, layer)
        knm = per_source[block]
        phase_lags = lags.T[block]
        offset = -np.diag(knm) * np.sin(np.diag(phase_lags))
        with np.errstate(over="ignore"):
            adjusted = frequencies + offset
        if not np.all(np.isfinite(adjusted)):
            raise ValueError("omega plus the own coupling term must be finite")
        np.fill_diagonal(knm, 0.0)
        np.fill_diagonal(phase_lags, 0.0)

        return LayerCouplingImport(
            coupling=CouplingState(
                knm=knm,
                alpha=phase_lags,
                active_template="plasma_layer_mean_field",
            ),
            omega=adjusted,
            omega_offset=offset,
            zeta=driver_gain,
        )

    def import_plasma_omega(self, n_osc_per_layer: int = 1) -> FloatArray:
        """Generate natural frequencies spanning plasma timescales.

        Returns frequencies ordered: micro_turbulence(fast) → plasma_wall(slow).

        Parameters
        ----------
        n_osc_per_layer : int
            Number of oscillators per layer.

        Returns
        -------
        FloatArray
            The natural frequencies spanning plasma timescales.
        """
        n_osc_per_layer = _validate_positive_int(
            n_osc_per_layer,
            name="n_osc_per_layer",
        )
        # 8 characteristic plasma timescales (normalised, rad/s)
        layer_omegas = np.array(
            [
                10.0,  # micro_turbulence
                8.0,  # zonal_flow
                3.0,  # mhd_tearing
                5.0,  # sawtooth_elm
                0.5,  # transport_barrier
                0.3,  # current_profile
                0.1,  # global_equilibrium
                1.0,  # plasma_wall
            ],
            dtype=np.float64,
        )[: self._n_layers]

        if n_osc_per_layer == 1:
            return layer_omegas
        return np.repeat(layer_omegas, n_osc_per_layer)

    def import_snapshot(self, tick_result: dict[str, Any]) -> UPDEState:
        """Convert the phases of one plasma tick to UPDEState.

        The snapshot that scpn-control's ``RealtimeMonitor.tick`` returns holds
        no phases. They are in ``theta_layers`` of the monitor.

        Parameters
        ----------
        tick_result : dict[str, Any]
            ``phases`` is a 1-D array, layer after layer. ``layer_sizes`` may be
            absent when every layer has the same size. ``stability``, a number in
            ``[0, 1]`` such as the ``guard_score`` of the tick, is the mean order
            parameter of the layers when absent, and ``regime`` is ``"NOMINAL"``.

        Returns
        -------
        UPDEState
            The UPDE state for the tick result. The alignment of two layers is
            defined over time, which one tick does not have, so its entries
            beside the diagonal are 0.

        Raises
        ------
        ValueError
            If the tick result is malformed.
        """
        if not isinstance(tick_result, dict):
            raise ValueError("tick_result must be a dict")
        if "phases" not in tick_result:
            raise ValueError(
                "tick_result has no phases; for a scpn-control monitor join its "
                "theta_layers"
            )
        phases = _finite_array(tick_result["phases"], name="phases")
        if phases.ndim != 1:
            raise ValueError("phases must be a 1-D array")
        if phases.size == 0:
            raise ValueError("phases must not be empty")
        phases = phases % TWO_PI
        regime = _label(tick_result.get("regime", "NOMINAL"), name="regime")
        layer_sizes = tick_result.get("layer_sizes")

        if layer_sizes is None:
            n_per, left_over = divmod(len(phases), self._n_layers)
            if left_over:
                raise ValueError(
                    f"{len(phases)} phases do not divide into {self._n_layers} equal "
                    "layers; layer_sizes must give the size of each"
                )
            layer_sizes = [n_per] * self._n_layers
        else:
            layer_sizes = _validate_layer_sizes(
                layer_sizes,
                n_phases=len(phases),
                n_layers=self._n_layers,
            )

        layers: list[LayerState] = []
        offset = 0
        for size in layer_sizes:
            group = phases[offset : offset + size]
            offset += size
            if len(group) == 0:
                layers.append(LayerState(R=0.0, psi=0.0))
                continue
            z = np.exp(1j * group)
            order = z.mean()
            r_val = float(np.abs(order))
            psi_val = wrap_phase(float(np.angle(order)))
            layers.append(LayerState(R=r_val, psi=psi_val))

        n_l = len(layers)
        cross = np.eye(n_l, dtype=np.float64)
        mean_r = min(float(np.mean([layer.R for layer in layers])), 1.0)
        stability = _unit_interval(
            tick_result.get("stability", mean_r), name="stability"
        )

        return UPDEState(
            layers=layers,
            cross_layer_alignment=cross,
            stability_proxy=stability,
            regime_id=regime,
        )

    def import_lyapunov_verdict(self, verdict_or_dict: object) -> dict[str, Any]:
        """Map a Lyapunov verdict to a boundary-compatible signal dict.

        Parameters
        ----------
        verdict_or_dict : object
            The ``LyapunovVerdict`` of scpn-control, or a dict with the same names
            such as the ``director_ai`` entry of a tick. ``score`` is in
            ``[0, 1]``; ``approved``, the decision of the guard, may be absent.

        Returns
        -------
        dict[str, Any]
            ``lyapunov_score`` and ``stable``. A state is stable when its score is
            at least 0.5, so that the deviation does not grow, and when the guard
            has not refused it.

        Raises
        ------
        ValueError
            If the score is absent or outside ``[0, 1]``, or if ``approved`` is not
            a boolean.
        """
        fields = {
            name: verdict_or_dict.get(name)
            if isinstance(verdict_or_dict, dict)
            else getattr(verdict_or_dict, name, None)
            for name in ("score", "approved")
        }
        score = _unit_interval(fields["score"], name="score")
        approved = fields["approved"]
        if approved is not None and not isinstance(approved, bool):
            raise ValueError("approved must be a boolean")
        return {
            "lyapunov_score": score,
            "stable": score >= _STEADY_SCORE and approved is not False,
        }

    def export_control_actions(self, actions: list[Any]) -> dict[str, Any]:
        """Package a list of control action dicts for scpn-control consumption.

        Parameters
        ----------
        actions : list[Any]
            Control action dicts to package.

        Returns
        -------
        dict[str, Any]
            The control actions packaged for scpn-control.

        Raises
        ------
        ValueError
            If an action dict is invalid.
        """
        if not isinstance(actions, list):
            raise ValueError("actions must be a list of dicts")
        exported: list[dict[str, object]] = []
        for action in actions:
            if not isinstance(action, dict):
                raise ValueError("actions must contain dict entries")
            knob = _label(action.get("knob", "K"), name="knob")
            scope = _label(action.get("scope", "global"), name="scope")
            value = _finite_real(action.get("value", 0.0), name="value")
            exported.append({"knob": knob, "scope": scope, "value": value})
        return {
            "actions": exported,
        }

    def check_physics_invariants(self, values: dict[str, Any]) -> list[dict[str, Any]]:
        """Check plasma physics invariants against local thresholds.

        Returns a list of violation dicts (empty if all invariants hold).

        Parameters
        ----------
        values : dict[str, Any]
            Plasma observable values keyed by name.

        Returns
        -------
        list[dict[str, Any]]
            The list of physics-invariant violations.

        Raises
        ------
        ValueError
            If the observable values are invalid.
        """
        if not isinstance(values, dict):
            raise ValueError("physics invariant values must be a dict")
        violations: list[dict[str, Any]] = []
        q_min = values.get("q_min")
        if q_min is not None:
            q_min = _finite_positive_real(q_min, name="physics invariant q_min")
        if q_min is not None and q_min < Q_MIN_STABLE:
            violations.append(
                {
                    "variable": "q_min",
                    "value": q_min,
                    "threshold": Q_MIN_STABLE,
                    "severity": "hard",
                    "message": f"q_min={q_min:.3f} < {Q_MIN_STABLE}",
                }
            )
        beta_n = values.get("beta_n")
        if beta_n is not None:
            beta_n = _finite_non_negative_real(
                beta_n,
                name="physics invariant beta_n",
            )
        if beta_n is not None and beta_n > BETA_N_LIMIT:
            violations.append(
                {
                    "variable": "beta_n",
                    "value": beta_n,
                    "threshold": BETA_N_LIMIT,
                    "severity": "hard",
                    "message": f"beta_n={beta_n:.3f} > {BETA_N_LIMIT} (Troyon no-wall)",
                }
            )
        greenwald = values.get("greenwald")
        if greenwald is not None:
            greenwald = _finite_non_negative_real(
                greenwald,
                name="physics invariant greenwald",
            )
        if greenwald is not None and greenwald > GREENWALD_LIMIT:
            violations.append(
                {
                    "variable": "greenwald",
                    "value": greenwald,
                    "threshold": GREENWALD_LIMIT,
                    "severity": "hard",
                    "message": f"greenwald={greenwald:.3f} > {GREENWALD_LIMIT}",
                }
            )
        return violations
