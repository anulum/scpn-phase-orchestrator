# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Imprint update rules

"""Validated imprint accumulation and modulation rules.

`ImprintModel` decays existing memory, accumulates non-negative exposure, clips
to a configured saturation ceiling, and applies the resulting vector to `K`,
`alpha`, or `mu` surfaces. All public methods reject boolean, non-numeric,
non-finite, negative-state, or shape-mismatched inputs before returning arrays
for downstream dynamics.
"""

from __future__ import annotations

from collections.abc import Iterable
from numbers import Real
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator._array_types import require_real_values
from scpn_phase_orchestrator.imprint.state import ImprintState

__all__ = ["IMPRINT_TARGETS", "ImprintModel"]

FloatArray: TypeAlias = NDArray[np.float64]

#: The channels an imprint can modulate, by the names a binding spec uses.
IMPRINT_TARGETS = ("K", "alpha", "mu")


def _contains_boolean_alias(value: object) -> bool:
    """Return whether ``value`` carries a Python or NumPy boolean alias.

    Plain ``bool_`` arrays are caught by a dtype check, but boolean scalars
    nested inside ``object``-dtype arrays or mixed Python sequences coerce
    silently to ``1.0``/``0.0`` under ``astype``; this recursive probe rejects
    them so imprint validation honours its documented no-boolean contract.
    """
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.bool_):
            return True
        if value.dtype == object:
            return any(_contains_boolean_alias(item) for item in value.flat)
        return False
    if isinstance(value, (str, bytes)):
        return False
    if isinstance(value, Iterable):
        return any(_contains_boolean_alias(item) for item in value)
    return False


def _finite_real(value: float, name: str) -> float:
    """Return ``value`` as a finite real float, else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    scalar = float(value)
    if not np.isfinite(scalar):
        raise ValueError(f"{name} must be finite")
    return scalar


def _finite_vector(
    value: FloatArray,
    name: str,
    *,
    length: int | None = None,
    non_negative: bool = False,
) -> FloatArray:
    """Return ``value`` as a validated finite vector, else raise."""
    if _contains_boolean_alias(value):
        raise ValueError(f"{name} must not contain boolean values")
    raw = np.asarray(value)
    try:
        require_real_values(value, name=name, allow_object=True)
        array = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional vector")
    if length is not None and array.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},)")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    if non_negative and np.any(array < 0.0):
        raise ValueError(f"{name} must contain only non-negative values")
    return array


def _finite_square_matrix(value: FloatArray, name: str, *, size: int) -> FloatArray:
    """Return ``value`` as a validated finite square matrix, else raise."""
    if _contains_boolean_alias(value):
        raise ValueError(f"{name} must not contain boolean values")
    raw = np.asarray(value)
    try:
        require_real_values(value, name=name, allow_object=True)
        array = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if array.shape != (size, size):
        raise ValueError(f"{name} must have shape ({size}, {size})")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _validated_state(state: ImprintState) -> tuple[FloatArray, float]:
    """Return the validated imprint state, else raise."""
    if not isinstance(state, ImprintState):
        raise ValueError("imprint state must be an ImprintState")
    m_k = _finite_vector(state.m_k, "m_k", non_negative=True)
    last_update = _finite_real(state.last_update, "last_update")
    if last_update < 0.0:
        raise ValueError("last_update must be non-negative")
    if not isinstance(state.attribution, dict):
        raise ValueError("imprint attribution must be a dictionary")
    for key, value in state.attribution.items():
        if not isinstance(key, str):
            raise ValueError("imprint attribution keys must be strings")
        _finite_real(value, f"imprint attribution[{key!r}]")
    return m_k, last_update


class ImprintModel:
    """Exponential exposure accumulation with decay and saturation.

    m_k(t+dt) = m_k(t) * exp(-decay_rate * dt) + exposure * dt,
    clipped to [0, saturation].

    Modulates: K (phase coupling), alpha (lag), mu (bifurcation).
    Does NOT modulate knm_r (amplitude coupling strength) — amplitude
    coupling topology is fixed by the binding spec, not learned.

    Parameters
    ----------
    decay_rate : float
        Exponential forgetting rate in 1/s, finite and non-negative.
    saturation : float
        The largest imprint, finite and positive.
    modulates : Iterable[str]
        The channels this imprint acts on, out of :data:`IMPRINT_TARGETS`. The
        method of any other channel returns its input unchanged. The imprint
        itself is accumulated in every case.

    Raises
    ------
    ValueError
        If a parameter is out of range or a channel is unknown.
    """

    def __init__(
        self,
        decay_rate: float,
        saturation: float,
        modulates: Iterable[str] = IMPRINT_TARGETS,
    ):
        decay_rate = _finite_real(decay_rate, "decay_rate")
        saturation = _finite_real(saturation, "saturation")
        if decay_rate < 0.0:
            raise ValueError(f"decay_rate must be non-negative, got {decay_rate}")
        if saturation <= 0.0:
            raise ValueError(f"saturation must be positive, got {saturation}")
        channels = [modulates] if isinstance(modulates, str) else list(modulates)
        if any(channel not in IMPRINT_TARGETS for channel in channels):
            raise ValueError(f"modulates may only name {', '.join(IMPRINT_TARGETS)}")
        self._decay_rate = decay_rate
        self._saturation = saturation
        self._modulates = frozenset(channels)

    def update(
        self, state: ImprintState, exposure: FloatArray, dt: float
    ) -> ImprintState:
        """Decay existing imprint, add new exposure, clip to saturation.

        Parameters
        ----------
        state : ImprintState
            The state mapping.
        exposure : FloatArray
            Driver exposure value.
        dt : float
            Integration step size.

        Returns
        -------
        ImprintState
            Decay existing imprint, add new exposure, clip to saturation.

        Raises
        ------
        ValueError
            If the inputs are invalid or inconsistent.
        """
        m_k, last_update = _validated_state(state)
        dt = _finite_real(dt, "dt")
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        exposure = _finite_vector(
            exposure, "exposure", length=m_k.shape[0], non_negative=True
        )
        decayed = m_k * np.exp(-self._decay_rate * dt)
        m_new = np.clip(decayed + exposure * dt, 0.0, self._saturation)
        return ImprintState(
            m_k=m_new,
            last_update=last_update + dt,
            attribution=state.attribution.copy(),
        )

    def modulate_coupling(self, knm: FloatArray, imprint: ImprintState) -> FloatArray:
        """Scale Knm rows by (1 + m_k) if this imprint modulates ``K``.

        Parameters
        ----------
        knm : FloatArray
            Coupling matrix ``K_nm``, shape ``(N, N)``.
        imprint : ImprintState
            The imprint state.

        Returns
        -------
        FloatArray
            The scaled matrix, or an equal copy without the channel ``K``.
        """
        m_k, _ = _validated_state(imprint)
        knm = _finite_square_matrix(knm, "knm", size=m_k.shape[0])
        if "K" not in self._modulates:
            return knm
        result: FloatArray = knm * (1.0 + m_k)[:, np.newaxis]
        return result

    def modulate_lag(self, alpha: FloatArray, imprint: ImprintState) -> FloatArray:
        """Shift phase lags by ``m_i - m_j`` if this imprint modulates ``alpha``.

        Parameters
        ----------
        alpha : FloatArray
            Phase-lag matrix ``alpha``, shape ``(N, N)``.
        imprint : ImprintState
            The imprint state.

        Returns
        -------
        FloatArray
            The shifted lags, or an equal copy without the channel ``alpha``.
        """
        m_k, _ = _validated_state(imprint)
        alpha = _finite_square_matrix(alpha, "alpha", size=m_k.shape[0])
        if "alpha" not in self._modulates:
            return alpha
        offset = m_k[:, np.newaxis] - m_k[np.newaxis, :]
        result: FloatArray = alpha + offset
        return result

    def modulate_mu(self, mu: FloatArray, imprint: ImprintState) -> FloatArray:
        """Scale μ_k by (1 + m_k) if this imprint modulates ``mu``.

        Parameters
        ----------
        mu : FloatArray
            Bifurcation parameter ``μ``, shape ``(N,)``.
        imprint : ImprintState
            The imprint state.

        Returns
        -------
        FloatArray
            The scaled parameter, or an equal copy without the channel ``mu``.
        """
        m_k, _ = _validated_state(imprint)
        mu = _finite_vector(mu, "mu", length=m_k.shape[0])
        if "mu" not in self._modulates:
            return mu
        result: FloatArray = mu * (1.0 + m_k)
        return result
