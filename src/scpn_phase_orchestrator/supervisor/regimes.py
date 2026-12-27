# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Regime classifier

"""Regime classification with hysteresis, cooldown, and optional event emission.

``RegimeManager`` classifies reduced UPDE and boundary state into nominal,
degraded, critical, or recovery regimes, then applies cooldown and hysteresis
rules before committing transitions. Transition history is bounded and optional
events are posted through an injected in-process bus. The manager emits regime
state only; policy modules decide any control proposals.
"""

from __future__ import annotations

from collections import deque
from enum import Enum
from math import isfinite
from numbers import Integral, Real

from scpn_phase_orchestrator.monitor.boundaries import BoundaryState
from scpn_phase_orchestrator.supervisor.events import EventBus, RegimeEvent
from scpn_phase_orchestrator.upde.metrics import UPDEState

__all__ = ["Regime", "RegimeManager"]

_R_CRITICAL = 0.3  # Acebrón et al. 2005 §2.3 — incoherence boundary
_R_DEGRADED = 0.6  # Acebrón et al. 2005 §2.3 — partial sync threshold


def _validate_nonnegative_float(value: object, *, name: str) -> float:
    """Return ``value`` as a non-negative finite float, else raise."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite non-negative real, got {value!r}")
    out = float(value)
    if not isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be a finite non-negative real, got {value!r}")
    return out


def _validate_nonnegative_int(value: object, *, name: str) -> int:
    """Return ``value`` as a non-negative integer, else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _validate_regime(value: object, *, name: str = "regime") -> Regime:
    """Return the validated regime label, else raise ``ValueError``."""
    if not isinstance(value, Regime):
        raise ValueError(f"{name} must be a Regime value, got {value!r}")
    return value


class Regime(Enum):
    """Operational regime of the SCPN supervisor."""

    NOMINAL = "nominal"
    DEGRADED = "degraded"
    CRITICAL = "critical"
    RECOVERY = "recovery"


class RegimeManager:
    """Classify system state into regimes with hysteresis and cooldown."""

    def __init__(
        self,
        hysteresis: float = 0.05,
        cooldown_steps: int = 10,
        event_bus: EventBus | None = None,
        hysteresis_hold_steps: int = 0,
    ) -> None:
        self._hysteresis = _validate_nonnegative_float(
            hysteresis,
            name="hysteresis",
        )
        self._cooldown_steps = _validate_nonnegative_int(
            cooldown_steps,
            name="cooldown_steps",
        )
        if event_bus is not None and not isinstance(event_bus, EventBus):
            raise ValueError(f"event_bus must be an EventBus, got {event_bus!r}")
        self._current = Regime.NOMINAL
        self._step_counter = 0
        self._last_transition_step = -self._cooldown_steps
        self._event_bus = event_bus
        self._hysteresis_hold_steps = _validate_nonnegative_int(
            hysteresis_hold_steps,
            name="hysteresis_hold_steps",
        )
        self._downward_streak = 0
        self._held_proposal: Regime | None = None
        self.transition_history: deque[tuple[int, Regime, Regime]] = deque(maxlen=100)

    @property
    def current_regime(self) -> Regime:
        """The regime established after the most recent transition.

        Returns
        -------
        Regime
            The regime established after the most recent transition.
        """
        return self._current

    def evaluate(self, upde_state: UPDEState, boundary_state: BoundaryState) -> Regime:
        """Propose a regime based on current R values and boundary state.

        Parameters
        ----------
        upde_state : UPDEState
            The current UPDE state.
        boundary_state : BoundaryState
            The current boundary-observer state.

        Returns
        -------
        Regime
            The regime proposed for the current state. A non-finite mean ``R``
            proposes ``CRITICAL``.
        """
        if boundary_state.hard_violations:
            return Regime.CRITICAL

        avg_r = self._mean_r(upde_state)

        # A non-finite coherence reading means the state diverged or the monitor
        # failed; it is never evidence of synchrony. Every comparison below is
        # false for NaN, which would fall through to NOMINAL. The Rust kernel's
        # ``classify_regime_from_summary`` returns Critical here as well.
        if not isfinite(avg_r):
            return Regime.CRITICAL

        if avg_r < _R_CRITICAL:
            return Regime.CRITICAL

        is_recovering = self._current in (Regime.CRITICAL, Regime.RECOVERY)

        if avg_r < _R_DEGRADED:
            if is_recovering:
                return Regime.RECOVERY
            return Regime.DEGRADED

        if self._current == Regime.DEGRADED and avg_r < _R_DEGRADED + self._hysteresis:
            return Regime.DEGRADED
        if is_recovering and avg_r < _R_DEGRADED + self._hysteresis:
            return Regime.RECOVERY

        if self._current == Regime.CRITICAL:
            return Regime.RECOVERY

        return Regime.NOMINAL

    def transition(self, proposed: Regime) -> Regime:
        """Apply cooldown/hysteresis logic and commit the regime transition.

        Parameters
        ----------
        proposed : Regime
            The proposed regime to transition into.

        Returns
        -------
        Regime
            The committed regime after cooldown/hysteresis. ``NOMINAL``
            proposed in ``CRITICAL`` commits ``RECOVERY``.
        """
        proposed = _validate_regime(proposed)
        self._step_counter += 1

        if proposed == self._current:
            self._release_hold()
            return self._current

        # Soft downward transitions (non-critical) require the same proposal in
        # N consecutive steps
        is_downward = self._regime_rank(proposed) > self._regime_rank(self._current)
        if (
            is_downward
            and proposed != Regime.CRITICAL
            and self._hysteresis_hold_steps > 0
        ):
            if proposed != self._held_proposal:
                self._release_hold()
            self._held_proposal = proposed
            self._downward_streak += 1
            if self._downward_streak < self._hysteresis_hold_steps:
                return self._current
        else:
            self._release_hold()

        in_cooldown = (
            self._step_counter - self._last_transition_step
        ) < self._cooldown_steps
        if in_cooldown and proposed != Regime.CRITICAL:
            return self._current

        return self._commit(proposed)

    def force_transition(self, regime: Regime) -> Regime:
        """Bypass cooldown and hysteresis hold.

        Parameters
        ----------
        regime : Regime
            The regime to enter at once.

        Returns
        -------
        Regime
            The regime after the forced transition. ``NOMINAL`` forced in
            ``CRITICAL`` enters ``RECOVERY``; a second call leaves it.
        """
        regime = _validate_regime(regime)
        self._step_counter += 1
        if regime == self._current:
            self._release_hold()
            return regime
        return self._commit(regime)

    def _release_hold(self) -> None:
        """Forget the downward proposal that was being held."""
        self._held_proposal = None
        self._downward_streak = 0

    def _commit(self, regime: Regime) -> Regime:
        """Enter a regime and record it; ``CRITICAL`` is left through ``RECOVERY``.

        ``evaluate`` never proposes ``NOMINAL`` in ``CRITICAL``. A Petri net or
        an operator can, and the interlocks must not end at once for them either.
        """
        prev = self._current
        if prev == Regime.CRITICAL and regime == Regime.NOMINAL:
            regime = Regime.RECOVERY
        self._last_transition_step = self._step_counter
        self._current = regime
        self._release_hold()
        self.transition_history.append((self._step_counter, prev, regime))
        self._emit_transition(prev, regime)
        return regime

    def _emit_transition(self, prev: Regime, new: Regime) -> None:
        """Emit a regime-transition event through the optional sink."""
        if self._event_bus is None:
            return
        self._event_bus.post(
            RegimeEvent(
                kind="regime_transition",
                step=self._step_counter,
                detail=f"{prev.value}->{new.value}",
            )
        )

    @staticmethod
    def _regime_rank(regime: Regime) -> int:
        """Return the ordinal rank of a regime for hysteresis comparison."""
        return {
            Regime.NOMINAL: 0,
            Regime.DEGRADED: 1,
            Regime.RECOVERY: 2,
            Regime.CRITICAL: 3,
        }[regime]

    def _mean_r(self, upde_state: UPDEState) -> float:
        """Return the mean order parameter (R) over the window."""
        if not upde_state.layers:
            return 0.0
        return sum(s.R for s in upde_state.layers) / len(upde_state.layers)
