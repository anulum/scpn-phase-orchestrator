# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — the bounds of a binding on the actions of a run

"""The ``value_alignment`` bounds of a binding, applied to every action of a run.

A binding says there how large a step of a knob may be. An action outside a bound is
refused, whichever rule proposed it, and the refusal is recorded. The score of the
policy is recorded too and decides nothing: a small and careful step scores near
zero, so a minimum score would refuse nearly every action of a run. The fallback
actions of the policy are for a review and are not applied either.
"""

from __future__ import annotations

from collections.abc import Sequence

from scpn_phase_orchestrator.actuation.mapper import ControlAction
from scpn_phase_orchestrator.binding.types import BindingSpec
from scpn_phase_orchestrator.supervisor.alignment import (
    ValueAlignmentDecision,
    ValueAlignmentGuard,
    value_alignment_policy_from_binding_spec,
)
from scpn_phase_orchestrator.supervisor.policy_rules import PolicyRule

__all__ = ["ActionBounds", "refused_rules"]


class ActionBounds:
    """Refuse the actions of one run that lie outside the bounds of its binding.

    ``refusals`` holds the step and the decision of every refusal, ``refused`` counts
    the actions, and ``lowest_score`` is the lowest alignment score of the run, or
    ``None`` before the first action.

    Parameters
    ----------
    spec : BindingSpec
        The binding of the run. Without ``value_alignment`` every action passes.
    """

    def __init__(self, spec: BindingSpec) -> None:
        policy = value_alignment_policy_from_binding_spec(spec)
        self._guard = None if policy is None else ValueAlignmentGuard(policy)
        self.refusals: list[tuple[int, ValueAlignmentDecision]] = []
        self.lowest_score: float | None = None

    @property
    def refused(self) -> int:
        """Return how many actions were refused so far."""
        return sum(len(decision.blocked_actions) for _, decision in self.refusals)

    def admit(self, actions: Sequence[ControlAction], step: int) -> list[ControlAction]:
        """Return the actions within the bounds, in their order.

        Parameters
        ----------
        actions : Sequence[ControlAction]
            The actions with the values that would act.
        step : int
            The step of the run, for the record of a refusal.

        Returns
        -------
        list[ControlAction]
            The actions that may act.
        """
        if self._guard is None or not actions:
            return list(actions)
        decision = self._guard.evaluate(tuple(actions))
        lowest = self.lowest_score
        score = decision.alignment_score
        self.lowest_score = score if lowest is None else min(lowest, score)
        if decision.blocked_actions:
            self.refusals.append((step, decision))
        return list(decision.approved_actions)


def refused_rules(spec: BindingSpec, rules: Sequence[PolicyRule]) -> list[str]:
    """Return which policy rules ask for something that the bounds always refuse.

    Parameters
    ----------
    spec : BindingSpec
        The binding with the bounds.
    rules : Sequence[PolicyRule]
        The policy rules beside it.

    Returns
    -------
    list[str]
        One sentence for each action of a rule outside the bounds.
    """
    notices = []
    for rule in rules:
        for wanted in rule.actions:
            action = ControlAction(
                knob=wanted.knob,
                scope=wanted.scope,
                value=wanted.value,
                ttl_s=wanted.ttl_s,
                justification=rule.name,
            )
            if not ActionBounds(spec).admit([action], step=0):
                notices.append(
                    f"policy rule {rule.name!r} asks for {wanted.knob} {wanted.value} "
                    f"at {wanted.scope}, which value_alignment always refuses"
                )
    return notices
