# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Stateful supervisor tests

"""Random sequences of calls keep the promises of the supervisor.

The promises are those of ``docs/SAFETY_ANALYSIS.md`` (SR-3), ``SECURITY.md`` and
``docs/reference/api/supervisor.md``; the machines call the public interface only.
"""

from __future__ import annotations

from collections.abc import Callable
from math import nan
from typing import Any

import numpy as np
import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

from scpn_phase_orchestrator.exceptions import PolicyError
from scpn_phase_orchestrator.monitor.boundaries import BoundaryState
from scpn_phase_orchestrator.supervisor.events import EventBus, RegimeEvent
from scpn_phase_orchestrator.supervisor.petri_adapter import PetriNetAdapter
from scpn_phase_orchestrator.supervisor.petri_net import (
    Arc,
    Marking,
    PetriNet,
    Place,
    Transition,
    parse_guard,
)
from scpn_phase_orchestrator.supervisor.policy import SupervisorPolicy
from scpn_phase_orchestrator.supervisor.regimes import Regime, RegimeManager
from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState

REGIMES = st.sampled_from(Regime)
DOWNWARD = {Regime.DEGRADED: 1, Regime.RECOVERY: 2}
RANK = {Regime.NOMINAL: 0, **DOWNWARD, Regime.CRITICAL: 3}


def _state(r: float) -> UPDEState:
    """Return the state of one layer with the order parameter ``r``."""
    return UPDEState(
        layers=[LayerState(R=r, psi=0.0)],
        cross_layer_alignment=np.eye(1),
        stability_proxy=r,
        regime_id="stateful",
    )


class RegimeSequence(RuleBasedStateMachine):
    """Propose and force regimes in any order."""

    @initialize(cooldown=st.integers(0, 4), hold=st.integers(0, 3))
    def build(self, cooldown: int, hold: int) -> None:
        self.cooldown = cooldown
        self.hold = hold
        self.bus = EventBus()
        self.manager = RegimeManager(
            cooldown_steps=cooldown, event_bus=self.bus, hysteresis_hold_steps=hold
        )
        self.calls: list[tuple[str, Regime]] = []
        self.commits: list[int] = []

    def _record(self, call: str, regime: Regime, before: Regime) -> None:
        """Note the call and check a change against the limits of ``transition``."""
        self.calls.append((call, regime))
        after = self.manager.current_regime
        if after == before:
            return
        step = len(self.calls)
        if call == "propose" and after != Regime.CRITICAL:
            assert not self.commits or step - self.commits[-1] >= self.cooldown
            if RANK[after] > RANK[before]:
                held = self.calls[-self.hold :] if self.hold else []
                assert held == [("propose", regime)] * self.hold
        self.commits.append(step)

    @rule(regime=REGIMES)
    def propose(self, regime: Regime) -> None:
        before = self.manager.current_regime
        result = self.manager.transition(regime)
        assert result == self.manager.current_regime
        assert result in (before, regime, Regime.RECOVERY)
        if regime == Regime.CRITICAL:
            assert result == Regime.CRITICAL
        self._record("propose", regime, before)

    @rule(regime=REGIMES)
    def force(self, regime: Regime) -> None:
        before = self.manager.current_regime
        result = self.manager.force_transition(regime)
        through = before == Regime.CRITICAL and regime == Regime.NOMINAL
        assert result == (Regime.RECOVERY if through else regime)
        self._record("force", regime, before)

    @rule(regime=REGIMES)
    def insist(self, regime: Regime) -> None:
        """A proposal that is repeated long enough is always reached."""
        for _ in range(2 * (self.cooldown + self.hold + 1)):
            self.propose(regime)
        assert self.manager.current_regime == regime

    @rule(r=st.floats(0.0, 1.0), hard=st.booleans())
    def follow_the_state(self, r: float, hard: bool) -> None:
        violations = ["limit"] if hard else []
        boundary = BoundaryState(violations=violations, hard_violations=violations)
        proposed = self.manager.evaluate(_state(r), boundary)
        assert proposed == Regime.CRITICAL or not hard
        self.propose(proposed)

    @rule(regime=st.sampled_from(["critical", None, 3]))
    def refuse(self, regime: object) -> None:
        unchecked: Callable[..., Any] = self.manager.transition
        with pytest.raises(ValueError, match="must be a Regime"):
            unchecked(regime)

    @invariant()
    def history_is_one_chain(self) -> None:
        history = list(self.manager.transition_history)
        assert [step for step, _, _ in history] == self.commits[-100:]
        assert (Regime.CRITICAL, Regime.NOMINAL) not in [h[1:] for h in history]
        path = [Regime.NOMINAL, *(new for _, _, new in history)]
        if len(self.commits) <= 100:
            assert [old for _, old, _ in history] == path[:-1]
        assert path[-1] == self.manager.current_regime
        assert [(e.step, e.detail) for e in self.bus.history][-100:] == [
            (step, f"{old.value}->{new.value}") for step, old, new in history
        ]


class ProtocolUnderSupervision(RuleBasedStateMachine):
    """Let a Petri net lead the regimes while limits are broken and restored."""

    LEADS = {"calm": Regime.NOMINAL, "busy": Regime.DEGRADED, "stop": Regime.CRITICAL}

    @initialize()
    def build(self) -> None:
        def move(source: str, target: str, guard: str) -> Transition:
            name = f"{source}-{target}"
            return Transition(name, [Arc(source)], [Arc(target)], parse_guard(guard))

        net = PetriNet(
            [Place(name) for name in self.LEADS],
            [
                move("calm", "busy", "load > 0.5"),
                move("busy", "stop", "load > 0.8"),
                move("busy", "calm", "load < 0.2"),
                move("stop", "calm", "load < 0.2"),
            ],
        )
        self.start = Marking({"calm": 1})
        self.adapter = PetriNetAdapter(
            net, self.start, {place: r.value for place, r in self.LEADS.items()}
        )
        self.manager = RegimeManager(cooldown_steps=0)
        self.policy = SupervisorPolicy(self.manager, self.adapter)

    @rule(load=st.floats(0.0, 1.0), hard=st.booleans())
    def decide(self, load: float, hard: bool) -> None:
        before = self.manager.current_regime
        violations = ["limit"] if hard else []
        actions = self.policy.decide(
            _state(0.9),
            BoundaryState(violations=violations, hard_violations=violations),
            petri_ctx={"load": load},
        )
        (place,) = self.adapter.marking.active_places()
        expected = Regime.CRITICAL if hard else self.LEADS[place]
        if (before, expected) == (Regime.CRITICAL, Regime.NOMINAL):
            expected = Regime.RECOVERY
        assert self.manager.current_regime == expected
        assert ("zeta" in {a.knob for a in actions}) == (expected == Regime.CRITICAL)

    @rule(load=st.sampled_from([nan, "high", True]))
    def refuse(self, load: float) -> None:
        before = self.adapter.marking
        with pytest.raises(PolicyError):
            self.adapter.step({"load": load})
        assert self.adapter.marking == before

    @rule(place=st.sampled_from(sorted(LEADS)), count=st.integers(0, 3))
    def change_what_was_given_or_returned(self, place: str, count: int) -> None:
        before = self.adapter.marking
        self.start[place] = count
        self.adapter.marking[place] = count
        assert self.adapter.marking == before


class Subscribers(RuleBasedStateMachine):
    """Post events while subscribers come, go and fail."""

    @initialize(maxlen=st.integers(1, 5))
    def build(self, maxlen: int) -> None:
        self.maxlen = maxlen
        self.bus = EventBus(maxlen)
        self.posted: list[RegimeEvent] = []
        self.seen: list[RegimeEvent] = []
        self.failing = 0
        self.bus.subscribe(self._fail)
        self.bus.subscribe(self.seen.append)

    def _fail(self, event: RegimeEvent) -> None:
        self.failing += 1
        raise RuntimeError(event.detail)

    @rule(step=st.integers(0, 9))
    def post(self, step: int) -> None:
        event = RegimeEvent("manual", step)
        self.bus.post(event)
        self.posted.append(event)

    @rule()
    def clear(self) -> None:
        self.bus.clear()
        self.posted.clear()
        self.seen.clear()
        self.failing = 0

    @invariant()
    def every_subscriber_saw_every_event(self) -> None:
        assert self.bus.history == self.posted[-self.maxlen :]
        assert self.bus.count == len(self.bus.history)
        assert self.seen == self.posted
        assert self.failing == len(self.posted)


LIMITS = settings(max_examples=60, stateful_step_count=30, deadline=None)
TestRegimeSequence = RegimeSequence.TestCase
TestRegimeSequence.settings = LIMITS
TestProtocolUnderSupervision = ProtocolUnderSupervision.TestCase
TestProtocolUnderSupervision.settings = LIMITS
TestSubscribers = Subscribers.TestCase
TestSubscribers.settings = LIMITS


def test_a_failing_subscriber_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    """The failure is not silent: the log names the event and the exception."""
    bus = EventBus()

    def broken(event: RegimeEvent) -> None:
        raise RuntimeError("display lost")

    bus.subscribe(broken)
    manager = RegimeManager(event_bus=bus)
    assert manager.transition(Regime.CRITICAL) == Regime.CRITICAL
    assert "nominal->critical" in caplog.text
    assert "RuntimeError: display lost" in caplog.text


def test_a_refused_marking_leaves_the_given_tokens_alone() -> None:
    """A marking copies its tokens, so two markings from one dict are independent."""
    tokens = {"a": 1, "b": -1}
    with pytest.raises(PolicyError):
        Marking(tokens)
    assert tokens == {"a": 1, "b": -1}
    shared = {"a": 1}
    first, second = Marking(shared), Marking(shared)
    first["a"] = 2
    assert (second["a"], shared) == (1, {"a": 1})


def test_a_net_keeps_its_transitions_when_the_given_list_changes() -> None:
    """Transitions added after the checks of the constructor do not enter the net."""
    given = [Transition("go", [Arc("a")], [Arc("b")])]
    net = PetriNet([Place("a"), Place("b")], given)
    given.append(Transition("away", [Arc("a")], [Arc("nowhere")]))
    assert [transition.name for transition in net.transitions] == ["go"]
