# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Petri net tests

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import TypeVar

import pytest

from scpn_phase_orchestrator.exceptions import PolicyError
from scpn_phase_orchestrator.supervisor.petri_net import (
    Arc,
    Guard,
    Marking,
    PetriNet,
    Place,
    Transition,
    parse_guard,
)

_R = TypeVar("_R")


def _call(fn: Callable[..., _R], *args: object, **kwargs: object) -> _R:
    """Call ``fn`` with arguments that are deliberately outside its types."""
    return fn(*args, **kwargs)


def _skip_wall_clock_perf_gate_under_shared_load() -> None:
    ci = bool(os.getenv("CI"))
    load_1m = os.getloadavg()[0] if hasattr(os, "getloadavg") else 0.0
    load_threshold = max(2.0, float(os.cpu_count() or 1) / 4.0)
    if ci or load_1m > load_threshold:
        pytest.skip(
            "wall-clock performance gate is benchmark-only under CI/high load "
            f"(CI={ci}, load={load_1m:.1f}, threshold={load_threshold:.1f})"
        )


def _simple_net() -> PetriNet:
    """warmup -> nominal -> cooldown -> done"""
    places = [Place("warmup"), Place("nominal"), Place("cooldown"), Place("done")]
    transitions = [
        Transition(
            name="start",
            inputs=[Arc("warmup")],
            outputs=[Arc("nominal")],
            guard=Guard("stability_proxy", ">", 0.6),
        ),
        Transition(
            name="wind_down",
            inputs=[Arc("nominal")],
            outputs=[Arc("cooldown")],
            guard=Guard("R_0", "<", 0.3),
        ),
        Transition(
            name="finish",
            inputs=[Arc("cooldown")],
            outputs=[Arc("done")],
        ),
    ]
    return PetriNet(places, transitions)


def test_initial_marking() -> None:
    m = Marking(tokens={"warmup": 1})
    assert m["warmup"] == 1
    assert m["nominal"] == 0


@pytest.mark.parametrize("name", ["", 3, None])
def test_place_rejects_invalid_name(name: object) -> None:
    with pytest.raises(ValueError, match="place"):
        _call(Place, name)


@pytest.mark.parametrize("weight", [0, -1, True, 1.5, "1"])
def test_arc_rejects_invalid_weight(weight: object) -> None:
    with pytest.raises(ValueError, match="weight"):
        _call(Arc, "warmup", weight=weight)


@pytest.mark.parametrize("op", ["!=", "=>", "", 3])
def test_guard_rejects_invalid_operator(op: object) -> None:
    with pytest.raises(ValueError, match="operator"):
        _call(Guard, "R", op, 0.5)


@pytest.mark.parametrize("threshold", [True, float("nan"), float("inf"), "0.5"])
def test_guard_rejects_invalid_threshold(threshold: object) -> None:
    with pytest.raises(ValueError, match="threshold"):
        _call(Guard, "R", ">", threshold)


@pytest.mark.parametrize("name", ["", None, 3])
def test_transition_rejects_invalid_name(name: object) -> None:
    with pytest.raises(ValueError, match="transition"):
        _call(Transition, name, inputs=[Arc("a")], outputs=[Arc("b")])


@pytest.mark.parametrize("tokens", [{"a": -1}, {"a": True}, {"a": 1.5}, {3: 1}])
def test_marking_rejects_invalid_initial_tokens(tokens: dict[object, object]) -> None:
    with pytest.raises(ValueError, match="token|place"):
        _call(Marking, tokens=tokens)


def test_marking_active_places() -> None:
    m = Marking(tokens={"warmup": 1, "cooldown": 0})
    assert m.active_places() == ["warmup"]


def test_marking_copy_independent() -> None:
    m = Marking(tokens={"a": 1})
    m2 = m.copy()
    m2["a"] = 2
    assert m["a"] == 1


def test_marking_negative_rejected() -> None:
    m = Marking()
    with pytest.raises(ValueError, match="negative"):
        m["x"] = -1


def test_marking_zero_removes_key() -> None:
    m = Marking(tokens={"a": 1})
    m["a"] = 0
    assert "a" not in m.tokens


def test_parse_guard() -> None:
    g = parse_guard("stability_proxy > 0.6")
    assert g.metric == "stability_proxy"
    assert g.op == ">"
    assert g.threshold == 0.6


def test_parse_guard_bad_format() -> None:
    with pytest.raises(ValueError, match="guard must be"):
        parse_guard("bad")


@pytest.mark.parametrize("text", ["R != 0.5", "R > NaN", "R > inf"])
def test_parse_guard_rejects_invalid_surface(text: str) -> None:
    with pytest.raises(ValueError, match="operator|threshold"):
        parse_guard(text)


def test_guard_evaluate_true() -> None:
    g = Guard("R", ">", 0.5)
    assert g.evaluate({"R": 0.7})


def test_guard_evaluate_false() -> None:
    g = Guard("R", ">", 0.5)
    assert not g.evaluate({"R": 0.3})


def test_guard_missing_metric() -> None:
    g = Guard("missing", ">", 0.5)
    assert not g.evaluate({"R": 0.7})


def test_guard_rejects_non_finite_context_value() -> None:
    g = Guard("R", ">", 0.5)
    with pytest.raises(ValueError, match="context metric"):
        g.evaluate({"R": float("nan")})


def test_enabled_transitions() -> None:
    net = _simple_net()
    m = Marking(tokens={"warmup": 1})
    ctx = {"stability_proxy": 0.8, "R_0": 0.5}
    enabled = net.enabled(m, ctx)
    assert len(enabled) == 1
    assert enabled[0].name == "start"


def test_enabled_rejects_unknown_context_metric() -> None:
    net = _simple_net()
    m = Marking(tokens={"warmup": 1})

    with pytest.raises(ValueError, match="unknown guard context metric"):
        net.enabled(m, {"stability_proxy": 0.8, "untrusted": 1.0})


def test_step_rejects_boolean_context_value() -> None:
    net = _simple_net()
    m = Marking(tokens={"warmup": 1})

    with pytest.raises(ValueError, match="context metric"):
        net.step(m, {"stability_proxy": True})


def test_no_enabled_guard_fails() -> None:
    net = _simple_net()
    m = Marking(tokens={"warmup": 1})
    ctx = {"stability_proxy": 0.3}
    enabled = net.enabled(m, ctx)
    assert len(enabled) == 0


def test_fire_moves_tokens() -> None:
    net = _simple_net()
    m = Marking(tokens={"warmup": 1})
    t = net.transitions[0]
    m2 = net.fire(m, t)
    assert m2["warmup"] == 0
    assert m2["nominal"] == 1
    assert m["warmup"] == 1  # original unchanged


def test_step_fires_first_enabled() -> None:
    net = _simple_net()
    m = Marking(tokens={"warmup": 1})
    ctx = {"stability_proxy": 0.8, "R_0": 0.5}
    m2, fired = net.step(m, ctx)
    assert fired is not None
    assert fired.name == "start"
    assert m2["nominal"] == 1


def test_step_no_enabled() -> None:
    net = _simple_net()
    m = Marking(tokens={"warmup": 1})
    ctx = {"stability_proxy": 0.1}
    m2, fired = net.step(m, ctx)
    assert fired is None
    assert m2["warmup"] == 1


def test_full_protocol_sequence() -> None:
    net = _simple_net()
    m = Marking(tokens={"warmup": 1})

    m, t = net.step(m, {"stability_proxy": 0.8, "R_0": 0.5})
    assert t is not None
    assert t.name == "start"

    m, t = net.step(m, {"stability_proxy": 0.8, "R_0": 0.2})
    assert t is not None
    assert t.name == "wind_down"

    m, t = net.step(m, {})
    assert t is not None
    assert t.name == "finish"
    assert m["done"] == 1


def test_guardless_transition_fires_when_tokens_present() -> None:
    net = _simple_net()
    m = Marking(tokens={"cooldown": 1})
    m2, t = net.step(m, {})
    assert t is not None
    assert t.name == "finish"
    assert m2["done"] == 1


def test_invalid_place_reference() -> None:
    with pytest.raises(ValueError, match="unknown place"):
        PetriNet(
            [Place("a")],
            [Transition("t", inputs=[Arc("b")], outputs=[Arc("a")])],
        )


def test_weighted_arcs() -> None:
    net = PetriNet(
        [Place("a"), Place("b")],
        [Transition("t", inputs=[Arc("a", weight=2)], outputs=[Arc("b", weight=3)])],
    )
    m = Marking(tokens={"a": 2})
    m2, t = net.step(m, {})
    assert t is not None
    assert m2["a"] == 0
    assert m2["b"] == 3


def test_insufficient_tokens_blocks() -> None:
    net = PetriNet(
        [Place("a"), Place("b")],
        [Transition("t", inputs=[Arc("a", weight=2)], outputs=[Arc("b")])],
    )
    m = Marking(tokens={"a": 1})
    m2, t = net.step(m, {})
    assert t is None


def test_repeated_arcs_become_one_arc_with_the_summed_weight() -> None:
    transition = Transition(
        "t",
        inputs=[Arc("a"), Arc("b"), Arc("a", weight=2)],
        outputs=[Arc("b", weight=2), Arc("b", weight=3)],
    )
    net = PetriNet([Place("a"), Place("b")], [transition])

    assert transition.inputs == [Arc("a", weight=3), Arc("b")]
    assert transition.outputs == [Arc("b", weight=5)]
    assert net.enabled(Marking(tokens={"a": 2, "b": 1}), {}) == []
    after, fired = net.step(Marking(tokens={"a": 3, "b": 1}), {})
    assert fired is transition
    assert after.tokens == {"b": 5}


def test_guard_all_ops() -> None:
    for op_str, val, threshold, expected in [
        (">", 1.0, 0.5, True),
        (">=", 0.5, 0.5, True),
        ("<", 0.3, 0.5, True),
        ("<=", 0.5, 0.5, True),
        ("==", 0.5, 0.5, True),
        (">", 0.3, 0.5, False),
    ]:
        g = Guard("x", op_str, threshold)
        assert g.evaluate({"x": val}) == expected, f"{op_str} failed"


def test_token_conservation_unweighted() -> None:
    """Firing an unweighted transition conserves total tokens:
    consumed from input places, produced at output places."""
    net = _simple_net()
    m = Marking(tokens={"warmup": 1})
    total_before = sum(m.tokens.values())
    m2 = net.fire(m, net.transitions[0])  # start: warmup→nominal
    total_after = sum(m2.tokens.values())
    assert total_after == total_before, (
        f"Unweighted 1:1 arc must conserve tokens: {total_before} → {total_after}"
    )


def test_weighted_token_transformation() -> None:
    """Weighted arcs: 2 tokens consumed, 3 produced → net +1."""
    net = PetriNet(
        [Place("a"), Place("b")],
        [Transition("t", inputs=[Arc("a", weight=2)], outputs=[Arc("b", weight=3)])],
    )
    m = Marking(tokens={"a": 5})
    m2, t = net.step(m, {})
    assert t is not None
    assert m2["a"] == 3, "Should consume 2 from a (5-2=3)"
    assert m2["b"] == 3, "Should produce 3 at b"


def test_priority_deterministic() -> None:
    """When multiple transitions are enabled, step fires the first one
    (deterministic ordering). This is critical for reproducibility."""
    net = PetriNet(
        [Place("p"), Place("q1"), Place("q2")],
        [
            Transition("t1", inputs=[Arc("p")], outputs=[Arc("q1")]),
            Transition("t2", inputs=[Arc("p")], outputs=[Arc("q2")]),
        ],
    )
    m = Marking(tokens={"p": 1})
    m2, fired = net.step(m, {})
    assert fired is not None
    assert fired.name == "t1", "First-declared transition must fire first"
    assert m2["q1"] == 1


def test_multi_step_protocol_token_tracking() -> None:
    """Run the full 3-step protocol and verify token accounting at each stage."""
    net = _simple_net()
    m = Marking(tokens={"warmup": 1})

    # Step 1: warmup → nominal
    m, t = net.step(m, {"stability_proxy": 0.8, "R_0": 0.5})
    assert m.active_places() == ["nominal"]

    # Step 2: nominal → cooldown
    m, t = net.step(m, {"stability_proxy": 0.8, "R_0": 0.2})
    assert m.active_places() == ["cooldown"]

    # Step 3: cooldown → done
    m, t = net.step(m, {})
    assert m.active_places() == ["done"]

    # No more transitions possible
    m, t = net.step(m, {"stability_proxy": 0.9, "R_0": 0.9})
    assert t is None, "All transitions exhausted"


def test_parse_guard_all_operators() -> None:
    """parse_guard must handle all 5 operators: > >= < <= =="""
    for op in [">", ">=", "<", "<=", "=="]:
        g = parse_guard(f"metric {op} 0.5")
        assert g.op == op
        assert g.metric == "metric"
        assert g.threshold == 0.5


class TestPetriNetPipelineEndToEnd:
    """Full pipeline: Engine → R → Guard evaluation → PetriNet firing.

    Proves PetriNet is a functional supervisor component.
    """

    def test_engine_r_drives_petri_guard(self) -> None:
        """Engine output R → guard metric → PetriNet transition fires."""
        import numpy as np

        from scpn_phase_orchestrator.upde.engine import UPDEEngine
        from scpn_phase_orchestrator.upde.order_params import compute_order_parameter

        n = 4
        eng = UPDEEngine(n, dt=0.01)
        rng = np.random.default_rng(42)
        phases = rng.uniform(0, 2 * np.pi, n)
        omegas = np.ones(n)
        knm = 2.0 * np.ones((n, n))
        np.fill_diagonal(knm, 0.0)
        alpha = np.zeros((n, n))
        phases = eng.run(phases, omegas, knm, 0.0, 0.0, alpha, n_steps=300)
        r, _ = compute_order_parameter(phases)
        assert 0.0 <= r <= 1.0
        # Build PetriNet: nominal → degraded when R < 0.6
        # Uses correct Transition(name, inputs, outputs, guard=) signature
        places = [Place("nominal"), Place("degraded")]
        t_degrade = Transition(
            name="degrade",
            inputs=[Arc("nominal")],
            outputs=[Arc("degraded")],
            guard=Guard("R", "<", 0.6),
        )
        pn = PetriNet(places, [t_degrade])
        marking = Marking({"nominal": 1})
        ctx = {"R": r}
        enabled = pn.enabled(marking, ctx)
        # Guard evaluation is the pipeline connection point
        if r < 0.6:
            assert "degrade" in [t.name for t in enabled]
        else:
            assert len(enabled) == 0

    @pytest.mark.performance
    def test_performance_enabled_under_10us(self) -> None:
        """PetriNet.enabled() remains microsecond-scale for a simple net."""
        _skip_wall_clock_perf_gate_under_shared_load()
        places = [Place("a"), Place("b")]
        t1 = Transition(
            name="t1",
            inputs=[Arc("a")],
            outputs=[Arc("b")],
            guard=Guard("x", ">", 0.5),
        )
        pn = PetriNet(places, [t1])
        marking = Marking({"a": 1})
        ctx = {"x": 0.8}
        pn.enabled(marking, ctx)  # warm-up
        t0 = time.perf_counter()
        for _ in range(100000):
            pn.enabled(marking, ctx)
        elapsed = (time.perf_counter() - t0) / 100000
        budget_s = 10e-6
        assert elapsed < budget_s, f"enabled() took {elapsed * 1e6:.1f}μs"


# Pipeline wiring: PetriNet tested via UPDEEngine → R → Guard evaluation
# → enabled(). Supervisor FSM component. Performance: <10μs.


# Salvaged module-specific behavioural contracts from deleted mixed tests.
class TestPetriNetGuard:
    def test_guard_missing_metric(self) -> None:
        g = Guard(metric="x", op=">", threshold=0.5)
        assert g.evaluate({}) is False

    def test_guard_unknown_op(self) -> None:
        with pytest.raises(PolicyError, match="operator must be one of"):
            Guard(metric="x", op="!=", threshold=0.5)

    def test_place_names_property(self) -> None:
        from scpn_phase_orchestrator.supervisor.petri_net import Arc, Transition

        places = [Place("a"), Place("b")]
        trans = [Transition("t", inputs=[Arc("a")], outputs=[Arc("b")])]
        net = PetriNet(places, trans)
        assert net.place_names == frozenset({"a", "b"})


# ──────────────────────────────────────────────────────────────────────
# quantum_control_bridge.py: circuit and statevector imports fail
# ──────────────────────────────────────────────────────────────────────
