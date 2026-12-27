# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — RuleEngine FFI parity tests

"""Cross-validate Python PolicyEngine against Rust PyRuleEngine."""

from __future__ import annotations

import math
from dataclasses import replace
from importlib import import_module
from types import ModuleType

import numpy as np
import pytest

from scpn_phase_orchestrator._compat import HAS_RUST
from scpn_phase_orchestrator.supervisor.policy_rules import (
    CompoundCondition,
    PolicyAction,
    PolicyCondition,
    PolicyEngine,
    PolicyRule,
)
from scpn_phase_orchestrator.supervisor.regimes import Regime
from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState

_HAS_RULE_ENGINE = HAS_RUST and hasattr(
    __import__("spo_kernel") if HAS_RUST else None, "PyRuleEngine"
)
pytestmark = pytest.mark.skipif(
    not _HAS_RULE_ENGINE, reason="spo_kernel.PyRuleEngine not available"
)


# The Rust rule tuple: name, regimes, conditions, logic, actions, cooldown_s,
# max_fires.
_RustRule = tuple[
    str,
    list[str],
    list[tuple[str, str, float]],
    str,
    list[tuple[str, str, float, float]],
    float,
    int,
]


@pytest.fixture()
def spo() -> ModuleType:
    return import_module("spo_kernel")


def _make_upde_state(stability_proxy: float) -> UPDEState:
    return UPDEState(
        layers=[LayerState(R=0.5, psi=0.0)],
        cross_layer_alignment=np.zeros((1, 1)),
        stability_proxy=stability_proxy,
        regime_id="degraded",
    )


def _py_rule(
    name: str,
    regime: str,
    metric: str,
    op: str,
    threshold: float,
    knob: str = "K",
    value: float = 0.1,
) -> PolicyRule:
    return PolicyRule(
        name=name,
        regimes=[regime.upper()],
        condition=PolicyCondition(
            metric=metric,
            layer=None,
            op=op,
            threshold=threshold,
        ),
        actions=[PolicyAction(knob=knob, scope="global", value=value, ttl_s=10.0)],
    )


def _rust_rule(
    name: str,
    regime: str,
    metric: str,
    op: str,
    threshold: float,
    knob: str = "K",
    value: float = 0.1,
) -> _RustRule:
    return (
        name,
        [regime.upper()],
        [(metric, op, threshold)],
        "AND",
        [(knob, "global", value, 10.0)],
        0.0,
        0,
    )


def test_single_rule_fires(spo: ModuleType) -> None:
    py_eng = PolicyEngine([_py_rule("boost", "DEGRADED", "stability_proxy", "<", 0.5)])
    rust_eng = spo.PyRuleEngine(
        [_rust_rule("boost", "DEGRADED", "stability_proxy", "<", 0.5)]
    )

    state = _make_upde_state(0.3)
    py_actions = py_eng.evaluate(Regime.DEGRADED, state, [], [])
    rust_actions = rust_eng.evaluate("degraded", {"stability_proxy": 0.3})

    assert len(py_actions) == len(rust_actions) == 1
    assert py_actions[0].knob == rust_actions[0][0]
    assert abs(py_actions[0].value - rust_actions[0][2]) < 1e-12


def test_wrong_regime_no_fire(spo: ModuleType) -> None:
    py_eng = PolicyEngine([_py_rule("boost", "DEGRADED", "stability_proxy", "<", 0.5)])
    rust_eng = spo.PyRuleEngine(
        [_rust_rule("boost", "DEGRADED", "stability_proxy", "<", 0.5)]
    )

    state = _make_upde_state(0.3)
    py_actions = py_eng.evaluate(Regime.NOMINAL, state, [], [])
    rust_actions = rust_eng.evaluate("nominal", {"stability_proxy": 0.3})

    assert py_actions == []
    assert rust_actions == []


def test_condition_not_met(spo: ModuleType) -> None:
    py_eng = PolicyEngine([_py_rule("boost", "DEGRADED", "stability_proxy", "<", 0.5)])
    rust_eng = spo.PyRuleEngine(
        [_rust_rule("boost", "DEGRADED", "stability_proxy", "<", 0.5)]
    )

    state = _make_upde_state(0.8)
    py_actions = py_eng.evaluate(Regime.DEGRADED, state, [], [])
    rust_actions = rust_eng.evaluate("degraded", {"stability_proxy": 0.8})

    assert py_actions == []
    assert rust_actions == []


def test_an_equality_condition_is_exact_in_both(spo: ModuleType) -> None:
    fired = []
    for value in (0.5, math.nextafter(0.5, 1.0), math.nextafter(0.5, 0.0), 0.5 + 5e-13):
        py_eng = PolicyEngine(
            [_py_rule("exact", "DEGRADED", "stability_proxy", "==", 0.5)]
        )
        rust_eng = spo.PyRuleEngine(
            [_rust_rule("exact", "DEGRADED", "stability_proxy", "==", 0.5)]
        )
        py_actions = py_eng.evaluate(Regime.DEGRADED, _make_upde_state(value), [], [])
        rust_actions = rust_eng.evaluate("degraded", {"stability_proxy": value})
        fired.append((len(py_actions), len(rust_actions)))

    assert fired == [(1, 1), (0, 0), (0, 0), (0, 0)]


def test_cooldown_parity(spo: ModuleType) -> None:
    py_rule = PolicyRule(
        name="r1",
        regimes=["DEGRADED"],
        condition=PolicyCondition(
            metric="stability_proxy", layer=None, op="<", threshold=1.0
        ),
        actions=[PolicyAction(knob="K", scope="global", value=0.1, ttl_s=10.0)],
        cooldown_s=5.0,
    )
    rust_rule = (
        "r1",
        ["DEGRADED"],
        [("stability_proxy", "<", 1.0)],
        "AND",
        [("K", "global", 0.1, 10.0)],
        5.0,
        0,
    )

    py_eng = PolicyEngine([py_rule])
    rust_eng = spo.PyRuleEngine([rust_rule])

    state = _make_upde_state(0.3)
    ctx = {"stability_proxy": 0.3}

    # First fire
    assert len(py_eng.evaluate(Regime.DEGRADED, state, [], [])) == 1
    assert len(rust_eng.evaluate("degraded", ctx)) == 1

    # Blocked by cooldown
    assert len(py_eng.evaluate(Regime.DEGRADED, state, [], [])) == 0
    assert len(rust_eng.evaluate("degraded", ctx)) == 0

    # Advance past cooldown
    py_eng.advance_clock(6.0)
    rust_eng.advance_clock(6.0)

    assert len(py_eng.evaluate(Regime.DEGRADED, state, [], [])) == 1
    assert len(rust_eng.evaluate("degraded", ctx)) == 1


def test_rounding_of_the_clock_costs_no_firing(spo: ModuleType) -> None:
    """Both engines end a cooldown of three periods after three periods."""
    rule = _py_rule("r1", "DEGRADED", "stability_proxy", "<", 1.0)
    py_eng = PolicyEngine([replace(rule, cooldown_s=0.6)])
    rust_rule = _rust_rule("r1", "DEGRADED", "stability_proxy", "<", 1.0)
    rust_eng = spo.PyRuleEngine([(*rust_rule[:5], 0.6, 0)])

    fired: list[tuple[int, int]] = []
    for _ in range(100):
        py_actions = py_eng.evaluate(Regime.DEGRADED, _make_upde_state(0.3), [], [])
        rust_actions = rust_eng.evaluate("degraded", {"stability_proxy": 0.3})
        fired.append((len(py_actions), len(rust_actions)))
        py_eng.advance_clock(0.2)
        rust_eng.advance_clock(0.2)

    assert fired == [(1, 1) if step % 3 == 0 else (0, 0) for step in range(100)]


def test_max_fires_parity(spo: ModuleType) -> None:
    py_rule = PolicyRule(
        name="r1",
        regimes=["DEGRADED"],
        condition=PolicyCondition(
            metric="stability_proxy", layer=None, op="<", threshold=1.0
        ),
        actions=[PolicyAction(knob="K", scope="global", value=0.1, ttl_s=10.0)],
        max_fires=2,
    )
    rust_rule = (
        "r1",
        ["DEGRADED"],
        [("stability_proxy", "<", 1.0)],
        "AND",
        [("K", "global", 0.1, 10.0)],
        0.0,
        2,
    )

    py_eng = PolicyEngine([py_rule])
    rust_eng = spo.PyRuleEngine([rust_rule])

    state = _make_upde_state(0.3)
    ctx = {"stability_proxy": 0.3}

    assert len(py_eng.evaluate(Regime.DEGRADED, state, [], [])) == 1
    assert len(rust_eng.evaluate("degraded", ctx)) == 1
    assert len(py_eng.evaluate(Regime.DEGRADED, state, [], [])) == 1
    assert len(rust_eng.evaluate("degraded", ctx)) == 1
    # Third fire blocked
    assert len(py_eng.evaluate(Regime.DEGRADED, state, [], [])) == 0
    assert len(rust_eng.evaluate("degraded", ctx)) == 0


def test_rust_rule_engine_exposes_fire_diagnostics(spo: ModuleType) -> None:
    rust_eng = spo.PyRuleEngine(
        [_rust_rule("boost", "DEGRADED", "stability_proxy", "<", 0.5)]
    )
    if not all(
        hasattr(rust_eng, attr)
        for attr in ("rule_names", "fire_counts", "fire_count", "last_fire_time")
    ):
        pytest.skip("installed spo_kernel lacks PyRuleEngine diagnostics")

    assert rust_eng.rule_names == ["boost"]
    assert rust_eng.fire_count("boost") == 0
    assert rust_eng.fire_counts == {}
    assert rust_eng.last_fire_time("boost") is None

    assert len(rust_eng.evaluate("degraded", {"stability_proxy": 0.3})) == 1

    assert rust_eng.fire_count("boost") == 1
    assert rust_eng.fire_counts == {"boost": 1}
    assert rust_eng.last_fire_time("boost") == 0.0
    assert rust_eng.last_fire_times == {"boost": 0.0}


def test_rust_rule_engine_rejects_invalid_policy_surface(spo: ModuleType) -> None:
    probe = spo.PyRuleEngine(
        [_rust_rule("probe", "DEGRADED", "stability_proxy", "<", 0.5)]
    )
    if not hasattr(probe, "rule_names"):
        pytest.skip("installed spo_kernel lacks PyRuleEngine diagnostics slice")

    with pytest.raises(ValueError, match="unknown rule logic"):
        spo.PyRuleEngine(
            [
                (
                    "bad_logic",
                    ["DEGRADED"],
                    [("a", ">", 0.0), ("b", "<", 1.0)],
                    "XOR",
                    [("K", "global", 0.1, 1.0)],
                    0.0,
                    0,
                )
            ]
        )

    with pytest.raises(ValueError, match="actions must not be empty"):
        spo.PyRuleEngine(
            [
                (
                    "empty_actions",
                    ["DEGRADED"],
                    [("stability_proxy", "<", 0.5)],
                    "AND",
                    [],
                    0.0,
                    0,
                )
            ]
        )


def test_compound_and_parity(spo: ModuleType) -> None:
    py_rule = PolicyRule(
        name="compound",
        regimes=["DEGRADED"],
        condition=CompoundCondition(
            conditions=[
                PolicyCondition(
                    metric="stability_proxy",
                    layer=None,
                    op=">",
                    threshold=0.3,
                ),
                PolicyCondition(
                    metric="stability_proxy",
                    layer=None,
                    op="<",
                    threshold=0.7,
                ),
            ],
            logic="AND",
        ),
        actions=[PolicyAction(knob="K", scope="global", value=0.1, ttl_s=10.0)],
    )
    rust_rule = (
        "compound",
        ["DEGRADED"],
        [("stability_proxy", ">", 0.3), ("stability_proxy", "<", 0.7)],
        "AND",
        [("K", "global", 0.1, 10.0)],
        0.0,
        0,
    )

    py_eng = PolicyEngine([py_rule])
    rust_eng = spo.PyRuleEngine([rust_rule])

    # In range [0.3, 0.7] → fires
    state = _make_upde_state(0.5)
    assert len(py_eng.evaluate(Regime.DEGRADED, state, [], [])) == 1
    assert len(rust_eng.evaluate("degraded", {"stability_proxy": 0.5})) == 1

    # Out of range → no fire
    state2 = _make_upde_state(0.9)
    assert len(py_eng.evaluate(Regime.DEGRADED, state2, [], [])) == 0
    assert len(rust_eng.evaluate("degraded", {"stability_proxy": 0.9})) == 0


def test_evaluate_state_good_bad_layer_metric_parity(spo: ModuleType) -> None:
    py_rule = PolicyRule(
        name="suppress_bad",
        regimes=["CRITICAL"],
        condition=PolicyCondition(metric="R_bad", layer=0, op="<", threshold=0.3),
        actions=[PolicyAction(knob="K", scope="layer_0", value=-0.1, ttl_s=5.0)],
    )
    rust_rule = (
        "suppress_bad",
        ["CRITICAL"],
        [("R_bad.0", "<", 0.3)],
        "AND",
        [("K", "layer_0", -0.1, 5.0)],
        0.0,
        0,
    )
    py_eng = PolicyEngine([py_rule])
    rust_eng = spo.PyRuleEngine([rust_rule])
    if not hasattr(rust_eng, "evaluate_state"):
        pytest.skip("installed spo_kernel lacks PyRuleEngine.evaluate_state")

    state = UPDEState(
        layers=[LayerState(R=0.2, psi=0.0), LayerState(R=0.9, psi=0.0)],
        cross_layer_alignment=np.zeros((2, 2)),
        stability_proxy=0.55,
        regime_id="critical",
    )

    py_actions = py_eng.evaluate(Regime.CRITICAL, state, [1], [0])
    rust_actions = rust_eng.evaluate_state("critical", [0.2, 0.9], [1], [0])

    assert len(py_actions) == len(rust_actions) == 1
    assert py_actions[0].knob == rust_actions[0][0]
    assert py_actions[0].scope == rust_actions[0][1]
    assert abs(py_actions[0].value - rust_actions[0][2]) < 1e-12


# Pipeline wiring: the parity tests above cross-validate
# Rust PyRuleEngine against Python PolicyEngine.
