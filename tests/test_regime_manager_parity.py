# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Regime manager FFI parity tests

"""The regime manager and the policy of the Rust kernel follow the Python rules.

Both sides get the same calls. The rules are those of ``docs/SAFETY_ANALYSIS.md``
(SR-3) and ``docs/reference/api/supervisor.md``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from scpn_phase_orchestrator.monitor.boundaries import BoundaryState
from scpn_phase_orchestrator.supervisor.policy import SupervisorPolicy
from scpn_phase_orchestrator.supervisor.regimes import Regime, RegimeManager
from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState

spo_kernel = pytest.importorskip(
    "spo_kernel", reason="the Rust kernel is not installed"
)

REGIMES = list(Regime)
CALLS = ("transition", "force_transition")
# The thresholds of the classification and their neighbours below
EDGES = [t for r in (0.3, 0.6, 0.65) for t in (r, math.nextafter(r, 0.0))]
REFUSED: list[tuple[str, Any]] = [
    ("hysteresis", math.nan),
    ("hysteresis", math.inf),
    ("hysteresis", -0.1),
    ("hysteresis", True),
    ("hysteresis", "0.1"),
    ("hysteresis", None),
    ("cooldown_steps", -1),
    ("cooldown_steps", True),
    ("cooldown_steps", 1.0),
    ("cooldown_steps", "1"),
    ("hysteresis_hold_steps", -1),
    ("hysteresis_hold_steps", True),
    ("hysteresis_hold_steps", 1.0),
]


def _state(layers: list[float]) -> UPDEState:
    """Return a state whose layers have the order parameters ``layers``."""
    return UPDEState(
        layers=[LayerState(R=value, psi=0.0) for value in layers],
        cross_layer_alignment=np.eye(len(layers)),
        stability_proxy=0.5,
        regime_id="parity",
    )


def _boundary(violations: list[str]) -> BoundaryState:
    """Return the boundary state of these hard violations."""
    return BoundaryState(violations=violations, hard_violations=violations)


def _layers(rng: np.random.Generator) -> list[float]:
    """Draw a threshold, or up to three layers between 0 and 1."""
    if rng.random() < 0.3:
        return [EDGES[rng.integers(len(EDGES))]]
    values: list[float] = rng.uniform(0.0, 1.0, int(rng.integers(4))).tolist()
    return values


def _violations(rng: np.random.Generator) -> list[str]:
    """Draw a hard violation in one of ten cases."""
    return ["limit"] if rng.random() < 0.1 else []


@pytest.mark.parametrize("seed", range(40))
def test_the_same_calls_lead_to_the_same_regimes(seed: int) -> None:
    rng = np.random.default_rng(seed)
    hysteresis = float(rng.choice([0.0, 0.05, 0.3]))
    cooldown, hold = int(rng.integers(5)), int(rng.integers(4))
    python = RegimeManager(
        hysteresis=hysteresis, cooldown_steps=cooldown, hysteresis_hold_steps=hold
    )
    kernel = spo_kernel.PyRegimeManager(
        hysteresis=hysteresis, cooldown_steps=cooldown, hysteresis_hold_steps=hold
    )
    for _ in range(400):
        layers = [math.nan] if rng.random() < 0.02 else _layers(rng)
        violations = _violations(rng)
        evaluated = python.evaluate(_state(layers), _boundary(violations))
        assert kernel.evaluate(layers, violations) == evaluated.value
        asked = evaluated if rng.random() < 0.5 else REGIMES[rng.integers(4)]
        call = CALLS[int(rng.random() < 0.2)]
        answer = getattr(python, call)(asked)
        assert getattr(kernel, call)(asked.value) == answer.value
        assert kernel.current == python.current_regime.value
    history = [(step, a.value, b.value) for step, a, b in python.transition_history]
    assert kernel.transition_log == history


@pytest.mark.parametrize("call", CALLS)
def test_critical_is_left_through_recovery(call: str) -> None:
    python = RegimeManager(cooldown_steps=0)
    kernel = spo_kernel.PyRegimeManager(cooldown_steps=0)
    seen = []
    for asked in (Regime.CRITICAL, Regime.NOMINAL, Regime.NOMINAL):
        answer = getattr(python, call)(asked).value
        assert getattr(kernel, call)(asked.value) == answer
        seen.append(answer)
    assert seen == ["critical", "recovery", "nominal"]
    assert kernel.transition_log == [
        (1, "nominal", "critical"),
        (2, "critical", "recovery"),
        (3, "recovery", "nominal"),
    ]


@pytest.mark.parametrize(
    "interruption", [("transition", "recovery"), ("force_transition", "nominal")]
)
def test_the_hold_counts_only_the_same_proposal_without_a_break(
    interruption: tuple[str, str],
) -> None:
    python = RegimeManager(cooldown_steps=0, hysteresis_hold_steps=2)
    kernel = spo_kernel.PyRegimeManager(cooldown_steps=0, hysteresis_hold_steps=2)
    degrade = ("transition", "degraded")
    seen = []
    for call, asked in (degrade, interruption, degrade, degrade):
        answer = getattr(python, call)(Regime(asked)).value
        assert getattr(kernel, call)(asked) == answer
        seen.append(answer)
    assert seen == ["nominal", "nominal", "nominal", "degraded"]


@pytest.mark.parametrize(("name", "value"), REFUSED)
def test_both_languages_refuse_the_same_settings(name: str, value: Any) -> None:
    refused: dict[str, Any] = {name: value}
    with pytest.raises(ValueError):
        RegimeManager(**refused)
    with pytest.raises(ValueError):
        spo_kernel.PyRegimeManager(**refused)


@pytest.mark.parametrize(
    ("name", "value"), [case for case in REFUSED if case[0] != "hysteresis_hold_steps"]
)
def test_the_policy_refuses_the_settings_of_its_manager(name: str, value: Any) -> None:
    with pytest.raises(ValueError):
        spo_kernel.PySupervisorPolicy(**{name: value})


@pytest.mark.parametrize("name", ["cooldown_steps", "hysteresis_hold_steps"])
def test_a_step_count_of_the_kernel_has_64_bits(name: str) -> None:
    longest: dict[str, Any] = {name: 2**64 - 1}
    assert spo_kernel.PyRegimeManager(**longest).current == "nominal"
    with pytest.raises(OverflowError):
        spo_kernel.PyRegimeManager(**{name: 2**64})


def test_numbers_of_other_types_are_accepted_by_both() -> None:
    settings: dict[str, Any] = {
        "hysteresis": np.float32(0.25),
        "cooldown_steps": np.int64(3),
        "hysteresis_hold_steps": np.uint8(0),
    }
    python = RegimeManager(**settings)
    kernel = spo_kernel.PyRegimeManager(**settings)
    assert kernel.transition("degraded") == python.transition(Regime.DEGRADED).value
    for r, proposed in ((0.6, "degraded"), (0.84, "degraded"), (0.86, "nominal")):
        assert python.evaluate(_state([r]), _boundary([])).value == proposed
        assert kernel.evaluate([r], []) == proposed
    for answer in ("degraded", "degraded", "nominal"):
        assert python.transition(Regime.NOMINAL).value == answer
        assert kernel.transition("nominal") == answer


@pytest.mark.parametrize("seed", range(10))
def test_both_policies_propose_the_same_actions(seed: int) -> None:
    rng = np.random.default_rng(seed)
    hysteresis, cooldown = float(rng.choice([0.0, 0.05])), int(rng.integers(4))
    python = SupervisorPolicy(
        RegimeManager(hysteresis=hysteresis, cooldown_steps=cooldown)
    )
    kernel = spo_kernel.PySupervisorPolicy(
        hysteresis=hysteresis, cooldown_steps=cooldown
    )
    for _ in range(200):
        layers, violations = _layers(rng), _violations(rng)
        actions = python.decide(_state(layers), _boundary(violations))
        assert kernel.decide(layers, violations) == [
            {
                "knob": action.knob,
                "scope": action.scope,
                "value": action.value,
                "ttl_s": action.ttl_s,
                "justification": action.justification,
            }
            for action in actions
        ]


@pytest.mark.parametrize("r", [math.nan, math.inf, math.nextafter(1.0, 2.0)])
def test_an_order_parameter_out_of_range_does_not_silence_the_policy(r: float) -> None:
    kernel = spo_kernel.PySupervisorPolicy()
    python = SupervisorPolicy(RegimeManager())
    ours = python.decide(_state([r]), _boundary(["limit"]))
    theirs = kernel.decide([r], ["limit"])
    assert ours[0].knob == theirs[0]["knob"] == "zeta"
    assert ours[0].value == theirs[0]["value"]
