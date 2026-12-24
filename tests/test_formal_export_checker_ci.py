# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Lane that gives exported models to the real checkers

"""What ``tools/formal_export_checker_ci.py`` expects and how it reads an answer.

The answers below are lines that PRISM 4.12 and TLC of TLA+ tools 1.8.0 wrote
for exported models.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from scpn_phase_orchestrator.supervisor.petri_net import Marking, PetriNet, Place
from scpn_phase_orchestrator.supervisor.policy_rules import (
    CompoundCondition,
    PolicyAction,
    PolicyCondition,
    PolicyRule,
)
from tools.formal_export_checker_ci import (
    counter_states,
    judge,
    main,
    policy_cases,
    protocol_cases,
    reachable_markings,
)

PRISM = (
    "States:      4 (1 initial)\nTransitions: 4\n\nResult: true (property satisfied)\n"
)
TLC = "5 states generated, 4 distinct states found, 0 states left on queue.\n"


def _rule(
    name: str, condition: PolicyCondition | CompoundCondition, fires: int = 0
) -> PolicyRule:
    """Return a rule for the nominal regime."""
    actions = [PolicyAction("K", "global", 0.1, 5.0)]
    return PolicyRule(name, ["Nominal"], condition, actions, max_fires=fires)


def test_every_protocol_case_has_the_states_of_the_runtime() -> None:
    """The hard names are in the list, and priority leaves out some markings."""
    cases = {case.name: case for case in protocol_cases()}
    assert cases["launch"].states == {"net": 4, "net_tla": 4, "net_first": 4}
    assert cases["launch_waits"].states == {"net": 2, "net_tla": 2, "net_first": 2}
    assert cases["shared_tokens"].states == {"net": 14, "net_tla": 14, "net_first": 7}
    assert not cases["unbounded"].holds
    assert cases["reserved_words"].artefacts["net"].metric_names == {"R": "m_R"}
    assert cases["line_breaks_wait"].states["net"] == 1


def test_a_net_that_never_moves_has_one_marking() -> None:
    """The initial marking counts."""
    net = PetriNet([Place("idle")], [])
    assert reachable_markings(net, Marking({"idle": 3}), {}, first_only=True) == 1


def test_counter_states_multiply_over_the_active_rules() -> None:
    """A rule fires up to its limit, one without a limit once."""
    low, high = PolicyCondition("R", 0, "<", 0.5), PolicyCondition("x", None, ">=", 1.0)
    rules = [
        _rule("limited", low, fires=3),
        _rule("single", CompoundCondition([low, high], "OR")),
        _rule("closed", CompoundCondition([low, high], "AND"), fires=9),
    ]
    metrics = {"R.0": 0.4, "x": 0.9}
    assert counter_states(rules, metrics, "NOMINAL") == 4 * 2
    assert counter_states(rules, metrics, "CRITICAL") == 1
    assert counter_states(rules, {"R.0": 0.5, "x": 1.0}, "NOMINAL") == 2


def test_policy_cases_cover_the_shipped_policies(tmp_path: Path) -> None:
    """Every policy with rules appears on its thresholds and just below."""
    root = Path(__file__).resolve().parents[1]
    names = [case.name for case in policy_cases()]
    assert len(names) == len(set(names))
    assert {"power_grid_on", "power_grid_below"} <= set(names)
    shipped = [
        path.parent.name
        for path in root.glob("domainpacks/*/policy.yaml")
        if yaml.safe_load(path.read_text(encoding="utf-8")).get("rules")
    ]
    assert {name.rpartition("_")[0] for name in names} == set(shipped)

    (tmp_path / "domainpacks/empty").mkdir(parents=True)
    (tmp_path / "domainpacks/empty/policy.yaml").write_text("rules: []\n")
    assert policy_cases(tmp_path) == []


@pytest.mark.parametrize(
    ("output", "code", "tlc", "states", "fault"),
    [
        (PRISM, 0, False, 4, ""),
        (TLC, 0, True, 4, ""),
        (PRISM, 0, False, 5, "4 states, the runtime reaches 5"),
        (TLC, 0, True, 3, "4 states, the runtime reaches 3"),
        (PRISM.replace("true", "false"), 0, False, 4, "exit code 0: "),
        ("Result: true", 0, True, 4, "no number of states in the output"),
        (
            'Error: Syntax error ("=", line 9, column 10).',
            1,
            False,
            4,
            'exit code 1: Error: Syntax error ("=", line 9, column 10).',
        ),
        ("Error: Invariant Safety is violated.", 12, True, None, ""),
        ("\nResult: false\n", 0, False, None, ""),
        (PRISM, 0, False, None, "the token bound was not reported"),
        (TLC, 0, True, None, "the token bound was not reported"),
    ],
)
def test_an_answer_is_judged_by_its_states(
    output: str, code: int, tlc: bool, states: int | None, fault: str
) -> None:
    """A checker that accepts the model but finds other states has not passed."""
    assert judge(output, code, tlc=tlc, states=states) == fault


def test_the_lane_fails_without_its_checkers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A lane that checked nothing must not look like one that passed."""
    monkeypatch.setenv("PATH", str(tmp_path))
    assert main() == 2
    assert capsys.readouterr().err == "not on the path: prism, tlc\n"
