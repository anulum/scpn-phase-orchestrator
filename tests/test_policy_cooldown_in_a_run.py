# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — a rule with a cooldown fires again in a run
"""A rule with a cooldown fires again, in a run and in the dry run of its log.

The engine has a clock of its own for the cooldown. Only the dry run moved it, so
in a simulation and in the scripts of the domain packs such a rule fired once and
never again. The dry run moved it by one second for each recorded step, whatever
the time step of the run was, and evaluated the rules in every step instead of in
every control period.
"""

from __future__ import annotations

import ast
import runpy
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml

from scpn_phase_orchestrator.binding import load_binding_spec
from scpn_phase_orchestrator.binding.types import AmplitudeSpec
from scpn_phase_orchestrator.runtime.audit_logger import AuditLogger
from scpn_phase_orchestrator.runtime.replay import ReplayEngine
from scpn_phase_orchestrator.runtime.simulation import simulate
from scpn_phase_orchestrator.supervisor.policy_diagnostics import (
    PolicyDryRunReport,
    dry_run_policy_rules,
)
from scpn_phase_orchestrator.supervisor.policy_rules import load_policy_rules

_PACKS = Path(__file__).resolve().parents[1] / "domainpacks"
_SCRIPTS = sorted(
    path.parent.name
    for path in _PACKS.glob("*/run.py")
    if "PolicyEngine(" in path.read_text(encoding="utf-8")
)
_ALL = ["NOMINAL", "DEGRADED", "CRITICAL", "RECOVERY"]


def _rule(name: str, metric: str = "stability_proxy", **fields: Any) -> dict[str, Any]:
    """Return a rule that fires whenever its metric is not negative."""
    condition = {"metric": metric, "op": ">=", "threshold": 0.0}
    condition |= fields.pop("condition", {})
    action = {"knob": "K", "scope": "global", "value": 0.001, "ttl_s": 1.0}
    return {
        "name": name,
        "regime": _ALL,
        "condition": condition,
        "action": action,
        **fields,
    }


def _write_policy(folder: Path, rules: list[dict[str, Any]]) -> Path:
    """Write the rules as the policy of a pack."""
    path = folder / "policy.yaml"
    path.write_text(yaml.safe_dump({"rules": rules}), encoding="utf-8")
    return path


def _run(
    tmp_path: Path,
    rules: list[dict[str, Any]],
    *,
    amplitude: bool = False,
    steps: int = 200,
) -> tuple[dict[str, list[int]], PolicyDryRunReport]:
    """Return the steps in which each rule fired in a run, and the dry run."""
    pack = tmp_path / "pack"
    shutil.copytree(_PACKS / "power_safety_nchannel", pack)
    policy = _write_policy(pack, rules)
    path = pack / "binding_spec.yaml"
    spec = load_binding_spec(path)
    if amplitude:
        spec = replace(spec, amplitude=AmplitudeSpec(mu=1.0, epsilon=1.0))
    log = tmp_path / "audit.jsonl"
    with AuditLogger(log) as logger:
        simulate(spec, steps=steps, seed=3, binding_spec_path=path, audit_logger=logger)
    entries = ReplayEngine(log).load()
    fired: dict[str, list[int]] = {rule["name"]: [] for rule in rules}
    for entry in entries:
        for action in entry.get("actions", []):
            name = action["justification"].removeprefix("policy rule: ")
            if name in fired:
                fired[name].append(entry["step"])
    report = dry_run_policy_rules(
        load_policy_rules(policy),
        entries,
        good_layers=list(spec.objectives.good_layers),
        bad_layers=list(spec.objectives.bad_layers),
    )
    return fired, report


def _dry_steps(report: PolicyDryRunReport, name: str) -> list[int]:
    """Return the steps in which the dry run lets a rule fire."""
    return [step.step for step in report.step_reports if name in step.fired_rules]


def test_a_rule_fires_again_when_its_cooldown_is_over(tmp_path: Path) -> None:
    """The simulation moves the clock of the rules by its control period."""
    # The pack evaluates its policy every 0.2 s, which is every tenth step.
    fired, _ = _run(
        tmp_path,
        [
            _rule("always"),
            _rule("half", cooldown_s=0.5),
            _rule("six_tenths", cooldown_s=0.6),
            _rule("twice", cooldown_s=0.6, max_fires=2),
            _rule("longer_than_the_run", cooldown_s=60.0),
        ],
    )
    assert fired == {
        "always": list(range(0, 200, 10)),
        "half": list(range(0, 200, 30)),
        "six_tenths": list(range(0, 200, 30)),
        "twice": [0, 30],
        "longer_than_the_run": [0],
    }


@pytest.mark.parametrize("amplitude", [False, True])
def test_the_dry_run_of_a_log_repeats_the_run(tmp_path: Path, amplitude: bool) -> None:
    """Interval, clock, regime and metrics of the dry run are those of the run."""
    rules = [
        _rule("cooled", cooldown_s=0.5),
        _rule("only_nominal", cooldown_s=0.3) | {"regime": ["NOMINAL"]},
        _rule("not_nominal") | {"regime": ["DEGRADED", "CRITICAL", "RECOVERY"]},
        _rule("amplitude", "mean_amplitude", condition={"threshold": 0.5}),
        _rule(
            "layer_amplitude",
            "mean_amplitude_layer",
            condition={"layer": 1, "threshold": 0.5},
        ),
        _rule(
            "spread",
            "amplitude_spread",
            condition={"layer": 0, "op": ">", "threshold": 0.0},
        ),
    ]
    fired, report = _run(tmp_path, rules, amplitude=amplitude)
    assert {name: _dry_steps(report, name) for name in fired} == fired
    assert report.fire_counts == {name: len(steps) for name, steps in fired.items()}
    assert report.unrecorded_metrics == ()
    assert report.steps == 20
    assert fired["cooled"]
    assert fired["only_nominal"] or fired["not_nominal"]
    assert bool(fired["amplitude"]) is amplitude
    assert bool(fired["layer_amplitude"]) is amplitude


@pytest.mark.parametrize("name", ["minimal_domain", "autonomous_vehicles"])
def test_the_script_of_a_pack_moves_the_clock(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A cooldown that is over at once differs from a single firing."""
    output: list[str] = []
    for limits in ({"max_fires": 1}, {"cooldown_s": 1e-9}):
        pack = tmp_path / f"{name}_{len(output)}"
        shutil.copytree(_PACKS / name, pack)
        rule = _rule("probe", **limits)
        rule["action"] |= {"knob": "zeta", "value": 0.05}
        _write_policy(pack, [rule])
        runpy.run_path(str(pack / "run.py"), run_name="__main__")
        output.append(capsys.readouterr().out)
    assert output[0] != output[1]


def _moves_the_clock_after_each_evaluation(source: str) -> bool:
    """Whether each block that evaluates the policy then moves its clock."""
    found = False
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.If):
            continue
        calls = [
            call.func.attr
            for statement in node.body
            for call in ast.walk(statement)
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "policy_engine"
        ]
        if "evaluate" in calls:
            found = True
            if calls != ["evaluate", "advance_clock"]:
                return False
    return found


def test_all_scripts_of_the_packs_move_the_clock() -> None:
    """Every script moves the clock once after each evaluation."""
    assert len(_SCRIPTS) == 23
    standing = [
        name
        for name in _SCRIPTS
        if not _moves_the_clock_after_each_evaluation(
            (_PACKS / name / "run.py").read_text(encoding="utf-8")
        )
    ]
    assert standing == []
