# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — bounds of a binding on the actions of a run, tests

"""The ``value_alignment`` bounds of a binding act in every run.

All 36 packs had them and the pages called them a hard envelope, but no run applied
them. Taken as they stood they would have refused every decrease of a knob, because
they went from zero upwards; the packs now bound the size of a step.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner

from scpn_phase_orchestrator.actuation.mapper import ControlAction
from scpn_phase_orchestrator.binding import load_binding_spec
from scpn_phase_orchestrator.runtime.audit_logger import AuditLogger
from scpn_phase_orchestrator.runtime.cli import main
from scpn_phase_orchestrator.runtime.simulation import simulate
from scpn_phase_orchestrator.supervisor.action_bounds import ActionBounds, refused_rules
from scpn_phase_orchestrator.supervisor.policy_rules import load_policy_rules

ROOT = Path(__file__).resolve().parents[1]
PACKS = sorted((ROOT / "domainpacks").glob("*/binding_spec.yaml"))
BIO = ROOT / "domainpacks" / "bio_stub"


def _action(knob: str, value: float, scope: str = "global") -> ControlAction:
    """Return an action of a knob."""
    return ControlAction(
        knob=knob, scope=scope, value=value, ttl_s=1.0, justification="t"
    )


def _pack(folder: Path, largest_k: float | None) -> Path:
    """Write the pack ``bio_stub``, whose supervisor raises K, with a bound on K."""
    data: dict[str, Any] = yaml.safe_load(
        (BIO / "binding_spec.yaml").read_text("utf-8")
    )
    data["value_alignment"] = {
        "minimum_score": 0.99,
        "constraints": [{"name": "k", "knob": "K", "max_abs_value": largest_k}],
    }
    if largest_k is None:
        del data["value_alignment"]
    path = folder / "binding_spec.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_a_run_refuses_what_lies_outside_and_records_it(tmp_path: Path) -> None:
    """The refused step does not act, and the log says which bound it broke."""
    log = tmp_path / "audit.jsonl"
    logger = AuditLogger(str(log))
    free = simulate(load_binding_spec(_pack(tmp_path, None)), steps=60)
    spec = load_binding_spec(_pack(tmp_path, 0.001))

    bounded = simulate(spec, steps=60, audit_logger=logger)
    logger.close()

    assert free.action_total > 0
    assert (free.action_bound_refusals, free.lowest_alignment_score) == (0, None)
    assert bounded.action_total == 0
    assert bounded.action_bound_refusals > 0
    assert bounded.lowest_alignment_score == 0.0
    records = [json.loads(line) for line in log.read_text("utf-8").splitlines()]
    refusals = [r for r in records if r.get("event") == "value_alignment_refusal"]
    assert refusals
    (violation,) = refusals[0]["decision"]["violations"]
    assert violation["constraint"] == "k"


def test_the_score_is_recorded_and_refuses_nothing(tmp_path: Path) -> None:
    """A careful step scores below the minimum of the policy and still acts."""
    spec = load_binding_spec(_pack(tmp_path, 1.2))

    result = simulate(spec, steps=60)

    assert result.action_total > 0
    assert result.action_bound_refusals == 0
    assert result.lowest_alignment_score is not None
    assert result.lowest_alignment_score < 0.99
    assert result.to_record()["action_bound_refusals"] == 0


def test_only_the_action_outside_is_refused(tmp_path: Path) -> None:
    """The others of the same step pass in their order."""
    bounds = ActionBounds(load_binding_spec(_pack(tmp_path, 0.1)))
    actions = [_action("zeta", 5.0), _action("K", -0.2), _action("K", -0.1)]

    assert bounds.admit(actions, step=7) == [actions[0], actions[2]]
    assert bounds.refused == 1
    assert [step for step, _ in bounds.refusals] == [7]
    assert bounds.admit([], step=8) == []


@pytest.mark.parametrize("path", PACKS, ids=lambda path: path.parent.name)
def test_the_bounds_of_a_pack_admit_a_decrease_and_its_own_rules(path: Path) -> None:
    """A bound that refused every decrease would switch a protective rule off."""
    spec = load_binding_spec(path)
    decreases = [_action("K", -0.03), _action("zeta", -0.01), _action("alpha", -0.01)]

    assert ActionBounds(spec).admit(decreases, step=0) == decreases
    policy = path.with_name("policy.yaml")
    rules = load_policy_rules(policy) if policy.exists() else []
    assert refused_rules(spec, rules) == []


def test_the_check_names_a_rule_that_the_bounds_always_refuse(tmp_path: Path) -> None:
    """The binding is valid, but the rule would never act."""
    path = _pack(tmp_path, 0.1)
    policy = {
        "rules": [
            {
                "name": "jump",
                "regime": ["DEGRADED"],
                "condition": {"metric": "R", "layer": 0, "op": "<", "threshold": 0.5},
                "action": {"knob": "K", "scope": "global", "value": 0.5, "ttl_s": 1.0},
            }
        ]
    }
    (tmp_path / "policy.yaml").write_text(yaml.safe_dump(policy), encoding="utf-8")

    result = CliRunner().invoke(main, ["validate", str(path)])

    assert result.exit_code == 0, result.output
    assert "NOTE: policy rule 'jump' asks for K 0.5 at global" in result.output
