# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Exported models in the real PRISM and TLC

"""Give the PRISM and TLA+ exports to the real checkers and compare the states.

Every case is exported, packaged and written to its own directory, and the
commands that the package records are run there. The number of states that the
checker finds must be the number that the runtime reaches: for a protocol net
every marking, for a policy every combination of rule counters.

``prism`` and ``tlc`` must be on the path; ``tlc`` starts ``tlc2.TLC`` from
``tla2tools.jar`` with its own arguments.
"""

from __future__ import annotations

import operator
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import chain
from math import prod
from pathlib import Path
from typing import Final

from scpn_phase_orchestrator.supervisor.formal import export_petri_net_to_prism
from scpn_phase_orchestrator.supervisor.formal_export import (
    FormalSafetyProperty,
    PrismExport,
    TLAExport,
    build_formal_verification_package,
    export_petri_net_prism,
    export_petri_net_tla,
    export_policy_rules_prism,
    export_policy_rules_tla,
    formal_package_files,
)
from scpn_phase_orchestrator.supervisor.petri_net import (
    Arc,
    Marking,
    PetriNet,
    Place,
    Transition,
    parse_guard,
)
from scpn_phase_orchestrator.supervisor.policy_rules import (
    CompoundCondition,
    PolicyCondition,
    PolicyRule,
    load_policy_rules,
)

ROOT: Final = Path(__file__).resolve().parents[1]
PRISM_STATES: Final = re.compile(r"^States:\s+(\d+) ", re.MULTILINE)
TLC_STATES: Final = re.compile(r", (\d+) distinct states found, 0 states left")
COMPARE: Final[dict[str, Callable[[float, float], bool]]] = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
}


@dataclass(frozen=True)
class ExportCase:
    """One model in both languages with the states that the runtime reaches."""

    name: str
    artefacts: Mapping[str, PrismExport | TLAExport]
    states: Mapping[str, int]
    metrics: Mapping[str, float] = field(default_factory=dict)
    regime: str | None = None
    holds: bool = True


def _net(*steps: tuple[str, str, str, str | None]) -> PetriNet:
    """Return a net from ``(name, inputs, outputs, guard)`` with ``2*a`` arcs."""

    def arcs(text: str) -> list[Arc]:
        """Read arcs such as ``2*fuel,go``."""
        parts = [part.rpartition("*") for part in text.split(",")]
        return [Arc(name, int(weight or 1)) for weight, _, name in parts]

    transitions = [
        Transition(
            name, arcs(source), arcs(target), parse_guard(guard) if guard else None
        )
        for name, source, target, guard in steps
    ]
    places = dict.fromkeys(
        arc.place for item in transitions for arc in chain(item.inputs, item.outputs)
    )
    return PetriNet([Place(name) for name in places], transitions)


def reachable_markings(
    net: PetriNet, marking: Marking, metrics: dict[str, float], *, first_only: bool
) -> int:
    """Count the markings of the runtime net.

    ``first_only`` follows the runtime, which fires the first enabled
    transition; otherwise any enabled one may fire.
    """
    places = sorted(net.place_names)
    seen: set[tuple[int, ...]] = set()
    waiting = [marking]
    while waiting:
        current = waiting.pop()
        key = tuple(current[place] for place in places)
        if key in seen:
            continue
        seen.add(key)
        enabled = net.enabled(current, metrics)
        waiting.extend(
            net.fire(current, item) for item in (enabled[:1] if first_only else enabled)
        )
    return len(seen)


def _conditions(rule: PolicyRule) -> list[PolicyCondition]:
    """Return the single comparisons of a rule."""
    condition = rule.condition
    if isinstance(condition, CompoundCondition):
        return list(condition.conditions)
    return [condition]


def _metric(condition: PolicyCondition) -> str:
    """Return the name that an export gives to the metric of a comparison."""
    layer = "" if condition.layer is None else f".{condition.layer}"
    return f"{condition.metric}{layer}"


def counter_states(
    rules: list[PolicyRule], metrics: Mapping[str, float], regime: str
) -> int:
    """Count the values that the fire counters of the active rules can take."""

    def active(rule: PolicyRule) -> bool:
        """Tell whether the rule may fire in this scenario."""
        decisions = [
            COMPARE[item.op](metrics[_metric(item)], item.threshold)
            for item in _conditions(rule)
        ]
        either = getattr(rule.condition, "logic", "AND").upper() == "OR"
        met = any(decisions) if either else all(decisions)
        return met and regime in {name.upper() for name in rule.regimes}

    return prod(max(1, rule.max_fires) + 1 for rule in rules if active(rule))


def protocol_cases() -> list[ExportCase]:
    """Return nets that use what a checker is strict about."""
    launch = _net(
        ("start", "warmup", "nominal", "stability_proxy > 0.6"),
        ("wind_down", "nominal", "cooldown", "R_0 < 0.3"),
        ("finish", "cooldown", "done", None),
    )
    words = _net(
        ("go", "init", "module", "R > -0.5"),
        ("Next", "module", "Init", None),
        ("label", "Init", "E", None),
    )
    generated = _net(("go", "a", "Active_a", "a > 0.5"), ("a", "Active_a", "b", None))
    broken = _net(("go\n====", "two\nlines", "b", "R == 0.5"))
    shared = _net(
        ("split", "2*a", "b,c", None),
        ("left", "b", "a", None),
        ("right", "c", "a", None),
        ("skip", "a", "c", None),
    )
    grows = _net(("grow", "a", "a,b", None))
    listed: list[tuple[str, PetriNet, dict[str, int], dict[str, float]]] = [
        ("launch", launch, {"warmup": 1}, {"stability_proxy": 0.7, "R_0": 0.1}),
        ("launch_waits", launch, {"warmup": 1}, {"stability_proxy": 0.7, "R_0": 0.3}),
        ("reserved_words", words, {"init": 2}, {"R": -0.4}),
        ("generated_names", generated, {"a": 1}, {"a": 0.6}),
        ("line_breaks", broken, {"two\nlines": 1}, {"R": 0.5}),
        ("line_breaks_wait", broken, {"two\nlines": 1}, {"R": 0.50001}),
        ("shared_tokens", shared, {"a": 4}, {}),
        ("unbounded", grows, {"a": 1}, {}),
    ]
    return [_protocol_case(*item) for item in listed]


def _protocol_case(
    name: str, net: PetriNet, tokens: dict[str, int], metrics: dict[str, float]
) -> ExportCase:
    """Export a net in both languages and with the priority of the runtime."""
    marking = Marking(tokens)
    prism = export_petri_net_prism(net, marking)
    artefacts: dict[str, PrismExport | TLAExport] = {
        "net": prism,
        "net_tla": export_petri_net_tla(net, marking),
        "net_first": PrismExport(
            export_petri_net_to_prism(net, marking), {}, prism.metric_names, {}
        ),
    }
    if name == "unbounded":
        return ExportCase(name, artefacts, {}, metrics, holds=False)
    every = reachable_markings(net, marking, metrics, first_only=False)
    first = reachable_markings(net, marking, metrics, first_only=True)
    states = {"net": every, "net_tla": every, "net_first": first}
    return ExportCase(name, artefacts, states, metrics)


def policy_cases(root: Path = ROOT) -> list[ExportCase]:
    """Return the shipped policies, on their thresholds and just below."""
    cases = []
    for path in sorted(root.glob("domainpacks/*/policy.yaml")):
        rules = load_policy_rules(path)
        if not rules:
            continue
        artefacts: dict[str, PrismExport | TLAExport] = {
            "policy": export_policy_rules_prism(rules),
            "policy_tla": export_policy_rules_tla(rules),
        }
        regime = rules[0].regimes[0].upper()
        for suffix, shift in (("on", 0.0), ("below", -0.01)):
            metrics = {
                _metric(item): item.threshold + shift
                for rule in reversed(rules)
                for item in reversed(_conditions(rule))
            }
            count = counter_states(rules, metrics, regime)
            states = dict.fromkeys(artefacts, count)
            name = f"{path.parent.name}_{suffix}"
            cases.append(ExportCase(name, artefacts, states, metrics, regime))
    return cases


def judge(output: str, code: int, *, tlc: bool, states: int | None) -> str:
    """Return what is wrong with the answer of a checker, or nothing.

    ``states`` is ``None`` for a net without a bound, which both must report.
    """
    if states is None:
        if tlc:
            reported = "Invariant Safety is violated" in output
        else:
            reported = code == 0 and "\nResult: false" in output
        return "" if reported else "the token bound was not reported"
    if code != 0 or (not tlc and "\nResult: true" not in output):
        errors = [line for line in output.splitlines() if "rror" in line]
        return f"exit code {code}: {' '.join(errors[:3])}"
    found = (TLC_STATES if tlc else PRISM_STATES).search(output)
    if found is None:
        return "no number of states in the output"
    if int(found.group(1)) != states:
        return f"{found.group(1)} states, the runtime reaches {states}"
    return ""


def run_case(case: ExportCase) -> list[str]:
    """Run the recorded commands of a case and return the faults."""
    properties = [
        FormalSafetyProperty(name, name, "tlc", "Safety")
        if isinstance(export, TLAExport)
        else FormalSafetyProperty(
            name,
            name,
            "prism",
            'P>=1 [ G !"token_bound_blocks" ]'
            if export.place_names or name == "net_first"
            else "P>=0 [ F true ]",
        )
        for name, export in case.artefacts.items()
    ]
    package = build_formal_verification_package(
        case.artefacts, properties, metrics=case.metrics, regime=case.regime
    )
    faults = []
    with tempfile.TemporaryDirectory(prefix="spo-exports-") as folder:
        for filename, text in formal_package_files(case.artefacts, package).items():
            (Path(folder) / filename).write_text(text, encoding="utf-8")
        for command in package.checker_commands:
            done = subprocess.run(
                command.command,
                cwd=folder,
                check=False,
                capture_output=True,
                text=True,
                timeout=300,
            )
            fault = judge(
                done.stdout + done.stderr,
                done.returncode,
                tlc=command.checker == "tlc",
                states=case.states[command.artifact_name] if case.holds else None,
            )
            if fault:
                faults.append(f"{case.name}, {command.artifact_name}: {fault}")
    return faults


def main() -> int:
    """Check every case and return the exit code."""
    missing = [name for name in ("prism", "tlc") if shutil.which(name) is None]
    if missing:
        print(f"not on the path: {', '.join(missing)}", file=sys.stderr)
        return 2
    cases = [*protocol_cases(), *policy_cases()]
    with ThreadPoolExecutor(max_workers=4) as pool:
        faults = [fault for found in pool.map(run_case, cases) for fault in found]
    for fault in faults:
        print(fault, file=sys.stderr)
    print(f"{len(cases)} exported models, {len(faults)} faults")
    return 1 if faults else 0


if __name__ == "__main__":
    raise SystemExit(main())
