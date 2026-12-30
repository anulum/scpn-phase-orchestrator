# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Policy rule dry-run diagnostics

"""Offline policy-rule dry-run diagnostics over audit-log style entries.

The dry-run path reconstructs reduced ``UPDEState`` snapshots, evaluates policy
rules without applying actions, tracks rule/action fire counts, and reports
unreachable rules, overlapping rule firings, and action collisions. The header
of the log gives the time step and the steps from one evaluation of the policy to
the next, so that cooldowns and fire limits work as in the run. Only local
``PolicyEngine`` objects change; the dry run never touches runtime supervisor or
actuation state.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from scpn_phase_orchestrator.supervisor.policy_rules import (
    CompoundCondition,
    PolicyEngine,
    PolicyRule,
)
from scpn_phase_orchestrator.supervisor.regimes import Regime
from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState

__all__ = [
    "PolicyDryRunReport",
    "PolicyDryRunStep",
    "dry_run_policy_rules",
]


@dataclass(frozen=True)
class PolicyDryRunStep:
    """One audit step and the policy rules that fired on it."""

    step: int
    regime: str
    fired_rules: tuple[str, ...]
    actions: tuple[str, ...]


@dataclass(frozen=True)
class PolicyDryRunReport:
    """Summary of replayed policy behaviour over an audit log.

    ``unrecorded_metrics`` names the metrics that a rule reads and at least one
    replayed step does not record. The dry run takes them as zero, so what it says
    about these rules is not evidence.
    """

    steps: int
    rules: tuple[str, ...]
    fire_counts: dict[str, int]
    action_counts: dict[str, int]
    unreachable_rules: tuple[str, ...]
    overlapping_steps: tuple[int, ...]
    action_collision_steps: tuple[int, ...]
    step_reports: tuple[PolicyDryRunStep, ...]
    unrecorded_metrics: tuple[str, ...] = ()


# Where a log keeps the metric of a condition: the key in the entry or in its
# ``metrics``, or the key in each layer and the list with one value per layer.
_GLOBAL_METRICS = {
    "stability_proxy": "stability",
    "mean_amplitude": "mean_amplitude",
    "pac_max": "pac_max",
    "subcritical_fraction": "subcritical_fraction",
    "boundary_violation_count": "boundary_violation_count",
    "imprint_mean": "imprint_mean",
}
_LAYER_METRICS = {
    "mean_amplitude_layer": ("mean_amplitude", "layer_mean_amplitude"),
    "amplitude_spread": ("amplitude_spread", "layer_amplitude_spread"),
}


def _regime_from_entry(entry: dict[str, Any]) -> Regime:
    """Return the regime that the rules saw in the step of an audit-log entry."""
    raw = str(entry.get("control_regime", entry.get("regime", "nominal"))).lower()
    for regime in Regime:
        if regime.value == raw or regime.name.lower() == raw:
            return regime
    return Regime.NOMINAL


def _state_from_entry(entry: dict[str, Any]) -> UPDEState:
    """Return the state recorded in an audit-log entry."""
    entry = _metrics(entry) | entry
    raw_layers = entry.get("layers", [])
    layers = []
    for index, raw_layer in enumerate(raw_layers):
        layer = raw_layer if isinstance(raw_layer, dict) else {}
        for key, values in _LAYER_METRICS.values():
            recorded = entry.get(values)
            if key not in layer and isinstance(recorded, list) and recorded[index:]:
                layer = {**layer, key: recorded[index]}
        layers.append(
            LayerState(
                R=float(layer.get("R", 0.0)),
                psi=float(layer.get("psi", 0.0)),
                mean_amplitude=float(layer.get("mean_amplitude", 0.0)),
                amplitude_spread=float(layer.get("amplitude_spread", 0.0)),
            )
        )
    return UPDEState(
        layers=layers,
        cross_layer_alignment=np.zeros((len(layers), len(layers))),
        stability_proxy=float(entry.get("stability", 0.0)),
        regime_id=str(entry.get("regime", "nominal")),
        mean_amplitude=float(entry.get("mean_amplitude", 0.0)),
        pac_max=None if entry.get("pac_max") is None else float(entry["pac_max"]),
        subcritical_fraction=float(entry.get("subcritical_fraction", 0.0)),
        boundary_violation_count=int(entry.get("boundary_violation_count", 0)),
        imprint_mean=float(entry.get("imprint_mean", 0.0)),
    )


def _rule_name_from_justification(justification: str) -> str:
    """Return the rule name parsed from a justification string."""
    prefix = "policy rule: "
    if justification.startswith(prefix):
        return justification[len(prefix) :]
    return justification or "<unknown>"


def _metrics(entry: dict[str, Any]) -> dict[str, Any]:
    """Return the metrics that an audit-log entry records beside its layers."""
    metrics = entry.get("metrics")
    return metrics if isinstance(metrics, dict) else {}


def _positive(header: dict[str, Any], key: str, default: float) -> float:
    """Return a positive number from the header of a log."""
    value = header.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0:
        raise ValueError(f"audit header: {key} must be a positive number")
    return float(value)


def _evaluations(
    entries: list[dict[str, Any]],
) -> Iterator[tuple[int, dict[str, Any], float | None]]:
    """Yield the steps in which a run evaluates its policy.

    Each comes with the seconds since the evaluation before it, or ``None`` if it
    is the first one of a run. A header starts a run, and so does a step number
    that does not rise. Without a header every recorded step counts, and one step
    is one second.
    """
    period, interval = 1.0, 1
    previous: int | None = None
    for entry in entries:
        if entry.get("header") is True:
            period = _positive(entry, "dt", 1.0)
            interval = max(1, round(_positive(entry, "control_interval", 1.0)))
            previous = None
        if "step" not in entry or "layers" not in entry:
            continue
        step = int(entry["step"])
        if step % interval:
            continue
        elapsed = None if previous is None else (step - previous) * period
        yield step, entry, elapsed if elapsed is not None and elapsed > 0 else None
        previous = step


def _unrecorded_metrics(
    rules: list[PolicyRule], entries: list[dict[str, Any]]
) -> tuple[str, ...]:
    """Name the metrics of the rules that some of the replayed steps lack."""
    used = {
        condition.metric
        for rule in rules
        for condition in (
            rule.condition.conditions
            if isinstance(rule.condition, CompoundCondition)
            else [rule.condition]
        )
    }
    missing = set()
    for entry in entries:
        recorded = _metrics(entry) | entry
        layers = [x for x in entry["layers"] if isinstance(x, dict)]
        for metric in used:
            if metric in _GLOBAL_METRICS:
                found = _GLOBAL_METRICS[metric] in recorded
            elif metric in _LAYER_METRICS:
                key, values = _LAYER_METRICS[metric]
                found = values in recorded or all(key in layer for layer in layers)
            else:
                found = all("R" in layer for layer in layers)
            if not found:
                missing.add(metric)
    return tuple(sorted(missing))


def dry_run_policy_rules(
    rules: list[PolicyRule],
    entries: list[dict[str, Any]],
    *,
    good_layers: list[int],
    bad_layers: list[int],
) -> PolicyDryRunReport:
    """Replay policy rules over audit steps without applying actuation.

    Parameters
    ----------
    rules : list[PolicyRule]
        The policy rules to evaluate.
    entries : list[dict[str, Any]]
        Entries of an audit log. A header sets the time step (``dt``) and the
        steps between two evaluations (``control_interval``); without one, every
        step entry is evaluated and one step counts as one second.
    good_layers : list[int]
        Indices of the maintain (good) layers.
    bad_layers : list[int]
        Indices of the suppress (bad) layers.

    Returns
    -------
    PolicyDryRunReport
        The policy dry-run report. For the log of a simulation and the policy of
        that run, the rules fire in the steps in which they fired there.

    Raises
    ------
    ValueError
        If an entry holds a value that is no number, or the header a time step
        or an interval that is not positive.
    """
    engine = PolicyEngine(rules)
    rule_names = tuple(rule.name for rule in rules)
    fire_counts = dict.fromkeys(rule_names, 0)
    action_counts: dict[str, int] = {}
    step_reports: list[PolicyDryRunStep] = []
    overlapping_steps: list[int] = []
    action_collision_steps: list[int] = []

    replayed: list[dict[str, Any]] = []

    for step_no, entry, elapsed in _evaluations(entries):
        replayed.append(entry)
        if elapsed is None:
            engine = PolicyEngine(rules)
        else:
            engine.advance_clock(elapsed)
        regime = _regime_from_entry(entry)
        state = _state_from_entry(entry)
        actions = engine.evaluate(regime, state, good_layers, bad_layers)
        fired_rules = tuple(
            _rule_name_from_justification(action.justification) for action in actions
        )
        distinct_rules = tuple(dict.fromkeys(fired_rules))
        if len(distinct_rules) > 1:
            overlapping_steps.append(step_no)

        action_keys = tuple(f"{action.knob}:{action.scope}" for action in actions)
        if len(set(action_keys)) < len(action_keys):
            action_collision_steps.append(step_no)
        for rule_name in distinct_rules:
            fire_counts[rule_name] = fire_counts.get(rule_name, 0) + 1
        for action_key in action_keys:
            action_counts[action_key] = action_counts.get(action_key, 0) + 1

        step_reports.append(
            PolicyDryRunStep(
                step=step_no,
                regime=regime.value,
                fired_rules=distinct_rules,
                actions=action_keys,
            )
        )

    unreachable = tuple(name for name in rule_names if fire_counts.get(name, 0) == 0)
    return PolicyDryRunReport(
        steps=len(step_reports),
        rules=rule_names,
        fire_counts=fire_counts,
        action_counts=action_counts,
        unreachable_rules=unreachable,
        overlapping_steps=tuple(overlapping_steps),
        action_collision_steps=tuple(action_collision_steps),
        step_reports=tuple(step_reports),
        unrecorded_metrics=_unrecorded_metrics(rules, replayed),
    )
