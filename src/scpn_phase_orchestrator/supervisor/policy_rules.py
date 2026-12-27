# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Policy rule definitions

"""Policy DSL records, loaders, STL monitors, and bounded rule evaluation.

This module validates policy conditions, compound logic, action declarations,
cooldowns, max-fire limits, and STL monitor specifications before evaluation.
``PolicyEngine`` returns ``ControlAction`` proposals when regime and metric
conditions match, while loaders cap rule, condition, and action counts. Policy
evaluation is local and does not apply actuation.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
from typing import Any, NoReturn

from scpn_phase_orchestrator.actuation.mapper import ControlAction
from scpn_phase_orchestrator.binding.types import VALID_KNOBS
from scpn_phase_orchestrator.monitor.stl import (
    STLMonitor,
    STLMonitoringAutomaton,
    STLTraceResult,
    synthesise_stl_monitoring_automaton,
)
from scpn_phase_orchestrator.supervisor.regimes import Regime
from scpn_phase_orchestrator.upde.metrics import UPDEState

__all__ = [
    "PolicyCondition",
    "CompoundCondition",
    "PolicyAction",
    "PolicyRule",
    "PolicySTLAutomaton",
    "PolicySTLResult",
    "PolicySTLSpec",
    "PolicyEngine",
    "synthesise_policy_stl_automata",
    "synthesize_policy_stl_automata",
    "evaluate_policy_stl_specs",
    "load_policy_rules",
    "load_policy_stl_specs",
]

_OPS = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
}

_MAX_POLICY_RULES = 1000
_MAX_CONDITIONS_PER_RULE = 32
_MAX_ACTIONS_PER_RULE = 32


def _compound_logic(logic: str) -> str:
    """Return the compound logic operator joining conditions."""
    if not isinstance(logic, str):
        _policy_error("rule.logic must be a string")
    normalised = logic.upper()
    if normalised not in ("AND", "OR"):
        _policy_error("rule.logic must be AND or OR")
    return normalised


@dataclass(frozen=True)
class PolicyCondition:
    """List the metric names known to the policy DSL.

    Known metrics: R, R_good, R_bad, stability_proxy, pac_max, mean_amplitude,
    subcritical_fraction, amplitude_spread (per-layer), mean_amplitude_layer
    (per-layer).
    """

    metric: str
    layer: int | None
    op: str
    threshold: float


@dataclass(frozen=True)
class CompoundCondition:
    """AND/OR combinator over multiple PolicyConditions."""

    conditions: list[PolicyCondition]
    logic: str = "AND"  # "AND" or "OR"


@dataclass(frozen=True)
class PolicyAction:
    """Action emitted by a policy rule: knob, scope, target value, and TTL."""

    knob: str
    scope: str
    value: float
    ttl_s: float


@dataclass(frozen=True)
class PolicyRule:
    """Named rule: fires actions when regime and condition match."""

    name: str
    regimes: list[str]
    condition: PolicyCondition | CompoundCondition
    actions: list[PolicyAction]
    cooldown_s: float = 0.0
    max_fires: int = 0  # 0 = unlimited


@dataclass(frozen=True)
class PolicySTLSpec:
    """Named STL monitor declared by the policy DSL."""

    name: str
    spec: str
    severity: str = "soft"


@dataclass(frozen=True)
class PolicySTLResult:
    """Policy-level STL result with monitor name and severity."""

    name: str
    severity: str
    result: STLTraceResult

    def to_audit_record(self) -> dict[str, object]:
        """Return a JSON-safe policy STL audit record.

        Returns
        -------
        dict[str, object]
            Return a JSON-safe policy STL audit record.
        """
        payload = self.result.to_audit_record()
        payload["name"] = self.name
        payload["severity"] = self.severity
        return payload


@dataclass(frozen=True)
class PolicySTLAutomaton:
    """Policy-level synthesized STL automaton with monitor name and severity."""

    name: str
    severity: str
    automaton: STLMonitoringAutomaton

    def to_audit_record(self) -> dict[str, object]:
        """Return a JSON-safe policy STL automaton audit record.

        Returns
        -------
        dict[str, object]
            Return a JSON-safe policy STL automaton audit record.
        """
        payload = self.automaton.to_audit_record()
        payload["name"] = self.name
        payload["severity"] = self.severity
        return payload


# The clock is a sum of steps: three steps of 0.2 s end a cooldown of 0.6 s
# although their sum can be a few rounding errors short of it.
_COOLDOWN_REACHED = 1.0 - 1e-6


class PolicyEngine:
    """Evaluate domainpack policy rules against current state.

    The engine has a clock of its own for the cooldown of the rules. Whoever
    evaluates the rules moves it with ``advance_clock``; while it stands still, a
    rule with a cooldown fires once and not again. It counts the firings by the
    name of the rule, so two rules cannot share one.
    """

    def __init__(self, rules: list[PolicyRule]) -> None:
        if not isinstance(rules, list) or not rules:
            raise ValueError("rules must be a non-empty list of PolicyRule objects")
        if not all(isinstance(rule, PolicyRule) for rule in rules):
            raise ValueError("rules must contain only PolicyRule objects")
        _require_unique_names(rules)
        self._rules = list(rules)
        self._fire_counts: dict[str, int] = {}
        self._last_fire_t: dict[str, float] = {}
        self._clock: float = 0.0

    def advance_clock(self, dt: float) -> None:
        """Advance the internal clock used for cooldown tracking.

        Parameters
        ----------
        dt : float
            Seconds since the clock was last moved.

        Raises
        ------
        ValueError
            If ``dt`` is not positive.
        """
        if isinstance(dt, bool) or not isinstance(dt, Real):
            raise ValueError(f"dt must be a finite non-negative real, got {dt!r}")
        dt = float(dt)
        if not isfinite(dt) or dt < 0.0:
            raise ValueError(f"dt must be a finite non-negative real, got {dt!r}")
        self._clock += dt

    def evaluate(
        self,
        regime: Regime,
        upde_state: UPDEState,
        good_layers: list[int],
        bad_layers: list[int],
    ) -> list[ControlAction]:
        """Evaluate all rules against current state and return triggered actions.

        Parameters
        ----------
        regime : Regime
            The current control regime.
        upde_state : UPDEState
            The current UPDE state.
        good_layers : list[int]
            Indices of the maintain (good) layers.
        bad_layers : list[int]
            Indices of the suppress (bad) layers.

        Returns
        -------
        list[ControlAction]
            The control actions triggered by the matching rules.

        Raises
        ------
        ValueError
            If a compound condition joins its parts with neither AND nor OR. An
            evaluation that raises counts no firing: its actions reach nobody,
            so every rule keeps its cooldown and its remaining firings.
        """
        actions: list[ControlAction] = []
        fired: list[str] = []
        for rule in self._rules:
            if regime.value.upper() not in rule.regimes:
                continue
            if not self._check_condition(
                rule.condition, upde_state, good_layers, bad_layers
            ):
                continue
            if rule.cooldown_s > 0:
                last = self._last_fire_t.get(rule.name, -rule.cooldown_s - 1)
                if self._clock - last < rule.cooldown_s * _COOLDOWN_REACHED:
                    continue
            fires = self._fire_counts.get(rule.name, 0)
            if rule.max_fires > 0 and fires >= rule.max_fires:
                continue
            fired.append(rule.name)
            for pa in rule.actions:
                actions.append(
                    ControlAction(
                        knob=pa.knob,
                        scope=pa.scope,
                        value=pa.value,
                        ttl_s=pa.ttl_s,
                        justification=f"policy rule: {rule.name}",
                    )
                )
        for name in fired:
            self._fire_counts[name] = self._fire_counts.get(name, 0) + 1
            self._last_fire_t[name] = self._clock
        return actions

    def _check_condition(
        self,
        cond: PolicyCondition | CompoundCondition,
        state: UPDEState,
        good_layers: list[int],
        bad_layers: list[int],
    ) -> bool:
        """Return whether a condition holds for the metrics."""
        if isinstance(cond, CompoundCondition):
            results = [
                self._eval_single(c, state, good_layers, bad_layers)
                for c in cond.conditions
            ]
            if _compound_logic(cond.logic) == "OR":
                return any(results)
            return all(results)
        return self._eval_single(cond, state, good_layers, bad_layers)

    @staticmethod
    def _eval_single(
        cond: PolicyCondition,
        state: UPDEState,
        good_layers: list[int],
        bad_layers: list[int],
    ) -> bool:
        """Return whether a single predicate holds for the metrics."""
        val = _extract_metric(cond, state, good_layers, bad_layers)
        if val is None:
            return False
        cmp = _OPS.get(cond.op)
        if cmp is None:
            return False
        return bool(cmp(val, cond.threshold))

    # Keep old interface for callers that relied on _extract_metric
    _extract_metric = staticmethod(
        lambda cond, state, good, bad: _extract_metric(cond, state, good, bad)
    )


def _extract_metric(
    cond: PolicyCondition,
    state: UPDEState,
    good_layers: list[int],
    bad_layers: list[int],
) -> float | None:
    """Return a named metric value from the state, else raise."""
    if cond.metric == "stability_proxy":
        return state.stability_proxy
    if cond.metric == "R" and cond.layer is not None:
        if cond.layer < len(state.layers):
            return state.layers[cond.layer].R
        return None
    if cond.metric == "R_good":
        idx = cond.layer
        if idx is not None and idx < len(good_layers):
            layer_idx = good_layers[idx]
            if layer_idx < len(state.layers):
                return state.layers[layer_idx].R
        return None
    if cond.metric == "R_bad":
        idx = cond.layer
        if idx is not None and idx < len(bad_layers):
            layer_idx = bad_layers[idx]
            if layer_idx < len(state.layers):
                return state.layers[layer_idx].R
        return None
    if cond.metric == "pac_max":
        return state.pac_max
    if cond.metric == "mean_amplitude":
        return state.mean_amplitude
    if cond.metric == "subcritical_fraction":
        return state.subcritical_fraction
    if cond.metric == "amplitude_spread" and cond.layer is not None:
        if cond.layer < len(state.layers):
            return state.layers[cond.layer].amplitude_spread
        return None
    if cond.metric == "mean_amplitude_layer" and cond.layer is not None:
        if cond.layer < len(state.layers):
            return state.layers[cond.layer].mean_amplitude
        return None
    if cond.metric == "boundary_violation_count":
        return float(state.boundary_violation_count)
    if cond.metric == "imprint_mean":
        return state.imprint_mean
    return None


def _policy_error(message: str) -> NoReturn:
    """Return a policy-rule validation error for a message."""
    raise ValueError(f"invalid policy rules: {message}")


def _require_unique_names(rules: list[PolicyRule]) -> None:
    """Refuse two rules of one name: they would share cooldown and firings."""
    seen: set[str] = set()
    for rule in rules:
        if rule.name in seen:
            _policy_error(f"rule name {rule.name!r} is repeated")
        seen.add(rule.name)


def _require_mapping(raw: Any, context: str) -> dict[str, Any]:
    """Return ``value`` as a mapping, else raise ``ValueError``."""
    if not isinstance(raw, dict):
        _policy_error(f"{context} must be a mapping")
    return raw


def _require_field(raw: dict[str, Any], key: str, context: str) -> Any:
    """Return a named required field from a mapping, else raise."""
    try:
        return raw[key]
    except KeyError:
        _policy_error(f"{context} missing required key {key!r}")


def _require_text(raw: dict[str, Any], key: str, context: str) -> str:
    """Return ``value`` as a non-empty string, else raise ``ValueError``."""
    value = _require_field(raw, key, context)
    if not isinstance(value, str) or not value:
        _policy_error(f"{context}.{key} must be a non-empty string")
    return value


def _finite_float(value: Any, context: str) -> float:
    """Return ``value`` as a finite float, else raise ``ValueError``."""
    if isinstance(value, bool):
        _policy_error(f"{context} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError):
        _policy_error(f"{context} must be a finite number")
    if not isfinite(result):
        _policy_error(f"{context} must be a finite number")
    return result


def _non_negative_float(value: Any, context: str) -> float:
    """Return ``value`` as a non-negative finite float, else raise."""
    result = _finite_float(value, context)
    if result < 0.0:
        _policy_error(f"{context} must be non-negative")
    return result


def _non_negative_int(value: Any, context: str) -> int:
    """Return ``value`` as a non-negative integer, else raise ``ValueError``.

    Only integral values are accepted. ``int()`` would truncate ``1.9`` to layer
    ``1`` and read the text ``"2"`` as a count, silently changing what a rule
    watches or how often it fires.
    """
    if isinstance(value, bool) or not isinstance(value, Integral):
        _policy_error(f"{context} must be a non-negative integer")
    result = int(value)
    if result < 0:
        _policy_error(f"{context} must be non-negative")
    return result


def _require_sequence(value: Any, context: str) -> list[Any]:
    """Return ``value`` as a non-string sequence, else raise."""
    if not isinstance(value, list):
        _policy_error(f"{context} must be a list")
    return value


def _parse_condition(raw: Any) -> PolicyCondition:
    """Parse a policy condition from a mapping, else raise."""
    data = _require_mapping(raw, "condition")
    op = _require_text(data, "op", "condition")
    if op not in _OPS:
        _policy_error("condition.op is unsupported")
    layer_raw = data.get("layer")
    if layer_raw is not None:
        layer = _non_negative_int(layer_raw, "condition.layer")
    else:
        layer = None
    return PolicyCondition(
        metric=_require_text(data, "metric", "condition"),
        layer=layer,
        op=op,
        threshold=_finite_float(
            _require_field(data, "threshold", "condition"), "condition.threshold"
        ),
    )


def _parse_action(raw: Any) -> PolicyAction:
    """Parse a policy action from a mapping, else raise."""
    data = _require_mapping(raw, "action")
    knob = _require_text(data, "knob", "action")
    if knob not in VALID_KNOBS:
        _policy_error(f"action.knob must be one of {sorted(VALID_KNOBS)}")
    return PolicyAction(
        knob=knob,
        scope=_require_text(data, "scope", "action"),
        value=_finite_float(_require_field(data, "value", "action"), "action.value"),
        ttl_s=_non_negative_float(
            _require_field(data, "ttl_s", "action"), "action.ttl_s"
        ),
    )


def _parse_stl_spec(raw: Any) -> PolicySTLSpec:
    """Parse an STL specification from a mapping, else raise."""
    data = _require_mapping(raw, "stl_monitor")
    severity = data.get("severity", "soft")
    if not isinstance(severity, str) or severity not in {"soft", "hard"}:
        _policy_error("stl_monitor.severity must be soft or hard")
    return PolicySTLSpec(
        name=_require_text(data, "name", "stl_monitor"),
        spec=_require_text(data, "spec", "stl_monitor"),
        severity=severity,
    )


def load_policy_stl_specs(path: str | Path) -> list[PolicySTLSpec]:
    """Load top-level ``stl_monitors`` declarations from a policy YAML file.

    Parameters
    ----------
    path : str | Path
        Filesystem path to the policy YAML file.

    Returns
    -------
    list[PolicySTLSpec]
        The STL monitor declarations from the policy YAML.

    Raises
    ------
    ValueError
        If the policy YAML is malformed.
    """
    import yaml

    path = Path(path)
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise ValueError(f"cannot read policy rules: {reason}") from None
    try:
        data = yaml.safe_load(raw)
    except (RecursionError, OverflowError, UnicodeError, ValueError, yaml.YAMLError):
        raise ValueError("policy rules YAML parse error") from None
    if not isinstance(data, dict) or "stl_monitors" not in data:
        return []
    monitors = _require_sequence(data["stl_monitors"], "stl_monitors")
    if len(monitors) > _MAX_POLICY_RULES:
        _policy_error("too many stl monitors")
    return [_parse_stl_spec(item) for item in monitors]


def evaluate_policy_stl_specs(
    specs: list[PolicySTLSpec] | tuple[PolicySTLSpec, ...],
    trace: dict[str, list[float]],
) -> list[PolicySTLResult]:
    """Evaluate policy-declared STL monitors over a scalar trace.

    Parameters
    ----------
    specs : list[PolicySTLSpec] | tuple[PolicySTLSpec, ...]
        The STL monitor specifications.
    trace : dict[str, list[float]]
        Signal trace keyed by variable name, each a list of floats.

    Returns
    -------
    list[PolicySTLResult]
        The per-monitor STL evaluation results.
    """
    return [
        PolicySTLResult(
            name=spec.name,
            severity=spec.severity,
            result=STLMonitor(spec.spec).evaluate_result(trace),
        )
        for spec in specs
    ]


def synthesise_policy_stl_automata(
    specs: list[PolicySTLSpec] | tuple[PolicySTLSpec, ...],
    trace: dict[str, list[float]],
) -> list[PolicySTLAutomaton]:
    """Synthesise audit automata for policy-declared builtin STL monitors.

    Parameters
    ----------
    specs : list[PolicySTLSpec] | tuple[PolicySTLSpec, ...]
        The STL monitor specifications.
    trace : dict[str, list[float]]
        Signal trace keyed by variable name, each a list of floats.

    Returns
    -------
    list[PolicySTLAutomaton]
        The audit automata for the policy STL monitors.
    """
    return [
        PolicySTLAutomaton(
            name=spec.name,
            severity=spec.severity,
            automaton=synthesise_stl_monitoring_automaton(spec.spec, trace),
        )
        for spec in specs
    ]


synthesize_policy_stl_automata = synthesise_policy_stl_automata


def load_policy_rules(path: str | Path) -> list[PolicyRule]:
    """Load policy rules from a YAML file.

    Supports both v0.1 (single condition/action) and v0.2 (compound
    conditions with logic, action chains) formats.

    Parameters
    ----------
    path : str | Path
        Filesystem path to the policy YAML file.

    Returns
    -------
    list[PolicyRule]
        The policy rules loaded from the YAML file.

    Raises
    ------
    ValueError
        If the policy YAML is malformed.
    """
    import yaml

    path = Path(path)
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise ValueError(f"cannot read policy rules: {reason}") from None
    try:
        data = yaml.safe_load(raw)
    except (RecursionError, OverflowError, UnicodeError, ValueError, yaml.YAMLError):
        raise ValueError("policy rules YAML parse error") from None
    if not isinstance(data, dict) or "rules" not in data:
        return []
    rule_data = _require_sequence(data["rules"], "rules")
    if len(rule_data) > _MAX_POLICY_RULES:
        _policy_error("too many rules")
    rules: list[PolicyRule] = []
    for raw_rule in rule_data:
        r = _require_mapping(raw_rule, "rule")
        # --- condition(s) ---
        if "conditions" in r:
            conditions = _require_sequence(r["conditions"], "rule.conditions")
            if not conditions:
                _policy_error("rule.conditions must not be empty")
            if len(conditions) > _MAX_CONDITIONS_PER_RULE:
                _policy_error("too many rule conditions")
            logic = _compound_logic(r.get("logic", "AND"))
            cond: PolicyCondition | CompoundCondition = CompoundCondition(
                conditions=[_parse_condition(c) for c in conditions],
                logic=logic,
            )
        else:
            cond = _parse_condition(_require_field(r, "condition", "rule"))

        # --- action(s) ---
        if "actions" in r:
            actions = _require_sequence(r["actions"], "rule.actions")
            if not actions:
                _policy_error("rule.actions must not be empty")
            if len(actions) > _MAX_ACTIONS_PER_RULE:
                _policy_error("too many rule actions")
            action_list = [_parse_action(a) for a in actions]
        else:
            action_list = [_parse_action(_require_field(r, "action", "rule"))]

        regimes = r.get("regime", [])
        if not isinstance(regimes, list) or not all(
            isinstance(item, str) and item for item in regimes
        ):
            _policy_error("rule.regime must be a list of non-empty strings")

        rules.append(
            PolicyRule(
                name=_require_text(r, "name", "rule"),
                regimes=[s.upper() for s in regimes],
                condition=cond,
                actions=action_list,
                cooldown_s=_non_negative_float(
                    r.get("cooldown_s", 0.0), "rule.cooldown_s"
                ),
                max_fires=_non_negative_int(r.get("max_fires", 0), "rule.max_fires"),
            )
        )
    _require_unique_names(rules)
    return rules
