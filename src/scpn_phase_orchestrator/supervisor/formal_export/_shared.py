# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Formal exporter shared identifiers and result types

"""Shared identifier sanitisation helpers and PRISM/TLA export result types."""

from __future__ import annotations

import math
import re
from bisect import bisect_left
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from scpn_phase_orchestrator.exceptions import PolicyError

from ._reserved import PRISM_WORDS, TLA_WORDS

_IDENT_RE = re.compile(r"[^A-Za-z0-9_]")


def _regime_constant(
    regime_names: Mapping[str, int], regime: str | None
) -> dict[str, int]:
    """Return the regime constant of a policy model, or nothing without one."""
    if not regime_names:
        return {}
    if regime is None or regime.upper() not in regime_names:
        raise PolicyError(f"regime must be one of {sorted(regime_names)}")
    return {"regime": regime_names[regime.upper()]}


def _metric_value(metrics: Mapping[str, float], name: str) -> float:
    """Return the finite value of a metric that a model asks for."""
    value = metrics.get(name)
    if value is None or not math.isfinite(value):
        raise PolicyError(f"metric {name!r} needs a finite value, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class PrismExport:
    """PRISM model text plus the identifier mapping used during export."""

    model: str
    place_names: dict[str, str]
    metric_names: dict[str, str]
    transition_names: dict[str, str]
    rule_names: dict[str, str] = field(default_factory=dict)
    action_names: dict[str, str] = field(default_factory=dict)
    stl_names: dict[str, str] = field(default_factory=dict)
    regime_names: dict[str, int] = field(default_factory=dict)

    def constants(
        self, metrics: Mapping[str, float], *, regime: str | None = None
    ) -> str:
        """Return the value of the ``-const`` option of PRISM for one scenario.

        Parameters
        ----------
        metrics : Mapping[str, float]
            Value of every metric in ``metric_names``, by its original name.
        regime : str | None
            Active regime of a policy model.

        Returns
        -------
        str
            Comma-separated constants; empty when the model has none.

        Raises
        ------
        PolicyError
            If a metric or the regime is missing or not finite, or if a metric
            is so large that PRISM would never finish: it steps from the value
            by one, which changes nothing from 2**53 on.
        """
        values: dict[str, float] = dict(_regime_constant(self.regime_names, regime))
        for raw, mapped in self.metric_names.items():
            values[mapped] = _metric_value(metrics, raw)
            if abs(values[mapped]) >= 2**53:
                raise PolicyError(f"metric {raw!r} is too large for PRISM")
        return ",".join(f"{name}={value!r}" for name, value in values.items())


@dataclass(frozen=True)
class TLAExport:
    """TLA+ module text plus the identifier mapping used during export.

    TLC has no real numbers, so a metric constant holds the level of the
    metric among the thresholds that the guards compare it with:
    ``metric_levels`` lists them in rising order, level ``2 * i + 1`` is the
    threshold ``i`` itself and the even levels lie between them.
    """

    module: str
    place_names: dict[str, str]
    metric_names: dict[str, str]
    transition_names: dict[str, str]
    rule_names: dict[str, str] = field(default_factory=dict)
    action_names: dict[str, str] = field(default_factory=dict)
    regime_names: dict[str, int] = field(default_factory=dict)
    metric_levels: dict[str, tuple[float, ...]] = field(default_factory=dict)
    module_name: str = ""

    def configuration(
        self,
        metrics: Mapping[str, float],
        *,
        regime: str | None = None,
        invariant: str = "Safety",
    ) -> str:
        """Return the TLC configuration that checks one scenario.

        Parameters
        ----------
        metrics : Mapping[str, float]
            Value of every metric in ``metric_names``, by its original name.
        regime : str | None
            Active regime of a policy model.
        invariant : str
            Name of the invariant that TLC checks.

        Returns
        -------
        str
            Text of the ``.cfg`` file beside the module.

        Raises
        ------
        PolicyError
            If a metric or the regime is missing or not finite.
        """
        values = _regime_constant(self.regime_names, regime)
        for raw, mapped in self.metric_names.items():
            value, levels = _metric_value(metrics, raw), self.metric_levels[raw]
            below = bisect_left(levels, value)
            values[mapped] = 2 * below + (value in levels)
        lines = ["SPECIFICATION Spec", f"INVARIANT {invariant}", "CHECK_DEADLOCK FALSE"]
        lines.extend(f"CONSTANT {name} = {value}" for name, value in values.items())
        return "\n".join(lines) + "\n"


def _require_unique(names: Iterable[str], kind: str) -> None:
    """Refuse names that a model could not tell apart."""
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise PolicyError(f"formal export needs unique {kind}, {name!r} is not")
        seen.add(name)


def _identifier(raw: str, *, prefix: str) -> str:
    """Return a name made of ASCII letters, digits and underscores."""
    cleaned = _IDENT_RE.sub("_", raw).strip("_")
    if not cleaned:
        cleaned = prefix
    if cleaned[0].isdigit():
        cleaned = f"{prefix}_{cleaned}"
    return cleaned


def _prism_module_identifier(raw: str) -> str:
    """Return a PRISM module name."""
    return _unique_identifier(raw, prefix="module", used=set())


def _tla_module_identifier(raw: str) -> str:
    """Return a TLA+ module name."""
    return _unique_identifier(raw, prefix="SpoModule", used=set(), words=TLA_WORDS)


def _unique_identifier(
    raw: str,
    *,
    prefix: str,
    used: set[str],
    words: frozenset[str] = PRISM_WORDS,
    derived: tuple[str, ...] = (),
) -> str:
    """Return an identifier that is no reserved word and not used yet.

    ``derived`` lists the names that a model makes of the identifier, such as
    ``"{}_fires"``; they are kept free as well.
    """
    base = _identifier(raw, prefix=prefix)
    fairness = words is TLA_WORDS and base.startswith(("WF_", "SF_"))
    if fairness or base in words:
        base = f"{prefix}_{base}"
    candidate = base
    suffix = 2
    while not used.isdisjoint(names := _with_derived(candidate, derived)):
        candidate = f"{base}_{suffix}"
        suffix += 1
    used.update(names)
    return candidate


def _with_derived(name: str, derived: tuple[str, ...]) -> set[str]:
    """Return an identifier together with the names made of it."""
    return {name, *(form.format(name) for form in derived)}


def _comment(raw: str) -> str:
    """Return a name for a line comment; a line break in it must not end it."""
    return raw if raw.isprintable() else repr(raw)


def _checker_operator(operator: str) -> str:
    """Return the operator as PRISM and TLA+ write it."""
    return "=" if operator == "==" else operator


def _metric_levels(
    comparisons: Iterable[tuple[str, float]],
) -> dict[str, tuple[float, ...]]:
    """Return the distinct thresholds of every metric in rising order."""
    found: dict[str, set[float]] = {}
    for metric, threshold in comparisons:
        found.setdefault(metric, set()).add(threshold)
    return {metric: tuple(sorted(found[metric])) for metric in sorted(found)}


def _tla_comparison(
    name: str, operator: str, threshold: float, levels: tuple[float, ...]
) -> str:
    """Return a comparison with a threshold as one of levels."""
    level = 2 * levels.index(threshold) + 1
    return f"{name} {_checker_operator(operator)} {level}"


def _tla_level_lines(
    metric_names: Mapping[str, str], levels: Mapping[str, tuple[float, ...]]
) -> list[str]:
    """Return the comments and assumptions that define the metric levels."""
    lines = [
        "\\* A metric constant is the level of the metric among its thresholds;",
        "\\* the even levels lie below, between and above them:",
    ]
    for raw, mapped in metric_names.items():
        named = ", ".join(
            f"{2 * index + 1} is {value!r}" for index, value in enumerate(levels[raw])
        )
        lines.append(f"\\*   {_comment(raw)} -> {mapped}: {named}")
    return lines


def _tla_assumptions(
    metric_names: Mapping[str, str], levels: Mapping[str, tuple[float, ...]]
) -> list[str]:
    """Return the range of every metric constant."""
    return [
        f"ASSUME {mapped} \\in 0..{2 * len(levels[raw])}"
        for raw, mapped in metric_names.items()
    ]
