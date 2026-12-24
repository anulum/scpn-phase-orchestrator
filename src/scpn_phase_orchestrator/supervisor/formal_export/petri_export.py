# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Petri net PRISM and TLA+ exporters

"""PRISM and TLA+ text exporters for supervisor Petri nets."""

from __future__ import annotations

from collections.abc import Iterable

from scpn_phase_orchestrator.exceptions import PolicyError
from scpn_phase_orchestrator.supervisor.petri_net import Marking, PetriNet, Transition

from ._reserved import PRISM_WORDS, TLA_WORDS
from ._shared import (
    PrismExport,
    TLAExport,
    _checker_operator,
    _comment,
    _metric_levels,
    _prism_module_identifier,
    _require_unique,
    _tla_assumptions,
    _tla_comparison,
    _tla_level_lines,
    _tla_module_identifier,
    _unique_identifier,
)


def _names(
    raw_names: Iterable[str],
    *,
    prefix: str,
    used: set[str],
    words: frozenset[str] = PRISM_WORDS,
    derived: tuple[str, ...] = (),
) -> dict[str, str]:
    """Return the export identifier of every name."""
    return {
        raw: _unique_identifier(
            raw, prefix=prefix, used=used, words=words, derived=derived
        )
        for raw in raw_names
    }


def _transition_labels(net: PetriNet) -> list[str]:
    """Return the transition names, which a model needs to be unique."""
    names = [transition.name for transition in net.transitions]
    _require_unique(names, "transitions")
    return names


def _metrics(net: PetriNet) -> list[str]:
    """Return the guard metrics in alphabetical order."""
    return sorted(net.guard_metrics)


def _deltas(transition: Transition) -> dict[str, int]:
    """Return the change of the tokens at every place that a firing touches."""
    deltas: dict[str, int] = {}
    for arc in transition.inputs:
        deltas[arc.place] = -arc.weight
    for arc in transition.outputs:
        deltas[arc.place] = deltas.get(arc.place, 0) + arc.weight
    return deltas


def _enabled_expr(
    transition: Transition, place_names: dict[str, str], metric_names: dict[str, str]
) -> str:
    """Return the PRISM condition under which the net fires a transition."""
    parts = []
    if transition.guard is not None:
        guard = transition.guard
        operator = _checker_operator(guard.op)
        parts.append(f"{metric_names[guard.metric]} {operator} {guard.threshold:.17g}")
    parts.extend(
        f"{place_names[arc.place]} >= {arc.weight}" for arc in transition.inputs
    )
    return " & ".join(parts) or "true"


def _room_expr(
    transition: Transition, place_names: dict[str, str], token_bound: int
) -> str:
    """Return the PRISM condition under which the new tokens fit the bound."""
    return " & ".join(
        f"{place_names[place]} <= {token_bound - delta}"
        for place, delta in _deltas(transition).items()
        if delta > 0
    )


def _update_expr(transition: Transition, place_names: dict[str, str]) -> str:
    """Return the PRISM marking-update expression for a transition."""
    deltas = _deltas(transition)
    return " & ".join(
        f"({identifier}'={identifier}{_signed(deltas.get(place, 0))})"
        for place, identifier in place_names.items()
    )


def _signed(delta: int) -> str:
    """Return a token change as the end of a sum, nothing for zero."""
    return f"{delta:+d}" if delta else ""


def _tla_action_lines(
    transition: Transition,
    place_names: dict[str, str],
    metric_names: dict[str, str],
    levels: dict[str, tuple[float, ...]],
) -> list[str]:
    """Return the condition and the next marking of a TLA+ action."""
    lines = []
    if transition.guard is not None:
        guard = transition.guard
        comparison = _tla_comparison(
            metric_names[guard.metric], guard.op, guard.threshold, levels[guard.metric]
        )
        lines.append(f"  /\\ {comparison}")
    lines.extend(
        f"  /\\ {place_names[arc.place]} >= {arc.weight}" for arc in transition.inputs
    )
    deltas = _deltas(transition)
    for place, identifier in place_names.items():
        delta = deltas.get(place, 0)
        change = f" {'+' if delta > 0 else '-'} {abs(delta)}" if delta else ""
        lines.append(f"  /\\ {identifier}' = {identifier}{change}")
    return lines


def _token_bound(
    net: PetriNet, initial_marking: Marking, max_tokens: int | None
) -> int:
    """Return the given bound, or one that holds for every net that never grows."""
    if max_tokens is not None and max_tokens < 1:
        raise PolicyError("max_tokens must be >= 1")
    if not net.place_names:
        raise PolicyError("cannot export Petri net without places")
    counts = {place: initial_marking[place] for place in sorted(net.place_names)}
    produced = (
        sum(arc.weight for arc in transition.outputs) for transition in net.transitions
    )
    bound = max_tokens or max(1, sum(counts.values()), *produced)
    for place, count in counts.items():
        if count > bound:
            raise PolicyError(
                f"initial marking for {place!r} exceeds max_tokens={bound}"
            )
    return bound


def export_petri_net_prism(
    net: PetriNet,
    initial_marking: Marking,
    *,
    module_name: str = "spo_petri",
    max_tokens: int | None = None,
) -> PrismExport:
    """Serialise a Petri net into a bounded PRISM MDP model.

    Guard metrics become PRISM constants, so safety properties can be checked
    over scenario-specific metric assignments without changing the net model.
    Any enabled transition may fire, so the model has every run of the net,
    which fires the first enabled one, and more. A firing beyond the token
    bound is left out; the label ``token_bound_blocks`` marks the states where
    that happened, and a result holds for the net when none is reachable.

    Parameters
    ----------
    net : PetriNet
        The Petri net to export.
    initial_marking : Marking
        The initial Petri net marking.
    module_name : str
        Name of the emitted model-checker module.
    max_tokens : int | None
        Maximum token bound per place, or ``None``.

    Returns
    -------
    PrismExport
        The bounded PRISM MDP export of the Petri net.

    Raises
    ------
    PolicyError
        If the net or bounds violate the export policy.
    """
    token_bound = _token_bound(net, initial_marking, max_tokens)
    used: set[str] = set()
    place_names = _names(sorted(net.place_names), prefix="p", used=used)
    metric_names = _names(_metrics(net), prefix="m", used=used)
    transition_names = _names(_transition_labels(net), prefix="t", used=set())

    lines = [
        "mdp",
        "",
        "// Generated from SCPN PetriNet for PRISM model checking.",
    ]
    if any(raw != mapped for raw, mapped in place_names.items()):
        lines.append("// Place identifiers:")
        lines.extend(
            f"//   {_comment(raw)} -> {mapped}" for raw, mapped in place_names.items()
        )
    if metric_names:
        lines.append("// Guard metric constants:")
        lines.extend(
            f"//   {_comment(raw)} -> {mapped}" for raw, mapped in metric_names.items()
        )
        lines.extend(f"const double {mapped};" for mapped in metric_names.values())
    lines.extend(["", f"module {_prism_module_identifier(module_name)}"])
    lines.extend(
        f"  {identifier} : [0..{token_bound}] init {initial_marking[raw]};"
        for raw, identifier in place_names.items()
    )
    lines.append("")
    blocked = []
    for transition in net.transitions:
        condition = _enabled_expr(transition, place_names, metric_names)
        room = _room_expr(transition, place_names, token_bound)
        if room:
            blocked.append(f"({condition} & !({room}))")
            condition = f"{condition} & {room}"
        update = _update_expr(transition, place_names)
        lines.append(
            f"  [{transition_names[transition.name]}] {condition} -> {update};"
        )

    lines.extend(["endmodule", ""])
    lines.append(f'label "token_bound_blocks" = {" | ".join(blocked) or "false"};')
    for raw_name, identifier in place_names.items():
        lines.append(f'label "active_{identifier}" = {identifier} > 0;')
        if raw_name != identifier:
            lines.append(f"// active_{identifier} maps original place {raw_name!r}")

    return PrismExport(
        model="\n".join(lines) + "\n",
        place_names=place_names,
        metric_names=metric_names,
        transition_names=transition_names,
    )


def export_petri_net_tla(
    net: PetriNet,
    initial_marking: Marking,
    *,
    module_name: str = "SpoPetri",
    max_tokens: int | None = None,
) -> TLAExport:
    """Serialise a Petri net into a bounded TLA+ transition-system module.

    Guard metrics become TLA+ constants that hold the level of the metric among
    the guard thresholds, because TLC has no real numbers; see
    :class:`TLAExport`. Places become bounded natural-number variables, and each
    Petri transition becomes a named next-state action that preserves all
    unaffected places explicitly. ``Safety`` fails when a marking exceeds the
    token bound.

    Parameters
    ----------
    net : PetriNet
        The Petri net to export.
    initial_marking : Marking
        The initial Petri net marking.
    module_name : str
        Name of the emitted model-checker module.
    max_tokens : int | None
        Maximum token bound per place, or ``None``.

    Returns
    -------
    TLAExport
        The bounded TLA+ export of the Petri net.

    Raises
    ------
    PolicyError
        If the net or bounds violate the export policy.
    """
    token_bound = _token_bound(net, initial_marking, max_tokens)
    used: set[str] = set()
    place_names = _names(
        sorted(net.place_names),
        prefix="p",
        used=used,
        words=TLA_WORDS,
        derived=("Active_{}",),
    )
    transition_names = _names(
        _transition_labels(net), prefix="t", used=used, words=TLA_WORDS
    )
    metric_names = _names(_metrics(net), prefix="m", used=used, words=TLA_WORDS)
    levels = _metric_levels(
        (transition.guard.metric, transition.guard.threshold)
        for transition in net.transitions
        if transition.guard is not None
    )
    variables = list(place_names.values())
    variable_tuple = "<<" + ", ".join(variables) + ">>"

    module_identifier = _tla_module_identifier(module_name)
    lines = [
        f"---- MODULE {module_identifier} ----",
        "EXTENDS Naturals, TLC",
        "",
        "\\* Generated from SCPN PetriNet for TLA+ model checking.",
    ]
    if any(raw != mapped for raw, mapped in place_names.items()):
        lines.append("\\* Place identifiers:")
        lines.extend(
            f"\\*   {_comment(raw)} -> {mapped}" for raw, mapped in place_names.items()
        )
    if metric_names:
        lines.extend(_tla_level_lines(metric_names, levels))
        lines.append("CONSTANTS " + ", ".join(metric_names.values()))
        lines.extend(_tla_assumptions(metric_names, levels))
    lines.extend(["", "VARIABLES " + ", ".join(variables), "", "Init =="])
    lines.extend(
        f"  /\\ {identifier} = {initial_marking[raw]}"
        for raw, identifier in place_names.items()
    )
    lines.extend(["", "TypeOK =="])
    lines.extend(
        f"  /\\ {identifier} \\in 0..{token_bound}" for identifier in variables
    )
    for transition in net.transitions:
        lines.extend(["", f"{transition_names[transition.name]} =="])
        lines.extend(_tla_action_lines(transition, place_names, metric_names, levels))

    lines.extend(["", "Next =="])
    lines.extend(f"  \\/ {name}" for name in transition_names.values())
    if not transition_names:
        lines.append("  /\\ UNCHANGED " + variable_tuple)
    lines.extend(
        [
            "",
            f"Spec == Init /\\ [][Next]_{variable_tuple}",
            "Safety == TypeOK",
            "",
        ]
    )
    for raw_name, identifier in place_names.items():
        lines.append(f"Active_{identifier} == {identifier} > 0")
        if raw_name != identifier:
            lines.append(f"\\* Active_{identifier} maps original place {raw_name!r}")
    lines.append("====")

    return TLAExport(
        module="\n".join(lines) + "\n",
        place_names=place_names,
        metric_names=metric_names,
        transition_names=transition_names,
        metric_levels=levels,
        module_name=module_identifier,
    )
