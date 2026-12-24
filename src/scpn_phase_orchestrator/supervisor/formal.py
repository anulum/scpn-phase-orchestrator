# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Formal verification exporters

"""Formal verification exporters for guard-gated Petri nets."""

from __future__ import annotations

from scpn_phase_orchestrator.supervisor.petri_net import Marking, PetriNet

from .formal_export._shared import _prism_module_identifier
from .formal_export.petri_export import (
    _enabled_expr,
    _metrics,
    _names,
    _room_expr,
    _token_bound,
    _transition_labels,
    _update_expr,
)

__all__ = ["export_petri_net_to_prism"]


def export_petri_net_to_prism(
    net: PetriNet,
    initial: Marking,
    *,
    module_name: str = "supervisor",
    max_tokens: int | None = None,
    include_idle: bool = True,
) -> str:
    """Export a guard-gated Petri net as a finite PRISM MDP model.

    The exporter preserves the runtime engine's first-enabled transition
    priority by blocking each command when an earlier transition is enabled.
    Guard metrics become PRISM constants so verification jobs can bind them
    explicitly for a scenario. Threshold literals use 17 significant digits
    so parsing them as binary64 preserves the runtime guard boundary.

    A firing beyond the token bound is left out. The label
    ``token_bound_blocks`` marks the states where that happened, and a result
    holds for the net when none is reachable.

    Parameters
    ----------
    net : PetriNet
        Guard-gated Petri net to export; its transitions define the commands
        and their first-enabled priority order.
    initial : Marking
        Initial token count for each place.
    module_name : str
        Name of the generated PRISM module; sanitised to a valid identifier.
    max_tokens : int or None
        Upper bound on tokens per place. When ``None``, a bound is derived from
        the net structure and the initial marking.
    include_idle : bool
        When ``True``, emit an ``[idle]`` self-loop that fires only when no
        transition can fire, keeping the MDP deadlock-free.

    Returns
    -------
    str
        The PRISM MDP model source.

    Raises
    ------
    PolicyError
        If the net has no places or repeats a transition name, if
        ``max_tokens`` is less than 1, or if an initial marking exceeds the
        token bound.
    """
    token_bound = _token_bound(net, initial, max_tokens)
    transition_ids = _names(_transition_labels(net), prefix="t", used=set())
    enabled = {raw: f"enabled_{name}" for raw, name in transition_ids.items()}
    used = set(enabled.values())
    place_ids = _names(sorted(net.place_names), prefix="p", used=used)
    metric_ids = _names(_metrics(net), prefix="m", used=used)

    lines = ["mdp", ""]
    lines.extend(f"const double {metric};" for metric in metric_ids.values())
    lines.extend(
        f"formula {enabled[transition.name]} = "
        f"{_enabled_expr(transition, place_ids, metric_ids)};"
        for transition in net.transitions
    )
    lines.extend(["", f"module {_prism_module_identifier(module_name)}"])
    lines.extend(
        f"  {identifier} : [0..{token_bound}] init {initial[place]};"
        for place, identifier in place_ids.items()
    )
    lines.append("")

    earlier: list[str] = []
    blocked: list[str] = []
    for transition in net.transitions:
        first = enabled[transition.name]
        if earlier:
            first = f"{first} & !({' | '.join(earlier)})"
        earlier.append(enabled[transition.name])
        room = _room_expr(transition, place_ids, token_bound)
        if room:
            blocked.append(f"({first} & !({room}))")
            first = f"{first} & {room}"
        update = _update_expr(transition, place_ids)
        lines.append(f"  [{transition_ids[transition.name]}] {first} -> {update};")
    if include_idle:
        idle = (
            " | ".join([f"!({' | '.join(earlier)})", *blocked]) if earlier else "true"
        )
        lines.append(f"  [idle] {idle} -> true;")
    lines.extend(["endmodule", ""])
    lines.append(f'label "token_bound_blocks" = {" | ".join(blocked) or "false"};')
    return "\n".join(lines) + "\n"
