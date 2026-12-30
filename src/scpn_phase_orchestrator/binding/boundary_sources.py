# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — where the values of boundaries come from

"""Where the value of each boundary of a binding comes from.

``spo run``, ``simulate()`` and the live server measure a fixed set of variables. A
boundary on another one, a temperature for example, acts only where the caller
passes a measurement to ``BoundaryObserver.observe()``. Such a boundary says
``source: caller``. Without it nothing would ever check the boundary, so a hard one
is refused and a soft one is named.
"""

from __future__ import annotations

from scpn_phase_orchestrator.binding.types import BindingSpec

__all__ = ["boundary_source_errors", "run_variables", "unchecked_boundaries"]


def run_variables(spec: BindingSpec) -> tuple[str, ...]:
    """Return the variables that a run of the binding measures at every step.

    Parameters
    ----------
    spec : BindingSpec
        The loaded binding.

    Returns
    -------
    tuple[str, ...]
        ``R``, one ``R_<n>`` for each layer, and in amplitude mode
        ``mean_amplitude``, ``pac_max`` and ``subcritical_fraction``.
    """
    names = ["R", *(f"R_{index}" for index in range(len(spec.layers)))]
    if spec.amplitude is not None:
        names += ["mean_amplitude", "pac_max", "subcritical_fraction"]
    return tuple(names)


def boundary_source_errors(spec: BindingSpec) -> list[str]:
    """Return why hard boundaries of the binding could never act.

    Parameters
    ----------
    spec : BindingSpec
        The loaded binding.

    Returns
    -------
    list[str]
        One sentence for each hard boundary on a variable that no run measures and
        that does not say ``source: caller``.
    """
    measured = run_variables(spec)
    return [
        f"boundary {bdef.name!r}: no run measures {bdef.variable!r}, so this hard "
        "boundary would never act; name one of "
        f"{', '.join(measured)}, or say `source: caller` if your code passes the "
        "value to BoundaryObserver"
        for bdef in spec.boundaries
        if bdef.severity != "soft"
        and bdef.source != "caller"
        and bdef.variable not in measured
    ]


def unchecked_boundaries(spec: BindingSpec) -> list[str]:
    """Return which boundaries of the binding a run does not check, and why.

    Parameters
    ----------
    spec : BindingSpec
        The loaded binding.

    Returns
    -------
    list[str]
        One sentence for each boundary on a variable that no run measures.
    """
    measured = run_variables(spec)
    return [
        f"{bdef.severity} boundary {bdef.name!r} is not checked by a run: "
        + (
            f"the caller supplies {bdef.variable!r}"
            if bdef.source == "caller"
            else f"nothing measures {bdef.variable!r}"
        )
        for bdef in spec.boundaries
        if bdef.variable not in measured
    ]
