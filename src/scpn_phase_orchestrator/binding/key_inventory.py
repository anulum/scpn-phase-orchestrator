# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — keys of a binding file

"""Name the keys of a binding file that nothing reads.

The loader takes the keys it knows and passes over the others. A misspelt
optional key, for example ``rate_limit_per_steps`` of an actuator, would leave
the binding without the limit it seems to have. :data:`SECTION_KEYS` lists what
the loader reads in each section, and ``docs/specs/binding_spec.schema.json``
states the same keys for editors and other tools.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from difflib import get_close_matches

__all__ = ["POLICY_FILE", "SECTION_KEYS", "unread_keys"]

#: Name of the policy file that a run reads beside the binding.
POLICY_FILE = "policy.yaml"

#: Keys of each section with a fixed set of keys. ``[]`` stands for the items of a
#: list and ``*`` for the entries of a mapping whose names the author chooses.
SECTION_KEYS: Mapping[str, frozenset[str]] = {
    "": frozenset(
        {
            "actuators",
            "amplitude",
            "boundaries",
            "channel_groups",
            "channels",
            "control_period_s",
            "coupling",
            "cross_channel_couplings",
            "drivers",
            "geometry_prior",
            "imprint",
            "imprint_model",
            "layers",
            "name",
            "objectives",
            "oscillator_families",
            "policy",
            "protocol_net",
            "safety_tier",
            "sample_period_s",
            "validation_tier",
            "value_alignment",
            "version",
        }
    ),
    "layers[]": frozenset({"family", "index", "name", "omegas", "oscillator_ids"}),
    "oscillator_families.*": frozenset({"channel", "config", "extractor_type"}),
    "coupling": frozenset({"base_strength", "decay_alpha", "templates"}),
    "objectives": frozenset({"bad_layers", "bad_weight", "good_layers", "good_weight"}),
    "boundaries[]": frozenset(
        {"lower", "name", "severity", "source", "upper", "variable"}
    ),
    "actuators[]": frozenset(
        {"knob", "limits", "name", "rate_limit_per_step", "scope"}
    ),
    "imprint": frozenset({"decay_rate", "modulates", "saturation"}),
    "imprint_model": frozenset({"decay_rate", "modulates", "saturation"}),
    "geometry_prior": frozenset({"constraint_type", "params"}),
    "protocol_net": frozenset({"initial", "place_regime", "places", "transitions"}),
    "protocol_net.transitions[]": frozenset({"guard", "inputs", "name", "outputs"}),
    "protocol_net.transitions[].inputs[]": frozenset({"place", "weight"}),
    "protocol_net.transitions[].outputs[]": frozenset({"place", "weight"}),
    "amplitude": frozenset(
        {"amp_coupling_decay", "amp_coupling_strength", "epsilon", "mu"}
    ),
    "channels.*": frozenset(
        {
            "audit_serialisation",
            "coupling_participation",
            "derive_rule",
            "derived_from",
            "metric_semantics",
            "replay_semantics",
            "required",
            "role",
            "supervisor_visibility",
            "units",
        }
    ),
    "channel_groups.*": frozenset({"channels", "description", "required"}),
    "cross_channel_couplings[]": frozenset(
        {"mode", "source", "strength", "target", "template"}
    ),
}


def _walk(value: object, section: str, place: str) -> Iterator[str]:
    """Yield a notice for each unread key at ``place`` and below it.

    Free mappings, such as the settings of an extractor, are not entered.
    """
    if not any(known.startswith(section) for known in SECTION_KEYS):
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            yield from _walk(item, f"{section}[]", f"{place}[{index}]")
        return
    if not isinstance(value, dict):
        return
    known = SECTION_KEYS.get(section)
    prefix = f"{place}." if place else ""
    for key, item in value.items():
        if known is None:
            yield from _walk(item, f"{section}.*", f"{prefix}{key}")
        elif key in known:
            below = f"{section}.{key}" if section else str(key)
            yield from _walk(item, below, f"{prefix}{key}")
        else:
            near = get_close_matches(str(key), sorted(known), n=1)
            hint = f"; did you mean {near[0]!r}?" if near else ""
            yield f"nothing reads the key '{prefix}{key}'{hint}"


def unread_keys(document: Mapping[str, object]) -> tuple[str, ...]:
    """Return one notice for each key of a binding that has no effect.

    Parameters
    ----------
    document : Mapping[str, object]
        The parsed binding file, before the loader builds the specification.

    Returns
    -------
    tuple[str, ...]
        Notices in the order of the file, each with the place of the key and the
        nearest key that the loader knows. A ``policy`` other than
        ``policy.yaml`` is named too, because a run reads that file and no other.
    """
    notices = list(_walk(dict(document), "", ""))
    if document.get("imprint_model") and "imprint" in document:
        notices.append("nothing reads 'imprint' beside 'imprint_model'")
    policy = document.get("policy", POLICY_FILE)
    if policy != POLICY_FILE:
        notices.append(
            f"policy names {policy!r}, but a run reads {POLICY_FILE!r} beside the "
            "binding and no other file"
        )
    return tuple(notices)
