# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — keys of a binding file tests

"""A key that nothing reads is named, and the published schema knows every key.

The schema missed eight keys that shipped packs use, one pack did not satisfy it,
and a misspelt optional key was passed over without a word.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import yaml

from scpn_phase_orchestrator.binding import load_binding_spec
from scpn_phase_orchestrator.binding import types as binding_types
from scpn_phase_orchestrator.binding.key_inventory import SECTION_KEYS

ROOT = Path(__file__).resolve().parents[1]
BINDINGS = sorted(
    path
    for folder in ("domainpacks", "src")
    for path in (ROOT / folder).rglob("binding_spec.yaml")
)
SCHEMA = json.loads(
    (ROOT / "docs/specs/binding_spec.schema.json").read_text(encoding="utf-8")
)

#: The type that the loader builds from each section, with the keys that differ:
#: ``imprint`` and ``policy`` have no field.
SECTION_TYPES = {
    "layers[]": binding_types.HierarchyLayer,
    "oscillator_families.*": binding_types.OscillatorFamily,
    "coupling": binding_types.CouplingSpec,
    "objectives": binding_types.ObjectivePartition,
    "boundaries[]": binding_types.BoundaryDef,
    "actuators[]": binding_types.ActuatorMapping,
    "imprint": binding_types.ImprintSpec,
    "imprint_model": binding_types.ImprintSpec,
    "geometry_prior": binding_types.GeometrySpec,
    "protocol_net": binding_types.ProtocolNetSpec,
    "protocol_net.transitions[]": binding_types.ProtocolTransitionSpec,
    "amplitude": binding_types.AmplitudeSpec,
    "channels.*": binding_types.ChannelSpec,
    "channel_groups.*": binding_types.ChannelGroupSpec,
    "cross_channel_couplings[]": binding_types.CrossChannelCouplingSpec,
}


def _document(pack: str = "agent_coordination") -> dict[str, Any]:
    """Return the parsed binding of a shipped pack."""
    text = (ROOT / "domainpacks" / pack / "binding_spec.yaml").read_text("utf-8")
    document = yaml.safe_load(text)
    assert isinstance(document, dict)
    return document


def _write(folder: Path, document: dict[str, Any], suffix: str = ".yaml") -> Path:
    """Write a binding as YAML or JSON and return its path."""
    path = folder / f"binding_spec{suffix}"
    text = json.dumps(document) if suffix == ".json" else yaml.safe_dump(document)
    path.write_text(text, encoding="utf-8")
    return path


def _closed_sections(node: dict[str, Any], section: str) -> dict[str, set[str]]:
    """Return the keys of every section that the schema closes."""
    if "$ref" in node:
        node = SCHEMA["properties"][node["$ref"].rpartition("/")[2]]
    found: dict[str, set[str]] = {}
    entries = node.get("additionalProperties")
    if entries is False:
        found[section] = set(node["properties"])
        for key, below in node["properties"].items():
            found |= _closed_sections(below, f"{section}.{key}" if section else key)
    elif isinstance(entries, dict):
        found |= _closed_sections(entries, f"{section}.*")
    if "items" in node:
        found |= _closed_sections(node["items"], f"{section}[]")
    return found


def test_the_schema_and_the_loader_know_the_same_keys() -> None:
    assert _closed_sections(SCHEMA, "") == SECTION_KEYS


def test_the_inventory_names_what_the_loader_builds() -> None:
    built = {
        section: {field.name for field in fields(kind)}
        for section, kind in SECTION_TYPES.items()
    }
    root = {field.name for field in fields(binding_types.BindingSpec)}
    built[""] = root | {"imprint", "policy"}
    arcs = {f"protocol_net.transitions[].{side}[]" for side in ("inputs", "outputs")}
    assert built == {
        section: keys for section, keys in SECTION_KEYS.items() if section not in arcs
    }


@pytest.mark.parametrize("path", BINDINGS, ids=lambda path: path.parent.name)
def test_a_shipped_binding_satisfies_the_schema_and_has_no_unread_key(
    path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(SCHEMA).validate(document)
    load_binding_spec(path)
    assert caplog.messages == []


def _misspell_root(document: dict[str, Any]) -> None:
    document["amplitudes"] = {"mu": 1.0}


def _misspell_actuator(document: dict[str, Any]) -> None:
    document["actuators"][0]["rate_limit_per_steps"] = 0.1


def _misspell_channel(document: dict[str, Any]) -> None:
    document["channels"]["P"]["unit"] = "rad"


def _misspell_arc(document: dict[str, Any]) -> None:
    document["protocol_net"]["transitions"][1]["inputs"][0]["wieght"] = 2


def _unknown_key(document: dict[str, Any]) -> None:
    document["coupling"]["zzz"] = 1


def _number_as_key(document: dict[str, Any]) -> None:
    document["objectives"][7] = 1


def _other_policy(document: dict[str, Any]) -> None:
    document["policy"] = "night.yaml"


def _both_imprints(document: dict[str, Any]) -> None:
    model = {"decay_rate": 0.1, "saturation": 1.0}
    document |= {"imprint_model": model, "imprint": model}


CASES: list[tuple[Callable[[dict[str, Any]], None], str]] = [
    (_misspell_root, "nothing reads the key 'amplitudes'; did you mean 'amplitude'?"),
    (
        _misspell_actuator,
        "nothing reads the key 'actuators[0].rate_limit_per_steps'; "
        "did you mean 'rate_limit_per_step'?",
    ),
    (
        _misspell_channel,
        "nothing reads the key 'channels.P.unit'; did you mean 'units'?",
    ),
    (
        _misspell_arc,
        "nothing reads the key 'protocol_net.transitions[1].inputs[0].wieght'; "
        "did you mean 'weight'?",
    ),
    (_unknown_key, "nothing reads the key 'coupling.zzz'"),
    (_number_as_key, "nothing reads the key 'objectives.7'"),
    (
        _other_policy,
        "policy names 'night.yaml', but a run reads 'policy.yaml' beside the "
        "binding and no other file",
    ),
    (_both_imprints, "nothing reads 'imprint' beside 'imprint_model'"),
]


@pytest.mark.parametrize("suffix", [".yaml", ".json"])
@pytest.mark.parametrize(("change", "notice"), CASES, ids=lambda case: str(case)[:40])
def test_a_key_without_effect_is_named(
    tmp_path: Path,
    change: Callable[[dict[str, Any]], None],
    notice: str,
    suffix: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    document = _document()
    change(document)
    load_binding_spec(_write(tmp_path, document, suffix))
    assert caplog.messages == [f"binding_spec{suffix}: {notice}"]


@pytest.mark.parametrize(
    "change", [_misspell_root, _misspell_actuator, _misspell_arc, _other_policy]
)
def test_the_schema_refuses_what_nothing_reads(
    change: Callable[[dict[str, Any]], None],
) -> None:
    document = _document()
    change(document)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.Draft202012Validator(SCHEMA).validate(document)


def test_settings_that_an_author_names_are_free(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    document = _document()
    family = next(iter(document["oscillator_families"].values()))
    family["config"] = {"anything": {"name": "x", "nested": [{"deeper": 1}]}}
    document["coupling"]["templates"] = {"mine": {"matrix": [[0.0]]}}
    document["value_alignment"] = {"own": 1}
    document["drivers"]["physical"]["own"] = 1
    document["amplitude"] = None
    load_binding_spec(_write(tmp_path, document))
    assert caplog.messages == []


def test_the_command_prints_the_key_on_standard_error(tmp_path: Path) -> None:
    document = _document()
    _misspell_actuator(document)
    path = _write(tmp_path, document)
    program = "from scpn_phase_orchestrator.runtime.cli import main; main()"
    result = subprocess.run(
        [sys.executable, "-c", program, "validate", str(path)],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0
    assert result.stdout.startswith("Valid\n")
    assert result.stderr == f"binding_spec.yaml: {CASES[1][1]}\n"
