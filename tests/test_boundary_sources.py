# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — sources of boundary values tests

"""A boundary that nothing would check is refused or named.

79 of the 86 boundaries of the shipped packs, 42 of them hard, named a variable
that no run measures. ``spo run`` and the live server never checked them and said
nothing.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner

from scpn_phase_orchestrator.binding import load_binding_spec, validate_binding_spec
from scpn_phase_orchestrator.binding.boundary_sources import (
    boundary_source_errors,
    run_variables,
    unchecked_boundaries,
)
from scpn_phase_orchestrator.runtime.cli import main
from scpn_phase_orchestrator.runtime.server import SimulationState
from scpn_phase_orchestrator.runtime.simulation import simulate

ROOT = Path(__file__).resolve().parents[1]
PACKS = sorted((ROOT / "domainpacks").glob("*/binding_spec.yaml"))


def _binding(folder: Path, **boundary: object) -> Path:
    """Write the minimal pack with one boundary."""
    minimal = ROOT / "domainpacks" / "minimal_domain" / "binding_spec.yaml"
    data: dict[str, Any] = yaml.safe_load(minimal.read_text(encoding="utf-8"))
    data["boundaries"] = [{"name": "limit", "upper": 90.0, **boundary}]
    path = folder / "binding_spec.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_a_hard_boundary_that_could_never_act_is_refused(tmp_path: Path) -> None:
    """The check, the run and the server refuse it and say what to do."""
    path = _binding(tmp_path, variable="temperature_c", severity="hard")
    spec = load_binding_spec(path)

    (error,) = validate_binding_spec(spec)
    assert "no run measures 'temperature_c'" in error
    assert "source: caller" in error
    for start in (lambda: simulate(spec, steps=1), lambda: SimulationState(spec)):
        with pytest.raises(ValueError, match="this hard boundary would never act"):
            start()
    result = CliRunner().invoke(main, ["validate", str(path)])
    assert result.exit_code == 1
    assert "never act" in result.output


@pytest.mark.parametrize(
    ("boundary", "notice"),
    [
        (
            {"severity": "soft"},
            "soft boundary 'limit' is not checked by a run: "
            "nothing measures 'temperature_c'",
        ),
        (
            {"severity": "hard", "source": "caller"},
            "hard boundary 'limit' is not checked by a run: "
            "the caller supplies 'temperature_c'",
        ),
    ],
)
def test_every_other_unchecked_boundary_is_named(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    boundary: dict[str, object],
    notice: str,
) -> None:
    """The binding is valid, and both the check and the log of a run say it."""
    path = _binding(tmp_path, variable="temperature_c", **boundary)
    spec = load_binding_spec(path)
    assert validate_binding_spec(spec) == []

    with caplog.at_level(logging.WARNING):
        simulate(spec, steps=1)

    assert notice in caplog.messages
    result = CliRunner().invoke(main, ["validate", str(path)])
    assert result.exit_code == 0
    assert f"NOTE: {notice}" in result.output


@pytest.mark.parametrize("variable", ["R", "R_1", "pac_max"])
def test_a_measured_variable_needs_no_source(tmp_path: Path, variable: str) -> None:
    """The run checks it, so there is nothing to say."""
    spec = load_binding_spec(_binding(tmp_path, variable=variable, severity="hard"))

    assert variable in run_variables(spec)
    assert validate_binding_spec(spec) == []
    assert unchecked_boundaries(spec) == []


def test_an_unknown_source_is_refused(tmp_path: Path) -> None:
    """A misspelt source does not switch the check off."""
    path = _binding(
        tmp_path, variable="temperature_c", severity="hard", source="Caller"
    )

    errors = validate_binding_spec(load_binding_spec(path))

    assert any("source must be one of ['caller', 'run']" in e for e in errors)
    assert any("would never act" in error for error in errors)


@pytest.mark.parametrize("path", PACKS, ids=lambda path: path.parent.name)
def test_every_boundary_of_a_shipped_pack_says_where_its_value_comes_from(
    path: Path,
) -> None:
    """Measured by the run, or supplied by the caller; none is forgotten."""
    spec = load_binding_spec(path)

    assert boundary_source_errors(spec) == []
    assert not [n for n in unchecked_boundaries(spec) if "nothing measures" in n]
