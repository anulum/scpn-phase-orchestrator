# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — random test order probe wiring
"""The random-order probe runs the gate's selection unsharded; other runs stay ordered.

Random order is introduced as a probe before it becomes a gate. These tests pin the
probe's wiring: the plugin is locked everywhere and off by default, the probe runs one
unsharded job over the same test selection as the main test shards, the seed is
recorded, and a manual seed reaches the shell only through the environment.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / ".github" / "workflows" / "random-order-probe.yml"
QUALITY = ROOT / ".github" / "workflows" / "ci-python-quality.yml"
DEV_LOCKS = sorted((ROOT / "requirements").glob("dev-lock*.txt"))


def _probe() -> dict[Any, Any]:
    """Return the parsed probe workflow."""
    document = yaml.safe_load(PROBE.read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    return document


def _selection(text: str) -> tuple[set[str], set[str], str, str]:
    """Return the ignores, ignore globs, marker and keyword of a pytest call."""
    ignores = set(re.findall(r"--ignore (tests/[\w/.]+\.py)", text))
    globs = set(re.findall(r"--ignore(?:-glob)? '(tests/[\w/.*]+)'", text))
    marker = re.search(r'-m "([^"]+)"', text)
    keyword = re.search(r'-k "([^"]+)"', text)
    assert marker is not None
    assert keyword is not None
    return ignores, globs, marker.group(1), keyword.group(1)


def test_the_plugin_is_off_in_every_run_but_the_probe() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    addopts = pyproject["tool"]["pytest"]["ini_options"]["addopts"].split()
    assert addopts[addopts.index("-p") + 1] == "no:randomly"
    dev = pyproject["project"]["optional-dependencies"]["dev"]
    assert [spec for spec in dev if spec.startswith("pytest-randomly")] == [
        "pytest-randomly>=5.1,<6.0"
    ]


def test_every_dev_lock_pins_the_same_plugin_release() -> None:
    assert len(DEV_LOCKS) == 5
    pins = {
        lock.name: re.findall(
            r"^pytest-randomly==(\S+) \\$", lock.read_text(encoding="utf-8"), re.M
        )
        for lock in DEV_LOCKS
    }
    assert all(versions == ["5.1.0"] for versions in pins.values()), pins


def test_the_probe_is_one_unsharded_scheduled_job() -> None:
    workflow = _probe()
    triggers = workflow[True]
    assert set(triggers) == {"schedule", "workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    assert list(workflow["jobs"]) == ["probe"]
    job = workflow["jobs"]["probe"]
    assert "strategy" not in job
    assert "needs" not in job


def test_the_probe_records_the_seed_and_runs_in_that_order() -> None:
    steps = {step.get("name"): step for step in _probe()["jobs"]["probe"]["steps"]}
    seed = steps["Choose and record the seed"]
    assert seed["env"] == {"REQUESTED_SEED": "${{ inputs.seed }}"}
    assert "${{" not in seed["run"]
    assert "GITHUB_STEP_SUMMARY" in seed["run"]
    assert "secrets.randbelow" in seed["run"]
    run = steps["Run the whole suite in random order"]
    assert run["env"] == {"SEED": "${{ steps.seed.outputs.seed }}"}
    command = run["run"]
    assert "${{" not in command
    assert "python -m pytest tests -o addopts=" in command
    assert '-p randomly --randomly-seed="$SEED"' in command
    assert "--shard" not in command


def test_the_probe_selects_what_the_test_shards_select() -> None:
    probe = _probe()["jobs"]["probe"]
    command = next(
        step["run"]
        for step in probe["steps"]
        if step.get("name") == "Run the whole suite in random order"
    )
    quality = QUALITY.read_text(encoding="utf-8")
    start = quality.index("  test:\n")
    shard_job = quality[start : quality.index("  test-timings:\n", start)]
    probe_ignores, probe_globs, probe_marker, probe_keyword = _selection(command)
    shard_ignores, shard_globs, shard_marker, shard_keyword = _selection(shard_job)
    assert probe_ignores == shard_ignores
    assert probe_globs == shard_globs
    assert (probe_marker, probe_keyword) == (shard_marker, shard_keyword)
    assert probe["env"] == {"HYPOTHESIS_PROFILE": "ci"}
