# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — bench reader lane drift guard

"""Every bench reader test runs in exactly one lane, and that lane refuses skips.

The default lanes leave ``tests/bench_readers`` out through ``norecursedirs``,
which both pytest and the shard planner read; the bench-readers job names the
directory and installs the extras. A test file there cannot fall out of both.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

from tools.pytest_shards import discover

pytest_plugins = ["pytester"]

ROOT = Path(__file__).resolve().parents[1]
LANE = "tests/bench_readers"
PYTEST_DEFAULT_NORECURSE = {
    "*.egg",
    ".*",
    "_darcs",
    "build",
    "CVS",
    "dist",
    "node_modules",
    "venv",
    "{arch}",
}


def _lane_modules() -> set[str]:
    """Return the test modules in the bench reader directory."""
    return {
        path.relative_to(ROOT).as_posix()
        for pattern in ("test_*.py", "*_test.py")
        for path in (ROOT / LANE).rglob(pattern)
    }


def _job() -> dict[str, Any]:
    """Return the bench-readers job of the integration workflow."""
    text = (ROOT / ".github/workflows/ci-integration.yml").read_text(encoding="utf-8")
    workflow = yaml.safe_load(text)
    job = workflow["jobs"]["bench-readers"]
    assert isinstance(job, dict)
    return job


def test_default_collection_leaves_the_lane_out() -> None:
    """pyproject keeps pytest's defaults and adds the bench reader directory."""
    with (ROOT / "pyproject.toml").open("rb") as handle:
        options = tomllib.load(handle)["tool"]["pytest"]["ini_options"]
    patterns = set(options["norecursedirs"])
    assert patterns >= PYTEST_DEFAULT_NORECURSE
    assert "bench_readers" in patterns


def test_the_shard_planner_selects_no_lane_module() -> None:
    """The planner every default shard uses drops each bench reader module."""
    modules = _lane_modules()
    assert len(modules) >= 3
    selected = set(discover(ROOT, "tests", []))
    assert not modules & selected
    assert "tests/test_bench_readers_lane.py" in selected


def test_the_job_installs_the_extras_and_collects_the_whole_directory() -> None:
    """The bench-readers job installs both locks and runs the directory itself."""
    runs = "\n".join(step.get("run", "") for step in _job()["steps"])
    assert "-r requirements/dev-lock.txt" in runs
    assert "-r requirements/bench-readers-lock.txt" in runs
    assert f"python -m pytest {LANE} " in runs
    lock = (ROOT / "requirements/bench-readers-lock.txt").read_text(encoding="utf-8")
    assert "\npyedflib==" in lock
    assert "\nwfdb==" in lock


@pytest.mark.parametrize(
    ("body", "outcome"),
    [
        ("def test_ok():\n    pass\n", pytest.ExitCode.OK),
        (
            "import pytest\n\ndef test_skip():\n    pytest.skip('no extra')\n",
            pytest.ExitCode.TESTS_FAILED,
        ),
        ("def test_bad():\n    assert False\n", pytest.ExitCode.TESTS_FAILED),
    ],
)
def test_the_lane_conftest_turns_a_skip_into_a_failure(
    pytester: pytest.Pytester, body: str, outcome: pytest.ExitCode
) -> None:
    """With the lane's conftest, a skipped test fails the run; others are unchanged."""
    conftest = (ROOT / LANE / "conftest.py").read_text(encoding="utf-8")
    pytester.makeconftest(conftest)
    pytester.makepyfile(test_case=body)
    assert pytester.runpytest_subprocess("-p", "no:cacheprovider").ret == outcome
