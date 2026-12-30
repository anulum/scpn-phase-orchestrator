# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Latest dependency canary tests

"""The canary tests the newest admitted versions like the gates test the locks.

It installs releases that nobody has reviewed, so it must hold no secret and no
write permission, and every download must still match its published hash.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
CANARY = WORKFLOWS / "latest-dependency-canary.yml"
LOCK = "requirements/dev-lock.txt"
STEPS = [
    "Install the resolver (lockfile)",
    "Resolve the newest versions",
    "Record what differs from the committed lock",
    "Install them with their hashes",
    "Put the committed lock back",
    "Type check",
    "Tests of the main shards",
]


def _workflow(path: Path) -> dict[Any, Any]:
    """Return a parsed workflow."""
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    return document


def _steps() -> dict[str, dict[str, Any]]:
    """Return the shell steps of the canary by name, in order."""
    job = _workflow(CANARY)["jobs"]["canary"]
    return {step["name"]: step for step in job["steps"] if "run" in step}


def _selection(command: str) -> tuple[list[str], str, str]:
    """Return the ignored files, the marker and the keyword of a pytest call."""
    ignored = re.findall(r"--ignore(?:-glob)? '?(tests/[\w/.*]+)", command)
    (marker,) = re.findall(r'-m "([^"]+)"', command)
    (keyword,) = re.findall(r'-k "([^"]+)"', command)
    return sorted(ignored), marker, keyword


def test_the_canary_runs_weekly_and_holds_nothing_worth_stealing() -> None:
    """It is scheduled, only reads the repository and nothing waits for it."""
    text = CANARY.read_text(encoding="utf-8")
    workflow = _workflow(CANARY)
    assert workflow[True] == {
        "schedule": [{"cron": "41 4 * * 1"}],
        "workflow_dispatch": None,
    }
    assert workflow["permissions"] == {"contents": "read"}
    assert list(workflow["jobs"]) == ["canary"]
    assert "permissions" not in workflow["jobs"]["canary"]
    assert "secrets." not in text
    assert "github.token" not in text
    assert "persist-credentials: false" in text


def test_the_canary_uses_the_actions_of_the_gates() -> None:
    """Each action has the commit that the main test job pins."""
    job = _workflow(CANARY)["jobs"]["canary"]
    used = [step["uses"] for step in job["steps"] if "uses" in step]
    quality = _workflow(WORKFLOWS / "ci-python-quality.yml")["jobs"]["test"]
    gate = {step["uses"] for step in quality["steps"] if "uses" in step}
    assert len(used) == 3
    assert set(used) <= gate


def test_the_canary_resolves_first_and_installs_only_what_matches_a_hash() -> None:
    """The newest versions replace the lock before anything is installed from it."""
    steps = _steps()
    assert list(steps) == STEPS
    assert steps[STEPS[1]]["run"] == (
        "python tools/refresh_dependency_locks.py --upgrade --only dev-lock.txt"
    )
    install = "pip install --require-hashes --no-deps -r"
    assert steps[STEPS[0]]["run"] == f"{install} requirements/lock-tools.txt"
    assert steps[STEPS[3]]["run"].startswith(f"{install} {LOCK} && ")


def test_the_canary_checks_what_the_gates_check() -> None:
    """The type check and the selection of tests are those of the gates."""
    steps = _steps()
    static = (WORKFLOWS / "ci-static-analysis.yml").read_text(encoding="utf-8")
    assert f"- run: {steps['Type check']['run']}\n" in static
    quality = _workflow(WORKFLOWS / "ci-python-quality.yml")["jobs"]["test"]["steps"]
    (select,) = [s["run"] for s in quality if "--shard" in s.get("run", "")]
    (shard,) = [s["run"] for s in quality if 'pytest "${modules' in s.get("run", "")]
    ignored, marker, keyword = _selection(steps["Tests of the main shards"]["run"])
    assert ignored == sorted(re.findall(r"--ignore '?(tests/[\w/.*]+)", select))
    assert (marker, keyword) == _selection(shard)[1:]


def test_the_tests_run_after_a_failed_type_check_but_not_without_an_install() -> None:
    """One finding does not hide the other, and a failed install is one failure."""
    steps = _steps()
    assert "if" not in steps["Type check"]
    condition = "${{ !cancelled() && steps.install.outcome == 'success' }}"
    assert steps["Tests of the main shards"]["if"] == condition
    assert steps["Install them with their hashes"]["id"] == "install"


def test_the_record_names_each_change_and_the_committed_lock_returns(
    tmp_path: Path,
) -> None:
    """The summary keeps the versions without the hashes, and the tree is clean."""
    lock = tmp_path / LOCK
    lock.parent.mkdir()
    committed = "attrs==26.1.0 \\\n    --hash=sha256:aa\n    # via pytest\n"
    lock.write_text(committed, encoding="utf-8", newline="\n")
    summary = tmp_path / "summary"
    environment = {
        **{name: value for name, value in os.environ.items() if name[:4] != "GIT_"},
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GITHUB_STEP_SUMMARY": str(summary),
    }
    git, bash = shutil.which("git"), shutil.which("bash")
    assert git is not None and bash is not None
    for command in (["init", "--quiet"], ["add", LOCK]):
        subprocess.run([git, *command], cwd=tmp_path, env=environment, check=True)
    lock.write_text(
        "attrs==26.2.0 \\\n    --hash=sha256:bb\n    # via pytest\n"
        'tomli==2.4.0 ; python_version < "3.13" \\\n    --hash=sha256:cc\n',
        encoding="utf-8",
        newline="\n",
    )
    steps = _steps()
    # A file, as on the hosted runner: bash on Windows takes one backslash of two
    # out of a script that is given as an argument.
    script = tmp_path / "step.sh"
    for name in (STEPS[2], STEPS[4]):
        script.write_text(steps[name]["run"], encoding="utf-8", newline="\n")
        subprocess.run(
            [bash, "-e", script.name],
            cwd=tmp_path,
            env=environment,
            check=True,
        )
    assert summary.read_text(encoding="utf-8") == (
        "## Changes to requirements/dev-lock.txt\n\n```diff\n"
        "-attrs==26.1.0\n+attrs==26.2.0\n"
        '+tomli==2.4.0 ; python_version < "3.13"\n```\n'
    )
    assert lock.read_text(encoding="utf-8") == committed
