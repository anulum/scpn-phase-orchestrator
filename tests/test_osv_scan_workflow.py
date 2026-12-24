# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — OSV scan workflow policy tests
"""Every lock file is scanned for known vulnerabilities on each change and weekly.

The OSV scan workflow installs the osv-scanner release binary only after its
SHA-256 matches the published digest, then scans every tracked lock and
requirements file and the Go module. These tests pin the triggers, the
permissions, the verified binary and the coverage of the scan, so that a new
lock file cannot escape it, and they hold the scanner's suppressions to the
same dated exceptions the pip-audit step carries.
"""

from __future__ import annotations

import datetime as dt
import re
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import yaml

from tests.test_pip_audit_suppressions import review_dates

ROOT = Path(__file__).resolve().parents[1]
_PINNED = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")
_LOCK_NAMES = re.compile(
    r"(^|/)(requirements[^/]*\.txt|requirements/[^/]+\.txt|Cargo\.lock|"
    r"pnpm-lock\.yaml|package-lock\.json|yarn\.lock|uv\.lock|poetry\.lock|"
    r"Pipfile\.lock|go\.mod|Gemfile\.lock|composer\.lock)$"
)


def _workflow() -> dict[str, Any]:
    """Load the workflow; YAML 1.1 reads the `on` key as True, so restore it."""
    text = (ROOT / ".github/workflows/osv-scan.yml").read_text(encoding="utf-8")
    payload = yaml.safe_load(text)
    assert isinstance(payload, dict)
    if True in payload:
        payload["on"] = payload.pop(True)
    return payload


def _steps() -> list[dict[str, Any]]:
    """Return the steps of the single scan job."""
    (job,) = _workflow()["jobs"].values()
    steps = job["steps"]
    assert isinstance(steps, list)
    return steps


def _step(name: str) -> dict[str, Any]:
    """Return the one step with the given name."""
    (step,) = [step for step in _steps() if step.get("name") == name]
    return step


def _git_files(*patterns: str) -> set[str]:
    """Return the tracked files matching the pathspecs (all files when none)."""
    git = shutil.which("git")
    assert git is not None
    listed = subprocess.run(
        [git, "ls-files", "-z", "--", *patterns],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    return {name for name in listed.split("\0") if name}


def _suppressions() -> list[dict[str, Any]]:
    """Return the scanner's ignored advisories from osv-scanner.toml."""
    with (ROOT / "osv-scanner.toml").open("rb") as handle:
        config = tomllib.load(handle)
    entries = config["IgnoredVulns"]
    assert isinstance(entries, list)
    return entries


def test_scans_on_change_weekly_and_on_demand() -> None:
    """Pushes and pull requests to main, a weekly schedule and dispatch run it."""
    triggers = _workflow()["on"]
    assert triggers["push"] == {"branches": ["main"]}
    assert triggers["pull_request"] == {"branches": ["main"]}
    assert len(triggers["schedule"]) == 1
    assert "workflow_dispatch" in triggers


def test_permissions_are_read_only_and_actions_pinned() -> None:
    """No workflow scope, contents read for the job, pinned actions, egress first."""
    workflow = _workflow()
    assert workflow["permissions"] == {}
    (job,) = workflow["jobs"].values()
    assert job["permissions"] == {"contents": "read"}
    steps = _steps()
    assert all(_PINNED.match(step["uses"]) for step in steps if "uses" in step)
    assert steps[0]["uses"].startswith("step-security/harden-runner@")


def test_scanner_binary_is_checked_against_the_published_digest() -> None:
    """The release binary is used only after a strict SHA-256 check."""
    install = _step("Install the verified osv-scanner release binary")
    assert install["env"] == {
        "OSV_SCANNER_VERSION": "2.8.1",
        "OSV_SCANNER_SHA256": (
            "57f5f728d1d2e5fe74c38e9e900d3ce707316b206360cfc3a798eb997d183b1f"
        ),
    }
    assert "sha256sum --check --strict" in install["run"]
    assert "--proto '=https'" in install["run"]


def test_every_tracked_lock_file_is_scanned() -> None:
    """The scan step's pathspecs select exactly the tracked lock files."""
    scan = _step("Scan every lock and requirements file")
    match = re.search(r"git ls-files -z -- (.+?)\)", scan["run"])
    assert match is not None
    patterns = re.findall(r"'([^']+)'", match.group(1))
    scanned = _git_files(*patterns)
    lock_files = {path for path in _git_files() if _LOCK_NAMES.search(path)}
    assert scanned == lock_files
    assert {"requirements-dev.txt", "uv.lock", "go/go.mod"} <= scanned


def test_scan_reads_the_repository_configuration() -> None:
    """The scan passes osv-scanner.toml, the only place a suppression may live."""
    scan = _step("Scan every lock and requirements file")
    assert "scan source --config osv-scanner.toml" in scan["run"]


def test_every_suppression_is_dated_reasoned_and_matches_pip_audit() -> None:
    """Each ignored advisory lapses by pip-audit's review date and names a reason.

    pip-audit ignores the same advisories in the security workflow, each under
    a comment paragraph with its review-by date; the scanner may suppress
    nothing else and may not outlast that date.
    """
    review_by = review_dates(
        (ROOT / ".github/workflows/ci-security-assurance.yml").read_text(
            encoding="utf-8"
        )
    )
    entries = _suppressions()
    assert entries
    for entry in entries:
        assert entry["id"] in review_by
        assert isinstance(entry["ignoreUntil"], dt.datetime)
        assert entry["ignoreUntil"].tzinfo is not None
        assert entry["ignoreUntil"].date() <= review_by[entry["id"]]
        assert "no fixed release" in entry["reason"]


def _requirement_lines(name: str) -> set[str]:
    """Return the requirements of a file, without comments and options."""
    lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
    return {line for line in lines if line and not line.startswith(("#", "-r "))}


def test_the_requirement_files_repeat_the_declared_ranges() -> None:
    """A floor raised in ``pyproject.toml`` alone would leave an old one elsewhere."""
    with (ROOT / "pyproject.toml").open("rb") as handle:
        payload = tomllib.load(handle)
    runtime = set(payload["project"]["dependencies"])
    extras = payload["project"]["optional-dependencies"]
    assert runtime <= _requirement_lines("requirements/fusion-exchange.in")
    assert runtime <= _requirement_lines("requirements.txt")
    assert _requirement_lines("requirements.txt") <= runtime | set(extras["server"])
    assert set(extras["dev"]) <= _requirement_lines("requirements-dev.txt")
    build = set(payload["build-system"]["requires"])
    assert build == _requirement_lines("requirements/build-tools.in")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    (starlette,) = re.findall(r"`(starlette[<>=][^`]*)`", readme)
    assert starlette in extras["server"]


def test_dev_requirements_carry_the_security_floors() -> None:
    """Open-ended floors lift three transitive packages above their advisories.

    The scanner resolves a bounded range to the lowest release a dependency
    admits, so these floors carry no upper bound; the bounded pygments line of
    the canonical dev extra stays beside its floor.
    """
    lines = (ROOT / "requirements-dev.txt").read_text(encoding="utf-8").splitlines()
    assert {"idna>=3.15", "py>=1.10.0", "pygments>=2.20"} <= set(lines)
    assert "pygments>=2.20,<3.0" in lines
