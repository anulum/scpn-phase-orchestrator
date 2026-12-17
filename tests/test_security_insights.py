# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Security Insights structure and truth

"""Hold SECURITY-INSIGHTS.yml to Security Insights 2.2.0 and to what runs.

The structural checks cover the fields and value forms of schema 2.2.0 that the
file uses. The truth checks tie each listed tool to the workflow or hook that
runs it, its ``ci`` and ``release`` flags to the stage that runs it, and its
``adhoc`` flag to whether that workflow can be started on demand, so the file
cannot claim a scanner the repository no longer runs.
"""

from __future__ import annotations

import datetime
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
REPOSITORY = "https://github.com/anulum/scpn-phase-orchestrator"
EMAIL = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
STATUSES = {
    "active",
    "abandoned",
    "concept",
    "inactive",
    "moved",
    "suspended",
    "unsupported",
    "WIP",
}
TOOL_TYPES = {"fuzzing", "container", "secret", "SCA", "SAST", "other"}
SECURITY_WORKFLOW = "ci-security-assurance.yml"

# Tool -> (file carrying its command, the command text, workflow that runs it,
# whether it runs on pushes and pull requests, whether it runs on release tags).
TOOL_CARRIERS: dict[str, tuple[str, str, str, bool, bool]] = {
    "CodeQL": ("codeql.yml", "codeql-action/analyze@", "codeql.yml", True, False),
    "Bandit": (
        SECURITY_WORKFLOW,
        "bandit -r src/ -c pyproject.toml",
        "ci.yml",
        True,
        False,
    ),
    "Semgrep": (SECURITY_WORKFLOW, "semgrep scan", "ci.yml", True, False),
    "Gitleaks": (
        "../../.pre-commit-config.yaml",
        "id: gitleaks",
        "pre-commit.yml",
        True,
        False,
    ),
    "pip-audit": (
        SECURITY_WORKFLOW,
        "pip-audit --require-hashes",
        "ci.yml",
        True,
        False,
    ),
    "OSV-Scanner": (
        "osv-scan.yml",
        'osv-scanner" scan source --config osv-scanner.toml',
        "osv-scan.yml",
        True,
        False,
    ),
    "cargo-audit": (SECURITY_WORKFLOW, "cargo audit --file", "ci.yml", True, False),
    "cargo-deny": (SECURITY_WORKFLOW, "cargo deny check", "ci.yml", True, False),
    "dependency-review-action": (
        "dependency-review.yml",
        "actions/dependency-review-action@",
        "dependency-review.yml",
        True,
        False,
    ),
    "ClusterFuzzLite": (
        "clusterfuzzlite.yml",
        "clusterfuzzlite/actions/run_fuzzers@",
        "clusterfuzzlite.yml",
        True,
        False,
    ),
    "Trivy": ("publish.yml", "aquasecurity/trivy-action@", "publish.yml", False, True),
    "Grype": ("publish.yml", "anchore/grype:", "publish.yml", False, True),
    "zizmor": ("ci-static-analysis.yml", "zizmor --offline", "ci.yml", True, False),
    "OpenSSF Scorecard": (
        "scorecard.yml",
        "ossf/scorecard-action@",
        "scorecard.yml",
        True,
        False,
    ),
}


def _document() -> dict[str, Any]:
    """Return SECURITY-INSIGHTS.yml as a mapping."""
    text = (ROOT / "SECURITY-INSIGHTS.yml").read_text(encoding="utf-8")
    loaded = yaml.safe_load(text)
    assert isinstance(loaded, dict)
    return loaded


def _tools() -> dict[str, dict[str, Any]]:
    """Return the listed security tools by name."""
    tools = _document()["repository"]["security"]["tools"]
    return {tool["name"]: tool for tool in tools}


def _contact(value: object) -> None:
    """Assert one contact: a name, a primary flag and an e-mail address."""
    assert isinstance(value, dict)
    assert isinstance(value["name"], str)
    assert value["primary"] in (True, False)
    assert EMAIL.match(str(value["email"]))


def _repository_file(url: object) -> Path:
    """Map a link to a file of this repository onto its path; it must exist."""
    text = str(url)
    prefix = REPOSITORY + "/blob/main/"
    assert text.startswith(prefix), text
    path = ROOT / text.removeprefix(prefix)
    assert path.is_file(), text
    return path


def _triggers(workflow: str) -> dict[str, Any]:
    """Return the events that start one workflow and their filters."""
    text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
    loaded = yaml.safe_load(text)
    assert isinstance(loaded, dict), workflow
    events = loaded.get("on", loaded.get(True))
    assert isinstance(events, dict), workflow
    return events


def test_header_dates_version_and_url() -> None:
    """The header names schema 2.2.0, past ISO dates and the file's own URL."""
    header = _document()["header"]
    assert header["schema-version"] == "2.2.0"
    today = datetime.datetime.now(datetime.UTC).date()
    for key in ("last-updated", "last-reviewed"):
        assert datetime.date.fromisoformat(str(header[key])) <= today
    assert _repository_file(header["url"]) == ROOT / "SECURITY-INSIGHTS.yml"


def test_project_contacts_reporting_and_documents() -> None:
    """The project names its administrator, a private route and real documents."""
    project = _document()["project"]
    assert project["administrators"]
    for contact in project["administrators"]:
        _contact(contact)
    reporting = project["vulnerability-reporting"]
    assert reporting["reports-accepted"] is True
    assert reporting["bug-bounty-available"] is False
    _contact(reporting["contact"])
    assert _repository_file(reporting["policy"]) == ROOT / "SECURITY.md"
    _repository_file(project["roadmap"])
    for key in ("code-of-conduct", "support-policy"):
        _repository_file(project["documentation"][key])
    for repository in project["repositories"]:
        assert repository["url"] == REPOSITORY


def test_repository_status_licence_documents_and_release() -> None:
    """Status, licence, documents and distribution points use the schema forms."""
    repository = _document()["repository"]
    assert repository["url"] == REPOSITORY
    assert repository["status"] in STATUSES
    for contact in repository["core-team"]:
        _contact(contact)
    licence = {
        "url": REPOSITORY + "/blob/main/LICENSE",
        "expression": "AGPL-3.0-or-later",
    }
    assert repository["license"] == repository["release"]["license"] == licence
    for url in repository["documentation"].values():
        _repository_file(url)
    _repository_file(repository["release"]["changelog"])
    points = [point["uri"] for point in repository["release"]["distribution-points"]]
    assert points == [
        "https://pypi.org/project/scpn-phase-orchestrator/",
        "https://pypi.org/project/spo-kernel/",
        REPOSITORY + "/pkgs/container/scpn-phase-orchestrator",
        REPOSITORY + "/releases",
    ]


def test_every_tool_uses_the_schema_value_forms() -> None:
    """Each tool has a known type, rulesets, three boolean flags and no results."""
    tools = _tools()
    assert tools
    for tool in tools.values():
        assert tool["type"] in TOOL_TYPES and tool["rulesets"]
        assert set(tool["integration"]) == {"adhoc", "ci", "release"}
        assert all(isinstance(flag, bool) for flag in tool["integration"].values())
        assert tool["results"] == {}


@pytest.mark.parametrize("name", sorted(TOOL_CARRIERS))
def test_listed_tool_runs_where_its_flags_say(name: str) -> None:
    """The command is in its carrier, and the flags match the stage that runs it."""
    carrier, command, workflow, on_ci, on_release = TOOL_CARRIERS[name]
    assert command in (WORKFLOWS / carrier).read_text(encoding="utf-8")
    events = _triggers(workflow)
    if on_release:
        assert events["push"] == {"tags": ["v*"]}
    else:
        assert "push" in events or "pull_request" in events
    flags = _tools()[name]["integration"]
    assert (flags["ci"], flags["release"]) == (on_ci, on_release)
    assert flags["adhoc"] is ("workflow_dispatch" in events)


def test_the_tool_list_is_exactly_the_tools_with_a_known_carrier() -> None:
    """No listed tool lacks a carrier, and no carrier lacks its listing."""
    assert sorted(_tools()) == sorted(TOOL_CARRIERS)


def test_semgrep_rulesets_are_the_configs_the_scan_passes() -> None:
    """The Semgrep rulesets are exactly the ``--config`` values of the CI scan."""
    workflow = (WORKFLOWS / SECURITY_WORKFLOW).read_text(encoding="utf-8")
    configs = re.findall(r"--config (\S+)", workflow)
    assert _tools()["Semgrep"]["rulesets"] == configs


def test_security_policy_supports_only_the_current_release_line() -> None:
    """SECURITY.md supports the minor line of the package version only."""
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    version = re.search(r'^version = "(\d+)\.(\d+)\.', pyproject, re.MULTILINE)
    assert version
    line = f"{version.group(1)}.{version.group(2)}"
    policy = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert f"| {line}.x   | Yes       |" in policy
    assert f"| < {line}   | No        |" in policy
    assert "Security fixes only" not in policy
