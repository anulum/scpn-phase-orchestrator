# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Workflow security policy tests

"""Workflow security invariants that hold without the workflow linters installed.

The lint job runs ``actionlint`` and ``zizmor`` on every push. These tests pin
the properties those audits found and the wiring of the audits themselves, so a
regression fails in every test run as well:

- every checkout drops its credentials once the repository is on disk;
- no ``run`` block expands an event field or a workflow input inline;
- only the two publishing jobs may request an OIDC token;
- the two workflow linters run, actionlint from a release binary verified against
  a pinned SHA-256 and zizmor from a hash-locked tool lock.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
_INLINE_EXPANSION = re.compile(r"\$\{\{\s*(github\.event\.|inputs\.)")


def _document(path: Path) -> dict[str, Any]:
    """Return a workflow file as a mapping."""
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(document, dict), path.name
    return document


def _steps(path: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield ``(job name, step)`` for every step of every job in a workflow."""
    jobs = _document(path).get("jobs", {})
    assert isinstance(jobs, dict), path.name
    for name, job in jobs.items():
        for step in job.get("steps", []) if isinstance(job, dict) else []:
            assert isinstance(step, dict), f"{path.name}:{name}"
            yield str(name), step


def test_every_checkout_drops_its_credentials() -> None:
    """No job keeps the checkout token in the repository's Git configuration."""
    checked = 0
    for path in WORKFLOWS:
        for job, step in _steps(path):
            if str(step.get("uses", "")).startswith("actions/checkout@"):
                checked += 1
                assert step.get("with", {}).get("persist-credentials") is False, (
                    f"{path.name}:{job}"
                )
    assert checked >= 55


def test_no_run_block_expands_an_event_field_or_input_inline() -> None:
    """Event fields and inputs reach shell code only through the environment."""
    checked = 0
    for path in WORKFLOWS:
        for job, step in _steps(path):
            script = step.get("run")
            if isinstance(script, str):
                checked += 1
                assert _INLINE_EXPANSION.search(script) is None, (
                    f"{path.name}:{job}:{step.get('name')}"
                )
    assert checked >= 100


def test_only_the_publishing_jobs_request_an_oidc_token() -> None:
    """The publish workflow reads by default; OIDC is granted per job only."""
    document = _document(ROOT / ".github" / "workflows" / "publish.yml")
    assert document["permissions"] == {"contents": "read"}
    granted = {
        name
        for name, job in document["jobs"].items()
        if isinstance(job, dict)
        and job.get("permissions", {}).get("id-token") == "write"
    }
    assert granted == {"publish-pypi", "publish-spo-kernel", "build-container"}


def test_lint_job_runs_both_workflow_linters_from_pinned_sources() -> None:
    """Actionlint is checksum-verified first; zizmor is hash-locked, gates at medium."""
    path = ROOT / ".github" / "workflows" / "ci-static-analysis.yml"
    steps = {str(step.get("name")): step for job, step in _steps(path) if job == "lint"}
    lint = steps["Workflow lint (actionlint)"]
    assert re.fullmatch(r"[0-9a-f]{64}", lint["env"]["ACTIONLINT_SHA256"])
    assert re.fullmatch(r"\d+\.\d+\.\d+", lint["env"]["ACTIONLINT_VERSION"])
    script = lint["run"]
    assert script.index("sha256sum -c -") < script.index(
        '"$RUNNER_TEMP/actionlint" -color'
    )
    audit = steps["Workflow security audit (zizmor)"]["run"]
    assert (
        "pip install --require-hashes --no-deps -r requirements/workflow-lint-tools.txt"
        in audit
    )
    assert "zizmor --offline --min-severity medium .github/workflows" in audit
    lock = (ROOT / "requirements" / "workflow-lint-tools.txt").read_text(
        encoding="utf-8"
    )
    assert re.search(
        r"^zizmor==\d+\.\d+\.\d+ \\\n    --hash=sha256:[0-9a-f]{64}", lock, re.MULTILINE
    )


def test_no_run_for_a_tag_is_cut_off_by_another() -> None:
    """A release must not stay half uploaded; PyPI replaces no file."""
    for_tags = {}
    for path in WORKFLOWS:
        document = {str(key): value for key, value in _document(path).items()}
        events = document["True"]  # YAML 1.1 reads the key ``on`` as true
        if isinstance(events, dict) and "tags" in (events.get("push") or {}):
            for_tags[path.name] = document["concurrency"]["cancel-in-progress"]
    assert for_tags == {"publish.yml": False, "release.yml": False}


def test_every_job_has_a_time_limit() -> None:
    """Without one GitHub ends a hanging job after six hours; none is tight."""
    limits = {
        f"{path.name}:{name}": job.get("timeout-minutes")
        for path in WORKFLOWS
        for name, job in _document(path)["jobs"].items()
        if "uses" not in job
    }
    assert len(limits) >= 70
    assert [name for name, limit in limits.items() if not isinstance(limit, int)] == []


def test_every_pushing_step_authenticates_itself() -> None:
    """With no checkout credentials, a step that pushes must bring its own token."""
    pushing = []
    for path in WORKFLOWS:
        for job, step in _steps(path):
            script = step.get("run")
            if isinstance(script, str) and (
                "git push" in script or "gh-deploy" in script
            ):
                pushing.append(f"{path.name}:{job}")
                assert step.get("env", {}).get("GH_TOKEN") == "${{ github.token }}"
                assert "::add-mask::" in script
                assert script.index("extraheader") < script.index("gh-deploy")
    assert pushing == ["docs.yml:deploy"]
