# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — workflow container image pin tests

"""Every container image a workflow runs is pinned by a SHA-256 digest.

A tag such as ``semgrep/semgrep:1.179.0`` can be moved to other content. The
tests read every workflow and require a digest on each ``docker run`` command
and on every job container and service image.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
DIGEST = re.compile(r"@sha256:[0-9a-f]{64}(?![0-9a-f])")


def _workflows() -> list[tuple[str, dict[str, Any]]]:
    """Return every workflow file name with its parsed mapping."""
    loaded: list[tuple[str, dict[str, Any]]] = []
    for path in sorted(WORKFLOWS.glob("*.yml")):
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(document, dict), path.name
        loaded.append((path.name, document))
    return loaded


def _jobs(workflow: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the workflow's jobs that are mappings."""
    jobs = workflow.get("jobs", {})
    assert isinstance(jobs, dict)
    return [job for job in jobs.values() if isinstance(job, dict)]


def _docker_run_commands(job: dict[str, Any]) -> list[str]:
    """Return each ``docker run`` command of a job, continuation lines joined."""
    commands: list[str] = []
    for step in job.get("steps", []):
        script = step.get("run") if isinstance(step, dict) else None
        if isinstance(script, str):
            joined = script.replace("\\\n", " ")
            lines = joined.splitlines()
            commands.extend(line for line in lines if "docker run" in line)
    return commands


def _job_images(job: dict[str, Any]) -> list[str]:
    """Return the job container and service images a job declares."""
    images: list[str] = []
    container = job.get("container")
    if isinstance(container, dict):
        images.append(str(container.get("image", "")))
    elif container is not None:
        images.append(str(container))
    services = job.get("services") or {}
    assert isinstance(services, dict)
    for service in services.values():
        image = service.get("image", "") if isinstance(service, dict) else service
        images.append(str(image))
    return images


def test_docker_run_images_are_pinned_by_digest() -> None:
    """Each ``docker run`` command names its image by digest."""
    commands = [
        (name, command)
        for name, workflow in _workflows()
        for job in _jobs(workflow)
        for command in _docker_run_commands(job)
    ]
    assert len(commands) >= 2
    for name, command in commands:
        assert DIGEST.search(command), f"{name}: {command.strip()}"


def test_job_containers_and_services_are_pinned_by_digest() -> None:
    """Each job container and service image is pinned by digest."""
    for name, workflow in _workflows():
        for job in _jobs(workflow):
            for image in _job_images(job):
                assert DIGEST.search(image), f"{name}: {image}"


WORKSPACE = re.compile(
    r"\$GITHUB_WORKSPACE|\$\{GITHUB_WORKSPACE\}|\$\{\{\s*github\.workspace\s*\}\}"
)
VOLUME = re.compile(r'(?:-v|--volume)(?:\s+|=)(?:"([^"]+)"|(\S+))')
MOUNT = re.compile(r'--mount(?:\s+|=)(?:"([^"]+)"|(\S+))')
READ_ONLY_FLAGS = {"readonly", "ro", "readonly=true", "ro=true"}


def _workspace_mounts(command: str) -> list[tuple[str, bool]]:
    """Return each workspace mount of a ``docker run`` command and its mode.

    ``-v``/``--volume`` mounts are ``source:target[:options]`` and read-only
    when the options name ``ro``. ``--mount`` specifications are read-only when
    they carry ``readonly`` or ``ro``. The workspace counts in every spelling:
    ``$GITHUB_WORKSPACE``, ``${GITHUB_WORKSPACE}``, ``${{ github.workspace }}``.
    """
    mounts: list[tuple[str, bool]] = []
    command = re.sub(r"\$\{\{\s*github\.workspace\s*\}\}", "$GITHUB_WORKSPACE", command)
    for quoted, bare in VOLUME.findall(command):
        spec = quoted or bare
        if WORKSPACE.match(spec):
            parts = WORKSPACE.sub("WORKSPACE", spec).split(":")
            options = parts[2].split(",") if len(parts) > 2 else []
            mounts.append((spec, "ro" in options))
    for quoted, bare in MOUNT.findall(command):
        spec = quoted or bare
        fields = [field.strip() for field in spec.split(",")]
        sources = [
            field.split("=", 1)[1]
            for field in fields
            if field.split("=", 1)[0] in {"source", "src"}
        ]
        if any(WORKSPACE.match(source) for source in sources):
            mounts.append((spec, any(field in READ_ONLY_FLAGS for field in fields)))
    return mounts


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ('docker run -v "$GITHUB_WORKSPACE:/src:ro" img', [True]),
        ("docker run -v $GITHUB_WORKSPACE:/src img", [False]),
        ('docker run --volume="${GITHUB_WORKSPACE}:/src" img', [False]),
        ('docker run --volume "${{ github.workspace }}:/src:ro,z" img', [True]),
        (
            "docker run --mount type=bind,source=$GITHUB_WORKSPACE,target=/src img",
            [False],
        ),
        (
            "docker run --mount "
            "type=bind,src=${GITHUB_WORKSPACE},dst=/src,readonly img",
            [True],
        ),
        ("docker run -v /var/run/docker.sock:/var/run/docker.sock img", []),
        (
            "docker run --mount "
            "type=bind,source=${{ github.workspace }},target=/src img",
            [False],
        ),
    ],
    ids=[
        "v-ro",
        "v-rw",
        "volume-braces",
        "volume-expression-ro",
        "mount-rw",
        "mount-readonly",
        "other-mount",
        "mount-expression-unquoted",
    ],
)
def test_workspace_mount_parser_reads_every_spelling(
    command: str, expected: list[bool]
) -> None:
    """The parser finds workspace mounts in every spelling and reads their mode."""
    assert [read_only for _, read_only in _workspace_mounts(command)] == expected


def test_docker_run_mounts_the_workspace_read_only() -> None:
    """A ``docker run`` that mounts the checked-out workspace mounts it read-only."""
    mounts = [
        (name, spec, read_only)
        for name, workflow in _workflows()
        for job in _jobs(workflow)
        for command in _docker_run_commands(job)
        for spec, read_only in _workspace_mounts(command)
    ]
    assert mounts
    for name, spec, read_only in mounts:
        assert read_only, f"{name}: {spec}"
