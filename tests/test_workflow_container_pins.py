# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — workflow container image pin tests

"""Every container image a workflow or a compose file runs is pinned by digest.

A tag such as ``semgrep/semgrep:1.190.0`` can be moved to other content. The
tests read every workflow and require a digest on the image of each ``docker
run`` command and on every job container and service image. An image that the
same job builds has no registry digest and is named by its local tag. The same
holds for the services of the compose files: an image digest or a local build.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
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


def _docker_commands(job: dict[str, Any], verb: str) -> list[str]:
    """Return each ``docker <verb>`` command of a job, continuation lines joined."""
    commands: list[str] = []
    for step in job.get("steps", []):
        script = step.get("run") if isinstance(step, dict) else None
        if isinstance(script, str):
            joined = script.replace("\\\n", " ")
            lines = joined.splitlines()
            commands.extend(line for line in lines if f"docker {verb}" in line)
    return commands


RUN_FLAGS = {
    "--detach",
    "-d",
    "--init",
    "--interactive",
    "-i",
    "--read-only",
    "--rm",
    "--tty",
    "-t",
}


def _run_image(command: str) -> str:
    """Return the image of a ``docker run`` command: its first positional word."""
    words = shlex.split(command.partition("docker run")[2])
    index = 0
    while words[index].startswith("-"):
        index += 1 if words[index] in RUN_FLAGS or "=" in words[index] else 2
    return words[index]


def _built_images(job: dict[str, Any]) -> set[str]:
    """Return the tags that the job's own ``docker build`` commands create."""
    tags: set[str] = set()
    for command in _docker_commands(job, "build"):
        words = shlex.split(command.partition("docker build")[2])
        tags.update(
            tag
            for option, tag in zip(words, words[1:], strict=False)
            if option in {"--tag", "-t"}
        )
    return tags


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
    """Each ``docker run`` names a digest or an image that the same job built."""
    images = [
        (name, _run_image(command), _built_images(job))
        for name, workflow in _workflows()
        for job in _jobs(workflow)
        for command in _docker_commands(job, "run")
    ]
    assert sum(bool(DIGEST.search(image)) for _, image, _ in images) >= 2
    for name, image, built in images:
        assert DIGEST.search(image) or image in built, f"{name}: {image}"


@pytest.mark.parametrize(
    ("command", "image"),
    [
        ("docker run --detach --name a --publish 1:1 local:tag", "local:tag"),
        ("docker run --rm -v /a:/b scanner:latest local:tag", "scanner:latest"),
        ('docker run --user "$(id -u):$(id -g)" --env=A=B img:1 scan .', "img:1"),
    ],
    ids=["last-word", "local-tag-as-argument", "quoted-and-joined-options"],
)
def test_run_image_is_the_first_positional_word(command: str, image: str) -> None:
    """A local tag passed to a scanner does not stand for the scanner's image."""
    assert _run_image(command) == image


def test_built_images_are_the_tags_of_the_same_job() -> None:
    """Only ``docker build`` commands of the job itself add a local tag."""
    job = {"steps": [{"run": "docker build --file D --tag one:x .\necho --tag two:y"}]}
    assert _built_images(job) == {"one:x"}
    assert _built_images({"steps": [{"uses": "actions/checkout"}]}) == set()


def test_job_containers_and_services_are_pinned_by_digest() -> None:
    """Each job container and service image is pinned by digest."""
    for name, workflow in _workflows():
        for job in _jobs(workflow):
            for image in _job_images(job):
                assert DIGEST.search(image), f"{name}: {image}"


def test_compose_services_are_pinned_by_digest_or_built_locally() -> None:
    """Each compose service names an image digest or builds from this repository."""
    pinned = 0
    for directory in ("deploy", "docker"):
        for path in sorted((ROOT / directory).glob("docker-compose*.yml")):
            services = yaml.safe_load(path.read_text(encoding="utf-8"))["services"]
            for name, service in services.items():
                image = service.get("image", "")
                pinned_or_built = "build" in service or DIGEST.search(image)
                assert pinned_or_built, f"{path.name}: {name}"
                pinned += bool(DIGEST.search(image))
    assert pinned >= 5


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
        for command in _docker_commands(job, "run")
        for spec, read_only in _workspace_mounts(command)
    ]
    assert mounts
    for name, spec, read_only in mounts:
        assert read_only, f"{name}: {spec}"
