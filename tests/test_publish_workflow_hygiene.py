# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator - Publish workflow hygiene tests

"""Regression tests for release workflow and container deployment hygiene."""

from __future__ import annotations

import importlib
import json
import re
import shlex
import tomllib
from pathlib import Path
from typing import Any

import click
import yaml

from tools.ci_workflow_inventory import (
    load_ci_workflow_policy,
    read_ci_workflow_source,
)


def _as_dict(value: object) -> dict[str, Any]:
    """Return ``value`` as dict, asserting its runtime type."""
    assert isinstance(value, dict)
    return value


ROOT = Path(__file__).resolve().parents[1]

# Lines the dev mirror carries beyond the canonical dev extra: the legacy Julia
# convenience, and open-ended floors that keep the OSV scan's resolution of the
# mirror on releases without advisories (tests/test_osv_scan_workflow.py).
_REQUIREMENTS_DEV_EXTRAS = {
    "juliacall>=0.9,<0.10",
    "idna>=3.15",
    "py>=1.10.0",
    "pygments>=2.20",
}


# The base of both images and the Debian snapshot that it records in its own
# history (``debian.sh ... @1797552000``). They move together.
_BASE = (
    "python:3.13-slim@sha256:"
    "8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f"
)
_BASE_SNAPSHOT = "20261218T000000Z"
_IMAGES = (("Dockerfile", 3), ("docker/Dockerfile.queuewaves", 2))


def _publish_workflow() -> dict[str, Any]:
    return _as_dict(
        yaml.safe_load((ROOT / ".github/workflows/publish.yml").read_text())
    )


def _ci_workflow() -> dict[str, Any]:
    return _as_dict(yaml.safe_load(read_ci_workflow_source()))


def test_requirements_dev_mirrors_canonical_dev_extra() -> None:
    """The human-facing dev mirror cannot drift below security floors."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    canonical = set(project["project"]["optional-dependencies"]["dev"])
    mirrored = {
        line
        for raw_line in (ROOT / "requirements-dev.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if (line := raw_line.strip()) and not line.startswith(("#", "-r "))
    }

    assert mirrored == canonical | _REQUIREMENTS_DEV_EXTRAS


def test_requirements_runtime_mirrors_canonical_dependencies() -> None:
    """The runtime mirror carries every declared dependency and floor."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    canonical = set(project["project"]["dependencies"])
    mirrored = {
        line
        for raw_line in (ROOT / "requirements.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if (line := raw_line.strip()) and not line.startswith("#")
    }

    assert canonical <= mirrored
    names = {line.split(">")[0].split("=")[0].split("<")[0] for line in canonical}
    stale = {
        line
        for line in mirrored - canonical
        if line.split(">")[0].split("=")[0].split("<")[0] in names
    }
    assert not stale


def test_linux_maturin_wheels_use_executable_python312_interpreter() -> None:
    workflow = _publish_workflow()
    matrix = workflow["jobs"]["build-wheels"]["strategy"]["matrix"]["include"]

    linux_rows = [row for row in matrix if str(row["os"]).startswith("ubuntu")]
    assert linux_rows
    assert all(
        row["python_interpreter"] == "/opt/python/cp312-cp312/bin/python"
        for row in linux_rows
    )
    assert any(
        row["os"] == "ubuntu-24.04-arm" and row["target"] == "aarch64"
        for row in linux_rows
    )


def test_maturin_step_uses_matrix_interpreter() -> None:
    workflow = _publish_workflow()
    steps = workflow["jobs"]["build-wheels"]["steps"]
    maturin_step = next(
        step for step in steps if step.get("name") == "Build wheel via maturin"
    )

    args = maturin_step["with"]["args"]
    assert "-i ${{ matrix.python_interpreter }}" in args


def test_pre_publish_gate_runs_meta_distribution_evidence_guard() -> None:
    workflow = _publish_workflow()
    steps = workflow["jobs"]["preflight"]["steps"]
    commands = [str(step.get("run", "")) for step in steps]

    assert "python tools/check_meta_distribution.py" in commands


def test_pre_publish_gate_deselects_host_sensitive_tests() -> None:
    workflow = _publish_workflow()
    test_command = next(
        step["run"]
        for step in workflow["jobs"]["preflight"]["steps"]
        if step.get("name") == "Run release preflight tests"
    )

    assert '-m "not slow and not performance and not native_runtime"' in test_command
    assert '-k "not performance"' in test_command


def test_dockerfile_base_digests_match_known_resolving_manifests() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text()

    for name, stages in _IMAGES:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert re.findall(r"^FROM (\S+)", text, re.MULTILINE) == [_BASE] * stages
        assert "RUN python -m pip uninstall -y pip" in text.rpartition("\nFROM ")[2]
    # apt reads the Debian snapshot that the base image was built from.
    assert f"ARG DEBIAN_SNAPSHOT={_BASE_SNAPSHOT}\n" in dockerfile
    assert "rustup/archive/1.29.4/x86_64-unknown-linux-gnu/rustup-init" in dockerfile
    assert "rustup/dist/" not in dockerfile
    production = dockerfile.split("AS production", 1)[1]
    assert "RUN python -m pip uninstall -y pip" in production

    assert (
        "sha256:89e45d1b4de96d61e457618ae4da44690eae5578fe2f11d26d1ed02ce5c8e412"
        not in dockerfile
    )
    assert (
        "sha256:e544a7fcbdf8555eceda66bf86cafb006c736339f76141918bcb812f3174c00a"
        not in dockerfile
    )
    assert (
        "sha256:46cb7cc2877e60fbd5e21a9ae6115c30ace7a077b9f8772da879e4590c18c2e3"
        not in dockerfile
    )
    assert (
        "sha256:58525e1a8dada8e72d6f8a11a0ddff8d981fd888549108db52455d577f927f77"
        not in dockerfile
    )
    assert "rust:1.83-slim" not in dockerfile
    assert "rust:1.95-slim" not in dockerfile
    assert (
        "sha256:2be8daddbd3438e0e0c82ddd4a37e0e7ff3c1e0a0e7e0e4ed4e3be0ba26d3e21"
        not in dockerfile
    )


def test_every_image_starts_an_existing_command() -> None:
    """The entry point imports the CLI and the CLI knows the arguments."""
    for name, _ in _IMAGES:
        text = (ROOT / name).read_text(encoding="utf-8")
        (line,) = re.findall(r"^ENTRYPOINT (.+)$", text, re.MULTILINE)
        (extra,) = re.findall(r"^CMD (\[.+\])$", text, re.MULTILINE)
        interpreter, flag, code, *arguments = json.loads(line)
        assert (interpreter, flag) == ("python", "-c")
        module = re.fullmatch(r"from (\S+) import main; main\(\)", code)
        assert module is not None, name
        command = importlib.import_module(module[1]).main
        words = [*arguments, *json.loads(extra)]
        while isinstance(command, click.Group):
            command = command.commands[words.pop(0)]
        assert command.name == "serve"
        options = {word for word in words if word.startswith("--")}
        known = {option for item in command.params for option in item.opts}
        assert options and options <= known, name


def test_container_scans_gate_only_fixable_high_findings() -> None:
    workflow = _publish_workflow()
    steps = workflow["jobs"]["build-container"]["steps"]
    trivy_step = next(
        step for step in steps if step.get("name") == "Scan image with Trivy"
    )
    grype_step = next(
        step for step in steps if step.get("name") == "Scan image with Grype"
    )

    assert trivy_step["with"]["severity"] == "CRITICAL,HIGH"
    assert trivy_step["with"]["exit-code"] == 1
    assert trivy_step["with"]["ignore-unfixed"] is True

    grype_command = grype_step["run"]
    assert "--fail-on high" in grype_command
    assert "--only-fixed" in grype_command


def test_ci_scans_both_images_as_the_release_scans_its_image() -> None:
    """Every change is built, started and scanned with the release's limits."""
    release = _publish_workflow()["jobs"]["build-container"]["steps"]
    job = _ci_workflow()["jobs"]["container-images"]
    assert "if" not in job and "continue-on-error" not in job
    assert all("continue-on-error" not in step for step in job["steps"])

    def trivy(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return the Trivy steps of one job."""
        return [s for s in steps if "trivy-action@" in str(s.get("uses", ""))]

    (release_trivy,) = trivy(release)
    limits = {k: v for k, v in release_trivy["with"].items() if k != "image-ref"}
    images = []
    for step in trivy(job["steps"]):
        assert step["uses"] == release_trivy["uses"]
        assert {k: v for k, v in step["with"].items() if k != "image-ref"} == limits
        images.append(step["with"]["image-ref"])
    assert images == ["spo-ci:release", "spo-ci:queuewaves"]

    release_grype = next(
        str(step["run"]) for step in release if "anchore/grype" in str(step.get("run"))
    )
    commands = "\n".join(str(step.get("run", "")) for step in job["steps"])
    pinned = re.findall(r"anchore/grype:\S+@sha256:[0-9a-f]{64}", release_grype)
    assert len(pinned) == 1
    assert re.findall(r"anchore/grype:\S+", commands) == pinned
    for flag in ("--scope all-layers", "--only-fixed", "--fail-on high"):
        assert flag in release_grype and flag in commands, flag

    built = commands.index("docker build")
    started = commands.index("docker run --detach")
    assert built < started < commands.index("anchore/grype")
    assert "/api/health" in commands and "/api/v1/health" in commands


def test_dependabot_watches_the_directory_of_every_base_image() -> None:
    """A new image is reported for every Dockerfile and every compose file."""
    config = yaml.safe_load(
        (ROOT / ".github/dependabot.yml").read_text(encoding="utf-8")
    )
    watched = {u["package-ecosystem"]: u.get("directories") for u in config["updates"]}
    for ecosystem, pattern, least in (
        ("docker", "Dockerfile*", 3),
        ("docker-compose", "docker-compose*.yml", 3),
    ):
        files = [*ROOT.glob(pattern), *ROOT.glob(f"*/{pattern}")]
        folders = {f"/{path.parent.relative_to(ROOT)}".rstrip(".") for path in files}
        assert len(files) >= least
        assert set(watched[ecosystem]) == folders


def test_ci_slow_tests_run_once_outside_python_matrix() -> None:
    workflow = _ci_workflow()
    jobs = workflow["jobs"]

    test_command = next(
        step["run"]
        for step in jobs["test"]["steps"]
        if step.get("name") == "Run tests (with coverage on 3.12)"
    )
    assert '-m "not slow and not performance and not native_runtime"' in test_command
    assert '-k "not performance"' in test_command

    slow_job = jobs["slow-tests"]
    assert slow_job["timeout-minutes"] == 20
    setup_python = next(
        step
        for step in slow_job["steps"]
        if step.get("uses", "").startswith("actions/setup-python@")
    )
    assert setup_python["with"]["python-version"] == "3.12"
    slow_command = slow_job["steps"][-1]["run"]
    assert "-m slow" in slow_command

    policy = load_ci_workflow_policy()
    python_category = next(
        category
        for category in policy["categories"]
        if category["id"] == "python-quality"
    )
    assert "slow-tests" in python_category["jobs"]
    assert "python-quality" in jobs["ci-gate"]["needs"]


def test_ci_audits_the_studio_frontend_lock_without_suppression() -> None:
    """The frontend lock is audited at every head, with nothing filtered out.

    The audit runs through ``tools/pnpm_audit_gate.py``, which fails on every
    advisory except one named by an expiring, development-only exception.
    """
    workflow = _ci_workflow()
    jobs = workflow["jobs"]
    audit_job = jobs["studio-web-audit"]

    assert "continue-on-error" not in audit_job
    assert "if" not in audit_job
    assert audit_job["defaults"]["run"]["working-directory"] == "studio-web"
    assert all("continue-on-error" not in step for step in audit_job["steps"])
    commands = [
        str(step["run"]).strip() for step in audit_job["steps"] if "run" in step
    ]
    assert commands == [
        "python3 ../tools/pnpm_audit_gate.py"
        " --exceptions ../.github/npm-audit-exceptions.json ."
    ]
    for forbidden in ("--audit-level", "--prod", "--ignore", "--omit"):
        assert forbidden not in commands[0], forbidden
    for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
        source = path.read_text(encoding="utf-8")
        assert "pnpm audit" not in source, f"{path.name} calls pnpm audit directly"
        assert "npm audit" not in source, f"{path.name} calls npm audit directly"

    lock = (ROOT / "studio-web/pnpm-lock.yaml").read_text(encoding="utf-8")
    # pnpm 12 opens the lock with a YAML document marker before the version.
    assert lock.removeprefix("---\n").startswith("lockfileVersion:")

    policy = load_ci_workflow_policy()
    frontend_category = next(
        category
        for category in policy["categories"]
        if category["id"] == "studio-frontend"
    )
    assert "studio-web-audit" in frontend_category["jobs"]
    assert "studio-frontend" in jobs["ci-gate"]["needs"]


def test_ci_lint_job_ratchets_source_docstring_coverage() -> None:
    workflow = _ci_workflow()
    lint_steps = workflow["jobs"]["lint"]["steps"]
    commands = [str(step.get("run", "")) for step in lint_steps]
    interrogate_command = next(
        command for command in commands if command.startswith("interrogate ")
    )

    assert "interrogate src/scpn_phase_orchestrator" in interrogate_command
    assert "--fail-under 100" in interrogate_command
    assert "--ignore-init-method" in interrogate_command
    assert "--ignore-magic" in interrogate_command
    assert "--exclude src/scpn_phase_orchestrator/runtime/grpc_gen" in (
        interrogate_command
    )
    assert "--quiet" in interrogate_command


def test_dev_locks_hash_pin_interrogate_docstring_gate() -> None:
    for lockfile in (
        "requirements/dev-lock.txt",
        "requirements/dev-lock-py311.txt",
        "requirements/dev-lock-py313.txt",
        "requirements/dev-lock-py314.txt",
    ):
        text = (ROOT / lockfile).read_text(encoding="utf-8")

        assert "interrogate==1.7.0 \\" in text
        assert (
            "--hash=sha256:a320d6ec644dfd887cc58247a345054fc4d9f981100c45184470068f4b3719b0"
            in text
        )
        assert (
            "--hash=sha256:b13ff4dd8403369670e2efe684066de9fcb868ad9d7f2b4095d8112142dc9d12"
            in text
        )
        assert "py==1.11.0 \\" in text
        assert "tabulate==0.10.0 \\" in text


def _pytest_invocations(run: str) -> list[str]:
    """Return each pytest command of a workflow ``run`` script on one line."""
    joined = run.replace("\\\n", " ")
    return [
        " ".join(line.split())
        for line in joined.splitlines()
        if re.match(r"\s*(?:\S*/)?pytest\s", line)
    ]


def test_ffi_matrix_excludes_slow_tests() -> None:
    """The sharded broad suite excludes slow tests; owner cohorts name targets."""
    workflow = _ci_workflow()
    shard_runs = [
        " ".join(str(step.get("run", "")).replace("\\\n", " ").split())
        for step in workflow["jobs"]["ffi-shard"]["steps"]
        if 'python -m pytest "${modules[@]}"' in str(step.get("run", ""))
    ]
    assert len(shard_runs) == 1
    assert '-m "not slow and not performance and not native_runtime"' in shard_runs[0]
    assert '-k "not performance"' in shard_runs[0]

    native_runs = [
        invocation
        for step in workflow["jobs"]["ffi-test"]["steps"]
        for invocation in _pytest_invocations(str(step.get("run", "")))
    ]
    assert native_runs
    assert all(" tests/ " not in command for command in native_runs)
    assert any(
        "-m native_runtime --strict-markers" in command for command in native_runs
    )
    for command in native_runs:
        assert "--strict-markers" in command
        selected = []
        for part in shlex.split(command)[1:]:
            if part.startswith("-"):
                break
            selected.append(part)
        assert selected
        assert all(
            re.fullmatch(r"(?:tests|native-tests)/test_\w+\.py(?:::\w+)*", path)
            for path in selected
        )


def _locked_maturin_version() -> str:
    """Return the maturin version pinned in the hash-locked CI tool requirements."""
    pins = [
        match.group(1)
        for match in re.finditer(
            r"^maturin==([0-9][0-9.]*)\s",
            (ROOT / "requirements" / "ci-tools.txt").read_text(encoding="utf-8"),
            flags=re.MULTILINE,
        )
    ]
    assert len(pins) == 1, pins
    return pins[0]


def test_release_builds_use_the_locked_maturin_version() -> None:
    """Every maturin build of the release uses the maturin the CI lock pins.

    Without ``maturin-version`` the action installs the newest maturin, so a
    release could be built by a version no CI run has used.
    """
    expected = f"v{_locked_maturin_version()}"
    steps = [
        _as_dict(step)
        for job in _as_dict(_publish_workflow()["jobs"]).values()
        for step in _as_dict(job).get("steps", [])
        if str(_as_dict(step).get("uses", "")).startswith("PyO3/maturin-action@")
    ]
    assert len(steps) == 2
    for step in steps:
        assert _as_dict(step["with"]).get("maturin-version") == expected, step
