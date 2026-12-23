# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Dockerfile lint wiring
"""Every tracked Dockerfile stays under the pinned hadolint hook.

The pre-commit workflow runs every hook on all files. These tests pin the
wiring that keeps the Dockerfiles linted with nothing waived:

- the hook's file pattern covers every tracked Dockerfile;
- the workflow installs one pinned release binary, verified by SHA-256;
- no rule is ignored, in a configuration file or inline;
- every apt package is installed at an exact version from a dated snapshot.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
_SHA256 = re.compile(r'HADOLINT_SHA256: "([0-9a-f]{64})"')
_VERSION = re.compile(r'HADOLINT_VERSION: "(\d+\.\d+\.\d+)"')


def _hadolint_hook() -> dict[str, Any]:
    """Return the one local hook that runs hadolint."""
    config = yaml.safe_load(
        (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    hooks = [
        hook
        for repo in config["repos"]
        for hook in repo["hooks"]
        if hook["id"] == "hadolint"
    ]
    assert len(hooks) == 1
    hook = hooks[0]
    assert isinstance(hook, dict)
    return hook


def _tracked_dockerfiles() -> list[str]:
    """Return every tracked file named Dockerfile or Dockerfile.<suffix>."""
    git = shutil.which("git")
    assert git is not None
    listed = subprocess.run(
        [git, "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
    ).stdout.decode("utf-8")
    return sorted(
        name
        for name in listed.split("\0")
        if re.fullmatch(r"Dockerfile(\.(?!md$)[a-z]+)?", Path(name).name)
    )


def test_the_hook_covers_every_tracked_dockerfile() -> None:
    """The hook's pattern selects each Dockerfile and passes no waivers."""
    hook = _hadolint_hook()
    assert hook["entry"] == "hadolint"
    assert hook["language"] == "system"
    assert "args" not in hook
    assert "exclude" not in hook
    files = re.compile(hook["files"])
    tracked = _tracked_dockerfiles()
    assert len(tracked) >= 3
    assert all(files.search(name) for name in tracked)
    assert not files.search("docs/Dockerfile.md")


def test_the_workflow_installs_one_verified_release() -> None:
    """The binary comes from the pinned release and is hash-checked first."""
    workflow = (ROOT / ".github/workflows/pre-commit.yml").read_text(encoding="utf-8")
    assert _VERSION.findall(workflow) == ["2.17.0"]
    assert len(_SHA256.findall(workflow)) == 1
    install = workflow.index("Install the pinned hadolint binary")
    run_hooks = workflow.index("Run pre-commit hooks")
    assert install < run_hooks
    step = workflow[install:run_hooks]
    assert step.index("sha256sum -c -") < step.index("chmod +x")


def test_no_rule_is_waived() -> None:
    """No configuration file or inline comment ignores a hadolint rule."""
    for name in (".hadolint.yaml", ".hadolint.yml", ".config/hadolint.yaml"):
        assert not (ROOT / name).exists()
    for name in _tracked_dockerfiles():
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "hadolint ignore" not in text
        assert "hadolint global ignore" not in text


def test_apt_installs_exact_versions_from_a_dated_snapshot() -> None:
    """Each apt install names exact versions and reads a fixed snapshot."""
    for name in _tracked_dockerfiles():
        text = (ROOT / name).read_text(encoding="utf-8").replace("\\\n", " ")
        for command in re.findall(r"apt-get install ([^&\n]*)", text):
            packages = [word for word in command.split() if not word.startswith("-")]
            assert packages, name
            assert all(
                re.fullmatch(r"[a-z0-9.+-]+=[0-9A-Za-z.+~:-]+", p) for p in packages
            ), (
                name,
                packages,
            )
            assert re.search(r"ARG DEBIAN_SNAPSHOT=\d{8}T\d{6}Z", text), name
            assert "snapshot.debian.org/archive/debian/${DEBIAN_SNAPSHOT}" in text
