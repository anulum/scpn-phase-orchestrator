# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Markdown structure policy tests

"""Every hand-written Markdown file stays clean under the shared pymarkdown rules.

The pre-commit workflow runs every hook on all files, so these tests pin the
wiring: the hook scans the Markdown file type with the rules in
``.pymarkdown.yml``, it skips only the documentation home page, a Material for
MkDocs layout, and the JOSS manuscript, whose venue format the rules reject,
and the tool comes from the hash-locked lock that the workflow installs.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
_EXCLUDED = ("docs/index.md", "docs/papers/JOSS_DRAFT.md")


def _hook() -> dict[str, Any]:
    """Return the pymarkdown hook entry of the pre-commit configuration."""
    config = yaml.safe_load(
        (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    hooks = [
        hook
        for repo in config["repos"]
        for hook in repo["hooks"]
        if hook["id"] == "pymarkdown"
    ]
    assert len(hooks) == 1
    hook = hooks[0]
    assert isinstance(hook, dict)
    return hook


def test_hook_scans_markdown_with_the_repository_rules() -> None:
    """The hook scans the Markdown type and reads its rules from the repository."""
    hook = _hook()
    assert hook["entry"] == "pymarkdown scan"
    assert hook["types"] == ["markdown"]
    assert "files" not in hook


def test_exclusions_are_the_layout_page_and_the_manuscript() -> None:
    """The exclusion matches exactly the two named files among tracked Markdown."""
    pattern = re.compile(_hook()["exclude"])
    git = shutil.which("git")
    assert git is not None
    listed = subprocess.run(
        [git, "ls-files", "-z", "--", "*.md"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    tracked = [name for name in listed.split("\0") if name]
    excluded = sorted(path for path in tracked if pattern.search(path))
    assert excluded == sorted(_EXCLUDED)
    manuscript = (ROOT / "docs/papers/JOSS_DRAFT.md").read_text(encoding="utf-8")
    assert manuscript.startswith("---\ntitle: ")


def test_rules_relax_only_line_length_and_first_line_heading() -> None:
    """Only two rules are off; inline HTML and duplicate headings keep narrow limits."""
    config = (ROOT / ".pymarkdown.yml").read_text(encoding="utf-8")
    plugins = yaml.safe_load(config)["plugins"]
    disabled = sorted(
        rule for rule, settings in plugins.items() if settings.get("enabled") is False
    )
    assert disabled == ["md013", "md041"]
    assert plugins["md033"] == {"allowed_elements": "!--,a,br,em,img,p,strong,sub,sup"}
    assert plugins["md024"] == {"siblings_only": True}
    assert sorted(plugins) == ["md013", "md024", "md033", "md041"]


def test_pymarkdown_comes_from_the_hash_locked_tool_lock() -> None:
    """The workflow installs the tool lock, which pins pymarkdownlnt by hash."""
    lock = (ROOT / "requirements/precommit-tools.txt").read_text(encoding="utf-8")
    assert re.search(
        r"^pymarkdownlnt==\d+\.\d+\.\d+ \\\n    --hash=sha256:[0-9a-f]{64}",
        lock,
        re.MULTILINE,
    )
    workflow = (ROOT / ".github/workflows/pre-commit.yml").read_text(encoding="utf-8")
    assert "-r requirements/precommit-tools.txt" in workflow
