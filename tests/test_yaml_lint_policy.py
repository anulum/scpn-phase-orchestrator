# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — YAML lint policy tests

"""Every YAML file stays under a strict, hash-locked yamllint hook.

The pre-commit workflow runs every hook on all files, so these tests pin the
wiring: the hook runs yamllint in strict mode on the YAML file type, it skips
only the Helm chart templates, which are Go templates rather than YAML, its
style keeps the shared rule set, and the tool comes from the hash-locked lock
that the workflow installs.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _hook() -> dict[str, Any]:
    """Return the yamllint hook entry of the pre-commit configuration."""
    config = yaml.safe_load(
        (ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    hooks = [
        hook
        for repo in config["repos"]
        for hook in repo["hooks"]
        if hook["id"] == "yamllint"
    ]
    assert len(hooks) == 1
    hook = hooks[0]
    assert isinstance(hook, dict)
    return hook


def test_hook_runs_strict_yamllint_on_every_yaml_file() -> None:
    """Warnings fail the hook, and only the Helm templates are skipped."""
    hook = _hook()
    assert hook["entry"] == "yamllint --strict"
    assert hook["types"] == ["yaml"]
    assert "files" not in hook
    assert hook["exclude"] == "^deploy/helm/templates/"


def test_excluded_files_are_helm_go_templates() -> None:
    """Every excluded file is a Helm template that uses Go template actions."""
    templates = sorted((ROOT / "deploy/helm/templates").glob("*.y*ml"))
    assert templates
    for template in templates:
        assert "{{" in template.read_text(encoding="utf-8"), template.name


def test_style_keeps_the_shared_rule_set() -> None:
    """The style extends the default rules; it relaxes only line length and start."""
    style = yaml.safe_load((ROOT / ".yamllint.yml").read_text(encoding="utf-8"))
    assert style["extends"] == "default"
    assert style["rules"] == {
        "line-length": "disable",
        "document-start": "disable",
        "truthy": {"check-keys": False},
        "indentation": {"spaces": 2, "indent-sequences": "consistent"},
        "comments": {"min-spaces-from-content": 1},
    }


def test_yamllint_comes_from_the_hash_locked_tool_lock() -> None:
    """The workflow installs the lock that pins yamllint by version and hash."""
    lock = (ROOT / "requirements/precommit-tools.txt").read_text(encoding="utf-8")
    assert re.search(
        r"^yamllint==\d+\.\d+\.\d+ \\\n    --hash=sha256:[0-9a-f]{64}",
        lock,
        re.MULTILINE,
    )
    workflow = (ROOT / ".github/workflows/pre-commit.yml").read_text(encoding="utf-8")
    assert "--require-hashes -r requirements/precommit-tools.txt" in workflow
