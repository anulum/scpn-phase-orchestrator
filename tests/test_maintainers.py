# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — maintainer records agreement

"""CODEOWNERS names accounts GitHub accepts, and the maintainer records agree.

The repository belongs to the personal account ``anulum``. A repository owned
by a personal account cannot give a team access, so a team such as
``@org/team`` is an unknown owner there and GitHub ignores the rule. Every
owner must therefore be a user handle that MAINTAINERS.md lists.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
HANDLE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
LINKED_HANDLE = re.compile(r"\[(@[A-Za-z0-9-]+)\]\(https://github\.com/[A-Za-z0-9-]+\)")


def _owner_rules() -> list[tuple[str, list[str]]]:
    """Return the CODEOWNERS rules as (pattern, owners) pairs, in file order."""
    rules = []
    text = (ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8")
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            pattern, *owners = stripped.split()
            rules.append((pattern, owners))
    return rules


def _maintainers() -> str:
    """Return the text of MAINTAINERS.md."""
    return (ROOT / "MAINTAINERS.md").read_text(encoding="utf-8")


def test_every_rule_names_user_handles_only() -> None:
    """Each rule has an owner, and every owner is a user handle, not a team."""
    rules = _owner_rules()
    assert rules
    for pattern, owners in rules:
        assert owners, pattern
        for owner in owners:
            assert HANDLE.match(owner), (pattern, owner)


def test_every_code_owner_is_a_listed_maintainer() -> None:
    """A code owner is a maintainer MAINTAINERS.md lists with an account link."""
    handles = set(LINKED_HANDLE.findall(_maintainers()))
    assert handles
    owners = {owner for _, rule_owners in _owner_rules() for owner in rule_owners}
    assert owners <= handles, sorted(owners - handles)


def test_the_maintainer_records_agree() -> None:
    """The project lead is a listed maintainer, administrator and core member."""
    governance = (ROOT / "GOVERNANCE.md").read_text(encoding="utf-8")
    lead = re.search(r"## Project Lead\s+\*\*([^*]+)\*\*", governance)
    assert lead
    name = lead.group(1)
    assert f"| {name} (" in _maintainers()
    text = (ROOT / "SECURITY-INSIGHTS.yml").read_text(encoding="utf-8")
    insights = yaml.safe_load(text)
    assert isinstance(insights, dict)
    admins = {admin["name"] for admin in insights["project"]["administrators"]}
    core = {member["name"] for member in insights["repository"]["core-team"]}
    assert name in admins and name in core
    assert "/maintainers" not in governance


def test_maintainers_states_the_bus_factor() -> None:
    """MAINTAINERS.md states the bus factor and the single release holder."""
    text = _maintainers()
    assert "## Bus factor" in text
    assert "The bus factor is one." in text
    assert "no second person\nhas release access" in text
