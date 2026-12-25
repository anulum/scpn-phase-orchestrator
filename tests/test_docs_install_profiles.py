# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — install-profiles PyPI-boundary drift guard

"""Keep the install guide's PyPI availability table honest and in step.

``docs/guide/install_profiles.md`` lists the extras that pull in separate
products, with the distribution each requires and its availability on public
PyPI. These guards derive the extras from ``pyproject.toml`` and fail when the
guide stops naming one, when a retired distribution name returns, or when the
recorded availability loses its check date, so the boundary can never silently
drift from what an index actually serves.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "guide" / "install_profiles.md"
PYPROJECT = ROOT / "pyproject.toml"

# Separate products that SPO extras install. Each was checked on public PyPI
# (``https://pypi.org/pypi/<name>/json`` -> HTTP 200: scpn-fusion 4.1.0 on 2026-12-03,
# spo-kernel 0.5.11 on 2026-12-25). Re-check and update this record when one is added.
SEPARATE_PRODUCTS = frozenset({"spo-kernel", "scpn-fusion"})

# ``scpn-fusion-core`` was never a PyPI distribution (HTTP 404, 2026-12-03); the
# Fusion Core product is published as ``scpn-fusion``.
RETIRED_DISTRIBUTIONS = frozenset({"scpn-fusion-core"})


def _distribution_name(requirement: str) -> str:
    """Return the bare distribution name from a requirement specifier."""
    return re.split(r"[<>=!~;\[ ]", requirement, maxsplit=1)[0].strip()


def _normalised(name: str) -> str:
    """Return the PEP 503 normalised form of a distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


# A backticked requirement in the table: a complete distribution name, optional
# extras, then an optional version specifier. Anything else is prose.
_REQUIREMENT = re.compile(
    r"(?P<name>[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)"
    r"(?:\[[^\]]*\])?\s*(?P<spec>(?:[<>=!~]=?|===)[^;]*)?"
)


def _extras() -> dict[str, list[str]]:
    """Return each extra's requirements, with references to sibling extras expanded.

    An extra may name the project itself with other extras
    (``scpn-phase-orchestrator[rust,quantum]``); those resolve to the named
    extras' own requirements, as an installer resolves them.
    """
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    project = _normalised(data["project"]["name"])
    declared: dict[str, list[str]] = data["project"]["optional-dependencies"]

    def expand(extra: str, seen: frozenset[str]) -> list[str]:
        requirements: list[str] = []
        for requirement in declared[extra]:
            if _normalised(_distribution_name(requirement)) != project:
                requirements.append(requirement)
                continue
            match = re.search(r"\[([^\]]*)\]", requirement)
            assert match is not None, requirement
            for sibling in match.group(1).split(","):
                name = sibling.strip()
                assert name not in seen, f"extra {name!r} refers to itself"
                requirements.extend(expand(name, seen | {name}))
        return requirements

    return {extra: expand(extra, frozenset({extra})) for extra in declared}


def _extras_needing_separate_products() -> dict[str, set[str]]:
    """Map each extra that installs a separate product to those distributions."""
    mapping: dict[str, set[str]] = {}
    for extra, requirements in _extras().items():
        products = {
            _distribution_name(req)
            for req in requirements
            if _distribution_name(req) in SEPARATE_PRODUCTS
        }
        if products:
            mapping[extra] = products
    return mapping


def test_pyproject_still_has_separate_product_extras() -> None:
    # Guards the guard: if this empties, the table's premise changed and the guide
    # section (and this test) should be revisited, not silently passing.
    assert _extras_needing_separate_products(), (
        "no extra installs a separate product — revisit the availability table"
    )


def test_guide_names_every_separate_product_extra() -> None:
    doc = GUIDE.read_text(encoding="utf-8")
    missing = {
        extra
        for extra in _extras_needing_separate_products()
        if f"`{extra}`" not in doc
    }
    assert not missing, f"install guide omits separate-product extras: {missing}"


def _table_rows(text: str) -> list[tuple[str, list[str]]]:
    """Return every row of the availability table with its Requires cell's tokens.

    A row is a Markdown table line whose first cell is a backticked extra. The
    tokens are the backticked strings of its second cell, the Requires column.
    Every occurrence is kept, in order, so a repeated extra is still checked.
    A row of that shape with other than three cells is returned as malformed.
    """
    rows: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        if not line.startswith("| `"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        extra = re.fullmatch(r"`([^`]+)`", cells[0])
        if extra is None or len(cells) != 3:
            rows.append(("<malformed>", [line]))
            continue
        rows.append((extra.group(1), re.findall(r"`([^`]+)`", cells[1])))
    return rows


def _table_findings(text: str) -> list[str]:
    """Return every way the availability table disagrees with ``pyproject.toml``.

    Each backticked requirement in every row must name, by its complete
    normalised distribution name, a distribution that row's extra requires, with
    the same specifier when it states one. A retired name is refused in any row,
    an extra may have only one row, and every separate product must be named
    exactly by some row.
    """
    extras = _extras()
    rows = _table_rows(text)
    findings = [
        f"malformed table row: {tokens[0]}"
        for extra, tokens in rows
        if extra == "<malformed>"
    ]
    rows = [(extra, tokens) for extra, tokens in rows if extra != "<malformed>"]
    seen: set[str] = set()
    for extra, _ in rows:
        if extra in seen:
            findings.append(f"duplicate table row for `{extra}`")
        seen.add(extra)
    retired = {_normalised(name) for name in RETIRED_DISTRIBUTIONS}
    named: set[str] = set()
    for extra, tokens in rows:
        required = {
            _normalised(_distribution_name(req)): req.replace(" ", "")
            for req in extras.get(extra, [])
        }
        for token in tokens:
            match = _REQUIREMENT.fullmatch(token)
            if match is None:
                continue
            name = _normalised(match["name"])
            if name in retired:
                findings.append(f"`{extra}` row names retired distribution `{token}`")
            elif name not in required:
                findings.append(
                    f"`{extra}` row names `{token}`, which it does not require"
                )
            elif match["spec"] and token.replace(" ", "") != required[name]:
                findings.append(
                    f"`{extra}` row states `{token}`, pyproject `{required[name]}`"
                )
            else:
                named.add(name)
    findings.extend(
        f"no table row for `{extra}`"
        for extra in _extras_needing_separate_products()
        if extra not in seen
    )
    products = {
        _normalised(pkg)
        for pkgs in _extras_needing_separate_products().values()
        for pkg in pkgs
    }
    findings.extend(f"no row names `{pkg}`" for pkg in sorted(products - named))
    return findings


def test_guide_table_matches_the_required_distributions() -> None:
    assert _table_findings(GUIDE.read_text(encoding="utf-8")) == []


_FUSION_CELL = "| `fusion` | `scpn-fusion>=4.1,<5.0` |"


@pytest.mark.parametrize(
    ("cell", "finding"),
    [
        ("| `fusion` | `scpn-fusion-core>=4.1,<5.0` |", "retired distribution"),
        ("| `fusion` | `SCPN_Fusion.Core>=4.1,<5.0` |", "retired distribution"),
        ("| `fusion` | `scpn-fusion-core` |", "retired distribution"),
        ("| `fusion` | `scpn-fusion-cores>=4.1,<5.0` |", "which it does not require"),
        ("| `fusion` | `scpn-fusion>=4.0,<5.0` |", "pyproject `scpn-fusion>=4.1,<5.0`"),
        ("| `fusion` | the Fusion Core product |", "no row names `scpn-fusion`"),
    ],
)
def test_guide_table_check_refuses_wrong_distributions(cell: str, finding: str) -> None:
    # Negative controls on the real guide: one cell changes and the check must
    # report it. A prefix or a bare substring match would pass every one of them.
    doc = GUIDE.read_text(encoding="utf-8")
    assert doc.count(_FUSION_CELL) == 1
    findings = _table_findings(doc.replace(_FUSION_CELL, cell))
    assert any(finding in item for item in findings), findings


def test_guide_table_check_refuses_an_earlier_duplicate_row() -> None:
    # An earlier invalid row must not be hidden by a later valid row of the same
    # extra: every occurrence is checked, and the repetition is itself refused.
    doc = GUIDE.read_text(encoding="utf-8")
    line = next(row for row in doc.splitlines() if row.startswith("| `scpn-all` |"))
    earlier = (
        "| `scpn-all` | `scpn-fusion-core>=4.1,<5.0` | Retired, in an earlier row. |"
    )
    findings = _table_findings(doc.replace(line, earlier + "\n" + line))
    assert (
        "`scpn-all` row names retired distribution `scpn-fusion-core>=4.1,<5.0`"
        in findings
    )
    assert "duplicate table row for `scpn-all`" in findings


def test_guide_table_check_refuses_a_malformed_row() -> None:
    doc = GUIDE.read_text(encoding="utf-8")
    findings = _table_findings(
        doc.replace(_FUSION_CELL, "| `fusion` | `scpn-fusion>=4.1,<5.0` | x |", 1)
    )
    assert any(item.startswith("malformed table row:") for item in findings), findings


def test_guide_table_check_refuses_a_missing_row() -> None:
    doc = GUIDE.read_text(encoding="utf-8")
    line = next(row for row in doc.splitlines() if row.startswith(_FUSION_CELL))
    findings = _table_findings(doc.replace(line + "\n", ""))
    assert "no table row for `fusion`" in findings


def test_no_retired_distribution_name_is_required_or_advertised() -> None:
    required = {
        _distribution_name(req)
        for requirements in _extras().values()
        for req in requirements
    }
    assert not required & RETIRED_DISTRIBUTIONS, (
        f"pyproject requires a retired distribution: {required & RETIRED_DISTRIBUTIONS}"
    )
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    excluded = set(data.get("tool", {}).get("uv", {}).get("exclude-dependencies", []))
    assert not excluded & RETIRED_DISTRIBUTIONS, "uv still excludes a retired name"
    retired_rows = [
        item
        for item in _table_findings(GUIDE.read_text(encoding="utf-8"))
        if "retired distribution" in item
    ]
    assert not retired_rows, retired_rows


def test_guide_states_the_availability_with_a_check_date() -> None:
    # Collapse emphasis markers and case so a bold/capitalised phrasing still
    # matches; the dated availability statement and the pure-Python fallback
    # caveat must remain.
    normalised = " ".join(GUIDE.read_text(encoding="utf-8").replace("*", "").split())
    normalised = normalised.lower()
    assert "on public pypi" in normalised
    assert re.search(r"checked (on )?\d{4}-\d{2}-\d{2}", normalised)
    assert "pure-python" in normalised


_PIP_INSTALL_SPO_KERNEL = re.compile(r"pip install[^\n`]*\bspo-kernel\b(?!/)")


def _public_doc_paths() -> list[Path]:
    """Return every shipped Markdown doc plus the README (excluding docs/internal)."""
    paths = [p for p in (ROOT / "docs").rglob("*.md") if "internal" not in p.parts]
    readme = ROOT / "README.md"
    if readme.exists():
        paths.append(readme)
    return paths


def test_no_public_doc_advertises_pip_install_spo_kernel() -> None:
    # The documented route to the native kernel is the `rust` extra, which installs
    # `spo-kernel` together with SPO, or the source build from `spo-kernel/`. A bare
    # `pip install ... spo-kernel` instruction bypasses that route. A path like
    # `spo-kernel/` (build-from-source) is fine; a bare package argument is not.
    offenders: list[str] = []
    for path in _public_doc_paths():
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            if _PIP_INSTALL_SPO_KERNEL.search(line):
                offenders.append(f"{path.relative_to(ROOT)}:{lineno}")
    assert not offenders, f"public docs advertise `pip install spo-kernel`: {offenders}"
