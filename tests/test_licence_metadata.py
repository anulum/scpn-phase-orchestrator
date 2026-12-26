# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Tests for the repository licence declarations

"""Software and brand assets must carry their own machine-readable licences.

Licence scanners, package indexes and dataset builders read the root
``LICENSE`` and the package metadata only. A root ``LICENSE`` that is not the
standard text is reported as ``NOASSERTION`` and the project is treated as
unlicensed, so the text outside the "How to Apply" notice must be the FSF
original byte for byte, and the notice must name this project.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tomllib
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LICENCE = "AGPL-3.0-or-later"

# Canonical GNU AGPL-3.0 text, https://www.gnu.org/licenses/agpl-3.0.txt,
# read on 2026-09-29.
FSF_AGPL_SHA256 = "0d96a4ff68ad6d4b6f1f30f713b18d5184912ba8dd389f86aa7710db079abcb0"
_FSF_NOTICE_PLACEHOLDER = (
    "    <one line to give the program's name and a brief idea of what it does.>\n"
    "    Copyright (C) <year>  <name of author>\n"
)
_NOTICE_START = (
    'the "copyright" line and a pointer to where the full notice is found.\n\n'
)
_NOTICE_END = (
    "\n\n    This program is free software: you can redistribute it and/or modify\n"
)
_SPDX_TAG = "SPDX-License-" + "Identifier:"
_RETIRED_START_YEAR = chr(0xA9) + " 1998"

# Files that quote the retired ``X | text`` expression on purpose: the header
# normaliser that rewrites it, its fixtures, and the changelog entry recording it.
_QUOTES_PIPED_SPDX = frozenset(
    {
        "CHANGELOG.md",
        "tools/normalise_spdx_headers.py",
        "tests/test_tools_normalise_spdx_io.py",
    }
)


def _read(*parts: str) -> str:
    """Return a repository file as text."""
    return ROOT.joinpath(*parts).read_text(encoding="utf-8")


def _end_year(text: str, concepts: str, code: str) -> int:
    """Return the end year that both ownership lines in ``text`` share.

    A file carries the year of its last change. So every year from 2026 to the
    current one is right, and a year that has not begun is not.
    """
    years = [
        re.findall(re.escape(line).replace("YEAR", r"(\d{4})"), text)
        for line in (concepts, code)
    ]
    assert len(years[0]) == 1 and years[0] == years[1], years
    year = int(years[0][0])
    assert 2026 <= year <= datetime.now(UTC).year
    return year


def _split_license_notice() -> tuple[str, list[str]]:
    """Return LICENSE with the FSF placeholder restored, and the notice lines."""
    text = _read("LICENSE")
    start = text.index(_NOTICE_START) + len(_NOTICE_START)
    end = text.index(_NOTICE_END, start)
    standard = text[:start] + _FSF_NOTICE_PLACEHOLDER + text[end + 1 :]
    return standard, text[start:end].splitlines()


def test_root_license_is_the_standard_agpl_text_with_this_project_notice() -> None:
    """Scanners must match the standard text; only the notice names this project."""
    standard, notice = _split_license_notice()

    assert hashlib.sha256(standard.encode("utf-8")).hexdigest() == FSF_AGPL_SHA256
    assert notice[0].startswith("    SCPN Phase Orchestrator — ")
    assert _end_year(
        "\n".join(notice),
        "    © Concepts 1996–YEAR Miroslav Šotek. All rights reserved.",
        "    © Code 2020–YEAR Miroslav Šotek. All rights reserved.",
    )
    assert f"    {_SPDX_TAG} {LICENCE}" in notice
    for other_project in ("Fusion", "Quantum", "SCPN Control", "Studio"):
        assert all(other_project not in line for line in notice)


def test_licence_is_declared_identically_on_every_metadata_surface() -> None:
    """LICENSES/, NOTICE and every package manifest state the same licence."""
    pyproject = tomllib.loads(_read("pyproject.toml"))
    ffi = tomllib.loads(_read("spo-kernel", "crates", "spo-ffi", "pyproject.toml"))
    citation = yaml.safe_load(_read("CITATION.cff"))
    assert isinstance(citation, dict)
    zenodo = json.loads(_read(".zenodo.json"))
    studio_web = json.loads(_read("studio-web", "package.json"))
    workspace = tomllib.loads(_read("spo-kernel", "Cargo.toml"))
    crates = sorted((ROOT / "spo-kernel" / "crates").glob("*/Cargo.toml"))
    notice = _read("NOTICE.md")

    assert (ROOT / "LICENSES" / f"{LICENCE}.txt").is_file()
    assert pyproject["project"]["license"] == LICENCE
    assert ffi["project"]["license"] == LICENCE
    declared = [citation["license"], zenodo["license"], studio_web["license"]]
    assert declared == [LICENCE] * 3
    assert workspace["workspace"]["package"]["license"] == LICENCE
    assert len(crates) >= 4
    for manifest in crates:
        package = tomllib.loads(manifest.read_text(encoding="utf-8"))["package"]
        assert package["license"] in (LICENCE, {"workspace": True}), manifest
    assert _end_year(
        notice,
        "© Concepts 1996–YEAR Miroslav Šotek.",
        "© Code 2020–YEAR Miroslav Šotek.",
    )


def test_the_package_names_the_licence_files_it_ships() -> None:
    """PEP 639: a licence expression and the files that carry its text.

    The distributions hold no brand asset, so the brand terms are not among
    the package's licence files; every identifier of the expression has its
    text listed, and every listed file exists.
    """
    project = tomllib.loads(_read("pyproject.toml"))["project"]
    listed = project["license-files"]
    assert isinstance(listed, list)
    assert listed == ["LICENSE", "NOTICE.md", f"LICENSES/{LICENCE}.txt"]
    for name in listed:
        assert "*" not in name and (ROOT / name).is_file(), name
    assert project["license"] == LICENCE
    assert not any("LicenseRef" in name for name in listed)
    assert not any(
        classifier.startswith("License ::") for classifier in project["classifiers"]
    )
    package_data = tomllib.loads(_read("pyproject.toml"))["tool"]["setuptools"][
        "package-data"
    ]["scpn_phase_orchestrator"]
    assert not any("brand" in pattern or "logo" in pattern for pattern in package_data)


def test_the_kernel_package_names_and_carries_its_licence_file() -> None:
    """PEP 639 for the kernel wheel: an expression and files inside the crate.

    A licence file must lie inside the project folder, so the crate carries
    byte-identical copies of the root licence and of the notice the licence
    text refers to ("See NOTICE.md"), and the build backend is new enough to
    write the expression and the files into the wheel metadata.
    """
    crate = ROOT / "spo-kernel" / "crates" / "spo-ffi"
    manifest = tomllib.loads((crate / "pyproject.toml").read_text(encoding="utf-8"))
    assert manifest["project"]["license"] == LICENCE
    assert manifest["project"]["license-files"] == ["LICENSE", "NOTICE.md"]
    for name in ("LICENSE", "NOTICE.md"):
        assert (crate / name).read_bytes() == (ROOT / name).read_bytes(), name
    assert "See NOTICE.md" in (crate / "LICENSE").read_text(encoding="utf-8")
    assert manifest["build-system"]["requires"] == ["maturin>=1.9,<2.0"]
    assert not any(
        classifier.startswith("License ::")
        for classifier in manifest["project"].get("classifiers", [])
    )


def test_tracked_files_use_valid_spdx_lines_and_the_canonical_start_year() -> None:
    """Tracked files carry no piped SPDX expression and no retired 1998 start year."""
    git = shutil.which("git")
    assert git is not None
    listed = subprocess.run(
        [git, "-C", str(ROOT), "ls-files", "-z"], check=True, stdout=subprocess.PIPE
    ).stdout
    piped_spdx = re.compile(re.escape(_SPDX_TAG) + r"[^\n|]*\|")
    offenders: list[str] = []
    for name in listed.decode("utf-8").split("\0"):
        path = ROOT / name
        if not name or not path.is_file():
            continue
        data = path.read_bytes()
        if b"\0" in data:
            continue
        text = data.decode("utf-8", errors="replace")
        piped = name not in _QUOTES_PIPED_SPDX and piped_spdx.search(text)
        if piped or _RETIRED_START_YEAR in text:
            offenders.append(name)

    assert offenders == []
    assert all((ROOT / name).is_file() for name in _QUOTES_PIPED_SPDX)


def test_reuse_blanket_years_match_the_source_header() -> None:
    """Unannotated repository files retain both concepts and code attribution."""
    annotations = tomllib.loads(_read("REUSE.toml"))["annotations"]
    blanket = annotations[0]
    owner = "Miroslav Šotek <protoscience@anulum.li>"
    declared = blanket["SPDX-FileCopyrightText"]
    end = _end_year(
        "\n".join(declared),
        f"1996-YEAR {owner} (concepts)",
        f"2020-YEAR {owner} (code)",
    )
    expected = [f"1996-{end} {owner} (concepts)", f"2020-{end} {owner} (code)"]

    assert blanket["path"] == ["*", "**/*"]
    assert blanket["SPDX-License-Identifier"] == LICENCE
    assert declared == expected
    header = _read("src", "scpn_phase_orchestrator", "__init__.py").splitlines()[:7]
    assert _end_year(
        "\n".join(header),
        "# © Concepts 1996–YEAR Miroslav Šotek. All rights reserved.",
        "# © Code 2020–YEAR Miroslav Šotek. All rights reserved.",
    )
    for annotation in annotations:
        if (
            annotation.get("precedence") == "override"
            and "CHANGELOG.md" in annotation["path"]
        ):
            assert annotation["SPDX-FileCopyrightText"] == expected


def test_reuse_code_annotations_preserve_the_code_start_year() -> None:
    """Python and Rust source metadata must not shorten the canonical code years."""
    annotations = tomllib.loads(_read("REUSE.toml"))["annotations"]
    concepts, code = annotations[0]["SPDX-FileCopyrightText"]
    assert code.startswith("2020-") and concepts.startswith("1996-")
    patterns = {
        "src/**/*.py",
        "tests/**/*.py",
        "tools/**/*.py",
        "bench/**/*.py",
        "spo-kernel/**/*.rs",
    }
    matched: set[str] = set()
    for annotation in annotations:
        owned = patterns.intersection(annotation["path"])
        if owned:
            assert annotation["SPDX-FileCopyrightText"] == code
            assert annotation["SPDX-License-Identifier"] == LICENCE
            matched.update(owned)
    assert matched == patterns


def _tracked_files() -> list[str]:
    git = shutil.which("git")
    assert git is not None
    listing = subprocess.run(
        [git, "-C", str(ROOT), "ls-files", "-z"], check=True, stdout=subprocess.PIPE
    ).stdout
    return [name for name in listing.decode("utf-8").split("\0") if name]


def test_every_picture_font_and_paper_has_one_licence_entry_of_its_own() -> None:
    """A file with terms of its own must not pass by the entry for all files."""
    blanket, *entries = tomllib.loads(_read("REUSE.toml"))["annotations"]
    assert blanket["path"] == ["*", "**/*"]
    paths = [e["path"] if isinstance(e["path"], list) else [e["path"]] for e in entries]
    media = re.compile(
        r"\.(avif|bmp|eot|eps|gif|ico|jpe?g|mov|mp[34]|ogg|otf|pdf|png|svg|tiff?|ttf"
        r"|wav|webm|webp|woff2?)$",
        re.IGNORECASE,
    )
    files = [name for name in _tracked_files() if media.search(name)]
    owners = {
        name: [
            i for i, own in enumerate(paths) if any(fnmatchcase(name, p) for p in own)
        ]
        for name in files
    }
    assert files
    assert {name: found for name, found in owners.items() if len(found) != 1} == {}
    named = {p for own in paths for p in own if media.search(p) and "*" not in p}
    assert named <= set(files)


def test_the_hosted_hook_job_lints_the_licence_of_every_file() -> None:
    """``reuse lint`` ends the job, from the hash-locked tools it installs."""
    workflow = yaml.safe_load(_read(".github", "workflows", "pre-commit.yml"))
    steps = workflow["jobs"]["pre-commit"]["steps"]
    assert steps[-1]["run"] == "reuse lint"
    assert not {"if", "continue-on-error"} & set(steps[-1])
    lock = "requirements/precommit-tools.txt"
    install = f"python -m pip install --require-hashes -r {lock}"
    assert install in [step.get("run") for step in steps]
    assert re.search(
        r"^reuse==\d+\.\d+\.\d+ \\\n    --hash=sha256:[0-9a-f]{64}",
        _read(lock),
        re.MULTILINE,
    )


def test_brand_logos_override_the_software_licence_with_the_owner_terms() -> None:
    """All tracked brand logos use the exact separate owner-approved licence."""
    annotations = tomllib.loads(_read("REUSE.toml"))["annotations"]
    brand = annotations[-1]
    logos = {
        "docs/assets/anulum_logo.png",
        "docs/assets/anulum_logo_company.jpg",
        "docs/assets/fortis_studio_logo.jpg",
        "docs/assets/protoscience_logo.png",
    }
    brand_name = re.compile(
        r"anulum[_-]logo|fortis_studio_logo|protoscience_logo", re.IGNORECASE
    )
    assert {n for n in _tracked_files() if brand_name.search(Path(n).name)} == logos
    assert set(brand["path"]) == logos
    assert brand["precedence"] == "override"
    assert brand["SPDX-FileCopyrightText"] == (
        "Miroslav Šotek <protoscience@anulum.li>"
    )
    assert brand["SPDX-License-Identifier"] == "LicenseRef-ANULUM-Brand"
    licence = _read("LICENSES", "LicenseRef-ANULUM-Brand.txt")
    assert hashlib.sha256(licence.encode("utf-8")).hexdigest() == (
        "2e3f40f155540b738031b3f434a19739aef07acb8796cb75fae9e46bf273b905"
    )


_BRAND_KIT_SHA256 = {
    "PROTOSCIENCE.svg": (
        "4e9ce3e8daad06abfd40adaacf6cc1eb0fb9d5de54ce870f6811716f6cba4763"
    ),
    "PROTOSCIENCE_transparent.png": (
        "b92ca43e3d9efb4450404700bab83d98d32dcaf1bd29cafead7c609f9ef5df2f"
    ),
    "anulum_aaa.svg": (
        "350b0de8ade43bc49fcc36a3970f9fc6bbcc0e4f263f379d660f88e31cb30115"
    ),
    "anulum_aaa_transparent.png": (
        "ff8aed2b25fc66a5f8092df7d7580a9e298c82d0f65716b81c852a1eed3a4e5e"
    ),
    "SCPN-SYSTEMS-INTEGRATION/SCPN-SIC_emblem_color.svg": (
        "0c2319a3bb8f3f4ab92892754d88776a9d710b255ee85f6c2c92db30d0d35fc4"
    ),
    "SCPN-SYSTEMS-INTEGRATION/SCPN-SIC_emblem_color_2048.png": (
        "924621d3effa5f2c8e78d9701c6d7827bb2474fc1068df50a17527a676cc2e79"
    ),
    "SCPN-SYSTEMS-INTEGRATION/SCPN-SIC_emblem_white.svg": (
        "1f9b999e5a01127a8b16aa477e8e20be797ff778d668ddb5dd0f7b1bbd54923e"
    ),
    "SCPN-SYSTEMS-INTEGRATION/SCPN-SIC_emblem_white_2048.png": (
        "aae16c284bd442bae66d92a0c87fbd3d146e5dd9c2b6ca65fba41482346ea18d"
    ),
    "SCPN-SYSTEMS-INTEGRATION/SCPN-SIC_logo_color.svg": (
        "cc6e01a039f05660b8582504cd0f4a7c2a007d643b0198559f602ba0b7cb648e"
    ),
    "SCPN-SYSTEMS-INTEGRATION/SCPN-SIC_logo_color_2048.png": (
        "17426892e1059b08ce859d2637a947ba18b928309805ddcbc15abb9a41f17e87"
    ),
    "SCPN-SYSTEMS-INTEGRATION/SCPN-SIC_logo_white.svg": (
        "5f554a9090c47337f66a88f2b9898d683e83969054648aba7ead2e35c9863d39"
    ),
    "SCPN-SYSTEMS-INTEGRATION/SCPN-SIC_logo_white_2048.png": (
        "264caf8d4a8ef6ec011dd5bd35235434d64271cd8e8101b42429a6bdce8eb0a0"
    ),
}


def test_owner_brand_kit_is_unmodified_and_outside_the_agpl() -> None:
    """The brand kit is the owner's kit byte for byte, under the owner's terms."""
    root = Path(__file__).resolve().parents[1]
    kit = root / "docs" / "assets" / "brand"
    found = {
        path.relative_to(kit).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(kit.rglob("*"))
        if path.is_file()
    }
    assert found == _BRAND_KIT_SHA256

    annotations = tomllib.loads((root / "REUSE.toml").read_text(encoding="utf-8"))[
        "annotations"
    ]
    kit_entries = [
        entry for entry in annotations if entry["path"] == "docs/assets/brand/**"
    ]
    assert len(kit_entries) == 1
    assert kit_entries[0]["precedence"] == "override"
    assert (
        kit_entries[0]["SPDX-FileCopyrightText"]
        == "Miroslav Šotek <protoscience@anulum.li>"
    )
    assert (
        kit_entries[0]["SPDX-License-Identifier"] == "LicenseRef-Owner-Supplied-Emblem"
    )
    terms = " ".join(
        (root / "LICENSES" / "LicenseRef-Owner-Supplied-Emblem.txt")
        .read_text(encoding="utf-8")
        .split()
    )
    assert "not licensed under the GNU Affero General Public License" in terms
    assert "copied unmodified" in terms


def test_only_the_oversized_brand_mark_is_exempt_from_the_large_file_hook() -> None:
    """The 500 KB hook keeps every file but the 879 KB ANULUM mark."""
    root = Path(__file__).resolve().parents[1]
    hooks = (root / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    assert hooks.count("- id: check-added-large-files") == 1
    block = re.search(
        r"- id: check-added-large-files\n\s+args: \[\"?--maxkb=500\"?\]\n"
        r"\s+#[^\n]*\n\s+exclude: (\S+)\n",
        hooks,
    )
    assert block is not None
    assert block[1] == r"^docs/assets/brand/anulum_aaa_transparent\.png$"
    kit = root / "docs" / "assets" / "brand"
    oversized = sorted(
        path.relative_to(kit).as_posix()
        for path in kit.rglob("*")
        if path.is_file() and -(-path.stat().st_size // 1024) > 500
    )
    assert oversized == ["anulum_aaa_transparent.png"]
    assert re.fullmatch(block[1], "docs/assets/brand/anulum_aaa_transparent.png")
    assert not re.fullmatch(block[1], "docs/assets/brand/anulum_aaa.svg")
