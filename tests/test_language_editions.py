# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — declared language editions

"""Hold docs/reference/language_editions.md to the tree it describes.

Each language with tracked source files has one place that declares its
edition or version. The declarations are read from those places, and a tracked
source file of a type the document does not list fails the inventory.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCUMENT = ROOT / "docs" / "reference" / "language_editions.md"
SOURCE_SUFFIXES = {
    ".py": "Python",
    ".pyi": "Python",
    ".rs": "Rust",
    ".jl": "Julia",
    ".go": "Go",
    ".mojo": "Mojo",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".mjs": "JavaScript modules",
    ".c": "C",
    ".lean": "Lean",
    ".v": "Verilog",
    ".proto": "Protocol Buffers",
    ".qasm": "OpenQASM",
    ".sh": "Shell",
}
NON_SOURCE_SUFFIXES = frozenset(
    {
        ".bib",
        ".cff",
        ".css",
        ".csv",
        ".html",
        ".in",
        ".ini",
        ".ipynb",
        ".jpg",
        ".json",
        ".license",
        ".lock",
        ".md",
        ".mod",
        ".pdf",
        ".png",
        ".queuewaves",
        ".sum",
        ".svg",
        ".tex",
        ".toml",
        ".txt",
        ".typed",
        ".yaml",
        ".yml",
    }
)
# Expected outputs of the exporters, compared byte for byte; no build reads them.
EXPECTED_OUTPUTS = Path("tests/fixtures/report_snapshots")
PLAIN_NAMES = frozenset(
    {
        "CODEOWNERS",
        "Dockerfile",
        "LICENSE",
        "Makefile",
        "SHA256SUMS",
        "lean-toolchain",
        ".dockerignore",
        ".editorconfig",
        ".gitattributes",
        ".gitignore",
        ".gitmessage",
    }
)
HOOK_SCRIPTS = frozenset(
    {".githooks/commit-msg", ".githooks/pre-commit", ".githooks/pre-push"}
)
BASH_LINES = ("#!/usr/bin/env bash", "#!/bin/bash -eu")
LATER_BUILTINS = re.compile(
    r"\.(?:findLast|findLastIndex|toSorted|toReversed|toSpliced|isWellFormed|toWellFormed)\("
    r"|Object\.groupBy|Map\.groupBy|Array\.fromAsync|Promise\.(?:withResolvers|try)"
    r"|RegExp\.escape|Math\.sumPrecise|Float16Array|\bawait using\b"
)


def _read(*parts: str) -> str:
    """Return a repository file as text."""
    return ROOT.joinpath(*parts).read_text(encoding="utf-8")


def _tracked() -> list[Path]:
    """Return every tracked file but the expected outputs, relative to the root."""
    git = shutil.which("git")
    assert git is not None
    listing = subprocess.run(
        [git, "-C", str(ROOT), "ls-files", "-z"],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout
    paths = [Path(name) for name in listing.split("\0") if name]
    return [path for path in paths if path.parent != EXPECTED_OUTPUTS]


def _documented_languages() -> dict[str, str]:
    """Return each language row of the document as language to declaration."""
    rows = re.findall(
        r"^\| ([^|]+) \| ([^|]+) \| ([^|]+) \| (.+) \|$", _read_document(), re.M
    )
    return {
        language.strip(): declaration.strip()
        for language, _, _, declaration in rows[1:]
        if not set(language.strip()) <= {"-"}
    }


def _read_document() -> str:
    """Return the language editions document."""
    return DOCUMENT.read_text(encoding="utf-8")


def _suffix(path: Path) -> str:
    """Return the lower-case suffix, or an empty string for a plain name.

    A name that is only a leading dot and letters, such as ``.gitignore``, has
    no suffix.
    """
    return path.suffix.lower()


def test_every_tracked_file_type_is_a_language_or_a_known_non_source_type() -> None:
    """Closed world: a new file type must be listed as a language or as non-source."""
    documented = _documented_languages()
    assert set(SOURCE_SUFFIXES.values()) == set(documented)
    assert set(SOURCE_SUFFIXES) & NON_SOURCE_SUFFIXES == set()
    tracked = _tracked()
    suffixes = {_suffix(path) for path in tracked if _suffix(path)}
    assert suffixes - set(SOURCE_SUFFIXES) - NON_SOURCE_SUFFIXES == set()
    assert set(SOURCE_SUFFIXES) <= suffixes
    plain = {path for path in tracked if not _suffix(path)}
    unknown = sorted(
        path.as_posix()
        for path in plain
        if path.name not in PLAIN_NAMES and path.as_posix() not in HOOK_SCRIPTS
    )
    assert unknown == []
    assert {path.as_posix() for path in plain} >= HOOK_SCRIPTS


def test_the_folder_left_out_holds_only_outputs_that_a_test_compares() -> None:
    """No source file can hide among the expected outputs."""
    comparison = _read("tests", "test_report_snapshots.py")
    outputs = {
        path.name
        for path in (ROOT / EXPECTED_OUTPUTS).iterdir()
        if path.suffix != ".license"
    }
    assert outputs != set()
    assert {name for name in outputs if f'"{name}"' not in comparison} == set()
    assert f"`{EXPECTED_OUTPUTS.as_posix()}`" in _read_document()


def test_every_file_with_an_interpreter_line_is_a_listed_script() -> None:
    """A file that starts with ``#!`` is a listed script or a known source type."""
    scripts = set()
    for path in _tracked():
        target = ROOT / path
        if not target.is_file():
            continue
        with target.open("rb") as handle:
            if handle.read(2) == b"#!":
                scripts.add(path)
    for path in sorted(scripts):
        first = (ROOT / path).read_text(encoding="utf-8").splitlines()[0]
        if _suffix(path) in (".py", ".jl", ".mjs"):
            continue
        assert _suffix(path) == ".sh" or path.as_posix() in HOOK_SCRIPTS, (
            path.as_posix()
        )
        assert first in BASH_LINES, path.as_posix()
    listed = {path for path in _tracked() if _suffix(path) == ".sh"}
    listed |= {Path(name) for name in HOOK_SCRIPTS}
    assert listed <= scripts


def test_python_rust_and_go_declarations_match_their_manifests() -> None:
    documented = _documented_languages()
    project = tomllib.loads(_read("pyproject.toml"))
    requires = project["project"]["requires-python"]
    assert f'requires-python = "{requires}"' in documented["Python"]
    lower = re.match(r">=3\.(\d+)", requires)
    assert lower is not None
    assert project["tool"]["ruff"]["target-version"] == f"py3{lower.group(1)}"

    workspace = tomllib.loads(_read("spo-kernel", "Cargo.toml"))["workspace"]["package"]
    assert f'edition = "{workspace["edition"]}"' in documented["Rust"]
    assert f'rust-version = "{workspace["rust-version"]}"' in documented["Rust"]
    crates = 0
    for manifest in (path for path in _tracked() if path.name == "Cargo.toml"):
        package = tomllib.loads(_read(*manifest.parts)).get("package")
        if package is None:
            continue
        crates += 1
        for key in ("edition", "rust-version"):
            assert package.get(key) not in (None, ""), (manifest.as_posix(), key)
    assert crates >= 7

    go_line = re.search(r"^go (\S+)$", _read("go", "go.mod"), re.M)
    assert go_line is not None
    assert f"`go {go_line.group(1)}`" in documented["Go"]


def test_julia_requirement_is_declared_and_shipped() -> None:
    documented = _documented_languages()
    requirement = json.loads(_read("src", "scpn_phase_orchestrator", "juliapkg.json"))
    assert requirement == {"julia": "^1.10.3"}
    assert f'"julia": "{requirement["julia"]}"' in documented["Julia"]
    project = tomllib.loads(_read("pyproject.toml"))
    package_data = project["tool"]["setuptools"]["package-data"]
    assert "juliapkg.json" in package_data["scpn_phase_orchestrator"]
    extra = project["project"]["optional-dependencies"]["julia"]
    assert extra == ["juliacall>=0.9,<0.10"]


def test_mojo_typescript_node_and_lean_declarations_match() -> None:
    documented = _documented_languages()
    lock = _read("requirements", "mojo-lock.txt")
    for package in ("mojo", "mojo-compiler"):
        pin = re.search(rf"^{package}==(\S+)", lock, re.M)
        assert pin is not None, package
        assert f"`{package}=={pin.group(1)}`" in documented["Mojo"]

    compiler = json.loads(_read("studio-web", "tsconfig.json"))["compilerOptions"]
    assert f'"target": "{compiler["target"]}"' in documented["TypeScript"]
    assert f'"module": "{compiler["module"]}"' in documented["TypeScript"]

    engines = json.loads(_read("studio-web", "package.json"))["engines"]
    assert f'"node": "{engines["node"]}"' in documented["TypeScript"]

    toolchain = _read("formal", "lean", "lean-toolchain").strip()
    assert f"`{toolchain}`" in documented["Lean"]


def test_c_and_verilog_declarations_are_where_the_document_says() -> None:
    documented = _documented_languages()
    assert '"-std=c11"' in _read("tests", "test_kernel_embedded_profile.py")
    assert "`-std=c11`" in documented["C"]
    sources = [path for path in _tracked() if path.suffix == ".v"]
    assert sources != []
    for source in sources:
        text = (ROOT / source).read_text(encoding="utf-8")
        assert "// Language: Verilog-2001 (IEEE 1364-2001)." in text, source.as_posix()
    assert "Verilog-2001 (IEEE 1364-2001)" in documented["Verilog"]


def test_each_proto_qasm_and_javascript_module_declares_itself() -> None:
    """Protocol Buffers, OpenQASM and JavaScript modules name their edition."""
    tracked = _tracked()
    protos = [path for path in tracked if _suffix(path) == ".proto"]
    programs = [path for path in tracked if _suffix(path) == ".qasm"]
    modules = [path for path in tracked if _suffix(path) == ".mjs"]
    assert protos != [] and programs != [] and modules != []
    for path in protos:
        text = (ROOT / path).read_text(encoding="utf-8")
        assert re.search(r'^syntax = "proto3";$', text, re.M), path.as_posix()
    for path in programs:
        text = (ROOT / path).read_text(encoding="utf-8")
        assert re.search(r"^OPENQASM 3\.0;$", text, re.M), path.as_posix()
    for path in modules:
        text = (ROOT / path).read_text(encoding="utf-8")
        assert "// Language: ECMAScript 2022 modules." in text, path.as_posix()
        assert LATER_BUILTINS.search(text) is None, path.as_posix()
        assert not path.as_posix().startswith("studio-web/"), path.as_posix()
    assert "ECMAScript 2022 modules" in _documented_languages()["JavaScript modules"]
    assert any(
        "Object.hasOwn" in (ROOT / path).read_text(encoding="utf-8") for path in modules
    )


def test_the_document_is_in_the_site_navigation() -> None:
    assert "Language Editions: reference/language_editions.md" in _read("mkdocs.yml")
