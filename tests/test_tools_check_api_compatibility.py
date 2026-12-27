# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Tests for check_api_compatibility.py

"""``tools/check_api_compatibility.py`` run in small repositories with release tags."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tools import check_api_compatibility as compatibility

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "check_api_compatibility.py"
RECORD = "tools/api_breaks.json"
PACKAGE = "src/scpn_phase_orchestrator"
ENGINE = f"{PACKAGE}/engine.py"
OBJECT = "scpn_phase_orchestrator.engine"
SOURCE = '''"""Small engine."""

__all__ = ["Engine", "step"]


class Base:
    """Base class."""


class Engine(Base):
    """Engine."""

    def run(self, steps, dt=0.1):
        """Run."""


def step(phases, omegas, dt=0.01, *, method="euler"):
    """Step."""


def helper(phases):
    """Is not exported."""
'''
REMOVED = SOURCE.replace("def step(", "def advance(").replace('"step"', '"advance"')
REMOVAL = f"{OBJECT}.step: Public object was removed"
#: What cargo-semver-checks 0.52.0 prints for two breaks and a warning.
RUST = """
--- failure function_missing: pub fn removed or renamed ---

Description:
A publicly-visible function cannot be imported by its prior path.
        ref: https://doc.rust-lang.org/cargo/reference/semver.html#item-remove

Failed in:
  function engine::order::plv, previously in file /old tree/src/order.rs:56
  function engine::plv, previously in file /old tree/src/order.rs:56

--- failure function_parameter_count_changed: pub fn parameter count changed ---

Description:
A publicly-visible function now takes a different number of parameters.

Failed in:
  engine::order::mean now takes 3 parameters instead of 2, in /tree/src/order.rs:83

--- warning trait_must_use_added: trait #[must_use] added ---

Description:
A trait is now #[must_use].

Failed in:
  trait engine::Model in /tree/src/model.rs:3
"""
RUST_LINES = [
    "engine::order::mean now takes 3 parameters instead of 2: "
    "pub fn parameter count changed",
    "function engine::order::plv: pub fn removed or renamed",
    "function engine::plv: pub fn removed or renamed",
]
FILES = {
    "pyproject.toml": '[project]\nname = "engine"\nversion = "1.10.0"\n',
    RECORD: "{}\n",
    f"{PACKAGE}/__init__.py": '"""Package."""\n',
    ENGINE: SOURCE,
}


def _git(root: Path, *arguments: str) -> None:
    """Run git in ``root`` with an author of its own."""
    program = shutil.which("git")
    assert program is not None
    author = ["-c", "user.name=Test", "-c", "user.email=test@example.org"]
    subprocess.run(
        [program, "-C", str(root), *author, *arguments], check=True, capture_output=True
    )


def _write(root: Path, name: str, text: str) -> None:
    """Write one file of the repository."""
    (root / name).parent.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(text, encoding="utf-8")


def _release(root: Path, tag: str) -> None:
    """Commit the files as they are and set the tag of a release."""
    _git(root, "add", ".")
    _git(root, "commit", "--quiet", "--allow-empty", "--message", "change")
    _git(root, "tag", tag)


def _record(
    root: Path, reason: str, lines: list[str], *, language: str = "python"
) -> None:
    """Write the record with one reason and its breaks since the release 1.10.0."""
    groups = {language: [{"reason": reason, "breaks": lines}]}
    _write(root, RECORD, json.dumps({"v1.10.0": groups}))


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    """Return a repository with the releases 1.9.0 and 1.10.0."""
    _git(tmp_path, "init", "--quiet")
    for name, text in FILES.items():
        _write(tmp_path, name, text)
    _write(tmp_path, ENGINE, '"""Without a function."""\n')
    _release(tmp_path, "v1.9.0")
    _write(tmp_path, ENGINE, SOURCE)
    _release(tmp_path, "v1.10.0")
    _git(tmp_path, "tag", "values-1")
    return tmp_path


def _check(
    root: Path, capsys: pytest.CaptureFixture[str], *options: str
) -> tuple[int, list[str]]:
    """Return the exit status and the printed lines of the command."""
    status = compatibility.main(["--root", str(root), *options])
    printed = capsys.readouterr()
    assert printed.err == ""
    return status, printed.out.splitlines()


@pytest.mark.parametrize(
    ("old", "new", "line"),
    [
        ('"step"', '"helper"', "step: Public object is no longer exported"),
        ("class Engine(Base)", "class Engine", "Engine: Base class was removed: `"),
        (
            'def step(phases, omegas, dt=0.01, *, method="euler")',
            "class step",
            "step: Public object points to a different kind",
        ),
        ("steps, dt=0.1", "steps", "Engine.run(dt): Parameter was removed"),
        ("steps, dt=0.1", "steps, dt", "Engine.run(dt): Parameter is now required"),
        ("(phases, omegas", "(phases, lags, omegas", "step(lags): Parameter was added"),
        (
            "phases, omegas",
            "omegas, phases",
            "step(omegas): Positional parameter was moved",
        ),
        ("omegas, dt=0.01, *", "omegas, *, dt=0.01", "step(dt): Parameter kind was"),
        (
            "dt=0.01",
            "dt=0.02",
            "step(dt): Parameter default was changed: `0.01` -> `0.02`",
        ),
    ],
)
def test_a_break_names_the_object_and_what_happened(
    root: Path, old: str, new: str, line: str
) -> None:
    """Every kind of break is found, and its line holds the two values."""
    assert old in SOURCE
    _write(root, ENGINE, SOURCE.replace(old, new))
    found = compatibility.python_breaks(root, "v1.10.0")
    assert [text for text in found if text.startswith(f"{OBJECT}.{line}")]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("def helper(phases)", "def helper()"),
        ("*, method", "*lags, method"),
        ('method="euler"', 'method="euler", steps=1'),
        ("Is not exported", "Has another description"),
    ],
)
def test_a_compatible_change_needs_no_record(
    root: Path, capsys: pytest.CaptureFixture[str], old: str, new: str
) -> None:
    """An addition, and a change of a name that is not exported, break nobody."""
    assert old in SOURCE
    _write(root, ENGINE, SOURCE.replace(old, new))
    ok = "OK: 0 python breaks since v1.10.0, each with its reason"
    assert _check(root, capsys) == (0, [ok])


def test_the_record_must_equal_the_breaks(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A break without a record, a stale record and an empty reason all fail."""
    hint = f"The python breaks since v1.10.0 and their reasons belong in {RECORD}."
    _write(root, ENGINE, REMOVED)
    assert _check(root, capsys) == (1, [f"FAIL: not recorded: {REMOVAL}", hint])

    _record(root, "Use advance().", [REMOVAL])
    assert _check(root, capsys)[0] == 0

    _record(root, " ", [REMOVAL])
    empty = f"FAIL: recorded without a reason: ['{REMOVAL}']"
    assert _check(root, capsys) == (1, [empty, hint])

    _record(root, "Use advance().", [REMOVAL])
    _write(root, ENGINE, SOURCE)
    stale = f"FAIL: recorded, but not there: {REMOVAL}"
    assert _check(root, capsys) == (1, [stale, hint])


def test_a_release_begins_an_empty_list_and_keeps_the_older_one(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The breaks of a release are history after its tag, not stale records."""
    _write(root, ENGINE, REMOVED)
    _record(root, "Use advance().", [REMOVAL])
    _release(root, "v2.0.0")
    ok = "OK: 0 python breaks since v2.0.0, each with its reason"
    assert _check(root, capsys) == (0, [ok])


@pytest.mark.parametrize(
    ("version", "status"), [("1.10.0", 0), ("1.11.0", 1), ("1.10.1", 1), ("2.0.0", 0)]
)
def test_a_break_needs_the_next_major_version(
    root: Path, capsys: pytest.CaptureFixture[str], version: str, status: int
) -> None:
    """The version of the last release stands until the next one is prepared."""
    _write(root, ENGINE, REMOVED)
    _record(root, "Use advance().", [REMOVAL])
    project = FILES["pyproject.toml"].replace("1.10.0", version)
    _write(root, "pyproject.toml", project)
    found, printed = _check(root, capsys)
    assert found == status
    message = f"FAIL: {version} breaks the interface of v1.10.0; it must be 2.0.0"
    assert (message in printed) is bool(status)


def test_the_rust_breaks_are_read_from_what_the_program_printed(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each place is a line without its path; a warning is no break."""
    printed = root / "semver.txt"
    _write(root, printed.name, RUST)
    options = ("--rust", str(printed), "--status", "100")
    status, lines = _check(root, capsys, *options)
    assert status == 1
    assert lines[:-1] == [f"FAIL: not recorded: {line}" for line in RUST_LINES]

    _record(root, "Use order::value().", RUST_LINES, language="rust")
    ok = "OK: 3 rust breaks since v1.10.0, each with its reason"
    assert _check(root, capsys, *options) == (0, [ok])
    assert _check(root, capsys)[0] == 0


@pytest.mark.parametrize(
    ("printed", "status", "message"),
    [
        ("", 1, "cargo semver-checks ended with status 1"),
        ("", 100, "cargo semver-checks: 0 breaks, status 100"),
        (RUST, 0, "cargo semver-checks: 3 breaks, status 0"),
        (
            "--- failure function_missing: pub fn removed ---\n",
            100,
            "cargo semver-checks names no place for: pub fn removed",
        ),
    ],
)
def test_an_unusable_rust_comparison_fails(
    root: Path,
    capsys: pytest.CaptureFixture[str],
    printed: str,
    status: int,
    message: str,
) -> None:
    """A program that stopped or prints another form must not pass as no break."""
    _write(root, "semver.txt", printed)
    options = ("--rust", str(root / "semver.txt"), "--status", str(status))
    assert _check(root, capsys, *options) == (1, [f"FAIL: {message}"])


def test_the_last_release_can_be_printed_for_other_programs(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Versions are compared as numbers, and other tags are left out."""
    assert _check(root, capsys, "--print-release") == (0, ["v1.10.0"])


def test_a_checkout_without_release_tags_fails(root: Path) -> None:
    """A shallow checkout must not pass for want of something to compare with."""
    _git(root, "tag", "--delete", "v1.9.0", "v1.10.0")
    message = "FAIL: no release tag found; fetch the history with its tags"
    with pytest.raises(SystemExit, match=f"^{message}$"):
        compatibility.main(["--root", str(root), "--print-release"])


def test_a_system_without_git_is_told_so(root: Path) -> None:
    """The command says what is missing."""
    run = subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(root)],
        env={**os.environ, "PATH": str(root)},
        capture_output=True,
        encoding="utf-8",
    )
    assert run.returncode == 1
    assert run.stderr == "FAIL: git is needed to compare with the last release\n"


def test_the_record_of_the_repository_holds_reasons_and_sorted_lines() -> None:
    """Each list belongs to a release tag, and each break stands in it once."""
    record = json.loads((ROOT / RECORD).read_text(encoding="utf-8"))
    for tag, languages in record.items():
        assert re.fullmatch(r"v\d+\.\d+\.\d+", tag)
        assert set(languages) <= {"python", "rust", "unchecked"}
        for groups in languages.values():
            lines = [line for group in groups for line in group["breaks"]]
            assert len(lines) == len(set(lines))
            for group in groups:
                assert set(group) == {"reason", "breaks"}
                assert group["reason"].strip()
                assert group["breaks"] == sorted(group["breaks"])


def test_ci_compares_with_the_tags_and_the_locked_tool() -> None:
    """The job fetches the history and installs griffe from its hash-locked file."""
    text = (ROOT / ".github/workflows/ci-static-analysis.yml").read_text("utf-8")
    steps = yaml.safe_load(text)["jobs"]["commit-messages"]["steps"]
    assert [
        step["with"]["fetch-depth"] for step in steps if "checkout@" in str(step)
    ] == [0]
    lock = "requirements/api-check-tools.txt"
    (step,) = [step for step in steps if SCRIPT.name in step.get("run", "")]
    assert step["run"].splitlines() == [
        f"pip install --require-hashes --no-deps -r {lock}",
        "python tools/check_api_compatibility.py",
    ]
    assert not {"if", "continue-on-error"} & set(step)
    assert re.search(
        r"^griffelib==\d+\.\d+\.\d+ \\\n    --hash=sha256:[0-9a-f]{64}",
        (ROOT / lock).read_text(encoding="utf-8"),
        re.MULTILINE,
    )
