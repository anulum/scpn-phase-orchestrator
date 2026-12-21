# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Commit trailer closing-order tests
"""The commit trailer check, the installed hook and the CI range check agree.

Messages are real files run through the real command line and the tracked
``.githooks/commit-msg`` with bash, as Git runs them.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "check_commit_trailers.py"
SUBJECT = "feat(core): check publication scope"
AUTHORSHIP = "Authored by Anulum Fortis & Arcane Sapience (protoscience@anulum.li)"
SEAT = "Seat: 01a268f6"
WORK = "Work-Item: ABC-42"
STAMP = "Hooks-Verified: pre-commit sha256:0123456789abcdef"

ACCEPTED = [
    [SEAT, AUTHORSHIP],
    [WORK, SEAT, AUTHORSHIP],
    [WORK, STAMP, SEAT, AUTHORSHIP],
    [WORK, "Work-Item: OPS-7/step-2", SEAT, AUTHORSHIP],
]
REFUSED = [
    ([SEAT, WORK, AUTHORSHIP], "in order"),
    ([WORK, AUTHORSHIP, SEAT], "in order"),
    ([WORK, SEAT, STAMP, AUTHORSHIP], "in order"),
    ([WORK, "", SEAT, AUTHORSHIP], "in order"),
    (["Work-Item: ABC-0", SEAT, AUTHORSHIP], "malformed `Work-Item:`"),
    (["work-item: ABC-42", SEAT, AUTHORSHIP], "malformed `Work-Item:`"),
    ([STAMP, STAMP, SEAT, AUTHORSHIP], "at most one"),
    (["Hooks-Verified: pre-commit sha256:0123", SEAT, AUTHORSHIP], "malformed `Hooks"),
    ([AUTHORSHIP], "exactly one `Seat:`"),
    ([SEAT, "Seat: 0badc0de", AUTHORSHIP], "exactly one `Seat:`"),
    (["seat: 01a268f6", AUTHORSHIP], "malformed `Seat:`"),
    (["Seat: kimi-0001", AUTHORSHIP], "must not name a vendor"),
    ([SEAT, AUTHORSHIP, "", "Trailing prose after the trailers."], "in order"),
    ([SEAT, AUTHORSHIP, "", "\u00a0"], "in order"),
]


def _message(tmp_path: Path, trailers: list[str]) -> Path:
    """Write one commit message file with the given closing lines."""
    path = tmp_path / "COMMIT_EDITMSG"
    path.write_text(SUBJECT + "\n\nBody text.\n\n" + "\n".join(trailers) + "\n")
    return path


def _raw(tmp_path: Path, text: str) -> Path:
    """Write one commit message file byte for byte."""
    path = tmp_path / "COMMIT_EDITMSG"
    path.write_bytes(text.encode())
    return path


def _tool(path: Path) -> subprocess.CompletedProcess[str]:
    """Run the trailer check on one message file."""
    return subprocess.run(
        [sys.executable, str(TOOL), str(path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


@pytest.mark.parametrize("trailers", ACCEPTED)
def test_the_closing_order_is_accepted(tmp_path: Path, trailers: list[str]) -> None:
    """Work items, an optional stamp, the seat, then the authorship line pass."""
    result = _tool(_message(tmp_path, trailers))
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


@pytest.mark.parametrize(("trailers", "reason"), REFUSED)
def test_any_other_closing_is_refused(
    tmp_path: Path, trailers: list[str], reason: str
) -> None:
    """Order, spelling, blank lines and malformed values are each refused."""
    result = _tool(_message(tmp_path, trailers))
    assert result.returncode == 1
    assert reason in result.stderr


@pytest.mark.parametrize(
    "text",
    [
        f"{SUBJECT}\n{WORK}\n{SEAT}\n{AUTHORSHIP}\n",
        f"{SUBJECT}\n\nBody text.\n{SEAT}\n{AUTHORSHIP}\n",
        f"{SUBJECT}\n\u00a0\n{SEAT}\n{AUTHORSHIP}\n",
        f"{SUBJECT}\n\f\n{SEAT}\n{AUTHORSHIP}\n",
        f"{SUBJECT}\n\nBody\u2028\u2028\n{SEAT}\n{AUTHORSHIP}\n",
        f"{SUBJECT}\n\nBody\r\r\n{SEAT}\n{AUTHORSHIP}\n",
    ],
)
def test_the_trailer_paragraph_needs_a_blank_line_above(
    tmp_path: Path, text: str
) -> None:
    """A block that Git reads as part of the text above it is refused."""
    result = _tool(_raw(tmp_path, text))
    assert result.returncode == 1
    assert "a blank line must separate" in result.stderr


@pytest.mark.parametrize("above", ["", "\n", "\n\n", " \t\r\n"])
@pytest.mark.parametrize("below", ["", "\n"])
def test_the_trailer_paragraph_needs_a_subject_above(
    tmp_path: Path, above: str, below: str
) -> None:
    """Git drops leading blank lines, so such a block would become the subject."""
    result = _tool(_raw(tmp_path, f"{above}{SEAT}\n{AUTHORSHIP}\n{below}"))
    assert result.returncode == 1
    assert "needs a subject above it" in result.stderr


@pytest.mark.parametrize("separator", ["", "  ", "\t", "\r"])
@pytest.mark.parametrize("end", ["\n", "\r\n"])
def test_a_line_git_reads_as_blank_separates(
    tmp_path: Path, separator: str, end: str
) -> None:
    """Spaces, tabs and CRs on the separating line do not join the paragraphs."""
    text = end.join([SUBJECT, separator, SEAT, AUTHORSHIP, separator, ""])
    result = _tool(_raw(tmp_path, text))
    assert result.returncode == 0, result.stderr


def test_a_block_with_two_faults_gets_one_paragraph_finding(tmp_path: Path) -> None:
    """A joined block in the wrong order is reported once, as out of order."""
    path = _raw(tmp_path, f"{SUBJECT}\n{SEAT}\n{WORK}\n{AUTHORSHIP}\n")
    result = _tool(path)
    assert result.returncode == 1
    assert result.stderr.splitlines() == [
        f"{path}: trailers must end the message as one paragraph in order: "
        "`Work-Item:`* -> `Hooks-Verified:`? -> `Seat:` -> authorship"
    ]


def test_an_unreadable_message_is_refused(tmp_path: Path) -> None:
    """A message that is not UTF-8 fails with a named diagnostic."""
    path = tmp_path / "COMMIT_EDITMSG"
    path.write_bytes(b"\xff\xfe not text")
    result = _tool(path)
    assert result.returncode == 1
    assert "could not read UTF-8" in result.stderr


@pytest.mark.parametrize(
    ("trailers", "accepted"),
    [([WORK, SEAT, AUTHORSHIP], True), ([WORK, AUTHORSHIP, SEAT], False)],
)
def test_the_tracked_hook_enforces_the_order(
    tmp_path: Path, trailers: list[str], accepted: bool
) -> None:
    """``.githooks/commit-msg`` refuses what the check refuses, run as Git runs it."""
    bash = shutil.which("bash")
    assert bash is not None
    result = subprocess.run(
        [
            bash,
            str(ROOT / ".githooks" / "commit-msg"),
            str(_message(tmp_path, trailers)),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert (result.returncode == 0) is accepted, result.stderr


def _git(repo: Path, *args: str, editor: Path | None = None) -> str:
    """Run git in the scratch repository, away from the user's own settings."""
    git = shutil.which("git")
    assert git is not None
    environment = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    environment |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    if editor is not None:
        environment["GIT_EDITOR"] = f'"{sys.executable}" "{editor}"'
    result = subprocess.run(
        [git, "-c", "user.name=A", "-c", "user.email=a@example.invalid", *args],
        cwd=repo,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    return f"rc={result.returncode}\n{result.stdout}{result.stderr}"


@pytest.fixture
def hooked_repo(tmp_path: Path) -> Path:
    """Create a repository that runs the tracked hook, with one staged file."""
    repo = tmp_path / "repo"
    for name in (".githooks/commit-msg", "tools/check_commit_trailers.py"):
        (repo / name).parent.mkdir(parents=True)
        shutil.copy2(ROOT / name, repo / name)
    (repo / "note.txt").write_text("text\n")
    assert _git(repo, "init", "-q").startswith("rc=0")
    assert _git(repo, "config", "core.hooksPath", ".githooks").startswith("rc=0")
    assert _git(repo, "add", "note.txt").startswith("rc=0")
    return repo


def _editor(tmp_path: Path, text: str) -> Path:
    """Write an editor that types ``text`` above what Git put in the file."""
    editor = tmp_path / "editor.py"
    editor.write_text(
        "import pathlib, sys\n"
        "path = pathlib.Path(sys.argv[1])\n"
        f"path.write_bytes({text.encode()!r} + path.read_bytes())\n"
    )
    return editor


@pytest.mark.parametrize("options", [[], ["--verbose"]])
def test_a_commit_written_in_an_editor_passes(
    tmp_path: Path, hooked_repo: Path, options: list[str]
) -> None:
    """Git's comment lines and the verbose diff below the trailers do not count."""
    text = f"{SUBJECT}\n\nBody text.\n\n{SEAT}\n{AUTHORSHIP}\n"
    output = _git(hooked_repo, "commit", *options, editor=_editor(tmp_path, text))
    assert output.startswith("rc=0"), output
    assert _git(hooked_repo, "log", "-1", "--format=%B") == f"rc=0\n{text}\n"


def test_a_block_alone_in_an_editor_is_refused(
    tmp_path: Path, hooked_repo: Path
) -> None:
    """Without the subject line Git would make the ``Seat:`` line the subject."""
    editor = _editor(tmp_path, f"\n{SEAT}\n{AUTHORSHIP}\n")
    output = _git(hooked_repo, "commit", editor=editor)
    assert output.startswith("rc=1")
    assert "needs a subject above it" in output


def test_a_comment_line_git_would_keep_is_refused(
    tmp_path: Path, hooked_repo: Path
) -> None:
    """Without an editor Git stores a ``#`` line, so it ends the message."""
    path = _raw(tmp_path, f"{SUBJECT}\n\n{SEAT}\n{AUTHORSHIP}\n# note\n")
    output = _git(hooked_repo, "commit", "-F", str(path))
    assert output.startswith("rc=1")
    assert "in order" in output


def test_the_range_check_reads_the_stored_message_as_it_is(tmp_path: Path) -> None:
    """Outside the hook a comment line below the trailers is part of the message."""
    result = _tool(_raw(tmp_path, f"{SUBJECT}\n\n{SEAT}\n{AUTHORSHIP}\n# note\n"))
    assert result.returncode == 1
    assert "in order" in result.stderr


def test_a_git_failure_refuses_the_message(tmp_path: Path) -> None:
    """A Git that cannot read its settings gives a named diagnostic."""
    settings = tmp_path / "gitconfig"
    settings.write_text("[core\n")
    path = _message(tmp_path, [SEAT, AUTHORSHIP])
    result = subprocess.run(
        [sys.executable, str(TOOL), "--commit-hook", str(path)],
        env={**os.environ, "GIT_CONFIG_GLOBAL": str(settings), "GIT_EDITOR": "vi"},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 1
    assert "git could not clean the commit message: " in result.stderr
    assert "bad config" in result.stderr


def test_commit_hooks_and_the_ci_range_check_run_it() -> None:
    """pre-commit's commit-msg stage and the CI range check both call the tool."""
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())
    hooks = {
        hook["id"]: hook for repo in config["repos"] for hook in repo.get("hooks", [])
    }
    assert (
        hooks["commit-trailer-order"]["entry"]
        == "python tools/check_commit_trailers.py --commit-hook"
    )
    assert hooks["commit-trailer-order"]["stages"] == ["commit-msg"]
    workflow = (ROOT / ".github/workflows/ci-static-analysis.yml").read_text()
    assert 'python tools/check_commit_trailers.py "${message_files[@]}"' in workflow
