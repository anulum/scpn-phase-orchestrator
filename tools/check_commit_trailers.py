# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Commit trailer closing-order check
"""Check that a commit message ends with its trailers in the fixed closing order.

The message must end with one contiguous paragraph, below a subject and set
apart from the text above by a blank line:
``Work-Item:`` lines (zero or more), at most one ``Hooks-Verified:`` stamp, one
``Seat:`` line, then the authorship line. A trailer key spelled in another case,
a malformed work-item id or stamp, a blank line inside the paragraph, or any
other order is refused. The authorship text itself is checked by
``tools/check_commit_authorship.py``; this check reads its position only.

Lines end at LF, with an optional CR before it, and a line is blank when it
holds only spaces, tabs and CRs. These are Git's own rules, so a paragraph here
is a paragraph for Git.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

AUTHORSHIP_LINE = "Authored by Anulum Fortis & Arcane Sapience (protoscience@anulum.li)"
ORDER = "`Work-Item:`* -> `Hooks-Verified:`? -> `Seat:` -> authorship"

_WORK_ITEM_KEY = re.compile(r"^\s*work-item\s*:", re.IGNORECASE)
_WORK_ITEM = re.compile(r"^Work-Item: [A-Z]{2,8}-[1-9][0-9]*(?:/[A-Za-z0-9._-]+)?$")
_STAMP_KEY = re.compile(r"^\s*hooks-verified\s*:", re.IGNORECASE)
_STAMP = re.compile(r"^Hooks-Verified: pre-commit sha256:[0-9a-f]{16}$")
_SEAT_KEY = re.compile(r"^\s*seat\s*:", re.IGNORECASE)
_SEAT = re.compile(r"^Seat: [A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_VENDOR_SEAT = re.compile(
    r"^Seat: (?:claude|codex|grok|gemini|kimi|qwen|llama)\b", re.I
)
_SCISSORS = re.compile(rb"^\S+ -{24} >8 -{24}$", re.MULTILINE)


def _text_git_keeps(data: bytes) -> bytes:
    """Clean a commit-msg hook file as Git does right after the hook.

    When an editor ran, the file still holds Git's comment lines and, with
    ``git commit --verbose``, the diff below the scissors line. Git sets
    ``GIT_EDITOR=:`` for the hook when no editor ran; comment lines are then
    part of the message. ``commit.cleanup`` and ``--cleanup`` are not read.
    """
    command = ["git", "stripspace"]
    if os.environ.get("GIT_EDITOR") != ":":
        data = _SCISSORS.split(data)[0]
        command.append("--strip-comments")
    return subprocess.run(command, input=data, capture_output=True, check=True).stdout


def _has_text(line: str) -> bool:
    """Tell whether Git keeps this line as text rather than as a blank line."""
    return bool(line.strip(" \t\r"))


def validate_commit_trailers(message: str) -> list[str]:
    """Return every closing-order violation of one commit message.

    Parameters
    ----------
    message : str
        Decoded commit text; LF or CRLF line ends, a missing final newline
        and trailing blank lines are accepted.

    Returns
    -------
    list[str]
        Empty for a passing message; otherwise each malformed trailer, a
        missing or repeated ``Seat:``, a repeated stamp, and one finding on
        the final paragraph: out of order, without a subject above it, or
        joined to the text above it.
    """
    lines = [line.removesuffix("\r") for line in message.split("\n")]
    violations: list[str] = []
    work = [i for i, line in enumerate(lines) if _WORK_ITEM_KEY.match(line)]
    stamps = [i for i, line in enumerate(lines) if _STAMP_KEY.match(line)]
    seats = [i for i, line in enumerate(lines) if _SEAT_KEY.match(line)]
    authorship = [i for i, line in enumerate(lines) if line == AUTHORSHIP_LINE]

    violations += [
        f"malformed `Work-Item:` trailer: {lines[i].strip()!r}"
        for i in work
        if _WORK_ITEM.fullmatch(lines[i]) is None
    ]
    if len(stamps) > 1:
        violations.append("expected at most one `Hooks-Verified:` stamp")
    violations += [
        f"malformed `Hooks-Verified:` stamp: {lines[i].strip()!r}"
        for i in stamps
        if _STAMP.fullmatch(lines[i]) is None
    ]
    if len(seats) != 1:
        violations.append("expected exactly one `Seat:` trailer")
    for i in seats:
        if _SEAT.fullmatch(lines[i]) is None:
            violations.append(f"malformed `Seat:` trailer: {lines[i].strip()!r}")
        elif _VENDOR_SEAT.match(lines[i]):
            violations.append("a `Seat:` trailer must not name a vendor")

    if len(seats) == 1 and len(authorship) == 1 and len(stamps) <= 1:
        expected = [*work, *stamps, seats[0], authorship[0]]
        start = expected[0]
        contiguous = expected == list(range(start, start + len(expected)))
        last = max(i for i, line in enumerate(lines) if _has_text(line))
        if not contiguous or expected[-1] != last:
            violations.append(
                f"trailers must end the message as one paragraph in order: {ORDER}"
            )
        elif not any(_has_text(line) for line in lines[:start]):
            violations.append("the trailer paragraph needs a subject above it")
        elif _has_text(lines[start - 1]):
            violations.append(
                "a blank line must separate the trailer paragraph from the text above"
            )
    return violations


def main(argv: list[str] | None = None) -> int:
    """Check every message file given by the commit hook or the CI range check.

    Parameters
    ----------
    argv : list of str or None
        Message file paths, with ``--commit-hook`` when Git has not cleaned
        them yet; ``None`` reads the process arguments.

    Returns
    -------
    int
        Zero when every message passes; one when any is refused, cannot be
        read as UTF-8 or cannot be cleaned by Git. Diagnostics name the file
        and go to stderr.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--commit-hook",
        action="store_true",
        help="read the files as the commit-msg hook gets them, before Git cleans them",
    )
    parser.add_argument("message_files", nargs="+", type=Path)
    args = parser.parse_args(argv)
    failed = False
    for message_file in args.message_files:
        try:
            data = message_file.read_bytes()
            if args.commit_hook:
                data = _text_git_keeps(data)
            violations = validate_commit_trailers(data.decode("utf-8"))
        except (OSError, UnicodeError) as exc:
            violations = [f"could not read UTF-8 commit message: {exc}"]
        except subprocess.CalledProcessError as exc:
            reason = exc.stderr.decode("utf-8", "replace").strip()
            violations = [f"git could not clean the commit message: {reason}"]
        for violation in violations:
            print(f"{message_file}: {violation}", file=sys.stderr)
        failed = failed or bool(violations)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
