# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Commit message text as Git will store it
"""Read the commit-msg hook's file as Git will store it.

The hook gets the file as the author left it. When an editor ran, Git's comment
lines still stand in it and, with ``git commit --verbose``, the staged diff
below a scissors line. The commit message checks read the text without them.
"""

from __future__ import annotations

import os
import re
import subprocess

# A scissors line and, if Git wrote it for --verbose, its comment lines and the
# start of the diff. The second group is empty for a line the author typed.
_SCISSORS = re.compile(
    rb"^(\S+) -{24} >8 -{24}\n(?:(?:\1.*\n)*(diff --|Submodule ))?", re.MULTILINE
)


class CommitMessageError(Exception):
    """Git could not clean the message; the text is its own diagnostic."""


def text_git_keeps(data: bytes) -> bytes:
    """Clean a commit-msg hook file as Git does right after the hook.

    Parameters
    ----------
    data : bytes
        The file as the hook gets it. Git sets ``GIT_EDITOR=:`` for the hook
        when no editor ran; comment lines are then part of the message.

    Returns
    -------
    bytes
        The message without surplus blank lines and, after an editor, without
        comment lines and the ``--verbose`` diff.

    Raises
    ------
    CommitMessageError
        Git refuses to run, for example because its settings are broken.

    Notes
    -----
    Git does not tell the hook whether ``--verbose`` was given, and only then
    drops the text below the first scissors line. The text is therefore dropped
    only where a diff follows that line; anything else stays and is checked.
    ``commit.cleanup`` and ``--cleanup`` are not read.
    """
    command = ["git", "stripspace"]
    if os.environ.get("GIT_EDITOR") != ":":
        scissors = _SCISSORS.search(data)
        if scissors and scissors[2]:
            data = data[: scissors.start()]
        command.append("--strip-comments")
    result = subprocess.run(command, input=data, capture_output=True, check=False)
    if result.returncode != 0:
        reason = result.stderr.decode("utf-8", "replace").strip()
        raise CommitMessageError(f"git could not clean the commit message: {reason}")
    return result.stdout
