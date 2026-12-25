#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Kernel version guard

"""Fail when the kernel changed but keeps the version of a published one.

``spo-kernel`` has a version of its own, and the release run leaves out files that the
package index holds already. A changed kernel under a published version would therefore
never reach its users. The first release tag with the current version marks what was
published under it: the sources of the shipped crates and the locked crates must still
be the same. The ``rust`` extra has to ask for at least the current version.

The tags must be there; a checkout without them fails.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tomllib
from pathlib import Path, PurePosixPath
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
FFI = PurePosixPath("spo-kernel/crates/spo-ffi")
LOCK = "spo-kernel/Cargo.lock"
PARTS = ("src", "Cargo.toml")


def _git(root: Path, *arguments: str) -> str:
    """Return what ``git`` prints in ``root``."""
    program = shutil.which("git")
    if program is None:
        raise SystemExit("FAIL: git is needed to compare the kernel with its release")
    return subprocess.run(
        [program, "-C", str(root), *arguments],
        check=True,
        capture_output=True,
        encoding="utf-8",
    ).stdout


def _kernel_version(pyproject: str) -> str:
    """Return the version in the text of the kernel's ``pyproject.toml``."""
    return str(tomllib.loads(pyproject)["project"]["version"])


def _shipped_crates(root: Path) -> list[str]:
    """Return the folders of the extension crate and of every crate it is built from."""
    found = [FFI]
    for crate in found:
        manifest = tomllib.loads((root / crate / "Cargo.toml").read_text("utf-8"))
        for needed in manifest.get("dependencies", {}).values():
            if isinstance(needed, dict) and "path" in needed:
                folder = (root / crate / needed["path"]).resolve()
                path = PurePosixPath(folder.relative_to(root.resolve()).as_posix())
                if path not in found:
                    found.append(path)
    return [str(path) for path in found]


def _locked(text: str) -> list[dict[str, Any]]:
    """Return the locked crates from outside the workspace."""
    packages: list[dict[str, Any]] = tomllib.loads(text)["package"]
    return [package for package in packages if "source" in package]


def problems(root: Path) -> list[str]:
    """Return what keeps the kernel in ``root`` from being released, one line each."""
    version = _kernel_version((root / FFI / "pyproject.toml").read_text("utf-8"))
    tags = _git(root, "tag", "--merged", "HEAD", "--sort=creatordate", "--list", "v*")
    if not tags.split():
        return ["no release tag found; fetch the history with its tags"]

    found = []
    package = tomllib.loads((root / "pyproject.toml").read_text("utf-8"))
    extra = package["project"]["optional-dependencies"]["rust"]
    if f"spo-kernel>={version}" not in extra:
        found.append(f"the rust extra asks for {extra}, not for spo-kernel>={version}")

    for tag in tags.split():
        settings = f"{FFI}/pyproject.toml"
        if not _git(root, "ls-tree", "--name-only", tag, settings):
            continue
        if _kernel_version(_git(root, "show", f"{tag}:{settings}")) != version:
            continue
        crates = _shipped_crates(root)
        sources = [f"{crate}/{part}" for crate in crates for part in PARTS]
        changed = _git(root, "diff", "--name-only", tag, "--", *sources).split()
        locked = _locked(_git(root, "show", f"{tag}:{LOCK}"))
        if locked != _locked((root / LOCK).read_text("utf-8")):
            changed.append(LOCK)
        if changed:
            found.append(
                f"spo-kernel {version} was published with {tag}, but these files "
                f"changed since: {', '.join(changed)}; give the kernel a new version"
            )
        break
    return found


def main() -> int:
    """Report the state of the kernel's version and return the exit status."""
    found = problems(ROOT)
    for problem in found:
        print(f"FAIL: {problem}")
    if not found:
        print("OK: the kernel's version stands for its sources")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
