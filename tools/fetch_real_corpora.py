# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — fetch helper for citation-only real corpora

"""Fetch and verify the public corpora that the early-warning studies read.

``tools/real_corpora.json`` names each file with its source, its size and its
SHA-256. A file enters the data folder under its own name only after both agree;
until then it is ``<name>.part``, which the next run continues. None of the
sources asks for an account. The files stay under ``data/`` and are never
committed.

    python tools/fetch_real_corpora.py dakos
    python tools/fetch_real_corpora.py physionet-chbmit physionet-afdb
    python tools/fetch_real_corpora.py psml          # 5.2 GB, needs unzip
    python tools/fetch_real_corpora.py --dry-run all
    python tools/fetch_real_corpora.py verify        # every corpus
    python tools/fetch_real_corpora.py verify dakos

The exit code is 1 when a file is missing, differs or cannot be fetched, and 2
when the manifest or the command is not valid.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from scpn_phase_orchestrator._http import http_opener

MANIFEST = Path(__file__).with_name("real_corpora.json")
CHUNK = 1 << 20
TIMEOUT_S = 120
WORKERS = 4
_PLAIN_NAME = re.compile(r"[A-Za-z0-9][\w.-]*")
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class SourceFile:
    """One published file and what it must be."""

    path: Path
    url: str
    size: int
    sha256: str

    def state(self) -> str:
        """Return ``ok``, ``missing`` or ``differs``."""
        if not self.path.is_file():
            return "missing"
        if self.path.stat().st_size != self.size:
            return "differs"
        return "ok" if _sha256(self.path) == self.sha256 else "differs"


@dataclass(frozen=True)
class Corpus:
    """The files of one source; an archive is unpacked beside itself."""

    name: str
    files: tuple[SourceFile, ...]
    unpack: bool

    @property
    def unpacked(self) -> Path:
        """Marker that the archive was unpacked to the end."""
        return self.files[0].path.with_name(".extracted")


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_corpora(manifest: Path, data_root: Path) -> dict[str, Corpus]:
    """Read the manifest and place its files under ``data_root``.

    A name that could leave the data folder, a source without TLS (except on
    this machine) and a file without size or digest are refused.
    """
    document = json.loads(manifest.read_text(encoding="utf-8"))
    corpora = {}
    for entry in document["corpora"]:
        base = urlsplit(entry["base_url"])
        if base.scheme != "https" and base.hostname != "127.0.0.1":
            raise ValueError(f"{entry['name']}: the source must be an https address")
        for name in (entry["folder"], *(file["name"] for file in entry["files"])):
            if not _PLAIN_NAME.fullmatch(name):
                raise ValueError(f"{entry['name']}: not a plain file name: {name!r}")
        for file in entry["files"]:
            if file["bytes"] <= 0 or not _SHA256.fullmatch(file["sha256"]):
                raise ValueError(f"{file['name']}: no valid size and SHA-256")
        corpora[entry["name"]] = Corpus(
            name=entry["name"],
            files=tuple(
                SourceFile(
                    path=data_root / entry["folder"] / file["name"],
                    url=entry["base_url"] + file["name"],
                    size=file["bytes"],
                    sha256=file["sha256"],
                )
                for file in entry["files"]
            ),
            unpack=entry.get("unpack", False),
        )
    return corpora


def fetch(file: SourceFile) -> str:
    """Fetch one file, or continue it, and return what happened.

    Raises
    ------
    OSError
        If the source does not answer, ends early or sends another file, or if
        a different file already has the name.
    """
    state = file.state()
    if state == "ok":
        return "already here"
    if state == "differs":
        raise OSError("a different file has this name; move it away first")
    file.path.parent.mkdir(parents=True, exist_ok=True)
    part = file.path.with_name(f"{file.path.name}.part")
    start = part.stat().st_size if part.is_file() else 0
    if start >= file.size:
        start = 0
    opener = http_opener()
    opener.addheaders = [("User-Agent", "spo-fetch-real-corpora")]
    if start:
        opener.addheaders.append(("Range", f"bytes={start}-"))
    with opener.open(file.url, timeout=TIMEOUT_S) as response:
        # A source that ignores the range answers 200 and sends the whole file.
        if response.status != http.client.PARTIAL_CONTENT:
            start = 0
        with part.open("ab" if start else "wb") as stream:
            done = start
            while done < file.size and (block := response.read(CHUNK)):
                stream.write(block)
                before, done = done, done + len(block)
                if before * 10 // file.size != done * 10 // file.size:
                    print(f"  {file.path.name}: {done:,} bytes", flush=True)
    if done < file.size:
        raise OSError(f"ended after {done:,} of {file.size:,} bytes; run again")
    if done > file.size or _sha256(part) != file.sha256:
        part.unlink()
        raise OSError("the source sent another file than the manifest names")
    part.replace(file.path)
    return "fetched"


def _attempt(file: SourceFile) -> bool:
    try:
        print(f"  {file.path.name}: {fetch(file)}", flush=True)
    except (OSError, http.client.HTTPException) as error:
        print(f"  {file.path.name}: FAILED: {error}", flush=True)
        return False
    return True


def fetch_corpus(corpus: Corpus) -> bool:
    """Fetch every file of a corpus and unpack its archive; return success."""
    with ThreadPoolExecutor(WORKERS) as pool:
        complete = all(list(pool.map(_attempt, corpus.files)))
    if not complete or not corpus.unpack or corpus.unpacked.exists():
        return complete
    # Most entries of the archive are Deflate64, which zipfile cannot read.
    unzip = shutil.which("unzip")
    if unzip is None:
        print("  FAILED: the archive needs the program unzip")
        return False
    archive = corpus.files[0].path
    print(f"  {archive.name}: unpacking", flush=True)
    command = [unzip, "-q", "-o", str(archive), "-d", str(archive.parent)]
    if subprocess.run(command, check=False).returncode:
        print("  FAILED: unzip could not read the archive")
        return False
    corpus.unpacked.write_text(f"{corpus.files[0].sha256}\n", encoding="utf-8")
    return True


def verify_corpus(corpus: Corpus) -> bool:
    """Compare every file with the manifest; return whether all agree."""
    states = {file.path.name: file.state() for file in corpus.files}
    if corpus.unpack and not corpus.unpacked.exists():
        states["its content"] = "not unpacked"
    good = sum(state == "ok" for state in states.values())
    print(f"  {good} of {len(states)} verified")
    for name, state in states.items():
        if state != "ok":
            print(f"  {name}: {state}")
    return good == len(states)


def main(argv: list[str] | None = None) -> int:
    """Fetch or verify the named corpora and return the exit code."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("commands", nargs="+", metavar="CORPUS|all|verify")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument(
        "--dry-run", action="store_true", help="say what would be fetched"
    )
    args = parser.parse_args(argv)
    try:
        corpora = load_corpora(args.manifest, args.data_root.resolve())
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(f"cannot use {args.manifest}: {error!r}")
    named = set(args.commands) - {"verify"}
    if unknown := named - {*corpora, "all"}:
        parser.error(f"unknown: {sorted(unknown)}; known: {sorted(corpora)}")
    good = True
    for corpus in corpora.values():
        if named and not named & {corpus.name, "all"}:
            continue
        print(corpus.name)
        if "verify" in args.commands:
            good &= verify_corpus(corpus)
        elif args.dry_run:
            for file in corpus.files:
                if file.state() != "ok":
                    print(f"  would fetch {file.url} ({file.size:,} bytes)")
        else:
            good &= fetch_corpus(corpus)
    return 0 if good else 1


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    sys.exit(main())
