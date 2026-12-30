# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Corpus fetcher tests

"""Fetch files from a real local HTTP server and compare them with a manifest."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any

import pytest

from tools.fetch_real_corpora import MANIFEST, main

ROOT = Path(__file__).resolve().parents[2]
RECORD = bytes(range(256)) * 49_152  # 12 MiB: twelve blocks of the fetcher


@dataclass
class Source:
    """Files of the server, how it treats a range, and what it was asked."""

    address: str = ""
    files: dict[str, bytes] = field(default_factory=dict)
    ranges: bool = True
    cut_at: int | None = None
    asked: list[tuple[str, str | None]] = field(default_factory=list)


@pytest.fixture
def source() -> Iterator[Source]:
    """Serve ``files`` on a free port of this machine."""
    state = Source()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            wanted = self.headers.get("Range")
            state.asked.append((self.path, wanted))
            body = state.files.get(self.path.lstrip("/"))
            if body is None:
                self.send_error(404)
                return
            begin = 0
            if wanted and state.ranges:
                begin = int(wanted.removeprefix("bytes=").rstrip("-"))
            self.send_response(206 if begin else 200)
            self.send_header("Content-Length", str(len(body) - begin))
            self.end_headers()
            with contextlib.suppress(ConnectionError):
                self.wfile.write(body[begin : state.cut_at])

        def log_message(self, format: str, *args: Any) -> None:
            """Keep the request log out of the test output."""

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    state.address = f"http://127.0.0.1:{server.server_port}/"
    thread = Thread(target=server.serve_forever)
    thread.start()
    yield state
    server.shutdown()
    thread.join()
    server.server_close()


@dataclass
class Desk:
    """A manifest and a data folder of their own."""

    root: Path
    source: Source

    def declare(self, *, unpack: bool = False, **files: bytes) -> None:
        """Serve the files and name them in the manifest as corpus ``records``."""
        self.source.files = files
        self.write(
            {
                "name": "records",
                "folder": "folder",
                "base_url": self.source.address,
                "unpack": unpack,
                "files": [
                    {
                        "name": name,
                        "bytes": len(body),
                        "sha256": hashlib.sha256(body).hexdigest(),
                    }
                    for name, body in files.items()
                ],
            }
        )

    def write(self, *corpora: dict[str, Any]) -> None:
        """Write a manifest with the given corpora."""
        (self.root / "manifest.json").write_text(json.dumps({"corpora": corpora}))

    def run(self, *arguments: str) -> int:
        """Run the public command on this manifest and folder."""
        options = ["--manifest", str(self.root / "manifest.json")]
        return main([*options, "--data-root", str(self.root / "data"), *arguments])

    def file(self, name: str) -> Path:
        """Return the place of a file in the data folder."""
        return self.root / "data" / "folder" / name


@pytest.fixture
def desk(tmp_path: Path, source: Source) -> Desk:
    """Return an empty data folder beside a manifest for the local server."""
    return Desk(tmp_path, source)


def test_a_corpus_is_fetched_once_and_then_verified(
    desk: Desk, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every file arrives under its own name; a second run asks for nothing."""
    desk.declare(a=RECORD, b=b"short")
    assert desk.run("verify") == 1
    assert "0 of 2 verified\n  a: missing\n  b: missing\n" in capsys.readouterr().out
    assert desk.run("records") == 0
    assert "a: 12,582,912 bytes" in capsys.readouterr().out
    assert desk.file("a").read_bytes() == RECORD
    assert sorted(p.name for p in desk.file("a").parent.iterdir()) == ["a", "b"]
    asked = len(desk.source.asked)
    assert desk.run("all") == 0
    assert "a: already here" in capsys.readouterr().out
    assert desk.run("verify", "records") == 0
    assert "2 of 2 verified" in capsys.readouterr().out
    assert len(desk.source.asked) == asked == 2


@pytest.mark.parametrize("ranges", [True, False])
def test_an_interrupted_file_is_continued_or_begun_again(
    desk: Desk, capsys: pytest.CaptureFixture[str], ranges: bool
) -> None:
    """A source that ignores the range must not have its file appended."""
    desk.declare(a=RECORD)
    desk.source.cut_at = 1_500_000
    assert desk.run("records") == 1
    assert "run again" in capsys.readouterr().out
    assert not desk.file("a").exists()
    assert desk.file("a.part").stat().st_size == 1_500_000
    desk.source.cut_at, desk.source.ranges = None, ranges
    assert desk.run("records") == 0
    assert desk.source.asked[-1] == ("/a", "bytes=1500000-")
    assert desk.file("a").read_bytes() == RECORD
    assert not desk.file("a.part").exists()


@pytest.mark.parametrize("sent", [b"other", b"right and more"])
def test_another_file_from_the_source_is_refused(
    desk: Desk, capsys: pytest.CaptureFixture[str], sent: bytes
) -> None:
    """Neither other bytes of the same size nor a longer file is kept."""
    desk.declare(a=b"right")
    desk.source.files["a"] = sent
    assert desk.run("records") == 1
    assert "another file than the manifest names" in capsys.readouterr().out
    assert list(desk.file("a").parent.iterdir()) == []


def test_a_part_as_long_as_the_file_is_begun_again(desk: Desk) -> None:
    """There is nothing left to ask for, and the part was never accepted."""
    desk.declare(a=b"right")
    desk.file("a").parent.mkdir(parents=True)
    desk.file("a.part").write_bytes(b"wrong")
    assert desk.run("records") == 0
    assert desk.source.asked == [("/a", None)]
    assert desk.file("a").read_bytes() == b"right"


@pytest.mark.parametrize("present", [b"wrong", b"of another size"])
def test_a_different_file_in_the_folder_is_kept_and_named(
    desk: Desk, capsys: pytest.CaptureFixture[str], present: bytes
) -> None:
    """The fetcher does not decide about a file that it did not write."""
    desk.declare(a=b"right")
    desk.file("a").parent.mkdir(parents=True)
    desk.file("a").write_bytes(present)
    assert desk.run("records") == 1
    assert "move it away first" in capsys.readouterr().out
    assert desk.run("verify") == 1
    assert "a: differs" in capsys.readouterr().out
    assert desk.file("a").read_bytes() == present
    assert desk.source.asked == []


def test_a_source_without_the_file_fails_the_run(
    desk: Desk, capsys: pytest.CaptureFixture[str]
) -> None:
    """The other files of the corpus arrive all the same."""
    desk.declare(a=b"right", b=b"there")
    del desk.source.files["a"]
    assert desk.run("records") == 1
    assert "a: FAILED: HTTP Error 404" in capsys.readouterr().out
    assert desk.file("b").read_bytes() == b"there"


def test_a_dry_run_names_what_is_missing_and_writes_nothing(
    desk: Desk, capsys: pytest.CaptureFixture[str]
) -> None:
    """A file that is there already is not named."""
    desk.declare(a=b"right", b=b"there")
    assert desk.run("--dry-run", "records") == 0
    expected = f"  would fetch {desk.source.address}a (5 bytes)\n"
    assert expected in capsys.readouterr().out
    assert not (desk.root / "data").exists()
    assert desk.run("records") == 0
    capsys.readouterr()
    assert desk.run("--dry-run", "records") == 0
    assert capsys.readouterr().out == "records\n"


def _archive(path: Path) -> bytes:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("inner/trans.csv", "1,2\n")
    return path.read_bytes()


needs_unzip = pytest.mark.skipif(
    shutil.which("unzip") is None, reason="the program unzip is not installed"
)


@needs_unzip
def test_an_archive_is_unpacked_once(
    desk: Desk, capsys: pytest.CaptureFixture[str]
) -> None:
    """The marker follows the complete content, so a broken run is repeated."""
    desk.declare(unpack=True, **{"set.zip": _archive(desk.root / "made.zip")})
    assert desk.run("records") == 0
    assert desk.file("inner/trans.csv").read_text() == "1,2\n"
    assert desk.run("verify") == 0
    desk.file(".extracted").unlink()
    capsys.readouterr()
    assert desk.run("verify") == 1
    expected = "records\n  1 of 2 verified\n  its content: not unpacked\n"
    assert capsys.readouterr().out == expected
    assert desk.run("records") == 0
    capsys.readouterr()
    assert desk.run("records") == 0
    assert "unpacking" not in capsys.readouterr().out


@needs_unzip
def test_a_file_that_is_no_archive_fails_the_run(
    desk: Desk, capsys: pytest.CaptureFixture[str]
) -> None:
    """The digest is right, the content is not an archive."""
    desk.declare(unpack=True, **{"set.zip": b"not an archive"})
    assert desk.run("records") == 1
    assert "unzip could not read the archive" in capsys.readouterr().out
    assert not desk.file(".extracted").exists()


def test_a_machine_without_unzip_is_told_so(
    desk: Desk, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The search path of the process is empty; the archive stays."""
    desk.declare(unpack=True, **{"set.zip": _archive(desk.root / "made.zip")})
    monkeypatch.setenv("PATH", os.fspath(desk.root / "nothing"))
    assert desk.run("records") == 1
    assert "needs the program unzip" in capsys.readouterr().out
    assert desk.file("set.zip").is_file()


FILE = {"name": "a", "bytes": 5, "sha256": "0" * 64}
ENTRY = {
    "name": "records",
    "folder": "folder",
    "base_url": "https://example.org/",
    "files": [FILE],
}


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"base_url": "http://example.org/"}, "must be an https address"),
        ({"base_url": "file:///etc/"}, "must be an https address"),
        ({"folder": "../elsewhere"}, "not a plain file name"),
        ({"files": [FILE | {"name": "a/b"}]}, "not a plain file name"),
        ({"files": [FILE | {"bytes": 0}]}, "no valid size and SHA-256"),
        ({"files": [FILE | {"sha256": "0"}]}, "no valid size and SHA-256"),
        ({"files": [{"name": "a"}]}, "KeyError"),
    ],
)
def test_a_manifest_that_proves_nothing_is_refused(
    desk: Desk,
    capsys: pytest.CaptureFixture[str],
    change: dict[str, Any],
    reason: str,
) -> None:
    """Without TLS, plain names, sizes and digests nothing is fetched."""
    desk.write(ENTRY | change)
    with pytest.raises(SystemExit) as stopped:
        desk.run("records")
    assert stopped.value.code == 2
    assert reason in capsys.readouterr().err


def test_only_the_named_corpora_are_touched(
    desk: Desk, capsys: pytest.CaptureFixture[str]
) -> None:
    """``all`` and a lone ``verify`` mean every corpus of the manifest."""
    desk.write(ENTRY, ENTRY | {"name": "others", "folder": "elsewhere"})
    assert desk.run("--dry-run", "others") == 0
    assert capsys.readouterr().out.startswith("others\n")
    for command in ("all", "verify"):
        desk.run("--dry-run", command)
        printed = capsys.readouterr().out.splitlines()
        assert [w for w in printed if w[0] != " "] == ["records", "others"]


def test_an_unknown_corpus_is_refused(
    desk: Desk, capsys: pytest.CaptureFixture[str]
) -> None:
    """The message names the corpora that the manifest holds."""
    desk.write(ENTRY)
    with pytest.raises(SystemExit) as stopped:
        desk.run("records", "unheard-of")
    assert stopped.value.code == 2
    assert "unknown: ['unheard-of']; known: ['records']" in capsys.readouterr().err


def test_the_manifest_names_released_sources_and_the_evidence_they_feed(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """The documented commands are the corpora; no source is a moving branch."""
    corpora = json.loads(MANIFEST.read_text("utf-8"))["corpora"]
    names = [corpus["name"] for corpus in corpora]
    page = (ROOT / "docs/getting-started/installation.md").read_text("utf-8")
    documented = re.findall(r"fetch_real_corpora\.py ([^#\n`]+)", page)
    assert {w for line in documented for w in line.split()} == {*names, "verify"}
    assert main(["--dry-run", "--data-root", str(tmp_path), "all"]) == 0
    assert capsys.readouterr().out.count("would fetch https://") == 53
    for corpus in corpora:
        assert (ROOT / "examples/real_data" / corpus["folder"]).is_dir()
        assert corpus["source"].startswith("https://")
        assert corpus["licence"]
        assert re.search(
            r"/[0-9a-f]{40}/|/\d+\.\d+\.\d+/|/records/\d+/", corpus["base_url"]
        )
