# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Studio hardware evidence file tests

"""Studio calls hardware evidence verified only after it has read the files.

It accepted any path beside any well-formed digest, so evidence about files that
did not exist came out as ``verified`` and ``review_ready``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

import pytest

from scpn_phase_orchestrator.studio.ui_helpers import (
    StudioKnobState,
    StudioReplayResult,
    build_verified_hardware_target_package,
    run_binding_spec_replay,
)
from tests.studio_hardware_evidence import ARTIFACT, REPORT, write_hardware_evidence

ROOT = Path(__file__).resolve().parents[1]
MINIMAL_SPEC = ROOT / "domainpacks" / "minimal_domain" / "binding_spec.yaml"


@pytest.fixture(scope="module")
def replay() -> StudioReplayResult:
    """Return the completed replay of a valid binding."""
    return run_binding_spec_replay(MINIMAL_SPEC, steps=3, knobs=StudioKnobState(K=1.0))


def test_the_stated_files_are_read(replay: StudioReplayResult, tmp_path: Path) -> None:
    """Both files are there with their digests, whatever its letter case."""
    evidence = write_hardware_evidence(tmp_path)
    evidence["generated_artifact_sha256"] = str(
        evidence["generated_artifact_sha256"]
    ).upper()

    package = build_verified_hardware_target_package(
        replay, evidence=evidence, evidence_root=str(tmp_path)
    )

    assert package["evidence_status"] == "verified"
    assert package["overall_status"] == "review_ready"


@pytest.mark.parametrize(
    ("path_field", "digest_field", "name"),
    [
        ("generated_artifact_path", "generated_artifact_sha256", ARTIFACT),
        ("simulator_parity_report", "simulator_parity_sha256", REPORT),
    ],
)
def test_a_changed_file_blocks_the_package_without_describing_it(
    replay: StudioReplayResult,
    tmp_path: Path,
    path_field: str,
    digest_field: str,
    name: str,
) -> None:
    """The answer names the field, not the digest that the file really has."""
    evidence = write_hardware_evidence(tmp_path)
    (tmp_path / name).write_bytes(b"changed after the review\n")

    package = build_verified_hardware_target_package(
        replay, evidence=evidence, evidence_root=tmp_path
    )

    assert package["evidence_status"] == "blocked"
    assert package["overall_status"] == "evidence_required"
    assert package["commands"] == []
    assert package["invalid_evidence"] == [
        f"{path_field} does not match {digest_field}"
    ]
    actual = sha256((tmp_path / name).read_bytes()).hexdigest()
    assert actual not in json.dumps(package)


def _missing(root: Path) -> str:
    """Name a file that does not exist."""
    return "build/none.v"


def _folder(root: Path) -> str:
    """Name a folder."""
    return "build"


def _above(root: Path) -> str:
    """Name an existing file beside the evidence folder."""
    (root.parent / "outside.v").write_bytes(b"module outside; endmodule\n")
    return "../outside.v"


def _absolute(root: Path) -> str:
    """Name the same file by its absolute path."""
    _above(root)
    return str(root.parent / "outside.v")


def _link(root: Path) -> str:
    """Name a link in the evidence folder that leads out of it."""
    _above(root)
    (root / "link.v").symlink_to(root.parent / "outside.v")
    return "link.v"


def _nul(root: Path) -> str:
    """Name a file with a character that no file system takes."""
    return "build/a\x00b.v"


@pytest.mark.parametrize("name_of", [_missing, _folder, _above, _absolute, _link, _nul])
def test_only_a_file_in_the_evidence_folder_counts(
    replay: StudioReplayResult, tmp_path: Path, name_of: Callable[[Path], str]
) -> None:
    """Even the right digest does not admit a file that lies elsewhere."""
    root = tmp_path / "evidence"
    evidence = write_hardware_evidence(root)
    evidence["generated_artifact_path"] = name_of(root)
    evidence["generated_artifact_sha256"] = sha256(
        b"module outside; endmodule\n"
    ).hexdigest()

    package = build_verified_hardware_target_package(
        replay, evidence=evidence, evidence_root=root
    )

    assert package["evidence_status"] == "blocked"
    assert package["invalid_evidence"] == [
        "generated_artifact_path names no readable file in the evidence folder"
    ]
