# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Rust kernel CI lane tests

"""Hold the CI lanes of the Rust kernel to the kernel that is shipped.

A lane that skips a crate, checks another feature set than the wheels have, or
runs another version of its tool than the one named, passes without a proof.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / "spo-kernel"
WORKFLOW = ".github/workflows/ci-security-assurance.yml"


def _toml(path: Path) -> dict[str, Any]:
    """Return a TOML file as a mapping."""
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _job(name: str) -> dict[str, Any]:
    """Return one job of the security workflow; it must be able to fail."""
    text = (ROOT / WORKFLOW).read_text(encoding="utf-8")
    job: dict[str, Any] = yaml.safe_load(text)["jobs"][name]
    assert job["defaults"] == {"run": {"working-directory": "spo-kernel"}}
    for unit in (job, *job["steps"]):
        assert not {"if", "continue-on-error"} & set(unit)
    return job


def _commands(name: str) -> list[str]:
    """Return the command lines of a job, without their indentation."""
    scripts = [step["run"] for step in _job(name)["steps"] if "run" in step]
    return [line.strip() for script in scripts for line in script.splitlines()]


def _pinned_tool(job: str, tool: str) -> str:
    """Return the one version of ``tool`` that the job caches and installs."""
    text = yaml.safe_dump(_job(job), width=10_000)
    versions = set(re.findall(rf"install {tool} --version (\S+) --locked", text))
    assert len(versions) == 1
    version: str = versions.pop()
    assert re.fullmatch(r"\d+\.\d+\.\d+", version)
    assert f"{tool.removeprefix('cargo-')}-{version}-" in text
    return version


def test_the_feature_lane_checks_every_crate_and_the_form_of_the_wheels() -> None:
    """No crate is left out, and the last check adds what maturin adds."""
    lines = _commands("rust-msrv")
    stable_abi = "cargo check -p spo-ffi --features "
    assert "cargo hack check --workspace --feature-powerset" in lines
    assert lines[-1].startswith(stable_abi)
    bindings = KERNEL / "crates/spo-ffi"
    own = _toml(bindings / "Cargo.toml")["features"]
    by_default = {name for feature in own["default"] for name in own[feature]}
    shipped = set(_toml(bindings / "pyproject.toml")["tool"]["maturin"]["features"])
    assert shipped == by_default | {lines[-1].removeprefix(stable_abi)}


def test_the_feature_lane_installs_the_version_that_the_guide_names() -> None:
    """The guide tells a contributor to run the tool that CI runs."""
    version = _pinned_tool("rust-msrv", "cargo-hack")
    guide = (ROOT / "docs/guide/rust_ffi.md").read_text(encoding="utf-8")
    assert f"cargo install cargo-hack --version {version} --locked\n" in guide


def test_the_careful_lane_runs_every_test_of_the_engine_crates() -> None:
    """Only the bindings are left out: their tests need a Python to link with."""
    lines = _commands("rust-careful")
    assert lines[-1] == "cargo careful test --workspace --exclude spo-ffi --lib --tests"


def test_the_careful_lane_names_its_nightly_and_its_cache_after_the_tools() -> None:
    """A cached binary of another version, or for another nightly, is never used."""
    version = _pinned_tool("rust-careful", "cargo-careful")
    settings = [
        step["with"] for step in _job("rust-careful")["steps"] if "with" in step
    ]
    (nightly,) = [found["toolchain"] for found in settings if "toolchain" in found]
    (cache,) = [found for found in settings if "key" in found]
    assert re.fullmatch(r"nightly-\d{4}-\d{2}-\d{2}", nightly)
    prefix = f"cargo-careful-{version}-{nightly}-"
    assert cache["restore-keys"].split() == [prefix]
    assert cache["key"].startswith(prefix)
    assert "~/.cargo/bin/cargo-careful" in cache["path"].splitlines()
    assert {"toolchain": nightly, "components": "rust-src"} in settings


def test_the_interface_lane_compares_every_crate_with_the_last_release() -> None:
    """The program leaves out unpublished crates without a word unless named."""
    text = " ".join(_commands("rust-semver")).replace(" \\ ", " ")
    crates = {path.parent.name for path in (KERNEL / "crates").glob("*/Cargo.toml")}
    assert re.findall(r" -p (spo-\S+)", text) == sorted(crates - {"spo-ffi"})
    assert '--baseline-rev "$release" --release-type minor' in text
    assert text.endswith('--rust target/semver.txt --status "$status"')
    checkout = [step for step in _job("rust-semver")["steps"] if "uses" in step][1]
    assert checkout["with"]["fetch-depth"] == 0


def test_the_interface_lane_names_its_tool_and_its_toolchain() -> None:
    """The program reads the documentation format of certain toolchains only."""
    _pinned_tool("rust-semver", "cargo-semver-checks")
    settings = [step.get("with", {}) for step in _job("rust-semver")["steps"]]
    (toolchain,) = [found["toolchain"] for found in settings if "toolchain" in found]
    assert re.fullmatch(r"\d+\.\d+\.\d+", toolchain)
