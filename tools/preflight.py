#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Local CI preflight

"""Local mirror of the CI gate chain.

Runs the lint/type/test/security gates in CI order with fail-fast
semantics. ``--coverage`` appends the line-coverage lane (pytest with
``--cov`` plus the coverage guard); ``--branch-coverage`` appends the
perf-isolated branch lane (performance tests deselected, ``--cov-branch``,
gated by ``tools/coverage_guard_branch_thresholds.json``); ``--no-tests``
skips the plain pytest gate.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TypeAlias

#: Name, command and working directory of one gate.
Gate: TypeAlias = tuple[str, list[str], Path]

ROOT = Path(__file__).resolve().parent.parent
_PY = sys.executable
_SRC = "src/scpn_phase_orchestrator/"
_KERNEL = "spo-kernel"
PYTEST_HEAVY_IGNORES = [
    "--ignore=tests/test_kuramoto_layer.py",
    "--ignore=tests/test_stuart_landau_nn.py",
    "--ignore=tests/test_bold.py",
    "--ignore=tests/test_reservoir.py",
    "--ignore=tests/test_ude_kuramoto.py",
    "--ignore=tests/test_inverse.py",
    "--ignore=tests/test_oim.py",
    "--ignore=tests/test_quantum_bridge_live.py",
    "--ignore=tests/test_geometry_walk.py",
    "--ignore-glob=tests/test_nn_physics_validation*.py",
]

PYTHON_GATES: list[Gate] = [
    (
        "pre-commit",
        ["pre-commit", "run", "--all-files"],
        ROOT,
    ),
    (
        "tracked-ignored",
        [_PY, "tools/check_tracked_ignored.py"],
        ROOT,
    ),
    (
        "ndarray-hygiene",
        [_PY, "tools/check_ndarray_type_hygiene.py"],
        ROOT,
    ),
    ("ruff check", [_PY, "-m", "ruff", "check", "src/", "tests/"], ROOT),
    (
        "ruff format",
        [_PY, "-m", "ruff", "format", "--check", "src/", "tests/"],
        ROOT,
    ),
    ("version-sync", [_PY, "tools/check_version_sync.py"], ROOT),
    ("kernel-version", [_PY, "tools/check_kernel_version.py"], ROOT),
    ("api-compatibility", [_PY, "tools/check_api_compatibility.py"], ROOT),
    (
        "mypy",
        [_PY, "-m", "mypy", _SRC],
        ROOT,
    ),
    (
        "product-boundaries",
        [_PY, "tools/check_product_boundaries.py"],
        ROOT,
    ),
    (
        "module-linkage",
        [_PY, "tools/check_test_module_linkage.py"],
        ROOT,
    ),
    (
        "ci-workflow-modularity",
        [_PY, "tools/audit_ci_workflow_modularity.py"],
        ROOT,
    ),
    (
        "pytest",
        [
            _PY,
            "-m",
            "pytest",
            "tests/",
            "-x",
            "--tb=short",
            "-q",
            *PYTEST_HEAVY_IGNORES,
        ],
        ROOT,
    ),
    (
        "bandit",
        [_PY, "-m", "bandit", "-r", "src/", "-c", "pyproject.toml", "--quiet"],
        ROOT,
    ),
]

RUST_GATES: list[Gate] = [
    ("cargo fmt", ["cargo", "fmt", "--check"], ROOT / _KERNEL),
    (
        "cargo clippy",
        [
            "cargo",
            "clippy",
            "--workspace",
            "--exclude",
            "spo-ffi",
            "--",
            "-D",
            "warnings",
        ],
        ROOT / _KERNEL,
    ),
    (
        "cargo test",
        ["cargo", "test", "--workspace", "--exclude", "spo-ffi"],
        ROOT / _KERNEL,
    ),
]

COVERAGE_GATE: Gate = (
    "coverage (pytest)",
    [
        _PY,
        "-m",
        "pytest",
        "tests/",
        "-x",
        "--tb=short",
        "-q",
        "--cov=scpn_phase_orchestrator",
        "--cov-report=xml:coverage-python.xml",
        *PYTEST_HEAVY_IGNORES,
    ],
    ROOT,
)
COVERAGE_CHECK: Gate = (
    "coverage (guard)",
    [_PY, "tools/coverage_guard.py", "--coverage-xml", "coverage-python.xml"],
    ROOT,
)

# Branch instrumentation flips host-sensitive wall-clock performance tests,
# so the branch lane deselects them instead of enabling branch coverage in
# the default lanes (mirrors the CI branch-coverage job).
BRANCH_COVERAGE_GATE: Gate = (
    "branch coverage (pytest)",
    [
        _PY,
        "-m",
        "pytest",
        "tests/",
        "-x",
        "--tb=short",
        "-q",
        "-m",
        "not slow and not performance and not native_runtime",
        "-k",
        "not performance",
        "--cov=scpn_phase_orchestrator",
        "--cov-branch",
        "--cov-report=xml:coverage-branch.xml",
        *PYTEST_HEAVY_IGNORES,
    ],
    ROOT,
)
BRANCH_COVERAGE_CHECK: Gate = (
    "branch coverage (guard)",
    [
        _PY,
        "tools/coverage_guard.py",
        "--coverage-xml",
        "coverage-branch.xml",
        "--thresholds",
        "tools/coverage_guard_branch_thresholds.json",
    ],
    ROOT,
)


def run_gate(name: str, cmd: list[str], cwd: Path) -> bool:
    """Run one gate command and print PASS or FAIL with its time.

    Parameters
    ----------
    name : str
        Name of the gate in the output.
    cmd : list[str]
        The command and its arguments.
    cwd : Path
        Working directory of the command.

    Returns
    -------
    bool
        Whether the command exited with 0. The last ten lines of both
        streams of a failed command are printed, or why it did not start.
    """
    env = os.environ.copy()
    if "pytest" in cmd:
        src_path = str((ROOT / "src").resolve())
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            f"{src_path}{os.pathsep}{existing}" if existing else src_path
        )

    t0 = time.monotonic()
    try:
        result = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
    except OSError as error:
        print(f"  FAIL  {name} (did not start)")
        print(f"        {cmd[0]}: {error.strerror}")
        return False
    elapsed = time.monotonic() - t0
    if result.returncode == 0:
        print(f"  PASS  {name} ({elapsed:.1f}s)")
        return True
    print(f"  FAIL  {name} ({elapsed:.1f}s)")
    if result.stdout.strip():
        for line in result.stdout.strip().splitlines()[-10:]:
            print(f"        {line}")
    if result.stderr.strip():
        for line in result.stderr.strip().splitlines()[-10:]:
            print(f"        {line}")
    return False


def select_gates(
    *,
    tests: bool = True,
    rust: bool = True,
    coverage: bool = False,
    branch_coverage: bool = False,
) -> list[Gate]:
    """Return the gates of one run in their order.

    Parameters
    ----------
    tests : bool, optional
        Include the plain pytest gate.
    rust : bool, optional
        Include the Cargo gates.
    coverage : bool, optional
        End with the line-coverage run and its guard.
    branch_coverage : bool, optional
        End with the branch-coverage run and its guard.

    Returns
    -------
    list[Gate]
        Name, command and working directory of every gate.
    """
    gates = [gate for gate in PYTHON_GATES if tests or gate[0] != "pytest"]
    if rust:
        gates += RUST_GATES
    if coverage:
        gates += [COVERAGE_GATE, COVERAGE_CHECK]
    if branch_coverage:
        gates += [BRANCH_COVERAGE_GATE, BRANCH_COVERAGE_CHECK]
    return gates


def run_gates(gates: Sequence[Gate]) -> int:
    """Run the gates in order until one fails, and print the verdict.

    Parameters
    ----------
    gates : Sequence[Gate]
        The gates, for example from :func:`select_gates`.

    Returns
    -------
    int
        0 when every gate passed, 1 when one failed.
    """
    print(f"preflight: {len(gates)} gates")
    print()
    start = time.monotonic()
    failed = next((gate[0] for gate in gates if not run_gate(*gate)), None)
    elapsed = time.monotonic() - start
    print()
    if failed is not None:
        print(f"BLOCKED: {failed} ({elapsed:.1f}s)")
        return 1
    print(f"ALL CLEAR: ready to push ({elapsed:.1f}s)")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the gates that the options select.

    Parameters
    ----------
    argv : Sequence[str] | None, optional
        The options; those of the process by default.

    Returns
    -------
    int
        The exit code of :func:`run_gates`.
    """
    parser = argparse.ArgumentParser(
        prog="preflight.py", description="Run the CI gates locally.", allow_abbrev=False
    )
    parser.add_argument("--no-tests", action="store_true", help="omit the pytest gate")
    parser.add_argument("--coverage", action="store_true", help="add line coverage")
    parser.add_argument(
        "--branch-coverage", action="store_true", help="add branch coverage"
    )
    options = parser.parse_args(argv)
    rust = shutil.which("cargo") is not None
    if not rust:
        print("preflight: no cargo, the Rust gates are left out")
    return run_gates(
        select_gates(
            tests=not options.no_tests,
            rust=rust,
            coverage=options.coverage,
            branch_coverage=options.branch_coverage,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
