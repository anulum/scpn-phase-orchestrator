# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Python benchmark runner summary

"""Run nine benchmark scripts of ``benchmarks/`` and print a compact summary
of their output and wall-clock time.

This is a convenience wrapper; the primary benchmark surface is the
criterion bench family in ``spo-kernel/crates/spo-engine/benches/``
which is run via ``cargo bench``. The Python scripts here are smaller
scaling probes that complement the Rust microbenchmarks.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: Title and script below ``benchmarks/``, in the order of the summary.
BENCHMARKS = (
    ("UPDE (Dense, N=1000)", "scaling_benchmark.py"),
    ("Sparse UPDE (N=1000, d=0.01)", "sparse_benchmark.py"),
    ("Stuart-Landau (N=1000)", "sl_benchmark.py"),
    ("Simplicial (N=1000)", "simplicial_benchmark.py"),
    ("Hypergraph (N=1000)", "hypergraph_benchmark.py"),
    ("Inertial (N=1000)", "inertial_benchmark.py"),
    ("Delayed (N=1000, tau=10)", "delayed_benchmark.py"),
    ("Swarmalator (N=500)", "swarmalator_benchmark.py"),
    ("Recurrence (T=2000, d=10)", "recurrence_benchmark.py"),
)


def run_benchmark(script: Path, env: dict[str, str]) -> tuple[str, bool, float]:
    """Run one script with this interpreter, from the repository root.

    Parameters
    ----------
    script : Path
        The benchmark script.
    env : dict[str, str]
        Environment of the new process.

    Returns
    -------
    tuple[str, bool, float]
        The output, or the error with its exit code; whether the script
        succeeded; and the seconds that it took.
    """
    start = time.perf_counter()
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    elapsed = time.perf_counter() - start
    if result.returncode != 0:
        error = f"Error (exit {result.returncode}): {result.stderr.strip()}"
        return error, False, elapsed
    return result.stdout.strip(), True, elapsed


def main() -> int:
    """Run every benchmark and print its output and time.

    Returns
    -------
    int
        0 when every script succeeded, otherwise 1. A failure does not stop
        the scripts after it.
    """
    print("SCPN Phase Orchestrator — Optimisation Summary")
    print("=" * 50)

    inherited = os.environ.get("PYTHONPATH")
    path = [str(ROOT / "src"), *([inherited] if inherited else [])]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(path)}

    exit_code = 0
    for name, script in BENCHMARKS:
        print(f"Running {name}...", flush=True)
        output, succeeded, elapsed = run_benchmark(ROOT / "benchmarks" / script, env)
        print(output)
        print(f"({elapsed:.1f} s)")
        if not succeeded:
            exit_code = 1
        print("-" * 30, flush=True)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
