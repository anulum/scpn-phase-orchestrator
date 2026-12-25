# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Tests for Rust supervisor backend readiness

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scpn_phase_orchestrator.supervisor.rust_backend import (
    SUPERVISOR_RUST_SYMBOLS,
    audit_rust_supervisor_backend,
)
from tests.defective_native import (
    Call,
    checkout_with_own_native_files,
    outcomes,
    write_kernel,
)
from tests.kernel_absent import run_without_rust_kernel

SMOKE = ["nominal", "critical", "critical", 1, 0.8, 0.2]
SYMBOLS = list(SUPERVISOR_RUST_SYMBOLS)
KERNEL = """
import math
import os

class PyRegimeManager:
    def __init__(self, cooldown_steps):
        pass

    def evaluate(self, coherence, violations):
        if os.environ["ANSWER"] == "regime":
            return "unknown"
        return "critical" if min(coherence) < 0.3 else "nominal"

    def force_transition(self, regime):
        return regime

class PyBoundaryObserver:
    def observe(self, definitions, values):
        wrong = {"boundaries": [], "violations": {"hard_violations": "R_floor"}}
        return wrong.get(os.environ["ANSWER"], {"hard_violations": [definitions]})

class PyCoherenceMonitor:
    def __init__(self, good, bad):
        pass

    def compute_r_good(self, coherence):
        return math.inf if os.environ["ANSWER"] == "coherence" else coherence[0]

    def compute_r_bad(self, coherence):
        if os.environ["ANSWER"] == "memory":
            raise MemoryError("no memory")
        return coherence[1]

class PyActiveInferenceAgent: pass
class PyActionProjector: pass
class PySupervisorPolicy: pass
class PyPetriNet: pass
class PyRuleEngine: pass
"""
PROBE = "supervisor.rust_backend:audit_rust_supervisor_backend"


def test_a_kernel_that_answers_wrongly_is_not_available(tmp_path: Path) -> None:
    root = checkout_with_own_native_files(tmp_path)
    write_kernel(root, KERNEL)
    failures = {
        "regime": "unexpected regime for nominal_regime: 'unknown'",
        "boundaries": "boundary_record must be a mapping",
        "violations": "hard_violations must be a sequence",
        "coherence": "r_good must be finite",
        "memory": "no memory",
    }
    right, *seen = outcomes(root, [Call(a, PROBE, []) for a in ("right", *failures)])
    passed = "spo-supervisor FFI symbols and deterministic smoke checks passed"
    assert right == [True, SYMBOLS, [], passed, SMOKE]
    assert seen == [
        [False, SYMBOLS, [], f"supervisor FFI smoke failed: {failure}", []]
        for failure in failures.values()
    ]


def test_an_older_kernel_lacks_the_named_classes(tmp_path: Path) -> None:
    root = checkout_with_own_native_files(tmp_path)
    write_kernel(root, KERNEL + "del PyCoherenceMonitor, PyRuleEngine\n")
    missing = ["PyCoherenceMonitor", "PyRuleEngine"]
    detail = "missing supervisor FFI symbols: PyCoherenceMonitor, PyRuleEngine"
    assert outcomes(root, [Call("right", PROBE, [])]) == [
        [False, SYMBOLS, missing, detail, []]
    ]


def test_the_record_without_the_kernel(tmp_path: Path) -> None:
    observed = run_without_rust_kernel(
        tmp_path,
        """
import json
from scpn_phase_orchestrator.supervisor.rust_backend import (
    audit_rust_supervisor_backend,
)
print(json.dumps(audit_rust_supervisor_backend().to_audit_record()))
""",
    )
    assert observed == {
        "backend": "rust-supervisor",
        "status": "warn",
        "available": False,
        "symbols": SYMBOLS,
        "missing_symbols": SYMBOLS,
        "detail": "spo_kernel not importable: ModuleNotFoundError",
        "smoke": {},
    }


def test_a_given_module_is_probed_itself() -> None:
    status = audit_rust_supervisor_backend(np)
    assert status.available is False
    assert status.missing_symbols == SUPERVISOR_RUST_SYMBOLS


def test_the_installed_kernel_is_available() -> None:
    pytest.importorskip("spo_kernel", reason="the Rust kernel is not installed")
    record = audit_rust_supervisor_backend().to_audit_record()
    assert record["status"] == "ok"
    smoke = record["smoke"]
    assert isinstance(smoke, dict)
    assert list(smoke.values()) == SMOKE
