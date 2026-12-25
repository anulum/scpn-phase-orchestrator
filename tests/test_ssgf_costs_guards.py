# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — SSGF cost input and Rust-output validation guards

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scpn_phase_orchestrator.ssgf.costs import compute_ssgf_costs
from tests.defective_native import (
    Call,
    checkout_with_own_native_files,
    outcomes,
    write_kernel,
)
from tests.kernel_absent import run_without_rust_kernel

_W = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
_PHASES = np.array([0.1, 0.2], dtype=np.float64)
_WEIGHTS = (1.0, 0.5, 0.1, 0.1)


class TestComputeSsgfCostsGuards:
    def test_valid_round_trips(self) -> None:
        costs = compute_ssgf_costs(_W, _PHASES, _WEIGHTS)
        assert 0.0 <= costs.c1_sync <= 1.0

    @pytest.mark.parametrize(
        ("W", "phases", "weights", "match"),
        [
            (_W, _PHASES, (1.0,), "tuple of four"),
            (_W, _PHASES, (-1.0, 0.5, 0.1, 0.1), "finite non-negative"),
            (_W, np.array([True, False]), _WEIGHTS, "must not contain boolean"),
            (_W, np.array([0.1 + 1j, 0.2]), _WEIGHTS, "phases must be real-valued"),
            (_W, np.zeros((2, 2)), _WEIGHTS, "phases must be a one-dimensional"),
            (_W, np.array([]), _WEIGHTS, "at least one oscillator"),
            (_W, np.array([0.1, np.inf]), _WEIGHTS, "phases must contain only finite"),
            (
                np.array([[True, False], [False, True]]),
                _PHASES,
                _WEIGHTS,
                "W must not contain boolean",
            ),
            (np.zeros((2, 3)), _PHASES, _WEIGHTS, "W must be a square matrix"),
            (
                np.array([[0.0, np.inf], [np.inf, 0.0]]),
                _PHASES,
                _WEIGHTS,
                "W must contain only finite",
            ),
            (_W, np.array([0.1, 0.2, 0.3]), _WEIGHTS, "phases length must match"),
        ],
    )
    def test_rejects_corrupt_input(
        self, W: Any, phases: Any, weights: Any, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            compute_ssgf_costs(W, phases, weights)


KERNEL = """
import os

def compute_ssgf_costs_rust(*state):
    if os.environ["ANSWER"] == "text":
        return ("0.5", -0.3, 0.1, 0.0, 0.36)
    return tuple(float(number) for number in os.environ["ANSWER"].split())
"""
WRONG_COSTS = {
    "0.5 -0.3 0.1": "must contain five cost terms",
    "text": "synchronisation deficit must be a finite non-boolean real",
    "nan -0.3 0.1 0 0": "synchronisation deficit must be finite",
    "1.5 -0.3 0.1 0 0": "synchronisation deficit must stay in [0, 1]",
    "-0.5 -0.3 0.1 0 0": "synchronisation deficit must stay in [0, 1]",
    "0.5 0.3 0.1 0 0": "spectral cost must be non-positive",
    "0.5 -0.3 -0.1 0 0": "sparsity cost must be non-negative",
    "0.5 -0.3 0.1 -0.1 0": "symmetry cost must be non-negative",
    "0.5 -0.3 0.1 0 0.35": "weighted total must equal the weighted SSGF cost terms",
}


def test_wrong_costs_of_the_kernel_are_refused(tmp_path: Path) -> None:
    root = checkout_with_own_native_files(tmp_path)
    write_kernel(root, KERNEL)
    function = "ssgf.costs:compute_ssgf_costs"
    right, rounded, *seen = outcomes(
        root,
        [
            Call(answer, function, [_W.tolist(), _PHASES.tolist()])
            for answer in (
                "0.5 -0.3 0.1 0 0.36",
                "-1e-12 1e-12 -1e-12 -1e-12 0",
                *WRONG_COSTS,
            )
        ],
    )
    assert right == [0.5, -0.3, 0.1, 0.0, 0.36]
    assert rounded == [0.0, 0.0, 0.0, 0.0, 0.0]
    for refusal, (answer, words) in zip(seen, WRONG_COSTS.items(), strict=True):
        assert words in str(refusal), answer


def test_costs_without_the_kernel(tmp_path: Path) -> None:
    """Two phases 0.1 rad apart, joined by one edge of weight one."""
    observed = run_without_rust_kernel(
        tmp_path,
        """
import dataclasses
import json
import numpy as np
from scpn_phase_orchestrator._compat import HAS_RUST
from scpn_phase_orchestrator.ssgf.costs import compute_ssgf_costs

costs = compute_ssgf_costs(np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([0.1, 0.2]))
print(json.dumps(dataclasses.asdict(costs) | {"rust": HAS_RUST}))
""",
    )
    deficit = 1.0 - np.cos(0.05)
    assert observed.pop("rust") is False
    assert observed == pytest.approx(
        {
            "c1_sync": deficit,
            "c2_spectral_gap": -2.0,
            "c3_sparsity": 0.5,
            "c4_symmetry": 0.0,
            "u_total": deficit - 0.95,
        },
        abs=1e-14,
    )


class TestObjectInputs:
    """Python objects pass if every one of them is a real number."""

    @pytest.mark.parametrize("phases", [np.array([0.1, True], object), [0.1, True]])
    def test_a_boolean_is_refused(self, phases: Any) -> None:
        with pytest.raises(ValueError, match="phases must not contain boolean"):
            compute_ssgf_costs(_W, phases)

    @pytest.mark.parametrize("phases", [np.array([0.1, 0.2], object), [0.1, 0.2]])
    def test_numbers_are_taken(self, phases: Any) -> None:
        assert compute_ssgf_costs(_W, phases) == compute_ssgf_costs(_W, _PHASES)
