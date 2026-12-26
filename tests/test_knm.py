# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Knm builder tests

"""Public construction, topology admission and qualified native ABI recovery."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from scpn_phase_orchestrator.coupling.knm import CouplingBuilder, CouplingState
from tests.defective_native import (
    Call,
    checkout_with_own_native_files,
    outcomes,
    write_kernel,
)


def test_symmetric() -> None:
    """Exponential construction has equal weights in both directions."""
    builder = CouplingBuilder()
    cs = builder.build(n_layers=8, base_strength=0.5, decay_alpha=0.3)
    np.testing.assert_allclose(cs.knm, cs.knm.T, atol=1e-14)


def test_zero_diagonal() -> None:
    """Construction removes self-coupling even when base strength is one."""
    builder = CouplingBuilder()
    cs = builder.build(n_layers=6, base_strength=1.0, decay_alpha=0.1)
    np.testing.assert_allclose(np.diag(cs.knm), 0.0, atol=1e-15)


def test_coupling_decays_with_distance() -> None:
    """Positive decay orders weights by increasing layer separation."""
    builder = CouplingBuilder()
    cs = builder.build(n_layers=8, base_strength=0.5, decay_alpha=0.3)
    # K(0,1) > K(0,3) > K(0,7)
    assert cs.knm[0, 1] > cs.knm[0, 3]
    assert cs.knm[0, 3] > cs.knm[0, 7]


def test_non_negative() -> None:
    """Admitted positive coefficients produce no inhibitory weights."""
    builder = CouplingBuilder()
    cs = builder.build(n_layers=10, base_strength=0.5, decay_alpha=0.5)
    assert np.all(cs.knm >= 0.0)


def test_default_template_name() -> None:
    """A newly built snapshot identifies its topology as default."""
    builder = CouplingBuilder()
    cs = builder.build(n_layers=4, base_strength=0.1, decay_alpha=0.1)
    assert cs.active_template == "default"


def test_switch_template() -> None:
    """A registered topology replaces phase weights and the active name."""
    builder = CouplingBuilder()
    cs = builder.build(n_layers=4, base_strength=0.1, decay_alpha=0.1)
    alt_knm = np.eye(4) * 0.0 + 0.1
    np.fill_diagonal(alt_knm, 0.0)
    templates = {"alt": alt_knm}
    cs2 = builder.switch_template(cs, "alt", templates)
    assert cs2.active_template == "alt"
    np.testing.assert_allclose(cs2.knm, alt_knm)


def test_switch_template_rejects_self_coupling_diagonal() -> None:
    """A template with a positive diagonal is refused before publication."""
    builder = CouplingBuilder()
    cs = builder.build(n_layers=4, base_strength=0.1, decay_alpha=0.1)
    template = np.zeros((4, 4))
    template[1, 1] = 0.2

    with pytest.raises(ValueError, match="self-coupling"):
        builder.switch_template(cs, "bad", {"bad": template})


def test_switch_to_missing_template_raises() -> None:
    """An unknown topology reports its missing name through KeyError."""
    builder = CouplingBuilder()
    cs = builder.build(n_layers=4, base_strength=0.1, decay_alpha=0.1)
    with pytest.raises(KeyError, match="notfound"):
        builder.switch_template(cs, "notfound", {})


def test_alpha_initialized_to_zero() -> None:
    """Every ordered pair begins with zero phase lag."""
    builder = CouplingBuilder()
    cs = builder.build(n_layers=5, base_strength=0.3, decay_alpha=0.2)
    np.testing.assert_allclose(cs.alpha, 0.0)


KERNEL = """
import math
import os

import numpy as np

class NoArray:
    def __array__(self, *state, **options):
        raise TypeError("no array")

NONE = [0.0] * 4
ANSWERS = {
    "right": (2, [0.0, 0.25, 0.25, 0.0], NONE),
    "arrays": (2, np.array([0.0, 0.25, 0.25, 0.0]), np.zeros(4)),
    "count": (3, [0.0, 0.25, 0.25, 0.0], NONE),
    "infinite weight": (2, [0.0, math.inf, math.inf, 0.0], NONE),
    "infinite lag": (2, [0.0, 0.25, 0.25, 0.0], [0.0, math.nan, 0.0, 0.0]),
    "negative weight": (2, [0.0, -0.25, -0.25, 0.0], NONE),
    "one-sided weight": (2, [0.0, 0.25, 0.5, 0.0], NONE),
    "own weight": (2, [0.25, 0.25, 0.25, 0.25], NONE),
    "boolean weight": (2, [0.0, True, True, 0.0], NONE),
    "boolean lag": (2, [0.0, 0.25, 0.25, 0.0], [False] * 4),
    "complex weight": (2, [0.0, 0.25 + 0j, 0.25 + 0j, 0.0], NONE),
    "complex lag": (2, [0.0, 0.25, 0.25, 0.0], [0j] * 4),
    "numeric text": (2, ["0.0", "0.25", "0.25", "0.0"], NONE),
    "text": (2, [0.0, 0.25, 0.25, 0.0], ["bad"] * 4),
    "one text": (2, [0.0, "bad", 0.25, 0.0], NONE),
    "short": (2, [0.0, 0.25], NONE),
    "no array": (2, NoArray(), NONE),
}

class PyCouplingBuilder:
    def build(self, *state):
        if os.environ["ANSWER"] == "refusal":
            raise RuntimeError("no memory")
        count, weights, lags = ANSWERS[os.environ["ANSWER"]]
        return {"n": count, "knm": weights, "alpha": lags}
"""
WRONG_ANSWERS = [
    "refusal",
    "count",
    "infinite weight",
    "infinite lag",
    "negative weight",
    "one-sided weight",
    "own weight",
    "boolean weight",
    "boolean lag",
    "complex weight",
    "complex lag",
    "numeric text",
    "text",
    "one text",
    "short",
    "no array",
]


def test_a_wrong_answer_of_the_kernel_is_replaced(tmp_path: Path) -> None:
    """Weights of 0.25 come from the kernel; NumPy finds 0.5 exp(-0.3)."""
    root = checkout_with_own_native_files(tmp_path)
    write_kernel(root, KERNEL)
    function = "coupling.knm:CouplingBuilder.build"
    answers = ("right", "arrays", *WRONG_ANSWERS)
    right, arrays, *replaced = outcomes(
        root, [Call(answer, function, [2, 0.5, 0.3]) for answer in answers]
    )
    for state in (right, arrays):
        assert isinstance(state, list)
        assert state[:2] == [[[0.0, 0.25], [0.25, 0.0]], [[0.0, 0.0], [0.0, 0.0]]]
    for answer, state in zip(WRONG_ANSWERS, replaced, strict=True):
        assert isinstance(state, list), (answer, state)
        weight = pytest.approx(0.5 * np.exp(-0.3), rel=3e-15)
        assert state[0] == [[0.0, weight], [weight, 0.0]], answer
        assert state[1] == [[0.0, 0.0], [0.0, 0.0]], answer


def test_real_numeric_object_inputs_remain_compatible() -> None:
    """Actual public construction accepts NumPy real coefficients and counts."""
    state = CouplingBuilder().build(
        cast(int, np.int64(4)), cast(float, np.float32(0.5)), np.float64(0.3)
    )
    assert state.knm.dtype == np.float64
    assert state.knm[0, 1] == pytest.approx(0.5 * np.exp(-0.3))
    template = np.full((4, 4), np.float32(0.25), dtype=object)
    np.fill_diagonal(template, np.int64(0))
    result = CouplingBuilder().switch_template(
        state, "real_objects", {"real_objects": template}
    )
    np.testing.assert_array_equal(result.knm, template.astype(np.float64))


@pytest.mark.parametrize("payload", ["{", '{"matrix": null}', '{"matrix": [1]}'])
def test_handshake_structural_failures(tmp_path: Path, payload: str) -> None:
    """Malformed JSON, null matrices and invalid entries refuse an overlay.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory for the real handshake JSON document.
    payload : str
        Malformed JSON text written to the handshake file.
    """
    path = tmp_path / "handshakes.json"
    path.write_text(payload, encoding="utf-8")
    state = CouplingBuilder().build(2, 0.5, 0.3)

    with pytest.raises(ValueError):
        CouplingBuilder().apply_handshakes(state, path)


def test_coupling_state_frozen() -> None:
    """Assigning another active topology raises FrozenInstanceError."""
    cs = CouplingState(knm=np.eye(3), alpha=np.zeros((3, 3)), active_template="default")
    with pytest.raises(dataclasses.FrozenInstanceError):
        field = "active_template"
        setattr(cs, field, "other")


class TestKnmPipelineWiring:
    """Pipeline: CouplingBuilder → K_nm → engine → R."""

    def test_built_knm_drives_engine(self) -> None:
        """CouplingBuilder.build → K_nm → engine → R∈[0,1].

        Proves builder output feeds the simulation core.
        """
        from scpn_phase_orchestrator.upde.engine import UPDEEngine
        from scpn_phase_orchestrator.upde.order_params import (
            compute_order_parameter,
        )

        n = 8
        cs = CouplingBuilder().build(n, 0.5, 0.3)
        eng = UPDEEngine(n, dt=0.01)
        rng = np.random.default_rng(0)
        phases = rng.uniform(0, 2 * np.pi, n)
        omegas = np.ones(n)
        for _ in range(200):
            phases = eng.step(
                phases,
                omegas,
                cs.knm,
                0.0,
                0.0,
                cs.alpha,
            )
        r, _ = compute_order_parameter(phases)
        assert 0.0 <= r <= 1.0
