# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — a K action on a layer reaches the oscillators of it

"""A ``K`` action with the scope ``layer_n`` changes the coupling of layer n.

``simulate`` used the number of the layer as the number of an oscillator, so
an action on layer 1 of a binding with two oscillators per layer changed the
second oscillator of layer 0.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_phase_orchestrator.binding import load_binding_spec
from scpn_phase_orchestrator.runtime.simulation import (
    SimulationScenarioContext,
    simulate,
)

_MINIMAL = (
    Path(__file__).resolve().parents[1]
    / "domainpacks"
    / "minimal_domain"
    / "binding_spec.yaml"
)
_POLICY = """
rules:
  - name: one_shot_coupling
    regime: [NOMINAL, DEGRADED, RECOVERY, CRITICAL]
    condition:
      metric: R_good
      layer: 0
      op: ">"
      threshold: -1.0
    max_fires: 1
    action:
      knob: K
      scope: {scope}
      value: 0.1
      ttl_s: 1.0
      justification: one-shot layer probe
"""


def _coupling_per_step(tmp_path: Path, scope: str) -> list[NDArray[np.float64]]:
    spec_path = tmp_path / "binding_spec.yaml"
    shutil.copyfile(_MINIMAL, spec_path)
    policy = _POLICY.format(scope=scope)
    (tmp_path / "policy.yaml").write_text(policy, encoding="utf-8")
    seen: list[NDArray[np.float64]] = []

    def record(context: SimulationScenarioContext) -> None:
        seen.append(context.coupling.knm.copy())

    simulate(
        load_binding_spec(spec_path),
        steps=3,
        seed=0,
        policy_enabled=True,
        binding_spec_path=spec_path,
        scenario_hook=record,
    )
    return seen


@pytest.mark.parametrize(
    ("scope", "untouched"), [("layer_0", (2, 3)), ("layer_1", (0, 1))]
)
def test_a_layer_action_scales_the_coupling_of_that_layer(
    tmp_path: Path, scope: str, untouched: tuple[int, int]
) -> None:
    before, after = _coupling_per_step(tmp_path, scope)[:2]

    expected = np.full((4, 4), 1.1)
    expected[np.ix_(untouched, untouched)] = 1.0
    pairs = ~np.eye(4, dtype=bool)
    assert np.all(before[pairs] > 0.0)
    np.testing.assert_allclose(after[pairs] / before[pairs], expected[pairs])
    np.testing.assert_array_equal(np.diag(after), 0.0)


def test_a_scope_without_a_layer_stops_the_run(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="'layer_3' names no layer of the binding"):
        _coupling_per_step(tmp_path, "layer_3")
