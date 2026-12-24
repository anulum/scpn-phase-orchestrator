# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Phases a rounding error below zero

"""A phase that ends a rounding error below zero is zero, not ``2*pi``.

The floating-point remainder of a tiny negative number is the period itself,
which lies outside ``[0, 2*pi)``. Every engine and every accelerated kernel
has to return the same point as positive zero.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_phase_orchestrator.upde.geometric import TorusEngine
from scpn_phase_orchestrator.upde.hypergraph import HypergraphEngine
from scpn_phase_orchestrator.upde.inertial import InertialKuramotoEngine
from scpn_phase_orchestrator.upde.order_params import compute_order_parameter
from scpn_phase_orchestrator.upde.simplicial import SimplicialEngine
from scpn_phase_orchestrator.upde.splitting import SplittingEngine
from scpn_phase_orchestrator.upde.stuart_landau import StuartLandauEngine
from scpn_phase_orchestrator.upde.swarmalator import SwarmalatorEngine
from tests._runtime_owners import owner_params

FloatArray = NDArray[np.float64]

TWO_PI = 2.0 * np.pi
N, DT = 2, 0.01
# One step moves the first phase from zero to -1e-17, whose remainder is 2*pi.
PHASES = np.array([0.0, 1.0])
DRIFT = np.full(N, -1e-15)
ZERO, NONE, ONE = np.zeros(N), np.zeros((N, N)), np.ones(N)
APART = np.array([[0.0, 0.0], [5.0, 5.0]])
ACCELERATORS = "scpn_phase_orchestrator.experimental.accelerators.upde"

ENGINES: dict[str, Callable[[], FloatArray]] = {
    "geometric": lambda: TorusEngine(N, DT).step(PHASES, DRIFT, NONE, 0.0, 0.0, NONE),
    "hypergraph": lambda: HypergraphEngine(N, DT).step(PHASES, DRIFT),
    "inertial": lambda: InertialKuramotoEngine(N, DT).step(
        PHASES, DRIFT, ZERO, NONE, ONE, ONE
    )[0],
    "simplicial": lambda: SimplicialEngine(N, DT).step(
        PHASES, DRIFT, NONE, 0.0, 0.0, NONE
    ),
    "splitting": lambda: SplittingEngine(N, DT).step(
        PHASES, DRIFT, NONE, 0.0, 0.0, NONE
    ),
    "stuart_landau": lambda: StuartLandauEngine(N, DT).step(
        np.concatenate([PHASES, ONE]), DRIFT, ONE, NONE, NONE, 0.0, 0.0, NONE
    )[:N],
    "swarmalator": lambda: SwarmalatorEngine(N, 2, DT).step(
        APART, PHASES, DRIFT, k=0.0
    )[1],
}

_NETWORK = (PHASES, DRIFT, NONE.ravel(), NONE.ravel(), N, 0.0, 0.0)
_NODES, _STRENGTHS = np.zeros(0, dtype=np.int64), np.zeros(0)
# Module and function stem, arguments and position of the phases in the result.
KERNELS: dict[str, tuple[str, tuple[object, ...]]] = {
    "geometric": ("torus_run", (*_NETWORK, DT, 1)),
    "hypergraph": (
        "hypergraph_run",
        (PHASES, DRIFT, N, _NODES, _NODES, _STRENGTHS)
        + (NONE.ravel(), NONE.ravel(), 0.0, 0.0, DT, 1),
    ),
    "inertial": (
        "inertial_step",
        (PHASES, DRIFT, ZERO, NONE.ravel(), ONE, ONE, N, DT),
    ),
    "simplicial": ("simplicial_run", (*_NETWORK, 0.0, DT, 1)),
    "splitting": ("splitting_run", (*_NETWORK, DT, 1)),
    "swarmalator": (
        "swarmalator_step",
        (APART, PHASES, DRIFT, N, 2, 1.0, 1.0, 1.0, 0.0, DT),
    ),
}


def _assert_first_phase_is_zero(phases: object) -> None:
    """Check positive zero for the first and an unchanged second phase."""
    values = np.asarray(phases, dtype=np.float64)
    assert values[0] == 0.0
    assert not np.signbit(values[0])
    assert values[1] == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("name", sorted(ENGINES))
def test_engine_returns_zero(name: str) -> None:
    """The public engine accepts the state and returns the canonical phase."""
    assert np.remainder(DT * DRIFT[0], TWO_PI) == TWO_PI
    _assert_first_phase_is_zero(ENGINES[name]())


@pytest.mark.parametrize("name", sorted(KERNELS))
@pytest.mark.parametrize("owner", owner_params(("go", "julia", "mojo")))
def test_accelerated_kernel_returns_zero(owner: str, name: str) -> None:
    """Each compiled kernel returns the canonical phase itself."""
    stem, arguments = KERNELS[name]
    kernel = getattr(
        import_module(f"{ACCELERATORS}._{name}_{owner}"), f"{stem}_{owner}"
    )
    result = kernel(*arguments)
    phases = {"inertial": 0, "swarmalator": 1}.get(name)
    _assert_first_phase_is_zero(result if phases is None else result[phases])


@pytest.mark.parametrize("agents", range(2, 41))
def test_static_phase_wave_runs(agents: int) -> None:
    """Agents evenly spread on a ring keep running at every size.

    The phase terms of the agent at zero cancel up to rounding, so its phase
    ends just above or just below zero.
    """
    phases = np.linspace(0.0, TWO_PI, agents, endpoint=False)
    ring = np.column_stack([np.cos(phases), np.sin(phases)])
    engine = SwarmalatorEngine(agents, 2, DT)
    trajectory = engine.run(ring, phases, np.zeros(agents), n_steps=10)[3]
    assert np.all((trajectory >= 0.0) & (trajectory < TWO_PI))


def test_mean_phase_is_zero() -> None:
    """The mean phase of a population just below zero is zero."""
    assert compute_order_parameter(np.full(3, -1e-17)) == (1.0, 0.0)
    engine = StuartLandauEngine(N, DT)
    state = np.array([-1e-17, -1e-17, 1.0, 1.0])
    assert engine.compute_order_parameter(state) == (1.0, 0.0)
