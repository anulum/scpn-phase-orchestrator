# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Stuart-Landau engine benchmark

"""Time the steps of the Stuart-Landau engine on a dense random network."""

import time

import numpy as np

from scpn_phase_orchestrator.upde.order_params import compute_order_parameter
from scpn_phase_orchestrator.upde.stuart_landau import StuartLandauEngine


def run_sl_bench(n: int = 1000, n_steps: int = 100) -> None:
    """Run ``n_steps`` steps with ``n`` oscillators and print the rate."""
    rng = np.random.default_rng(42)
    phases = rng.uniform(0, 2 * np.pi, n)
    amplitudes = np.ones(n)
    state = np.concatenate([phases, amplitudes])
    omegas = np.ones(n)
    mu = np.ones(n)
    knm = rng.uniform(0, 0.5 / n, (n, n))
    knm_r = rng.uniform(0, 0.1 / n, (n, n))
    np.fill_diagonal(knm, 0.0)
    np.fill_diagonal(knm_r, 0.0)
    alpha = np.zeros((n, n))

    engine = StuartLandauEngine(n, dt=0.01)

    t0 = time.perf_counter()
    for _ in range(n_steps):
        state = engine.step(state, omegas, mu, knm, knm_r, 0.0, 0.0, alpha, 0.1)
    elapsed = time.perf_counter() - t0

    R, _ = compute_order_parameter(state[:n])
    print(f"Stuart-Landau Engine (N={n}): {n_steps / elapsed:.1f} steps/s, R={R:.4f}")


if __name__ == "__main__":
    run_sl_bench(n=1000)
