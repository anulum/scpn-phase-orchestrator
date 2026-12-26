# Advanced Dynamics

Beyond basic Kuramoto, SPO provides several additional dynamical modules.

Dense/CSR Kuramoto and the fixed/frequency-scheduled/Doppler/moving-frame CPU
chain share [canonical phase projection](../specs/phase_contract.md#phase-wrapping-in-the-upde-engine):
rounded upper remainders and signed zero become positive zero without clipping
interior phases. Nonfinite arithmetic still refuses; dense/CSR stateful steps
retain caller phases and their adaptive proposal for a subsequent valid retry.
JAX dense/masked Kuramoto uses its actual float32/float64 period; other models
below have separate integration contracts. Generated WebGPU UPDE is float32
Euler only, with browser control/readback validation.

## Cellular-Sheaf Phase Vectors

`SheafUPDEEngine` integrates an `(N, D)` phase matrix with anisotropic
`(N, N, D, D)` restriction maps. Off-diagonal map components couple distinct
phase dimensions; a `D`-vector supplies the external-drive target. It returns
independent phase arrays, with application diagnostics constructed by consumers.

Euler, RK4 and adaptive Dormand–Prince RK45 advance the complete configured
outer interval on every step. RK45's `last_dt` reports the next internal
proposal, while a batch advances `n_steps * dt`. Python and PyO3/Rust enforce
the same input, torus-output and refusal-recovery contracts. Direct native
substeps divide the outer interval. See the
[cellular-sheaf API](../reference/api/upde.md#cellular-sheaf-engine) for shapes,
tolerances and validation details, and run
`python -m benchmarks.sheaf_benchmark` for independent ODE-reference diagnostics.

## Variational Free Energy Predictor

Implementation of Friston's Free Energy Principle mapped to Kuramoto dynamics.
The system minimises its own prediction error as a coupling objective.

- Precision-weighted prediction error (maps to coupling K_ij)
- KL complexity term on precision
- Online precision estimation from error variance
- Forward prediction with error injection into the UPDE right-hand side

```python
import numpy as np

from scpn_phase_orchestrator.upde.prediction import VariationalPredictor

rng = np.random.default_rng(0)
phases, omegas = rng.uniform(0, 2 * np.pi, 16), rng.normal(1.0, 0.1, 16)

predictor = VariationalPredictor(n_oscillators=16)
state = predictor.update(phases, omegas, dt=0.01)
print(state.free_energy, state.complexity)
weights = predictor.precision_weighted_coupling()
```

::: scpn_phase_orchestrator.upde.prediction
    options:
      skip_local_inventory: true

## Combinatorial Hodge Decomposition of Coupling

Decomposes the Kuramoto coupling current `f_ij = ½(K_ij + K_ji)·sin(θ_j
− θ_i)` into three L²-orthogonal edge flows via combinatorial Hodge
theory on the simplicial complex of oscillators (Jiang, Lim, Yao & Ye
2011):

- **Gradient**: conservative, curl-free flow `grad(s)` from a node
  potential.
- **Curl**: divergence-free rotational flow bounded by triangles.
- **Harmonic**: topological residual in the kernel of the Hodge
  1-Laplacian; its dimension is the first Betti number `β₁` — non-zero
  only when the graph carries cycles that no triangle fills.

Answers: "Is this synchronisation conservative, rotational, or carried by
an irreducible topological cycle?"

```python
from scpn_phase_orchestrator.coupling.hodge import hodge_decomposition

result = hodge_decomposition(K, phases)
result.gradient   # (N, N) antisymmetric conservative flow
result.curl       # (N, N) rotational flow
result.harmonic   # (N, N) topological flow
result.betti_one  # number of independent unfilled cycles
```

See the [Coupling API reference](../reference/api/coupling.md) for the full
`hodge_decomposition` and `HodgeResult` signatures.

## Simplicial (3-Body) Coupling

Higher-order interactions beyond pairwise: the 3-body term induces
explosive (first-order) synchronization transitions.

```text
dθ_i/dt = ω_i + (σ₁/N) Σ_j K_ij sin(θ_j - θ_i)
                + (σ₂/N²) Σ_{j,k} sin(θ_j + θ_k - 2θ_i)
```

Gambuzza et al. 2023, Nature Physics; Tang et al. 2025.

::: scpn_phase_orchestrator.upde.simplicial
    options:
      skip_local_inventory: true

## Time-Delayed Coupling

Circular buffer supports arbitrary time delays with automatic fallback
to instantaneous coupling. Time delays generate "effective higher-order
interactions for free" (Ciszak et al. 2025).

::: scpn_phase_orchestrator.upde.delay
    options:
      skip_local_inventory: true

## Stochastic Resonance with Optimal Noise

Euler-Maruyama integration with automatic optimal noise tuning.
Counter-intuitive: noise at D* INCREASES synchronization.

Optimal noise: D* ≈ K·R_det/2 (Tselios et al. 2025). Self-consistency
via modified Bessel transcendental equation (Acebrón et al. 2005).

::: scpn_phase_orchestrator.upde.stochastic
    options:
      skip_local_inventory: true

## Geometric (Torus-Preserving) Integrator

Symplectic Euler on T^N via SO(2) exponential map. Works in unit complex
representation z_i = exp(iθ_i), avoiding mod 2π discontinuity errors
that cause subtle numerical drift in standard integrators.

Essential for long timescale simulations where standard Euler accumulates
phase wrapping errors.

::: scpn_phase_orchestrator.upde.geometric
    options:
      skip_local_inventory: true

## Ott-Antonsen Mean-Field Reduction

Exact analytical reduction for Lorentzian frequency distributions:

```text
dz/dt = -(Δ + iω₀)z + (K/2)(z - |z|²z)
```

Critical coupling K_c = 2Δ. Steady-state: R_ss = √(1 - 2Δ/K).
Used by the PredictiveSupervisor as a fast forward model for MPC
(O(1) vs O(N) for full simulation).

::: scpn_phase_orchestrator.upde.reduction
    options:
      skip_local_inventory: true

## Second-Order Inertial Kuramoto (Power Grids)

The swing equation models power grid transient stability:

```text
m_i θ̈_i + d_i θ̇_i = P_i + Σ_j K_ij sin(θ_j - θ_i)
```

where m_i is rotor inertia, d_i is damping, P_i is power injection
(positive = generator, negative = load), K_ij is line susceptance.

Desynchronization = cascading blackout (Iberian Peninsula, April 2025).

```python
from scpn_phase_orchestrator.upde.inertial import InertialKuramotoEngine

engine = InertialKuramotoEngine(n=100, dt=0.01)
theta, omega, theta_traj, omega_traj = engine.run(
    theta0, omega0, power, knm, inertia, damping, n_steps=10000
)
freq_dev = engine.frequency_deviation(omega)  # Hz deviation
R = engine.coherence(theta)  # phase coherence
```

::: scpn_phase_orchestrator.upde.inertial
    options:
      skip_local_inventory: true

## Financial Market Synchronization

Detect market regimes via Kuramoto order parameter on asset price phases.
R(t) → 1 precedes market crashes (Black Monday 1987, 2008 crisis).

```python
from scpn_phase_orchestrator.upde.market import (
    extract_phase, market_order_parameter, detect_regimes, sync_warning,
)

phases = extract_phase(returns_matrix)  # Hilbert transform
R = market_order_parameter(phases)       # R(t) across assets
regimes = detect_regimes(R)              # 0=desync, 1=transition, 2=sync
warnings = sync_warning(R, threshold=0.7)  # upward crossings of the mean R
```

::: scpn_phase_orchestrator.upde.market
    options:
      skip_local_inventory: true

## Swarmalator Dynamics

Agents that are simultaneously self-propelled particles AND phase oscillators.
Phase modulates spatial attraction; proximity modulates phase coupling.

Five collective states emerge depending on J and K:

- J > 0, K > 0: static sync (clustered, phase-locked)
- J > 0, K < 0: static async (clustered, anti-phase)
- J < 0, K > 0: static phase wave (spatially ordered by phase)
- J < 0, K < 0: splintered phase wave
- |J| ≈ 0: active phase wave (rotating)

```python
import numpy as np

from scpn_phase_orchestrator.upde.swarmalator import SwarmalatorEngine

rng = np.random.default_rng(0)
positions0 = rng.uniform(-1.0, 1.0, (50, 2))
phases0 = rng.uniform(0, 2 * np.pi, 50)

engine = SwarmalatorEngine(n_agents=50, dim=2, dt=0.01)
pos, phases, pos_traj, phase_traj = engine.run(
    positions0, phases0, np.zeros(50), a=1.0, b=1.0, j=0.5, k=1.0, n_steps=500
)

R = engine.order_parameter(phases)
spread = np.linalg.norm(pos - pos.mean(axis=0), axis=1).max()
```

O'Keeffe, Hong, Strogatz, Nature Communications 2017.
Experimental: Nature Communications Dec 2025 (colloidal system).

::: scpn_phase_orchestrator.upde.swarmalator
    options:
      skip_local_inventory: true
