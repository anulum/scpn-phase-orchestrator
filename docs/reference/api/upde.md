# UPDE Engine

`UPDEEngine.backend` and `StuartLandauEngine.backend` report the implementation
that executes their steps: `"rust"` or `"numpy"`. The
[required-native runtime](runtime.md) checks the selected simulation engine and
executes analytical phase/amplitude verification before serving requests.

The Unified Phase Dynamics Engine (UPDE) is SPO's core integrator subsystem.
It provides 19 ODE engine variants covering standard Kuramoto, Bayesian
uncertainty propagation, amplitude
dynamics (Stuart-Landau), higher-order interactions (simplicial), inertial
systems (power grids), stochastic resonance, geometric integration, time
delays, financial markets, spatial-phase coupling (swarmalators),
hypergraph k-body coupling, mean-field reduction, variational prediction,
adjoint gradients, and finite-horizon coupling sweeps.

## Pipeline position

```text
CouplingBuilder.build() ──→ K_nm, α
                                │
Oscillators.extract() ──→ θ, ω │
                                │
Drivers.compute() ──→ Ψ        │
                                ↓
              ┌─────── UPDEEngine.step(θ, ω, K, ζ, Ψ, α) ───────┐
              │                                                    │
              │    Euler / RK4 / RK45 (adaptive)                   │
              │    Optional: Rust FFI via spo_kernel                │
              │                                                    │
              └────────────── θ_new ∈ [0, 2π)^N ─────────────────┘
                                │
                                ↓
                     compute_order_parameter(θ) → R, ψ
                                │
             BayesianUPDE → posterior predictive R ± sigma
                                │
                                ↓
                     RegimeManager.evaluate() → Regime
```

The engine is the **computational core** of SPO. Every subsystem
feeds into it (coupling, oscillators, drivers) or consumes its
output (order parameters, monitors, supervisor).

### Engine variants

| Engine | State | ODE | Use case |
|--------|-------|-----|----------|
| UPDEEngine | θ ∈ [0,2π)^N | Kuramoto | General synchronisation |
| BayesianUPDE | θ plus sampled K,ω | Monte Carlo UPDE | Safety-tier uncertainty quantification |
| SparseUPDEEngine | θ ∈ [0,2π)^N | Sparse Kuramoto | Sparse storage and derivative work ($O(N + E)$) |
| SheafUPDEEngine | $\vec{\theta} \in \mathbb{R}^{N \times D}$ | Cellular Sheaf | Multi-dimensional block coupling |
| StuartLandauEngine | [θ,r] ∈ R^{2N} | Stuart-Landau | Amplitude dynamics |
| SimplicialEngine | θ ∈ [0,2π)^N | 3-body Kuramoto | Triadic/group synchronization |
| InertialEngine | [θ,ω̇] ∈ R^{2N} | Swing equation | Power grids |
| SwarmalatorEngine | [x,θ] ∈ R^{(D+1)N} | Position + phase | Swarm robotics |
| StochasticInjector | θ ∈ [0,2π)^N | Euler-Maruyama | Noise resonance |
| GeometricEngine | z ∈ C^N | SO(2) exponential | Long simulations |
| DelayedEngine | θ + buffer | Delayed Kuramoto | Transport delays |
| MarketEngine | θ from Hilbert | Price → phase | Financial markets |
| SplittingEngine | θ ∈ [0,2π)^N | Symplectic split | Energy-preserving |
| HypergraphEngine | θ ∈ [0,2π)^N | k-body coupling | Mixed-order |
| OttAntosenReduction | z ∈ C | Mean-field ODE | Fast prediction |
| PredictionModel | θ ∈ [0,2π)^N | Error injection | FEP-Kuramoto |
| AdjointGradient | ∂R/∂K | Finite diff / JAX | Optimisation |

### Performance budgets

| Operation | N | Budget | Rust path |
|-----------|---|--------|-----------|
| `UPDEEngine.step()` | 8 | < 50 μs | ~ 30 μs |
| `UPDEEngine.step()` | 64 | < 1 ms | ~ 0.3 ms |
| `UPDEEngine.step()` | 128 | < 5 ms | ~ 1 ms |
| `compute_order_parameter()` | 256 | < 100 μs | ~ 2 μs |
| `StuartLandauEngine.step()` | 32 | < 2 ms | — |
| `SplittingEngine.step()` | 64 | < 1 ms | — |
| `DelayedEngine.step()` | 32 | Diagnostic target: < 1 ms under isolated load | Python step |

## Core Kuramoto Engine

First-order Kuramoto ODE: dθ_i/dt = ω_i + Σ_j K_ij sin(θ_j - θ_i - α_ij) + ζ sin(Ψ - θ_i).
Supports Euler, RK4, and RK45 (adaptive) integration. Optional Rust FFI
acceleration via `spo_kernel.PyUPDEStepper`.

Successful positive steps return finite float64 phases in `[0, 2*pi)`.
Producer-side projection maps a remainder rounded to the excluded upper
endpoint and signed zero to positive zero; interior representable phases
remain unchanged. Zero-step runs return independent copies preserving finite
unwrapped input. Computed nonfinite output raises `ValueError`; a refused
stateful step preserves caller phases, the public clock and adaptive proposal,
and the same instance accepts subsequent valid input after nonfinite phase
computation. A later refusal in a
multi-step native run does not rewind earlier accepted native steps.
The same canonical projection is implemented by the stateless Python, Rust,
Go, Julia and Mojo fixed/frequency-scheduled/Doppler/moving-frame producers.

### Shared NumPy storage

With writable coupling, `UPDEEngine.step()` accepts matrices that share storage,
including identical matrices and partially overlapping views. With plasticity
disabled, these inputs remain unchanged and the result matches independent
copies of the input values.

The direct dense `PyUPDEStepper.step()`, `run()`, `run_omega_schedule()` and
`run_doppler_schedule()` bindings snapshot their contiguous readonly phase,
frequency, lag and velocity inputs before borrowing coupling for mutation.
Those snapshots remain fixed throughout a batched call. Enabling native
`set_plasticity()` still writes each step's learned coupling into the caller's
original array; Doppler correction uses the current coupling at each step.
Disabling plasticity stops those updates without changing the solver equations.

Direct dense coupling must be writable and contiguous. An unwritable array,
an outstanding external NumPy borrow, or a non-contiguous required input raises
`ValueError`, not a Rust panic. A refused mutable borrow leaves solver state
and input values unchanged. This writability requirement belongs to the native
mutable binding; the NumPy-only engine does not mutate coupling. The separate
moving-frame binding reads coupling without requiring a mutable borrow.
Public `UPDEEngine.step()` and fixed-frequency `run()` inherit the native
writability requirement when the Rust kernel is installed, even with plasticity
disabled. Callable-frequency `UPDEEngine.run()` and stateless
fixed/frequency-scheduled runs inherit it when Rust is
selected. Readonly coupling then raises `ValueError`; the NumPy, Go, Julia and
Mojo paths accept it without mutation. Pass a writable `coupling.copy()` for
backend-independent admission. Native borrow refusals do not silently fall back
to another backend. The distinct CSR contract is described under [Sparse Engine](#sparse-engine).

The public `doppler_run()` and `DopplerEngine` step/run paths inherit the same
requirement when they execute Rust. Automatic Doppler selection tries Rust
first; a readonly-coupling `ValueError` propagates rather than switching to a
different backend. See [Doppler buffer admission](upde_doppler.md#shared-storage-admission).

For comparative stateless runs, the public `engine.ACTIVE_BACKEND = "python"`
override selects the actual NumPy runner, for both fixed frequencies and
frequency schedules. Without an override, default fastest-first selection
is unchanged. Runtime-profiled public alias regressions verify the selected
CPU backend executes and does not silently substitute the Python fallback for an
available accelerator.

Earlier comparisons that forced Python through this override could instead
execute an accelerator and are not evidence of NumPy parity. Rerun those
comparisons after this correction. The host-managed WebGPU bridge is separate:
its declared kernel supports Euler only and has no frequency-schedule loader;
the five-CPU-backend regressions do not certify a browser/edge bridge.

Direct Go, Julia, and Mojo accelerator entrypoints share the same boundary
contract before optional runtime loading: phase and frequency vectors must be
finite real one-dimensional `float64` arrays with matching length; coupling
and phase-lag matrices must be finite real square matrices (or flattened
square matrices) matching oscillator count; the coupling diagonal must be
exactly zero to exclude self-coupling; `dt`, `atol`, and `rtol` must be
positive finite scalars; `n_steps` must be a non-negative integer; and
`n_substeps` must be a positive integer. A zero-step direct call returns a
copy of the initial phase vector without requiring the optional backend
binary or runtime. Mojo subprocess output must contain exactly one raw stdout
line per oscillator phase; blank, truncated, or overlong output is rejected
before final phase validation.

The public stateless `upde_run()` and `upde_run_omega_schedule()` entrypoints
use that same core-owned contract before backend selection. Boolean, complex,
and numeric-string aliases are rejected before conversion for phase,
frequency, coupling, phase-lag, schedule, scalar-control, and count inputs.
Python and optional-backend results then pass through one finite real-vector
cardinality check before publication; Julia returns retain their source dtype
until this check, while Mojo stdout remains an explicitly parsed text protocol.

::: scpn_phase_orchestrator.upde.engine
    options:
      members: false

## Bayesian UPDE Uncertainty Propagation

Samples natural frequencies and coupling matrices from explicit distributions,
runs the existing UPDE kernel for each draw, and reports posterior-predictive
`R ± sigma` with credible intervals and audit diagnostics.

Public phase, frequency, coupling, phase-lag, posterior-fit, and Gaussian
distribution arrays reject boolean, complex, and numeric-string aliases before
conversion while preserving real numeric-object arrays. Custom distribution
samples replay the same source-type, shape, and finiteness checks before Monte
Carlo execution, and drive controls must be finite real scalars. Reserved
NumPyro and BlackJAX names remain explicitly fail-closed.

::: scpn_phase_orchestrator.upde.bayesian
    options:
      skip_local_inventory: true

## JAX-Accelerated Kuramoto Engine

Optional JIT implementation on the configured JAX CPU/GPU/TPU device. Kuramoto
output uses the period represented in its actual float32 or float64 dtype,
maps rounded upper endpoints and signed zero to positive zero, and retains
interior representable phases. The host API refuses conversion overflow or
nonfinite/out-of-torus readback and can recover on valid input. Enable
`jax_enable_x64` explicitly for float64; installing JAX does not imply a GPU.
`JaxUPDEEngine.step()` returns a NumPy host array. For differentiable device
arrays and gradients away from the phase cut, use the
[pure JAX Kuramoto primitives](nn.md#kuramoto-model).
Kuramoto and Stuart-Landau state, frequency, growth, coupling, amplitude-
coupling, and phase-lag arrays reject boolean, complex, and numeric-string
aliases before host conversion or device dispatch. Finite real numeric-object
arrays remain supported.

::: scpn_phase_orchestrator.upde.jax_engine

## Stuart-Landau Amplitude Engine

Phase + amplitude dynamics with supercritical/subcritical Hopf bifurcation.
State vector: [θ₁...θₙ | r₁...rₙ]. Amplitude coupling via K_r matrix.
Amplitudes clamped non-negative after each integration step.

::: scpn_phase_orchestrator.upde.stuart_landau
    options:
      skip_local_inventory: true

## Simplicial (3-Body) Engine

Higher-order interactions beyond pairwise coupling. The 3-body term
σ₂/N² Σ_{j,k} sin(θ_j + θ_k - 2θ_i) produces explosive (first-order)
synchronization transitions not achievable with pairwise coupling alone.
Vectorized via trig identity: 2·S_i·C_i where S = Σsin(Δθ), C = Σcos(Δθ).

Use this engine when the physical or learned topology contains group effects
that cannot be decomposed into independent pairwise edges. Practical examples
include neural assemblies with co-active triplets, multi-agent coordination
under triangular constraints, reaction loops, power-network group modes, and
simplicial-complex or hypergraph-derived topology where synchronization
thresholds depend on 3-body motifs.

Direct Go, Julia, and Mojo simplicial accelerator entrypoints share the same
validated torus boundary before optional runtime loading: phase and frequency
vectors must be finite real one-dimensional `float64` arrays matching the
oscillator count; flattened pairwise coupling and phase-lag buffers must have
exactly `N*N` values; pairwise self-coupling `K_ii` must be zero because the
pairwise graph represents interactions between distinct oscillators; `zeta`,
`psi`, `sigma2`, `dt`, and `n_steps` must be finite non-boolean controls with
non-negative triadic strength, positive timestep, and non-negative step count.
Zero-step direct calls return a copy of the input phases without loading the
optional runtime. Direct input arrays, shared/public backend outputs, and Julia
raw returns reject numeric-string aliases before float coercion. Backend outputs
must be finite torus phases in `[0, 2*pi)`. The public dispatcher and Rust
wrapper apply that same output contract to optional backend returns before
exposing `SimplicialEngine.run()` results, so backend physics-contract faults
raise instead of falling through as trusted higher-order synchronization
evidence.

Gambuzza et al. 2023, Nature Physics; Tang et al. 2025.
**Detailed documentation:** [Simplicial (3-body) — detailed reference](upde_simplicial.md)

::: scpn_phase_orchestrator.upde.simplicial
    options:
      skip_local_inventory: true

## Second-Order Inertial Engine (Power Grids)

Swing equation: m_i θ̈_i + d_i θ̇_i = P_i + Σ_j K_ij sin(θ_j - θ_i).
Models power grid transient stability where m_i is generator inertia,
d_i is damping, P_i is power injection (positive = generation, negative = load),
and K_ij is transmission line susceptance. RK4 integration.

Includes `frequency_deviation()` (Hz from nominal — >0.5 Hz triggers load
shedding in real grids) and `coherence()` (phase-lock measure).

Filatrella et al. 2008; Dörfler & Bullo 2014.

Optional inertial backend outputs are validated before public return: `theta`
and `omega_dot` must keep oscillator cardinality and finite values, with
returned phases inside `[0, 2*pi)`. Backend loader/runtime unavailability may
fall through to Python; malformed backend physics payloads raise instead of
becoming swing-equation state.
Public and direct inertial state vectors, coupling buffers, scalar controls,
step counts, `frequency_deviation()` inputs, `coherence()` inputs, optional
backend outputs, and direct Julia raw returns reject numeric-string aliases
before Python, NumPy, or accelerator coercion.

::: scpn_phase_orchestrator.upde.inertial
    options:
      skip_local_inventory: true

## Financial Market Regime Detection

Extracts instantaneous phase from price/return time series via Hilbert
transform, computes Kuramoto order parameter R(t) across assets, classifies
synchronization regimes (desync/transition/synchronised), and detects
crash early warning signals (R crossing threshold from below).

Direct Go, Julia, and Mojo market accelerator entrypoints share a validated
`float64` boundary before optional runtime loading: flattened phase payloads
must be finite real vectors with exactly `T*N` values; `T`, `N`, and PLV window
controls must be positive non-boolean integers; the PLV window must not exceed
`T`; backend `R(t)` outputs must have length `T` and lie in `[0, 1]`; rolling
PLV outputs must have the expected `(T-window+1)*N*N` cardinality, lie in
`[0, 1]`, preserve unit diagonals, and remain symmetric.
The public market dispatcher applies the same output contract to optional
backend returns before exposing `market_order_parameter()` or `market_plv()`
results, so backend physics-contract faults propagate instead of falling
through as trusted market evidence.

R(t) → 1 preceding market crashes documented for Black Monday 1987 and
the 2008 financial crisis (arXiv:1109.1167).

::: scpn_phase_orchestrator.upde.market
    options:
      skip_local_inventory: true

## Swarmalator Dynamics

Agents with both spatial position x_i ∈ R^D and oscillator phase θ_i ∈ S¹.
Phase modulates spatial attraction (J parameter); spatial proximity modulates
phase coupling (K/|x_ij|). D-dimensional (2D, 3D supported).

Five collective states: static sync, static async, static phase wave,
splintered phase wave, active phase wave — depending on J and K signs.

O'Keeffe, Hong, Strogatz, Nature Communications 2017.

Direct Go, Julia, and Mojo swarmalator accelerator entrypoints share a
validated position-phase boundary before optional runtime loading: positions
must be finite real `float64` values with shape `(N, D)` or exactly `N*D`
flattened values without numeric-string aliases; phase and frequency vectors
must be finite real one-dimensional `float64` arrays of length `N` without
numeric-string aliases; `N`, `D`, and `dt` must be positive and non-string
typed; and attraction, repulsion, phase-attraction modulation, and
phase-coupling coefficients must be finite real controls. Backend outputs must
return finite positions and torus phases in `[0, 2*pi)` without numeric-string
aliases, and Mojo stdout must contain exactly `N*D + N` scalar lines.
The public `SwarmalatorEngine.step()` dispatcher and Rust wrapper apply the
same output contract before publication, including object-dtype boolean-alias
rejection, while public constructor controls, state arrays, scalar controls,
step counts, order-parameter inputs, optional backend outputs, and direct Julia
raw returns reject numeric-string aliases before Python, NumPy, or accelerator
coercion. Loader and runtime unavailability still fall back to Python.

::: scpn_phase_orchestrator.upde.swarmalator
    options:
      skip_local_inventory: true

## Stochastic Engine

Euler-Maruyama integration with Gaussian noise injection. Includes
automatic optimal noise tuning: D* ≈ K·R_det/2 (Tselios et al. 2025).
Counter-intuitive: noise at D* INCREASES synchronization (stochastic
resonance). Self-consistency solved via modified Bessel equation
(Acebrón et al. 2005).

Public injection validates phase arrays even when `D=0`: inputs must be finite,
one-dimensional, real numeric payloads, with boolean, complex, and
numeric-string aliases rejected before the no-op return or noise arithmetic.
Noise sweeps apply the same source-type contract to `D_range`, validate
non-negative integer seeds before range arithmetic, and publish only physical
`NoiseProfile` records (`D >= 0`, both order parameters in `[0, 1]`).

::: scpn_phase_orchestrator.upde.stochastic
    options:
      skip_local_inventory: true

## Geometric (Torus-Preserving) Engine

Symplectic Euler on T^N using SO(2) exponential map: z_i = exp(iθ_i).
Avoids mod 2π discontinuity errors that accumulate in standard integrators
over long simulations. Essential for multi-hour or multi-day simulations
where phase wrapping drift becomes significant.
The public dispatcher validates optional backend outputs before publication:
selected Rust, Go, Julia, or Mojo returns must be finite phase vectors with the
same oscillator cardinality, values in `[0, 2*pi)`, and no numeric-string
aliases. Public constructor, state, scalar-control, and order-parameter phase
inputs plus direct Go/Julia/Mojo phase, frequency, coupling, phase-lag, scalar,
count, and backend-output boundaries reject numeric-string aliases before float
coercion or optional native runtime loading.
**Detailed documentation:** [Geometric (SO(2)) — detailed reference](upde_geometric.md)

::: scpn_phase_orchestrator.upde.geometric
    options:
      skip_local_inventory: true

## Time-Delayed Coupling Engine

The circular buffer supports one fixed discrete delay for every coupling pair.
Before that delay becomes available, each Euler step couples against its current
phases; later steps use saved source snapshots. Stateful `step()` retains only
accepted history, while each `run()` starts an independent batch.

On `run()`, set `backend="python"`, `"rust"`, `"go"`, `"julia"` or `"mojo"`
to require an owner.
Explicit selection propagates absence and numerical refusal. Default `"auto"`
retains its NumPy fallback policy. Positive batches return independent finite
phases in `[0, 2*pi)` with positive zero, including rounded upper endpoints.
Public arrays reject boolean, textual and temporal aliases before conversion;
direct bridges also validate counts and their actual native resources.

See [the delay reference](upde_delay.md) for the exact recurrence, history
conventions, runtime requirements and current diagnostic comparison command.

::: scpn_phase_orchestrator.upde.delay
    options:
      skip_local_inventory: true

## Ott-Antonsen Mean-Field Reduction

Exact analytical reduction for globally-coupled Kuramoto with Lorentzian
frequency distribution. Reduces N-oscillator system to a single complex
ODE: dz/dt = -(Δ + iω₀)z + (K/2)(z - |z|²z).

Critical coupling K_c = 2Δ. Steady-state: R_ss = √(1 - 2Δ/K).
Used by the PredictiveSupervisor as a fast forward model for MPC
(O(1) computation vs O(N) for full simulation).

Direct Go, Julia, and Mojo Ott-Antonsen accelerator entrypoints share the
same scalar boundary before optional runtime loading: the complex order
parameter must lie inside the OA unit disk, Lorentzian width must be
non-negative, timestep and step count must be positive, and all scalar
controls must be finite non-boolean real values. Backend outputs are accepted
only when the returned complex state remains in the OA unit disk, `R` matches
`|z|`, and `psi` matches `atan2(Im(z), Re(z))`, preserving the physical
mean-field state contract across the polyglot chain.
The public dispatcher applies the same output contract to optional backend
returns before publishing `OAState`, so inconsistent `R`, inconsistent `psi`,
or boolean-alias scalar outputs fail closed instead of becoming mean-field
evidence. Empirical frequency samples reject boolean, complex, and
numeric-string aliases before Lorentzian fitting. The direct Rust runner uses
the same pre-coercion scalar-input contract as Go, Julia, and Mojo, while its
optional steady-state helper must return a finite real order parameter in
`[0, 1]` before publication.

**Detailed documentation:** [Ott-Antonsen Reduction — detailed reference](upde_reduction.md)

::: scpn_phase_orchestrator.upde.reduction
    options:
      skip_local_inventory: true

## Variational Free Energy Predictor

Implementation of Friston's Free Energy Principle mapped to Kuramoto
dynamics. Precision-weighted prediction error drives coupling updates;
KL divergence provides a complexity penalty. Online precision estimation
from the last 50 errors.

`VariationalPredictor.update()` advances its own state by `dt * omegas` and
corrects it by `g / (1 + g)` of the error, with `g = learning_rate * precision`.
A signal that rotates at the given frequencies is therefore followed without a
lasting error, and the correction cannot overshoot however high the precision
becomes. The reported free energy is the Gaussian negative log-likelihood
`sum(precision * error**2 - log(precision)) / 2` up to a constant; it falls below
zero where the prediction is good.

Includes `PredictionModel` (forward prediction with error injection)
and `VariationalPredictor` (FEP-Kuramoto correspondence).
Their public phase, frequency, predicted-state, observed-state, and precision
vectors reject boolean, complex, and numeric-string aliases before `float64`
conversion. Real numeric object arrays remain supported, and malformed array
protocol or conversion payloads are normalized to field-specific `ValueError`
failures before predictor state can mutate.

::: scpn_phase_orchestrator.upde.prediction

## Adjoint Gradient Computation

Finite-difference and JAX-autodiff gradients of the synchronization cost
(1 - R) with respect to the coupling matrix K_nm. Used for gradient-based
coupling optimization without the overhead of forward-mode differentiation.

Both paths validate a non-empty finite real phase vector, matching frequency
vector, square coupling and phase-lag matrices, and a zero self-coupling
diagonal before simulation or optional-backend import. Step counts must be
positive non-boolean integers. The finite-difference perturbation and JAX
timestep must be positive finite reals; finite-difference drive scalars must be
finite real values. Boolean, complex, and numeric-string array aliases fail
closed instead of being coerced by NumPy or JAX.

::: scpn_phase_orchestrator.upde.adjoint

## Order Parameters & Metrics

Kuramoto order parameter R (global coherence), PLV (pairwise phase-locking
value), and layer coherence (R for oscillator subsets). Optional Rust
acceleration.

Direct Go, Julia, and Mojo order-parameter entrypoints share the same typed
boundary before optional runtime loading: phase payloads must be one-dimensional
finite real vectors, PLV inputs must be equal-length phase vectors, and
layer-coherence indices must be unique in-range oscillator indices. Empty
zero-measure calls return the neutral value without loading an optional runtime:
`(0.0, 0.0)` for global order, `0.0` for PLV, and `0.0` for layer coherence.
Backend outputs are accepted only when physical: `R`, PLV, and layer coherence
must be finite values in `[0, 1]`, and mean phase must be finite before being
canonicalised to the public `[0, 2*pi)` convention. Public phase-vector inputs
and shared backend scalar outputs reject numeric-string aliases before float
coercion, so text cannot acquire numeric provenance at either publication
boundary. Mojo stdout remains an explicit text protocol and is parsed before
the shared typed scalar validator runs.

The release benchmark gate for this surface is:

```bash
python benchmarks/order_params_benchmark.py --parity-gate --sizes 64 --calls 1
```

It records Rust/Mojo/Julia/Go/Python status, timing, unavailable-toolchain
reasons, deterministic hashes, and tolerance-bounded parity against the forced
Python reference for global `R`, mean phase, PLV, and layer coherence. The
reference-suite snapshot exposes this gate as `order_parameter_polyglot`.
The public dispatcher applies the same scalar output contract to optional
backend returns before publication: order-parameter magnitudes, PLV, and layer
coherence must be finite real values in `[0, 1]`, with boolean aliases rejected
instead of widened to synthetic `0.0` or `1.0` evidence and numeric strings
rejected instead of converted into typed backend evidence.

::: scpn_phase_orchestrator.upde.order_params
    options:
      skip_local_inventory: true

::: scpn_phase_orchestrator.upde.metrics

## Phase-Amplitude Coupling (PAC)

Modulation index (MI) via Tort et al. 2010. Bins low-frequency phase,
computes mean high-frequency amplitude per bin, KL divergence from uniform.
Produces N×N PAC matrix: entry [i,j] = MI(phase_i, amplitude_j).
Direct Go, Julia, and Mojo PAC entrypoints now share the same typed boundary
before optional runtime loading: phase and amplitude payloads must be finite
real `float64` vectors, amplitudes must be non-negative, `n_bins` must be a
non-boolean integer of at least two, and matrix calls require exactly `T*N`
flattened phase and amplitude samples. Empty common MI windows return zero
without loading optional runtimes. Backend MI and pairwise PAC outputs are
accepted only when finite, correctly sized, and inside the physical `[0, 1]`
interval. Direct Mojo PAC output must contain exactly one scalar line for
modulation-index calls or exactly N×N scalar lines for matrix calls; blank,
non-finite, truncated, or overlong text output is rejected before public
assembly. The public PAC dispatcher applies the same output contract to
optional backend returns before exposing `modulation_index()` or `pac_matrix()`
results, so backend physics-contract faults fail closed instead of being
clipped into synthetic PAC evidence.
Central to neuroscience cross-frequency coupling analysis.

::: scpn_phase_orchestrator.upde.pac
    options:
      skip_local_inventory: true

## Envelope & Numerics

Amplitude envelope extraction and numerical integration utilities
(DP54 coefficients, error estimation, step size control).
The public envelope dispatcher validates optional backend RMS-envelope outputs
before publication: extracted envelopes must keep input cardinality, remain
finite, stay non-negative, and reject numeric-string aliases before coercion;
modulation-depth outputs must be finite scalars inside `[0, 1]` and reject
numeric-string aliases as well. Public amplitude/envelope inputs and `window`
share the same alias boundary. Loader/runtime failures still fall through to
the Python floor.
**Detailed documentation:** [Envelope (RMS) — detailed reference](upde_envelope.md)

::: scpn_phase_orchestrator.upde.envelope
    options:
      skip_local_inventory: true

::: scpn_phase_orchestrator.upde.numerics

## Coupling sweeps

Measures finite-horizon R(K) using independent seeded Euler trajectories.
The first R=0.1 upcrossing is a numerical classification, not a stability
certificate or pseudo-arclength continuation. See the [full API contract](upde_bifurcation.md).

**Two interfaces:**

- `trace_sync_transition()`: sweep R(K) over a range of coupling strengths
- `find_critical_coupling()`: binary search for the R=0.1 classification with a configurable interval tolerance

Both consumers accept a keyword-only `backend` name. Naming an unavailable
owner raises `ImportError` without fallback. Binary search assumes a monotone
finite-window response; its tolerance does not bound scientific error.

**Usage:**

```python
from scpn_phase_orchestrator.upde.bifurcation import (
    trace_sync_transition, find_critical_coupling,
)

# Sweep R(K) curve
diagram = trace_sync_transition(omegas, K_range=(0, 5), n_points=50)
print(f"Sampled R=0.1 crossing = {diagram.K_critical}")

# Interval search assuming a monotone finite-window response
Kc = find_critical_coupling(omegas, tol=0.05)
```

::: scpn_phase_orchestrator.upde.bifurcation
    options:
      skip_local_inventory: true

## Basin Stability

Reports the fraction of NumPy-seeded finite-horizon Euler trials meeting
an order-parameter threshold. It does not certify convergence or attraction-basin
volume. See the [full API contract](upde_basin_stability.md).

**Procedure:** Draw n_samples random phase configurations from [0, 2π)^N,
discard a finite transient, then average post-step R over the measurement
window. Classify with `R_final >= R_threshold`; S_B is the passing fraction.

`multi_basin_stability()` classifies outcomes at multiple R thresholds
to assess threshold sensitivity on the same trials; it does not identify attractors.

Optional Rust, Go, Julia, and Mojo backend outputs are validated before public
publication: each steady-state order-parameter scalar must be finite,
non-boolean, non-numeric-string, and inside `[0, 1]`. Public and direct
phase, frequency, flattened coupling, phase-lag, scalar-control, threshold,
and count inputs reject numeric-string aliases before float coercion.
Automatic selection may fall through the declared preference chain. An
unavailable named owner raises `ImportError`; numerical and output faults propagate.

**Usage:**

```python
from scpn_phase_orchestrator.upde.basin_stability import (
    basin_stability, multi_basin_stability,
)

result = basin_stability(omegas, knm, n_samples=1000)
print(f"S_B = {result.S_B:.3f} ({result.n_converged}/{result.n_samples})")

# Multi-threshold detection
results = multi_basin_stability(omegas, knm, R_thresholds=(0.3, 0.6, 0.8))
```

**References:** Menck et al. 2013, Nature Physics 9:89-92.

::: scpn_phase_orchestrator.upde.basin_stability
    options:
      skip_local_inventory: true
      members:
        - steady_state_r
        - basin_stability
        - multi_basin_stability

## Hypergraph (k-Body) Coupling Engine

Generalized k-body Kuramoto interactions via explicit hyperedge lists.
Extends beyond the simplicial engine's fixed 3-body coupling to arbitrary
k-body interactions for any k ≥ 2.

For a k-hyperedge {i₁, ..., iₖ}, the coupling on oscillator iₘ is:
σₖ · sin(Σ_{j≠m} θ_{iⱼ} - (k-1)·θ_{iₘ})

This generalizes:

- k=2: sin(θ_j - θ_i) — standard Kuramoto
- k=3: sin(θ_j + θ_k - 2θ_i) — simplicial
- k=4: sin(θ_j + θ_k + θ_l - 3θ_i) — quartic interaction

Supports mixed-order interactions: some edges pairwise, some 3-body,
some 4-body, in the same network.

Optional hypergraph backends are validated before their results publish:
returned phase vectors must keep oscillator cardinality, contain finite real
values, and remain in `[0, 2*pi)`. Loader/runtime unavailability can still fall
back to Python; malformed backend outputs raise instead of becoming simulation
evidence. Public phase, frequency, optional matrix, scalar, count, and
order-parameter inputs, direct backend vectors, index buffers, scalar controls,
and backend outputs reject numeric-string aliases before Python, NumPy, or
accelerator coercion.

**Usage:**

```python
from scpn_phase_orchestrator.upde.hypergraph import HypergraphEngine

eng = HypergraphEngine(n_oscillators=8, dt=0.01)
eng.add_all_to_all(order=3, strength=0.5)  # all 3-body edges
eng.add_edge((0, 1, 2, 3), strength=0.2)   # one 4-body edge

phases = eng.run(phases_init, omegas, n_steps=1000,
                 pairwise_knm=knm)  # combine with standard coupling
```

**References:** Tanaka & Aoyagi 2011, Phys. Rev. Lett. 106:224101;
Bick et al. 2023, Nat. Rev. Physics 5:307-317.
**Detailed documentation:** [Hypergraph (k-body) — detailed reference](upde_hypergraph.md)

::: scpn_phase_orchestrator.upde.hypergraph
    options:
      skip_local_inventory: true

## Strang Splitting Engine

Symmetric operator splitting: A(dt/2) → B(dt) → A(dt/2) where
A is exact rotation (ω·dt) and B is RK4 on coupling. Second-order
accurate, time-reversible, preserves symplectic structure approximately.

Direct Go, Julia, and Mojo Strang-splitting accelerator entrypoints share a
validated torus boundary before optional runtime loading: phase and frequency
vectors must be finite real one-dimensional `float64` arrays matching the
oscillator count; flattened pairwise coupling and phase-lag buffers must have
exactly `N*N` values; pairwise self-coupling `K_ii` must be zero; `zeta` and
`psi` must be finite controls; and direct accelerator `dt` plus `n_steps` must
be positive. Backend outputs must be finite torus phases in `[0, 2*pi)`, and
public state arrays, direct vectors/matrices, and backend outputs reject
numeric-string aliases before float coercion. Mojo stdout must contain exactly
one phase line per oscillator. The public `SplittingEngine` still supports
negative `dt` for reversibility checks by using the Python reference path
instead of direct optional accelerators.
**Detailed documentation:** [Strang Splitting — detailed reference](upde_splitting.md)

::: scpn_phase_orchestrator.upde.splitting
    options:
      skip_local_inventory: true

---

## Sparse Engine

`SparseUPDEEngine` implements the Kuramoto model using a CSR
(compressed sparse row) coupling matrix. This reduces memory from
`O(N^2)` dense coupling storage to `O(N + E)`, where `E` is the number
of active directed edge connections.

Choose CSR when the graph has few stored edges relative to `N^2`. Each derivative
evaluation takes `O(N + E)` work; integration stages, validation and buffer
copies add work with the same scaling. Node count alone does not establish a
crossover or a real-time capacity limit.

### Features

- **Scalability:** Uses CSR row pointers, column indices, coupling values,
  and phase-lag values so sparse topologies avoid dense `N x N` allocation.
- **FFI parity:** Offloads sparse integration to the Rust backend when
  `spo_kernel` is available, with Python fallback preserving the same shape,
  finite-value, phase-bounds, and adaptive-timestep contracts. Optional-Rust
  step/run output must remain inside `[0, 2*pi)`, and the backend `last_dt`
  must be positive and finite before the public diagnostic is updated.
- **Input validation:** Rejects malformed CSR row pointers, invalid oscillator
  indices, non-finite phase/frequency/coupling arrays, unsupported methods,
  and malformed optional-backend outputs before downstream workflows consume
  the result.

### CSR buffer ownership and timestep diagnostics

The public Python engine validates the CSR topology and copies strided inputs
into contiguous arrays before native calls. The installed Rust binding snapshots
phases, frequencies, row pointers, column indices and lags before requesting a
mutable borrow of coupling values. Inputs may share storage with coupling;
frequency and lag snapshots retain their entry-time values throughout a native
`run()` even when direct native plasticity updates the original coupling.

Native coupling must be writable and contiguous. Readonly coupling raises
`ValueError`; the NumPy-only engine accepts it without mutation. Use a writable
`knm_values.copy()` for admission in either environment. Native refusals propagate
rather than triggering a fallback. This public refusal applies when contiguous
float64 coupling passes through without a copy; dtype conversion or a strided
copy can instead create a writable native buffer and leave the original array
untouched. Direct native calls also refuse strided required buffers. Public `run(..., n_steps=0)` validates the input and returns a
copy without advancing either solver.

The native `order_parameter()` reads cached derivative-stage phases:
Euler retains the input of its final substep, RK4 its final k4 stage, and RK45
its final y5 stage before wrapping. Compute the order parameter from the
returned phase vector when it must describe that wrapped output.
Integer phase, frequency, coupling and lag inputs are converted to float64
before integration in both environments; unsigned and narrow integer
subtraction therefore follows the real-valued phase equation.

Public Python construction leaves coupling plasticity disabled. The direct
`spo_kernel.PySparseUPDEStepper` exposes `set_plasticity()` and
`disable_plasticity()`; this is a distinct capability, not a public Python setter.
`last_dt` is the configured timestep for Euler/RK4 and the proposal for the next
substep for RK45, never longer than the configured timestep. Every call covers
the configured timestep.
Both actual environments reject nonfinite output, malformed out-of-torus
results, and nonpositive/nonfinite adaptive proposals. Producers canonicalise
a rounded upper remainder and signed zero to positive zero, retaining interior
phases. Finite input alone cannot prevent overflow or underflow. A numerical
phase-computation refusal retains caller phases and the pre-step native/public proposal;
the same solver can accept subsequent valid input. The public proposal keeps
its pre-call value on a failed run, but native steps accepted before a later
refusal are not rewound. The native buffer-refusal recovery above remains.
An invalid native adaptive diagnostic, such as a proposal underflowing to zero,
is a separate refusal: the public diagnostic is retained, but reconstruct the
native solver with suitable controls before retrying that case.

[The Rust FFI guide](../../guide/rust_ffi.md#sparse-stepper-buffer-ownership)
records current sparse diagnostic workloads and the scope of their timings.

::: scpn_phase_orchestrator.upde.sparse_engine

---

## Cellular Sheaf Engine

`SheafUPDEEngine` extends the Kuramoto model from scalar phases to
**multi-dimensional phase vectors**. This implements a cellular-sheaf model of
synchronization.

Instead of a single phase $\theta_i$, each oscillator maintains a vector
$\vec{\theta}_i \in \mathbb{R}^D$. The scalar coupling $K_{ij}$ is replaced by
a restriction map—a block matrix $B_{ij} \in \mathbb{R}^{D \times D}$ that
maps the phase space of node $j$ into the reference frame of node $i$.

$$
\dot{\theta}_{i,d} = \omega_{i,d} +
\sum_j \sum_k B_{ij}^{dk} \sin(\theta_{j,k} - \theta_{i,d}) +
\zeta \sin(\Psi_d - \theta_{i,d})
$$

### Features

- **Cross-frequency coupling:** Dimension $k$ on node $j$ can directly drive
  dimension $d$ on node $i$ through off-diagonal elements of $B_{ij}$.
- **Structured topology:** Models opinion dynamics, multimodal synchronization,
  and anisotropic structural constraints natively.
- **Rust parity:** Uses `PySheafUPDEStepper` when available while preserving the
  same public state-shape, numeric-type, finiteness, and torus-domain contracts.
- **Fail-closed arrays:** Phase, frequency, restriction-map, and drive-target
  arrays reject boolean, complex, temporal, and numeric-string aliases before
  conversion. Finite real integer, floating, and numeric-object arrays are
  converted to contiguous float64 storage with the documented tensor shapes.
- **Fail-closed publication:** Rust output must be a finite real flattened
  `N * D` torus state, and its adaptive timestep must be positive and finite.
  A zero-step run returns a validated independent copy without backend dispatch.

### Elapsed time and refusal recovery

Every successful `step()` advances the complete configured `dt`; a positive
`run(..., n_steps)` advances `n_steps * dt`. RK45 uses Dormand–Prince 5/4 with
the maximum component error scaled by `atol + rtol * max(abs(theta), abs(y5))`.
Both tolerances must be positive and finite, with `rtol >= atol` for RK45.
`last_dt` is the next adaptive substep proposal, bounded by the configured outer
interval. Fixed methods report the configured timestep. Adaptive substeps never
change the elapsed time represented by a public call.
Batch counts are non-boolean integers in the native u64 range in both runtimes.
Each adaptive interval refuses after 64 consecutive rejected proposals or
100,000 attempts, preserving the published state when that work limit is reached.

Results are independent `(N, D)` float64 arrays in `[0, 2*pi)`. Zero-step runs
validate all inputs and preserve finite unwrapped input phases in the copy.
Rounded upper torus endpoints map to the equivalent `0.0`, allowing finite
near-zero phases and negative frequency crossings to advance normally.
Invalid controls, shapes, source types, non-finite arithmetic,
or inability to make adaptive progress refuse. A failed step or batch
preserves all caller inputs and the pre-call `last_dt`, including failures after
an earlier valid interval. The same instance can subsequently integrate valid
inputs.

The direct native `PySheafUPDEStepper` accepts one-dimensional contiguous float64
readonly arrays: phases/frequencies have `N * D` entries, restriction maps have
`N * N * D * D` entries in `(i, j, d, k)` order, and `psi` has `D` entries.
Shared readonly storage is permitted; returned arrays own independent storage.
Counts reject boolean aliases and overflowing geometry; `n_substeps` is a
positive u32 count partitioning each outer interval. The public Python engine
uses one configured substep and accepts strided arrays by copying them.

Only Python and its PyO3/Rust counterpart implement this solver; the scalar
engine's Go, Julia, Mojo and WebGPU dispatch chain does not apply. Reproduce
seeded equation and timing diagnostics with `python -m benchmarks.sheaf_benchmark`.
See [the recorded local diagnostics](../data/sheaf_benchmark_2026-09-30.json) for
both actual runtime environments and all three methods. These shared-host
measurements do not establish production latency or a causal speedup.

::: scpn_phase_orchestrator.upde.sheaf_engine

## Time-varying natural frequencies

`UPDEEngine` now accepts configured fixed or callable natural frequencies via
`omega=`. If a call omits the `omegas` argument, the engine resolves the
configured source at the current outer-step time and stores the resolved vector
in `omega_current`. Callable schedules are materialised as finite `(steps, n)`
matrices and dispatched through the Rust, Go, Julia, Mojo, or Python schedule
runner when available.

Use this for drifting oscillators, moving-agent frequency shifts, chirps,
thermal detuning, and Doppler preparation. The detailed contract is documented
in [UPDE — Time-varying omega](upde_time_varying_omega.md).

## PHA-C.2 Doppler-corrected UPDE

`DopplerEngine` adds graph-weighted relative-velocity detuning before each
UPDE outer step. It consumes the PHA-C.5 `omega(t)` schedule contract and is
used when phase locking depends on moving oscillators rather than fixed natural
frequencies, such as counter-propagating plasmoids, mobile acoustic clocks,
robot/sensor swarms, and moving-grid assets.

See [UPDE — Doppler Engine](upde_doppler.md) for the mathematical contract,
scalar/vector velocity handling, backend parity surface, and Mach-1
counter-propagating acceptance scenario.

## PHA-C formal proof-obligation bridge

`PHACKinematicProofObligation` projects a verified end-to-end PHA-C acceptance
record into fixed-point Lean obligations for `SPOFormal.Kinematic` and
`SPOFormal.Continuous`. The manifest is review-only and non-actuating: it
binds the accepted timeline hash, acceptance hash, spatial merge-window
tolerance, phase tolerance, time-step units, horizon-time units, Gronwall
budget trace, continuous horizon-drive budget, and certificate theorem names.

Predictive downstream consumers can now supply both
`relative_velocity_step_bound_m`, `coupling_residual_step_bound_m`, and
`phase_drift_bound_rad` when building the obligation. The residual bound is
recorded separately as `configured_coupling_residual_step_bound_units`, then
combined with the observed moving-frame kinematic residual before the sampled
residual rate, discrete drive bound, and continuous drive bound are accepted.
The phase drift bound is recorded separately as
`configured_phase_drift_bound_units`, then added to observed phase dispersion
before the phase margin is accepted. The manifest now also names the Lean
`PhaseBudgetBounds.budgetCertificate` predicate and
`phase_budget_certificate_discharges_phase_lock` theorem for that phase budget.
The `phase_budget_discharged` field must replay that theorem condition exactly
before the combined proof obligation can discharge. This keeps FRC or MIF
specialisations from hiding residual uncertainty inside the relative-velocity
term or phase uncertainty inside replay dispersion.

The same manifest now records the Lean
`KinematicBounds.acceptanceCertificate` predicate and
`acceptance_certificate_discharges_runtime_preconditions` theorem. The
`acceptance_certificate_discharged` field is recomputed from the spatial
Gronwall margin, phase-budget discharge, and moving-frame equation replay
certificate before the manifest hash is accepted.

::: scpn_phase_orchestrator.upde.pha_c_formal_obligation
