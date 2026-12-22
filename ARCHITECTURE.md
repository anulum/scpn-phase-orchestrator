# Architecture

## Overview

SCPN Phase Orchestrator is a domain-agnostic synchronisation-analysis toolkit
with a review-only control-proposal surface. It represents hierarchical
oscillator systems via Kuramoto/UPDE dynamics with a Rust-accelerated kernel and
an optional JAX differentiable backend.

> The detailed, per-subsystem architecture map (inputs/outputs, processing
> models, backend wiring, interface contracts, cross-repo wire formats, and
> honest scope boundaries) lives under [`docs/architecture/`](docs/architecture/).
> This file is the high-level summary.

## Pipeline

```text
Domain YAML ──► Binding Loader ──► Validator
                                      │
                     ┌────────────────┘
                     ▼
              Oscillator Extractors (P / I / S)
                     │
                     ▼
         ┌── UPDE Engine (14–15 variants) ────────┐
         │   Kuramoto, Stuart-Landau, Inertial,   │
         │   Market, Swarmalator, Stochastic,     │
         │   Geometric, Delay, Simplicial,        │
         │   Splitting, Hypergraph, Sparse/Sheaf  │
         │   + Ott-Antonsen mean-field reduction  │
         └────────────┬───────────────────────────┘
                      │
        ┌─────────────┼─────────────┐
        ▼             ▼             ▼
  Coupling Builder  Imprint Model  Geometry Prior
  (Hodge, TE,       (history-dep)  (constraints,
   plasticity)                      spectral)
        │             │             │
        └─────────────┼─────────────┘
                      ▼
              Monitor Array (30 observers + STL)
              ├── Boundary Observer
              ├── Coherence / Order Parameter
              ├── Chimera Detection
              ├── EVS (Entrainment Verification)
              ├── PID (Redundancy/Synergy)
              ├── Lyapunov Exponent
              ├── Entropy Production
              ├── Winding Number
              ├── ITPC, PAC, Transfer Entropy
              ├── Sleep Staging, NPE
              └── STL Runtime Monitor
                      │
                      ▼
              Regime Manager
              (Petri net FSM + hysteresis)
                      │
                      ▼
              Supervisor Policy
              (compound DSL rules + MPC)
                      │
                      ▼
              Actuation Mapper
              (constraint projection)
                      │
                      ▼
              Audit Logger
              (SHA256-chained JSONL)
```

### Parallel Track: Differentiable Backend (nn/)

```text
JAX/Equinox ─► KuramotoLayer / StuartLandauLayer
               ├── Simplicial 3-body
               ├── BOLD hemodynamic model
               ├── Reservoir computing
               ├── UDE-Kuramoto (physics + neural residual)
               ├── Inverse pipeline (data → K, ω)
               ├── OIM (graph coloring)
               └── SAF spectral loss
```

All `nn/` functions are JIT-compilable, vmap-compatible, and fully
differentiable. GPU acceleration via `jax[cuda12]`.

## Module Map

### Core Pipeline

| Module | Purpose | Key Types |
|--------|---------|-----------|
| `binding/` | YAML/JSON spec loading, validation | `BindingSpec`, `OscillatorFamily` |
| `oscillators/` | Signal→phase extraction (P/I/S channels) | `PhaseExtractor`, `PhaseState` |
| `coupling/` | K_nm matrix construction, adaptation, analysis | `CouplingBuilder`, `KnmMatrix` |
| `upde/` | Phase ODE integration (14–15 engine variants) | `UPDEEngine`, `SparseUPDEEngine`, `StuartLandauEngine` |
| `imprint/` | History-dependent coupling modulation | `ImprintState`, `ImprintUpdate` |
| `drivers/` | External forcing (P/I/S channels) | `PhysicalDriver`, `SymbolicDriver` |
| `monitor/` | 30 dynamical observers + STL runtime monitor | `BoundaryObserver`, `ChimeraDetector` |
| `supervisor/` | Regime FSM + policy engine + AI | `RegimeManager`, `ActiveInferenceAgent`, `SupervisorPolicy` |
| `actuation/` | Control output mapping with constraints | `ActuationMapper`, `ConstraintProjection` |
| `audit/` | Deterministic audit trail + replay | `AuditLogger`, `ReplayEngine` |

### UPDE Engines (upde/)

| Engine | Module | Domain |
|--------|--------|--------|
| Standard Kuramoto | `engine.py` | General coupled oscillators |
| Stuart-Landau | `stuart_landau.py` | Phase + amplitude, Hopf bifurcation |
| Inertial (2nd order) | `inertial.py` | Power grid swing equations |
| Market | `market.py` | Financial regime detection |
| Swarmalator | `swarmalator.py` | Spatial + phase coupling |
| Stochastic | `stochastic.py` | Euler-Maruyama, optimal noise D* |
| Geometric | `geometric.py` | Torus-preserving symplectic integrator |
| Delay | `delay.py` | Time-delayed coupling |
| Simplicial | `simplicial.py` | 3-body higher-order interactions |
| Ott-Antonsen | `reduction.py` | O(1) mean-field forward model |
| Variational FEP | `prediction.py` | Free Energy Principle predictor |
| Adjoint | `adjoint.py` | Gradient computation for K optimization |

Supporting: `order_params.py`, `pac.py`, `envelope.py`, `numerics.py`, `metrics.py`, `splitting.py`, `jax_engine.py`

### Coupling Subsystem (coupling/)

| Module | Purpose |
|--------|---------|
| `knm.py` | K_nm matrix construction |
| `geometry_constraints.py` | Spatial coupling constraints |
| `templates.py` | Pre-configured topologies (all-to-all, ring, small-world) |
| `hodge.py` | Hodge decomposition (gradient/curl/harmonic) |
| `plasticity.py` | Three-factor Hebbian adaptation |
| `te_adaptive.py` | Transfer entropy causal coupling |
| `connectome.py` | HCP-inspired brain coupling matrices |
| `lags.py` | Phase lag estimation |
| `spectral.py` | Spectral analysis of coupling |
| `ei_balance.py` | Excitatory/inhibitory balance |
| `prior.py` | Coupling priors |

### Monitor Array (monitor/)

| Monitor | Module | Detects |
|---------|--------|---------|
| Boundary Observer | `boundaries.py` | Safety/performance limit crossings |
| Coherence | `coherence.py` | Order parameter R tracking |
| Chimera Detection | `chimera.py` | Coexistent coherent/incoherent clusters |
| EVS | `evs.py` | Entrainment verification (3-criterion) |
| PID | `pid.py` | Information redundancy/synergy |
| Lyapunov | `lyapunov.py` | Chaos vs stability (λ exponent) |
| Entropy Production | `entropy_prod.py` | Thermodynamic irreversibility |
| Winding Number | `winding.py` | Topological phase wrapping |
| ITPC | `itpc.py` | Inter-trial phase coherence |
| Transfer Entropy | `transfer_entropy.py` | Directed causal information flow |
| Sleep Staging | `sleep_staging.py` | AASM sleep stage classification |
| NPE | `npe.py` | Normalised persistent entropy (topological, H₀) |
| Psychedelic Sim | `psychedelic.py` | Entropy surge simulation |
| STL Runtime | `stl.py` | Signal Temporal Logic safety monitor |
| Session Start | `session_start.py` | Startup coherence gate |

PGBO lives in `ssgf/pgbo.py`, not under `monitor/`; it is part of the
self-stabilising gauge-field closure layer.

### Differentiable Backend (nn/)

| Module | Purpose |
|--------|---------|
| `functional.py` | Pure JAX Kuramoto/Stuart-Landau/simplicial functions |
| `kuramoto_layer.py` | Equinox module, learnable K and ω |
| `stuart_landau_layer.py` | Phase + amplitude equinox module |
| `bold.py` | Balloon-Windkessel BOLD generator |
| `reservoir.py` | Kuramoto reservoir computing |
| `ude.py` | Physics + neural residual (UDE) |
| `inverse.py` | Gradient-based coupling inference |
| `oim.py` | Oscillator Ising machine |

### Extended Modules

| Module | Purpose | Key Types |
|--------|---------|-----------|
| `ssgf/` | Self-Stabilizing Gauge Field framework | `CarrierField`, `FreEnergyMinimizer`, `TCBO`, `PGBO` |
| `autotune/` | Auto-calibration pipeline | `FrequencyID`, `CouplingEstimation` |
| `visualization/` | D3 network graph, Three.js torus | `NetworkGraph`, `TorusViz` |
| `reporting/` | Matplotlib coherence plots | `CoherencePlot` |
| `adapters/` | ecosystem, hardware, and protocol bridges (OTel, SCPN siblings, Modbus/OPC-UA/MQTT, BrainFlow) — opt-in, not wired into the core loop | `OTelExporter`, `FusionCoreBridge` |
| `apps/queuewaves/` | Cascade failure detector (FastAPI) | `QueueWavesConfig`, `PhaseComputePipeline` |
| `grpc_gen/` | Protocol buffer stubs | gRPC streaming service |

### Top-Level Modules

| Module | Purpose |
|--------|---------|
| `runtime/cli/` | `spo` command entry point (package, ~15 command modules + a plugins group) |
| `runtime/server.py` | FastAPI REST endpoints |
| `runtime/server_grpc.py` | Async gRPC streaming service |
| `api.py` | Public library API (`Orchestrator`, `evaluate_binding_spec`) |
| `exceptions.py` | `SPOError` hierarchy |
| `_compat.py` | Rust/Python compatibility (`HAS_RUST`, `TWO_PI`) |
| `_json_input.py` | JSON from outside the process, with depth and digit limits |

## Rust Kernel (`spo-kernel/`)

| Crate | Purpose | Modules |
|-------|---------|---------|
| `spo-types` | Shared config and state types | 4 |
| `spo-engine` | UPDE integration, coupling, monitors, SSGF, autotune | 53 |
| `spo-oscillators` | Phase extraction (P/I/S channels) | 5 |
| `spo-supervisor` | Regime manager, policy, coherence, projector (built; not yet bound from Python) | 6 |
| `spo-ffi` | PyO3 bindings exposing Rust engine to Python | 1 (cdylib) |
| `spo-wasm` | Standalone browser/edge Kuramoto stepper (`wasm-bindgen`) | 1 |

A non-Rust `spo-fpga/` directory holds a Verilog Kuramoto core
(`kuramoto_core.v`, Zynq-7020 target; unsynthesised).

The `spo-engine` crate contains 53 modules spanning UPDE integration
(14–15 engine variants + order params + envelope + splitting + reduction),
coupling (plasticity, TE adaptive, prior, connectome, spectral, Hodge),
monitors (sleep staging, EVS, chimera, Lyapunov, entropy production),
SSGF (carrier, ethical, costs), and autotune (SINDy, coupling estimation,
phase extraction, frequency identification).

Python auto-delegates to Rust when `spo_kernel` is importable via the
`_HAS_RUST` pattern. Pure-Python fallback ensures the package works
without the native extension. Two modules (phase_extract, coupling_est)
have Rust auto-select disabled because LAPACK/FFT outperforms the
current Rust implementation.

## Data Flow

1. **Binding**: YAML domainpack parsed → `BindingSpec` validated
2. **Build**: Coupling matrix K_nm, geometry constraints, imprint model constructed
3. **Step loop**: `UPDEEngine.step()` integrates phases via RK4/RK45
4. **Observe**: Monitor array evaluates all active observers
5. **Decide**: `RegimeManager` transitions regime; `SupervisorPolicy` fires rules
6. **Act**: `ActuationMapper` maps policy actions to knob adjustments
7. **Record**: `AuditLogger` appends step to JSONL with SHA256 chain
8. **Adapt** (optional): Plasticity/TE updates coupling; MPC predicts via OA reduction

## Three-Channel Model

- **P (Physical)**: Continuous waveforms → Hilbert transform → instantaneous phase
- **I (Informational)**: Discrete events → inter-event intervals → phase mapping
- **S (Symbolic)**: State sequences → ring/graph topology → phase assignment

## Extractor Type System

Domainpacks declare `extractor_type` using channel aliases (`physical`,
`informational`, `symbolic`) or algorithm names (`hilbert`, `event`, `ring`,
`graph`, `wavelet`, `zero_crossing`). The loader resolves aliases to their
default algorithm at parse time.

## Internal Class Hierarchies

### Oscillator Extractors

```text
PhaseExtractor (ABC)
├── PhysicalExtractor      # Hilbert, wavelet ridge, zero-crossing
├── InformationalExtractor # Inter-event interval, queue depth
└── SymbolicExtractor      # Ring mapping, graph embedding
```

Each extractor produces `list[PhaseState]` from raw signal + sample rate.
Quality scoring is per-extractor (SNR-aware for P, regularity-aware for I,
entropy-aware for S).

### UPDE Engine Family

```text
UPDEEngine              # Standard Kuramoto (Euler/RK4/RK45)
├── rust: PyUPDEStepper # Rust-accelerated (auto-delegated when available)
StuartLandauEngine      # Phase + amplitude (Hopf bifurcation)
├── rust: PyStuartLandauStepper
InertialKuramotoEngine  # 2nd-order swing equation (RK4)
SwarmalatorEngine       # Spatial + phase coupling
SimplicialEngine        # Higher-order 3-body interactions
TorusEngine             # Geometric integrator on T^N
DelayEngine             # Time-delayed coupling (ring buffer)
StochasticInjector      # Euler-Maruyama noise layer (composable)
OttAntonsenReduction    # O(1) mean-field (not a stepper, a predictor)
```

All engines share the interface: `step(phases, omegas, knm, ...) → new_phases`.
The Rust kernel provides drop-in replacements for UPDEEngine and StuartLandauEngine.

The dense `PyUPDEStepper` buffer boundary lives in
`spo-kernel/crates/spo-ffi/src/upde_stepper.rs`, registered by the FFI façade.
Readonly inputs are snapshotted before mutable coupling is borrowed, so shared
NumPy views do not conflict with native plasticity writeback. The separate
moving-frame call retains readonly coupling. See
[the dense storage contract](docs/reference/api/upde.md#shared-numpy-storage).

### Supervisor Stack

```text
RegimeManager
├── evaluate(UPDEState, BoundaryState) → Regime
├── transition(Regime) → Regime  [with cooldown + hysteresis]
└── force_transition(Regime)     [bypass safety]

SupervisorPolicy
├── PolicyRule[]                  [condition → action]
└── PolicyEngine.decide()        [priority-ordered evaluation]

PredictiveSupervisor (MPC)
├── predict() → Prediction       [OA forward model]
└── decide() → ControlAction[]   [pre-emptive action]

PetriNetFSM
├── Place[] + Transition[] + Arc[]
├── Marking (token state)
└── fire(transition)              [guarded token flow]
```

### SSGF Closure Loop

```text
GeometryCarrier
├── z (latent vector)
├── decode(z) → W (coupling matrix via softplus decoder)
└── update(cost, cost_fn) → SSGFState [finite-difference gradient on z]

CyberneticClosure
├── step(phases) → (W, ClosureState)
│   1. decode current z → W_before
│   2. compute SSGF costs (c1_sync, c2_spectral, c3_sparsity, c4_symmetry)
│   3. gradient descent on z via cost_fn
│   4. decode new z → W_after
└── run(phases, n_steps) → (W_final, history)
```

### Monitor → Supervisor Data Flow

```text
                     ┌─── BoundaryState ───┐
                     │                     │
phases, knm ──► Monitor Array             ▼
                │                   RegimeManager
                ├── R, psi              │
                ├── chimera_index       ▼
                ├── Lyapunov λ    SupervisorPolicy
                ├── entropy_prod        │
                ├── winding_num         ▼
                ├── TE matrix     ControlAction[]
                ├── NPE                 │
                ├── ITPC                ▼
                └── EVS           ActuationMapper
                                        │
                    UPDEState ◄──────────┘
                        │          ActionProjector
                        ▼          (rate limit + clamp)
                  Audit Logger            │
                  (SHA256 chain)          ▼
                                    knm_new, zeta_new
                                    (fed back to engine)
```

## Deployment Targets

- **CLI**: `spo run`, `spo validate`, `spo replay`, `spo scaffold`
- **Library**: `pip install scpn-phase-orchestrator` (pure Python or with Rust extension)
- **QueueWaves**: `spo queuewaves serve` (FastAPI + WebSocket)
- **Docker**: `docker build -t spo .` / Helm chart for Kubernetes
- **JAX GPU**: `pip install scpn-phase-orchestrator[nn]` + `jax[cuda12]`
- **FPGA**: Verilog `kuramoto_core.v` targeting Zynq-7020 (16-oscillator
  research artefact; no field latency guarantee)
- **WebAssembly**: Browser-based Kuramoto visualization via `spo-wasm` crate
- **gRPC**: Async streaming service for real-time phase telemetry
