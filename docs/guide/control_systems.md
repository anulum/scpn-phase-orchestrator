# Control Systems

SPO adds a supervision layer over coupled-oscillator dynamics that emits
review-only control *proposals*; TVB, neurolib, Brian2, and NEST are
simulate-and-observe libraries. SPO does not close a control loop on hardware.

## Model-Predictive Controller (MPC)

Predicts R trajectory 10 steps ahead using the Ott-Antonsen mean-field
reduction as a fast forward model. Acts BEFORE degradation, not after.
Detects divergence and reverts to reactive control as fallback.

```python
import numpy as np

from scpn_phase_orchestrator.monitor.boundaries import BoundaryState
from scpn_phase_orchestrator.supervisor.predictive import PredictiveSupervisor
from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState

n = 16
rng = np.random.default_rng(0)
phases = rng.vonmises(0.0, 1.8, n) % (2.0 * np.pi)
omegas = rng.normal(1.0, 6.0, n)  # a wide spread drives the phases apart
knm = np.full((n, n), 0.01)  # weak: the engine sums over the neighbours
np.fill_diagonal(knm, 0.0)
alpha = np.zeros((n, n))

supervisor = PredictiveSupervisor(n, dt=0.01, horizon=10)
prediction = supervisor.predict(phases, omegas, knm, alpha)
r_now = prediction.R_predicted[0]
state = UPDEState(
    layers=[LayerState(R=r_now, psi=0.0)],
    cross_layer_alignment=np.eye(1),
    stability_proxy=r_now,
    regime_id="nominal",
)
actions = supervisor.decide(phases, omegas, knm, alpha, state, BoundaryState())
for action in actions:
    print(action.knob, action.value, action.justification)
```

::: scpn_phase_orchestrator.supervisor.predictive
    options:
      skip_local_inventory: true

## Regime Manager

Finite state machine for synchronization regimes with hysteresis.
States: NOMINAL, DEGRADED, CRITICAL. Transitions based on R thresholds
with configurable hysteresis bands to prevent oscillation between states.

::: scpn_phase_orchestrator.supervisor.regimes
    options:
      skip_local_inventory: true

## Petri Net State Machine

Formal Petri net FSM with guard conditions and token counts. At most one
transition fires per step, the first enabled one in the given order. The net can
be exported for the model checkers PRISM and TLC.

```python
from scpn_phase_orchestrator.supervisor.petri_net import (
    Arc,
    Guard,
    Marking,
    PetriNet,
    Place,
    Transition,
)

net = PetriNet(
    places=[Place("nominal"), Place("critical")],
    transitions=[
        Transition(
            "degrade",
            inputs=[Arc("nominal")],
            outputs=[Arc("critical")],
            guard=Guard("R", "<", 0.3),
        )
    ],
)
marking, fired = net.step(Marking(tokens={"nominal": 1}), {"R": 0.2})
```

::: scpn_phase_orchestrator.supervisor.petri_net
    options:
      skip_local_inventory: true

## Policy Engine

Rule-based policy evaluation for supervisor actions. Rules define
conditions (R thresholds, boundary violations) and actions (coupling
boost, frequency adjustment, external drive).

::: scpn_phase_orchestrator.supervisor.policy
    options:
      skip_local_inventory: true

## Three-Factor Hebbian Plasticity

Coupling adaptation rule: K_ij += lr × eligibility × modulator × gate.

1. **Eligibility**: cos(θ_j - θ_i) — pairwise Hebbian trace
2. **Modulator**: scalar neuromodulatory signal from L16 director
3. **Phase gate**: Boolean from topological-integration gate

Grounded in Friston 2005 on free energy and synaptic plasticity.

::: scpn_phase_orchestrator.coupling.plasticity
    options:
      skip_local_inventory: true

## Transfer Entropy Adaptive Coupling

K_ij(t+1) = (1-decay)·K_ij(t) + lr·TE(i→j)

Unlike symmetric Hebbian learning, transfer entropy breaks symmetry
to detect causal direction. Coupling adapts based on directed
information flow (Lizier 2012).

::: scpn_phase_orchestrator.coupling.te_adaptive
    options:
      skip_local_inventory: true

## Audit Trail with Deterministic Replay

SHA256-chained JSONL audit log with per-step regime, R values,
actions, and coupling state. Enables deterministic replay and
cryptographic verification of simulation reproducibility.

::: scpn_phase_orchestrator.audit

## What makes this closed-loop in production

Most oscillator libraries expose observability but stop before actuation.
SPO’s control surface pushes into action selection with three constraints in the
same loop:

- **Prediction:** expected coherence trend via MPC proxy.
- **Safety:** regime and evidence checks before promotion.
- **Governance:** audit-ready proposal records for every non-trivial action.

This changes operational posture from “watch and decide” to
“predict-then-verify-then-act” under explicit constraints.

## Operator operating model

For day-to-day deployment, teams typically configure:

1. A baseline monitor that maps `R` and `chimera_index` to supervisory inputs.
2. A policy layer with conservative defaults.
3. A Petri-NET-safe transition set for state changes.
4. An audit sink that captures state transitions and proposal rationale.

That model keeps tuning sessions reviewable and supports post-incident replay
without manual reconstruction of transient state.

## Stability and rollback behavior

Because state transitions are explicit and regime-gated, operators can define clear
rollback boundaries: if coherence drops or monitor evidence regresses after an action,
policy proposals can be bounded and reverted before the next control cycle.

## Operational placement in closed-loop projects

Use this page when the target outcome is a stable control loop, not just a
monitoring dashboard. The control stack in this repository is built in layers:

- prediction: MPC and monitors produce a near-term risk estimate,
- policy and regime selection: Petri-Net and policy DSL select candidate actions,
- constraint application: projector, boundaries, and imprint constraints limit
  per-cycle movement,
- governance: audit logging and replay preserve every non-trivial change.

A common rollout order is:

1. choose monitor set (`R`, `PLV`, boundary metrics),
2. define objectives and regime thresholds,
3. dry-run policy and projection limits,
4. replay the same sequence with fixed seeds,
5. promote only when both expected and observed lock metrics match the decision
   gate.

Keep this page as a production entry for teams that need a predictable control
path after data onboarding and domain calibration.

## Control posture and evidence contract

Every production setup using this page should keep three artifacts versioned:

- policy definition files (rules, cooldowns, caps),
- latest audit configuration and lockfile choice,
- baseline replay traces from the last accepted tuning cycle.

That set is what allows an operator to compare one control action against
history and answer whether the action improved or degraded the system trajectory.

The supervisor surfaces are intentionally split into prediction, policy, and
governance layers. If one layer is changed, replay the full sequence before
promotion so you can isolate the effect of that change without mixing it with
backend or extractor drift.
