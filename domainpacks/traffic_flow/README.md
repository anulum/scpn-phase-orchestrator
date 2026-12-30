# Traffic Flow Domainpack

Maps urban traffic signal coordination to SPO's Kuramoto/UPDE framework.

## Why Kuramoto Fits This Domain

Traffic signal coordination IS phase synchronisation.  Each signalised
intersection cycles with a period (~90 s), and offset-based green wave
coordination aligns phase differences between adjacent signals.
Gershenson & Rosenblueth (2012) showed self-organising traffic lights
converge via coupled-oscillator dynamics.

## Layers

| Layer | Oscillators | Channel | Cycle | Purpose |
|-------|------------|---------|-------|---------|
| intersection | 3 | P (hilbert) | ~90 s | Signal phase, queue, pedestrian |
| corridor | 3 | P (hilbert) | ~5 min | Green wave, travel time, bus priority |
| network | 2 | I (event) | ~15 min | Area flow, congestion index |
| demand | 2 | I (event) | ~1 h | Commuter, freight patterns |

## Boundaries

- **queue_overflow**: < 50 vehicles (hard) -- intersection capacity
- **travel_time**: < 300 s (soft) -- corridor level of service
- **pedestrian_wait**: < 120 s (soft) -- ADA compliance

## Actuators

| Actuator | Knob | Physical Meaning |
|----------|------|-----------------|
| cycle_length | K | Signal coordination coupling |
| offset | zeta | Green wave drive |
| split | alpha | Phase split at intersections |
| metering | Psi | Ramp metering target |

## Value-Alignment Guard

Every run refuses an action outside the bounds of `value_alignment`. The score and
the fallback below belong to a review of candidate actions.

The binding spec includes a `value_alignment` template for review-time traffic
signal actuation checks. It bounds cycle-coupling, green-wave offset drive,
intersection split changes, and metering target changes, then falls back to an
offset hold when a candidate action exceeds those priors.

This template is for simulation, replay, and policy review. It is not a live
traffic-controller safety system.

## Imprint

Signal controller timing drift and road surface degradation accumulate
over weeks-months, modulating both coupling strength and phase lag.

## Scenario

200 steps: free-flow -> morning rush (demand spike) -> queue spillback ->
adaptive signal control -> green wave recovery.

## Topology Adaptation Demo

`topology_adaptation_demo.py` demonstrates transfer-entropy-supported
higher-order topology mutation for signal coordination. The demo builds a
pairwise support matrix from deterministic corridor phase histories, applies a
`TopologyMutationPolicy` with a pairwise support floor, and emits an audit
payload for newly proposed 2-simplices. It also evaluates the proposal with
`LyapunovGuard` so the demo records before/after energy, basin status, and the
mutation energy delta.

Run it with:

```bash
PYTHONPATH=src python domainpacks/traffic_flow/topology_adaptation_demo.py
```

The output includes transfer-entropy support counts, the mutation policy,
Lyapunov validation evidence, and the supervisor topology audit record.

## Causal Attribution Demo

`causal_attribution_demo.py` compares a no-action corridor spillback rollout
against a bounded signal-cycle coupling candidate. The output includes both
counterfactual trajectories and a compact causal attribution record.

Run it with:

```bash
PYTHONPATH=src python domainpacks/traffic_flow/causal_attribution_demo.py
```

The demo is intentionally replay-only: it proves that a proposed `K` actuation
can be audited against an unchanged baseline before any live traffic-controller
adapter is allowed to apply it.

## Morphogenetic Field Demo

`morphogenetic_field_demo.py` demonstrates reaction-diffusion-style topology
field shaping for a corridor spillback replay. Corridor, network, and
equity-pressure layers remain locally aligned while intersection, demand, and
weather phases stress the coordination surface.

Run the replay with:

```bash
PYTHONPATH=src python domainpacks/traffic_flow/morphogenetic_field_demo.py
```

The replay is non-actuating. It validates the binding spec, builds the
configured layer coupling, reports grown and shrunk topology-field edges, and
exports dependency-free field snapshot rows for audit or later UI rendering.
