# Imprint Dynamics

## Model

Imprint tracks cumulative exposure per oscillator. The state vector **m_k(t)** evolves as:

```text
m_k(t+dt) = m_k(t) * exp(-decay_rate * dt) + exposure_k * dt
m_k = clip(m_k, 0, saturation)
```

Where `exposure_k` is the coherence (R) of the layer containing oscillator k.

## Parameters

| Parameter | Type | Constraint | Source |
|-----------|------|------------|--------|
| `decay_rate` | float | >= 0 | `binding_spec.imprint_model.decay_rate` |
| `saturation` | float | > 0 | `binding_spec.imprint_model.saturation` |
| `modulates` | list | `K`, `alpha`, `mu` | `binding_spec.imprint_model.modulates` |

## Modulation

Before each UPDE step the imprint modulates the channels that `modulates` names.
Without the key all three are active; with an empty list none is.

**Coupling modulation** (`K`) — rows of K_nm scaled by accumulated exposure:

```text
K'_nm = K_nm * (1 + m_n)
```

Oscillators with higher imprint receive stronger coupling from all neighbours.

**Lag modulation** (`alpha`) — antisymmetric offset added to alpha:

```text
alpha'_nm = alpha_nm + (m_n - m_m)
```

Oscillators with asymmetric exposure histories develop phase lead/lag relative to each other.

**Bifurcation modulation** (`mu`) — only with an `amplitude` section:

```text
mu'_n = mu_n * (1 + m_n)
```

## State

`ImprintState` is a frozen dataclass:

| Field | Type | Description |
|-------|------|-------------|
| `m_k` | NDArray (N,) | Per-oscillator imprint accumulation |
| `last_update` | float | Simulation time of last update |
| `attribution` | dict[str, float] | Optional provenance metadata |

## Invariants

- `m_k >= 0` always (clipped after update).
- `m_k <= saturation` always (clipped after update).
- Decay is exponential: without exposure, `m_k -> 0` as `t -> inf`.
- With constant exposure `e`, steady state is `m_k = min(e / decay_rate, saturation)`.

## Operational impact

Imprint can be interpreted as a tunable memory prior:

- `decay_rate` controls how quickly memory is forgotten.
- `saturation` controls how strongly long-running exposure can dominate coupling.

For production control, this gives a direct way to encode recency bias without
modifying the primary UPDE equations. Teams typically validate imprint settings by:

1. starting from zero imprint,
2. increasing exposure on a known coherent segment,
3. confirming expected coupling/lag shift direction before enabling actuation.

The same integration point works for both simulation experiments and hardware-adjacent
dry runs, which is why it is documented here rather than embedded only in code comments.

## Integration Point

When `binding_spec.imprint_model` is present, `simulate` (and `spo run` with it) and the live
server state:

1. Initialise `ImprintModel` from the three spec parameters and `ImprintState(m_k=zeros)`.
2. Before each UPDE step, apply `modulate_coupling`, `modulate_lag` and, in amplitude mode, `modulate_mu`.
3. After computing layer states, update the imprint with per-oscillator exposure derived from layer R values.

## References

- `src/scpn_phase_orchestrator/imprint/update.py` — `ImprintModel` class.
- `src/scpn_phase_orchestrator/imprint/state.py` — `ImprintState` dataclass.
- `docs/concepts/memory_imprint.md` — conceptual motivation.
