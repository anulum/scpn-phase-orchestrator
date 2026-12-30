<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SCPN Phase Orchestrator — Brain Connectome Domainpack -->

# Brain Connectome Domainpack

Maps a compact HCP-inspired cortical parcellation to phase oscillators.
Visual, motor, default-mode, and frontoparietal layers expose structural
and functional synchronisation surfaces for research simulations.

## Layers

| Layer | Oscillators | Channel | Purpose |
|-------|-------------|---------|---------|
| visual | 3 | P | Alpha-band visual regions |
| motor | 3 | P | Sensorimotor oscillators |
| default_mode | 3 | P | Default-mode network |
| frontoparietal | 3 | P | Task-control network |

## Boundaries

- `global_sync_ceiling`: seizure-like global synchrony ceiling.
- `dmn_suppression_floor`: low default-mode activation guard.
- `functional_connectivity`: minimum functional-connectivity magnitude.

## Value-Alignment Guard

Every run refuses an action outside the bounds of `value_alignment`. The score and
the fallback below belong to a review of candidate actions.

The binding spec includes a `value_alignment` template for review-time
connectome-control checks. It bounds global coupling, neuromodulation drive,
stimulation phase, and frontoparietal target-lag proposals, then falls back to
a zero-drive safe hold when a candidate action exceeds those priors.

This template is for simulation, replay, and policy review. It is not a live
neurostimulation protocol or medical-device control policy.

## Run

```bash
spo validate domainpacks/brain_connectome/binding_spec.yaml
spo run domainpacks/brain_connectome/binding_spec.yaml --steps 100
python domainpacks/brain_connectome/run.py
```

## Read Next

- [Monitor API](../../docs/reference/api/monitor.md)
- [BOLD and neural-network reference](../../docs/reference/api/nn.md)
- [Domain Utilisation Schemas](../../docs/concepts/domain_utilisation_schemas.md)
