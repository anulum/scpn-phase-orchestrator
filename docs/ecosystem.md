<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Phase Orchestrator — group ecosystem map
-->

# Group Ecosystem Map

## What this group is for

**SCPN Systems Integration and Control** works on systems made of many coupled
rhythms: power grids, plasmas, oscillator networks, brain and climate signals.
It asks three questions about them:

- **Synchrony and drift:** do the rhythms move into step or out of step, and
  how far is the system from a change of regime?
- **Control:** how can a control loop act on that behaviour, with the limits
  of the loop stated?
- **Evidence:** how can every number that comes out be checked again, with an
  honest statement of what it does and does not show?

The group serves research engineers and scientists who analyse coupled
dynamics, control engineers studying fusion plasma control loops, and teams in
other groups that need one way to report evidence. Its shared studio contracts
are used across the whole platform, so this group is closely tied to the rest
of the ecosystem.

This page is the canonical map of the group. The shorter
[group and project map](group_map.md) remains the one-page summary.

_Last reviewed: 2026-11-28; released versions and declared ranges checked again
on 2026-12-27. Status describes each project's documented delivery boundary.
It is not a qualification of every feature, platform or deployment._

## Where to start

| You want to | Start with |
| --- | --- |
| Measure synchrony and drift in your own signals | [SCPN Phase Orchestrator](https://github.com/anulum/scpn-phase-orchestrator): [installation](getting-started/installation.md) and [quickstart](getting-started/quickstart.md) |
| Test an early-warning claim honestly | The SPO evaluation auditor (`spo audit-detector`) and its [API](reference/api/evaluation.md) |
| Study fusion plasma control loops | [SCPN Control](https://github.com/anulum/scpn-control#readme) |
| Report evidence from your own studio in the shared standard | [`scpn-studio-platform`](https://pypi.org/project/scpn-studio-platform/) on PyPI |

## How to read status

| Label | Meaning on this page |
| --- | --- |
| **Released** | A public package exists. Its maturity is the one its own package metadata declares. |
| **Released, source not public** | A public package exists; the source repository is private. |
| **In development** | The repository exists and is developed; no release has been made. |
| **Architecture only** | A written design or repository infrastructure exists; no implementation. |

A place on this map states a responsibility. It does not state that a project
is complete, deployed, certified or scientifically validated. Each project has
its own repository, history, release lifecycle and governance; no project
requires the whole group.

## What exists today

![SCPN Systems Integration and Control: four projects with their functions, release status and declared package relationships.](assets/scpn_siac_group_map.svg)

| Project | Function | Current status |
| --- | --- | --- |
| [SCPN Phase Orchestrator](https://github.com/anulum/scpn-phase-orchestrator) (SPO) | Python library and CLI that maps waveforms, event streams and state changes to phase, measures synchrony and drift, and seals the results as replayable evidence with false-alarm-controlled claim boundaries. Rust kernel (`spo-kernel`) with optional Go, Julia and Mojo backends. | **Released** on [PyPI](https://pypi.org/project/scpn-phase-orchestrator/) as 1.7.1; the native kernel `spo-kernel` 0.5.12 ships binary wheels for Linux, macOS and Windows. Public repository. Each capability carries its own evidence status; see the README's [evidence status](https://github.com/anulum/scpn-phase-orchestrator#evidence-status-what-is-externally-validated-and-what-is-not). |
| [SCPN Control](https://github.com/anulum/scpn-control) | Research-grade control and validation for fusion plasma control loops: stochastic Petri-net controllers with runtime contracts, connected to equilibrium, transport, disruption, digital-twin and hardware-in-the-loop evidence gates. | **Released** on [PyPI](https://pypi.org/project/scpn-control/) as 0.25.0, alpha. Public repository. Not a facility-qualified control system; facility, measured-shot, real-time and external-code claims stay blocked by its admission gates. |
| SCPN Studio Platform | Domain-neutral SDK for standalone scientific studios: evidence bundles, capability manifests, claim boundaries, verification paths and the federation gate. | **Released, source not public:** [PyPI](https://pypi.org/project/scpn-studio-platform/) 0.11.4. |
| SCPN Studio Hub | Federating Hub for the studios: catalogue, cross-studio evidence audit, honesty-preserving rendering and execution gating, with a web shell that hosts studio panels. | **In development** (0.1.0, alpha). Not publicly released. |

### Repositories in the group's workspace that are not members

Two further repositories relate to the group's work. Neither is one of the four
member projects, and neither is listed in the schematic.

| Repository | What it is | Status and reason it is not a member |
| --- | --- | --- |
| KYMA | A research project on trainable oscillator abstractions for verifiable reasoning and planning: whether learned graph and phase representations carry information that equally informed real-valued controls do not, and whether plans built on them can be checked by an independent verifier. | **Architecture only.** Repository infrastructure (a domain manifest, validation tools, documentation); no model, training code, solver, package or public repository, and no scientific claim. Whether it joins the group is not decided. |
| SCPN Control Infinity | An earlier extraction of SCPN Control's controller layer with a Rust and WebGPU backend. | **Not maintained by the group.** A private repository, last updated in March 2026, with no release. Its own documentation has not been reviewed by this group, and nothing on this page relies on it. Its ownership and future (merged into SCPN Control, adopted, or retired) are under audit. |

## Contracts that reach the whole platform

The contracts below are owned in this group and used outside it. Each row
names its owner, the version, who consumes it, and what is released versus
only designed.

![Platform contracts: the SCPN Studio Platform contract layer with SPO, SCPN Control and the Studio Hub inside the group, and consumers in the agentic, neuromorphic, quantum, reactor and discovery groups. Dashed lines are optional extras, solid lines required dependencies, the green line a record flow.](assets/scpn_siac_contract_layer.svg)

| Contract | Owner and version | Consumers | Released or designed |
| --- | --- | --- | --- |
| Evidence bundle: a provenance graph packaged as an RO-Crate profile, signed as an in-toto attestation, with an evidence level (0 to 3), an evidence kind (such as measured, curated or formally proven) and how to reproduce it | SCPN Studio Platform, 0.11.4 | SPO and SCPN Control (optional extra `studio`); Studio Hub (required); projects in four other groups (below) | **Released** |
| Claim boundary: nine states from reference-validated to voided by an upstream retraction; a downstream display never upgrades a bounded, roadmap, refuted or voided claim | SCPN Studio Platform, 0.11.4 | Every consumer of the evidence bundle | **Released** |
| Capability manifest: content-addressed, language-agnostic and deterministic, with selectable eras | SCPN Studio Platform, 0.11.4 | Studio verticals; Studio Hub aggregation | **Released** |
| Verification paths and the federation gate | SCPN Studio Platform, 0.11.4; frozen contract units checked by a verifier | Studio Hub; studio verticals | **Released** in the SDK; the federated Hub is **in development** |
| Sealed replayable records and the false-alarm-controlled evaluation (`spo audit-detector`) | SPO 1.7.1 | SPO users; SCPN Control through its required SPO dependency (1.4.x) | **Released** |
| Review-only decoders for sealed device and regime reviews | SPO 1.7.1 | SCPN Control's semantic admission gates | **Released**; review only, no actuation |
| Control loops with runtime contracts and fail-closed admission gates; recorded benchmark runs | SCPN Control 0.25.0 | SCPN Control users; the Studio Hub hosts its studio panel | **Released**, alpha |
| A common benchmark and report format across domains | Scientific Discovery and Experimentation, with this group's contracts as horizontal interfaces | Discovery loop and its domain clients | **Designed**, not built |

### Consumers outside the group

| Group | Project | Uses | Declared as |
| --- | --- | --- | --- |
| Agentic Coordination, Assurance and Continuity Systems | Director-AI | Studio Platform: the strip-resistance battery of its honesty seal | Optional extra `honesty`, `>=0.11,<0.12`, Python 3.12 or later |
| Agentic Coordination, Assurance and Continuity Systems | Remanentia | Studio Platform: signed finding envelopes | Optional extra `seal`, `>=0.11.3,<0.12` |
| Neuromorphic Computing Systems | SC-NeuroCore | Studio Platform: Hub federation vertical | Optional extra `federation`, `>=0.11.3,<0.12` |
| Quantum Computing Systems | SCPN Quantum Control | Studio Platform: studio vertical | Optional extra `studio`, `>=0.9,<0.12` |
| Reactor Systems | SCPN Fusion Core | Studio Platform: studio vertical | Optional extra `studio`, `>=0.11.3.dev0,<0.12` |
| Reactor Systems | SCPN MIF Core | Studio Platform: studio vertical | Optional extra `studio`, `>=0.10,<0.11` in the released 0.1.1; this range excludes the current 0.11 line |
| Scientific Discovery and Experimentation | Discovery loop (no repository yet) | The shared contracts as horizontal interfaces | Not a package dependency |

A declared extra records an optional package dependency. Adapter
implementation, runtime reachability and compatibility need their own
evidence; the declaration does not qualify two projects together.

### The first discovery experiment

The first experiment of Scientific Discovery and Experimentation studies
power-grid and coupled-oscillator dynamics. This group is its **client and the
owner of its model**: it gives the domain verdict on each result.
`oscillatools` (0.1.1, a released toolkit for coupled-phase-oscillator
dynamics from the quantum group) is a released dependency of the experiment.
The experiment is **running, not frozen**: its protocol and its domain oracle
are not yet admitted.

## Relations to the other groups

Three kinds of relation are kept apart: a **declared package dependency** read
from packaging metadata, a **data or record stream**, and **user-interface
hosting**. None of them is runtime validation.

| Group | Package dependency | Data or record stream | User-interface hosting |
| --- | --- | --- | --- |
| Quantum Computing Systems | SPO optional extra `quantum` (`scpn-quantum-control`); SCPN Quantum Control's `studio` extra on the Studio Platform | `oscillatools` in the first discovery experiment | — |
| Neuromorphic Computing Systems | SCPN Control optional extra `neuro` (`sc-neurocore`); SC-NeuroCore's `federation` extra on the Studio Platform | — | — |
| Reactor Systems | SPO optional extra `fusion` (`scpn-fusion`); SCPN Control optional extra `fusion` (`scpn-fusion`); the `studio` extras of SCPN Fusion Core and SCPN MIF Core | Sealed device and regime reviews decoded by SPO and admitted by SCPN Control; the equilibrium used by SCPN Control's flight-simulator campaigns | — |
| Agentic Coordination, Assurance and Continuity Systems | Director-AI's `honesty` and Remanentia's `seal` extras on the Studio Platform | — | — |
| Scientific Discovery and Experimentation | — | Experiment requests, run manifests and verification reports to this group; this group's verdict back | — |
| Inside this group | SCPN Control requires SPO (`>=1.4.3,<1.5`); the Studio Hub requires the Studio Platform (`>=0.11.3,<0.12`); SPO extras `plasma` and `studio`; SCPN Control extra `studio` | — | The Studio Hub's web shell builds and hosts the SCPN Control studio panel |

## The evidence path

![Evidence path in seven steps: signal, phase, dynamics, an honest test at a matched false-alarm operating point, a sealed record, an evidence bundle and a claim boundary that is never upgraded. The path records what was run; it does not make a detector correct.](assets/scpn_siac_evidence_path.svg)

The path is the group's common spine. SPO turns a signal into phase, measures
synchrony and drift, tests the result against a null at a matched false-alarm
operating point and seals the record. The Studio Platform packages it as an
evidence bundle with a claim boundary, and the Studio Hub renders that
boundary as stated. SCPN Control adds fail-closed admission gates before its
results become evidence. A sealed record proves what was run and with which
inputs; it does not prove that the result is true.

## Moats and improvements

The group's lasting advantages, named by function:

- **Honest evaluation as a product:** a matched false-alarm operating point,
  a permutation test and a hash-sealed record, usable on any detector's
  scores. Negative results are published as results: on five real modalities
  generic early-warning detectors perform at chance, and SPO says so.
- **A claim lattice that cannot be upgraded downstream:** nine boundary states
  travel with each number, and a display never promotes a bounded, refuted or
  voided claim.
- **Provenance chained by content digest:** each bundle records how to
  reproduce it, and a proof is voided as soon as its subject changes.
- **Fail-closed admission:** SCPN Control refuses facility, measured-shot,
  real-time and external-code claims until matching evidence exists, and
  campaigns refuse to report numbers they cannot support.
- **Polyglot kernels with parity tests:** native kernels are checked against
  the reference implementation rather than trusted.
- **One contract used across the platform:** nine projects in five groups
  declare the Studio Platform SDK: three in this group and six in four others.

Improvements since the last group map:

- SPO 1.5.0 was released, with its native kernel as stable-ABI wheels for one
  minimum Python version across Linux, macOS and Windows.
- SCPN Control 0.24.0 was released after an item-by-item qualification of every
  validation and tool module, real-data binding for its campaign tools and
  supply-chain work.
- The group map and this ecosystem map name the published releases and the
  declared dependency range between the two packages.

## Development plan

![Development plan in eight steps, each with the gate that admits it. These are targets without dates.](assets/scpn_siac_plan_gates.svg)

These are targets, not facts, and no dates are announced. A step is claimed
only when its gate is passed and its evidence exists.

| Step | What it delivers | Gate that admits it |
| --- | --- | --- |
| 1 | SCPN Control on one native linear-algebra backend without exceptions | The Rust dependency audit passes with no advisory exception; native parity tests and benchmarks are rerun |
| 2 | An SCPN Control release without the deprecated surfaces that 0.25.0 still carries | Contract and API tests green after the removal |
| 3 | Coverage and native parity guarded in continuous integration | CI gates for the validation and tool coverage and a lane with the native extension present |
| 4 | Flight-simulator campaigns on a qualified equilibrium | An interior magnetic axis near the nominal one through the scenario's current ramp; refusals replaced by measured metrics |
| 5 | SPO binary wheels checked on every platform | A CI step that installs and imports each built wheel on every supported Python version |
| 6 | First Studio Hub release | The federation contract co-signed with the platform, and an independent review of the release |
| 7 | The first discovery experiment qualified | A frozen protocol and an admitted domain oracle, with this group's verdict on the exact protocol |
| 8 | SCPN Control 1.0 with a stable API | A declared stable surface and deprecation policy; physics claims stay governed by the admission gates |

## What the system must be able to prove

![Eight claims with their evidence status today: two qualified, two partial and four without evidence.](assets/scpn_siac_claims_evidence.svg)

| Claim | Evidence that would settle it | Status today |
| --- | --- | --- |
| The shipped detectors recover the analytic eigenvalue on normal-form systems | Comparison with the analytic eigenvalue across fold, pitchfork, Hopf and Kuramoto transitions | **Qualified** in SPO's study, on five systems; the right estimator depends on the regime |
| An early-warning claim can be tested honestly | A matched false-alarm operating point, a permutation test against a null and a sealed record | **Qualified:** released as SPO's evaluation auditor |
| A detector predicts tipping points in real domains | Skill above chance at an honest operating point on independent real data | **None.** At chance on five real modalities; SPO does not claim it |
| Native kernels agree with the reference implementation | Parity tests per kernel on every supported platform and Python version | **Partial.** Parity tests exist per kernel; the released wheels are not yet installed and tested on every platform in CI |
| A claim keeps its boundary from producer to display | The lattice and wire gate tested in the SDK, and a released Hub that renders every state as stated | **Partial.** Tested in the SDK; the Hub is not released |
| A controller improves a real plasma discharge | Facility or measured-shot evidence under the admission gates | **None,** and not claimed |
| The flight-simulator controller comparison is meaningful | Campaigns on an equilibrium with an interior axis near the nominal one | **None.** The campaigns refuse until such an equilibrium exists |
| A discovery cycle closes with this group as client | One cycle from hypothesis to model-update proposal with this group's verdict attached | **None.** The first experiment is running and not frozen |

## Boundaries

This page repeats published versions, repository visibility and the evidence
status each project states for itself. It adds no release dates,
certifications or claims. Targets appear only in the development plan.

## Abbreviations

| Term | Meaning |
| --- | --- |
| CI | Continuous integration. |
| CLI | Command-line interface. |
| in-toto | A format for signed statements about how a software artefact was produced. |
| MIF | Magneto-inertial fusion. |
| PROV-O | The W3C provenance ontology. |
| RO-Crate | A packaging format for research data with its metadata. |
| SDK | Software development kit. |
| SPO | SCPN Phase Orchestrator. |
| WebGPU | A web standard for GPU computation. |

## Get involved

Open an issue in the repository concerned for a reproducible problem or a
concrete contribution proposal, with the project, version, inputs and the
evidence you rely on.

For research collaboration, commercial licensing or partnership enquiries:
[www.anulum.li](https://www.anulum.li) |
[protoscience@anulum.li](mailto:protoscience@anulum.li).
