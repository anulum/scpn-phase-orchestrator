<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SCPN Phase Orchestrator — Multi-language backend release gate -->

# Multi-Language Backend Review Gate

## Why this gate exists

The repo keeps multiple language backends for experimentation and reach, but not all
of them can hold the same reliability bar at the same time.

This gate exists to keep production support boundaries explicit. It documents
which implementations are production-safe versus exploratory, and it gives release
leaders a stable artifact for decisions that affect operator expectations, support
cost, and runtime complexity.

The expected outcome is a short, defensible statement that can be read during a
release review without opening CI logs first.

This gate is required before each minor release (`vX.Y.0`) to review auxiliary
language backends (Go, Julia, Mojo, and future additions) and classify them as:

- `keep`
- `demote` (experimental)
- `removal-candidate` (not removed by default)

Rust FFI and JAX remain primary paths.

## Non-destructive default

The default outcome is conservative:

- Prefer `keep` or `demote`.
- Use `removal-candidate` when burden is high and value is low.
- Actual removal requires explicit project-lead sign-off in the target release.

In practice this is a capability governance gate: each backend is compared against
the same decision framework used for production components, including observability,
failure recovery profile, and maintenance burden.

## Required Inputs

The checklist is tied to concrete product risk. For each backend, collect:

- where it is used in examples, demos, or customer pilots,
- any user-visible assumptions it introduces (e.g., runtime installation constraints),
- what parity or reproducibility evidence is available for the most relevant
  workloads.

1. Parity evidence against Python reference (and Rust where relevant).
2. CI stability and recurrent failure patterns.
3. Benchmark value vs maintenance cost.
4. Operational/toolchain burden across supported platforms.
5. Maintained workload dependency and ownership.

When any of these inputs is missing or stale, the safe classification is at least
`demote` until evidence is updated in the same release cycle.

## Decision Criteria

### Keep

- Stable parity.
- Acceptable CI reliability.
- Measurable value not already covered by Rust/JAX at lower cost.
- Clear maintainer ownership.

### Demote

- Works, but marginal value or elevated maintenance burden.
- Kept available for research/compatibility, not promoted for production.

### Removal-candidate

- No maintained workload depends on it, or parity/CI burden is persistently poor.
- Documented for follow-up; removal is optional and separately approved.

## Release Checklist

- [ ] Collect backend parity summaries.
- [ ] Review CI pass/flake data per backend.
- [ ] Update benchmark deltas for backend-owned kernels.
- [ ] Classify each auxiliary backend (`keep`/`demote`/`removal-candidate`).
- [ ] Update [Backend Fallback Chain](backend_fallbacks.md) if status changed.
- [ ] Capture decisions in release notes/changelog.

Use this checklist as a release evidence log. Keeping it complete lets downstream
users understand what is guaranteed today versus what is retained for research
continuity.

## Practical interpretation

This gate converts architecture ambition into an auditable, staged support policy.
Without this review artifact, production adopters face hidden variance in what is
“supported” versus merely “present.”

The output of this gate should answer two operator questions quickly:

1. Which backends are allowed in production and who owns support?
2. Which backends must be treated as research-only or deprecated in release notes?

## Why this matters in release control

A stable status in this gate prevents release drift where experimental backends
accidentally gain production assumptions. It also shortens CI triage because
failure patterns are interpreted in the context of explicit support status instead of
implicit expectations.

## Governance outcome

Treat each cycle’s completion as a publishable artifact for external stakeholders.
At minimum it should include:

- support classification,
- evidence links (parity artifacts and CI summaries),
- dependency/toolchain burden, and
- an explicit exception record when a backend remains experimental.

## Review for release 2.0.0

Reviewed on 2026-12-30. Go, Julia and Mojo stay `demote`: experimental, and no candidate for removal.

| Input | Go | Julia | Mojo |
| --- | --- | --- | --- |
| Kernels with a backend | 40 | 40 | 40 |
| Hosted job on `main`, 7 runs from 2026-12-22 to 2026-12-30 | 7 passed | 7 passed | 7 passed |
| Mean time of the hosted job | 3.9 min | 10.3 min | 5.3 min |
| Platform of the hosted job | Linux x86-64 | Linux x86-64 | Linux x86-64 |
| Production workload that needs it | none | none | none |

No kernel was added or removed since 1.7.0. Two changes concern failures: a native run that fails is reported as the
[Backend Fallback Chain](backend_fallbacks.md) describes it, and a fractional ordinal code from Mojo is refused. No new
comparison was measured, so the findings on parity, benefit and the order of the fallback below still stand.

## Review for release 1.7.0

Reviewed on 2026-12-22. Go, Julia and Mojo are each classified as `demote`: they stay experimental, as
[Install Profiles](install_profiles.md) already states, and none is a candidate for removal.

| Input | Go | Julia | Mojo |
| --- | --- | --- | --- |
| Kernels with a backend | 40 | 40 | 40 |
| Hosted job on `main`, 56 runs from 2026-10-11 to 2026-12-22 | 54 passed, 2 cancelled | 54 passed, 2 cancelled | 54 passed, 2 cancelled |
| Mean time of the hosted job | 3.0 min | 7.2 min | 5.4 min |
| Platform of the hosted job | Linux x86-64 | Linux x86-64 | Linux x86-64 |
| How it runs | shared library built from `go/` | in process through `juliacall` | one process for each call |
| Production workload that needs it | none | none | none |

**Parity.** The stored comparisons for [attention residuals](../reference/data/attention_residuals_real_runtime_benchmark_2026-10-07.json),
[basin stability](../reference/data/basin_bifurcation_real_runtime_benchmark_2026-10-07.json),
[local order](../reference/data/chimera_real_runtime_benchmark_2026-10-07.json),
[delay](../reference/data/delay_real_runtime_2026-10-20.json),
[dimension](../reference/data/dimension_real_runtime_2026-10-23.json) and
[embedding](../reference/data/embedding_real_runtime_2026-10-29.json) ran all five paths. Their Go, Julia and Rust
kernels are the ones in this release. The Mojo programs were ported to Mojo 1.3 on 2026-12-23, after these runs; the
hosted Mojo job compares the ported programs of these six kernels with the reference. The other kernels have parity
tests in the hosted jobs, but no stored comparison that is bound to today's sources.

**Benefit.** No comparison shows a lasting gain over Rust. Go and Julia are faster than Rust in a few small cases, such
as delay with 16 oscillators, and slower in most. Mojo is slower than Rust and than Python in every stored comparison,
because each call starts a process. All timings come from a shared host under load. They are diagnostics and not
performance claims.

**Open point.** The fallback order puts Mojo before Julia, Go and Python. In a source checkout with built Mojo binaries
and no Rust kernel, the slowest path is therefore used first. Published wheels carry no Mojo binaries. This release does
not change the order.

## Related

- [Backend Fallback Chain](backend_fallbacks.md)
- Governance: `GOVERNANCE.md` in the repository root

## How this gate is used in practice

This gate is tied to release risk decisions, not code style. The same set of
evidence is used to justify whether a backend is available for operator-facing
runs, developer-only runs, or research-only runs.

Use this sequence before major release windows:

- gather parity summaries and CI outcomes,
- evaluate support obligations for each backend,
- update the status in this gate,
- and keep the status visible before changing onboarding defaults.
