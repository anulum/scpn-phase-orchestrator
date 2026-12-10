# Governance

## Project Lead

**Miroslav Šotek** ([@anulum](https://github.com/anulum))

- Final authority on all design decisions, releases, and roadmap
- ORCID: [0009-0009-3560-0851](https://orcid.org/0009-0009-3560-0851)

## Decision Process

1. **Features**: Proposed via GitHub Issues → discussed → implemented on branch → PR review → squash-merge to main
2. **Releases**: Project lead tags `v*` on main after CI passes
3. **Breaking changes**: Announced in CHANGELOG with migration notes; major version bump
4. **Minor release backend gate**: run the multi-language backend review gate before every `vX.Y.0` release (`docs/guide/backend_review_gate.md`)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the contributor workflow, preflight
gate requirements, and code style rules.

## Code of Conduct

All participants must follow the [Code of Conduct](CODE_OF_CONDUCT.md).
