# Release Hygiene

## Why Release Hygiene Is a Product Surface

Release hygiene in this repository is a delivery-control surface, not a clerical
appendix. It is where a project decision is converted into a stable public
artifact under explicit constraints.

The practical reason for this page is to keep release outputs bounded and
reproducible:

- release tags should advance only when dependency and workflow drift are validated,
- publishing should fail fast when toolchain assumptions change,
- rollback paths must be deterministic when a late job fails.

In short: release hygiene reduces the operational risk of version churn.

This project pins GitHub Actions by full commit SHA in release workflows. Before
tagging a release, validate those pins so GitHub Actions does not fail during
job setup after the tag has already been pushed.

Run:

```bash
python tools/check_github_action_refs.py .github/workflows/publish.yml
python tools/check_version_sync.py
python tools/check_kernel_version.py
python tools/check_api_compatibility.py
GITHUB_REF_NAME=vX.Y.Z python tools/check_release_tag_version.py
python tools/check_meta_distribution.py
python tools/build_reproducible_release.py --outdir dist
twine check dist/*
```

The reproducible builder derives `SOURCE_DATE_EPOCH` from the exact Git HEAD
unless the caller supplies it explicitly. Wheels are built through the declared
PEP 517 backend. Source distributions are then rewritten without changing
package file names or bytes: member order, ownership, permissions, timestamps,
PAX metadata, and the gzip header are canonicalized. In wheels only the
permissions are rewritten, to 0644, or 0755 for executable files, because the
backend copies package data with the permissions of the checkout, which follow
its umask; the publishing workflow builds the wheel a second time from sources
with other permissions. Links in either artifact, unsafe source distribution paths,
unexpected artifact sets, invalid epochs, and destination collisions fail
closed. A release candidate is reproducible only when two clean builds from the
same commit produce identical SHA-256 values for both wheel and sdist.

The action-reference guard checks every remote `owner/repo@ref` action in the
workflow, requires full 40-character commit SHAs, and verifies each ref resolves
through the GitHub API. Local actions and `docker://` actions are ignored.

The `scpn-meta` distribution guard emits non-publishing JSON evidence for the
optional meta-transfer console surface. It verifies package metadata, the
`spo` and `scpn-meta` entry points, the importable Click target, and that
publishing remains disabled unless an explicit future publication step is added.

Download-and-run installer steps must also be pinned to explicit tool versions.

`release.yml` makes the SBOM from an environment that holds only the packages of
`requirements/runtime-lock.txt`, with `pyproject.toml` as the root component.
Optional extras are not part of it. `python tools/check_release_sbom.py sbom.json
requirements/runtime-lock.txt` fails when a package is missing, extra, doubled or
in another version, or when the root is not this release.

## Release control outcome

- This page defines the operational boundary for what gets published, and it is used as a hard gate before any version movement.
- Treat release hygiene evidence as mandatory evidence for runtime assumptions, action compatibility, and package metadata integrity.
- Keep all tooling references current so a tag cannot depend on stale action revisions or unverified metadata.
For example, the Kani workflow installs `kani-verifier` with a fixed
`--version` before running `cargo kani setup`; do not reintroduce an unbounded
`cargo install <tool>` path in CI.

If a tag-triggered publish run fails before uploading, delete the failed tag,
bump the release metadata, fix the workflow on a pull request, and tag the new
version only after CI and the local release guards pass.

If PyPI upload succeeds but a later release job fails, do not reuse the same
version. PyPI files are immutable, so the repair must land on `main` with a new
patch version and a new tag.

`spo-kernel` has a version of its own, and the publish run leaves out files that
PyPI holds already. A changed kernel under an old version therefore never
reaches its users; this happened with release 1.7.0. Give the kernel a new
version in `spo-kernel/crates/spo-ffi/pyproject.toml` with its first change after
a release, and ask for that version in the `rust` extra.
`tools/check_kernel_version.py` compares the kernel with the first release tag of
its version. It runs in CI and before every upload, and it needs the tags.

`tools/check_api_compatibility.py` compares the public Python interface with the
last release tag, and CI does the same for the Rust crates. `tools/api_breaks.json`
holds every intended break since that tag, with the reason and what a caller does
instead: read it when you write the upgrade notes. While it lists a break, the next
version must be a new major one. Both comparisons see names and parameters only. A
function that returns another type or behaves differently is added by hand, under
`unchecked`.

For Rust wheel builds in `publish.yml`, Linux manylinux jobs must pass an
explicit CPython interpreter path such as
`/opt/python/cp312-cp312/bin/python` to maturin. The manylinux container PATH
does not guarantee a usable `python3` selector for every target. Cross-running
that ARM interpreter from an x86 runner fails with `Exec format error`, so the
Linux ARM wheel job must run on a native `ubuntu-24.04-arm` runner.

For the container job, refresh pinned base-image digests before tagging. A stale
`tag@sha256` pair fails before security scanning because Docker cannot resolve
the source metadata. The runtime stays on a pinned Python image whose CPython
minor has no fixable HIGH or CRITICAL scanner findings at release time. The
Trivy and Grype gates still scan the image, but they fail the release only on
fixable HIGH or CRITICAL findings; unfixed distribution advisories are recorded
by the scanner output and must be revisited when fixed package versions exist.
The CI job `container-images` builds, starts and scans the release image and the
QueueWaves image on every change with the same scanners and limits, so a failure
shows before a tag exists. `DEBIAN_SNAPSHOT` in `Dockerfile` is the day that the
base image records in its history; move it together with the digest.
The container FFI builder should use the same CPython minor as the runtime image
and install the stable Rust toolchain used by CI, not the workspace MSRV,
because locked transitive crates may require newer Cargo manifest support and a
mismatched CPython wheel will not import at runtime.

## PyPI download history

The scheduled `pypi-downloads.yml` workflow records the package's daily
download series on the `metrics` branch, separately from source history.
`python tools/pypi_downloads.py --print-package` reads the PEP 621 package
name without fetching or writing. Snapshot mode requires `--csv`; the
scheduled writer adds `--project-csv-only`, which accepts only the package
`scpn-phase-orchestrator` and the relative path
`downloads/scpn-phase-orchestrator.csv`. The workflow refuses any other
tracked or staged path on the branch and pushes only that branch.

The fixed HTTPS endpoint (`pypistats.org`) must return an overall-downloads
object with the exact package name, ISO dates and non-negative integer
counts, as `application/json`. Each day needs `with_mirrors`; a missing
`without_mirrors` stays blank in the CSV. Duplicate JSON members or
day/category pairs, malformed fields and reversed mirror ordering refuse the
update. The counts are what the service declares; the tests do not measure
downloads.

Four attempts use a 30-second socket timeout with 15, 30 and 60 second
delays between them; the job's own ten-minute limit bounds the run.
Exhausted transient failures skip the snapshot with exit zero and keep the
existing history; permanent refusals return one. Native input, decoding,
HTTP and CSV failures never put exception text into the CLI output. A
validated snapshot merges complete days into the history, writes sorted rows
to a sibling file, flushes and syncs it, then replaces the destination; a
failed replacement keeps the existing bytes.

## Fuzzing Findings

ClusterFuzzLite failures are treated as release blockers when the crash is
reproducible. For policy YAML fuzzing, malformed YAML parser failures must be
contained at the loader boundary and reported as `ValueError` parse errors,
rather than escaping as uncaught parser exceptions. Add a regression test with
the minimized payload before rerunning or merging the release PR.
