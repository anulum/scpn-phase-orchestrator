# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Security

- The exception for GHSA-rr9w-vmjp-9cg9 in Pillow runs until 2027-02-05 instead of 2027-01-05, because no repaired release exists
  (13.0.0 is the newest, read on 31 December). This repository imports neither Pillow nor `ImageMath`.

### Added

- The loader of bindings names each key of the file that nothing reads in the log, with the nearest known key; the commands of
  `spo` print the line on standard error. Until now a misspelt optional key, for example of a rate limit, was passed over
  without a word. A `policy` other than `policy.yaml` is named too, because a run reads no other file.
  `scpn_phase_orchestrator.binding.key_inventory` lists the keys of each section.

### Deprecated

- The import name `scpn` gives a `DeprecationWarning` and ends with release 3.0. `scpn-quantum-control` installs a package of the
  same name, so the second of the two to be installed replaced the first. Import `Orchestrator` and `OrchestratorState` from
  `scpn_phase_orchestrator`; the examples in the documentation do so now.

### Changed

- The extra `studio` admits SCPN Studio Platform 0.12 (`>=0.11,<0.13`), and the manifest of the studio states the same range. The
  tests run with 0.12.0.
- No module writes `NaN` or `Infinity` as JSON. Python writes both unless it is told not to, and other parsers refuse the whole
  document. The digests, records, messages and command outputs that let them through raise `ValueError` now. No digest of a
  record with finite numbers changes.
- A second run for the same tag waits until the first has ended. It cut off a running upload to PyPI or to the registry before.
- Each job of the workflows has a time limit of at least four times what it takes. 36 jobs had none, so GitHub ended a hanging
  one only after six hours.
- The web client and the test of the browser bundle run on Node 26.15.1 in place of 22.24.0. Node 26 is the long-term line since
  October.

### Fixed

- The clients for Prometheus, QueueWaves, Remanentia and the scaffold model read at most 16 MiB of an answer. A wrong address or
  a broken server could fill the memory of the process until now. A larger answer counts as a failed request.
- The preflight of the differential-privacy noise service compares every field of the response with what follows from the
  request, and names those that differ. It compared only `epsilon`, `delta` and the hashes, so a response with other noise, or
  with NaN in place of it, was ready when its own hash fitted. `spo federated-dp-noise-service-preflight` builds the response
  itself and was not affected.
- `docs/specs/binding_spec.schema.json` states every key that the loader reads. It missed `omegas`, `validation_tier`,
  `channels`, `channel_groups`, `cross_channel_couplings`, `protocol_net`, `amplitude`, `value_alignment` and `imprint`, did not
  ask for `drivers`, and refused the numeric templates of `identity_coherence`. It refuses unknown keys now, and all 36 shipped
  packs satisfy it. The documentation no longer says that the loader applies this schema.
- The gate of the Lean proofs refuses a warning. `lean --error=warning` refused none, because that option takes the name of a
  kind of message. The gate also refuses a proof that rests on more than Lean's three axioms, and a module that the entry point
  does not import. CI plants five faults in a copy of the proofs and checks that each is refused. All present proofs pass.

## [2.0.0] - 2026-12-31

### Upgrade notes

Run `spo validate` on every binding first. It names each boundary, bound and rule that a run treats differently now.

Servers and keys:

- `spo serve` with `SPO_API_KEY` asks for the key at every address except `/api/health`. Send it as `X-API-Key`, or sign in
  on the page. `/docs`, `/redoc` and `/openapi.json` are not served then. At most 32 streams are open; `SPO_MAX_STREAMS`
  sets another number.
- QueueWaves without `security.mode` runs in production and needs `QUEUEWAVES_API_KEY`. Name `security.mode: development`
  for a server that only the same computer reaches.
- `VisualizerStreamer` refuses the pages of other hosts. Name them in `origins`.
- `LocalHTTPScaffoldProvider` with a key needs an https address, except for the same computer.
- The gRPC server counts callers without a key by host. Raise the limit where several clients share one address.

Signatures:

- In production, evidence that configures a grid monitor has to be signed. Review the file and sign a copy with
  `spo evidence sign`.
- The federated transport takes the keys of the nodes (`keyring`) and of the approver (`signing_key`).
  `spo federated-transport-preflight` reads them from `SPO_NODE_KEYRING` and `SPO_AUDIT_KEY`. Records of schema 0.1.0 are
  refused.
- `build_bft_meta_orchestrator_manifest` needs `max_faulty` and at least `3 * max_faulty + 1` nodes. In its manifest, schema
  version 2, `node_count` is the number of nodes; `proposal_count` is the former value.
- `build_verified_hardware_target_package` needs `evidence_root`, the folder with the files that the evidence names.

Bindings and results:

- A hard boundary on a variable that no run measures is refused. Name a measured variable, or add `source: caller` and pass
  the value to `BoundaryObserver`.
- The bounds in `value_alignment` act in every run. A bound from zero upwards refuses every decrease; use `max_abs_value`.
- `pac_max` is `None` until a phase has gone round once. Look again at a threshold that was set for the former values, which
  read about 1 without any coupling.
- In the live server, `R` of a boundary and of the regime is the mean of the layer coherences, as in `spo run`.
- An imprint acts on the channels that `imprint_model.modulates` names. Leave the key out to keep the former numbers.
- QueueWaves measures the scraped signals themselves. Check its thresholds and the routing of its alerts.
- `merge_window` refuses a tolerance that contradicts the resolved profile.

Packages:

- The extra `plasma` is gone, and `scpn-all` installs `scpn-control` no longer. SCPN Control 0.26.0 requires the 1.7 line and
  cannot be installed beside this release.
- The extra `rust` asks for `spo-kernel` 0.5.13. In Rust, `ImprintModel::update` returns a `Result`, and so do the
  constructor and three methods of `WasmEngine`.

### Removed — 2026-12-30 — the extra `plasma`

- It installed `scpn-control`, which requires this package. Neither of the two could move to a release that the other did not
  admit yet. The extra `scpn-all` leaves `scpn-control` out as well. Install `scpn-control` to have both.
- The plasma control bridge and the pack `plasma_control` stay; they never needed that package.

### Changed — 2026-12-30 — FastAPI 0.170.8 and serde_json 1.0.158

- FastAPI describes the callbacks of included routers in the OpenAPI document and builds that document with more than 128
  models of parameters. The servers here have neither, so nothing changes.
- In the Rust kernel, serde_json writes the keys of maps alike in every way of its interface and restores its limit of depth
  after an error.

### Added — 2026-12-30 — Python 3.14

- The package installs on Python 3.14, and the hosted test matrix has a lane for it with its own lock,
  `requirements/dev-lock-py314.txt`. It holds the versions of the 3.13 lock.
- The extra `eeg` needs a C compiler there, because pyEDFlib 0.1.42 has no ready package for 3.14.
- The locks held the `types-jsonschema` stubs of 2026-12-30 while `pyproject.toml` and `requirements-dev.txt` named those of
  2026-12-24. All hold the earlier ones, because the index of the vulnerability scan does not know the later ones yet. A test
  compares each exact pin with every lock.

### Fixed — 2026-12-30 — the bounds on actions in a binding act in every run

- All 36 packs have bounds in `value_alignment`, and the pages called them a hard envelope, but no run applied them. `spo
  run`, `simulate()` and the runners of the packs now refuse every action outside them. The audit log records each refusal;
  the result has `action_bound_refusals` and `lowest_alignment_score`. The score decides nothing.
- 90 bounds in the 36 packs and three quickstarts went from zero upwards and would have refused every decrease, also the
  one with which `cardiac_rhythm` answers a long QT interval. They bound the size of a step in both directions now.
- Seven actions of rules in `cardiac_rhythm`, `neuroscience_eeg`, `plasma_control` and `power_grid`, and four in the
  quickstarts `eeg` and `power`, asked for more than their own bounds. They ask for the largest admitted step now.
  `chemical_reactor` admits the step of its emergency rule.
- `spo validate` names a policy rule that the bounds always refuse.

### Fixed — 2026-12-30 — the phase-amplitude coupling of a run is measured over whole turns

- `pac_max` was taken from the last 20 steps. In that time a phase of most packs covers one or two of the 18 parts of its
  circle, and the index read about 1 without any coupling. The rule `pac_gating_alert` of six packs and of the quickstart
  raised `zeta` for no reason. `power_grid` reads 0.0007 now, and `neuroscience_eeg` 0.
- `benchmarks/results/orchestration_uplift.json` is measured again. Four of its eight packs have a rule on `pac_max` that
  fired 23 times in each run on the former values and does not fire now. The separation that control adds is 0 instead of
  0.031 for `rotating_machinery`, -0.034 instead of -0.172 for `power_grid`, 0 instead of 0.160 for `cardiac_rhythm` and
  0.006 instead of 0.046 for `neuroscience_eeg`.
- Each oscillator is measured over a whole turn with a sample in every part, however many steps that takes. Before that,
  and after a phase has stopped, `pac_max` is `None`: no rule about it fires, a boundary on it is not checked, the audit
  log holds `null`, and `/api/metrics` shows no gauge.
- With true values the threshold 0.5 of `pac_gating_alert` is hardly ever reached. The packs keep it until their domains
  give a better one.

### Fixed — 2026-12-30 — a hard boundary that no run checks is refused

- 79 of the 86 boundaries of the shipped packs, 42 of them hard, named a variable that `spo run`, `simulate()` and the live
  server do not measure, such as a temperature. They acted only in the runner of a pack that passes the value, and nothing
  said so. A boundary has a `source` now: `run`, the default, or `caller` for a value that your code passes to
  `BoundaryObserver`.
- A hard boundary on a variable that no run measures is refused unless it says `source: caller`. `spo validate` and the log
  at the start of a run name every boundary that the run does not check.
- The packs say `source: caller` where it holds. Three boundaries of `identity_coherence` named `R_good`, `layer_2_R` and
  `layer_3_R` for what a run calls `R`, `R_2` and `R_3`; now the run checks them too.

### Security — 2026-12-30 — the signatures of the federated transport need the key of a node

- `envelope_signature` and `preflight_signature` were SHA-256 digests without a key, which anybody could compute. An
  envelope is now signed with the key of the node whose update it carries, and a preflight with the key of whoever approves
  the deployment, both by HMAC-SHA256. The validators refuse every other signature, a node without a key and two nodes
  with the same key. The records have `schema_version` 0.2.0, and records of 0.1.0 are refused.
- To upgrade, give `build_signed_transport_envelopes`, `validate_federated_transport_batch` and
  `replay_federated_transport_batch` a keyring of node id to key, and the two functions of the preflight a `signing_key`.
  `spo federated-transport-preflight` reads `SPO_NODE_KEYRING` and `SPO_AUDIT_KEY`.

### Security — 2026-12-30 — evidence that configures a monitor can be signed, and has to be in production

- A sealed evidence file carried a SHA-256 hash only, which whoever edits the file can compute anew. A process with
  `SPO_AUDIT_KEY` or `SPO_AUDIT_KEYRING`, and every process in production, now takes the operating point of a monitor or
  of the modal sentinel only from a file with a valid HMAC-SHA256 signature by one of these keys.
- `spo evidence sign` signs a copy of a file that you have reviewed, and `spo evidence verify` checks one. The shipped
  files are not signed. Without a key outside production the hash is enough, as before.
- Pages, docstrings and notebooks said that a hash or a hash chain makes a record tamper-evident. They now say what it
  finds, a changed record, and that only a signature shows a chain or a hash that somebody computed anew.

### Security — 2026-12-30 — the simulation server asks for the key at every address except its health

- With `SPO_API_KEY` set, which production requires, only `POST /api/step` and `POST /api/reset` asked for the key.
  Everybody who reached the port could read the state, the configuration, the metrics and `/ws/stream`. Now every address
  except `GET /api/health` needs it, and the generated interface description is served only without a key.
- A browser signs in once on `/` and gets a cookie with a random token for twelve hours, never the key. A page of another
  origin can neither change the simulation nor open the stream with it. The dashboard opens its stream over `wss` behind
  HTTPS and shows the names of a binding as text.
- `SPO_MAX_STREAMS` bounds the open streams, 32 by default.
- The Helm chart probes `/api/health`; it asked `/api/state`, which needs the key now. To upgrade, send `X-API-Key` with
  every request; the production guide shows it for Prometheus.

### Security — 2026-12-30 — Studio reads the files before it calls hardware evidence verified

- `build_verified_hardware_target_package` compared nothing: any path beside any well-formed digest gave `verified` and
  `review_ready`, also for files that do not exist. It takes `evidence_root` now, hashes the generated artefact and the
  parity report below that folder, and blocks the package if a file is missing, lies elsewhere or has another digest.
- In Studio the folder is the one in which it was started. The parity status, the toolchain and the sign-off stay
  declarations of the operator; the operator guide says so.

### Security — 2026-12-30 — a consensus manifest cannot accept one of two equal halves

- `build_bft_meta_orchestrator_manifest` took any quorum. With four nodes and a quorum of two, votes of two against two
  gave `accepted` for the side with the smaller hash. It takes `max_faulty` now, refuses a keyring of fewer than
  `3 * max_faulty + 1` nodes, and derives the quorum: any two quorums share an honest node, so two opposite proposals can
  never both be accepted. A smaller `quorum` is refused.
- The manifest is `blocked` if more than `max_faulty` nodes signed two different proposals, and two nodes with the same key
  are refused.
- The manifest has `schema_version` 2: `max_faulty` is new, `node_count` counts the nodes of the keyring, and
  `proposal_count` the proposals, which `node_count` held before.
- To upgrade, replace `quorum=...` by `max_faulty=...`; three nodes are too few to tolerate one that lies.

### Security — 2026-12-30 — foreign web pages cannot read the visualisation stream

- `VisualizerStreamer` answered every page that was open in a browser on the same computer. It accepts pages that this
  computer serves now and refuses every other one with status 403. The new argument `origins` names further pages. Programs
  that are no browser connect as before.

### Security — 2026-12-30 — QueueWaves asks for a key unless told otherwise

- A QueueWaves configuration that names no `security.mode` runs in `production` now: the server needs the key in
  `QUEUEWAVES_API_KEY` and limits the rate. It ran in `development` before, which asks for nothing. The container image
  serves such a configuration on every network interface, so whoever reached its port could read the state and send checks.
- To upgrade, set `QUEUEWAVES_API_KEY`, or name `security.mode: development` for a server that only this computer reaches.
- The compose stack `docker/docker-compose.queuewaves.yml` is for trying it out: it names `development` and publishes its
  three ports on the loopback address only.

### Security — 2026-12-30 — the key of a language-model gateway is not sent in clear

- `LocalHTTPScaffoldProvider` sent the key from `SPO_LLM_API_KEY` over plain `http` to any host. It refuses that now, as the
  Remanentia bridge does for its token: over `http` a key goes to this computer only. A gateway elsewhere in the network
  needs `https`.
- A request that carries such a key over `http` goes past the proxies of the environment. Before, `http_proxy` led it, and
  the key, through the proxy, in both adapters.

### Changed — 2026-12-30 — the locks take the releases of this week

- FastAPI 0.170.6. Every address that answers `GET` now answers `HEAD` too, under the same key and rate limit and without
  a body; before, `HEAD` got 405. Tests hold that `HEAD` does not advance the simulation.
- httpx2 and httpcore2 2.18.4 for the tests, wfdb 7.2.0 for the reader lane, json5, turbohtml, webcolors, two stub packages,
  maturin 1.17.3, zizmor 1.34.0, python-debian and tomlrt for development. NumPy stays at 2.5.5: numba 0.68.1 refuses 2.6.
- Rust: bitflags 2.13.3, thiserror 2.0.27. The fuzzing job builds on the image `base-builder-python` of 30 December, and
  hadolint 2.19.0 finds nothing in the three Dockerfiles. `studio-web`: magic-string 1.5.4 for the build.

### Security — 2026-12-30 — repaired releases, and one package fewer

- AnyIO 4.17.0 repairs GHSA-g36m-r6gw-cj73 (high): a single path given to `run_process` or `open_process` went through
  the shell. SPO calls neither. The extras `full`, `notebook`, `queuewaves` and `server` need this release or later.
- The extra `notebook` no longer asks for `bleach`, which has GHSA-g75f-g53v-794x (medium) and no repaired release.
  nbconvert 7.18 does not use it any more, so it and `webencodings` leave the locks.
- adm-zip 0.6.3 holds the repair of fourteen advisories (five high) about crafted archives. A development tool of
  `studio-web` uses it; the built pages do not contain it.
- pymdown-extensions 14.1 repairs four advisories (two high): a crafted page made parsing very slow or endless. It builds
  the documentation.
- PyTables 3.12.0 can be told not to read pickled attributes and still reads them by default. The reviewed entry of
  GHSA-3r7g-mq96-7hhc ends at 3.11.1, so the audits ignore one advisory less; the notice of the project itself names 3.12
  too. SPO opens no HDF5 file with it.

### Fixed — 2026-12-28 — the order parameter of the noisy Kuramoto model near its critical noise

- `upde.stochastic.self_consistency_R(K, D)` replaces the private `_self_consistency_R`, which the guide imported. The old
  iteration stopped after 100 steps: at the critical noise (`K = 2`, `D = 1`) it returned 0.117 instead of 0, and 0.160
  instead of 0.141 at `D = 0.99`. The new one brackets the root and returns 0 at and above the critical noise.
- It and `optimal_D` are part of the module's interface now and refuse negative, infinite and non-numeric arguments.

### Changed — 2026-12-27 — the locks take the releases of this week

- coverage 7.18.1, turbohtml 1.18.2, webcolors 26.12.0 and types-protobuf 7.37.0.20261227. The locks of the package itself
  and of the server name none of them.
- FastAPI 0.169.1 and annotated-types 0.9.0. FastAPI's new extra `mcp` is not installed.
- Rust: tokio 1.55.1, thiserror 2.0.26, syn 3.0.12 and proc-macro2 1.0.113. Only builds use the last two.
- The documentation workflow checks the links of the built site with lychee 0.25.0.
- The fuzzing job builds on the image `base-builder-python` of 27 December.
- The hook for Dockerfiles uses hadolint 2.18.0, which finds nothing in the three of this repository.
- `studio-web`: @module-federation/vite 1.26.3 for the build, lru-cache 11.6.8 for the tests.

### Changed — 2026-12-27 — a busy machine no longer fails a sound test

- A test of `studio-web` may take five minutes instead of the 5 seconds that Vitest sets by default. The limit ends a
  test that hangs; on a busy machine the old one could end a sound test.
- Four budget tests (binding loader, regime manager, Lyapunov guard, splitting step) measure processor time instead of
  time on the wall, so other work on the machine no longer counts against them. The budgets are the same.
- The two test modules that install or build the kernel wait ten minutes for a child process, and thirty for the build.
  Their former limits of 30 to 300 seconds could end a sound one.

### Added — 2026-12-27 — a weekly report of unused code

- The workflow `Unused code report` lists what vulture 2.16 sees nobody use, beside the verdicts in
  `tools/dead_code_triage.json`. It covers all 412 names found today. It asks for a review and fails for no finding.

### Removed — 2026-12-27 — private code that nothing used

- Two private functions, two private type aliases and five attributes that were stored and never read are gone from nine
  modules. No public name and no result changes. Three tests of the two functions went with them.

### Added — 2026-12-27 — tests of whole reports and exports

- `tests/test_report_snapshots.py` compares the complete output of ten reports and formal exports with reviewed files. The
  former tests looked for fragments and passed when a line was lost or doubled.

### Added — 2026-12-27 — CI compares the public interface with the last release

- `tools/check_api_compatibility.py` names each public Python object that was removed or that callers can no longer use in
  the same way, and the job `rust-semver` does it for five crates of the kernel. Such a change fails without an entry in
  `tools/api_breaks.json`, and with one the next version has to be a new major one.
- The same file lists five functions of the kernel with another return type and the changes of behaviour since 1.7.1, which
  no program sees.

### Changed — 2026-12-27 — the pages name the published versions

- The README, the group map and the ecosystem page name SPO 1.7.1, SCPN Control 0.25.0 and SCPN Studio Platform 0.11.4. Two
  declared ranges, one package name and the version of `spo-kernel` were corrected against the published packages.
- The README and the front page called the published 1.7.1 a release candidate.
- The reference of the Studio manifest says that no panel is served at `STUDIO_REMOTE_ENTRY` yet.

### Changed — 2026-12-27 — the `cardiac` extra admits WFDB 7

- `wfdb>=6.0,<8`; the lock of the bench readers takes 7.0.0. A record of the AFDB corpus gives the same bytes with 6.3.0 and
  7.0.0. **The extra no longer brings `matplotlib`, `aiohttp` and `physionet`**: whoever used them through it has to
  install them.

### Added — 2026-12-27 — a weekly run against the newest dependencies

- The workflow `Latest dependency canary` resolves the development lock anew every Monday, installs the newest admitted
  versions with their hashes and runs the type check and the tests of the main shards. It changes no lock and holds no
  secret. `requirements/lock-tools.txt` pins the `uv` that it uses.

### Fixed — 2026-12-27 — a wheel that depended on the umask of the checkout

- `tools/build_reproducible_release.py` kept the permission bits that package data had in the checkout, so two builds of one
  commit differed between a umask of 002 and one of 022. Files in the wheel are 0644 now, or 0755 where they are executable.
  The publishing workflow builds its second wheel from sources with other permissions.

### Fixed — 2026-12-27 — boundaries of a binding act in the live server

- A boundary on `mean_amplitude`, `pac_max` or `subcritical_fraction` acted in `spo run` and never in the live server
  (HTTP, gRPC, Studio replay). Both measure a step with the same code now, and `docs/specs/boundary_contract.md` lists the
  variables of a run. **The live server can report other regimes than before:** `R` of a boundary and of the regime is the
  mean of the layer coherences there too, after the delay and confidence policies of the channels, and no longer the order
  parameter over all oscillators. `R_global` in its answers is unchanged. A step costs more there, as it measures the
  coupling and the alignment of the layers too.
- `spo_pac_max` of `/api/metrics` was always 0. It holds the measured value.
- `POST /api/reset` empties the event history. The events of the former run stayed in it.

### Security — 2026-12-27 — API keys are compared by their bytes, and a new gRPC connection brings no new allowance

- The gRPC rate limit counted a caller without a key by host and port, so each new connection over IPv4 or IPv6 had a full
  allowance. It counts the host. **Clients behind one address share one allowance**, as they do over HTTP.
- An API key with characters outside ASCII, sent or configured, was answered with an internal error by the HTTP, gRPC and
  QueueWaves servers. A wrong one is refused and a right one accepted now.
- An audit signature or payload hash with such characters fails the verification instead of raising `TypeError`.

### Fixed — 2026-12-27 — a refused call changes nothing

- `BoundaryObserver.observe` keeps its step, `PolicyEngine.evaluate` uses up neither a cooldown nor a firing,
  `PhaseGossipNode.observe_local` uses up no sequence number, and `CyberneticClosure.step` counts no cycle when they
  refuse a call. Each of them had moved its counter before the check.
- The co-simulation slave accepted `True` and `1.0` as value references: the first set every state at once, the second
  failed after the values before it had been set. Both are unknown references.
- `MergeWindowMonitor` and `resolve_merge_window_tolerance_profile` ignored a tolerance that was given together with a
  resolved profile. **They refuse one that is neither the default nor the baseline of the profile.**
- The guide said that the conformal gate is conditioned on sync, chimera and chaotic regimes. `simulate` asks it with the
  regime of the supervisor: `nominal`, `degraded`, `critical` or `recovery`.

### Added — 2026-12-27 — CI compiles every feature combination of the Rust kernel and watches its tests

- The job `rust-msrv` checked the default features and left out the bindings. It compiles every combination of features
  of all six crates now, and the bindings in the stable-ABI form of the published wheels.
- The new job `rust-careful` runs the kernel's tests with cargo-careful 0.4.10, which lets the standard library check its
  own preconditions. The bindings are not part of it.

### Fixed — 2026-12-27 — the Rust kernel follows the rules of the Python supervisor (`spo-kernel` 0.5.13)

- `PyRegimeManager` went from CRITICAL straight to NOMINAL when a caller proposed or forced it. It enters RECOVERY now.
  The hold counts only consecutive proposals of the same regime, and forcing the current regime ends it.
- `PySupervisorPolicy.decide` proposed nothing when an order parameter was not finite or above 1, even with a hard
  violation. It proposes the actions of CRITICAL now, as the Python policy does.
- `PyRegimeManager` and `PySupervisorPolicy` accepted a hysteresis that is negative or not finite, and booleans. They
  raise `ValueError`, also for a negative step count, which raised `OverflowError`.
- `==` in a guard of `PyPetriNet` and in a rule of `PyRuleEngine` held within 1e-12. It is exact.
- `PyImprintModel.update` ignored an exposure of the wrong length and applied a negative one. It raises `ValueError` and
  leaves the imprint unchanged. **In Rust, `ImprintModel::update` returns a `Result` now.**
- The `rust` extra asks for `spo-kernel>=0.5.13`. The Rust guide lists the differences that remain.

### Fixed — 2026-12-27 — QueueWaves reported failures of healthy services

- A watch over independent services raised a cascade alarm at every tick, called a cluster without any agreement critical
  and proposed to couple it more tightly. The pipeline measures the phases of the scraped signals themselves now, over
  the whole window, takes high coherence of the watched layer as harmful, and compares it with what independent services
  reach by chance (`thresholds.chance_sigma`, `r_bad_limit`). **Values and alarms of an existing deployment change.**
- A cascade needs a watched layer. Layers that only follow the same load are not reported.
- A window needs at least 16 samples. A missed scrape keeps the samples of all services aligned, a query that returns
  several series is refused, and a service without data is named in `missing`.
- `/api/v1/check` and `spo queuewaves check` analyse a window of their own. The endpoint used to add samples to the
  running watch and move its regime.
- An alert that no sink accepted began its cooldown, and a storm that turned critical was held back by its own warning.
  The cooldown counts per sink, service and severity from a delivery on.
- `spo queuewaves serve` ignored `server.host` and `server.port` of the file. `--host` and `--port` override them.
- `spo queuewaves serve` and `spo serve` use the event loop of the standard library. With uvloop 0.24.0 a client that
  read the stream slowly received cut messages.
- The templates watch the share of failed requests of three services. The guide described alerts, sinks and a simulation
  that do not exist; it says what is measured now, and `examples/prometheus_queuewaves.py` uses the real pipeline.

### Fixed — 2026-12-27 — samples and requests that were counted wrongly

- A bucket of the rate limiter took the refill back when the clock was set back, and the next step forward refilled it a
  second time. It keeps the latest time it has seen now, and without a timestamp it reads the monotonic clock.
- `SampleBuffer.get_recent` returned a view for some positions of its ring, so that later samples changed an answer that
  the caller already had. It always returns a copy.
- `SimulatedBoardAdapter` answered before `start` and after `stop`, and reading one channel moved the time of all others.
  It answers between `start` and `stop` only, as the real board does, and each channel continues where it ended.
- One sample too large to have a finite deviation from its mean made `GridModalStreamMonitor` refuse every later sample
  until it had left the window. That sample is refused itself now.
- A gossip node identifier with a space or a line break around it was accepted and stripped. It is refused.

### Fixed — 2026-12-27 — an imprint acts on the channels that its binding names

- `imprint_model.modulates` was read and ignored: `simulate`, the live server and the runners of the domain packs always
  modulated coupling, lag and bifurcation parameter. `ImprintModel` takes the list now. **Runs of a binding that names
  fewer than all three channels give other numbers.** A binding without the key still modulates all three, and an
  unknown name is refused.
- The live server integrated amplitude mode without the `mu` channel, so its amplitudes differed from `spo run`.
- `benchmarks/results/orchestration_uplift.json` holds the new measurement, and a test repeats it. The uplift of
  `chemical_reactor` is negative now, and its closed loop depends on the rounding of the engine that runs it.
- The imprint pages described an additive lag, negative exposure, `to_dict` and a parity test that do not exist. The
  parity test between the Rust and the Python model exists now.

### Fixed — 2026-12-27 — a mesh node that reported a start without a thread

- `GaianMeshNode.start` returned without an error on a node that had been stopped, and the second call reported it as
  running. A stopped node now always refuses; a system without a free thread leaves nothing half started.
- `stop` waits for both threads before it closes their socket, and no longer for the next heartbeat interval.
- A refused `update_local_state` had already replaced the order parameter, and peers received it with the old phase.
- A peer whose heartbeat lies in the future of a clock that was set back is stale, not active until the clock catches up.

### Fixed — 2026-12-27 — safety promises that a protocol net could bypass

- With a `protocol_net`, a hard boundary violation did not force CRITICAL: the marking of the net alone set the regime.
  `SupervisorPolicy` now proposes CRITICAL for every hard violation; the net keeps its sequence.
- CRITICAL could go straight to NOMINAL when a net or an operator asked for it. `transition` and `force_transition`
  enter RECOVERY first, as the safety analysis states.
- A guard on `stability_proxy` never fired in `simulate`, because the run did not supply the documented metric.
- The audit log of a run held only the last 200 events, and each source counted its own steps. It now holds every event
  under the step of the run.
- `hysteresis_hold_steps` counted different proposals together and went on counting after a forced transition.
- One failing subscriber of the `EventBus` kept the event from the others and broke the decision; it is logged instead.
- `Marking`, `PetriNet` and `PetriNetAdapter` copy what they are given; a refused marking emptied the caller's dictionary.

### Fixed — 2026-12-27 — an honest audit log could fail its own verification

- A record that a signed log refused (a value that is not finite JSON) still used up a sequence number, so everything
  after it was reported as altered. The logger and the event stream change their state only for a record they write.
- Two or more number keys in a payload were hashed in the order of numbers and read in the order of text (`2`, `10`
  against `"10"`, `"2"`). The chain failed from that record on and the event stream could not be read at all. Keys
  become text before the payload is hashed.
- An event type without a UTF-8 encoding reached the JSONL log and not the stream; it is refused before both.
- `AuditLogger.close` reported the result of an earlier look at the stream when records had followed it, and left both
  files open when the stream could not be read.
- A log whose last line end was lost can be continued; the next record had been written into the same line.

### Fixed — 2026-12-27 — the corpus fetcher verifies what it fetches

- `tools/fetch_real_corpora.py` never compared a digest, and `verify` counted files. `tools/real_corpora.json` names the
  53 files of the four corpora with source, licence, size and SHA-256 now; a file that differs is refused, and `verify`
  ends with exit code 1 when one is missing or differs.
- A source that ignored the request to continue a file had the whole file appended to the first part.
- The Dakos records come from a fixed commit in place of the branch `master`.
- Without `unzip` the PSML archive could not be unpacked, because most of its entries are Deflate64; the tool says so.

### Removed — 2026-12-27 — PhysioNet credentials of the corpus fetcher

- `--physionet-user`, `--physionet-password` and their two environment variables are gone. Both PhysioNet corpora are
  open; the installation guide and the detector report asked for an account that nobody needs.

### Added — 2026-12-26 — every picture and paper has a licence entry, and CI lints all of them

- `REUSE.toml` names 20 pictures and typeset papers that only the entry for all files had covered. A test requires an
  entry of its own for every tracked picture, font, recording and PDF.
- The `pre-commit` workflow ends with `reuse lint`, installed from `requirements/precommit-tools.txt`.

### Fixed — 2026-12-26 — two install commands lost their version bound in the shell

- `pip install sc-neurocore>=3.13.0` in `examples/neurocore_cosimulation.py` and in
  `adapters/synapse_coupling_bridge.py` had no quotation marks: the shell wrote a file named `=3.13.0` and pip saw no
  bound.
- `tests/test_documented_install_commands.py` reads every `pip install` in the Markdown and Python files. Each names a
  distribution that was looked up on PyPI and an extra that `pyproject.toml` defines, and quotes a version bound.

### Fixed — 2026-12-26 — the Helm chart installs the image of its release

- `deploy/helm` named the image `0.5.0`, which the registry does not hold, so an installation ended in a failed image
  pull. The chart takes the image of its own release now; `image.tag` still names another.
- `service.port` changed the port of the container too, while the image listens on 8000: with another value no probe
  passed. It changes only the Service now.
- `apiKeySecret` names a Secret with the key for `/api/step` and `/api/reset` and turns production mode on.
- `docs/guide/production.md` describes the chart, and its example pulls an image that exists.
- CI lints and renders the chart with Helm 4.3.3 and starts the release image under the restrictions of the chart.
  `tools/check_version_sync.py` reads the chart and the page as well, takes `--root`, and names a place with an empty
  version, where it had read the next line as the version.

### Added — 2026-12-26 — import contracts between the four product layers

- The `module-linkage` job runs `lint-imports` with three contracts in `pyproject.toml`: the core reaches neither the
  runtime nor the integrations, the integrations do not reach the runtime, and neither reaches an experimental part
  other than the accelerators. An import through other modules counts; `tools/check_product_boundaries.py` reads
  direct imports only. All three hold on the present source.
- `tests/test_import_contracts.py` compares the contracts with the map of that tool.

### Fixed — 2026-12-26 — the API pages show parameters, return values and exceptions as tables

- `mkdocs.yml` read the docstrings as Google sections, while the source writes NumPy sections. That style recognises 1
  of the 1,420 lists of parameters in the package; the pages showed the others as plain text. The setting is `numpy`
  now, and the types in the tables link to their own entries.
- 39 of the 367 documented names stand on two or three pages, and each page registered the address. One page keeps it
  now: the page of the module, otherwise the overview; a guide only where no reference page has the module.
- Seven pages rendered a module, or parts of it, twice. The second rendering is removed.
- `tests/test_docstring_sections.py` reads every docstring in the style that `mkdocs.yml` names and requires each
  underlined heading to become its section, for parameters that exist. `tests/test_api_docs_navigation.py` requires
  one address for each module.

### Fixed — 2026-12-26 — the browser engine hands out copies and refuses arrays of another length

- `WasmEngine.get_phases` returned a window into the memory of the module, so an array that a page had read changed
  with the next step and became empty when the memory grew. It returns a copy now.
- `step` and `run` left the last oscillators where they were when `omegas` was too short, and ignored values past the
  last oscillator. `set_phases` stopped the module. All three throw an `Error` that names both lengths, and the
  engine keeps its phases. `new WasmEngine(0)` throws as well.
- The crate `spo-wasm` forbids `unsafe` code and drops `serde` and `serde_json`, which it never used.
- The documentation workflow runs the JavaScript tests against the module that it built. Those of the module were
  skipped in hosted runs, because no workflow builds it where they look for it.

## [1.7.1] - 2026-12-27

### Upgrade notes

- Installations of 1.7.0 with the `rust` extra hold the old kernel `spo-kernel` 0.5.11. Update both packages:
  `pip install --upgrade "scpn-phase-orchestrator[rust]==1.7.1"` installs the kernel 0.5.12 with the repairs.

### Security — 2026-12-26 — python-dotenv 1.2.5

- `python-dotenv` 1.2.4 → 1.2.5 in every lock, and 1.2.5 is the lowest release for `server`, `queuewaves` and
  development. Up to 1.2.4 its command `dotenv list --format=shell` writes the names of variables unquoted, so a crafted
  `.env` file can run a command (GHSA-3f4c-pq79-c39p). It is installed with `uvicorn`; SPO does not call it.

### Changed — 2026-12-26 — toolchains, images and locks at current releases

- Rust 1.100.1 → 1.101.0 in `Dockerfile`, maturin 1.17.0 → 1.17.1, action-gh-release 3.1.0 → 3.1.1, and a newer digest
  of the fuzzing base image.
- fastapi 0.168.4 → 0.168.5, hypothesis 6.177.3 → 6.179.0, juliacall 0.9.37 → 0.9.38, markdown 3.11.4 → 3.11.5,
  rpds-py 2026.9.1 → 2026.12.2, turbohtml 1.17.5 → 1.18.1, and the stubs `types-jsonschema` of 2026-12-24, `types-pyyaml`
  and `types-defusedxml` of 2026-12-26.
- Rust: cc 1.15.0 → 1.16.0, proc-macro2 1.0.107 → 1.0.112, wasm-bindgen 0.2.130 → 0.2.131, js-sys and web-sys 0.3.107 →
  0.3.108. `Cargo.lock` names `tokio`, which js-sys uses only for Emscripten; no build of SPO contains it.
- Studio web: vite 8.4.5 → 8.4.6 and pnpm 12.30.1 → 12.31.0; 18 packages that it takes indirectly are at the newest
  release their ranges admit.

### Fixed

- `spo-kernel` is released again, as 0.5.12, and the `rust` extra asks for it. Release 1.7.0 changed the kernel but left
  its version at 0.5.11, which PyPI held since release 1.5.0, so the upload left the new files out. An installation of
  1.7.0 with the kernel from PyPI therefore lacks the repairs that its notes describe for Rust: `rk45` steps still move
  the phases for the wrong time, a phase that ends a rounding error below zero still ends some engines with an error,
  and repeated Petri arcs and a cooldown in Rust still count wrongly. Called directly, `poincare_section_rust` still does
  not end for a trajectory without samples. An installation without the kernel, a kernel built from the source and the
  container image are not affected.
- `tools/check_kernel_version.py` refuses a kernel that differs from the first release of its version. It runs in CI, in
  the local preflight and before every upload.
- Rust kernel, called directly: an array whose length does not match its counts raises `ValueError` and names both. It
  aborted the call with a `PanicException` before, or the values beyond the array were never read. A group index that
  names no oscillator is refused; negative ones were dropped without a word.
- Rust kernel: a result, or the state of a stepper, too large for the memory raises `MemoryError`. It ended the Python
  process before.
- Rust kernel: the swing-equation, splitting, swarmalator, hypergraph and simplicial runs return the refusal of their
  stepper as `ValueError` instead of a panic; the Rust functions return `SpoResult`. `SimplicialStepper::run` and
  `SplittingStepper::run` check their inputs as `step` does.
- Rust kernel: a phase step of many whole turns is reduced at once. The loop took one turn at a time and did not end
  for steps above 2^56, about 7.2e16.
- A branch profile states the year in which it was made in its ownership lines. The tests of the licence files accept
  the year of the last change, from 2026 to the current one, the same in both lines.
- `TopologicalIntegrationObserver` returns a plain `bool` and `float`. The NumPy values it returned before could not be
  written as JSON.
- `extract_initial_phases` takes the number of states of each symbolic family from that family. It used the number of
  the first one for all of them and did not check the others. In the domain pack `traffic_flow` two of the 14 start
  phases change; the other shipped packs start as before.
- `tools/benchmark_summary.py` runs the scripts with its own interpreter and from any folder, and prints the time of each.
  It needed a command `python` and the repository root, and called a script that prints "Error" first a failure.
- `benchmarks/sl_benchmark.py` runs again. Its random coupling had a diagonal, which the engine refuses.
- `tools/preflight.py` reports a tool that is not installed as a failed gate instead of a traceback, and refuses an
  unknown option. It ignored one, so a misspelt `--no-tests` ran the tests.
- The request log of `spo serve` writes the path percent-encoded. A control character of a request reached the log as it
  was and could act in a terminal that shows it; line breaks and tabs were left out.
- The Mojo adapter for ordinal patterns refuses a code that is not a whole number. It rounded the code before the check,
  so 0.4 passed as 0.
- A checkout with its own Go or Mojo files: a file that fails or prints nonsense no longer stops the import of
  `upde.envelope` and `upde.splitting` or the first call into `upde.order_params` and `upde.pac`. These modules time
  every owner first and now pass over one that refuses.
- `spo doctor` reports a Rust kernel whose supervisor probe fails, whatever the error. Only four kinds were expected; any
  other, such as a `RuntimeError`, ended the command with a traceback.
- `spo doctor`, the README and the guides name the extra `rust`, which installs the compiled kernel `spo-kernel` from
  PyPI. They said that the kernel is not there or has to be built from the source. The help for a failed build named a
  command that itself ends with an error.
- A JAX that is installed but does not start, as on a processor without AVX2, counts as not available. `upde.jax_engine`
  can be imported and its `HAS_JAX` is `False`; the exports of `nn` and `spo supervisor-baseline-experiment` are refused
  with the reason. Each of them ended in the `RuntimeError` of jaxlib.
- A Go, Mojo or Julia accelerator that fails while it computes is reported as the measures document it: `backend="auto"`
  takes the NumPy reference, and a named backend raises `RuntimeError`. Until now the `ValueError` of the Go or Mojo
  adapter or the exception of `juliacall` came through. A function without such a rule raises an error that is both, a
  `RuntimeError` and a `ValueError`.

## [1.7.0] - 2026-12-25

### Upgrade notes

Security and safety; update every installation that uses one of these:

- A single UDP datagram from any sender that reached the port could end the receiving thread of `GaianMeshNode` in
  releases 0.5.0 to 1.6.0.
- `OpcUaPhaseBridge` of releases 0.10.0 to 1.6.0 connected without signature and encryption, whatever security was
  configured. A configuration with a security policy now needs `client_certificate`, `client_private_key` and
  `server_certificate`.
- `RedisStateStore` of releases 0.6.0 to 1.6.0 accepted a TLS certificate issued for another host, if a `redis` client
  before 6.0 was installed.
- `LocalHTTPScaffoldProvider` of releases 0.6.0 to 1.6.0 followed redirects and sent the API key along, also to another
  host. A redirect is now an error: set `SPO_LLM_ENDPOINT` to the final address.
- `PlasmaControlBridge.import_lyapunov_verdict` could report a state as stable that the guard of scpn-control had
  refused.
- `build_runtime_control_certificate` could return `verified_non_actuating` without any passed check, and
  `build_intergenerational_policy_inheritance` signed children that the lineage had blocked.

Incompatible: numerical results change.

- `method="rk45"`: a step now lasts exactly `dt`; it covered up to ten times `dt` before. A step that cannot meet its
  tolerance raises `ValueError`. `DopplerEngine` and `MovingFrameUPDEEngine` use this method by default.
- A policy action on `K` with the scope `layer_n` acts on layer n; it acted on oscillator n before.
- A policy rule with `cooldown_s` fires again after its cooldown; it fired once in a run before.
- `PredictiveSupervisor`, `FEPPredictiveSupervisor` and `VariationalPredictor`, `ControlBarrierFilter` with a barrier
  that bends, `sync_warning`, `find_optimal_noise`, `identify_frequencies`, `identify_binding_spec`,
  `WaveletExtractor`, the phase of `LSLBCIBridge`, the mean phases of the uncertainty module and synchrophasor
  frequencies in the floating-point format give other values. The sections below say why.

Incompatible: calls that returned an invented, stale or arbitrary value now raise an error.

- `ModbusAdapter` raises `ConnectionError` instead of returning zeros. `LSLBCIBridge.get_instantaneous_phase` raises
  `RuntimeError` when there is no current phase. `MqttPhaseBridge.collect_live` raises `ConnectionError` when the broker
  refuses the login or a topic, and an error on a message it cannot decode. The Remanentia bridge raises an error on
  HTTP 401 and 403.
- The Prometheus adapter and QueueWaves refuse a query that selects several series; aggregate it, for example with
  `sum`. `/api/v1/health` of QueueWaves answers 503 when the watch has ended.
- `RedisStateStore` raises `ConnectionError` and `RuntimeError` instead of the errors of the package `redis`.
- `BrainFlowAdapter` refuses a negative channel and the OpenBCI WiFi Shield boards. An FMI step must advance time.

Incompatible: input that is refused now.

- `GaianMeshNode` accepts heartbeats only from its configured `peer_addresses`. A node built without them receives
  nothing.
- The policy loader refuses two rules of one name, an unknown knob, and a truth value where a number belongs. A Petri
  net with repeated names is refused as well.
- A federated aggregate refuses a second update of a node, and a transport envelope must carry the update of its own
  node.
- A supervisor checkpoint of schema version 1 is refused, also with `resume=True`. Load it once with
  `accept_unverified_v1=True` and save it to convert it.
- `QPUDataArtifact.from_json` and `read_qpu_data_artifact` refuse a record over 32 MiB, which is about 1100 oscillators.

Incompatible: written formats.

- The neuromorphic schedule manifest has `schema_version` 2; build manifests of version 1 again.
- The formal exports for TLA+ start `tlc` instead of `tlc2.TLC`, and names that a checker reserves get a prefix.
- FMI: `CoSimulationSlave.variables` starts with `time`, and the instantiation token of every model changes.

Installation:

- Older releases of several packages are refused, because they have published faults; the section of 2026-12-24 on the
  declared ranges names them.
- The extra `full` needs pymodbus 3.8.6 or later, `otel` OpenTelemetry 1.45.2 or later, `quantum` and `scpn-all`
  `scpn-quantum-control` 0.9.3 or later. New extras: `redis`, `lsl` and `brainflow`.
- The QueueWaves image built from `docker/Dockerfile.queuewaves` of releases 0.6.0 to 1.6.0 does not start. Build it
  again from this release.
- The file `sbom.json` of releases 0.5.4 to 1.6.0 lists the tools of the release build instead of the package's
  dependencies. Do not use it for an audit.

The semantic-versioning guarantee covers the 29 names in `scpn_phase_orchestrator.__all__`. Five of them changed since
1.6.0. `UPDEEngine`, `SparseUPDEEngine` and `StuartLandauEngine` keep their signatures, but their method `rk45`
integrated a wrong time and is corrected. `QPUDataArtifact` has the size limit. `AuditLogger` has two new optional
arguments. The definitions of the other 24 are the same. The other incompatible changes concern names outside this
guarantee.

### Security — 2026-12-24 — the declared ranges start at repaired releases

- The ranges in `pyproject.toml` admitted releases with published faults, so an environment that held one could keep it.
  Lowest releases now: `urllib3` 2.8.1; for `server` and `queuewaves` `fastapi` 0.163.2 and `starlette` 1.11.2; for
  `queuewaves` `websockets` 17.4; for `studio` `streamlit` 1.54 and `gitpython` 3.2.1; for `otel` OpenTelemetry 1.45.2;
  for `notebook` `jupyterlab` 4.6.7, `jupyter-server` 2.21.3 and `tornado` 6.6.2.
- Both HTTP servers declare header parameters, which FastAPI from 0.123.2 to before 0.157 can process in quadratic time.
- For development `filelock`, `httpx2`, `mistune`, `mkdocs-material`, `msgpack` and `pymdown-extensions` are raised as
  well, and `setuptools` for the build. The lock files held repaired releases already.
- `BrainFlowAdapter` refuses the three OpenBCI WiFi Shield boards. It has no setting for their address, so `start` failed
  with them in every case, but only after a search of the network in which BrainFlow can read past the end of a reply.
- No repaired release exists yet for `anyio` 4.16.0 and `brainflow` 5.24.0. SPO does not call `run_process` or
  `open_process` of AnyIO. The published faults of BrainFlow concern the WiFi Shield boards.
- The README named Starlette 1.0.1 as the lowest release. A test now compares it and the requirement files with
  `pyproject.toml`.

### Fixed — 2026-12-23 — the coupling graph shows both directions

- `network_graph_json` read only the upper triangle of the coupling matrix, so an influence of a lower-numbered
  oscillator on a higher-numbered one was missing from the graph. Both weights of a pair are now read. Two equal weights
  give the same single link as before. Different weights give one link per direction with `"directed": true`; the link
  runs from the oscillator that acts to the one that is moved.

### Fixed — 2026-12-23 — the visualization stream starts with websockets 14 and later

- `VisualizerStreamer.start` returned without an error but no client could connect with websockets 14.0, 15.0.1 or 17.4,
  the release in the lock files. The server now starts with these and still starts with 12.0 and 13.1.
- `start` returns when clients can connect and raises `RuntimeError` if the port is in use. `stop` closes the
  connections, frees the port and waits for both; before, the port stayed in use.
- A broadcast that JSON cannot express leaves a warning in the log. It used to disappear without a trace.

### Fixed — 2026-12-23 — the SYNAPSE_CHANNEL bridge survives the end of its connection

- `SynapseChannelBridge.listen_once` raised the exception of the WebSocket library when the hub closed the connection. It
  now logs `synapse.listen_once_connection_closed` and returns; the new property `connected` is then `False` and
  `connect` opens a new connection. `connect` on a connected bridge closes the earlier connection.
- Heartbeat intervals are measured with a clock that never runs backwards. A correction of the system time could give a
  negative interval and a wrong phase.

### Fixed — 2026-12-23 — the Modbus/TLS adapter connects

- `SecureModbusAdapter` could not open a connection with pymodbus 3.6.9 to 3.16.3. The library does not name the server
  when it opens the TLS connection, and the adapter's check of the host name then refuses it. The adapter now supplies
  the configured host itself; the check of name and authority stays on.
- A lost connection raises `ConnectionError`, as documented, and no longer an exception of pymodbus. The next call
  connects again.
- Addresses and values outside 0 to 65535 raise `ValueError` before anything is sent.
- The `full` extra asks for pymodbus 3.8.6 or later (before: 3.5). Older releases leave out the Modbus/TCP header in TLS
  connections or report an open connection as closed.

### Fixed — 2026-12-23 — the plain Modbus adapter does not invent values

- Incompatible: `ModbusAdapter.read_holding_registers` raises `ConnectionError` when the device refuses the read. It used
  to return zeros, which nobody could tell from measured values.
- `ModbusAdapter.connect` raises `ConnectionError` if nobody answers. It used to return as if the connection were open.
- A lost connection raises `ConnectionError`. Addresses, values and counts outside the limits of the protocol raise
  `ValueError` before anything is sent.

### Fixed — 2026-12-23 — HTTP answers that break off

- The Prometheus adapter, the Remanentia bridge and the scaffold provider let an internal exception of Python through
  when a server sent a cut-off or malformed answer. They now treat it like an unreachable server.
- `spo demo --dataset URL` used the first part of a dataset when the connection broke. It now ends with a message, also
  when the server cannot be reached or the dataset is not usable CSV.

### Fixed — 2026-12-23 — the Prometheus adapter tells a wrong query from a dead server

- Incompatible: a result with several series raises `ValueError`. The adapter used to return the first one, which for an
  instant query is any of the matching targets.
- A query that Prometheus refuses (HTTP 400 or 422) raises `ValueError`, as documented. It used to be a
  `ConnectionError`, as if the server were unreachable.
- `fetch_instant` accepts a scalar result, for example from `scalar(...)`.
- The reference names the real default timeout, 10 seconds.

### Fixed — 2026-12-23 — the QueueWaves watch goes on

- A `NaN` or infinite sample, such as a rate divided by zero, ended the watch without a message while `/api/v1/health`
  kept answering `ok`. The sample is now skipped and logged. An answer that is not a JSON object, or a timestamp too
  large for a float, no longer ends the watch either.
- A WebSocket client that stopped reading held up the watch, and ended it when it left. Every client now has its own
  queue of 64 messages; a client that is slower misses the oldest ones.
- `/api/v1/health` answers status 503 with `"status": "stopped"` when an error has ended the watch, and the log names the
  error.
- `prometheus_url` and the address of an alert sink are refused when the configuration is read if they name no host or no
  valid port. A port that is not a number ended the watch after the start.
- Incompatible: a query that selects several series is refused, and its service gets no samples. The first series was
  used before, although Prometheus does not define their order. The example, the production template and the guide now
  aggregate with `sum`. A query with a scalar result is read.

### Fixed — 2026-12-23 — a gRPC call ends with its client

- `StreamPhases` kept its worker thread for the whole `interval_s` after the client had left, so a few cancelled streams
  with a long interval stopped the server. The pause now ends with the call. There is no pause after the last snapshot,
  and an interval beyond the range of the platform's clock no longer fails with `INTERNAL`.
- `Step` went on to the last of its `n_steps` after the deadline or a cancellation, with the simulation locked for every
  other gRPC and HTTP call. The batch now stops with the call. The steps made until then stay in the simulation, and the
  log gives their number.

### Fixed — 2026-12-23 — the OpenTelemetry guide sends data

- The example in the production guide could not be imported, and its meter provider had no reader, so no metric would have
  left the process. The new example was run against an OTLP receiver, which got the three metrics and the span.
- The adapter reference listed four metrics that the exporter never records. It now names `spo.r_global`,
  `spo.stability_proxy` and `spo.steps_total`.
- The `otel` extra no longer admits OpenTelemetry 1.20 and 1.22. `OTelExporter` fails with them, because they
  have no gauge for direct values.

### Fixed — 2026-12-23 — the Redis store checks the host name and does not wait without end

- With a `redis` client before 6.0 `RedisStateStore` accepted a TLS certificate that its authority had issued for another
  host. It now always checks the host name.
- A server that accepted the connection and did not answer held a call without a limit with such a client, and for 58
  seconds with version 8.2.1. The new parameter `timeout_s` (5 seconds by default) limits each of at most two attempts.
- Incompatible: the errors of the package `redis`, which are not the builtin ones, no longer escape. A server that does
  not answer or refuses the password raises `ConnectionError`, a refused command `RuntimeError`.
- Added the extra `redis`. The example in the adapter guide lacked the password and the CA bundle that the store requires.

### Fixed — 2026-12-23 — the LSL bridge reports a phase only when there is one

- After the end of a stream `LSLBCIBridge` went on returning the last phase, also after `stop()`, and used one processor
  core without a pause. Before the first samples it returned 0.0. Incompatible: `get_instantaneous_phase` raises
  `RuntimeError` when there is no current phase, and `is_running` turns false when the stream ends.
- The phase came from the unfiltered window at the point where the Hilbert transform is least accurate. For a rhythm of
  10.3 Hz the error was 0.97 rad, with an offset as in raw EEG 1.74 rad; a random phase has 1.81 rad. The bridge now
  uses `band_hz` (8 to 12 Hz by default) and the new `endpoint_phase`; the reference has the measured errors.
- `import scpn_phase_orchestrator.adapters` failed if `pylsl` was installed without its native library, as on ARM Linux.
- Added the extra `lsl`. A stream that carries text, lacks the channel or is too slow for the band is refused.

### Fixed — 2026-12-23 — the BrainFlow adapter keeps its board

- A second `BrainFlowAdapter` for a board ended the stream of the first one as soon as it was dropped. Now only the
  adapter that opened a session ends it.
- `start`, `get_channel_data` and `get_all_eeg` let an exception of BrainFlow through. They now raise `ConnectionError` if
  the board cannot be started or its session has ended, and `RuntimeError` before `start` and after `stop`. A second
  `start` lets the stream go on.
- Incompatible: a negative channel raises `ValueError`; it used to read a channel counted from the end. A number of
  samples below one, a buffer below one and an unknown board raise `ValueError` as well.
- The new extra `brainflow` installs BrainFlow 5.21 or later on Python 3.12 and later. Release 5.20.1 needs
  `pkg_resources`, which current releases of setuptools do not contain, and on Python 3.11 so do releases 5.21.0 to
  5.24.0. The extra installs nothing there, and the adapter says which Python it needs.
- `requirements/dev-lock-py311.txt` is resolved by uv. pip-tools 7.7.0 drops the marker of a requirement that belongs to
  an extra and locked BrainFlow for Python 3.11.

### Fixed — 2026-12-23 — the neuromorphic schedule is simulated before it says so

- `build_neuromorphic_schedule_manifest` compared its rate estimate with itself, so `simulator_parity_passed` was always
  true. It now simulates one second of the exported neurons and compares the intervals between spikes.
- The exported neuron parameters were wrong. In Lava 0.10.0 a neuron below threshold fired in every third step and one
  above it in every step. In PyNN a layer with an estimate of 0 Hz fired with 26 Hz. Both simulators now fire with the
  estimated rate to within 0.5 per cent; the guide has the numbers.
- Incompatible: the manifest has `schema_version` 2, `time_step_ms` and the Lava process `LIFRefractory`. The readiness
  audits block manifests of version 1; build them again.
- `build_lava_process` uses its argument `n_layers` and returns one row of neurons per layer. The guide says that no
  release of `lava-nc` installs on a Python that this package supports.

### Fixed — 2026-12-23 — a Petri transition with two arcs from one place

- `Transition` adds up the weights of repeated arcs to or from one place. Two input arcs of weight 1 from a place with
  one token used to enable the transition, and `PetriNet.simulate` then ended with an error; the Rust net fired and took
  the token once. Both now need two tokens.

### Fixed — 2026-12-23 — a forged proposal does not take a node's vote

- `build_bft_meta_orchestrator_manifest` counted a proposal with a wrong signature as the vote of the node it named and
  rejected that node's own proposal as a duplicate. Unverified proposals no longer count for or against a node.
- A node that signs two different proposals has no vote; before, the first one counted. Votes form a quorum only for the
  same payload after the same `previous_audit_hash`, which the manifest now contains.
- `quorum` must be an integer; `True` and `1.5` are refused. A key with surrounding whitespace verifies the signatures
  that `sign_policy_proposal` makes with it.

### Fixed — 2026-12-23 — the branch-risk gate refuses impossible order parameters

- `evaluate_multiverse_branch_risk` raises `ValueError` if `min_R` or `max_R` lies outside 0 to 1, or if `mean_R` or
  `final_R` lies outside `min_R` to `max_R`. Such a branch could be approved.
- A `topology_scale` of zero ranks as the least topology pressure; it used to rank as the highest.

### Fixed — 2026-12-23 — PRISM and TLC accept the exported models

- PRISM 4.12 and TLC of the TLA+ tools 1.8.0 refused the exported models of protocol nets, and TLC those of all shipped
  policies. They now read them and find the number of states that the runtime reaches. The CI job `prism-tlc-exports`
  checks this with PRISM 4.12 and TLA+ tools 1.7.4 for protocol nets and for every shipped policy with rules. The files
  of release 1.8.0 are replaced upstream after every change, so CI cannot pin them.
- `spo formal-export --export package` has the new options `--metric NAME=VALUE`, `--regime NAME` and
  `--artefact-dir DIR`. With them it writes the files and the complete commands for PRISM, TLC and Z3.
- Incompatible: the TLC command starts `tlc` instead of `tlc2.TLC`, which is a Java class and no program. Write
  `--checker-path tlc=...`.
- Incompatible: names that a checker reserves get a prefix, for example `m_R` for the metric `R` in PRISM. The constants
  of a TLA+ model hold the level of a metric among the thresholds. `PrismExport.constants` and
  `TLAExport.configuration` write the values of a scenario.
- Incompatible: the exports refuse a net without places, repeated names, and metric values of 2^53 or more for PRISM.
- The PRISM label `token_bound_blocks` marks the states where a transition did not fit into the token bound.

### Fixed — 2026-12-23 — a policy rule with a cooldown fires again

- The simulation and the scripts of 23 domain packs move the clock of the policy engine. It stood still, so a rule with
  `cooldown_s` fired once in a run and never again. Runs of a policy with such a rule can give other results.
- Rounding of the clock does not delay a firing: with a period of 0.2 s, a cooldown of 0.6 s ends after three periods, in
  Python and in Rust.
- `spo policy-dry-run` takes the time step and the control period from the header of the log. It counted one second for
  each step and evaluated the policy in every step. For the log of a simulation and its own policy, the rules now fire in
  the steps in which they fired in the run.
- `spo policy-dry-run` names the metrics that the log does not hold, and reports a malformed log without a traceback. A
  rule with several actions counts as one firing.
- The audit log records what the dry run needs: `metrics` and `control_regime` in the steps, `control_interval` in the
  header.

### Fixed — 2026-12-23 — a sine in one channel has a frequency

- `autotune.identify_frequencies` returned 0 Hz for channels that each hold one sine, because one sample of a channel does
  not show the state of an oscillation. It now uses delayed copies of the channels. Three sines of 9, 10 and 11 Hz in
  noise of half their amplitude are found with an error of at most 0.02 Hz in twenty runs.
- Offsets and units of the channels no longer decide which modes are kept. `n_delays` sets the number of samples in one
  state. Without `n_modes` at most two modes, which is one oscillation, are kept for each channel.
- The function takes longer: 46 ms instead of about 2 ms for 16 channels of 1000 samples.

### Fixed — 2026-12-23 — the examples of the documentation run

- 48 calls and imports in 17 pages named functions, methods or arguments that the package does not have, among them the
  quick start of the first page. They are replaced, and a test compares every documented call with the code.
- The page of the distributed phase gossip describes the fields, the time stamps and the results of the module.

### Fixed — 2026-12-23 — the predictive supervisor uses the coupling of the whole network

- `PredictiveSupervisor` gave its forward model the mean coupling of one pair. The engine adds the coupling of all
  neighbours, so the model was too weak by the number of oscillators and predicted a loss of coherence for networks that
  synchronise. With 200 oscillators the error of R after one second falls from up to 0.42 to at most 0.05.
- Phase lags enter the prediction with their cosine, and negative couplings with their sign. Both were ignored.
- The two examples of the control systems guide run.

### Fixed — 2026-12-23 — the barrier filter solves the condition of the next state

- `ControlBarrierFilter.filter` solves `h(x + f + g·u) ≥ (1 − γ)·h(x)` on every linear piece of the network. It used the
  tangent of the barrier at `x`. With a barrier that bends and a verified certificate, 121 of 1,000 random steps from safe
  states left the safe set; now none does. Filters with a linear barrier return the same controls as before.
- `FoundationModelGovernor` rejects a proposal when no control within the bounds satisfies the condition, and holds the
  previous action. It reported `constrained` and returned the control that came closest.
- `FoundationModelGovernor` refuses a filter whose control bounds are wider than its own.
- The SMT-LIB artefacts of `PolicyCBFAdmissionGate` hold exact numbers and the piece of the barrier that contains the
  action. Z3 refused 189 of 400 correct decisions of the old artefacts because their numbers were rounded.
- New: `NeuralBarrier.along_line`, `ControlBarrierFilter.constraint` and `BarrierConstraint`.

### Fixed — 2026-12-23 — a federated node counts once

- `build_federated_meta_orchestrator_manifest` refuses a second update of a node. Three updates of one node met a minimum
  of three nodes, and each of them weighed in the mean.
- Clipping no longer turns an update with values above 1e154 into zeros, here and in the secure aggregation.
- An integer beyond the range of a float is refused with `ValueError` in the four federated modules; `OverflowError`
  escaped.
- The documentation says that this aggregate carries no noise: the privacy parameters are only recorded.

### Fixed — 2026-12-23 — the Hodge decomposition accepts a backend in every unit of the coupling

- `hodge_decomposition` compared a backend with the NumPy reference by a fixed difference of `1e-12`. A named backend was
  therefore refused for its round-off when couplings reached about `1e4`, and with couplings of about `1e-13` even an
  answer of zeros was accepted. The accepted difference is now measured by the largest flow. For a largest flow of 1 it
  is the same as before.

### Changed — 2026-12-23 — the Hodge decomposition of densely coupled networks

- The curl part was solved with a matrix of one row per triangle. It is now solved in the space of the edges if the
  network has fewer edges than triangles, in Python, Rust, Go, Julia and Mojo. The results agree to round-off. For 24
  completely coupled nodes the NumPy reference took 6.6 s before and 0.03 s now. For 64 nodes the old matrix alone needed
  12.9 GiB; the calculation now takes 3 s on one thread.
- `betti_one` counts the ranks from the same eigenvalues as the projections.

### Fixed — 2026-12-23 — the Mojo programs find LAPACK on every Linux distribution

- `mojo/hodge.mojo` and `mojo/spectral.mojo` opened `liblapack.so.3` at its Debian path. They now give the system loader
  only the name of the library.

### Fixed — 2026-12-23 — two repository checks

- `tools/check_test_module_linkage.py` compared names as text, so `supervisor.formal_export` in a test also counted for
  `supervisor.formal`. It now reads the imports, the strings in use and the opening docstring of every test file and
  compares complete names. Three test files name the module that they test.
- The push hook with `SPO_PREPUSH_FULL=1` ended before its secret scan and its lint. Both now run in every push.
- The push hook finds the Python of a virtual environment on Windows too. It used to start whatever `python3` was there.

### Fixed — 2026-12-23 — the Phase-SINDy coverage check keeps other coverage data

- `tools/phase_sindy_coverage.py` erased the data file that `COVERAGE_FILE` names, or `.coverage` in the working
  directory. It now keeps its own analysis in memory.

### Changed — 2026-12-23 — CI builds the Mojo programs four at a time

- The job `mojo-backend` compiled the 35 programs one after another. A program that does not compile is still reported
  by name, and the others are still built.

### Changed — 2026-12-23 — development dependencies

- The `dev` extra and `requirements-dev.txt` name `defusedxml`, which tests import, and add `types-defusedxml`. The type
  check of the tests now has no open finding, and its baseline is empty.
- asyncua 3.0.0 → 3.0.1, python-discovery 1.9.15 → 1.9.16 and codecov-action 7.1.1 → 7.2.0.
- `types-jsonschema`, `types-protobuf` and `types-pyyaml` move to their stubs of 2026-12-23, jsonpointer 3.12 → 3.13,
  tomlrt 2.3.7 → 2.4.0, thiserror 2.0.21 → 2.0.24 and `@vitejs/plugin-react` 6.3.1 → 6.4.0.
- Cargo resolves the Rust workspace only to releases that support Rust 1.89, its oldest compiler. `wide` therefore stays
  at 1.7.1; 1.8.0 needs Rust 1.90.

### Changed — 2026-12-23 — the images build with the current Rust release

- The Rust builder of `Dockerfile` installs Rust 1.95.0 → 1.100.1 with rustup 1.29.1 → 1.29.4, the compiler that CI
  uses.
- The images take newer digests of the Python 3.13 base image and of the fuzzing base image.
- Dependabot offers only new digests of the Python 3.13 base image, because the package supports Python 3.11 to 3.13.

### Fixed — 2026-12-23 — morphogenetic supervisor reports the changes it makes

- `MorphogeneticTopologySupervisor.step` listed an edge as grown or shrunk by the wanted amount, also when the limits
  of the coupling cut that amount or left the edge as it was. `grown_edges` and `shrunk_edges` now hold the change of
  the returned coupling, and an edge that did not move is not listed.

### Fixed — 2026-12-23 — a K action on a layer reaches that layer

- Incompatible: a control action on `K` with the scope `layer_n` scales the couplings within layer n and those that
  join it to other layers. A run used the number of the layer as the number of an oscillator and scaled the couplings
  of oscillator n. Both agree only if every layer up to n has one oscillator.
- A layer that the binding does not have raises `ValueError` and names the known layers.

### Fixed — 2026-12-23 — the multiverse engine uses every mask it is given

- `topology_masks` given together with `branch_specs` was checked for its length and then ignored. The masks now act
  as they do with `branch_action_sets`.
- Two masks for one branch, and `branch_specs` together with `branch_action_sets`, raise `ValueError`. One of the two
  used to be dropped without a message.

### Security — 2026-12-23 — policy inheritance signs only what the lineage recorded

- `build_intergenerational_policy_inheritance` signed any child it was given: one that was changed after the review,
  one of another lineage and one that the lineage had blocked. It now raises `ValueError` unless the hashes of the
  lineage, of its parent genome and of the child match their content and the child is an accepted candidate of that
  lineage.
- `build_intergenerational_policy_inheritance_history` refuses a manifest that inherits a child the lineage does not
  hold. It carries the signatures over and does not verify them, because it has no key; the reference says so.

### Fixed — 2026-12-23 — the text of a mutated policy keeps the other numbers

- The policy text of a candidate rounded every number to 12 digits. A rule that the mutation did not touch could
  change, for example from `R > 0.9999999999999` to `R > 1`, which no order parameter meets. Numbers are now written
  so that they read back unchanged.
- The reference of `run_offline_evolutionary_supervisor_search` says what the search does: no candidate is run, and
  every generation starts from the parent policy.

### Fixed — 2026-12-23 — records of Petri net and topology mutations name the real change

- The Petri net mutations recorded another arc than the one that was added, and the list of all guards after a changed
  guard weight was empty. The search for a free arc could miss one that exists. `candidate_hash` follows from the
  record.
- A token bound that the limits leave as it was is blocked with `token_bound_unchanged` and no longer offered as a
  change.
- Incompatible: a net with two places, two transitions or two guards of one name raises `ValueError`.
- The communities in the record of a bridge stand in the order of its nodes. `max_add_candidates` must be a positive
  integer; `True` and `2.5` were accepted.

### Fixed — 2026-12-23 — the spectral benchmark runs where a compiled backend is present

- `benchmarks/spectral_benchmark.py` ended with an `AttributeError` as soon as a Mojo, Julia or Go backend could be
  loaded. The Julia job of the CI now runs its parity check with a real backend.

### Security — 2026-12-23 — a transport envelope must carry the update of its own node

- `validate_federated_transport_batch` accepted an envelope of one node that carried the update of another, and any
  text as `envelope_id`. Both now raise `ValueError`.
- The documentation called `envelope_signature` and `preflight_signature` signatures. They are SHA-256 digests without
  a key: they reveal a changed field but do not prove who built the record. The pages, the command help and the
  reference say so.
- The deployment preflight now lives in `supervisor.federated_transport_preflight`. Its names can still be imported from
  `supervisor.federated_transport`.

### Security — 2026-12-23 — a runtime certificate needs a required property

- `build_runtime_control_certificate` returned `verified_non_actuating` for a package without a required property,
  with no checker result at all and also when its only result had failed. Such a certificate is now `blocked`.
- The readiness record of another command than the package asks for raises `PolicyError`. The certificate used to
  accept it as evidence for the package.
- `certificate_hash` follows from the record also when several required properties are missing.

### Fixed — 2026-12-23 — the policy loader refuses rules that cannot work as written

- Incompatible: two rules of one name raise `ValueError`. Cooldown and firings are counted by name, so the second rule
  could be switched off by the first.
- Incompatible: an action on an unknown knob raises `ValueError` and names the known ones. A run recorded such an
  action and applied nothing.
- `value: yes` was read as 1.0. A truth value where a number belongs is now refused.

### Fixed — 2026-12-23 — one step of the adaptive method lasts `dt`

- Incompatible: with `method="rk45"` a step now covers exactly the configured `dt`, in as many substeps as the
  tolerance needs. Until now it covered the last step proposal, which grew to ten times `dt`: 100 steps of 0.01
  integrated 9.86 time units, while the clock of the engine showed 1.0. Every result computed with `rk45` in more than
  one step changes.
- This concerns `UPDEEngine`, `SparseUPDEEngine`, `StuartLandauEngine`, `upde_run` and `upde_run_omega_schedule` in
  Python, Rust, Go, Julia and Mojo, and `DopplerEngine` and `MovingFrameUPDEEngine`, which use `rk45` unless told
  otherwise. The moving frame moved positions by one time and phases by another. `SheafUPDEEngine` was right already.
- Incompatible: a step that cannot meet its tolerance raises `ValueError` and leaves the state as it was. The last of
  four trials was returned before, whatever its error.
- `last_dt` is never longer than `dt`.
- To repeat an earlier adaptive run, use a larger `dt`; the time that the old steps covered was not recorded.

### Fixed — 2026-12-23 — a phase a rounding error below zero is zero

- `SwarmalatorEngine` refused runs that start with agents and phases evenly spread on a ring, at 14 of the 39 sizes from
  2 to 40 in Python, 15 in Rust and 17 in Go: a phase that ends a rounding error below zero became `2*pi`, which its own
  check refuses. `SplittingEngine` and `SimplicialEngine` refused such a phase too.
- The Python paths of `TorusEngine`, `StuartLandauEngine` and `compute_order_parameter` returned `2*pi` for it, and so
  did the JAX Stuart-Landau step.
- These engines and `HypergraphEngine` and `InertialKuramotoEngine` now return positive zero in Python, Rust, Go, Julia
  and Mojo, as the dense, sparse, sheaf and delayed engines already did. Other phases do not change.

### Fixed — 2026-12-23 — an undamped network runs on every backend

- `InertialKuramotoEngine` accepts zero damping, but its Go, Julia and Mojo kernels were called through a check that
  demanded positive damping. Without the Rust extension an undamped network therefore raised `ValueError` as soon as one
  of these kernels was the fastest one available. Negative damping is still refused.

### Fixed — 2026-12-23 — the synchronisation warning looks at the past only

- `sync_warning` averaged `R` over a window centred on the current sample, although its page and docstring define a mean
  of the last `lookback` samples. After a step from 0.3 to 0.9 with `lookback=10` it warned at the third new sample,
  four samples before the mean of the past reaches the threshold; a live monitor cannot give that warning.
- Outside the series the window was filled with zeros, so a constantly high `R` produced a warning at the start. A
  warning now needs two complete windows, and a constant series never produces one.

### Fixed — 2026-12-23 — the variational predictor follows the signal that it models

- `VariationalPredictor` never advanced its own state by the frequencies, so it lagged behind every rotating signal; and
  its correction grew with the precision without a limit, so a well predicted signal made it unstable. On phases that
  obey its model exactly the mean error stayed between 0.27 and 1.6 rad; it now vanishes.
- The free energy added the logarithm of the precision instead of subtracting half of it, so a perfect prediction raised
  it. It is now the Gaussian negative log-likelihood; its values change.
- Every error of a run was kept; the state now holds the 50 that enter the precision.
- `FEPPredictiveSupervisor` proposed `zeta` and `Psi` in every tick after the first 1,000 for a coherent network that
  obeyed the model, with and without measurement noise. It now proposes none there and still acts on a phase jump.

### Fixed — 2026-12-23 — more phases just below zero are zero

- `extract_phase`, `InformationalDriver`, the mean phase of `FusionCoreBridge.phases_to_feedback` and the phasor angle
  of `C37118PhaseBridge` returned exactly `2*pi` for an angle that rounding leaves just below zero. Their documentation
  promises the half-open interval; they now return zero, like the engines.

### Fixed — 2026-12-23 — mean phases and the fit residual of the uncertainty module

- `BayesianUPDEResult.psi_mean` and the `final_phase_mean` of its audit record were arithmetic means of wrapped phases,
  so samples on both sides of phase zero averaged to the opposite side of the circle: 3.16 rad where the mean direction
  is 0.002 rad. They are now circular means.
- `fit_gaussian_upde_posterior` set a negative coupling to zero and reported the residual of the solution before that
  change. For a network with a repelling edge it reported 9e-10 for a model whose residual is 0.30. Such a target is
  now solved again with couplings bounded below by zero, and the residual belongs to the returned means.

### Documentation — 2026-12-23 — which gradient the adaptive solvers give

- The pages and docstrings of `solve_ude_adjoint`, the `diffrax` backend of the UDE layer and `gradient_knm_jax` called
  the default a continuous adjoint with `O(1)` memory. The default differentiates the numerical solution and keeps a
  number of checkpoints set by `max_steps`; only `BacksolveAdjoint` solves the continuous adjoint equation.

### CI — 2026-12-23 — 22 kernel cases that no job selected

- The chimera comparison, the live Julia probe and the compiled coupling reduction carry the `native_runtime` mark, but
  no hosted job named their modules, so these 22 cases never ran. The native branch lane runs them now, and a test
  collects every module that no job names and refuses kernel cases there, except the two modules run by hand.

### Fixed — 2026-12-23 — a proof obligation no longer rounds its tolerance up

- `build_pha_c_kinematic_proof_obligation` rounded dispersions and tolerances up to whole units alike, so a run outside
  its tolerance could be reported as discharged: at a scale of 1 mm a dispersion of 1.9 mm passed a tolerance of 1.1 mm,
  and at the default scale the excess could reach one micrometre. Tolerances are now rounded down. A tolerance that is
  not a whole number of units gives one unit less, so the record hash of such an obligation changes.

### Fixed — 2026-12-23 — the reference and the default range of the noise search

- `find_optimal_noise` returned the order parameter at the first value of `D_range` as `R_deterministic`; for a range
  starting at 0.9 it reported 0.68 where the network without noise reaches 1.0. It now runs the network without noise.
- The default range ended at the mean entry of the coupling matrix, `N` times below the noise that matters. It now
  ends at half the largest summed coupling of one oscillator.
- `R` is the mean over the second half of each run instead of one final state, so the reported values change.

### Changed — 2026-12-23 — the message for a heatmap without a layer

- `coupling_heatmap_json` refuses a matrix without a layer with its own message instead of the error text of NumPy.
  The error is still a `ValueError`.

### Fixed — 2026-12-23 — MQTT collection that hid every refusal

- `MqttPhaseBridge.collect_live` returned empty series when the broker refused the login or a topic. It now raises
  `ConnectionError` with the reason at once, and also when there is no connection at the end of the time limit.
- After a lost connection the client did not subscribe again, so the rest of the series never came. It now subscribes
  after every login, and every series starts anew, because a gap would shift the phase of all later samples.
- The value a broker retained was taken as the first sample although it may be days old. It is left out.
- `MqttTag` refuses wildcards, shared subscriptions and names no broker can carry. Such a tag never received a sample.
- The example in the adapter reference asked for 12.8 s of samples within the time limit of 10 s.

### Security — 2026-12-23 — the OPC UA bridge connected without the configured security

- `OpcUaPhaseBridge` checked `security_policy` and `security_mode` and wrote them into its audit record, but opened
  every connection without signature and encryption. It now connects with exactly the configured policy and mode, and
  only to the server whose certificate is configured. All earlier releases with the bridge are affected.
- `OpcUaBridgeConfig` has the new fields `client_certificate`, `client_private_key` and `server_certificate`, and
  `OpcUaPhaseBridge.prepare_client` makes a client for a secured connection that you keep open.
- Upgrade note: a configuration with a security policy needs all three files, and `connect()` refuses it. Policy and
  mode must be set together. Without a policy nothing changes, except two new fields in the audit record.

### Fixed — 2026-12-23 — live OPC UA readings at the declared sample rate

- `read_live` and `collect_live` read all samples at once, while `extract_phases` computed with `sample_rate_hz`.
  With 50 samples at 10 Hz the reading took 0.02 s, and a signal of 0.7 Hz came out as 0.0 Hz. Each tag is now read
  at its own rate, and a reading late by more than one sample period ends in `TimeoutError`.
- On Windows a wait can end 17 ms late, so read a tag at 50 Hz or less there. At 64 Hz one wait in six was late by more
  than a period, at 50 Hz and below none.
- Upgrade note: a reading now takes `(samples_per_tag - 1) / sample_rate_hz` seconds. `interval_s=0.0`, the former
  default, still reads without a pause, and with any `interval_s` late readings are not refused.

### Fixed — 2026-12-23 — the FMI 3.0 export against the schema of the standard

- `generate_model_description` now declares the independent variable `time`, which FMI 3.0 requires of every FMU, and
  lists all outputs before the initial unknowns. A controller with two or more inputs gave a document that the schema
  refuses. The model identifier is a C name, whatever the model name is.
- `resources/model.json` now holds the dictionary, the weights, the bounds and the move limit. Without them nobody
  could rebuild the controller from the archive, as the documentation promised.
- The value references of a model with more than 500 states no longer collide with those of its outputs.
- Upgrade note: `CoSimulationSlave.variables` starts with `time`, and the instantiation token of every model changes.
  `write_fmu` refuses a predictor whose observables are not a `KoopmanDictionary`.

### Fixed — 2026-12-23 — synchrophasor frequencies in the floating-point format

- `SynchrophasorFrameCodec` added the nominal frequency to a floating-point FREQ, which IEEE C37.118.2 sends as the
  frequency itself. A PMU at 50.2 Hz came out as 100.2 Hz, also in `C37118PhaseBridge` and
  `data_frames_to_frequency_series`. The integer format was right and has not changed.
- An integer polar phasor above 32767 no longer has a negative magnitude, and the fixed-point value for absent data
  becomes NaN, which the phase bridge and the frequency series refuse.
- Upgrade note: a source that sends a floating-point deviation, as the `pypmu` library does, now gives that deviation
  as its frequency. Such a source does not follow the standard; use its integer format.

### Fixed — 2026-12-24 — wavelet phases that ran backwards

- `WaveletExtractor` returned the phase of the signal turned round in time, so its phase at the last sample was no
  better than a random one (median error 1.57 rad for cosines of 8 to 12 Hz) and ran backwards from window to window.
  The median error is now 0.16 rad. Its frequency, amplitude and quality were right for eight periods or more in the
  window and have not changed there; for fewer periods they are now read over the window itself.
- The reference says that the phase of `ZeroCrossingExtractor` is a quarter turn ahead of the other waveform extractors.
- Upgrade note: phases of bindings and of MQTT and OPC UA tags with the extractor `wavelet` change.

### Fixed — 2026-12-24 — verdicts and snapshots of scpn-control

- `PlasmaControlBridge.import_lyapunov_verdict` reported `stable` for a state that the guard of scpn-control had
  refused, as long as its deviation grew by less than 0.085 per second. A state is now stable when its score is at least
  0.5, so that the deviation does not grow, and when the guard has not refused it. A verdict without a score is refused.
- `import_snapshot` refuses phases that do not divide into equal layers when `layer_sizes` is absent; it left the last
  ones out. Without `stability` it reports the mean order parameter of the layers, no longer 0.5.
- The guide shows how to import a tick of scpn-control's `RealtimeMonitor`, which holds no phases.

### Fixed — 2026-12-24 — phases of exactly a full turn outside the engines

- `PhysicalExtractor`, `extract_phases`, `QuantumControlBridge.import_artifact`, the Gaian mesh peer state, the
  SYNAPSE agent state, `PhaseGossipNode.synchronise`, the causal and multiverse rollouts and
  `StrangeLoopSupervisor` could return 2π for a phase just below zero, which the range `[0, 2π)` excludes. They
  return 0 there now.

### Fixed — 2026-12-24 — coupling estimated from signals with an offset or a drift

- `identify_binding_spec` removes the offset and the linear trend of each channel before it extracts phases. The Hilbert
  phase of a signal that does not oscillate about zero is not its phase: on a network of known coupling an offset of
  five amplitudes raised the error of the estimate from 0.11 to 1.12, twice the size of the coupling itself, and a
  drift moved every dominant frequency to the lowest bin. A channel set that holds only offsets and drifts is refused.
- The calibration page removes the mean in its step-by-step example, and the subsystem page no longer says that the
  pipeline runs a Dynamic Mode Decomposition.

### Security — 2026-12-24 — the key of the scaffold provider stays with its endpoint

- `LocalHTTPScaffoldProvider` refuses every redirect. When the gateway answered with 301, 302 or 303, the host that the
  answer named received a request with the header `Authorization` and could supply the proposal. The releases 0.6.0 to
  1.6.0 are affected when `SPO_LLM_API_KEY` or `api_key` is set.
- The representation of the provider no longer shows the key.

### Fixed — 2026-12-24 — the branch profile guard in the hosted run

- The guard refused every profile: the coverage floors had gained new modules, and one import had moved the reviewed
  guards of `upde/sparse_engine.py` down by a line. The pins name the present files; the reviewed guards and all floors
  are the same. A test now compares the pins in the first test jobs.
- Tests cover the refusals of the schedule kernel and a reader that waits for the backend status of the engine. Three
  branches that cannot be reached are marked with the reason, and tests prove it.

### Fixed — 2026-12-24 — a Poincaré section of an empty trajectory

- `poincare_section` and `return_times` did not end for a trajectory without samples when the Rust kernel was used, and
  kept the processor busy; `phase_poincare` raised `PanicException`. Go refused such input, NumPy returned an empty
  result. Every backend now returns the empty result, and so do the raw functions of `spo_kernel`. The releases 0.5.0 to
  1.6.0 are affected.

### Changed — 2026-12-24 — pymodbus 3.17 and five smaller updates

- The locks move pymodbus from 3.16.3 to 3.17.0. Its plain TCP client now runs an event loop in a thread of its own. Both
  Modbus adapters were run against a device with it, also from inside a running event loop.
- boto3 and botocore 1.45.7 → 1.45.8, httpx2 and httpcore2 2.18.1 → 2.18.2, chardet 7.7.0 → 7.8.0.

### Changed — 2026-12-23 — every dependency, tool and runtime at its newest compatible version

- The whole dependency chain was compared with its published releases: the Python, Rust, Go, Mojo, Lean and web locks,
  the GitHub Actions, the CI tools, the container images and the runtimes. About 140 Python packages changed.
- Rust: PyO3 and the `numpy` crate 0.30, criterion 0.8. The minimum supported Rust version stays 1.89.
- Go: gonum 0.18 and `go 1.25.9` with the toolchain 1.27.5. Mojo: all 35 kernels are ported from 0.26 to 1.3. Lean:
  4.37.1. Web client: TypeScript 7.1, Vite 8.4, pnpm 12.30 and Node 22.24.
- Extras: `full` needs `grpcio` 1.86.1 or later, because the generated service code is made with that version. `opcua`
  admits asyncua 3. `cardiac` needs wfdb 6, and its reader uses the new names of that release.
- The compose files name Prometheus 3.17, Grafana 13.4.1 and Redis 8.12 by digest instead of `latest` or a movable tag.
  Prometheus and Grafana move up one or two major versions; back up their volumes before the first start.
- `docker/docker-compose.queuewaves.yml` mounts `examples/queuewaves.yaml` as the service's configuration. It mounted
  the folder `docker/config` before, which does not exist and which the service never read.
- Held back, each by a published limit of another package: `cryptography` stays at 50.0.2 (`scpn-studio-platform` 0.11.4
  needs a version below 51), `mpmath` at 1.3 (`sympy` 1.14) and `antlr4-python3-runtime` at 4.7 (`rtamt`). `wide` stays
  at 1.7.1, because 1.8.0 needs Rust 1.90. On Python 3.11, NumPy, SciPy, JAX, scikit-learn and five others stay at the
  last releases that support it.

### Security — 2026-12-23 — the pre-push hook reads every outgoing commit completely

- The secret check of `.githooks/pre-push` stopped reading at its first hit. In a change larger than a pipe holds, about
  64 KiB, the commands before it then failed, and the hook took the hit for a pass. It reads the whole change now.
- The check compared only the first and the last state of the push. A secret that a later commit removes, the first push
  of a history, a line with bytes outside UTF-8 and a range that Git cannot read all passed. It reads every outgoing
  commit now and refuses a range that it cannot read.
- The hook runs only on a contributor's machine; the packages are not affected.

### Fixed — 2026-12-23 — OPC UA reading works with asyncua 3

- `OpcUaPhaseBridge.read_live` passed node identifiers as text, which asyncua 3 refuses. It passes `ua.NodeId` values to
  an asyncua client now, and text to any other client as before.

### Fixed — 2026-12-22 — the QueueWaves image starts again, and CI tests both images

- `docker/Dockerfile.queuewaves` called a module that moved in release 0.6.0, so its container ended with
  `ModuleNotFoundError`. It calls the current command now, runs on Python 3.13 instead of 3.12 and holds no `pip`.
- Both images use the `python:3.13-slim` image of 2026-12-19. The build stage reads the Debian snapshot of 2026-12-18.
- The new CI job `container-images` builds both images, asks each running container for its health and scans it with
  the scanners and limits of the release. Dependabot reports new base images.

### Fixed — 2026-12-22 — the release SBOM lists the package's own dependencies

- The SBOM is made from an environment that holds only `requirements/runtime-lock.txt`, with the package as its root
  and the commit's time as its date. `tools/check_release_sbom.py` stops the release when the SBOM and the lock differ.

### Changed — 2026-12-22 — coverage floors raised to the measured coverage

- The floors follow the green CI run 50987409335: 99.10 % of lines and 98.74 % of branches in the branch profile, 99.73 %
  of lines in the merged report. Files without a floor now have one. No floor is lower than before.

### Documentation — 2026-12-22 — the Go, Julia and Mojo backends stay experimental

- The backend review that every minor release needs is recorded in `docs/guide/backend_review_gate.md`. All three pass
  their hosted parity jobs. None shows a lasting gain over Rust, so none is recommended for production.

### Security — 2026-12-22 — a dated audit exception for Pillow 13.0.0

- `pip-audit` and OSV-Scanner ignore one advisory in Pillow 13.0.0 until 2027-01-05: CVE-2026-137940 /
  GHSA-rr9w-vmjp-9cg9, a crash when `ImageMath` divides the smallest 32-bit integer by -1. No fixed release exists.
  Pillow comes in only through matplotlib and streamlit, and this repository does not use `ImageMath`.
- Every ignored advisory now needs its own comment paragraph with a review-by date, and the tests check that date for
  each one.

### Fixed — 2026-12-22 — MQTT collection reports a message it cannot decode

- One undecodable message ended the client's thread in `MqttPhaseBridge.collect_live`. The call then waited for its whole
  timeout and returned a short series as if the broker had been quiet. It now stops at that message and raises the
  decoder's `ValueError`.

### Security — 2026-12-22 — a JSON text cannot stop a listener or escape a reader's error

- One UDP datagram could end the receiving thread of `GaianMeshNode`: an integer too large for a float on every Python
  version, and deep nesting on Python 3.11. The node then ran on without its peers. All releases up to 1.6.0 are
  affected, and because they do not check the sender, any host that reaches the port could do it. The node now drops
  such a datagram and keeps listening.
- Fifty-two modules read JSON from files, messages and peers. The same two kinds of text could make them raise
  `RecursionError`, `OverflowError` or a plain `ValueError` instead of the error they document, and made commands print a
  traceback. They now share one decoder. It refuses more than 100 nested levels and integers of more than 308 digits as
  `json.JSONDecodeError`.
- `assurance-case` and `certification-evidence` report a malformed run result, formal package or twin confidence file in
  one line. `read_audit_chain_tip` refuses a last line that is not an object with `ValueError`, not `AttributeError`.
- `coupled_transport_handoff_from_fusion_bytes` refuses a sample interval too large for a float with `ValueError`, not
  `OverflowError`.
- `read_decoded_capture` refuses a capture or channel name with a lone surrogate, which no consumer can write as UTF-8.

### Fixed — 2026-12-22 — the test shards read `norecursedirs` as pytest does

- `tools/pytest_shards.py` compared `norecursedirs` only with single directory names. A pattern with a `/`, a setting
  written as one string, a missing setting and a directory named on the command line gave another list of tests than
  pytest collects. The shards of this repository did not change. Tests compare both lists case by case.

### Added — 2026-12-22 — functions in `src` cannot become more complex

- `tools/complexity_ratchet.py` measures cyclomatic complexity with ruff. `tools/complexity_ceiling.json` records the
  162 functions above 10. The lint job and a commit hook refuse a new one, growth of a recorded one, and an entry
  higher than the measurement.
- `read_decoded_capture` is no longer above 10: its array checks are a function of their own. Its results and errors
  are the same.

### Added — 2026-12-22 — CI compares the imports of `src` with the declared dependencies

- The lint job runs `deptry src` from a hash-locked tool lock. An import without a declaration, or a declaration
  without an import, fails it. The exceptions are in `[tool.deptry]`; a test holds each one to its reason.
- The installation page lists the packages that optional adapters use and no extra installs: `brainflow`, `pylsl`,
  `redis`, `sc_neurocore` and `lava`. Extras for the first three are due by 2027-01-31, when their exception ends.

### Fixed — 2026-12-22 — `spo doctor` checks every required dependency

- `spo doctor` did not check `jsonschema`, a required dependency, and reported an environment without it as ready.
  Its documentation also said that SPO imports `urllib3`; SPO only declares it, as a security floor.

### Security — 2026-12-22 — patched docutils in the locks

- `docutils` moves 0.23 → 0.23.2 (GHSA-c3cf-rq9c-2hg9, high: TeX injection through image addresses; GHSA-v94f-35v7-v735,
  medium: script injection through image alt text; both fixed in 0.23.1). `twine` uses it to check the package
  description before an upload.

### Fixed — 2026-12-22 — the commit message hooks read what Git will store

- Text typed below a scissors line (`# --- >8 ---`) in a commit without `--verbose` passed the trailer hook, although
  Git stores it and the CI range check then refuses the commit. The hook now drops only a diff that Git put there.
- The three commit message checks share that reading. A `--verbose` commit through `pre-commit` no longer fails
  because its diff shows the authorship line or exceeds the size limit.
- The trailer check refuses a message without exactly one authorship line. It skipped the order check before.

### Security — 2026-12-21 — patched parse5 in the studio web lock

- `studio-web` moves the transitive `parse5` 8.0.1 → 8.1.1 (GHSA-wp8c-jm64-5g84, high: denial of service through
  low-surrogate pairing) and with it `entities` 8.0.0 → 9.0.0. Only jsdom, the test environment, uses them. A floor in
  `pnpm-workspace.yaml` keeps the patched line.

### Added — 2026-12-21 — scpn-control's layer coupling runs in the UPDE engine

- `PlasmaControlBridge.import_layer_coupling` turns a scpn-control `KnmSpec` (layer matrix, lags, driver gain) and
  the natural frequencies into an oscillator coupling with the same phase velocities, for any layer count and any
  layer sizes. It accepts the layer diagonal, which `import_knm_spec` refuses, because there it is the coupling
  inside a layer. The constant own term goes into the returned frequencies, so the engine's zero-diagonal rule
  holds. Phase-amplitude gating and different driver gains per layer have no equivalent; different gains are refused.
  With scpn-control's `global_mean_field` driver the caller computes `psi` again before every step.

### Fixed — 2026-12-21 — commits written in an editor pass the trailer hook

- The `commit-msg` hook refused every message written through `git commit` with an editor, because Git's comment lines
  still stood below the trailers. The hook now checks the text Git will keep: comment lines and the `--verbose` diff
  are dropped when an editor ran. The CI range check still reads the stored message as it is.

### Repository hygiene — 2026-12-20 — the trailer paragraph stands apart

- The commit trailer check also requires a blank line between the trailer paragraph and the text above it, so a block
  placed directly under the subject or joined to the body is refused, and so is a message without a subject above the
  block. Lines and blank lines are read by Git's own rules.
- `git interpret-trailers` and `%(trailers)` still return nothing for these messages by default, because the authorship
  line has no `key: value` form. `CONTRIBUTING.md` gives the setting that makes Git read them.

### Fixed — 2026-12-20 — the branch residual disposition names the current thresholds

- `tools/branch_profile_residuals.json` pins the digest of `tools/coverage_guard_branch_thresholds.json`. The
  decoded-capture reader added its 100 % floors to the thresholds without moving that pin, so the branch profile
  guard refused every combine. The pin now names the current file; no threshold or residual changes.

### Repository hygiene — 2026-12-20 — the bench reader tests run where their extras are

- The 17 EDF and WFDB tests of the EEG and cardiac capstones skipped in every CI lane, because no lane installed the
  `eeg` or `cardiac` extra. They move to `tests/bench_readers/` without their `skipif` guards, and new tests cover
  the five bench EDF readers that had none (CAP, both CHB-MIT readers, both Sleep-EDF readers), each on an EDF file
  written in the test.
- A `bench-readers` CI job installs the development lock plus `requirements/bench-readers-lock.txt` (pyedflib and
  wfdb, hash-pinned against the development lock) and runs the directory. The directory's `conftest.py` fails the
  run if any test is skipped, so a missing extra cannot pass as a skip.
- The default lanes leave the directory out through `norecursedirs` in pyproject, which `tools/pytest_shards.py` now
  honours as pytest does. A drift-guard test keeps every bench reader module out of the planner's selection and in
  the job.

### Added — 2026-12-20 — a reader of decoded SC-NeuroCore captures

- `scpn_phase_orchestrator.adapters.read_decoded_capture` reads a `phase_decoded_1` capture (packet JSON, int16
  waveform, 0/1 raster) and returns its nanosecond window and each layer's exact spike rate. It requires the capture
  to declare its clock, channel labels and channel-to-layer map, and refuses partial maps, off-grid times, repeated
  JSON keys, non-finite tokens, wrong byte lengths and oversized components. It imports no SC-NeuroCore code and
  models no neuron.

### Repository hygiene — 2026-12-20 — commit trailers keep their closing order

- `tools/check_commit_trailers.py` requires the message to end with one paragraph of trailers in a fixed order: any
  `Work-Item:` lines (`NS-<n>` with n from 1), at most one `Hooks-Verified:` stamp, exactly one vendor-neutral
  `Seat:`, then the authorship line. Other spellings, blank lines inside the paragraph and other orders are refused.
- The tracked `commit-msg` hook, the `commit-trailer-order` pre-commit hook and the CI `commit-messages` range check
  run it. Every non-Dependabot commit of the last forty already follows the order. `CONTRIBUTING.md` states it.

### Changed — 2026-12-17 — `scpn-all` composes the ecosystem extras

- `scpn-all` is now `scpn-phase-orchestrator[rust,quantum,plasma,fusion]` instead of repeating their four
  requirements, so each package and its floor is declared once, in its own extra. It installs the same packages as
  before; the installation table names the four extras.
- `uv.lock` is refreshed for that entry and now also records `pytest-randomly`, which the dev extra gained with the
  random-order probe but the lock had not picked up.
- The install-profile check resolves an extra that names sibling extras to their requirements, as an installer does.

### Security — 2026-12-17 — every lock file scanned against OSV

- A new `OSV scan` workflow runs osv-scanner 2.7.1, verified against its published SHA-256, over every tracked lock
  and requirements file and the Go module, on pushes and pull requests to `main`, weekly and on demand.
- `osv-scanner.toml` holds its one suppression: the PyTables advisory `pip-audit` already ignores (no fixed release;
  reached only through neurolib and pypet), lapsing on the same review date, 2027-01-15. A policy test keeps every
  suppression dated, reasoned and matched to `pip-audit`.
- `requirements-dev.txt` gains open-ended floors for `idna` (3.15), `py` (1.10.0) and `pygments` (2.20), beside the
  canonical dev extra it mirrors. The scanner resolves a bounded range to the lowest release a dependency admits, so
  the bounded `pygments` line alone did not keep it off the releases with advisories that bandit, interrogate and
  types-jsonschema admit. The locks already hold idna 3.20, py 1.11.0 and pygments 2.21.0; no installed version moves.
- `SECURITY.md` and `SECURITY-INSIGHTS.yml` list the scan.

### Fixed — 2026-12-17 — the prior's log-probability fails the same way on both backends

- `UniversalPrior.log_probability` refuses a configuration so far from the prior that its log-probability is not
  finite in float64 with one `ValueError`, whichever backend computes it. Before, the Rust kernel's result was
  refused, while the pure-Python fallback raised `OverflowError` (a float power overflowing, for a standard deviation
  of 1e-200) or returned `-inf` (1e-300). The fallback now squares by multiplication, as the kernel does.
- The tests that forced `_HAS_RUST` and replaced `_rust_log_prob` with a stand-in returning NaN are replaced: the
  refusal is reached with real inputs, and the pure-Python backend runs in a `-S` interpreter without `spo_kernel`
  and is compared value for value with this interpreter's backend.

### Changed — 2026-12-17 — the prior's K_c test uses the real critical coupling

- `test_estimate_Kc_uses_the_distance_decay_prior` replaces a test that swapped `critical_coupling` for a stand-in to
  capture the coupling matrix: it now checks that `estimate_Kc` equals the real critical coupling of the prior's
  distance-decay chain and differs from that of a uniform chain. The zero diagonal the old test inspected does not
  change the Laplacian's λ₂, so the result cannot depend on it.

### Fixed — 2026-12-17 — two order dependences the random-order probe found

- The first random-order probe run (seed 4020331127) failed 6 of 30 034 tests in two groups, each a test leaking state
  into a later one:
  - `test_prior_module_import_falls_back_when_rust_kernel_missing` reloaded `coupling.prior` in process, replacing its
    classes, so `isinstance(..., CouplingPrior)` failed in every test that had imported the class before. The import
    without the Rust kernel now runs in a fresh `-S` interpreter whose path holds the installed packages except
    `spo_kernel`, so the kernel is genuinely absent.
  - `test_novelty_score_offline_uses_last_known_value` pointed the module-wide Remanentia bridge at a closed port, and
    two tests wrote its cached counts, so later tests met `URLError` and stale values. The fake API server stays
    module-wide, but every test now gets a fresh bridge.

### Documentation — 2026-12-17 — stand-in runtime handles only through monkeypatch

- CONTRIBUTING and the declared-state helper state that a test installs a stand-in runtime handle only through
  `monkeypatch`: a stand-in set over an unloaded handle looks like a first load, which the shared fixture keeps.

### Changed — 2026-12-17 — a rebound runtime handle is bound back after its test

- The shared test fixture also snapshots the loaded runtime handles (`__spo_runtime_handles__`) of the modules already
  imported when a test starts, and binds back any the test rebinds. A handle a test loads for the first time is kept,
  so the Julia lane does not recompile per test, and the modules that declare handles are not imported up front.

### Fixed — 2026-12-16 — the Koopman status tests read only the last line of a fresh interpreter

- In the Julia lane, the first status read loads the real Julia runtime, whose package manager writes its own lines
  to standard output before the test program's JSON. The fresh-interpreter helper now decodes only the last line.

### Fixed — 2026-12-16 — Koopman backend status coverage no longer depends on test order; vite 8.3.7

- `monitor/koopman_edmd.py` resolves its public backend status on first read, once per process. Its first-read path
  and the path of a reader that waited on the resolution lock were covered only when a test that reads the status
  happened to run before any computation in its shard, so the branch-profile guard refused the file once new test
  files moved the shard boundaries. Two tests now start from the fresh-import state and cover both paths in any order.
- `studio-web` moves `vite` 8.3.5 → 8.3.7 (GHSA-p4f5-76q4-ffq7: a network-exposed development server permits remote
  code execution; fixed in 8.3.7); the lock moves rolldown and its bindings with it.

### Fixed — 2026-12-16 — the spectral primitive cache is always a dict

- `coupling/spectral.py` no longer has an unset (`None`) primitive cache: no source line ever set it, only tests did,
  and the resolver kept a branch for it. The cache is a plain dict that resolution clears, and the tests that forced
  the pure-Python path now clear it instead of unsetting it. This also returns the file to its 100 % branch floor,
  which fell once the per-test cache restore ended the tests' habit of leaving the cache unset for the next test.

### Added — 2026-12-16 — every module cache is declared and restored after each test

- Each source module that keeps state between calls declares it: `__spo_caches__` names backend dispatch caches, memo
  sets and `lru_cache` functions (38 modules), `__spo_runtime_handles__` names handles to a loaded Go library, Julia
  module or lazily imported plotting module (68 modules), which are not reloaded per test because loading one again
  recompiles or reopens the same runtime.
- A shared autouse fixture snapshots every declared cache before each test and restores its binding and contents after
  it (and clears `lru_cache` functions), so a test that leaves a stand-in backend in a cache no longer changes a later
  test, in any order. The modules that declare caches are imported once at collection so every snapshot covers them.
- `tests/test_declared_module_state.py` reads the whole source tree and refuses any undeclared state: a module-level
  name containing `CACHE`, an empty `dict`/`list`/`set` bound at module level, an `lru_cache` or `cache` function, or a
  name rebound with `global`; it also refuses a declaration that names nothing, is not a tuple of strings, repeats a
  name or puts one name in both tuples.

### Changed — 2026-12-16 — apt steps no longer depend on the runner's Microsoft source

- Each workflow step that runs `apt-get update` first removes the runner image's apt sources that name
  packages.microsoft.com. No step needs them, and their outages (HTTP 403 on 2026-12-15, twice) failed unrelated
  installs. `tests/test_apt_source_policy.py` requires the removal before every apt update.

### Added — 2026-12-16 — the random test order probe

- The development locks install pytest-randomly 5.1.0; `addopts` keeps it off (`-p no:randomly`), so every existing run
  keeps its order.
- New workflow `.github/workflows/random-order-probe.yml` (daily and on demand) runs the test shards' selection
  unsharded in a random order, with a fresh seed or a given one, and records the seed and the replay command in the
  job summary. It is a probe: no gate depends on it.
- `tests/test_inertial.py` and `tests/test_market.py` draw from explicit seeded generators instead of the global NumPy
  state. `tests/test_random_order_probe.py` pins the wiring.

### Fixed — 2026-12-15 — an old-kernel test no longer leaves its stand-in stepper in the UPDE run caches

- `test_named_rust_schedule_on_an_old_kernel_is_refused` replaces both backend caches before it installs the stand-in
  kernel and sets the backend state. Setting the state resolves it, which loaded the stand-in's step backend into
  the module's cache; a later run test in the same process then failed with `'OldStepper' object has no attribute
  'run'`, depending on the shard order.

### Added — 2026-12-15 — hadolint checks every Dockerfile

- A `hadolint` pre-commit hook covers every tracked Dockerfile; the pre-commit workflow installs the hadolint 2.16.1
  release binary after checking its published SHA-256. No rule is ignored, and `tests/test_dockerfile_lint_policy.py`
  keeps it that way.
- The Rust build stage of `Dockerfile` reads apt from the Debian snapshot its base image records (20261123T000000Z) and
  installs exact versions (build-essential 12.12, ca-certificates 20250419+deb13u1, curl 8.14.1-2+deb13u7), so the
  stage installs the same packages on every build. Its pipes fail on any failed command, the kernel build uses
  `WORKDIR` instead of `cd`, and the production image runs as `USER 1000:1000` (the `spo` user).
- The ClusterFuzzLite image installs its lock without a pip cache.

### Added — 2026-12-15 — the Julia sources declare their environment

- `julia/Project.toml` declares the packages the Julia backends load (LinearAlgebra; Test and InteractiveUtils for the
  Julia test files) and the floor `julia = "1.10.3"`, the bound juliacall resolves from `juliapkg.json`.
- `tests/test_julia_project.py` fails when a source imports an undeclared package or the two floors differ.

### Changed — 2026-12-15 — OpenSSF Scorecard action 2.6.0

- `.github/workflows/scorecard.yml` runs `ossf/scorecard-action` v2.6.0, pinned by commit; its container image is
  now served for `linux/amd64`.

### Changed — 2026-12-15 — Dependabot version updates once a month

- `.github/dependabot.yml`: every update stream proposes version updates once a month instead of weekly; GitHub
  Actions and Rust minor and patch updates arrive as one grouped pull request per ecosystem. Security updates do not
  follow this schedule and stay immediate.

### Changed — 2026-12-15 — the Go, Julia and Mojo branch owners run beside the native shards

- The native branch-coverage jobs move from `ci-python-quality.yml` to a new reusable workflow,
  `.github/workflows/ci-branch-native.yml` (CI category `branch-native`).
- A new `branch-polyglot` job builds the Go, Julia and Mojo branch-owner assets, runs their owner suites under its own
  branch measurement, and runs the resolver-order and parity comparisons. It depends only on the shared build, so it
  runs in parallel with the four native shards.
- `branch-coverage` appends the polyglot branch data to the native profile and refuses any result other than the exact
  union of both databases' arcs; the profile, its inputs and every measured test are unchanged.

### Security — 2026-12-15 — QPU data artefacts are read up to a size limit

- New constant `QPU_DATA_MAX_BYTES` (32 MiB) in `scpn_phase_orchestrator.artifacts`.
- `read_qpu_data_artifact` reads at most `QPU_DATA_MAX_BYTES + 1` bytes and refuses a larger file with `ValueError`;
  `QPUDataArtifact.from_json` refuses a payload longer than the limit in UTF-8 before decoding it.

### Security — 2026-12-15 — version 1 supervisor checkpoints are loaded only on request

- `load_supervisor_ppo_checkpoint` refuses a schema version 1 checkpoint, which records no payload digest, unless
  the new keyword `accept_unverified_v1=True` is passed. Saving the loaded result writes a version 2 checkpoint.
- Breaking: resuming PPO training from a version 1 checkpoint (`resume=True`) now raises `ValueError`; load it once
  with `accept_unverified_v1=True` and save it to convert it.

### Security — 2026-12-15 — the QueueWaves image runs as an unprivileged user

- `docker/Dockerfile.queuewaves` creates the user `queuewaves` (uid and gid 1000, no home, no login shell) and runs the
  service as `USER 1000:1000`.

### Security — 2026-12-15 — mesh heartbeats only from configured peers, with a bounded peer table

- `GaianMeshNode` accepts a heartbeat only from a configured peer address. Each peer host is resolved to its IPv4
  addresses when the node is built; a host that does not resolve raises `ValueError`.
- Each configured address holds at most one node id; a new id from the same address replaces the old entry, and an
  id held by another address is ignored. The peer table has at most as many entries as there are configured peers.
- The peer table is read and written under a lock.
- Breaking: a node built without `peer_addresses` no longer accepts heartbeats from any sender.

### Changed — 2026-12-15 — release builds use the locked maturin; the kernel package carries the notice

- Both maturin steps of `publish.yml` set `maturin-version` to the version pinned in `requirements/ci-tools.txt`
  (1.16.0); a test ties the two.
- The `spo-kernel` package lists `NOTICE.md` beside `LICENSE` in `license-files`; the crate carries a byte-identical
  copy of the root notice.

### Security — 2026-12-15 — the Remanentia bridge authenticates with a bearer token

- `RemanentiaBridge` takes a token from the new `api_token` or `api_token_file` keyword, otherwise from
  `REMANENTIA_API_TOKEN` or the file named by `REMANENTIA_API_TOKEN_FILE`, and sends
  `Authorization: Bearer <token>` on every request. The token is stripped; an empty token, a token with a space, a
  control or a non-ASCII character, and a value given together with a file are refused. Without a token no
  `Authorization` header is sent.
- HTTP 401 and 403 raise the new `RemanentiaAuthenticationError` instead of returning cached counts or novelty.
- The token is attached as an unredirected header and appears in no URL, log record, exception message or
  representation.
- A token is refused over plain `http://` to any host other than `localhost`, `127.0.0.0/8` or `::1`.

### Repository hygiene — 2026-12-15 — safety analysis page header

- `docs/SAFETY_ANALYSIS.md` carries its provenance header inside HTML comments; the rendered page opens with its
  title.

### Repository hygiene — 2026-12-14 — threat model page header and changelog wording

- `docs/THREAT_MODEL.md` carries its provenance header inside HTML comments; the rendered page opens with its
  title.
- Four `[Unreleased]` entries of 2026-12-14 are shortened to the changes they record.

### Changed — 2026-12-14 — the kernel package metadata names its licence file

- `spo-kernel/crates/spo-ffi/pyproject.toml` declares the licence as an SPDX expression with `license-files`
  (PEP 639) instead of a free-text table, and requires `maturin>=1.9,<2.0`. The crate folder carries a
  byte-identical copy of the root `LICENSE`. The built `spo-kernel` wheel lists
  `License-Expression: AGPL-3.0-or-later` and `License-File: LICENSE`, and holds the file under
  `.dist-info/licenses/`.

### Changed — 2026-12-14 — the threat model test resolves aliases and attribute chains

- The parsed scan in `tests/test_threat_model.py` now resolves import aliases and chains of attributes to one
  dotted name before it judges a call. It also finds `builtins.eval`, `builtins.exec` and `__import__` in every
  import form, `_pickle`, `shelve.open`, the YAML `*_load_all` calls other than the safe one, `torch.jit.load`, any
  `numpy` load without `allow_pickle=False`, a command given as one string, unpacked arguments on a process call
  and `shell` given by position. Thirty-two dangerous forms must be caught and nine safe forms must pass.
- `evaluation/detector_meta_analysis.py` imports `sys` with a plain import instead of `__import__("sys")`;
  behaviour is unchanged.

### Added — 2026-12-14 — every language's edition is declared in one place

- `docs/reference/language_editions.md` lists, for each of the thirteen languages with source files here, the file
  that declares its edition or version. `tests/test_language_editions.py` reads each declaration. It fails when a
  tracked file has a type that is neither a listed language nor a known non-source type, and when a file starts
  with an interpreter line without being a listed script.
- Three declarations are added. The package ships `juliapkg.json` with the Julia requirement `^1.10.3`. The FPGA
  core states `Verilog-2001 (IEEE 1364-2001)` in its header. The three JavaScript modules of the WASM playground
  state `ECMAScript 2022 modules` in their headers.

### Changed — 2026-12-14 — the package metadata names its licence files

- `pyproject.toml` declares `license-files` beside the SPDX licence expression (PEP 639): `LICENSE`, `NOTICE.md`
  and `LICENSES/AGPL-3.0-or-later.txt`. The wheel carries them under `.dist-info/licenses/` and its metadata lists
  each as `License-File`; the sdist carries them at its root. The brand terms are not listed.

### Added — 2026-12-13 — a threat model document

- `docs/THREAT_MODEL.md` states the assets, the entry points with their trust level, sixteen threats with the
  rule and the module that answers each, and the residual risks. The residual risks name what this repository
  does not remove: unauthenticated services outside production mode; the read-only routes and the stream of the
  simulation server, which stay open in production mode; the visualisation stream, which has no authentication;
  container images that listen on all interfaces; stored files read without a size limit or a digest; field-bus
  and telemetry clients that do not enforce transport security; unauthenticated mesh heartbeats; the shared HMAC
  audit key; native accelerators running with the process's privileges; one tolerated advisory; and the absence
  of a third-party assessment. `SECURITY.md`, the site navigation and `SECURITY-INSIGHTS.yml` link it.
- `tests/test_threat_model.py` fails when a module the document names no longer exists, and reads from the source
  the claims that can be read there. It parses every module of the package for unsafe loaders, dynamic
  evaluation and shell execution, and pins which routes carry the key check, the default bind addresses, the
  outbound opener's handlers, the Modbus TLS verification and the plugin loading defaults.

### Changed — 2026-12-13 — the FMI co-simulation slave refuses a step that does not advance time

- `CoSimulationSlave.do_step` accepted a zero communication step and then stored the new proposal as the previous
  input. With a move limit, two calls at one communication point therefore moved the proposal twice without any
  time passing. `do_step` now requires a finite, positive step whose end is finite and lies past both the
  communication point and the end of the last accepted step, so a step below binary64 resolution cannot repeat a
  move either. A communication point before the last accepted end is refused, with a few units in the last place
  of slack, so a master that computes its grid as `t0 + k * h` is accepted at every step. A refused call changes
  no state.
- The slave exposes `last_successful_time`, the end of the last accepted step, cleared by
  `enter_initialization_mode`.
- `set_float64` sets no variable when it refuses a reference; it used to keep the values listed before the
  offending one.
- `cosimulate` requires a finite, positive `dt` (it accepted zero), an integer `steps`, and a finite initial state
  and reference of the controller's length. It checks all of them before it initialises the controller, so a
  refused call no longer resets the controller.
- `do_step` and `cosimulate` refuse a boolean where a number is expected.

### Fixed — 2026-12-13 — a stored QPU record with non-string layer labels is refused by name

- `QPUDataArtifact.from_dict` built the record first, which turns each layer label into a string, and only then
  compared digests. A stored record whose labels were integers was therefore refused as a digest mismatch, which
  hid the cause. The reader now checks the stored labels first and refuses a label list that is not a list of
  strings, naming the first offending element and its type. Records with string labels read as before, and the
  emitter is unchanged.

### Fixed — 2026-12-13 — the Quantum extras name the release their phase paths need

- The `quantum` and `scpn-all` extras allowed `scpn-quantum-control>=0.1.0`, but the bridge's phase conversion
  paths import two entry points that the provider exports only from 0.9.3. On an older release those paths failed
  with a bare import error. Both extras now require `scpn-quantum-control>=0.9.3`, and `uv.lock` records it.
- When an installed provider lacks an entry point, `orchestrator_to_quantum` and `quantum_to_orchestrator` raise an
  `ImportError` that names the entry point and the minimum release. An absent provider still raises
  `ModuleNotFoundError`, and the Hamiltonian path is unchanged.

### Added — 2026-12-10 — machine-readable maintainer and security metadata

- `codemeta.json` restates the citation record for software harvesters: name, version, release date, concept
  DOI, licence, repository, authors, the archive description and keywords, and the seven maintained languages.
  `tests/test_codemeta.py` keeps it in step with `CITATION.cff`, `.zenodo.json` and the package version, so a
  release bump that misses it fails.
- `MAINTAINERS.md` names the maintainer, their role and contact, and states the bus factor: one person holds the
  publishing rights and no second person has release access.
- `SECURITY-INSIGHTS.yml` gives the security policy, contacts, the four distribution channels and the security
  tools in the OpenSSF Security Insights 2.2.0 form. `tests/test_security_insights.py` checks the schema's value
  forms, that each linked document exists, and that each listed tool runs in the workflow or hook named for it,
  with its CI, release and ad hoc flags matching how that workflow is started.

### Fixed — 2026-12-10 — the supported release line

- `SECURITY.md` named 0.5.x as supported and 0.4.x as receiving security fixes while 1.6.0 is the current release
  and no maintenance branch exists. It now names 1.6.x as the only supported line, and a test ties that line to
  the package version.

### Changed — 2026-12-10 — every link in the built documentation is checked

- The docs workflow now checks the built site with lychee (0.24.2) after the strict MkDocs build. Every local
  link and fragment must resolve, and no network request is made. The release binary is used only after its
  SHA-256 matches the published digest. The site is checked at its published path, `/scpn-phase-orchestrator/`,
  so absolute links resolve as they do on GitHub Pages. A link to a page directory resolves to its `index.html`,
  as Pages serves it, so a fragment is looked up in that page. `tests/test_docs_link_check_workflow.py` pins the
  verified binary, the offline check with fragments and index files, its place after the build, and the published
  path.

### Fixed — 2026-12-10 — Linux CI jobs run on a pinned Ubuntu image

- Linux jobs named the moving `ubuntu-latest` label, which GitHub has begun moving to Ubuntu 26.04. A sibling
  project's runners on that image had no Ubuntu package archive configured, so `apt-get install` failed. Every
  workflow now names `ubuntu-24.04`, in `runs-on` and in matrix `os` values.
  `tests/test_runner_image_policy.py` forbids `ubuntu-latest` and requires every Ubuntu label to be the pinned
  image.

### Changed — 2026-12-10 — every CI job records its runner's network egress

- Every job that runs steps, 62 more jobs across all workflows, now starts with `step-security/harden-runner`
  (v2.24.0, pinned to its commit) in audit mode. It records each job's outbound network connections and process
  activity without blocking anything, which gives a baseline for a later move to an egress allow-list.
  `tests/test_harden_runner_policy.py` requires the step first in every job, in audit mode, with one pin across
  all workflows.

### Changed — 2026-12-10 — pull requests have their dependency changes reviewed

- A new `Dependency review` workflow runs `actions/dependency-review-action` (v5.0.1) on every pull request to
  `main` and fails it when it adds a dependency with a known vulnerability of any severity. The workflow grants
  read access to contents only, does not comment, records the runner's network egress with
  `step-security/harden-runner` (v2.24.0, audit mode), and pins every action to a full commit hash.
  `tests/test_dependency_review_workflow.py` pins the trigger, the permissions, the pins and the threshold.

### Changed — 2026-12-10 — Markdown files are checked by pymarkdown, at commit and in CI

- A `pymarkdown scan` hook (pymarkdownlnt 0.9.42, from the hash-locked `requirements/precommit-tools.txt`) checks
  every Markdown file against the rules in `.pymarkdown.yml`, the same rules as the project's other repositories:
  line length and the first-line heading rule are off, and inline HTML is limited to a short list of elements.
  `tests/test_markdown_lint_policy.py` pins the hook, its exclusions, the rules and the lock.
- Two files are not checked: the documentation home page, a Material for MkDocs layout with front matter, an HTML
  hero and a card grid, and the JOSS manuscript, which uses the venue's format.
- The existing pages were brought into line. Most changes are blank lines around headings, lists and code blocks,
  a `text` language on diagram, formula and usage blocks, and one emphasis style per file. A render comparison
  with CommonMark and with the documentation site's Markdown extensions checked every change; the visible text
  is unchanged apart from the repairs below.
  - The SSGF page wrote `\theta` and `\tau` with a tab in place of the backslash, which broke two formulas.
  - Display equations in six API pages and the neural-network reference had lines starting with `+` or `-`,
    read as list items, which broke the equation on GitHub. The operator now ends the line before.
  - Wrapped lines that began with `+` rendered as nested list items and lost the `+` (four changelog entries,
    the Stuart-Landau page and the CHB-MIT example).
  - `__init__.py` in an audit heading rendered as bold "init"; it is now set as code.
  - The plasticity formula in the validation report is set as code, so its `*` signs stay multiplication.
  - The FAQ and plugin pages skipped a heading level, and the dependency-lock page had a second title.
  - On the documentation site, a sentence followed by a list had run into one paragraph; these lists now render
    as lists.
  - The binding page linked to an anchor that only the documentation build creates. It now links to its "Types"
    section, which works on GitHub too.
  - The key-id description reads "the first 16 hex digits of `sha256(key)`", which the checker no longer
    mistakes for a reversed link.
- Releases 1.6.0, 1.5.0 and 0.5.8 listed a category more than once. Each category now appears once, with every
  entry kept in its original order.

### Changed — 2026-12-09 — TOML files are formatted by toml-sort, checked at commit and in CI

- A `toml-sort --check` hook (0.26.0, from the hash-locked `requirements/precommit-tools.txt`) checks every TOML
  file with the settings used across the project's repositories: tables keep their order, and inline arrays use four
  spaces and a trailing comma. Cargo's lock files are skipped. `tests/test_toml_format_policy.py` pins the hook, its
  exclusions and the lock.
- `_typos.toml`, `pyproject.toml` and `spo-kernel/crates/spo-ffi/pyproject.toml` are reformatted. Their parsed
  content and every comment are unchanged. In `pyproject.toml`, the note on the optional native backend shims now
  leads the coverage `omit` list it explains; it used to trail the table, where the formatter would drop it.

### Changed — 2026-12-09 — YAML files are linted at commit and in CI

- A strict `yamllint` hook (1.38.0, from the hash-locked `requirements/precommit-tools.txt` that the pre-commit
  workflow installs) checks every YAML file. The style in `.yamllint.yml` extends the default rule set and relaxes
  only line length and the document-start marker. `deploy/helm/templates/` is skipped: Helm templates are Go
  templates and become YAML only once rendered. `tests/test_yaml_lint_policy.py` pins the hook, the style and the
  lock.

### Changed — 2026-12-09 — commit messages are checked at commit and in CI

- Two commit-msg hooks now guard every new commit, and a plain `pre-commit install` installs them:
  - `check-commit-authorship` (`tools/check_commit_authorship.py`) requires exactly one canonical authorship line
    and refuses the legacy co-author trailer, as `CONTRIBUTING.md` already asked;
  - `conventional-subject` (`tools/check_commit_subject.py`) requires a Conventional Commits subject.
- Hooks without explicit stages run once per commit, at the pre-commit stage.
- The new CI `commit-messages` job applies both checks to every new non-bot commit in a push or pull request.
- Dependabot commit prefixes follow the same form.

### Changed — 2026-12-09 — every shell script runs under ShellCheck

- A pinned ShellCheck hook (shellcheck-py at the commit of v0.11.0.1, ShellCheck 0.11.0) now runs on every
  shell script, locally and in the pre-commit workflow over all files. `tests/test_shell_static_policy.py` keeps
  the hook pinned to a commit and unfiltered, and requires every tracked script to declare a shell.
- An internal outbound messaging helper for a coordination harness was removed from `tools/`. It had no
  consumer in the repository, and it was the only script ShellCheck flagged (an unused variable).
- Development-process labels were removed from one test docstring and from the comments of the coverage floor
  file. Every floor value is unchanged.

### Security — 2026-12-09 — serde 1.0.229 was yanked; the kernel lock moves to 1.0.230

- The `serde`, `serde_core` and `serde_derive` 1.0.229 releases were yanked on crates.io after they entered
  `spo-kernel/Cargo.lock`. Yanked crates are denied, so the next dependency check would have failed. The lock now
  pins the 1.0.230 releases; no other crate changed. `cargo deny check advisories bans sources` passes.
- The Phase-SINDy coverage policy binds the lock digest, so the native fixture was re-measured with its recorded
  command under the same compiler (rustc 1.100.0-nightly 0fc141305) and cargo-llvm-cov 0.9.2, in a fresh target
  directory. All 11 tests pass. Segments, summary, MC/DC and expansion records are identical. The branch records
  are the same multiset in a different export order. The policy's lock digest follows.

### Fixed — 2026-12-08 — the documentation site publishes again with checkout credentials dropped

- `mkdocs gh-deploy` pushes the built site to `gh-pages` with Git. Once the checkout stopped keeping its token, that
  push had no credentials, and the deploy job failed. Only the publishing step now receives the job token, as a
  masked extra header for that one push. A new test requires every pushing step to authenticate itself.

### Security — 2026-12-08 — workflow hardening: checkout credentials, OIDC scope, two workflow linters

- Every `actions/checkout` step now sets `persist-credentials: false` (52 steps in 19 workflows), so no job keeps
  the token in the repository's Git configuration after the checkout.
- The publish workflow no longer grants `id-token: write` to every job. The workflow reads by default, and only the
  two PyPI publishing jobs (and the container job, which already declared its own permissions) can request an OIDC
  token.
- The lint job runs two workflow linters. A zizmor finding of medium or higher severity fails CI.
  - actionlint 1.7.12: the release binary, checked against its pinned SHA-256 before it runs.
  - zizmor 1.33.1: from the new hash-locked `requirements/workflow-lint-tools.txt`, registered with the lock refresh
    tool.
- New tests pin the credential, input, OIDC and linter invariants.

### Changed — 2026-12-08 — the Modbus/TLS adapter types its optional client without waivers

- pymodbus is optional and ships no type information. The adapter imported
  its TLS client under `type: ignore[import-not-found]`, rebound the name to
  `None` under `type: ignore[assignment,misc]`, and called the client under
  `type: ignore[attr-defined]` and `type: ignore[no-untyped-call]`. It now
  loads the client with `importlib.import_module` into a name typed `Any`,
  and its connection is typed `Any`. The six waivers are removed. A missing
  package, or a package without the client class, still leaves the name
  `None`, and the adapter then refuses to connect as before.
- The import-failure test now blocks the module through `sys.modules`, which
  fails both import forms. New tests cover a successful register write and
  closing a client that has no callable `close`, so the adapter is at full
  line and branch coverage.
- The package source carries 22 `type: ignore` waivers.

### Changed — 2026-12-08 — five more type waivers removed from the package source

- The queuewaves alerter, collector and server fell back to `OSError` when
  `httpx` is absent by rebinding an imported class name under
  `type: ignore[assignment,misc]`. Each now declares the fallback name as
  `type[Exception]` and binds it in the `except` or `else` branch of the
  import, so the type checker accepts both.
- The active-inference phase update used a `type: ignore[assignment]`
  because the wrapped phase array widened to a NumPy scalar type. The
  result is now converted with `np.asarray(..., dtype=np.float64)`, which
  keeps the array and its dtype unchanged.
- The integrated-information partition validator passed `object` input to
  `tuple()` under `type: ignore[arg-type]`. It now refuses non-iterables
  with its existing message before calling `tuple()`. Objects that support
  only the legacy `__getitem__` sequence protocol are refused too; they
  were accepted before. New tests pin a failing iterator, a legacy
  sequence and accepted iterables.
- With the previous change, the package source carries 28 `type: ignore`
  waivers, down from 38.

### Changed — 2026-12-08 — the PHA-C scalar validators type their input without waivers

- The five scalar validators of the PHA-C timeline, handoff, acceptance and
  formal-obligation modules passed `object` input to `float()` under
  `type: ignore[arg-type]`. They now first check that the value is one that
  `float()` accepts (a string, bytes, bytearray, memoryview, or an object
  with `__float__` or `__index__`). The type checker then sees a valid
  call, and the five waivers are removed.
- Accepted inputs are unchanged. A value outside those types is refused
  with the validator's existing message. It is now refused before
  `float()` is called, so the error no longer carries `float()`'s
  `TypeError` as its cause. A new test module pins every validator on
  accepted inputs, on values `float()` cannot take, and on unparseable
  strings.

### Changed — 2026-12-08 — no lint waivers left in the package source

- Six `noqa` comments named rules the project does not select (`PLC0415`,
  `ANN204`) or suppressed nothing (`F401` on an import that is used). They
  are removed.
- The OSQP availability probe imports the module through
  `importlib.import_module` instead of binding an unused name under
  `noqa: F401`. It still performs the real import, so a broken
  installation still reads as unavailable.
- With the earlier waiver removals in this release, the package source now
  carries no `noqa` and no `nosec`.

### Changed — 2026-12-08 — the read-only mount test reads every mount spelling

- The workflow test that requires read-only workspace mounts now parses
  `-v` and `--volume` (quoted or not, `=` or space) and `--mount` with
  `source=`/`src=`. It recognises the workspace as `$GITHUB_WORKSPACE`,
  `${GITHUB_WORKSPACE}` or `${{ github.workspace }}`, so another spelling
  of a writable mount no longer passes it. A parametrised test pins the
  parser on eight spellings.

### Changed — 2026-12-08 — semgrep reads the checkout through a read-only mount

- The semgrep step mounts the workspace into its container read-only
  (`:ro`). The scan only reads the sources, and a local run of the pinned
  image over `src/scpn_phase_orchestrator/` with the read-only mount exits
  0. A workflow test requires every `docker run` that mounts
  `$GITHUB_WORKSPACE` to mount it read-only.

### Changed — 2026-12-08 — every workflow container image is pinned by digest

- The container release scan ran `anchore/grype:v0.82.0` by tag. It now
  runs the same release pinned by its index digest
  (`sha256:647f6ed6…0166`), as the semgrep step already is.
- `tests/test_workflow_container_pins.py` requires a SHA-256 digest on
  every `docker run` command and on every job container and service image
  in the workflows. Replacing the semgrep or grype digest with a tag fails
  it.

### Fixed — 2026-12-08 — the metrics writer refuses an extra file before fetching

- The download-history workflow checks the `metrics` branch before it
  fetches anything. Bash gives `||` and `&&` equal precedence, so a branch
  holding the series and one extra file passed that first check. A later
  check before the commit still refused it. The one-path case is now
  grouped, and a test pins the grouped form.

### Changed — 2026-12-08 — accelerator boundary modules re-export by name

- The 95 public accelerator boundary modules (`coupling`, `monitor` and
  `upde` `_*_go`, `_*_julia`, `_*_mojo`, `_*_rust` and `_engine_webgpu`)
  import their experimental targets' names explicitly and declare the same
  `__all__`, instead of a star import under `noqa: F401,F403`. The 95
  waivers are gone. The four merge-window targets and the WebGPU target
  now declare `__all__` (their own public functions, classes and
  constants). Those five boundary modules no longer pass on names their
  targets import from elsewhere, such as `MergeReport`, `numpy` or `os`.
  Nothing in the repository imported those names through a boundary
  module.
- `tests/test_accelerator_boundary_reexports.py` finds every boundary
  module and requires the same `__all__` and identical objects as its
  target.

### Changed — 2026-12-08 — the simulation loop selects its integrator by type

- `simulate` holds either the Stuart-Landau integrator, with its growth
  rates and amplitude gain, or the UPDE engine, and selects it by type.
  Three `assert` statements with `nosec B101` waivers and two
  `type: ignore[union-attr]` comments are gone. Results and audit records
  are unchanged.
- A scenario hook that replaces the coupling of an amplitude-mode run with
  one without an amplitude matrix (`knm_r`) now raises `ValueError`. It used
  to stop on an assertion, or fail inside the integrator under `-O`. A test
  covers the refusal.

### Changed — 2026-12-08 — the resolved-configuration formatter checks its input

- `format_resolved_binding_config` raises `TypeError` when the summary's
  `channels` or `features` entry, or one channel's entry, is not a mapping.
  It used to rely on three `assert` statements with `nosec B101` waivers,
  which Python skips under `-O`. The waivers are gone. Tests cover the three
  refusals and a channel algebra that is not a mapping, so the module is
  fully covered.

### Changed — 2026-12-08 — the binding loader parses YAML without waivers

- Binding specifications are parsed by building the duplicate-key-refusing
  safe loader over the text and taking its single document, which is what
  `yaml.load` did with that loader. The behaviour is unchanged. The
  `noqa: S506` and `nosec B506` markers on that call and the
  `type: ignore[misc]` on the loader class are gone: the loader factory now
  imports PyYAML itself and is fully typed.

### Added — 2026-12-08 — daily PyPI download history on the `metrics` branch

- A scheduled workflow, `pypi-downloads.yml`, records the package's daily
  download series from pypistats in `downloads/scpn-phase-orchestrator.csv`
  on the `metrics` branch. The writer (`tools/pypi_downloads.py` with its
  protocol and CSV helpers) is the one SCPN Control uses. It accepts only
  that package and path, validates every response, retries transient
  failures within a bounded window and replaces the file atomically. The
  job pushes only the `metrics` branch, with write permission for that job
  alone.
- `docs/RELEASE_HYGIENE.md` describes the writer and its limits. 79 tests
  cover it, at full line and branch coverage.

### Added — 2026-12-08 — semgrep in CI, gitleaks in the hooks, Scorecard and DOI badges

- The security job runs semgrep with the `p/python` and `p/security-audit`
  packs over `src/scpn_phase_orchestrator/`, failing on any finding.
  Semgrep 1.179.0 runs from its official image pinned by digest. The
  package is clean under those packs.
- The pre-commit hooks run gitleaks v8.30.1 on staged changes.
- The README shows the OpenSSF Scorecard score next to the Best Practices
  badge, and the concept DOI badge, which resolves to the latest archived
  version.

### Fixed — 2026-12-08 — the Zenodo metadata names this repository

- `.zenodo.json` said the archive supplements `scpn-fusion-core` and is
  part of a repository that is not public. It now says the archive
  supplements this repository, is a variant form of the PyPI package and
  is documented by the documentation site. `scpn-fusion-core`, which the
  `fusion` extra installs, is listed as a reference. The change applies
  from the next archived release.

### Changed — 2026-12-08 — HTTP-only openers, no stdlib XML import, no security waivers on those paths

- The Prometheus and Remanentia adapters and the LLM scaffold provider
  open their endpoints through `scpn_phase_orchestrator._http.http_opener`.
  It carries the default handlers (environment proxies, redirects, HTTP
  errors) except the file, FTP and data handlers, so those URL types fail
  as unknown types. The demo dataset download uses the HTTPS-only variant
  without redirects, as before, and now honours the proxy environment. The
  five bandit waivers on these calls are removed.
- The FMI model description is written directly, without `xml.etree`. Its
  bytes are unchanged: tests compare it with the ElementTree rendering for
  the shipped slave and for escaped names, a slave without outputs and one
  without variables.
- The package is clean under semgrep's `p/python` and `p/security-audit`
  packs.

### Fixed — 2026-12-08 — serde_json 1.0.157 and pin-project-lite 0.2.19 in the kernel lock

- `spo-kernel/Cargo.lock` moves serde_json from 1.0.154 to 1.0.157, which
  fixes RUSTSEC-2026-0649 and RUSTSEC-2026-0650, and pin-project-lite from
  the yanked 0.2.17 to 0.2.19. No other crate changes. cargo-audit is clean
  on the kernel and native-fixture locks, and
  `cargo deny check advisories bans sources` passes.
- The Phase-SINDy native coverage fixture was re-measured under the new
  lock with its recorded command and compiler (rustc 1.100.0-nightly
  0fc141305, cargo-llvm-cov 0.9.2). All 11 tests pass and the coverage
  records are identical. Only the lock and raw-export digests change, and
  the policy's lock digest follows.

### Added — 2026-12-06 — the citation file carries the Zenodo DOIs

- `CITATION.cff` now names the concept DOI `10.5281/zenodo.18820849`,
  which resolves to the latest archived version, and lists the archive
  DOI of version 1.6.0, `10.5281/zenodo.24893859`, beside it.

### Changed — 2026-12-06 — coverage floors raised to the measured coverage

- The line and branch coverage floors in `tools/coverage_guard_thresholds.json`
  and `tools/coverage_guard_branch_thresholds.json` rise to the rates of the
  green hosted run of the 1.6.0 source (`06a2d3c8`), rounded down to two
  decimals: 156 line floors and 327 branch-lane floors, with the global line
  floor from 98.67 % to 99.73 % and the global branch floor from 96.96 % to
  98.70 %. No floor is lowered and no file is added. The reviewed branch
  residual disposition binds the new thresholds digest, and the validation
  report and testing guide cite the new floors.

### Changed — 2026-12-05 — the FFI lanes build the kernel once and test in four shards

- Each of the six FFI lanes (three operating systems, Python 3.11 and 3.12)
  built the Rust kernel and ran the whole Python suite in one job. The new
  reusable workflow `ci-ffi.yml` builds the kernel wheel once per lane and
  runs `tests/` and `native-tests/` in four duration-balanced shards that
  install that wheel. `ffi-test` stays the lane's gate: it checks that every
  module ran in exactly one shard, combines the Linux 3.12 coverage, and runs
  the native-only checks as before.
- `tools/pytest_shards.py` accepts `--tests` more than once, and the
  capability inventory counts 21 workflows.

## [1.6.0] - 2026-12-04

### Tests — 2026-12-05 — the quantum bridge's refusal paths run in the branch lane

- The branch coverage lane, which leaves out the live bridge tests, did not
  reach eleven refusal lines of `adapters/quantum_control_bridge.py` added
  with the v2 import and parity checks: a missing or out-of-range phase
  binding, a binding that misses or adds oscillator IDs, a v1 import
  override without a `CouplingState`, a compiler manifest of another
  register size, an unparsable gate line and a program off the expected
  gate skeleton. Its branch coverage fell below the module's floors. Tests
  now reach each of them; no floor changes.

### Fixed — 2026-12-05 — the branch profile guard binds the raised thresholds

- The Target receipt receiver added its module to the branch thresholds at
  100 % without rebinding the reviewed residual disposition, so the branch
  profile guard refused its first hosted run. The change only adds one
  module at 100 %; no floor is lowered and the reviewed guard sources are
  unchanged. The disposition now binds the current thresholds digest.

### Fixed — 2026-12-05 — the Windows FFI lanes and the test typing ratchet pass again

- The Windows FFI lanes, once they no longer timed out, failed nine tests
  that had only ever run on Linux and macOS:
  - `portable_text()` in the benchmark reference suite matched the
    repository root only as the platform writes it and only before the
    platform separator. It now matches the root with backslashes or forward
    slashes, followed by either separator, so a Windows checkout's paths
    become repository-relative as a POSIX checkout's do.
  - The installed-exchange location test expected the library directory to
    be spelled `lib`; a Windows environment spells it `Lib`. The test now
    uses a directory that does not exist, whose spelling is kept.
  - The private-path guard tests decoded the guard's UTF-8 output with the
    platform's code page. They now decode it as UTF-8.
- The new Target receipt tests added three strict-typing errors and two
  `typing.cast` calls, which the test typing ratchet refuses. They now have
  none. `TargetCompilationArtifacts` declares that its fields may be
  `bytearray` as well as `bytes`, as the receiver already read them.

### Fixed — 2026-12-05 — long test parameters get short test IDs

- pytest spelled byte parameters of up to 512 KiB into test IDs, and with
  `-v` each such line held the Windows CI console for minutes: the Windows
  FFI lanes ran past their 60-minute limit. Those parameters are now named
  by type and length, and the test session refuses a collection with an ID
  longer than 4,096 characters.

### Fixed — 2026-12-05 — shard discovery lists a test module once

- `tools/pytest_shards.py` listed a module whose name matches both pytest
  patterns, such as `test_cli_hil_test.py`, twice, so selection refused the
  run. It is now listed once, as pytest collects it. No SPO module has such a
  name today; SCPN Control's has.

### Added — 2026-12-05 — the receiver of a concrete Target compilation receipt

- `receive_target_compilation_receipt()`
  (`scpn_phase_orchestrator.adapters.quantum_target_receipt`) reads a
  `scpn.quantum.target-compilation-receipt.v1` receipt beside the static program
  receipt it accompanies. The receipt is admitted as exact bytes against the
  frozen closed schema shipped with the package (SHA-256 `bfa4a259…`), its
  canonical form and its domain-separated digest. The static program receipt is
  re-read and its replay must confirm its verdict, and the Target receipt must
  name the exact static receipt bytes, the program digest and the width before
  any outcome is reported. The Target snapshot, compiler environment, compile
  policy, lowered program and comparison evidence are checked against their
  digests; for `compiled_qualified`, every lowered gate must be a Target
  instruction, the error and tolerance must lie within `1e-12`, and SPO replays
  the phase-aligned operator comparison itself. A wider Target is refused, not
  embedded. Refusals are typed `TargetReceiptError` reasons, and a reading
  grants no issuer authority, current use, QPU execution or actuation.

### Changed — 2026-12-05 — CI runs each Python version's tests in six duration-balanced shards

- The single pytest run per Python version (3.11, 3.12 and 3.13) is split into
  six shards. `tools/pytest_shards.py` assigns test modules to shards from
  one timing snapshot per run, restored from the CI cache; selection, markers
  and the 3.12 coverage lane are those of the single run they replace, and the
  quality targets that ran beside it keep their own job. A final job refuses
  the run unless each version's shards together selected every discovered test
  module exactly once, then records the next snapshot from the 3.12 module
  times. The 3.12 shards' coverage data is combined in the coverage assurance
  job as before.

### Documentation — 2026-12-05 — the owner's brand kit in `docs/assets/brand`

- The PROTOSCIENCE logo, the ANULUM "aaa" mark and the SCPN Systems Integration
  and Control emblem and logo (colour and white, SVG and 2048-pixel PNG) are
  copied byte for byte from the owner's kit under
  `LicenseRef-Owner-Supplied-Emblem`. A test pins their SHA-256 digests and the
  licence, and the large-file hook exempts only the 879 KB ANULUM mark PNG.

### Security — 2026-12-04 — patched dependencies and a dated PyTables suppression

- `studio-web` overrides ws to `>=8.23.0 <9.0.0` (GHSA-37g9-w4hg-h9qr,
  unbounded automatic pong responses); the lock resolves 8.23.1.
- semver moves to 3.1.3 in `uv.lock` and the Julia lock (GHSA-3qgw-g8j9-rcg4).
- github/codeql-action v4.39.5 and sigstore/cosign-installer v4.1.4, pinned by
  full SHA.
- filelock moves to 4.3.2 in every hash-pinned lock and `uv.lock`
  (GHSA-386w-3w6q-9c53, fixed in 4.2.12; GHSA-jcf5-mpj4-xfg8,
  GHSA-c7vg-7rqj-fjhq, GHSA-cx2x-xp53-fq3w, GHSA-57mc-wxv7-332q,
  GHSA-f65c-c2qh-wf3m and GHSA-qg3h-xpfc-449f, fixed in 4.3.0).
- PyTables 3.11.1 (CVE-2026-134019, GHSA-3r7g-mq96-7hhc) has no fixed release.
  It reaches the locks only through neurolib -> pypet, and this package never
  opens an HDF5 file. The two audits whose locks contain it ignore both IDs, with
  the package, reason and a 2027-01-15 review-by date in the workflow; a test
  fails once that date has passed.
- The quantum control bridge (1,781 lines, one connected top-level reference
  graph) is entered in the reviewed large-module allowlist until the agreed
  static/evolution split.

### Documentation — 2026-12-04 — the README logo block names PROTOSCIENCE

- The README ends with the PROTOSCIENCE logo above the ANULUM and Fortis Studio
  logos, each at a fixed height, and the ANULUM logo is the three-letter mark.

### Fixed — 2026-12-04 — the pushed-range guard runs under Bash 3.2 and reads CRLF input

- `tools/check_push_private_paths.sh` no longer needs Bash 4, so it runs under
  the macOS `/bin/bash` 3.2: commits are deduplicated in a list when
  associative arrays are missing, and paths are lowered with `tr` under
  `LC_ALL=C`.
- A pre-push line that ends in CRLF, as Git for Windows can pass it, is read
  instead of being refused as malformed, and so is one that ends in CR CR LF,
  which a text-mode writer on Windows produces; a fifth field still makes the
  line malformed. Four tests cover these line endings, and the test that
  removes an object file first makes it writable, as Windows requires.

### Added — 2026-12-04 — a required installed-wheel lane for the historical Fusion review exchange

- A new CI job builds the SPO wheel and installs it twice from the hash-pinned
  `requirements/fusion-exchange-lock.txt`: once with the `fusion` extra's
  producer (`scpn-fusion` 4.1.0) and once as the receiver alone. In each,
  `tools/fusion_installed_exchange.py` runs with an isolated interpreter
  against the installed packages only and receives the pinned historical
  TORAX review envelope (`tests/fixtures/fusion_torax_review/`, SHA-256
  `3470e906…`), which declares reactor registry release 1.0.0. The bytes are
  verified before they are read; the declared historical release is resolved
  explicitly; the handoff must have 12 observables and 12 semantic records,
  review-only authority, no actionable output, an unknown regime, no phase
  relations and the pinned handoff digest; and the default ingress, default
  encoding, a wrong source digest, a crossed registry pair and the current
  registry on decode must each refuse with their exact message. The producer
  lane must re-emit the exact envelope bytes; the receiver lane replays the
  archived bytes. Nothing is skipped.
- The same receiver procedure runs in the ordinary test suite without the
  producer. The checkout-based end-to-end test, which skipped without an
  adjacent Fusion checkout and failed on the default registry with one, is
  removed.

### Fixed — 2026-12-04 — published benchmark records no longer carry workstation paths

- Seven runtime benchmark records under `docs/reference/data/`, the reference
  suite snapshot `benchmarks/results/reference_suite.json` and its gallery page
  recorded absolute paths of the workstation that produced them. Paths into the
  repository are now repository-relative (the root is `.`), and paths into the
  private evidence archive are written as `<evidence-archive>/<file>`. Every
  number, digest, flag and other value is unchanged; only those path strings
  were rewritten.
- `benchmarks/reference_suite.py` now writes snapshots through
  `write_reference_suite`, which records the interpreter relative to the
  repository (or by name only when it is elsewhere) and rewrites any other
  repository path, so a regenerated snapshot cannot publish one again. A test
  refuses any published benchmark record or gallery page that names a per-user
  or mounted-volume path.

### Fixed — 2026-12-04 — the private-path guard refuses session_logs directories

- `tools/check_push_private_paths.sh` matched session logs only by their file
  names, so `docs/session_logs/day.md` could be pushed. A `session_logs`
  directory is now private like `.coordination` and `.handovers`: refused at
  any depth and in any letter case, the last path segment included.

### Fixed — 2026-12-04 — the private-path guard no longer refuses ordinary rules pages

- `tools/check_push_private_paths.sh` refused any `*_rules.md` or
  `*_instructions.md` in any letter case at any depth, so a tutorial such as
  `docs/tutorials/28_learning_rules.md` blocked a push. Such names are now
  refused when written in capitals at any depth, as agent rule files are
  (`SHARED_RULES.md`), and in any letter case at the repository root; a
  lower-case page in a subdirectory is allowed. The exact agent file names
  (`AGENTS.md`, `CLAUDE.md` and the others) and every other rule are unchanged.

### Added

- Static program receipts: `issue_static_program_receipt()` and
  `receive_static_program_receipt()`
  (`scpn_phase_orchestrator.adapters.quantum_program_receipt`) bind a verified
  `knm.scpn-upde.v2` request to the exact OpenQASM 3 bytes its renderer emits,
  under the new `spo.quantum-control.static-program-receipt.v1` schema and the
  `static-v2-phase-sensitive-v1` profile. A host-independent `semantic_sha256`
  and a custody-bound `receipt_sha256` are kept apart from a detached
  measurement of the issuer's host-measured error. The receiver replays the
  program bytes from the source, admits the renderer by its source digest and
  decides the phase-sensitive comparison from its own evaluation against exact
  binary64 constants; an in-band or over-budget replay asserts no verdict.
  Refusals are typed `ProgramReceiptError` reasons.
- Import receipts travel as exact bytes under the new
  `spo.quantum-control.import-receipt-envelope.v1` envelope
  (`scpn_phase_orchestrator.adapters.quantum_import_receipt`). Two incompatible
  record bodies share the `spo.quantum-control.scpn-upde-import.v2` schema ID, so
  each is a named reader profile with its registered issuer: the first body,
  read by the new `read_scpn_upde_import_v2_pre_matrix()` exactly as its issuing
  reader did, and the matrix-bearing body. `receive_import_receipt()` checks size
  and nesting before parsing, then integer-only canonical envelope bytes, the
  receipt's length and digest, the declared profile and issuer, the receipt's
  bytes and exact fields, and finally the profile's reader and the envelope's
  subject and source, refusing with a typed `ImportReceiptError` reason and
  subreason. The reading is immutable, establishes local consistency only, never
  establishes issuer authority, and carries a predecessor as an annotation.
  `verify_import_receipt_against_source()` re-imports the source edge within its
  own ceilings and compares the whole K, which catches a forged diagonal or an
  uncoupled antisymmetric pair that the manifest rebuild cannot see.
  `build_import_receipt_envelope()` writes the envelope.

### Fixed

- Import records and readiness audits could not be read on another CPU. A
  compiler manifest's `manifest_sha256` covers
  `co_simulation_parity.operator_error`, the norm of a difference of matrix
  exponentials whose last bits depend on the BLAS kernel, so the readers'
  manifest rebuild matched only on a host with the issuer's kernel. The rebuild
  now compares every field exactly except that one measured value, which must
  be finite, non-negative and give the same verdict against
  `OPERATOR_PARITY_TOLERANCE` as this host's measurement; the stored bytes stay
  bound by their own digest. A refusal names availability, value or verdict.
  New `compiler_manifest_content_sha256()` digests the host-independent content.
  `build_import_receipt_envelope()` checks the source artifact's length
  before copying it.

- New `receive_static_v2_request()` for the `knm.scpn-upde.v2` static evolution
  request. It takes the request as exact bytes and refuses, with a typed
  `StaticV2RequestError.reason`, bytes over the 16,384-byte profile budget,
  bytes that are not their own canonical JSON (whitespace, duplicate or
  reordered members, non-ASCII, and any number token that is not a canonical
  decimal integer: `1.0`, `1e0`, `-0`, `NaN`, refused at parse time before the
  shape could read it as an integer), any field outside the closed profile shape, a
  non-finite scalar, mismatched raw dimensions, an asymmetric coupling, carried
  effective terms unequal to those recomputed from the raw operands, a wrong
  raw, effective or request digest, a non-positive total time or step, an
  inexact second-order half step, a schedule over 4064 logical rotations and an
  angle that is zero or not finite, and nesting too deep to parse. The returned
  `StaticV2Schedule` is immutable throughout: its per-step rotations are frozen
  `StaticV2Rotation` objects with tuple indices and exact angle bits, and
  `to_dict()` returns new, fully detached data, so editing a preview cannot
  change the schedule. It also carries the schedule digest, the exact rational
  drift, and the transport length and digest; both permissions stay false.
  `render_static_v2_openqasm()` takes the request bytes, verifies them in the
  same call and writes the program in stdgates only, so the program is derived
  only from a verified request. The 19
  producer reference requests and their expected schedules are test fixtures,
  matched bit for bit.
- `import_scpn_upde_edge_v2()` and `encode_scpn_upde_import_v2()` now document
  their `Raises`, `Parameters` and `Returns` sections, which the public API
  docstring contract test requires.

- **The quantum edge compiler now implements the Hamiltonian it claims.**
  `QuantumControlBridge.build_quantum_compiler_manifest()` emitted
  `rz(omega*dt)`, `rxx(K*dt)` and `ryy(K*dt)`. For scpn-quantum-control's
  H = -sum_{i<j} K_sym (XX + YY) - sum omega Z and rz(t) = exp(-i t Z / 2),
  one step of exp(-i H dt) needs `-2 x coefficient x dt`, so every emitted
  operator was wrong by a factor of -2 in its angles. The quantum group's
  replay showed it: an exchange amplitude of -0.0799 against +0.1593, and a
  distance of 0.2096 for a pure field. The angles are corrected; imported with
  Qiskit, the emitted programs now equal exp(-i H dt) for commuting terms to
  1e-15 and differ from it only by the first-order Trotter error otherwise.
- **The compiler's parity status is decided on the emitted operator.** It was
  decided by comparing copied coefficients, so a wrong operator reported
  `co_simulation_parity_passed`. The status now requires every gate call to
  match the expected skeleton with the Hamiltonian's angles, and simulates
  registers of up to eight qubits against the Trotter step built from K and
  omega. The manifest is schema version 2 and records the convention.
- **The status says which evolution it covers.** The compiler emits one
  first-order step of `dt`, yet a bridge set to order 2, or an edge asking for
  four steps, reported parity. The manifest now records the requested and the
  emitted evolution. Parity of the requested evolution needs them to match;
  otherwise the status is `single_step_inspection`. A register above eight
  qubits, checked structurally but not simulated, is
  `structural_parity_passed`.
- **Angles round-trip exactly.** They were printed with 12 decimals, so a
  4e-13 coupling became `-0.000000000000`. Each angle is now its shortest exact
  literal, and a negative zero is written as `0.0`. The QPU target-readiness
  benchmark now builds its manifest with a first-order bridge, the order the
  compiler emits, so its ready path is a genuine match.
- **The emitted OpenQASM uses only `stdgates.inc`.** `rxx` and `ryy` are not
  defined there, so the pinned OpenQASM 3 importers refused the programs. Each
  coupling term is now an `rz` between CNOTs in the X basis (conjugated by `s`
  for YY).
- **`orchestrator_to_quantum()` no longer returns zeros for any input.** It
  passed layer keys (`layer_0`, ...) that scpn-quantum-control's
  `orchestrator_to_quantum_phases()` does not read, which filled all 18 phases
  with zero, whatever the state. It now requires an explicit `binding` of the
  specification's orchestrator oscillator IDs to UPDE layers, covering exactly
  the IDs the specification uses, and refuses any other binding.
- **Malformed compiler requests are refused.** A requested order or step count
  that was a boolean or a float was cast to an integer, so `True` or `1.9`
  became 1 and kept `co_simulation_parity_passed` on a bridge set to order 2;
  a zero, negative, NaN or infinite request entered the hashed manifest. The
  requested order and step count must now be integers of at least 1 and the
  requested time finite and positive. Both manifest digests refuse NaN and
  infinity, an angle bound that overflows is refused before any program is
  written, and no non-finite angle reaches the OpenQASM text. A binding that is
  not a mapping, or that has a key which is not a non-empty string, is refused
  with `ValueError`.
- The `fusion` and `scpn-all` extras required `scpn-fusion-core>=3.9.0`, a name
  that no index serves, so `pip install scpn-phase-orchestrator[fusion]` could
  not resolve. They now require `scpn-fusion>=4.1,<5.0`, the PyPI distribution of
  the SCPN Fusion Core product. 4.1 is the floor because it is the first release
  with the producer API (`scpn_fusion.integrations`) that writes the envelopes
  SPO reads; 4.0.0 installs but lacks it.
  `[tool.uv] exclude-dependencies` no longer excludes the old name, and `uv.lock`
  adds `scpn-fusion` 4.1.0 and nothing else.
- The install guide's PyPI availability table, the adapters and installation
  guides and the extensibility note name `scpn-fusion`. The
  table records that `spo-kernel` (0.5.11) and `scpn-fusion` (4.1.0) are on public
  PyPI, checked on 2026-12-03, in place of the earlier statement that neither was.
- The install-profile guard now checks the separate-product extras against that
  dated record and refuses the retired `scpn-fusion-core` name in `pyproject.toml`,
  in the uv configuration and in the availability table.

### Security

- `audit_qpu_target_readiness()` trusted the manifest it was given: a manifest
  edited to read `co_simulation_parity_passed`, with its digest left stale or
  recomputed, produced `ready_not_executed`. It now refuses a manifest that does
  not hash to its `manifest_sha256`, and rebuilds the manifest from its own
  couplings, frequencies, step and requested evolution, rerunning the program
  checks and the operator parity; a manifest unequal to its rebuild is refused.
  A manifest whose permissions were switched on is refused rather than graded.
- New `import_scpn_upde_edge_v2()` and `read_scpn_upde_import_v2()`: the v2
  record states `input_admitted`, carries the nested `compiler_status`, and binds
  `compiler_manifest_sha256` into `import_sha256`, which the v1 record leaves
  out. The reader rebuilds the embedded manifest like the readiness audit, binds
  the record to that rebuild, and requires exactly the v2 fields with the
  accepted edge schema, scope, a SHA-256 `edge_sha256` and the manifest's
  register size, so a record bound to another manifest is refused. (Corrected:
  this establishes consistency, not authenticity; the diagonal of K and pairs
  whose average yields no term are bound only by `import_sha256`, and the whole
  K is authenticated by re-importing the source edge.) The v1 record
  and its status stay as released.
- The v2 record also carries the admitted coupling matrix as `coupling_knm`,
  inside `import_sha256`. The reader rebuilds the compiler manifest from that
  matrix, so the matrix is bound to the emitted program, and returns a
  `CouplingState` rehydrated from it. A carried `coupling_state` is compared
  field by field, including the amplitude coupling `knm_r` and array dtypes, and
  a differing one or a subclass is refused. `encode_scpn_upde_import_v2()`,
  exported from `scpn_phase_orchestrator.adapters`, writes the verified record's
  portable canonical bytes without the live `coupling_state`.
- The rebuild checks the manifest's own data before allocating: the frequency
  terms must number `n_qubits`, the coupling terms may not exceed the pairs, and
  each pair must satisfy `0 <= source < target < n_qubits`. A value canonical
  JSON cannot hold is refused as a `ValueError`.

### Repository hygiene

- `tools/check_push_private_paths.sh` refuses a push that carries coordination
  records, session logs, agent instruction and rules files, or files under
  the private coordination, memory, shared-agent and internal-documentation
  directories or an agent state directory.
  Directory names match in any letter case and the last path segment counts,
  so a symlink or submodule named like a private directory is refused too.
  It reads every commit of the pushed range and every pushed tip, so a file
  that one commit adds and a later commit deletes is still refused. Merge
  commits are compared with each parent. Any git or input error refuses the
  push.
- The tracked pre-push hook runs the guard before its other checks. The
  security-assurance CI category runs it as the `private-paths` job over the
  pushed or pull-request range and the tree of the checked-out head; when
  the previous tip cannot be read, as after a force-push, it reads the whole
  history of the head.

### Tests

- Three Stuart-Landau parity tests were marked expected-to-fail with reasons
  that no longer held: `PyStuartLandauStepper.run()` exists in the Rust
  kernel, and the rk45 comparison agrees within its tolerance. All three
  passed unnoticed (non-strict xfail), including against the published 1.5.0
  kernel on Python 3.11, 3.12 and 3.13. The markers are removed, so a real
  Python/Rust divergence now fails the parity test instead of hiding behind
  them.

### Documentation

- A group ecosystem map (`docs/ecosystem.md`) describes the purpose of SCPN
  Systems Integration and Control, each project's release and status, the
  platform contracts and their consumers across groups, the relations to the
  other groups, the development plan with its gates and the claims the group
  must prove, with four new diagrams in `docs/assets`.
- The README's project table names the published releases, SPO 1.5.0 and
  SCPN Control 0.24.0, and that SCPN Control 0.24.0 requires SPO
  `>=1.4.3,<1.5`.
- The group map (`docs/group_map.md` and its SVG) names the same published
  releases.

## [1.5.0] - 2026-11-24

### Added

- The early-warning results (`SynchronisationWarning`, `CriticalSlowingDownWarning`,
  `ExplosiveSyncWarning`, `EnsembleWarning`) expose `evaluated_windows` and
  `evaluable`. A series whose windows are all baseline windows is never tested,
  and these properties make it explicit that its `warning_triggered=False` carries
  no evidence. `summary()` is unchanged, so sealed evidence regenerates byte-equal.

### Fixed

- The Studio lock gate printed an accepted advisory with the expiry of
  whichever exception for that advisory it read last, although an exception
  covers one advisory in one package, so one advisory granted for two packages
  showed one date for both. Each accepted advisory is now printed with its
  package and the earliest expiry among that pair's active exceptions, the
  day the gate fails again; an expired-exception failure names the package
  too. Which advisories pass or fail is unchanged.
- With the `cardiac` extra installed, the cardiac lead-time tests pass again under
  the locked pandas 3.1.0. wfdb 4.3.1, the newest release, uses `inplace=`, which
  pandas deprecates. pytest now exempts only DeprecationWarnings attributed to
  `wfdb` modules; the project's own deprecations are still errors.
- The Julia Koopman EDMD backend reports a singular, unregularised
  normal-equation system as `ValueError("singular system in Koopman EDMD
  solve")`, like the Rust backend. `fit_koopman_predictor` admits
  `regularisation=0`, and with Julia active a rank-deficient lift leaked a
  `juliacall.JuliaError` before, which is not a `ValueError`.
- The NumPy floor of `SpatialCouplingModulator` refuses a spatial weight or
  coupling product that overflows, as the Rust, Julia, Go and Mojo backends
  already did. It returned a coupling matrix with infinite entries before, for
  example under inverse-distance decay with `K_base=1e300`,
  `epsilon=1e-300` and oscillators 1e-200 apart.
- `ReplayEngine.verify_integrity` fails closed on an audit entry that is not a
  JSON object. It raised an `AttributeError` before, so a caller-built entry
  list crashed `build_explainability_report` instead of reporting a broken hash
  chain. The file loader already refused such lines.
- `compare_supervisor_random_baseline` validates the PRNG key before sampling.
  A batched raw key now gets the documented `key must be a one-dimensional JAX
  PRNG key` refusal instead of an error from inside `jax.random.uniform`, and a
  typed scalar key is refused before the rollout runs rather than after it.
- `simulate_multiverse_counterfactual_branches` refuses a missing, non-sequence
  or non-action branch action set with the documented `ValueError`
  (`branch[i].actions must be provided`, `… must be a sequence`, `… must contain
  ControlAction instances`). Before, both the `branch_specs` and the
  `branch_action_sets` paths converted the actions to a tuple first, so `None`
  escaped as a `TypeError`.

- A live audit stream that stops inside a frame is no longer waited on in
  silence. `iter_event_stream` (and so `tail_event_stream` and `spo watch`)
  issues one `AuditStreamTornTailWarning` when the same incomplete tail stays
  unchanged for `torn_tail_polls` consecutive polls (new keyword, default 25).
  A tail that changes re-arms the report. Complete events are still yielded
  as before.

- Hosted CI now runs the real-runtime owner tests that replaced the
  fake-kernel tests.
  - The problem: those tests were marked `native_runtime` as a whole. Every
    broad CI run deselects that marker and no job selected the new files, so
    CI ran none of them. The branch-profile coverage guard reported the loss.
  - Python and Rust cases now run in every branch profile, routed by the new
    `tests/_runtime_owners.py`. The Rust cases skip only where `spo_kernel`
    is genuinely not installed.
  - The native branch profile now builds Go, Julia and Mojo assets for all
    28 owners in `NATIVE_ASSET_NAMES`, and runs their owner suites under its
    measurement. That tuple also binds the asset sources into every
    profile's input hashes.
  - No coverage floor or reviewed residual was changed.

- `CouplingSpec.templates` is typed `dict[str, Any]`. The loader keeps each
  template's YAML definition, for example a matrix template with `matrix`,
  `orientation`, `columns` and `channels`, so the earlier `dict[str, str]`
  annotation misdescribed the loaded value.

- The whole dependency chain is aligned before the push:
  - Python: every generated lock and `uv.lock` are re-resolved to the newest compatible releases. Fourteen patch and minor moves, including grpcio and grpcio-tools 1.85.1, hypothesis 6.170.14, ipython 9.18.0, symengine 0.15.0 and websockets 17.4. The derived connectome locks follow `dev-lock.txt`. `studio-sdk.txt` also gains the hashed closure of scpn-studio-platform 0.11.3: attrs 26.1.0, jsonschema 4.26.0, jsonschema-specifications 2025.9.1, referencing 0.37.0, rpds-py 2026.9.1 and typing-extensions 4.16.0.
  - gRPC: the stubs are regenerated with grpcio-tools 1.85.1, and the `grpcio` and `grpcio-tools` floors rise to 1.85.1, the generating release.
  - Rust: wasm-bindgen 0.2.130 and its companion crates. The Phase-SINDy native coverage fixture is re-measured under the new Cargo lock; every branch and segment outcome is unchanged.
  - studio-web: TypeScript 7.0.2 and @module-federation/vite 1.23.7.
  - Held: React 19.3.1, until the Module Federation singleton moves in all Studio repositories together.

- The test suite is no longer exempt from type checking. The blanket
  `ignore_errors = true` mypy override for `tests` is replaced by
  `tools/tests_typing_ratchet.py`, which CI runs in ci-static-analysis.
  - It counts `mypy --strict` errors per test file against
    `tools/tests_typing_baseline.json`: 598 files, 8 694 errors.
  - A new or clean test file must stay clean, and no file may gain errors.
  - `--write` only lowers or drops ceilings and refuses to raise them.
  - The same baseline also caps `# type: ignore` comments per test file.
    They are counted from comment tokens, so text inside strings does not
    count. An ignore hides an error from the error count, so ignores follow
    the same rules: a new file has none, no file gains one, and `--write`
    only lowers. The first recorded count was 328 comments in 109 files;
    all of them are now gone, so a new ignore in `tests/` fails CI.
  - `typing.cast` calls in test files are capped the same way, counted from
    the syntax tree: 1 017 calls in 227 files, which may only fall.

- Six domainpack runners failed when run:
  - `agent_coordination`, `swarm_robotics` and `traffic_flow` kept hard-coded frequency arrays shorter than the layers their specs gained. They now take the spec's per-layer `omegas`. The swarm and traffic specs carry the former values with their citations, plus slow scaffold values (marked as uncalibrated) for the layers added later.
  - The three `*_nchannel` runners imported `scpn_phase_orchestrator.server`, which moved to `runtime.server`.
  - The new `tests/test_domainpack_runners.py` runs every runner as `__main__` on a copy of its pack, so plots and imprint state stay in a temporary directory.
- `domainpacks/` now passes `mypy --strict`, and CI checks it:
  - the relaxed `domainpacks` mypy override is removed;
  - runners narrow optional `amplitude`, `imprint_model` and `knm_r` explicitly, raising a named `RuntimeError` instead of an `AttributeError`;
  - the hierarchy transport demos read accepted names from the typed ledger.

- The live audit tail (`iter_event_stream`, `tail_event_stream`,
  `spo watch`) no longer stops with "truncated protobuf envelope" when it
  polls while a writer is mid-frame. The writer wrote the length prefix and
  the envelope in two writes, and the tail re-read the file strictly. The
  writer now emits each frame in one write, and the tail reads with the new
  `read_event_stream(path, allow_partial_tail=True)`, which returns the
  complete events and leaves an incomplete trailing frame for the next poll.
  A closed stream that ends inside a frame is still refused. This failed
  `test_tail_of_a_valid_stream_verifies` on macOS in CI run 41080725056.

- The Python Lorentzian fit in `OttAntonsenReduction.predict_from_oscillators`
  used interpolated percentiles while `fit_lorentzian_rust` uses nearest-rank
  quartiles, so the two owners fitted different `Δ` for the same sample
  (for example `[1, …, 8]`: 1.75 against 2.0). The Python path now uses the
  Rust law; a parity test compares both on Cauchy samples of size 1–39.
- The Mojo lane builds the embedding executable with `--target-cpu x86-64`,
  as every other Mojo build in CI does. Built for the native CPU, it died
  with SIGILL (exit -4) on some hosted runners.

- The dimension commit's CI wiring could not run as written. The coverage
  lane passed `--no-report --no-clean`, which cargo-llvm-cov 0.9.1 refuses;
  `--no-report` already keeps profiles between runs, so the flag is dropped.
  The Julia lane now deselects the Go, Mojo and Rust owner tests that run in
  their own lanes. The public dimension functions document their `Raises`
  contracts, and `monitor/_dimension_numerics.py` gets direct tests against
  exact rational and `math.hypot` oracles.
- The branch profile guard's first hosted runs found three more gaps:
  - The reviewed residual disposition was not rebound after the dimension
    floors were raised.
  - The delay loader has a missing-export refusal that only the
    defective-kernel fixture reaches. It is now a reviewed residual, bound to
    its source and line digests.
  - The delay Julia-absence child measured the whole package with
    `config_file=False`, which dropped the repository omit list and recorded
    the generated gRPC stubs as unexecuted source. It now applies the omit
    patterns from `pyproject.toml`.
- The native branch observation step now runs the embedding tests, so the
  native return paths of `monitor/embedding.py` are measured in the profile.
  Its two child-process profile tests are deselected there. They build
  symlinked environments under the uploaded basetemp, which made the native
  profile artifact 3.3 GB instead of 8 MB, and the guard runner died while
  reading it. They remain qualified in the Julia lane and in ffi-test.
- The Go and Mojo delayed-integration steps appended coverage without the
  lane's `COVERAGE_FILE`. With `parallel = true`, pytest-cov then combined and
  removed `.coverage.go` and `.coverage.mojo`, so both lane coverage artifacts
  went missing and the coverage guard could not start. Both steps now write
  to their lane's data file.
- The dimension unit had added branch floors to the line-coverage threshold
  file, whose guard reads line-only data and therefore refused on every run.
  The same six 100 % branch floors already live in the branch threshold file,
  which the branch-profile guard enforces, so the duplicate section is
  removed. No floor is lowered.

- **Delay embedding: every native owner now follows the Python law.**
  - Mutual information in the Go, Julia and Mojo owners binned with
    `floor((x - min) / dx)`. NumPy `histogram2d` instead uses its edge array
    with an inclusive last edge, so values on a bin edge were counted in
    different bins. In a probe, 45 of 300 bin-edge cases gave a different
    mutual information.
  - The Rust owner took one global range for both windows and multiplied by
    `1/n`, so its `optimal_delay` followed a different law.
  - All four natives now share the edge law and use separate window ranges.
    Each has a native bin-edge unit test.
  - The nearest-neighbour search compares squared distances in every owner
    and takes the square root at the end.
  - `delay_embed`, `mutual_information`, `nearest_neighbor_distances`,
    `optimal_delay`, `optimal_dimension` and `auto_embed` accept `backend=`.
    The new `embedding_backend(slot, backend)` names the owner that a call
    would use.
  - An explicitly named owner that fails, or returns output that disagrees
    with the reference, raises `RuntimeError` instead of falling back.
  - Native mutual information is checked against the reference within a
    relative 1e-12. Native neighbours are checked for optimality.
  - The substitute tests are replaced by
    `tests/test_embedding_real_runtime.py`. It calls the real public
    functions on every available owner and compares them with independent
    oracles. Child-process profiles cover the Python-only and Rust-only
    installs.
  - CI qualifies the Go, Julia and Mojo owners in their lanes.
  - Comparison evidence: `docs/reference/data/embedding_real_runtime_2026-10-29.json`.

- **Withdrawn: the grid cross-system external validation (IEEE-39 and Kundur against
  ANDES small-signal eigenvalues).** A re-run that reproduces the published values to
  their rounding, with the simulator's messages captured, shows that the published
  runs contain a failed initialisation at 5 of 14 operating points on IEEE-39 and at
  6 of 14 on Kundur, and that the Kundur runs also contained a line outage scripted in
  the case file. On the operating points with a valid initialisation no rank agreement
  is shown on either system; the five IEEE-39 points that carried the published 0.87
  are the five with a failed initialisation. The README, the fact-based overview, the
  documentation index, the executive overview, the use-case and gallery tables, the
  engine guide, the study (§3.9 and the places that cite it) and the example's README
  now say so. The benchmark script, the sealed artefact and its tests are unchanged
  and are kept as the record of what was published; correcting or retiring them is
  separate work.
- The grid cross-system result is now stated as what the sealed evidence shows.
  The study (§3.9), the README and the fact-based overview said the detector's
  estimate "matches" or "recovers" the small-signal eigenvalue and quoted
  "ρ = 0.87 / 0.60–0.66" for "the coherent aggregation". The sealed file holds a
  rank agreement only, for two aggregations that are each better on one system
  (mean 0.87 and 0.60, spatial 0.47 and 0.66), against a reference that is the
  largest real part in a frequency band rather than a tracked mode. The texts
  now say so; no evidence file, code or number is changed.
- Connectome generation checks dense square/byte capacity and allocation in
  Python and the original Rust boundary, so oversized requests raise `ValueError`
  instead of a native indexing panic. Cache keys retain the selected original
  generator, and every public result remains a separate writable copy.
- Original neurolib HCP ingress validates counts before data access and preserves
  cortical AAL2/LRLR subject-average ordering. Synthetic self-coupling must be
  exactly zero. Original pipeline consumers now match independent Euler/RK4
  trajectories; installed Rust/HCP and genuinely absent Python profiles exercise
  all owning contracts. Current cold/warm measurements replace unsupported
  acceleration claims; Python/Rust seeded noise laws remain distinct.
- CI enrolls connectome source, original owning tests, installed runtime coverage
  and complete hash-locked provider dependencies. The distributed job inventory
  also includes the existing ethical-cost runtime job.

- Ethical-cost density now counts all exactly nonzero entries, and the native
  Jacobi solver preserves tiny graph scales. The public adapter rejects
  original measurement/scalar aliases, converts floating/eigen failures to
  `ValueError`, and copies unaligned buffers safely for FFI. Original owning
  consumer tests use actual installed native and kernel-absent runtimes;
  independent numerical regressions and fresh public/Criterion measurements
  replace flag-switched parity and stale timing/compliance claims.

- Phase-SINDy now uses rectangular SVD in the native kernel, matching the
  Python minimum-norm fit for dependent features. Native phase derivatives
  handle arbitrary whole turns and preserve exact half-turn signs. Failed
  Python fits retain previous equations. Installed native and Python-only
  CSV/CLI regressions and diagnostics verify signed directed coefficients.
  Dedicated strict quality and native runtime CI lanes exercise these profiles.
  Source-bound coverage admission checks retained report fixtures and named
  observer exceptions; bounded native SVD nonconvergence remains measured debt.
  The restored commit hook checks explicit staged files without withdrawing
  other work, and the native subprocess tests use the existing test policy.

- The Julia UPDE adapters resolved `juliacall.JuliaError` before every call,
  so an environment without juliacall could not reach the adapters' output
  validation. The exception type is now resolved only after a call fails.
  The API reference documents `runtime.cli.serve`, and the container,
  workflow-hygiene, documentation-inventory and UPDE dispatch tests follow
  the installed-package image, the native-runtime CI steps, the 99 API pages
  and the wrapped-phase output contract.

- Required-native local server startup now executes public phase and amplitude
  checks, exposes the selected backend and kernel digest, and refuses fallback.
  Source checkout Rust profiles resolve the local kernel into the project
  environment. The container installs server dependencies and builds the Python
  package, serves by default, and publishes locally without automatic restart.
  Native FFI CI explicitly exercises real CLI/HTTP and kernel-absent profiles.
  Native admission also refuses a process that retained NumPy selection before
  a real kernel installation. Embedded CPython loading without a library path
  now reports a clear refusal after numerical verification instead of raising
  an unhandled attribute error.

- Scalar dense/CSR UPDE, stateless Python/Rust/Go/Julia/Mojo schedules, JAX
  dense/masked Kuramoto and generated WebGPU Euler canonicalise a floating
  remainder rounded to the upper phase endpoint, and signed zero, to positive
  zero without clipping interior phases. Target precision remains explicit.
  Dense/CSR computed divergence refuses before state publication or plasticity,
  retains the pre-step adaptive proposal and cached order parameter, and permits
  valid same-instance retry.
  JAX host readback refuses conversion overflow; browser controls and actual
  readback enforce the float32 contract. Julia bridges translate genuine native
  domain errors while preserving other runtime errors. Real public/native/JIT/
  browser regressions and fresh cross-language diagnostics cover these paths.

- Cellular-sheaf RK45 advances the full configured interval in Python and
  Rust; native substeps partition that interval. Both paths use maximum scaled
  component error and bounded adaptive progress. Invalid numerical results
  refuse while preserving caller inputs and the pre-call proposal across
  whole batches; rounded upper torus endpoints map to equivalent zero so
  valid near-zero trajectories continue. Source-type validation rejects temporal
  and mixed boolean sequence aliases, and geometry checks prevent native
  cardinality overflow.
  Real public/native equations, direct readonly buffer behavior and recovery
  tests replace simulated producers. All three methods have refreshed seeded
  diagnostics in native and genuinely kernel-absent environments.

- Sparse native integration snapshots phase, frequency and CSR inputs before
  requesting writable coupling. Shared NumPy storage preserves entry-time
  values and direct native plasticity writeback; readonly native coupling
  raises `ValueError` instead of a borrow panic. Real public/native equations,
  refusal recovery and kernel-absent tests replace simulated paths. Real
  overflow, canonical torus projection and adaptive-underflow regressions enforce the
  same output/timestep guards in the Python fallback without publishing an
  invalid diagnostic. Integer inputs retain fractional terms without unsigned
  or narrow-integer phase subtraction wrapping; failed batches retain their
  entry timestep diagnostic. Reproducible sparse diagnostics and CSR buffer/timestep
  documentation are updated for both actual environments.

- gRPC errors never carry exception text. Binary (`-bin`) request metadata
  broke the UTF-8 decode in the authorisation step, and grpcio answered any
  unauthenticated caller with `UNKNOWN` and the interpreter's decode error;
  undecodable metadata pairs are now ignored. Any other unexpected failure in
  a call answers `INTERNAL` with the fixed detail `internal error` and is
  logged server-side. Authored request refusals are the explicit
  `GrpcRequestRefusalError` type and still arrive verbatim as
  `INVALID_ARGUMENT`. Real-server probes cover every RPC.

- Physical waveform extraction preserves representable large envelope means
  and variation scores in Python and Rust by scaling intermediate statistics
  and using native hypot magnitudes. Non-finite analytic signals caused by
  filtering/Hilbert overflow are refused before returning phase metadata.
  The absolute low-envelope quality floor remains unchanged. Real public/native regressions and reproducible local
  diagnostics cover periodic, modulated, filtered and degenerate waveforms.

- Symbolic graph walks retain full signed and unsigned integer distances
  without subtraction overflow or saturating the cumulative path length.
  Native vector extraction preserves strided observation order; public input
  normalisation retains unsigned labels and aligns buffers before native access.
  Vocabulary counts above native capacity use the Python implementation, with
  real-path diagnostics documenting the execution and float64 precision limits.
  Symbolic vector support requires kernel 0.5.11 or newer; both Rust extras
  enforce that floor. Above `2**53`, ring phase and graph quality equivalence
  is numerical rather than bitwise. Integer-first ring scaling also changes
  rounding order relative to earlier kernels; bitwise replay is not guaranteed.
- Dense native integration snapshots shared NumPy inputs before borrowing
  writable coupling, preserving plasticity writeback and replacing coupling
  borrow/writeability panics with `ValueError` refusals.
- Explicit Python selection in fixed-frequency and scheduled UPDE dispatch
  reaches the NumPy runner rather than an available accelerator, so
  comparative benchmark labels describe the executed backend.
- Public dense Rust callers document and test their inherited writable-coupling
  requirement. Earlier forced-Python parity comparisons require a rerun because
  the previous selector could execute an accelerator instead of NumPy.
- Binding validation rejects required nonderived channels backed only by empty
  driver mappings, matching the channel algebra runtime-evidence report.

- Sleep staging uses Python by default, avoiding the slower native-wrapper
  path observed in public-API measurements. Both helpers accept an explicit
  `backend="rust"` override; absent kernels and unknown backends are refused.
  Stage thresholds, ultradian timing and input/output validation are unchanged.
- Direct Petri-to-PRISM guard thresholds and multiverse audit action labels
  retain binary64 precision instead of rounding to six significant digits.
  NumPy/JAX rollouts and Studio review preserve the same action text; newly
  generated audit hashes reflect the corrected labels.
- The root `LICENSE` held a 16-line custom notice that licence scanners could
  not match, so the repository was reported as `NOASSERTION`. It now carries
  the standard AGPL-3.0 text with a "How to Apply" notice naming SCPN Phase
  Orchestrator, the canonical concepts (1996) and code (2020) years, the SPDX
  identifier and the commercial-licence route. `NOTICE.md` gave the code year
  as 2026 and now reads 2020–2026. Nine legacy file banners carried a 1998
  start year and now read 1996. `tests/test_licence_metadata.py` checks the
  licence text against the FSF original, the licence on every manifest, and
  every tracked file for piped SPDX expressions or the retired start year.
- The federated transport verifies each node update record's seal.
  - The federated aggregator seals every node update record with
    `update_hash`. The transport checked only that the value was a SHA-256
    digest and then cited it in signed, hash-linked envelopes. A record
    edited after sealing, for example with its privacy spend set to 0 or a
    different policy delta, was transported under its original hash.
  - The transport now recomputes the seal with the aggregator's rule: the
    record's canonical JSON without `update_hash`, integers kept as integers,
    and `policy_delta` as pairs in the record's order. It refuses a record
    that does not match. The transport test fixtures had sealed different
    values from the ones they carried; they are sealed from their own
    content now.

- The supervisor's CBF admission gate rate-limits against the last admitted
  value.
  - `PolicyCBFChannel` is frozen, and its `previous_action` was the rate
    limit and fallback reference for every decision of the run. With
    `max_rate = 0.1`, a zeta ramp 0.1, 0.2, 0.3, 0.4 stayed at 0.1 for the
    whole run, and a jump was limited relative to the constructor value, not
    to the knob's current value.
  - `PolicyCBFAdmissionGate` now keeps the last admitted value per channel and
    passes it to `PolicyCBFChannel.admit(previous_action=...)`. The channel's
    `previous_action` is the reference for the first decision only.

- Policy rules refuse a non-integral layer index or fire limit.
  - The policy loader read `condition.layer` and `max_fires` with `int()`. A
    rule written with `layer: 1.9` watched layer 1 and `max_fires: 2.5`
    fired twice, with no error; the text `"2"` was also accepted.
  - Both fields now must be integers. All 37 shipped policy files already
    use integers.

- The supervisor classifies a non-finite mean order parameter as CRITICAL.
  - A diverged simulation or a failed monitor yields `R = NaN` or `inf`.
    Every threshold comparison in `RegimeManager.evaluate` is false for NaN
    and for `+inf`, so the Python path proposed NOMINAL (RECOVERY from
    CRITICAL) and the supervisor treated a failed state as healthy. The Rust
    kernel's `classify_regime_from_summary` already returned Critical.
  - The Python path now returns CRITICAL for a non-finite mean `R`. A test
    checks both regime managers against each other.

- Studio's `zeta` and `Psi` replay knobs drive the oscillators as SPO defines
  them.
  - Elsewhere in SPO `zeta` is the driver strength and `Psi` the target phase
    of `zeta * sin(Psi - theta)`. The Studio replay added `zeta * Psi` to the
    natural frequencies instead: `zeta = 2, Psi = 0` left the replay
    unchanged (R 0.937), where the driven runtime reaches R 1.0.
  - A positive `zeta` now sets the simulation's driver strength and a
    constant `Psi` target. `zeta = 0` keeps the spec's own drive.

- Studio deployment packages state the replay gate from the replay status.
  - The operator checklist marks "Run local replay" as blocked until the
    replay status is `completed`. The deployment package and the package
    materialisation plan listed "local replay completed" for the same
    project state regardless.
  - The gate now reads "local replay not completed" unless the recorded
    replay completed.

- A Studio verified hardware package no longer reports an invalid binding as
  passed.
  - Studio replays a binding spec even when validation reports errors, and
    blocks Docker and WASM packaging for it. With complete hardware evidence
    the verified hardware package still returned `review_ready`, listed the
    safety gate "binding validation passed" and offered handoff commands for
    the same spec.
  - The package now takes the export warnings that block deployment. With
    any of them, or an incomplete replay, it is `blocked`, lists
    `blocked_reasons`, shows "binding validation blocked" and offers no
    commands.

- The Studio Topos, evolutionary and lineage panels verify report seals.
  - The Topos symbolic and policy reports, the evolutionary search and
    policy-DSL reports, and the autopoietic lineage manifest each carry a
    SHA-256 of their own canonical JSON. The panels checked only the digest
    format, so a report edited after sealing, for example a failed Topos
    validation turned into a passed one, rendered under its original seal.
  - Each panel now recomputes the seal with its producer's rule: the
    policy-DSL report is hashed with `report_hash` blank, the others without
    the seal field. Topos domain-example hashes also cover rules held outside
    the example record, so they cannot be recomputed from it and stay
    format-checked.

- The Studio multiverse panel verifies the rollout and risk-report seals.
  - A risk report whose rejected branches were rewritten as approved
    rendered as "2/2 branches approved" under its original `report_hash`,
    and an edited rollout manifest rendered under its `manifest_hash`. The
    panel checked only the digest format.
  - The panel now recomputes both seals after its structural checks: the
    manifest over the record with `manifest_hash` blank, the risk report over
    the record without `report_hash`, as the supervisor produces them.

- `spo --help` no longer fails on Windows when its output is redirected.
  - Windows writes redirected output in the ANSI code page, usually cp1252.
    The `quickstart` summary contained `→`, which cp1252 cannot encode, so
    `spo --help > help.txt` and `spo quickstart --help | more` stopped with
    `UnicodeEncodeError`. The summary now reads "Run the validate, run,
    replay, and report golden path".
  - A new test renders the help of every command and checks that it encodes
    to cp1252.

- The Studio strange-loop and information-geometry panels verify record seals.
  - Each strange-loop result record and information-geometry proposal record
    carries a SHA-256 of its own canonical JSON (`result_hash`,
    `proposal_hash`). The panels checked only that the digest was 64 hex
    characters. An edited record, with lowered drift scores, a flipped
    trigger verdict or a zeroed Wasserstein distance, rendered under its
    original seal.
  - Both panels now recompute the seal after validating the fields and
    refuse a record that no longer matches it.

- A Studio owned-connector record no longer mixes two binding contracts.
  - `build_owned_live_connector_runtime_record` names the `contract_hash` of
    the replay's connector plan but built the sync envelope from the binding
    spec on disk. When the spec was edited after the replay, the record was
    `accepted` under the replay's contract while the adapter had run on the
    edited one.
  - A spec that no longer yields the replay's contract now blocks the record
    with "binding spec changed since the replay; replay it again".

- The deployment commands Studio gives the operator now run.
  - The audit and WASM exports listed `spo audit summary` and
    `spo export wasm`, which are not CLI commands. The audit export now lists
    `python -m json.tool spo_studio_audit.json`, and the WASM export lists the
    `wasm-pack` build of the readiness checklist.
  - The docker target began with `docker compose config`, although Studio
    exports no compose file for it. The docker manifest now lists the image
    build.
  - `docker run ... scpn-phase-orchestrator:local spo run binding_spec.yaml`
    passed `spo` to an image whose entrypoint is already the `spo` CLI, and
    ran in `/app` instead of the mounted directory. It now passes
    `run binding_spec.yaml --audit audit.jsonl` with `-w /workspace`.
  - The compose validator services passed `python -m
    scpn_phase_orchestrator.runtime.cli ...` to the same entrypoint, and their
    healthchecks called that package with `-m`, which has no `__main__`. The
    services now pass `validate binding_spec.yaml`, and the healthchecks call
    the entrypoint's callable.
  - A new test runs each of these commands against the real CLI in a
    workspace that holds the exported files.

- The container image runs the `spo` CLI again.
  - The `Dockerfile` entrypoint imported `scpn_phase_orchestrator.cli`, a
    module that was removed when the CLI moved to
    `scpn_phase_orchestrator.runtime.cli`. Every `docker run` of the image,
    including the default `--help`, stopped with `ModuleNotFoundError`.
  - The entrypoint now imports the same callable as the `spo` console script.
    A new test runs the entrypoint argv from the `Dockerfile` with its
    `PYTHONPATH`, for `--help` and for the documented
    `run domainpacks/...` command.

- The Studio product manifest refuses a panel that enables a gate it declares.
  - The manifest states for the whole product that QPU execution, hardware
    writes, and network access are not permitted. It checked only five fixed
    gates on each panel. A panel record with `qpu_execution_permitted`,
    `hardware_write_permitted`, `formal_proof_claim_permitted`, or
    `direct_hot_patch_permitted` set to `True` was published unchanged under a
    manifest that said the opposite.
  - Every `*_permitted` gate and `network_opened` that a panel declares must
    now be `False`, or `build_studio_product_manifest` raises `ValueError`.

- The C15 ethical cost gives the same result on the Rust and NumPy paths.
  - The Rust kernel computed the algebraic connectivity λ₂ from the raw
    Laplacian `D − |W|`, which counts self-loops and is not symmetric, with
    a solver that assumes a symmetric matrix. NumPy uses the symmetrised
    graph `(|W| + |Wᵀ|)/2` without self-loops. For an asymmetric coupling
    the two backends therefore returned different costs (0.935 against
    0.912 in a 6-node case). The Rust Laplacian now matches NumPy.
  - `compute_ethical_cost` validates its inputs once, before choosing a
    backend. Rust had returned a NaN or finite cost for NaN phases or
    couplings that NumPy refused, and both accepted a coupling matrix whose
    size did not match the phases.
- `GeometryCarrier.update` no longer corrupts its state on a non-finite
  gradient. It subtracted the finite-difference gradient from z before
  checking it, so a single NaN from the cost callback wrote NaN into z. The
  post-update decode then raised, and every later decode failed, so the
  carrier could not recover. The step is now checked before it is committed;
  on failure z and the step counter are left unchanged.
- SSGF Langevin noise is fresh on every call, and non-finite inputs are
  refused. With the Rust kernel and no generator, `add_langevin_noise`
  passed the fixed seed 42, so every step added the same "noise" (the NumPy
  path drew new noise each time). A NaN temperature or step silently
  returned NaN. In `boltzmann_weight`, a NaN energy or temperature made the
  NumPy path clamp the exponent to +700 and return the largest possible
  weight, while the Rust path returned NaN. Both functions now require
  finite inputs, and the Rust path gets a fresh seed per call.
- Formal-verification evidence cites only the package it was sealed as.
  `FormalVerificationPackage` seals its manifest as the canonical SHA-256 of
  every other field, but `build_formal_verification_evidence` (used by
  `spo assurance-case` and `spo certification-evidence`) only required
  `package_hash` to be a non-empty string. A manifest with an added
  property, a new name or a changed artefact hash was therefore cited under
  the original package's hash. The hash is now recomputed.
- `spo audit-detector` refuses a `detector_name` that is not a non-empty
  string. `str(spec.get("detector_name"))` turned `null` into `"None"` and a
  number into its digits, and the sealed audit record then named that as the
  audited detector.
- A NaN per-node privacy spend can no longer bypass the federated DP-noise
  budget. `epsilon_spent = NaN` made the summed spend NaN, so the check
  `spent > epsilon` never fired and the request was admitted whatever the
  other nodes had spent. `spo federated-dp-noise-service-preflight` accepts
  the `NaN` literal in its JSON input and issued a review bundle for such a
  request. Each node's spend must now be a finite non-negative real; a
  boolean or text value is refused.
- The plugin lifecycle, remediation and scheduler commands verify the seal
  of every review artefact they consume. Each artefact is sealed last with
  `payload[field] = _record_hash(payload)`, but the consumers checked only
  that the field held 64 hex characters. An edited artefact therefore went
  down the chain under its stale hash: a scheduler dashboard row changed
  from `blocked` to `completed` became a `no_op` in the next control plan.
  This affected nine payload loaders (drilldown, remediation plan, action
  status, execution dashboard, deployment handoff, scheduler queue,
  telemetry, adapter handoff, acknowledgement) and eight direct loads
  (replay, dashboard, control plan, runbook, automation profile ×2, retry
  profile, capture). The seal is checked after the structural checks, so
  specific schema errors keep their messages. `overdue` flags must be
  booleans in the dashboard and control plan: `bool("false")` is true.
  Test fixtures that built these artefacts by hand now seal them with the
  CLI's own record hash (`tests/sealing.py`).
- `spo supervisor-candidate` no longer coerces flags and labels before the
  autotune dataclasses validate them. The dataclasses refuse a non-boolean
  flag, but the CLI applied `bool()` first, so `"require_stl": ""` silently
  disabled a safety requirement and `"unsafe": "false"` marked a safe tick
  unsafe. `str(None)` also put a backend named "None" into the sealed
  provenance. Flags must now be JSON booleans, and `active_backend` and
  `safety_tier` must be non-empty strings.
- `spo queuewaves check` analyses the services it monitors. The command was
  documented as "scrapes once, runs the pipeline … use in CI or cron", but it
  never contacted Prometheus. It fed seeded random noise to every service and
  printed "No anomalies detected." with exit 0, even when the configured
  Prometheus did not exist. It now fetches each service's recent history with
  one PromQL range query (the new `PrometheusCollector.backfill`). A service
  with too little data, for example because Prometheus is unreachable, makes
  the result unknown: exit 2, never "healthy". The guide and the CLI
  reference document exit codes 0/1/2. The tests run the real HTTP path
  against a local server speaking the Prometheus range API.
  The server's `POST /api/v1/check` likewise answers 503 until every
  configured service has data. It had analysed whatever subset was ready,
  and the pipeline kept a missing service's last phase, so a partial scrape
  could read as healthy.
- `spo assurance-case` refuses an evidence row whose id, category or summary
  is not a non-empty string, or whose record is not a JSON object.
  `str(row["evidence_id"])` turned `null` into `"None"`, and
  `dict(row["record"])` reshaped a list of pairs, so malformed evidence
  entered the assurance case under invented identifiers. A malformed
  evidence file is now a clean error, not a traceback.
- `spo digital-twin-observability-bundle` now bundles only scheduler records
  whose own hash covers their content. It copied the dashboard and replay
  hashes as linkage and counted their rows without checking them, so an
  edited row under a stale hash was bundled as if it were the sealed record.
  Both hashes are now recomputed with the scheduler's canonical record hash.
  A row's `overdue` must be a boolean: `bool("false")` is true, so a text
  flag counted as overdue.
  `spo digital-twin-grafana-dashboard-pack` and
  `spo digital-twin-live-deployment-playbook` also verify the seals of the
  bundle and pack they consume. Before, a bundle whose linkage counts were
  edited to clear the rollout gate produced a "ready" playbook. The pack
  also refuses a metric prefix that is not a Prometheus name: it is spliced
  into the PromQL panel queries. The playbook refuses boolean counts.
- `spo chaos` scores resilience under the pack's own closed loop.
  `run_resilience_experiment` called `simulate` without the spec path, so a
  domainpack's `policy.yaml` never loaded. For 18 of the 35 packs that ship a
  policy, `spo run` fires actions the chaos runs never saw (`epidemic_sir`:
  32 actions against 0 over 200 steps). `run_resilience_experiment` takes
  `binding_spec_path`, and `spo chaos` passes it.
- `spo provenance-attest` refuses a spec entry without a real string field.
  `str(entry.get("name"))` turned a missing subject name into the text
  `"None"`, and a number into its digits. The ML-DSA-signed SLSA statement
  then attested an artefact literally named "None", and a dependency whose
  URI was "None". Subject `name` and `sha256` and descriptor `uri` and
  `sha256` must now be non-empty strings. A descriptor's `name` stays
  optional.
- `spo scaffold --llm` no longer overwrites an existing pack's
  `binding_spec.yaml`. The plain scaffold keeps an existing spec, but the
  LLM scaffold replaced it wholesale and discarded a hand-tuned pack; it now
  refuses and names the file. The domain-name check uses a full match: `^...$`
  with `re.match` accepted a name ending in a newline and created a
  directory with that name.
- `spo validate` now checks the `policy.yaml` next to the binding spec, the
  file `spo run` loads. A pack with a malformed or unparseable policy used to
  print "Valid" and then fail on `spo run` with "invalid policy rules".
- `spo supervisor-baseline-experiment` refuses non-finite scenario values
  and conflicting dependency locks before running. `json.loads` accepts
  `NaN` and `Infinity`, and `nan <= 0` is false, so a non-finite `dt`,
  coupling, phase or frequency passed validation and failed later with an
  unrelated serialisation error. A `--dependency-lock` label given twice with
  different digests silently kept only the last digest in the provenance
  output. Repeating an identical lock is still accepted.
- `spo watch` verifies a live tail correctly. A tail that started mid-stream
  began at sequence N + 1, which the integrity check (expecting sequence 1
  and the zero hash) always refused. Every valid stream watched without
  `--from-start` ended with "stream integrity: FAILED (0 events)" and exit
  code 1. The chain is now re-read from the start of the file up to the last
  watched event, and the watched events must match its tail.
- `spo replay --output` writes the summary to the file. The option was
  declared and documented but never used, so nothing was written.
- An audit log and its protobuf event stream can no longer share a file.
  `spo run --audit-stream audit.jsonl` derived the JSONL log path by swapping
  the suffix to `.jsonl`, which gave the stream path itself, and `--audit X
  --audit-stream X` did the same explicitly. Both writers appended to one
  file, the run died on a protobuf `DecodeError`, and neither `spo replay` nor
  the stream reader could parse what remained. `AuditLogger` now refuses an
  `event_stream` that is the same file as its log, including under another
  spelling or through a symlink. `spo run` reports the clash before writing
  anything.
- The live server loop (`runtime.server.SimulationState`) now integrates the
  drive the binding spec declares: baseline `zeta`, `Psi`, and the physical,
  informational or symbolic `Psi` driver. The dashboard, the gRPC phase
  stream and the Studio replay all run through this loop, and it passed
  `zeta = 0` and `Psi = 0` to the engines. That dropped the drive every
  shipped domainpack declares, so the dynamics they served differed from
  `spo run` for the same spec (`swarm_robotics`: R 0.72 against 0.53 after
  300 steps). Both loops now resolve the drive through one function, and the
  open-loop trajectories match `simulate` on all 36 shipped packs.
- A scenario hook's phase edit now reaches the amplitude-mode (Stuart-Landau)
  integrator. `simulate` integrates a combined phase-and-amplitude state that
  it builds once before the loop, and it never wrote a hook's
  `context.phases` back into it. Every phase perturbation was silently
  dropped, including chaos `sensor_noise` (2 rad for 20 steps had no effect
  at all), on the 32 of 36 shipped domainpacks that run in amplitude mode.
- A `zeta` control action in `simulate` now lasts exactly its TTL, and then
  the spec's baseline drive returns. At expiry the drive used to be set to
  0.0, dropping a non-zero baseline (0.02 in `minimal_domain`) for the rest
  of the run. `int(ttl_s / sample_period_s)` also meant a TTL of 0, or one
  shorter than a step, never expired, and every other TTL ran one step short
  (0.05 s at 0.01 s gave 4 steps). A partial step now rounds up, and a zero
  TTL has no lasting effect.
- Two shipped domainpacks now run, and `validate_binding_spec` refuses what
  `simulate` refuses. Both `agent_coordination` and `identity_coherence`
  validated cleanly and then failed on the first `spo run`.
  - **`agent_coordination`** had three layered protocol-net defects:
    string arcs instead of `{place, weight}`, guards on place token counts
    (`"idle > 0"`, `"claimed > 0 and merging == 0"`, where guards read context
    metrics), and an empty `place_regime`. Its arcs now use the documented
    form, the place-count guards are gone (input arcs already require the
    tokens), and every place maps to `NOMINAL`, so the net still leaves the
    regime unchanged.
  - **`identity_coherence`** gave knob `K` two bounds, [0, 2] globally and
    [0, 3] on `layer_2`. The runtime projector holds one bound per knob and
    refuses that. The layer bound is now the narrower [0, 2].
  - **The validator** checks protocol-net arcs, places, initial tokens and
    guard grammar. It refuses a guard on a place name and builds the net with
    the runtime's own builders. Actuators sharing a knob must agree on limits
    and on any rate limit. Its docstring already claimed protocol-net checks
    that did not exist.
- A phase-gossip peer counts as active only while its timestamp lies within
  `peer_timeout_s` of the local time, on either side. `synchronise` checked
  only `now - wall_time_s <= timeout`, so one message from a peer whose clock
  ran an hour ahead steered the local phases for that hour, long after the
  peer stopped sending. Expired peer states were also never dropped. They are
  now removed from the peer table, and their sequence watermarks are kept so
  a replayed message is still refused.
- The OpenTelemetry exporter publishes `spo.r_global` as the mean layer order
  parameter, the value Prometheus publishes under `r_global`. It used to set
  the gauge from `stability_proxy`, which some producers define differently
  (a weighted mean, the quantum bridge's fidelity), so the two backends
  reported different values under the same name. It also skipped the
  finiteness check Prometheus applies to layer `R`, so a NaN layer was
  recorded instead of refused.
- `underdamped_oscillator` refuses non-finite and non-real parameters. Its
  sign checks (`frequency_hz <= 0`) are false for NaN, so a NaN frequency,
  damping ratio or step, or an infinite step, returned a plant made of NaN
  matrices, and `True` was taken as 1 Hz.
- `replay_lead_time` measures lead time only on whole samples against a fresh
  monitor. A float onset gave fractional lead times, a NaN onset silently
  discarded a real lead, and `True` was taken as sample 1. A monitor that had
  already consumed a stream numbered its alarms from where it stopped, so a
  real 0.5 s lead (alarm 100, onset 150) came out as "not led" (alarm 250).
  The onset must now be a positive integer, and a used monitor is refused
  until `reset()`. `GridModalStreamMonitor.samples_seen` exposes the count
  this check reads.
- `GridModalStreamMonitor.from_evidence` and `from_stream_evidence` verify
  the `content_hash` of the artefact they are documented to read as sealed.
  Before, an edited artefact configured the monitor. Raising the certified
  threshold to 1e9 produced a monitor that never alarms, and a `true`
  threshold was coerced to 1.0. Certified values now pass to the constructor
  unconverted, so a bool, a string, or a fractional persistence is refused.
  `from_stream_evidence` now enforces its documented rule that
  `target_false_alarm` matches the sealed `target_stream_false_alarm`; a
  different target selected a configuration the sealed verdict never chose.
  The check shares one loader with `ModalSentinel`, whose sealed values also
  pass through unconverted.
- The PMU ringdown and IBR ride-through CSV screens parse the bytes their
  `source_sha256` digest covers. Before, they hashed one read of the file and
  parsed a second, so a file replaced in between was screened under another
  file's digest. They now decode with `utf-8-sig`: a spreadsheet "CSV UTF-8"
  export, whose byte-order mark had glued itself to the first column name,
  used to fail with "missing required column time_s" and now screens like
  the plain file. The IEEE PMU adapter uses the same decoding.
- `compute_resilience` refuses a non-finite order-parameter history. One NaN
  sample turned the largest coherence drop into NaN, which `max(0.0, nan)`
  reported as 0.0. A real 0.8 drop therefore scored as no drop at all, and a
  run whose final order parameter was NaN still came out `recovered=True`
  with a hash taken over non-standard JSON. A diverged run now raises
  `ValueError` instead of scoring as resilient.
- Chaos faults now end when their window ends and hold a constant strength
  inside it. The simulation keeps whatever a scenario hook writes, and the
  chaos hook re-applied each fault to the already-faulted values every step.
  A 0.5 rad/s `frequency_drift` over 4 steps ramped the natural frequencies by
  2.0 rad/s and left them there. A 0.5 `drive_dropout` cut `zeta` to 1/16 for
  the rest of the run, and a `coupling_drop` kept the coupling down after its
  window. The `coupling_drop` was also taken from the step-0 coupling, which
  discarded the supervisor's adjustments. `run_resilience_experiment`
  therefore measured recovery from a fault that never ended. The hook now
  removes its previous-step perturbation before applying the faults active on
  the current step. Overlapping faults combine (offsets add, factors
  multiply), and supervisor changes to the coupling or `zeta` made during a
  window are carried into the restored values.
- The deterministic step loop no longer thaws a garbage-collector generation
  the caller froze. `run_deterministic_loop` called `gc.unfreeze()` on exit,
  which thaws the whole permanent generation, so a process that had frozen
  its heap before forking workers lost that state (19,604 frozen objects
  became 0). The loop now thaws only when nothing was frozen before it
  started. `DeadlineBudget` refuses a non-bool `freeze_gc`: the string
  `"False"` used to freeze the collector and appear as `'False'` in the timing
  summary. It also refuses a `period_s` below 1 ns, which rounded to a
  zero-length period.
- The protobuf audit stream writer refuses events its own reader would reject.
  `EventStreamWriter.write` accepted an event type longer than 128 characters
  or containing control characters, including one derived from a payload's
  `event` field. The reader refused that envelope, so one such write made the
  whole stream unreadable, earlier events included, and blocked reopening it
  for append. A non-mapping payload was refused only after the sequence had
  advanced, so the next valid event opened a gap that failed integrity
  verification. The writer now validates the payload and event type before
  touching any state, an explicit empty event type is refused instead of
  silently replaced, and `EventStreamWriter.resolve_event_type` exposes the
  same check. `AuditLogger` with an event stream runs it before writing the
  JSONL line, so the two logs no longer diverge on a record the stream refuses.
- The gRPC server rate-limits an unauthenticated caller by its peer address.
  With no API key configured, it keyed the limiter on the `x-api-key`
  metadata the client sends, so a new value on each request dodged the limit.
  The configured key is now compared in constant time
  (`hmac.compare_digest`), as the HTTP server already did. The token-bucket
  limiter drops buckets that have refilled to capacity once more than 10,000
  identities are tracked, so a stream of distinct identities cannot grow it
  without bound.
- Audit-chain verification no longer accepts records without `_hash` inside a
  hash-chained log. Without `SPO_AUDIT_KEY`, `ReplayEngine.verify_integrity`
  skipped every such record. A forged step appended to, or inserted into, a
  genuine log therefore verified as intact, and the explainability report
  showed the forged final regime under "hash chain OK". Unhashed records are
  now accepted only before the first hashed one, which is the shape
  `AuditLogger` leaves when it appends to a legacy log. A fully legacy log
  still verifies as `(True, 0)`, meaning "nothing to verify".
- The explainability PDF writes its text in the font's encoding. The content
  stream held UTF-8 bytes for a standard Helvetica font, so every event line's
  em dash, and any non-ASCII text in reasons or regimes, rendered as several
  wrong glyphs. The font now declares WinAnsiEncoding and the text is encoded
  as cp1252. Arrows and comparison signs outside cp1252 become `->`, `>=`,
  `<=`; other characters become `?`.
- SHA-256 digest checks in the plugin registry, the federated and Byzantine
  policy manifests, the DP noise-service manifests and the audit-chain seal
  refuse strings that are not 64 hex digits. They used `int(value, 16)` or
  `bytes.fromhex`, which accept a sign, a `0x` prefix, underscores or spaces,
  so such a string passed as a digest. A revocation or approved-target entry
  written that way can never match a real digest, so it was accepted and had no
  effect.
- `SymbolicExtractor` in ring mode scores the circular step. The wrap from
  state N-1 to 0 was scored as a jump of N-1 (quality 0.33 for six states),
  while the omega written beside it treated the same transition as one step.
  Graph mode keeps the linear distance.
- `InformationalExtractor` gives the same phase state for a repeated event
  timestamp with and without the Rust kernel. The Python path drops zero
  inter-event intervals. The kernel received the raw train and returned
  omega 0 and quality 0, beside an amplitude computed from the de-duplicated
  intervals. The kernel now receives the de-duplicated train.
- `PhaseQualityScorer` gives the Rust kernel's answer on the Python path. The
  Python path is used without the kernel or with a non-default threshold. It
  compared NaN directly, so five NaN-quality states were reported as not
  collapsed, a fail-open collapse gate. `score` also returned NaN or a value
  outside [0, 1]. The Python path now counts a non-finite quality as
  collapsed, skips non-finite qualities and amplitudes when scoring, and
  clamps quality to [0, 1], as the kernel does.
- The nn forward integrators (`kuramoto_forward`, `kuramoto_forward_masked`,
  `winfree_forward`, `simplicial_forward`, `stuart_landau_forward`,
  `theta_neuron_forward`) refuse an unknown `method`. Every value other than
  `"rk4"` used to select explicit Euler, so `"RK4"` or an unsupported `"rk45"`
  silently changed the integrator. The multiverse docstring no longer lists
  `rk45`, which it already refused.
- The coupling inverse problem (`infer_coupling`, `hybrid_inverse`,
  `analytical_inverse`) validates its inputs. A shooting `window_size` longer
  than the trajectory left no window: every loss was NaN and the random
  starting coupling was returned as the inferred one. Fewer than three steps
  gave `analytical_inverse` no central difference, and it returned an all-zero
  coupling. `dt = 0` produced infinities. The trajectory must now be a finite
  `(T, N)` array; `dt` and `lr` finite and positive; regularisation weights
  and `grad_clip` finite and non-negative; epoch counts and the seed
  non-negative integers; and the window must fit at least once.
- `nn.training.trajectory_loss` refuses observed and predicted trajectories
  of different shape. It used to compare only the shorter prefix, so a model
  was fitted to part of the data without notice.
  `coupling_sparsity_loss` is now documented as what it computes,
  `(1 - target_density) * mean(|K|)` (an L1 shrinkage, not a density
  measure), and requires `target_density` in [0, 1]; above 1 the penalty was
  negative and rewarded larger couplings. `train` requires a non-negative
  integer `n_epochs`.
- `ppo_supervisor_loss` now validates its objective parameters. `clip_epsilon`
  must be finite and positive, and `value_weight` and `entropy_weight` finite
  and non-negative. A negative epsilon had inverted the ratio clip and trained
  silently, and a negative weight rewarded value error or penalised
  exploration. The entropy schedule was already validated as non-negative; its
  default weight was not.
- The neural supervisor's audit projection passed a NaN proposal (or a NaN
  previous action) through `jnp.clip` and reported it as projected and not
  rejected. A non-finite proposal or previous action is now rejected
  (`non_finite_proposal`, `non_finite_previous_action`) and projected to the
  zero action. An action with the wrong component count raises `ValueError`.
  `DifferentiableSupervisorConfig` validates its fields:
  - counts must be integers, with `n_layer_controls` 1 or 2 to match the
    scenario's two partitions;
  - action bounds must be finite and positive. A negative bound had inverted
    the clip and produced a control from a zero proposal, and a zero bound made
    the PPO log-probability 0/0;
  - loss weights must be finite and non-negative.
- Supervisor PPO checkpoints (schema version 2) record the SHA-256 of
  `state.eqx`, and loading refuses a payload that does not match. A crash
  between the two file replacements used to leave a new payload beside older
  metadata, which loaded silently with the wrong update count. Version 1
  checkpoints still load. Typed PRNG keys (`jax.random.key`) can now be saved
  and restored, and a missing `n_updates` raises `ValueError`.
- `supervisor_action_to_candidate` keeps base channel weights beyond the
  supervisor's layer deltas instead of dropping them. A NaN or infinite action
  now raises instead of becoming a NaN candidate.
- The detector meta-analysis read an honest-audit aggregate's
  `fraction_beats_chance` (the share of recordings that beat chance) as a
  yes/no verdict, so any non-zero share was reported as beating chance. The
  regenerated `docs/studies/detector_ranking_report.md` now shows
  `critical_slowing_down_baseline` (p = 0.147) as not beating chance; the
  verdict is p < 0.05 for every row, as the report's notes state. Committed
  rates, p-values and lead-time counts are validated (a number in [0, 1];
  integers with 0 ≤ observed ≤ transitions and at least one transition) instead
  of coerced, and only a literal `true` selects the multiscale detector name.
- The early-warning evaluation primitives refuse NaN and non-numeric scores.
  A NaN statistic reached no surrogate and got the smallest possible p-value
  from `surrogate_rank_pvalue`. NaN null scores never alarmed, so
  `audit_detector` reported a NaN threshold and a 0.0 false-alarm rate.
  Text was parsed as a score and `bool("False")` counted as an alarm.
  `ScorePair`, `calibrate_score_threshold`, `matched_false_alarm_rate`,
  `permutation_significance_from_alarms` and `benjamini_hochberg` now take
  only real numbers (infinities keep their order) or actual booleans. The
  permutation seed must be a non-negative integer (`None` drew fresh entropy
  that the recorded seed could not reproduce). Transfer-verdict gates must be
  booleans and domain and detector labels non-blank strings. `AuditRecord`
  checks its provenance fields itself. A `+inf` matched threshold is written as
  `"inf"`, so sealing it no longer fails.
- `tools/install_spo_kernel.py` (and `make bridge`) installs the kernel it
  built into the environment it was given. `maturin develop` installs into
  `VIRTUAL_ENV` or a `.venv` above the working directory, so `--python` for
  another environment was ignored. In a uv-created environment it installs
  through uv, which applied this repository's `exclude-dependencies` entry for
  `spo-kernel` and skipped the install while maturin reported success. The
  import check then passed on the previous build. The helper now sets
  `VIRTUAL_ENV`, runs maturin outside the checkout, and fails unless the
  extension the environment loads has the SHA-256 of the library cargo built.
- The `rust-msrv` CI job installs its toolchain explicitly. The toolchain action
  is pinned by commit, so without the input it installed stable and the job
  never checked the declared minimum.
- A compiled Mojo accelerator that the host's dynamic loader cannot link, such
  as a Mojo 0.26 build started under a Mojo 1.0 runtime (`undefined symbol:
  KGEN_CompilerRT_AsyncRT_ReleaseRuntime`), is now treated as an unavailable
  backend. Previously it was admitted because the file existed, and its exit
  status 127 surfaced as a `ValueError` that stopped `import
  scpn_phase_orchestrator` or a public call instead of falling back to the next
  backend. Admission runs each compiled Mojo executable once with empty input
  and caches the verdict per build; on a loaded workstation one launch took
  0.06–0.23 s.
- A broken Julia set-up no longer stops the package from importing.
  `juliacall` reports an unusable installation (for example
  `PYTHON_JULIACALL_EXE` pointing at a missing executable) with `ValueError` or
  a bare `Exception`, which the backend resolvers did not treat as "backend
  unavailable", so importing `monitor.transfer_entropy`, `coupling.spectral`,
  `upde.order_params` and every other module with a Julia backend failed. The
  Julia runtime probes now report such failures as `ImportError`; with the fix
  all 757 modules import under that configuration and the Julia backend is
  simply left out.
- `discovered_dynamics_from_block()` rejects an `equations` field that is not a
  list or tuple of strings; a bare string was split into one "equation" per
  character. `coupling_edges` must be a list or tuple of mappings.
- Phase-SINDy confidence no longer calls a failed fit a discovery. An R² of
  NaN fails every comparison, so it passed the R² gate and the fit was
  classified `discovered` (tier `partial`); so did +inf and impossible values
  above 1, and a policy with a NaN threshold let every fit through. Invalid R²
  is now a reason for `insufficient_evidence`; `SindyConfidencePolicy` requires
  a finite `min_r_squared` ≤ 1 and a positive `min_samples_per_parameter`; fit
  counts must be non-negative integers with `active_terms` ≤ `total_terms`;
  the block adapter and `SindyOptions` no longer parse text as numbers.
- `seal_grid_early_warning_advisory()` no longer seals an advisory for an alarm
  the stream monitor could not have raised: a growth rate below its threshold,
  a bus index that does not fit the aggregation (`mean` reports the whole
  network as `-1`, `focal` a bus index), or an alarm time other than
  `warning_sample / sampling_rate_hz`. The verdict is always "advisory raised",
  so such a record claimed an alarm that did not happen.
- `seal_early_warning()` no longer seals an indicator marked breached whose own
  robust z-score does not cross its gate in the alarm direction, nor a
  negative `z_threshold` or a non-boolean `breached` flag. An indicator may
  still be unbreached while crossing the z gate, because detectors add further
  gates.
- PRC-029-1 ride-through screening no longer applies the voltage tables while
  frequency is outside 57.0-61.8 Hz. Attachment 1, note 6 of the standard makes
  Tables 1 and 2 applicable only inside the frequency must ride-through zone;
  a voltage sag during a frequency excursion used to be reported as a voltage
  duration finding as well. The frequency finding still records the excursion,
  so the review verdict is unchanged.
- `build_twin_confidence_evidence()` no longer attests a score record as sent.
  It checked only that `score_hash` was non-empty, so a critical tick edited
  to read `"healthy"` was attested as healthy. The hash must now equal the
  SHA-256 the scorer computes over the rest of the record, and `status` must be
  `healthy`, `warning` or `critical`. The hash detects edits, not forgery.
- `to_nir_graph()` rejects two populations with the same name, which produced
  two graph nodes with one id, and a zero membrane time constant or firing
  threshold, which leave the LIF undefined; a zero refractory period is still
  valid. NumPy integers are accepted as numeric fields instead of being
  rejected as "not a real number".
- `check_openqasm3()` now reports syntax it used to absorb: a final statement
  without its `;`, a `}` with no open block, and a block left open at the end
  of the program were all reported conformant (the stray `}` only as an
  unchecked statement). A version header declaring anything other than
  OpenQASM 3 (for example `OPENQASM 9.0` or `2.0`) is now an issue. The
  quantum-control bridge reports this verdict as `qasm_parse_ok`. The
  docstring now states that requiring the header is this checker's policy;
  the OpenQASM 3 specification makes it optional.
- `C37118SessionClient` no longer waits forever for a peer that never sends
  the frame it asked for. It skipped frames of other types without limit, so a
  peer streaming only DATA frames held `request_configuration()` indefinitely;
  after `max_skipped_frames` (default 1000) other frames it now raises
  `UnsupportedFrameError`. A CONFIG-2 frame for a different IDCODE than the
  requested stream is rejected, and a boolean `id_code` is no longer read as 1.
- The IEEE C37.118 decoder now requires a frame to match its configuration
  byte for byte. A DATA frame carrying two phasors decoded against a
  one-phasor CONFIG-2 used to read the second phasor's real part as the
  frequency (67.5 Hz) and ignore the rest; trailing bytes after a CONFIG-2 or
  DATA frame were ignored; a DATA frame whose IDCODE differs from the
  configuration's was decoded with that configuration. All three raise
  `UnsupportedFrameError`. NaN, which PMUs send in floating-point fields when
  they have no value, is still decoded, but `data_frames_to_frequency_series()`
  and `C37118PhaseBridge.extract_phases()` now refuse a non-finite frequency or
  phasor instead of passing it on as a measurement.
- `winding_numbers()` rejects a one-dimensional or scalar history instead of
  returning an empty array; a single oscillator's two full turns gave `[]`.
  `datetime64` / `timedelta64` histories are rejected. The winding reference
  page no longer lists time-reversal antisymmetry as an invariant: the `floor`
  counts a net drift of `-0.01` rad as `-1` and `+0.01` rad as `0`.
- `TwinConformalGate` no longer opens under persistent drift. Adaptive
  conformal inference lowers the miscoverage after each flagged tick; at zero,
  or with fewer calibration scores than the level needs, the band became
  infinite and admitted every tick. A twin at composite z = 50 against a
  200-sample nominal calibration was admitted from the sixth tick onward, and a
  three-sample calibration admitted a score of 10⁶. The band now stops at the
  largest nominal calibration score, so such ticks are always flagged; in the
  simulation runtime a flagged tick suppresses that step's policy actions.
- Digital-twin confidence no longer scores a NaN divergence or a NaN baseline
  as a healthy twin. The one-sided z-score uses `max(0, ·)`, which maps NaN to
  zero, so `TwinDivergence(nan, nan, …)` scored confidence 1.0 "healthy", and
  a baseline with NaN statistics scored a fully diverged twin (JS 0.6, W1 0.9)
  as 1.0 "healthy". `TwinDivergence` and `TwinConfidenceBaseline` now reject
  non-finite and out-of-range values, a negative deviation and a zero sample
  count; `TwinConfidenceCalibrator.observe()` accepts only `TwinDivergence`
  records; `datetime64` / `timedelta64` phase arrays are rejected.
- `phase_transfer_entropy()` now raises `ValueError` when source and target
  differ in length, as its documentation always required; it used to cut both
  to the shorter length silently. Both transfer-entropy entry points reject
  `datetime64` and `timedelta64` arrays, which they had read as numbers in
  their own unit. The `transfer_entropy_matrix` docstring gave the shape as
  `(T, N)`; it is `(N, T)`, one row per oscillator.
- `synchronisation_warning()` no longer coerces non-numeric phases. Text such
  as `"1"`, booleans inside object arrays and `timedelta64` values were
  converted to floats and analysed as radians; they now raise `ValueError`.
- `export_stl_specs_prism()` reads the STL monitor's own predicate grammar
  instead of a separate copy, so every formula the builtin monitor evaluates
  also exports; thresholds such as `.5` or `5e-1` were refused, and one that
  overflows to infinity is a `PolicyError`. STL automaton guards and
  controller rationales write thresholds in full rather than to six digits,
  so a guard reads `R >= 0.30000001`, not `R >= 0.3`.
- `PhaseFieldSpecification` formulas now carry the stored threshold exactly.
  Thresholds were written with 16 significant digits, so the catalogue's
  `phase_lag_bound` read `phase_lag <= 1.570796326794897`, above π/2, and
  `0.1 + 0.2` became `0.3`. Thresholds are written as the shortest decimal that
  reads back as the same float. An integer threshold no longer fails on
  Python 3.11, which has no `int.is_integer`. Boolean and non-numeric
  thresholds now raise `ValueError` instead of being read as 1.0 or raising
  `TypeError`. A signal name must be an identifier, so the formula stays on
  the builtin backend.
- `synthesise_stl_controller_candidates()` and
  `synthesise_stl_closed_loop_plan()` now require the automaton to have been
  synthesised from the trace they receive, and raise `ValueError` otherwise.
  They used the automaton's `satisfied` flag to decide whether control was
  needed, so an automaton built from a satisfying trace made a violating trace
  report "satisfied, no control needed" with no candidates.
- `ActuationMapper.validate_action()` now rejects, and `map_actions()` drops,
  an action whose `ttl_s` is not a finite, non-negative real. A NaN or infinite
  TTL used to pass into the mapped command; through an STL projection template
  it reached the runtime actuation gate as an accepted command with
  `ttl_s=nan`. `STLActionProjectionTemplate` now requires every numeric field
  to be a finite real (booleans excluded) and `value_bounds` to be a pair,
  instead of failing later in the projector with a `TypeError` or accepting
  `step=True`. The actuation reference no longer lists an infinite TTL as a
  permanent override, and it now says the mapper does not expire commands: the
  simulation runtime expires `zeta` actions only.
- STL monitors no longer report a strict predicate as satisfied at its
  boundary. `always (R > 0.3)` over `R = [0.3, 0.5]` has robustness 0 and was
  reported `satisfied=True`; the builtin monitor, the monitoring automaton and
  the controller synthesis now decide satisfaction with each predicate's own
  operator, so it is not satisfied and a controller candidate is produced.
  Results from the `rtamt` backend are satisfied only at strictly positive
  robustness. Thresholds written as `.5`, `5.` or `5e-1` now use the builtin
  backend instead of reaching `rtamt`, which raised `UnboundLocalError` on
  some of them; a threshold that overflows to infinity is rejected. `rtamt`
  parse and evaluation failures (syntax errors, a signal missing from the
  trace, unknown functions) are raised as `ValueError` instead of `rtamt`'s own
  exception types, `KeyError` or `UnboundLocalError`.
- `import scpn_phase_orchestrator.supervisor`, `from
  scpn_phase_orchestrator.monitor.stl import STLMonitor` and 58 other modules
  failed with a circular `ImportError` when imported first in a fresh
  interpreter (present in 1.4.3). `scpn_phase_orchestrator.binding` imported its
  topos obligation examples eagerly; those examples use supervisor policy rules,
  and the supervisor and monitor packages import binding types. The three topos
  names are now loaded on first access and stay exported from
  `scpn_phase_orchestrator.binding`. A new test imports every package first in
  its own interpreter.
- `ultradian_phase` no longer accepts time axes that are not plain seconds.
  Numeric text such as `"30"` was parsed as a number, a boolean inside an
  object array was read as one second, and a `timedelta64[ms]` array was read
  in milliseconds as if they were seconds, so one minute counted as 60 000
  seconds and gave a phase of 0.111 instead of 0.011. These inputs now raise `ValueError`, as do non-string or unhashable
  stage labels, which previously raised a bare `TypeError`.
  `classify_sleep_stage` now accepts a NumPy boolean `functional_desync`, such
  as the result of an array comparison, which it had rejected.

### Changed

- The Python floor is now 3.11.5 (`requires-python = ">=3.11.5,<3.14"`).
  Every patched release of the transitive `soupsieve` (3.0.2 and later)
  requires Python 3.11.5, so an older 3.11 interpreter could only resolve the
  vulnerable 2.10. `spo doctor` compares the micro version too and reports the
  window as `>=3.11.5,<3.14`. `uv.lock` no longer carries the separate
  pre-3.11.5 resolution.

- `PrometheusEvidenceSource` is a `typing.Protocol`. Any object with a
  `to_audit_record()` method, such as `DigitalTwinOperatorEvidence`, now
  type-checks as evidence for the Prometheus exporters, matching what they
  already accepted at runtime. The protocol itself cannot be instantiated. A
  subclass that leaves `to_audit_record()` unimplemented is rejected by
  mypy, and at runtime the exporter refuses its result.
- `winding_numbers` and `winding_vector` take `backend=`, and the new
  `winding_backend(backend)` names the owner; a named owner that is absent
  or whose call fails raises `RuntimeError` instead of falling back, and an
  unknown name raises `ValueError`. The substitute (a fake
  dispatcher) is replaced by the real Rust, Mojo, Julia, Go and Python
  owners, checked against a plain-loop `math.remainder`/`math.fsum` oracle
  with profiled owner calls and child-process profiles.
- `upde_run` and `upde_run_omega_schedule` (in `upde._run` and the
  `upde.engine` facade) take `backend=`, and the new
  `upde_run_backend(slot, backend)` names the owner of the `"step"` or
  `"schedule"` slot. A named owner that is absent, has no kernel for the
  slot (WebGPU has no schedule kernel) or fails for want of a symbol raises
  `RuntimeError`; an unknown name raises `ValueError`; `"auto"` keeps the
  fallback chain. The substitutes (fake dispatchers, loaders,
  `spo_kernel` steppers and Go probes) are replaced by the real Rust,
  Mojo, Julia, Go and Python owners. They are checked against plain-loop
  Euler, RK4 and Dormand–Prince 5(4) oracles, profiled owner calls, real
  loader-cache counts, and child-process resolver profiles with owners
  genuinely absent.
- The UPDE Julia runtime probe test no longer injects a fake `juliacall`
  module. It calls `require_juliacall_main()` on the real installation: with
  `juliacall` present the result is the imported module itself and its
  `Main` evaluates `sum(1:10)`; without it the probe raises `ImportError`.
- `phase_transfer_entropy` and `transfer_entropy_matrix` take `backend=`,
  and the new `transfer_entropy_backend(slot, backend)` names the owner; a
  named owner that is absent, lacks the kernel or fails raises
  `RuntimeError`. The Mojo tolerance now follows the resolved owner instead
  of `ACTIVE_BACKEND`. The substitutes (a fake dispatcher, a
  fake `spo_kernel`, fake kernels under a forced backend) are replaced by
  every installed owner and the compiled Rust loader against an independent
  `bisect`/`Counter` oracle (`tests/transfer_entropy_oracle.py`). A
  resolution test left its stand-in Rust kernels in the module cache for
  later tests; it now isolates the cache.
- `te_adapt_coupling` takes `backend=`, and the new `te_adapt_backend()`
  names the owner of the coupling update; naming Rust without its kernel
  raises `RuntimeError`. The substitutes (a forced Rust
  flag with a fake kernel, a fake transfer-entropy matrix) are replaced by
  both owners applying the update law to the real transfer-entropy matrix
  of a driven four-oscillator history.
- The swarmalator loader tests no longer install fake
  `spo_kernel`, `juliacall` or backend modules. They run one step of the
  real Rust, Mojo, Julia and Go kernels in 2-D and 3-D against a plain-loop
  O'Keeffe–Hong–Strogatz oracle.
- `SplittingEngine` takes `backend=`, and the new `splitting_backend()`
  names the owner; a named owner that is absent or fails raises
  `RuntimeError`, and a named native owner refuses a negative `dt`. The substitutes (fake dispatchers, loaders, modules and probe
  timings) are replaced by the real owners and loaders checked against a
  plain-loop Strang oracle (drift, RK4 coupling, drift), real loader-cache
  counts and the real resolver.
- The spectral loader, cache and fast-path tests no longer
  force the active backend or use fake loaders, modules or a fake Rust
  bundle. They run the real Mojo, Julia and Go primitives and the compiled
  Rust bundle on a weighted path graph, whose Laplacian spectrum
  `2w(1 − cos(πk/n))` and Fiedler vector `cos(π(j + ½)/n)` are known in
  closed form; real loader runs are counted with `cProfile`, and with Rust
  active each derived metric is shown to call its compiled fast path once.
- The spatial-modulator loader and adapter tests no longer
  patch preflights, install a fake `spo_kernel` or feed fake Go, Julia and
  Mojo runtimes. They run the real Rust, Mojo, Julia and Go kernels and
  direct adapters on every decay form against a plain-loop oracle built on
  `math.dist`; the now unused fake runtimes are removed.
- The simplicial loader tests and the Go loader test no
  longer install fake `spo_kernel`, `juliacall` or backend modules. They run
  the real Rust, Mojo, Julia and Go kernels, with and without phase lags,
  against an oracle that writes the 3-body term as the double sum
  `(σ₂/N²) Σⱼₖ sin(θⱼ + θₖ − 2θᵢ)` instead of the module's `2·Sᵢ·Cᵢ` identity.
- `OttAntonsenReduction` takes `backend=`, and the new `reduction_backend()`
  names the owner of the integration; a named owner that is absent raises
  `RuntimeError`. The substitutes (forced scalar flags, fake
  kernels, fake loader modules and a module reload that left Rust disabled
  for later tests) are replaced by the real loaders and helpers checked
  against the analytic OA solution `z(t) = R(t)·exp(i(ψ₀ − ω₀ t))` with the
  logistic amplitude, and by the analytic steady state.
- `recurrence_matrix` and `cross_recurrence_matrix` take `backend=`, and
  the new `recurrence_backend(slot, backend)` names the owner; a named owner
  that is absent, lacks the kernel or fails raises `RuntimeError`. The substitutes (a fake dispatcher and a fake `spo_kernel`)
  are replaced by every installed owner and the compiled Rust loader,
  checked against plain-loop Euclidean and S¹-chord distance oracles.
- The coupling-reduction test no longer forces the Rust flag and
  installs a fake kernel. It profiles the real `reduce_coupling` call, which
  reaches the compiled `reduce_coupling_rust` exactly when `spo_kernel` is
  installed, and checks the restored square matrix element by element.
- `poincare_section`, `return_times` and `phase_poincare` take `backend=`,
  and the new `poincare_backend(slot, backend)` names the owner; a named
  owner that is absent, lacks the kernel or fails raises `RuntimeError`.
  The substitutes (a fake dispatcher and a fake `spo_kernel`)
  are replaced by every installed owner on a helix and a wrapping phase
  history against plain-loop crossing oracles, and by the compiled Rust
  loader's padded outputs on hand-computed crossings.
- The PID Rust loader test no longer installs a fake `spo_kernel`.
  It runs the compiled kernel on a seeded phase history at 4 and 8 bins and
  checks redundancy and synergy against an independent Williams & Beer
  oracle built from `cmath` phases and `collections.Counter` frequencies.
- The direct order-parameter adapter test no longer injects
  outputs into fake Go, Julia and Mojo runtimes. It runs the real adapters
  on phases whose mean phasor lies below the real axis and checks R, PLV,
  layer coherence and a mean phase canonicalised into [0, 2π) against
  `cmath` oracles.
- `compute_order_parameter`, `compute_plv` and `compute_layer_coherence`
  take `backend=`, and the new `order_params_backend(slot, backend)` names
  the owner; a named owner that is absent or lacks the kernel raises
  `RuntimeError`. The substitute (fake kernels under a forced Rust
  flag) is replaced by every installed owner on strided input against
  `cmath` oracles. The fall-through test keeps its stand-in owner,
  now documented as the justified negative contract: no shipped owner lacks
  a kernel.
- The order-parameter loader, probe, cache and resolver tests
  no longer use fake `spo_kernel` symbols, a fake Python kernel, fake
  loaders or a patched resolver. They run the compiled Rust kernels against
  `cmath` oracles for R, ψ, PLV and layer coherence, profile the Python probe
  (one call, finite time), count real loader runs on a cold cache, and check
  that resolution lists exactly the working real loaders before Python.
- `ordinal_pattern_sequence` and `transition_entropy` take `backend=`, and
  the new `opt_entropy_backend(slot, backend)` names the owner; a named
  owner that is absent, lacks the kernel or fails raises `RuntimeError`.
  The substitute (a fake dispatcher) is replaced by calls into every
  installed owner, with tie-heavy series, against an independent oracle
  that indexes each window's rank permutation in the lexicographic list of
  permutations and counts transition pairs with `collections.Counter`.
- `phase_distance_matrix` and `compute_npe` take `backend=`, and the new
  `npe_backend(slot, backend)` names the owner; a named owner that is
  absent, lacks the kernel or fails raises `RuntimeError`. The substitutes (a fake dispatcher) are replaced by calls into every
  installed owner, checked against a plain circular-distance oracle and an
  independent Prim-MST persistent-entropy oracle at three filtration radii.
  The documented way to force an owner is now `backend=` instead of
  reassigning `ACTIVE_BACKEND`.
- The chimera and AttnRes Julia loaders probe the `juliacall` runtime
  before using their cached side-file module, as every other Julia loader
  does. A partial `juliacall` (no `Main`) was accepted once the side file had
  been loaded, so the partial-runtime contract failed on hosts with Julia
  installed. The runtime-probe test no longer installs a stub: it
  checks that the probes return the live `juliacall` module, whose `Main`
  evaluates Julia, or raise `ImportError` without it.
- The regime-classifier test no longer installs a fake
  `spo_kernel`; it profiles the real call, which reaches the compiled
  `detect_regimes_rust` exactly when `spo_kernel` is installed, and checks
  the threshold law including values just inside each threshold. The
  loader-cache test no longer feeds a fake loader; two public calls
  per installed owner on a cold cache run the real loader exactly once.
- `market_order_parameter` and `market_plv` take `backend=`, and the new
  `market_backend()` names the owner; a named owner that is absent raises
  `RuntimeError`. The substitutes (fake loaders, a fake
  `spo_kernel` and fake backend modules) are replaced: resolution is checked
  against the real loaders, and each installed owner's order-parameter and
  rolling-PLV kernels against plain-loop `cmath` oracles (1e-12, Mojo
  1e-9), through both the loaders and the public functions.
- `lyapunov_spectrum` takes `backend=`, and the new `lyapunov_backend()`
  names the owner. A named owner that is absent or fails raises
  `RuntimeError`; `auto` keeps its NumPy fallback. The Rust flat-matrix
  convention now follows the resolved owner instead of `ACTIVE_BACKEND`,
  and the three nearly identical dispatch branches are one. The substitutes (a fake dispatcher and fake Julia/Go kernels) are replaced by
  the real owners and loaders, checked against the analytic spectrum of a
  synchronised all-to-all network, `[0, log R(−N·k·dt)/dt, …]`.
- `compute_itpc` and `itpc_persistence` take `backend=`, and the new
  `itpc_backend(slot, backend)` names the owner. A named owner that is
  absent, lacks the kernel or fails raises `RuntimeError`; `auto` keeps its
  NumPy fallback. The calling convention now follows the owner that was
  resolved, not `ACTIVE_BACKEND`. The dispatch substitutes,
  which forced `ACTIVE_BACKEND` and installed fake kernels, are replaced by
  calls into every installed owner on Fortran-order trials and repeated or
  out-of-range pause indices, against a plain-loop `cmath` oracle, plus
  stand-in refusal contracts. The four tests are renamed to say what they
  check.
- The ITPC loader tests no longer install a fake
  `spo_kernel` or patch the Mojo, Julia and Go preflights. They call the
  real loaders and check each returned ITPC and persistence kernel against
  a plain-loop `cmath` oracle (1e-12, Mojo 1e-9).
- The inertial (swing-equation) loader tests no longer
  install fake `spo_kernel`, `juliacall` or backend modules. They call the
  real Rust, Mojo, Julia and Go loaders and compare one step of each
  returned kernel with a plain-loop RK4 oracle within 1e-12.
- The torus-integrator loader tests no longer install fake
  `spo_kernel`, `juliacall` or backend modules. They call the real Rust,
  Mojo, Julia and Go loaders and check each returned kernel, with and
  without phase lags, against a plain-loop `cmath` phasor oracle within
  1e-10 (wrapped angular distance).
- The SSGF free-energy helpers (`add_langevin_noise`, `boltzmann_weight`,
  `effective_temperature`) take `backend=`, and `free_energy_backend()`
  names the owner. Naming Rust without its kernels raises `RuntimeError`;
  Rust with a caller `rng` is a `ValueError`. The substitutes,
  which swapped in fake Rust functions, now call the compiled kernels:
  Langevin noise is checked for shape, variance and fresh seeding, the
  Boltzmann weight against `math.exp` with the clamp and T = 0 law, and the
  effective temperature on a 2-D history against `statistics`.
  `tests/test_free_energy_real_runtime.py` runs both owners and the
  Python-only and Rust-only child profiles.
- The direct-accelerator Julia runtime probe test no longer injects a fake
  `juliacall` module. It calls `require_julia_main()` on the real installation: with `juliacall`
  present the result is the runtime's own `Main` and evaluates
  `sum(1:10)`; without it the probe raises `ImportError`.
- `EVSMonitor(backend=)`, `EVSMonitor._frequency_specificity(..., backend=)`
  and the new `frequency_specificity_backend()` name the owner of the EVS
  specificity ratio. Naming Rust without the compiled kernel raises
  `RuntimeError`. The substitutes, which installed a fake
  `spo_kernel` and a fake kernel function, now check the real import and
  call the compiled kernel on non-contiguous trials against a plain-loop
  ITPC oracle. The old test reloaded the module with Rust disabled
  and left it so for later tests; two tests that patch the NumPy reference
  depended on that and now ask for `backend="python"`.
  `tests/test_evs_real_runtime.py` covers both owners and Python-only and
  Rust-only child profiles.
- `extract_envelope` and `envelope_modulation_depth` take `backend=`, and
  the new `envelope_backend(slot, backend)` names the owner. A named owner
  that is absent, lacks the operation or fails raises `RuntimeError`; `auto`
  is unchanged. The substitute, which installed a fake `spo_kernel`
  module, now runs the compiled Rust loader on 2-D and strided input against
  a plain-loop oracle. `tests/test_envelope_real_runtime.py` calls all five
  owners by name, with Python-only and Rust-only child profiles. The
  forced-Python modulation test uses `backend="python"` instead of patching
  the dispatcher.
- `entropy_production_rate` takes `backend=`, and the new
  `entropy_production_backend()` names the owner a call would use. `auto`
  keeps the fastest-first chain and its NumPy fallback. A named owner must
  run the computation: if it is absent or fails, the call raises
  `RuntimeError` instead of silently using another owner. The substitute test, which replaced the dispatcher with a fake kernel, is
  replaced by `tests/test_entropy_prod_real_runtime.py`: every owner is
  called by name and checked against an independent plain-loop oracle
  within 1e-12, and child-process Python-only and Rust-only profiles show
  absent owners refusing.
- The kernel-absent and defective-kernel branch profiles move into their own
  CI category, `branch-profiles`, which starts with the run. They download
  nothing from other categories, yet they used to wait for every standard
  lane to finish. Coverage assurance now waits for them, and the profile
  guard and the coverage floors are unchanged. In the last complete run
  (41036389305) this chain took 56 minutes; `branch-absent` (13 minutes) no
  longer sits on it.
- The native branch profile's public-contract selection runs in four shards
  instead of one 23-minute step. One job builds the release kernel and the
  package wheel once. The shards install those exact wheels (checked by
  SHA-256), and each one schedules from the same timing snapshot.
  `branch-coverage` then refuses the run unless the shard selections cover
  every discovered module exactly once, combines their branch data and runs
  the rest of the profile unchanged. `tools/pytest_shards.py` balances the
  modules by measured duration (round-robin on a cold run), and
  `tools/pytest_timing_plugin.py` records the durations for the next run.
  Timings decide only where a module runs, never whether it runs. On the
  JUnit times of run 41036389305, four shards take 4.4 minutes each with
  measured timings and at most 5.7 minutes cold.

- The minimum `protobuf` is now 7.35.1 and the `full` extra's `grpcio` and
  `grpcio-tools` minimum is 1.84.0. The committed gRPC stubs are regenerated
  with grpcio-tools 1.84.0 and check both versions at import, so the earlier
  floors (`protobuf>=6.33.5`, `grpcio>=1.60`) no longer described a working
  install.
- The Rust workspace MSRV is 1.89.0. The `nalgebra` 0.35 dependency already
  required Rust 1.89, so the declared 1.83.0 could not build the kernel.
- The hash-pinned dependency locks and `uv.lock` are regenerated to the newest
  versions the declared ranges allow, and the upper bounds on `websockets`,
  `pymdown-extensions`, `pygments` and `twine` admit their current releases.
  Python 3.11 keeps numpy 2.4, SciPy 1.17 and JAX 0.10, the last releases that
  support it.

### Security

- The release container builds and scans clean again. Its base image
  `python:3.13-slim` moves to the current digest; the rustup 1.29.1 installer
  is fetched from its versioned archive path, because the unversioned path now
  serves rustup 1.29.3 and failed the pinned checksum; and the production stage
  removes pip, whose vendored msgpack, urllib3 and setuptools carry fixed HIGH
  advisories that the release scan reported. Trivy and Grype pass on a local
  build with the release workflow's thresholds.
- The Studio lock audit failed from 2026-11-24: its one exception, picomatch
  GHSA-fc5q-39xc-vjpf (granted 2026-11-17), expired that day, and the gate
  fails on an expired exception even when the lock is clean. The advisory was
  withdrawn on 2026-11-18, and `pnpm audit` (pnpm 11.25.0) reports no advisory
  for `studio-web/pnpm-lock.yaml`. The exceptions file is now empty, so any new
  advisory fails the audit until the owner grants a new exception.
- The Studio frontend lock audit runs through `tools/pnpm_audit_gate.py`.
  It fails on every advisory except one covered by an owner-granted exception
  in `.github/npm-audit-exceptions.json`: at most seven days, for one advisory
  in one package installed as a development dependency only. The one exception,
  granted 2026-11-17 and expiring 2026-11-24, is picomatch GHSA-fc5q-39xc-vjpf
  (ReDoS; every release through 4.0.7 is affected and none is patched), which
  `studio-web` reaches only through vite and vitest.
- `soupsieve` 4.0 (GHSA-mmhr-3c5m-f64f, GHSA-6655-6qjp-jx7x,
  GHSA-7g44-g9rc-x53w) and `tornado` 6.6.1 (GHSA-5cjw-f85j-cv6r) in the five
  development locks and in `uv.lock`. Both are development and notebook
  dependencies; the runtime and server locks do not contain them.
- Python 3.10 is no longer supported anywhere in the project; the floor is
  3.11. The main package already required `>=3.11`. The `spo-kernel` Rust
  extension now builds with `pyo3/abi3-py311` (one `cp311-abi3` wheel per
  platform) and requires Python `>=3.11`. The native test fixture follows.
  `tools/capability_manifest.py` drops its `tomli` fallback and uses the
  standard-library `tomllib`.
- The Studio web panel shares `react` and `react-dom` 19.3.1 as singletons,
  the version the SCPN Studio Hub now pins. `@types/react` and
  `@types/react-dom` stay at 19.3.0, the newest published.

- The whole dependency chain was aligned before a push. Open advisories
  covered pillow (fixed in 13.0.0), virtualenv, aiohttp, setuptools,
  nbconvert, filelock, gitpython, opentelemetry-api, and in `studio-web`
  vite, `@vitest/mocker` and undici.
  - Every generated lock was re-resolved to the newest compatible releases.
    The two derived connectome locks follow `dev-lock.txt` and `uv.lock`.
    The HCP closure gains `tzdata`, which python-dateutil 3.0.0 requires.
  - The filelock bound is raised to `>=4.2.1,<5.0`: juliapkg 0.1.28 admits
    filelock 4, so the old `<4` hold no longer applies.
  - ruff moves to 0.17.3, and maturin, mkdocs-material, mkdocstrings and
    pymdown-extensions to their newest releases. Both Cargo locks are updated
    (proptest 1.12 brings rand 0.10, dev-only), and the MSRV 1.89 check passes.
  - `studio-web` moves to Node 22.23.4, pnpm 12.16.1, vite 8.3.5 and
    vitest 5.0.5. The undici override floors are raised to 7.30.1 and 8.12.2,
    and postcss to 8.5.32.
  - Action pins move to the newest release of each major.
  - Held: pytest stays below 9.2. pytest-benchmark 5.3.0 (its newest
    release) fails at setup under pytest 9.2 with "'Function' object has no
    attribute '_nodeid'".
  - The gRPC stubs are regenerated with grpcio-tools 1.85.0, and the grpcio
    and grpcio-tools floors move to 1.85.0 to match the stub's version check.
  - The Phase-SINDy native coverage fixture is re-measured under the new
    Cargo lock. The source is unchanged, and so are every branch location and
    the hit or miss outcome of every branch and segment. Only the execution
    counts and the lock digest change.
  - Held: mojo stays at 0.26.2.0, because Mojo 1.0 removes the `fn` syntax that
    the Mojo accelerators use; that migration is its own unit.
  - pytest-asyncio 1.4.1 warns when the fixture loop scope is unset, so it is
    set to `function`, the scope every async fixture here already uses.
  - pip-audit on every lock, `pnpm audit` and `cargo audit` report no known
    vulnerabilities.

- `studio-web` locked `source-map-js` 1.2.1, which GHSA-68fv-2mgg-jv7q
  covers (event-loop denial of service through indexed source-map section
  offsets; fixed in 1.2.2). The lock now holds 1.2.2. Every consumer's
  declared range admits it, so no override is added.

- CI now audits the Studio frontend lock on every run. The new
  `studio-web-audit` job runs `pnpm audit` against `studio-web/pnpm-lock.yaml`
  with no severity threshold and no ignore flags, so a known advisory in any
  locked package fails CI at the head that contains it. Until now only the
  Python locks were audited, and a vulnerable frontend package was visible
  only as a repository alert.

- The image build installed the project with `pip install .`, which the
  supply-chain scan reports as an unpinned install. The builder stage now
  builds the project wheel with the hash-pinned build tools and installs
  local wheels only.

- `studio-web` resolved every `undici` consumer to one exact `7.29.0` pin,
  below the patched `7.29.1` (GHSA-w293-vg96-wgc3 and five further
  advisories), and the pin blocked the automated update. The overrides are
  now ranges scoped to each consumer's declared major: `jsdom` resolves
  `8.11.2` and `@module-federation/dts-plugin` resolves `7.30.0`.

### Repository hygiene

- Native dense-stepper constructor documentation checks follow their owning
  module. The Linux Rust CI lane installs locked Python runtime dependencies before
  exercising the embedded NumPy borrow-refusal contract.
- ANULUM and Fortis Studio logos carry the separate
  `LicenseRef-ANULUM-Brand` terms rather than the software AGPL licence.
  REUSE metadata preserves the concepts (1996–2026) and code (2020–2026)
  copyright years.
- The branch profile tool admits a measured file that lies under the checkout
  source the installed package was built from, not only one under the
  installed package. Child interpreters that the kernel and container tests
  start on the checkout source write into the same profile, and the record
  step refused it for their file names. The receipt records the checkout
  source root; its schema version is 2.
- The line coverage guard takes the admitted profile aggregate
  (`--admitted-profile-xml`) and credits the lines it executed before the
  floors apply, so guards that run only with an absent or defective kernel
  count. The credit is refused unless both reports describe the same
  statements of each file. `coverage-guard` runs after
  `branch-profile-guard`.
- The kernel-absent profile lane runs the same test selection as the native
  lane; it ran nine files, so the Python fallback of most modules was
  measured in no profile. The four profile jobs and the guard job name one
  exact Python release, because the aggregate refuses profiles recorded
  under different interpreters.
- Coverage is saved when the foreground server ends by the stop signal.
  Tests added for the websocket stream, the refusal of a required kernel in
  a Python-only install, the refusal to build the application without the
  web framework, the dispatcher's exhausted candidate list and waiting
  reader, the JAX engine's conversion and JAX-absent refusals, and the delay
  output validator's success path.
- The branch floor of `upde/jax_engine.py` is 96.87 % (31 of 32) instead of
  100 %. The remaining branch refuses a JAX result outside [0, 2π), which a
  working JAX does not return; the guard stays in the code and the
  thresholds file carries the dated note.

## [1.4.3] - 2026-09-05

### Fixed

- Generate identical capability inventory ordering from Git checkouts and
  exported source trees.
- Abstaining regime assessments preserve the source handoff's exact registry
  release when computing its digest. Historical MIF and FUSION handoffs remain
  readable without rewriting their bytes; new assessments retain the current
  assessment registries and review-only authority.

## [1.4.2] - 2026-09-04

### Added

- A fourth sealed L3 request now binds only `pulsed_electron_beam_icf` to the
  exact SCPN-ICF-BEAM-CORE review. The shared ion/electron design-plan custody
  yields distinct request identities and transfers no physical sample, phase,
  validity, CONTROL admission, execution, or actuation authority.
- A fifth sealed L3 request now binds only
  `laser_icf_fast_or_shock_ignition` to the exact SCPN-ICF-LASER-CORE review.
  Shared laser-plan custody produces a request identity distinct from direct
  drive and transfers no physical evidence, phase, validity, CONTROL
  admission, execution, or actuation authority.

### Fixed

- Public generic and MIF semantic-handoff byte decoders now resolve an omitted
  reactor registry only from the exact allowlisted version-and-digest pair in
  the sealed payload. Historical 1.0.0 bytes remain readable alongside current
  1.1.0 bytes without consumer-side JSON parsing, while explicit mismatches and
  unknown releases still fail closed.

## [1.4.1] - 2026-09-04

### Fixed

- Refresh the fail-closed `rustup-init` checksum to the official `1.29.1`
  release digest so the release container can be built, scanned, attested,
  signed, and published after the upstream installer changed. Python and Rust
  reactor-semantics APIs are unchanged from `1.4.0`.

## [1.4.0] - 2026-09-04

### Added

- A third sealed L3 request now binds only `projectile_or_impact_icf` to exact
  SCPN-ICF-IMPACT-CORE fixture and reproducible wheel custody. Impact timing,
  derived asymmetry, noncyclic trajectory/outcome, and numerical model phase
  remain distinct, while every other ICF configuration inherits no evidence or
  authority.
- A host-independent materialisation CLI now reconstructs sealed device
  physical-evidence requests from exact local producer fixtures without
  importing producer code. The second L3 instance binds only `ion_beam_icf`
  from SCPN-ICF-BEAM-CORE and proves that its shared plan transfers no evidence
  or authority to pulsed-electron-beam ICF.
- A family-neutral, byte-canonical physical-evidence request now derives one
  configuration-specific producer boundary from an accepted diagnostic-plan
  review. The first materialised request covers direct-drive laser ICF,
  preserves event-relative, derived-cyclic, noncyclic, and numerical-only
  meanings, names thirteen missing evidence obligations, and grants no
  observation, phase, CONTROL, execution, or actuation authority.
- Registry release `1.1.0` preserves the immutable 32-configuration `1.0.0`
  corpus and adds namespaced lattice-confinement and muon-catalysed-fusion
  identities, configuration-specific observability candidates, evidence-ranked
  primary sources, and version-aware review of historical producer pins. The
  refreshed 22-project portfolio refuses stale digest and ownership contracts,
  keeps both new architecture projects planless, and grants no physical,
  CONTROL, execution, or actuation authority.
- Exact diagnostic-plan envelope dispatch now preserves historical `1.1.0`
  while admitting `1.2.0` only through its distinct signal, frame-
  transformation, and clock-topology shapes. The exact TOKAMAK pilot fixture
  exercises declaration-depth validation without allowing signal text,
  coordinate mappings, or clock declarations to create physical evidence,
  phase, CONTROL authority, action, or actuation.
- A byte-canonical L1 FRC-compression-MIF physical-payload request binds the
  existing SCPN-MIF-CORE merge-compression adapter as simulation-only, pins
  the semantic and observability registries, carries four unselected
  magneto-inertial candidates, and names twelve missing physical-evidence
  obligations. Its sealed request identity is linked from the producer-
  evidence priority register, while schema allocation, observation, phase,
  CONTROL, execution, and actuation remain fail closed.
- A byte-canonical L1 conventional-tokamak physical-payload request binds the
  existing SCPN-FUSION-CORE TORAX adapter as simulation-only, pins the semantic
  and observability registries, carries four unselected candidates, and names
  twelve missing physical-evidence obligations. Its sealed request identity is
  linked from the producer-evidence priority register, while schema allocation,
  observation, phase, CONTROL, execution, and actuation remain fail closed.
- A byte-canonical FAIR-MAST phase-qualification request binds the existing
  physical-source review, exact FUSION source/package identity, observability
  registry, four unselected spherical-tokamak candidates, and twelve explicit
  missing producer-evidence obligations. It remains blocked, review-only, and
  unable to select a phenomenon, admit an observation, infer phase, request
  CONTROL admission, permit execution, or authorise actuation. The companion
  priority-register correction now records the already-existing FAIR-MAST
  portable review adapter instead of routing producer work toward a duplicate.
- A digest-sealed reactor producer-evidence priority register joins all 34
  configurations to exact external context, occurrence evidence,
  observability candidates, semantic-ingress state, diagnostic-plan custody,
  all 24 upstream reactor projects plus CONTROL, producer ownership, and
  physical-evidence gaps. Five non-scalar readiness lanes distinguish one
  existing physical-source qualification, two exercised-adapter extensions,
  two missing plans, 13 accepted-plan physical intakes, and 16 configuration
  rows blocked on refused plans.
  External evidence rank never changes the lane or creates physical signal,
  phase, CONTROL, action, actuation, or machine-protection authority.
- An evidence-ranked reactor technology and diagnostic atlas maps all 34
  registered configurations across nine confinement families to 37 exact,
  configuration-specific primary sources. It distinguishes integrated fusion,
  integrated plasma, component or driver, engineering, and concept evidence
  from diagnostic capability and SCPN evidence admission. Every row remains
  review-only and fail-closed for physical observation, physical phase,
  CONTROL admission, action, actuation, and machine-protection bypass.
- A digest-sealed reactor diagnostic-plan portfolio status register records
  exact revisions, manifest and fixture hashes, configurations, plans, custody,
  and fail-closed review results for all 22 Reactor Systems device projects.
  Seven objects are accepted, thirteen are refused, two architecture projects
  have no plan, and zero current objects have byte-identical SPO custody.
  The schema and tests prohibit custody overclaim, inference, physical-evidence
  promotion, CONTROL authority, or actuation.
- An exhaustive, digest-sealed reactor configuration evidence matrix joins all
  34 registered configurations across nine confinement families to their exact
  observability candidates, semantic-ingress profiles, and occurrence-ledger
  evidence. It distinguishes five configurations with source evidence from 29
  explicit producerless rows, records only two verified simulation review
  adapters, and forbids topology-based evidence inheritance, physical-phase
  promotion, action, or actuation.
- A canonical reactor signal occurrence ledger binds 39 externally meaningful
  phase, mode, regime, event, clock, and semantic-boundary groups across exact
  SPO, SCPN-FUSION-CORE, SCPN-MIF-CORE, and SCPN-CONTROL revisions to source
  symbols and Git-blob SHA-256 values. Its strict schema and tests separate
  direct source occurrence from SPO interpretation, retire superseded atlas
  statements, preserve unresolved gaps, and forbid physical-observation,
  physical-phase, action, or actuation escalation.
- A full-fidelity FAIR-MAST magnetic physical-source review intake verifies
  exact SCPN-FUSION-CORE archive, qualification, source revision, and producer-
  wheel identities; replays all 72 arrays, 11 measurement families, 132
  channel records, and four derived clock grids; and preserves unresolved
  calibration, geometry, event, observation-operator, quality, clock,
  uncertainty, and validity boundaries without admitting a phase observation,
  semantic ingress, classification, CONTROL intent, action, or actuation.
- A reactor-family-neutral, byte-canonical and digest-sealed device diagnostic-
  plan review intake validates exact producer source, wheel, manifest,
  envelope, plan, registry, candidate, carrier, evidence-slot, frame, and clock
  identities without importing sibling source. Exact tokamak, dense-plasma-
  focus, theta-pinch, Z-pinch, MagLIF, mechanical-or-liquid-liner MIF,
  plasma-jet MIF, laser-ICF, ion/electron-beam ICF, and projectile-impact ICF
  fixtures exercise distinct event-cycle, complex-mode, bounded-feature, and
  numerical-phase declarations.
  Their typed signal and clock rows remain synthetic design declarations and
  cannot create observation, classification, semantic ingress, CONTROL intent,
  action, or actuation.

### Security

- Raise the Tornado development/notebook floor to 6.5.8 and the Material for
  MkDocs floor to 9.7.7, closing the current request-parsing denial-of-service,
  cookie-validation, and documentation-search DOM XSS advisories across every
  canonical interpreter and platform lock.

### Fixed

- Restore the exact strict-mypy audit-envelope boundary across both legacy and
  current protobuf stub surfaces, and document every reactor-semantics helper
  so the source-wide 100 percent documentation gate remains fail closed.
- Re-seal six diagnostic-plan review fixtures after the producer-owned manifest
  digest corrections, and expose all new reactor-semantic modules through the
  governed API documentation surface with complete NumPy-style contracts.
- Device diagnostic-plan review now accepts catalogue-declared direct cyclic
  channels on facility-monotonic clocks. A byte-exact BEAM-TARGET producer
  fixture guards the public intake while preserving synthetic, review-only,
  non-observational, non-phase, non-CONTROL, and non-actuating authority.
- Single-node algebraic connectivity now returns its exact zero boundary
  before invoking optional eigensolver backends, avoiding an invalid Mojo
  LAPACK call. Generated correlation-dimension radii now remain below the
  estimated attractor diameter, preserving strict-threshold parity across
  NumPy and Mojo round-off. Obsolete protobuf typing suppressions that failed
  the current strict mypy gate were also removed, and the polyglot
  documentation guard now follows the reusable integration workflow where the
  native documentation jobs are defined. Mojo phase entropy now uses its
  documented `1e-9` boundary tolerance and clamps only accepted round-off to
  the exact Shannon-entropy range. Mojo torus output also canonicalises a
  post-wrap `2π` round-off value to zero while retaining the strict `[0, 2π)`
  output contract.

## [1.3.1] - 2026-08-31

### Added

- A deterministic abstaining assessment builder projects verified FUSION and
  MIF semantic handoffs into complete eight-axis review records using only
  ontology-derived `not_applicable` or explicit `unknown`. It preserves the
  canonical handoff digest and never emits a physics label, classifier result,
  CONTROL admission, or action authority.

### Fixed

- Release-candidate quality gates now track the complete public API-page
  inventory, enforce NumPy-style contracts across reactor-semantic callables,
  and record responsibility reviews for cohesive modules above the size-review
  threshold.
- The `1.3.1` package metadata retains Python `>=3.11,<3.14` and
  index-compatible dependency declarations so downstream projects can consume
  the index-published package without direct-URL `Requires-Dist`.

## [1.3.0] - 2026-08-30

### Added

- A strict, digest-sealed MIF merge-compression adapter that accepts canonical
  SCPN-MIF-CORE observation bytes, validates exact reactor identity, event and
  simulation clock, source revision, kinematics, geometry, lock/trigger/gate
  predicates, and provenance, and preserves oscillator coordinates as
  simulation-only `numerical_phase`. Translation, compression, lock, trigger,
  and gate values remain bounded or categorical; no control action is created.
- Versioned cross-reactor semantic-ingress, observability, regime-axis, and
  mode-identity registries covering all 32 built-in configurations. They keep
  undeclared producers, non-applicable axes, unknown state, physical modes,
  and numerical oscillator coordinates distinct and review-only.
- A portable, digest-sealed eight-axis `ReactorRegimeAssessment` contract that
  separates ontology-derived static applicability from classified, unknown,
  and not-applicable results. It binds exact source, clock, validity, registry,
  typed evidence-role, classifier, threshold, uncertainty, quality, and
  provenance identities while remaining review-only and non-actionable.
- A digest-sealed `ReactorResearchControlIntent` hypothesis contract with
  evidence-bound candidate envelopes, device-contract limits, complete clock
  identity, restricted research-safe target vocabulary, and mandatory future
  CONTROL, adapter, operator, and machine-protection review. It cannot execute
  or grant actuation authority.
- A strict public coupled-transport adapter that accepts canonical FUSION TORAX
  review bytes, validates the complete clock, reactor, shape, unit,
  calibration, numerical-refinement, provenance, and digest contract, and maps
  exactly four profiles, five source totals, and three state budgets to
  noncyclic U0 review evidence. It never infers phase, regime, or action.
- A digest-sealed, review-only reactor semantic handoff that preserves exact
  FUSION producer bytes, registry-validated U0 contracts, simulation clock and
  event identity, bounded-feature semantics, and an explicitly unknown regime.
  It rejects phase relabeling, relations, digest/version drift, mixed clocks,
  and any authority or action escalation.
- U0 reactor-family-neutral semantic contracts for context, calibrated
  observables, typed phase meaning, compatible phase relations, and
  compositional review-only regime estimates. The contract distinguishes eight
  semantic carriers, spans nine reference reactor families, serializes
  deterministically, and fails closed on missing, stale, OOD, incompatible, or
  below-threshold evidence without granting SPO actuation authority.

### Changed

- Tag-triggered Python package and GitHub release workflows now use one
  fail-closed reproducible artifact builder. It derives a fixed epoch from the
  exact source commit and canonicalizes sdist archive metadata so repeated
  wheel and sdist builds have stable SHA-256 values.
- Package-root compatibility exports now resolve lazily, so importing the
  portable reactor-semantic byte codec does not initialise UPDE, supervisor,
  native accelerator, or Julia runtimes. The frozen root `__all__` contract is
  unchanged.

## [1.2.0] - 2026-08-26

### Added

- Cross-dataset generalisation evaluations of the certified grid modal-growth
  detector, with pre-registered protocols and sealed, byte-reproducible
  evidence artefacts: a real-capture ISO-NE leg
  (`bench.early_warning_leadtime_isone`,
  `examples/real_data/iso_ne_forced_oscillation/`) and a 13-case WECC 240-bus
  statistical leg (`bench.early_warning_leadtime_wecc`,
  `examples/real_data/wecc_240_osl/`). Both report the frozen-transfer and
  local-calibration branches honestly, including the negative findings.
- Bridge-agnostic live modal sentinel
  (`scpn_phase_orchestrator.runtime.modal_sentinel`): the operating point is
  read only from a hash-verified sealed evidence artefact, frames follow a
  fail-closed observation contract, and every alarm is sealed as a
  review-only record that never actuates.
- Real-time PMU capture replay at a sealed operating point
  (`bench.pmu_stream_replay`), causal with optional wall-clock pacing; paced
  and unpaced replays seal byte-identically.
- Public demo set on the documentation site: Grid Sentinel Replay, Modal
  Head-to-Head, and The Honest Test, each with a validation page and the
  claim boundary stated on the page.
- Two manuscripts under `papers/submissions/`, published as Zenodo preprints
  (DOI 10.5281/zenodo.22113062 and 10.5281/zenodo.22113116) and cited from
  the matched-false-alarm study page.
- Release publishing for the Rust kernel: `spo-kernel` wheels (stable-ABI,
  five platforms) and the maturin sdist now publish to PyPI through trusted
  publishing on release tags, alongside the main package.
- Session-start monitor gate hardening: seed vectors, quality evidence, and
  oscillator counts are validated fail-closed before any session state is
  accepted.

### Changed

- Sealed cross-dataset evidence schema: the internal coded field was advanced
  to the descriptive `evaluation: "cross-dataset generalisation"`; integrity
  tests reject the stale coded contract exactly, and both payloads were
  regenerated byte-reproducibly with unchanged scientific results.
- The shared in-band onset estimator accepts `search_start_seconds`; the
  default keeps the previous whole-capture behaviour byte-identical.

### Fixed

- Sealed-evidence loading rejects non-object JSON payloads fail-closed before
  any hash verification.
- Hand-maintained licence headers in dependency lockfiles are restored after
  regeneration.

### Security

- Dependency floors raised across every lockfile: cryptography 50.0.1
  (with pyopenssl 26.4.0), h2 4.4.1, GitPython 3.1.60, aiohttp 3.14.3,
  postcss/undici overrides for the studio web workspace, and pip 26.2.1 in
  audit tooling; pymdown-extensions floor 11.0.1 and an explicit
  cryptography dev-transitive floor close the remaining advisory ranges.

## [1.1.0] - 2026-07-29

### Fixed

- Public NumPy, JAX, Julia, and Rust-backed UPDE/coupling boundaries now reject
  boolean, complex, numeric-string, malformed-cardinality, and non-finite
  payloads before conversion or publication while preserving valid real numeric
  object arrays.
- Runtime twin and server metadata now preserve backend output contracts and
  report the installed package version instead of a stale hard-coded value.
- Public documentation now matches the installed CLI and API, distinguishes
  simulation and review evidence from deployment validation, and removes
  unsupported latency, lead-time, certification, novelty, and market claims.
- `spo quickstart evidence` now reads its sealed ISO-NE record from package data,
  so the README's zero-download `pip install` path works from an installed wheel
  rather than requiring a repository checkout. A byte-for-byte drift guard keeps
  the packaged record identical to the canonical evidence under `examples/`.

### Added

- Executable guards now validate the public learning inventory, documented CLI
  commands/options, release/version statements, capability claims, and
  evidence-boundary language.
- The public architecture reference, role-based onboarding routes, tutorial/API
  navigation, and notebook execution inventory now form one discoverable and
  strictly built documentation path.
- `scpn_phase_orchestrator.meta.leave_one_domain_out`: a leave-one-domain-out
  cross-domain transfer sweep. `leave_one_domain_out_transfer()` holds out each
  domain in turn, transfers the pooled remainder onto it via the honest
  `audit_cross_domain_transfer` calibration, and aggregates the per-fold verdicts
  under a rule that never upgrades: a single domain that is detectable
  within-domain yet receives no transfer skill refutes generality decisively
  (`lodo_negative`, the shape the recorded CHB-MIT cross-subject negative must
  produce), only an unbroken sweep of positive folds earns `lodo_generalises`, a
  sweep with no detectable target is `lodo_untestable`, and anything in between is
  `lodo_inconclusive`. Every arm is scored by the caller, so the sweep stays a
  pure deterministic aggregation with no hidden training step. Any positive
  domain-general claim from the harness remains CEO-gated.
- `CausalInterventionEngine` now supports layer-scoped counterfactual
  interventions via an optional `layer_membership` mapping. A `do(K, layer_<name>)`
  action perturbs the within-layer coupling sub-block; `layer_<name>.incident`
  perturbs every coupling incident to a layer member (the set generalisation of
  the `oscillator_` scope). The full scope string is preserved in the audit
  record so which semantics applied is always recoverable, and a layer-scoped
  action is rejected when no membership is declared, the layer is unknown, or the
  mode is not `within`/`incident`.
- `scpn_phase_orchestrator.monitor.conformal_alarm.ConformalAlarmStream`: extends
  the split-conformal calibration of the twin-confidence gate to early-warning
  alarm streams. It learns an alarm threshold from a trusted nominal score window
  so the false-alarm rate on exchangeable nominal operation is bounded by a
  configured target (the conformal `alpha`), flags alarms on a live stream,
  reports the running empirical false-alarm rate over nominal ticks, and can
  adapt online by Adaptive Conformal Inference under drift (consuming only
  nominal ticks). The guarantee is the marginal split-conformal one; it makes no
  claim about detection power.
- `scpn_phase_orchestrator.runtime.stl_audit_chain`: seals `STLTraceResult`
  verdicts into the SHA-256 hash-chained audit event stream and replays them.
  `write_stl_results()` / `append_stl_result()` write each STL verdict as a
  `stl.trace_result` event; `read_stl_results()` verifies the stream's payload
  digests, sequence continuity, hash chain, and signatures before reconstructing
  the records, so STL evidence is recovered from a tamper-evident log rather than
  trusted in memory. A bounded STL operator over a window past the trace end
  yields a vacuous `±inf` robustness, which the JSON-backed stream cannot encode;
  this is rejected at the sealing boundary rather than silently coerced.
- The builtin `STLMonitor` robustness backend now evaluates the bounded
  temporal operators `always[a,b]` and `eventually[a,b]` (integer discrete step
  window, `0 <= a <= b`) over a conjunction of atomic predicates, so common
  bounded safety and liveness forms no longer require the optional `rtamt`
  dependency. The bounded reduction restricts the pointwise robustness to the
  window at the initial time, clamped to the trace end, and returns exactly what
  `rtamt` reports at time zero (a window past the trace end is a vacuous
  quantifier: `+inf` for `always`, `-inf` for `eventually`). `until`, nested
  temporal operators, and other syntax continue to route to `rtamt` and raise a
  clear `ImportError` when it is absent.
- `scpn_phase_orchestrator.monitor.stl.PHASE_FIELD_SPECIFICATIONS`: a curated
  catalogue of named single-signal STL safety properties for Kuramoto-type
  phase fields — an order-parameter floor, a coupling-gain ceiling, a
  chimera-index ceiling, a Sakaguchi phase-lag bound, and a winding-stability
  bound. Each `PhaseFieldSpecification` renders a builtin-compatible STL formula
  (so it evaluates without `rtamt`) and carries a physical rationale and a
  `soft`/`hard` severity tier; the thresholds are documented engineering
  defaults, not empirically fitted constants. Look one up with
  `phase_field_specification()` and list the keys with
  `phase_field_specification_names()`.
- `scpn_phase_orchestrator.nn.solve_ude_adjoint`: a continuous-time adjoint
  integrator for the UDE-Kuramoto vector field built on `diffrax`. It replaces
  the memory-heavy explicit-Euler `jax.lax.scan` roll-out (which stores every
  step) with an adaptive solver (`diffrax.Tsit5` by default) under a
  configurable adjoint — `RecursiveCheckpointAdjoint` for logarithmic
  checkpointing or `BacksolveAdjoint` for `O(1)`-memory reverse-mode gradients.
  Integration runs on the unwrapped phase (the coupling is `2*pi`-periodic so
  the field is wrap-invariant, while an adaptive solver must not see the
  `% 2*pi` discontinuities the Euler map introduces); wrapping is applied once,
  to the returned states. The solver never mutates the global `jax_enable_x64`
  flag, so callers keep the float32 default of the rest of `nn`. Requires the
  `diffrax` dependency (the `nn`, `jax`, or `full` extra).
- `UDEKuramotoLayer.forward_with_trajectory` and `nn.trajectory_loss` now accept
  `backend="euler"|"diffrax"`. `"euler"` stays the default and calls the exact
  reproducible explicit roll-out unchanged (trajectory hashes and every existing
  layer keep working); `"diffrax"` routes the trajectory through
  `solve_ude_adjoint`, sampling the same `n_steps` grid so `trajectory_loss`
  trains the UDE layer through the checkpointed continuous adjoint at
  `O(1)`-memory gradient cost. The backend is validated outside the compiled
  region, so an invalid value fails fast with a plain error.
- The `nn` and `jax` install extras now include `diffrax>=0.5,<1.0`, so the
  advertised Neural-ODE path (`solve_ude_adjoint`, `backend="diffrax"`) is
  installable via `pip install scpn-phase-orchestrator[nn]` rather than only the
  `full` extra. `solve_ude_adjoint` gains a `throw` stiffness guard: a solve that
  exhausts `max_steps` raises by default rather than returning a silent
  non-finite result; `throw=False` recovers the incomplete solution for
  inspection.
- `scpn_phase_orchestrator.adapters.C37118SessionClient`, `build_command_frame`,
  and `read_frame`: a live asynchronous IEEE C37.118.2 session client that reads
  synchrophasor frames from a PDC/PMU over TCP using only the standard library's
  `asyncio` (no new dependency). It issues the standard command frames (request
  CONFIG-2, data on, data off) — a benign protocol handshake that controls only
  the data stream and never actuates grid equipment (`non_actuating`) — and
  delegates decoding to `SynchrophasorFrameCodec`. The command-word values were
  verified at source against the pypmu `CommandFrame` table and the Wireshark
  synchrophasor dissector (standard Table 15).
- `scpn_phase_orchestrator.adapters.C37118PhaseBridge` and `PhasorBinding`: a
  review-only bridge mapping decoded IEEE C37.118.2 PMU phasors to oscillator
  `PhaseState`s. A PMU phasor is already phase-resolved, so the bridge reads the
  angle directly (`theta` = rectangular `atan2(imag, real)` or floating-point
  polar angle) rather than running a waveform extractor; `omega` = `2*pi` times
  the measured frequency, `amplitude` = the phasor magnitude in engineering
  units (integer components scaled by the PHUNIT factor now decoded by the
  codec), and `quality` derives from the STAT data-error/sync bits. Integer
  polar phasors raise rather than emit a fabricated angle. The bridge is
  `non_actuating` / `execution_disabled`.
- `SynchrophasorFrameCodec` now decodes the per-phasor PHUNIT conversion factors
  into `PmuConfiguration.phasor_units` (a tuple of `PhasorUnit`), so integer
  phasor magnitudes can be scaled to engineering units.
- `scpn_phase_orchestrator.adapters.SynchrophasorFrameCodec` and
  `data_frames_to_frequency_series`: a dependency-free decoder for IEEE
  C37.118.2-2011 synchrophasor CONFIG-2 and DATA frames from raw bytes (no
  network I/O). It recovers each PMU's measurement layout and decodes phasor,
  frequency (deviation from nominal — millihertz for the integer FORMAT, hertz
  for float), and analog/digital measurements, CRC-CCITT-validating every frame
  and raising a typed `SynchrophasorFrameError` subclass on malformed input.
  `data_frames_to_frequency_series` emits a `(time_s, frequency_hz)` series in
  the layout the PMU ringdown screener consumes, so a decoded stream feeds the
  existing hash-sealed ringdown evidence path. The byte layout and CRC
  parameters were cross-checked against the `iicsys/pypmu` and
  `marsolla/Open-C37.118` reference implementations.
- `scpn_phase_orchestrator.adapters.to_nir_graph` and `NeuromorphicIRGraph`: a
  dependency-free, deterministic, SHA-256-hashed export of a schedule's LIF
  populations and projections into a graph shaped like the Neuromorphic
  Intermediate Representation (`neuromorphs/NIR`). It is an honestly-labelled
  structural subset (`conformance = "structural_subset"`) that carries only the
  LIF parameters the Abbott-rate model defines and lists the unmodelled NIR
  physical parameters (`R`, `v_leak`, `v_reset`) rather than fabricating them.
- `scpn_phase_orchestrator.adapters.check_openqasm3` and
  `OpenQasm3ConformanceReport`: a dependency-free structural conformance checker
  for OpenQASM 3 programs (version header, includes, qubit registers, custom
  `gate` declarations, and per-application parameter/qubit arity and register
  bounds). Its gate registry honestly separates the gates `stdgates.inc` defines
  from the two-qubit Pauli-rotation extensions (`rxx`/`ryy`/`rzz`/`rzx`) that
  Qiskit and PennyLane provide as builtins.

### Changed

- `CausalAttribution` now reports `trajectory_consistency` in place of the
  misleadingly named `confidence`. The old value was `min(1, |score|/threshold)`
  — a magnitude-over-threshold ratio that clamped to `1.0` for any clear effect
  and implied a statistical confidence the deterministic single-trajectory
  rollout cannot provide. The new field is the fraction of the rollout horizon
  over which the per-step order-parameter delta holds the attributed sign (or, for
  a `neutral` verdict, stays within the `|delta| <= threshold` band) — an honest
  measure of how steadily the intervention acts, with no sampling-distribution or
  p-value implied. Effect magnitude remains available in
  `score`/`delta_R_final`/`delta_R_mean`. The `to_audit_record()` key changes from
  `confidence` to `trajectory_consistency` accordingly; the four domainpack
  causal-attribution demos now surface honest sub-unity consistency (e.g. the
  cardiac weak-signal case reports ~0.42, previously masked as `1.0`).
- `QuantumControlBridge.build_quantum_compiler_manifest` now validates its
  emitted OpenQASM 3 text with `check_openqasm3`, adding an `openqasm_conformance`
  record to the manifest and a `qasm_parse_ok` flag to the co-simulation parity
  evidence.
- `SNNControllerBridge.build_neuromorphic_schedule_manifest` now embeds a
  NIR-structural graph (`neuromorphic_ir`) and its `nir_sha256` digest.
- `upde.gradient_knm_jax` is reimplemented on a diffrax continuous adjoint. It
  integrates the Kuramoto-Sakaguchi field with an adaptive `Tsit5` solver under a
  `RecursiveCheckpointAdjoint` and differentiates the sync cost through it, in
  place of the previous hand-rolled explicit-Euler `fori_loop`. The function no
  longer mutates the process-global `jax_enable_x64` flag (the previous version
  silently upcast every JAX array in the session), and the `# pragma: no cover`
  is removed — the path is now exercised by a gradient-agreement test against the
  finite-difference reference (`cos ≥ 0.999`, `O(dt)` convergence measured) plus
  a regression lock that asserts the global x64 flag is untouched.

## [1.0.0] - 2026-07-17

First stable release. The public Python API — the symbols exported from
`scpn_phase_orchestrator.__all__` — is now covered by semantic-versioning
guarantees; future backward-incompatible changes to it will bump the major
version.

### Added

- The `spo --version` option, which reports the installed package version.
- The full text of the GNU Affero General Public License v3
  (`LICENSES/AGPL-3.0-or-later.txt`), so the distribution conveys its licence in
  full alongside the grant notice in `LICENSE`.
- A canonical *Control Engineer onboarding* notebook
  (`notebooks/21_control_engineer_onboarding.ipynb`): a ~15-minute guided golden
  path over the public Python API — validate a shipped binding spec, sweep the
  coupling strength to see the synchronisation transition (coherence `R` responds
  to the control knob), then audit and replay a run and verify its SHA-256
  hash-chain integrity and bit-exact determinism. Runs on the pure-Python path
  from a bare `pip install scpn-phase-orchestrator`; listed in the notebook
  execution matrix and the notebooks-and-demos gallery, and executed by the CI
  notebook suite.
- A machine-readable `validation_tier` on every domainpack binding spec
  (`scaffold`, `partial`, or `externally_validated`; see `VALID_VALIDATION_TIERS`
  in `binding.types`), recording how much external evidence a binding scaffold
  carries — distinct from `safety_tier` (the deployment risk class). A binding is
  a reusable scaffold, not a validated detector, so `scaffold` is the honest
  default: the loader defaults an undeclared spec to it and the validator rejects
  any unknown tier. All 36 shipped domainpacks declare `validation_tier: scaffold`
  — none carries an independent end-to-end validation trail. The resolved binding
  summary surfaces the tier, and a new `binding.gallery` module
  (`select_specs_by_validation_tier`, `group_specs_by_validation_tier`) lets a
  Studio Hub filter or group packs by tier so a broad gallery is never mistaken
  for a broad set of validated solutions. Documented in the *Domainpack validation
  tiers* guide and the binding API reference; guarded by
  `tests/test_binding_validation_tier.py` and per-pack drift guards in
  `tests/test_domainpack_validation.py`.
- A machine-readable monitor validation-status registry
  (`monitor.validation_status`) recording, per monitor family, how much external
  evidence it carries: `EXTERNALLY_VALIDATED` (`external`), `SYNTHETIC_ONLY`
  (`synthetic-only`), or `RESEARCH` (`research`). It restates the `README`
  §*Evidence status* verbatim in structured form — only the grid modal-growth
  detector and its streaming form are externally validated; the generic
  early-warning suite is synthetic-only; the remaining monitors are research. The
  package exports `MonitorValidationStatus`, `MonitorValidationRecord`,
  `MONITOR_VALIDATION`, `validation_record`, `monitors_by_status`, and
  `validation_summary`, documented in the *Monitor validation status* guide and
  API reference. A drift guard fails closed if a new public monitor module is left
  neither classified nor explicitly excluded, so the honest posture cannot rot.
  Guarded by `tests/test_monitor_validation_status.py` and
  `tests/test_docs_monitor_validation_status.py`.
- A Module Federation studio remote under `studio-web/` (Vite +
  `@module-federation/vite`) that builds `remoteEntry.js` for the SCPN Studio
  Hub. It exposes `./SpoStudioPanel`, a pure renderer of the committed
  evidence-coverage snapshot — how each of SPO's six assurance evidence
  categories contributes to EU AI Act, ISO/IEC 42001 and ANSI/UL 4600 clauses,
  at the honest `addressed` / `partially_addressed` boundary; a malformed
  snapshot renders as a loud `unverifiable` block. The Python
  `studio.federation_manifest` now declares the remote through `ui_module`, a new
  `studio.panel_data` producer is the single source of truth for the snapshot
  (regenerated by `tools/build_studio_panel_data.py`, drift-guarded in CI), and a
  `studio-web` CI job typechecks, tests (100% coverage), and builds the remote.
- `assurance.build_twin_confidence_evidence` maps a serialised
  `TwinConfidenceScore` into a `twin_confidence` evidence item, closing the one
  assurance-case evidence category that the clause map referenced but no producer
  emitted. The `spo assurance-case` / `certification-evidence` commands gain a
  repeatable `--twin-confidence-file` option that surfaces it for the
  drift-monitoring clauses (EU AI Act Articles 9/15/72, ISO/IEC 42001 Clause 9 /
  A.8, UL 4600 metrics-conformance). Guarded by
  `tests/test_assurance_twin_confidence_evidence.py` and
  `tests/test_cli_assurance.py`.
- A `control_envelope` assurance evidence category and a run-derived
  control-safety-envelope evidence item. `assurance.build_run_evidence` now emits
  a `run-control-envelope` item (control mode, applied-action and
  boundary-violation totals, final regime) when a run record has the closed-loop
  policy feedback active, mapped to EU AI Act Articles 9/14/15, ISO/IEC 42001
  Clause 8, and UL 4600 safety-case/risk-analysis clauses. The
  `spo assurance-case` / `certification-evidence` `--run-result` path surfaces it
  automatically. Guarded by `tests/test_assurance_run_evidence.py` and
  `tests/test_cli_assurance.py`.
- `bench/honest_dataset_audit.py` is a reusable honest-audit harness that
  generalises the CAP/Sleep-EDF audit pattern. It accepts a dataset manifest, a
  detector registry, and a domain-specific loader/label-extractor, then emits
  sealed audit records, per-recording summaries, an aggregate comparison JSON,
  and a data-driven recommendation. `bench/cap_multichannel_n3_vs_wake.py` is
  refactored to use the harness utilities (`run_audit`, `compute_aggregate`,
  `write_aggregate`, `file_sha256`) and still reproduces the committed CAP
  sealed-audit hashes exactly. Guarded by
  `tests/test_honest_dataset_audit.py`.
- `bench/synthetic_honest_audit_demo.py`,
  `docs/studies/synthetic_honest_audit_demo.md`, and
  `examples/real_data/synthetic_honest_audit_demo/` demonstrate the harness on a
  deterministic synthetic corpus (AR(1) events vs white-noise nulls). The
  autocorrelation detector beats chance at matched false-alarm 0.10 while the
  window-mean control does not, showing the harness generalises beyond sleep EEG.
  Guarded by `tests/test_synthetic_honest_audit_demo_evidence.py`.
- `bench/cap_multichannel_n3_vs_wake.py` and
  `docs/studies/cap_multichannel_n3_vs_wake.md` extend the honest sleep-staging
  audit to a true multi-channel EEG corpus, the PhysioNet CAP Sleep Database.
  Three detectors — normalized delta-band Hilbert envelope (multi-channel mean),
  multi-channel delta-phase Kuramoto order parameter, and an SNR-weighted
  Kuramoto variant — are audited at the same matched false-alarm operating
  point (`target_false_alarm = 0.10`) on a four-recording panel (controls
  `n1`/`n2`, bruxism `brux2`, narcolepsy `narco2`). Sealed audit records,
  summaries, a manifest, an aggregate comparison JSON, and a data-driven
  detector recommendation are committed under
  `examples/real_data/cap_multichannel_staging/` and guarded by
  `tests/test_cap_multichannel_staging_evidence.py`.
- `bench/cap_kuramoto_diagnostic.py` and
  `docs/studies/cap_kuramoto_diagnostic.md` diagnose why the multi-channel
  delta-phase Kuramoto detector wins on `n2` but under-performs on the other
  CAP recordings. Per-epoch signal properties (delta SNR, phase circular
  variance, artifact proxies, Kuramoto R statistics) are correlated with the
  detector gap; the committed `cap_kuramoto_diagnostic.json` recommends an
  SNR-weighted Kuramoto variant as the next refinement. Guarded by extended
  tests in `tests/test_cap_multichannel_staging_evidence.py`.
- The recommended SNR-weighted delta-phase Kuramoto detector is implemented in
  `bench/cap_multichannel_n3_vs_wake.py` and honestly audited on the same CAP
  panel. The sqrt-softened per-epoch SNR weights do not improve over the simple
  mean-R Kuramoto detector (mean detection rate 0.175 vs 0.184 at matched
  false-alarm 0.10), so the aggregate recommendation is to stop refining this
  exact spatial-R feature and consider a different direction such as adaptive
  channel selection or temporal-stability criteria. The new artefacts and
  updated documentation are pinned by `tests/test_cap_multichannel_staging_evidence.py`.

### Changed

- Raised the supported Python floor to 3.11 — the versions CI actually exercises
  (3.11, 3.12, 3.13). The previously advertised but untested 3.10 support was
  removed from `requires-python` and the packaging classifiers.
- Removed the *REUSE-compliant* README badge: the repository is not yet fully
  REUSE-compliant (`reuse lint` still reports uncovered files), so the claim was
  unearned. The full licence text is now shipped under `LICENSES/` regardless.
- `spo doctor` and the install guide now describe the PyPI-availability boundary
  honestly (external-validation finding E0.1). When the Rust backend is absent,
  the doctor previously advised *"install the 'rust' extra (spo-kernel)"*, but
  `spo-kernel` is not on public PyPI (it is the project's own in-repo Rust
  acceleration), so an outsider could not follow that hint. The doctor now states
  that the acceleration is not on public PyPI — build it from the in-repo
  `spo-kernel/` workspace with maturin or obtain the commercial wheel — and that
  the pure-Python path is used automatically. The *Install Profiles* guide gains a
  *PyPI availability boundary* section listing the three extras (`rust`, `fusion`,
  `scpn-all`) that depend on packages not on public PyPI, so the boundary is
  explicit rather than discovered at install time. A new
  `tests/test_docs_install_profiles.py` drift guard derives the private-backed
  extras from `pyproject.toml` and fails if the guide stops naming any of them.
- The V&V report and testing guide now publish the **measured** coverage
  (94.34% line, 93.22% branch, from the CI coverage lanes) and the real gate — a
  per-domain **no-decrease ratchet** enforced by `tools/coverage_guard.py` — in
  place of the misleading "gated at 60%" framing, which was only the floor held
  during the dedicated-test-surface rebuild (audit finding SPO-G04). A new
  `tests/test_docs_coverage_report.py` drift guard ties the published floors to
  `coverage_guard_thresholds.json` / `coverage_guard_branch_thresholds.json`, so a
  raised ratchet forces the docs to be updated rather than silently going stale.
- `runtime.simulate` now **fails closed by default** on a broken audit
  event-stream (audit finding SPO-T01). When the audit logger owns a protobuf
  event stream whose close-time integrity check fails, `simulate` raises
  `AuditError` instead of returning a result carrying an unenforced
  `audit_event_stream_integrity` field — a tampered or corrupted run can no longer
  return a green result. A normal run (whose freshly written stream always
  verifies) is unaffected; pass the new keyword `strict_audit_integrity=False` to
  restore the advisory-attach behaviour. Guarded by `tests/test_simulation_core.py`.

## [0.12.0] - 2026-07-07

### Added

- `scpn_phase_orchestrator.evaluation` is the detector-agnostic **honest
  early-warning auditor**, the productised form of the matched-false-alarm
  methodology. `audit_detector(event_scores, null_scores, …)` scores any detector's
  event-vs-null skill at a matched false-alarm rate with a label-permutation p-value
  and returns a `DetectorAudit`; `seal_detector_audit` binds a verdict to its corpus
  provenance under a SHA-256 canonical-JSON hash (`AuditRecord`); the skill
  primitives (`calibrate_score_threshold`, `matched_false_alarm_rate`,
  `permutation_significance_from_alarms`, `surrogate_rank_pvalue`) are public for
  callers composing their own harness. It audits the SCPN suite, an AR(1)/Kendall-τ
  baseline, or a black-box classifier on identical footing, from per-segment scores
  alone. Pinned by `tests/test_evaluation_skill.py`,
  `tests/test_evaluation_auditor.py`, and `tests/test_evaluation_record.py`.
- `spo audit-detector` audits a detector from a JSON scores file without writing
  Python — matched-false-alarm threshold, permutation p-value, and, given a corpus
  id and capture timestamp, a hash-sealed record. Strict score parsing (a missing
  key, empty list, or non-numeric/non-finite entry is an error, never a silently
  dropped score). Pinned by `tests/test_cli_evaluation.py`.
- `bench/auditor_detector_head_to_head.py` audits the real SCPN modal
  envelope-growth detector against the AR(1)/Kendall-τ competitor through the public
  auditor, on two synthetic-but-honest regimes (oscillatory instability, monotone
  rising autocorrelation). The auditor objectively surfaces regime-dependent skill —
  envelope growth leads the oscillatory regime, AR(1)/Kendall-τ the monotone one —
  the eigenvalue-regime-map finding adjudicated by one matched-false-alarm +
  permutation test. `bench/honest_auditor_worked_example.py` is the toy-scorer
  counterpart. Pinned by `tests/test_auditor_detector_head_to_head.py`.
- `scpn_phase_orchestrator.monitor.critical_slowing_down` implements the classical
  critical-slowing-down early-warning indicator (rising variance and lag-one
  autocorrelation, robust-z alarm) as a passive monitor — the literature baseline
  detector and the first member of the early-warning detector suite.
- `scpn_phase_orchestrator.monitor.synchronisation` implements the rising-
  synchronisation early-warning indicator (the windowed Kuramoto order parameter
  climbing above its baseline, robust-z alarm) as a passive monitor — the
  first-moment, order-parameter member of the suite, complementary to the
  critical-slowing-down (second-moment) and transition-entropy (regularisation)
  detectors, and the indicator that carries the leading precursor on a real
  scalp-EEG seizure. It shares the suite's alarm contract.
- `bench/early_warning_leadtime.py` is a fair, matched-false-alarm head-to-head
  between the ordinal-transition-entropy detector and critical slowing down on a
  controlled inertial-vs-overdamped Kuramoto transition, with a falsification
  gate. Each detector reads the observable it is designed for and shares the alarm
  rule, so the comparison isolates the indicator. The tested logic (alarm rule,
  calibration, lead-time evaluation, verdict) is pinned in
  `tests/test_early_warning_leadtime.py`.
- `scpn_phase_orchestrator.assurance.early_warning_evidence` seals any suite
  detector's alarm into a hash-addressed, review-only `EarlyWarningEvidence`
  record: the contributing indicators and their robust z-scores at the alarm
  window, the screened-signal provenance, the claim boundary, and — against a
  caller-supplied ground-truth onset — the honest lead time, including a
  non-positive lead when the alarm was late. `seal_early_warning` is a
  detector-neutral primitive; `seal_critical_slowing_down_alarm`,
  `seal_synchronisation_alarm`, and `seal_transition_entropy_alarm` bridge the
  three suite detectors onto it. This is the assurance envelope the fair
  head-to-head identified as the differentiator once detection proved a commodity.
- `scpn_phase_orchestrator.monitor.ensemble_warning` fuses the detector suite into
  one decision over a shared window grid, with two rules: `weighted` (a weighted
  mean of the members' oriented z-scores against a single scalar threshold, so it
  calibrates continuously to a matched false-alarm rate) and `vote` (an alarm when
  at least `min_votes` members breach their own gate). The fused baseline is the
  widest member's, and both rules require a persistence run; the gain must be shown
  as matched-false-alarm lead time, never a raw detection rate. Three adapters
  (`member_from_critical_slowing_down`, `member_from_synchronisation`,
  `member_from_transition_entropy`) build the aligned member evidence, and
  `assurance.early_warning_evidence.seal_ensemble_alarm` seals a fused alarm —
  pinning every member's native contribution — into an `EarlyWarningEvidence`.
- `scpn_phase_orchestrator.monitor.early_warning_suite` makes the suite
  domain-adaptable: `SuiteObservables` is the neutral phase-observable bundle
  every member reads (per-node phases, their `sin(phase)` projection, and the
  cross-node Kuramoto order parameter), a `DomainObservableAdapter` protocol is a
  domain's bridge from raw signals to that bundle, and `run_early_warning_suite`
  runs the three members and the weighted fusion over the bundle with no knowledge
  of the domain that produced it. `observables_from_phases` derives the projection
  and order parameter so an adapter need only supply per-node phases. A scalp-EEG
  seizure, a grid coherence collapse, and a cardiac arrhythmia are then screened
  by the *same* suite because each is a synchronisation transition in a population
  of coupled oscillators. Pinned on synthetic arrays in
  `tests/test_early_warning_suite.py`.
- `bench/analytic_phase_pipeline.py` is the shared raw-signal to analytic-phase
  pipeline every capstone adapter reuses: a zero-phase Butterworth `bandpass`, the
  per-channel Hilbert `analytic_phase`, and `decimate_analytic_phase` (anti-aliased
  decimation of a *wrapped* phase field via its continuous `sin`/`cos` components,
  reconstructed with `atan2`). Extracted from the scalp-EEG capstone once the
  cardiac adapter needed the same three steps with different parameters. Pinned on
  synthetic tones in `tests/test_analytic_phase_pipeline.py`.
- `bench/early_warning_domain.py` is the domain-neutral matched-false-alarm
  lead-time harness the per-domain capstones share: it segments a recording
  (`slice_observables`, `null_trials`), calibrates each detector to a matched
  false-alarm rate on a no-transition null (`detector_trajectories`,
  `calibrate_detectors`), measures the honest lead of each alarm against an
  annotated onset (`seizure_lead_samples`), seals every alarm or silence
  (`evaluate_seizure`), and reads the detection-count-first verdict
  (`domain_verdict`). It reads only the neutral `SuiteObservables`, so scalp EEG,
  cardiac ECG, and grid PMU capstones reuse it unchanged behind their own
  adapters. Pinned on synthetic observables in `tests/test_early_warning_domain.py`.
- `bench/early_warning_leadtime_eeg.py` is the real scalp-EEG capstone — the
  scalp-EEG adapter onto that shared harness. Its EEG-specific half turns a
  CHB-MIT recording into one decimated analytic-phase field (band-pass 4–30 Hz,
  Hilbert phase, phase-consistent decimation 256→32 Hz) and packages it as an
  `EEGPhaseAdapter` producing the neutral `SuiteObservables`; the segmentation,
  matched-false-alarm calibration, lead measurement, sealing, and verdict are the
  shared harness. Each seizure is scored on a fixed pre-onset segment (a leading
  baseline plus a detection horizon ending at onset) so the baseline is guaranteed
  clean and every alarm is a genuine lead; an onset too early for a clean baseline
  is excluded and reported, never counted as a silent null. The matched false-alarm
  threshold is calibrated over many equal-length interictal null trials, not a
  handful of whole recordings. The gain from fusion is reported as
  matched-false-alarm lead, never a raw detection rate. The raw EDF is
  citation-only and never redistributed; the pipeline, adapter, and EDF ingestion
  are pinned on synthetic arrays in `tests/test_early_warning_leadtime_eeg.py`. EDF
  ingestion needs the optional `eeg` extra (`pip install -e .[eeg]`, pyedflib); its
  tests are gated on that extra, as the suite gates jax and juliacall tests.
- `examples/real_data/chb01_seizures/` is the empirical capstone's sealed
  artefact: the suite and fusion run on the real CHB-MIT chb01 seizures, with an
  `EarlyWarningEvidence` per detector per seizure and an aggregate results record.
  The honest matched-false-alarm result is **sparse detection with no robust
  advantage** — one of six evaluated seizures is led (rising synchronisation and
  the fusion, ≈ 7.4 min before onset on `chb01_04`), critical slowing down and
  transition entropy lead none, and the fusion detects no more seizures than its
  best member; a longer lead on one seizure is not a robust advantage. This is the
  strategy made concrete: detection is a commodity, so the deliverable is the
  auditable sealed evidence, not the lead. `tests/test_chb01_seizure_evidence.py`
  recomputes every seal, pins the leading detection's digest, and guards the
  sparse-detection result; the raw EDF is citation-only and never redistributed.
- `bench/early_warning_leadtime_cardiac.py` is the second-domain capstone — the
  cardiac-ECG adapter onto the shared harness — proving the early-warning design
  is domain-adaptable: the *same* suite and matched-false-alarm harness screen the
  onset of atrial fibrillation in the two-lead surface ECG through nothing but a
  different adapter. `CardiacPhaseAdapter` band-passes 5–20 Hz, takes the per-lead
  Hilbert analytic phase, and decimates 250 → 50 Hz to the neutral bundle; the
  WFDB reader and rhythm-annotation parsing find each `(AFIB` onset and the longest
  sinus stretch for the null. It carries two honest caveats: only two ECG leads
  (a thin oscillator population) and AF onset being a desynchronisation (opposite
  to a seizure's synchronisation rise). Pinned on synthetic arrays and a synthetic
  WFDB record in `tests/test_early_warning_leadtime_cardiac.py`; WFDB ingestion
  needs the optional `cardiac` extra (`pip install -e .[cardiac]`, wfdb), and its
  tests are gated on that extra.
- `examples/real_data/afdb_atrial_fibrillation/` is the cardiac capstone's sealed
  artefact: the suite and fusion run on six real MIT-BIH AFDB onsets, sealed per
  detector per onset. The honest matched-false-alarm result is again **sparse
  detection with no robust advantage** — two of six onsets led (`04043`, `04908`),
  the fusion leading no more onsets than its best single member — mirroring the
  scalp-EEG finding across an independent physiological domain and confirming the
  deliverable is the auditable sealed evidence, not the lead.
  `tests/test_afdb_af_evidence.py` recomputes every seal, pins the two led onsets'
  digests, and guards the sparse-detection result; the raw ECG is citation-only
  and never redistributed.
- The `cardiac` optional dependency extra installs `wfdb` for the cardiac-ECG
  early-warning capstone's WFDB ingestion.
- `bench/early_warning_leadtime_grid.py` is the third-domain capstone — the
  power-grid adapter onto the shared harness — completing the domain-adaptable
  proof across brain, heart, and grid. `GridPhaseAdapter` band-passes the 23
  transmission-bus voltages to the electromechanical mode band (0.2–5 Hz), takes
  the per-bus Hilbert analytic phase, and reads the cross-bus order parameter (a
  genuine 23-node spatial population, and a synchronisation *rise* — the direction
  the suite was built for). The transition is a `gen_trip` scenario whose
  oscillation *grows* between the trip and the annotated `end` (the onset), and the
  false-alarm null is the *damped* `bus_fault` / `branch_trip` scenarios, so the
  calibration asks whether the suite leads a growing instability more often than it
  false-alarms on a stable disturbance. Reads PSML CSV scenarios (`bus_voltages`,
  `oscillation_info`, `oscillation_growth_ratio`, `classify_scenario`,
  `discover_scenarios`). Pinned on synthetic arrays and synthetic PSML-format
  scenarios in `tests/test_early_warning_leadtime_grid.py`.
- `examples/real_data/psml_grid_oscillation/` is the grid capstone's sealed
  artefact: the suite and fusion run on twelve real PSML growing-oscillation
  scenarios, sealed per detector per instability. The honest matched-false-alarm
  result is once more **sparse detection with no robust advantage** — critical
  slowing down (the classical variance rise) leads the most (7 / 12), the fusion no
  more (5 / 12), rising synchronisation none — the same conclusion a third time,
  across an independent physical domain. It is byte-reproducible (two independent
  runs produce identical sealed records, verified by diff).
  `tests/test_psml_grid_evidence.py` recomputes every seal, pins two led
  instabilities' digests, and guards the sparse-detection result; the raw PSML data
  (CC BY 4.0) is citation-only and never redistributed.

### Changed

- Renamed the SSGF `tcbo` observable to `topological_integration`
  (`TopologicalIntegrationObserver`, `is_conscious` → `is_integrated`) across code,
  tests, and docs. The H1 persistent-homology maths is unchanged; the consciousness
  framing is dropped and honest disclaimers kept.
- `bench/early_warning_domain` re-exports `calibrate_score_threshold` from the new
  `scpn_phase_orchestrator.evaluation` package rather than defining its own copy
  (no behaviour change; the calibrator is now the single installable source).
- Documentation aligned with the shipped auditor and recalibrated for honest
  positioning: the docs homepage now surfaces the validated grid niche, the
  at-chance-on-real-data stance, and the auditor; the applications tables mark which
  domain is externally validated versus a scaffold; self-congratulatory superlatives
  were removed from public docs, tests, and code comments; stale references
  (`tcbo`, capability counts) were refreshed.
- `bench/early_warning_domain.calibrate_threshold` now sets each detector's
  matched-false-alarm threshold **continuously** — the quantile of the null
  trajectories' alarm scores (:func:`_null_alarm_score`), the highest threshold at
  which a null still alarms — instead of scanning a fixed `0.25 … 10.0` grid. This
  matches the target false-alarm rate exactly (up to the null resolution) with no
  ceiling: a detector whose nulls need a threshold above the old grid maximum is no
  longer silently clipped to it. `calibrate_detectors` now returns a `Calibration`
  (thresholds plus the achieved false-alarm rate per detector), and each capstone's
  aggregate records `achieved_false_alarm` so the operating point is transparent.
  All three sealed artefacts (`chb01_seizures`, `afdb_atrial_fibrillation`,
  `psml_grid_oscillation`) were regenerated at the exact matched rate and remain
  byte-reproducible; the honest sparse-detection conclusion holds in every domain.
  The grid result is corrected downward — critical slowing down leads 3 / 12, not
  the 7 / 12 the clipped grid over-counted — because its variance-heavy
  damped-disturbance nulls need a threshold far above any bounded grid.
- `bench/competitive_kuramoto.py` is retired as a head-to-head: it compares an
  active SPO supervisor that changes the dynamics against passive SciPy — a
  different-task comparison, not a fair benchmark. It now points to the fair
  early-warning lead-time head-to-head.

## [0.11.0] - 2026-07-04

### Added

- `examples/real_data/iso_ne_case1/` holds the first non-synthetic sealed PRC
  evidence the shipped chain produced: a documented real ISO-NE forced
  oscillation (near 0.27 Hz) adapted with `spo pmu-ieee-adapt` and screened with
  `spo pmu-ringdown`. The sealed `pmu_ringdown_prc_evidence.json` records the
  recovered inter-area modes (0.2753 / 0.2851 Hz flagged), the pre-processing
  controls, and the source digest of the derived series; a README documents the
  citation-only data acquisition (the raw capture is not redistributed) and the
  exact reproduction commands, and `tests/test_iso_ne_case1_real_evidence.py`
  recomputes the content seals and asserts the documented mode is flagged. The
  docs site adds a *Real-Data Case Study: ISO-NE Forced Oscillation* validation
  page presenting the disturbance, the pipeline, the recovered modes, and the
  honest scope limits.
- `scpn_phase_orchestrator.runtime.pmu_ieee_adapter` adapts the wide,
  multi-header PMU concentrator CSV used by phasor measurement units and the
  oscillation-detection literature into the two-column `time_s,frequency_hz`
  series the ringdown screener consumes. It parses the header block by its
  quantity-type row, enumerates the frequency channels with their dropout and
  non-finite counts, selects the dropout-free channel within a plausible band of
  the nominal frequency (breaking ties toward the largest peak-to-peak swing),
  and writes the selected channel with a SHA-256 provenance record linking the
  derived CSV back to the source capture. `spo pmu-ieee-adapt` exposes the path
  and its derived CSV feeds `spo pmu-ringdown` directly.
- Perf-isolated branch-coverage gate: `tools/coverage_guard.py` now parses and
  enforces branch rates (global / per-domain / per-file) alongside line rates,
  failing closed when branch floors are configured against a line-only report;
  a new CI `branch-coverage` lane re-runs the ffi-test selection with
  performance tests deselected and `--cov-branch` enabled, gated by the
  no-decrease floors in `tools/coverage_guard_branch_thresholds.json`;
  `tools/preflight.py --branch-coverage` mirrors the lane locally. The main
  coverage matrix stays line-only because branch instrumentation flips
  host-sensitive wall-clock performance tests.
- `scpn_phase_orchestrator.assurance.report.render_conformity_report` renders an
  assurance-case bundle as a deterministic, human-readable Markdown conformity
  report — a per-standard, clause-by-clause table of conformance status,
  contributing evidence, and rationale, under the regulatory disclaimer and
  anchored to the bundle hash. The certification evidence package now seals the
  rendered report as `conformity_report.md`, and `spo assurance-case --report-out`
  writes it standalone. `render_conformity_report_pdf` and
  `spo assurance-case --report-pdf-out` render the same report as a deterministic,
  dependency-free text PDF (the distributable artefact an assessor files), built on
  the new reusable `scpn_phase_orchestrator.reporting.markdown_to_pdf_bytes` helper.
  Review-only; adds no claim beyond the sealed bundle.
- `scpn_phase_orchestrator.assurance.build_run_evidence` derives audit-stream
  integrity and conformal admission-gate evidence directly from a serialised
  `SimulationResult` record, and `spo assurance-case` / `spo certification-evidence`
  gain `--run-result` to assemble a conformity package from a run summary without
  hand-authoring evidence JSON. It consumes the JSON record (not the runtime
  object) and emits nothing for a surface that did not run.
- The certification evidence package now also seals the rendered
  `conformity_report.pdf` (the filable text PDF) alongside the Markdown report;
  `CertificationEvidencePackage` file contents are now byte payloads and
  `to_files()` returns `dict[str, bytes]`.
- `spo assurance-case` / `spo certification-evidence` gain `--verify-determinism`:
  with `--audit-log`, the logged run is re-executed and a `replay_determinism`
  evidence item recording the deterministic re-execution result is added to the
  bundle, mapping to the reproducibility/robustness clauses.
- `scpn_phase_orchestrator.assurance.build_formal_verification_evidence` maps a
  serialised `FormalVerificationPackage` manifest (the supervisor formal
  exporters' PRISM/TLA/SMT artefact hashes, property library, and non-executing
  checker commands) into a `formal_verification` evidence item, and
  `spo assurance-case` / `spo certification-evidence` gain `--formal-package` to
  attach the formal argument to a conformity bundle. It consumes the JSON manifest
  (not the package object), restates it verbatim, and records which properties were
  posed against which artefacts — never that any checker accepted them.
- `scpn_phase_orchestrator.assurance.build_signed_certification_envelope` /
  `verify_signed_certification_envelope` bind a certification package hash to the
  run's audit-chain tip in a deterministic `SignedCertificationEnvelope`, anchoring
  the package to a specific, replayable, tamper-evident execution and optionally
  carrying a post-quantum ML-DSA seal (FIPS 204) over that tip. `spo
  certification-evidence` gains `--sign-envelope` (writes `signed_envelope.json`
  anchored to `--audit-log`) and `--signing-seed-file` (adds the ML-DSA seal). The
  envelope reuses the existing `runtime.audit_pqc` seal verbatim; the assurance leaf
  only validates and binds.
- `spo evolutionary-policy-dsl-search`, `spo evolutionary-petri-mutation`, and
  `spo evolutionary-topology-mutation` now run the deterministic offline supervisor
  mutation-search grammars from local source artefacts and emit review-only
  candidate bundles. The commands surface the existing
  `supervisor.evolutionary_policy_dsl`, `supervisor.evolutionary_petri_grammar`,
  and `supervisor.evolutionary_topology_grammar` searches without actuating,
  merging, hot-patching, or executing any mutated candidate.
- `spo federated-dp-noise-service-preflight` now turns a DP-noise request JSON and a
  deployment declaration JSON into deterministic request/response manifests and a
  non-actuating deployment readiness bundle. Missing deployment prerequisites are
  reported as a not-ready readiness verdict; only malformed inputs fail closed. The
  command validates the existing supervisor DP noise-service surface without opening
  sockets or permitting live DP noise-service execution.
- `spo federated-secure-aggregation-preflight` now turns federated node-commitment
  JSONL and a deployment declaration JSON into the deterministic secure-aggregation
  manifest, a custody/quorum deployment preflight, and a non-actuating preflight
  bundle. The command validates the existing supervisor secure-aggregation surface
  without opening sockets or permitting live secure-aggregation execution.
- `spo federated-transport-preflight` now turns federated node-update JSONL and a
  transport declaration JSON into signed/hash-linked envelopes, a replay ledger,
  and a deterministic non-actuating deployment preflight bundle. The command
  validates the existing supervisor federated-transport surface without opening
  sockets or permitting live transport execution.
- `SupervisorPolicy` now accepts an optional `PolicyCBFAdmissionGate` that
  constrains matched control proposals through verified neural CBF filters before
  returning actions. Each admission emits a deterministic audit record with CBF
  filter/certificate digests and an SMT-LIB artefact hash for the scalar
  admission constraint; default runtime behaviour remains unchanged unless a
  deployment supplies a verified gate.
- Optional Rust supervisor backend readiness auditing now validates the
  `spo_kernel`/`spo-supervisor` PyO3 surface through
  `audit_rust_supervisor_backend()` and reports a separate `rust-supervisor`
  optional backend in `spo doctor`. The probe checks required supervisor FFI
  symbols and deterministic, non-actuating regime/boundary/coherence smoke
  behavior while keeping the Python supervisor as the default live-control path.
- `spo formal-export --export policy-smt` now emits deterministic SMT-LIB v2
  feasibility models for supervisor policy rules, with real-valued metric and
  regime inputs, bounded rule-fire counters, rule/action predicates, and a
  final `check-sat` envelope for Z3. Formal package export now includes the
  generated `policy_smt` artifact and a non-executing Z3 command/readiness
  record alongside PRISM/TLA evidence.
- `spo certification-evidence` now assembles a deterministic standards-shaped
  review package around the existing assurance-case bundle. It writes
  `manifest.json`, `assurance_bundle.json`, and `test_vectors.json`, refuses
  non-empty output directories, seals package files with SHA-256 digests, and
  keeps the output explicitly review-only.
- The `spo-wasm` browser playground now has deterministic scenario presets for
  weak coupling drift, the critical transition, strong synchronisation, and wide
  frequency dispersion. The DOM-free helper module exposes validated
  `scenarioOptions` and `scenarioParams` helpers, with Node and pytest coverage
  keeping the HTML, helper catalogue, and `WasmEngine` integration aligned.
- The hosted GitHub Pages `/demo/` playground now uses the current `WasmEngine`
  class API instead of the removed free-function WASM API. The Docs workflow
  generates the `docs/wasm-pkg/` bundle before publishing, the hosted helper
  mirrors the source playground helper, and the playground test suite now guards
  both source and hosted surfaces.

### Fixed

- PMU ringdown PRC screening (`runtime.pmu_ringdown.screen_pmu_ringdown_csv`,
  `spo pmu-ringdown`) now recovers real oscillation modes from operator
  captures. The deviation signal is mean-detrended so the operating-point
  offset is not fit as a dominant 0 Hz mode that buries the electromechanical
  swing; timestamp uniformity is measured against the best-fit uniform grid so
  decimal-rounded operator timestamps are accepted; `analysis_rate_hz` provides
  anti-alias block-mean decimation with a `max_analysis_samples` ceiling that
  fails closed rather than making the estimate intractable; and the default
  model order is bounded so a noisy signal does not fragment into spurious
  modes. The command gains `--detrend` and `--analysis-rate-hz`, and the sealed
  record adds the detrend mode plus the post-decimation analysis rate and
  sample count. Validated on a documented real inter-area oscillation event.
- `tests/test_itpc_bridge_paths.py` failed-subprocess test grants the execute
  bit to its fake Mojo artefact: the hardened runtime probe rejects
  non-executable artefacts before the subprocess path, so the test never
  reached the non-zero-exit surface it targets.
- `TestNeurocoreBridgeScaleTiming` now carries the `performance` marker: its
  per-step wall-clock budgets are host-sensitive and flip under branch
  instrumentation or machine load, so perf-isolated lanes deselect the class.
- Source-tree imports now expose the same `__version__` as `pyproject.toml`, and
  the version-sync guard checks the package constant alongside `pyproject.toml`,
  `CITATION.cff`, and `spo-kernel/Cargo.toml`.
- `.gitignore` now covers root-level `TODO` scratch files and `node_modules/`
  build trees.

### Security

- DSSE/provenance round-trip tests now assert the exact SLSA predicate type
  instead of using URL-prefix substring checks, resolving the CodeQL
  incomplete-URL-substring-sanitisation alerts in those tests.
- CI test and FFI lanes now deselect host-sensitive `performance` tests, the
  Lyapunov wall-clock guard carries the `performance` marker, and Windows doc
  contract tests read UTF-8 Markdown explicitly instead of relying on the
  platform default codec.

## [0.10.0] - 2026-06-25

### Security

- Raised dependency security floors so no resolvable version is vulnerable:
  `starlette` ≥ 1.3.1 (`requirements.txt` + the `queuewaves`/`dev` extras),
  `jupyterlab` ≥ 4.5.9, and new floors `jupyter-server` ≥ 2.20.0, `tornado` ≥
  6.5.7, `bleach` ≥ 6.4.0 (`notebook` extra), `msgpack` ≥ 1.2.1 (`dev` extra).
  These are development/notebook-scope tools; the lockfiles already pinned the
  patched versions, so the floors only tighten the declared ranges.
- Upgraded transitive development dependencies in the Python 3.11, Python 3.13,
  and Windows-FFI lockfiles: `jupyter-server` 2.18.0 → 2.20.0 and `bleach` 6.3.0 →
  6.4.0 in all four, plus `cryptography` 47.0.0 → 49.0.0 and `tornado` 6.5.6 →
  6.5.7 in the two Windows-FFI lockfiles. The primary `dev-lock.txt` already
  carried the patched versions. The Windows-FFI lockfiles keep their Unix-only
  exclusions (no `uvloop`).

### Changed

- The domainpack gallery now opens with a **⭐ try these first** guide and badges
  the three recommended starting packs (`power_grid` and `neuroscience_eeg`, each
  one `spo quickstart` command, plus the minimal-spec `minimal_domain`) so a new
  user has an obvious entry point into the 36-pack catalogue, which is searchable
  from the docs search box.
- Documented `experiments/`, `fuzzers/` and `bench/` as an explicit experimental
  tier: each now carries a README stating that it is not part of the supported
  `scpn_phase_orchestrator` API, is outside the test (`testpaths = ["tests"]`) and
  coverage (`source = ["scpn_phase_orchestrator"]`) scope, is held to relaxed
  linting, and carries no stability or correctness guarantee. This makes the
  already-implicit boundary explicit so the exploratory scripts, fuzzing
  harnesses, and benchmark instruments are not mistaken for supported surface.
- The Rust `spo_kernel` extension is now built as an abi3 stable-ABI wheel
  (`pyo3/abi3-py310`): a single `cp310-abi3` wheel per platform loads on CPython
  3.10+ instead of one wheel per Python version, so the release matrix and
  download surface shrink. The build is unchanged for `cargo test`
  (`--no-default-features`); verified that the abi3 wheel imports and the Rust
  Koopman backend runs on a newer interpreter than its 3.10 floor.

### Added

- Neural-supervisor-to-candidate bridge (`nn.supervisor.candidate_bridge`):
  `supervisor_policy_to_candidate` runs a differentiable supervisor policy
  deterministically and maps its recommendation onto a `KnobPolicyCandidate`, so
  a learned policy feeds the same review-only evidence pipeline as an offline
  replay search. The mapping is by control meaning — the supervisor's global
  coupling delta moves `K`, its damping delta moves `zeta`, and its per-layer
  coupling deltas become `channel_weights` — applied relative to a base candidate
  whose `alpha`, `Psi`, and `cross_channel_gains` are carried through unchanged.
  The bridge actuates nothing. Closes the auditable RL supervisor candidate track.
- `spo supervisor-candidate` CLI command: reads a JSON scenario (candidate,
  baseline, incumbent, observations, constraints, safety tier, numeric
  provenance), scores the candidate with the model-free reward over the
  representative observation, assembles the sealed
  `studio.supervisor_candidate.v1` bundle, prints a summary (reward delta, safe
  and improved flags, evidence kind, the top-attributed knob), and optionally
  writes the full record as JSON. It actuates nothing.
- Auditable supervisor-candidate bundle (`autotune.supervisor_candidate`):
  `build_supervisor_candidate_bundle` glues a candidate's reward report, its
  per-knob attribution, its safety certificate, and a lightweight comparison
  against the incumbent into one sealed, review-only `studio.supervisor_candidate.v1`
  record, stamped with the numeric provenance (active backend and parity
  tolerance) and the safety tier and content-addressed by a canonical-JSON
  SHA-256 seal. A `safe_and_improved` flag gives a reviewer a single gate. The
  bundle is evidence, not an action — it proposes and actuates nothing. The third
  slice of the auditable RL supervisor candidate track.
- Candidate safety certificate for autotune candidates
  (`autotune.candidate_safety_certificate`): `certify_candidate_safety` binds a
  candidate to a control-barrier function over the states it visited in replay
  (worst `h(x)` margin and the count of safe-set violations), to the
  Lyapunov/STL/safety-cost bounds of a `SafetyConstraintConfig` (a required
  constraint with missing evidence fails closed), and to an optional
  forward-invariance `BarrierCertificate`. When the verification covers the
  replay the evidence is reported as formally proven, otherwise as a measured
  replay margin — kept as distinct modalities, not grades. The certificate is
  content-addressed (canonical-JSON SHA-256) and actuates nothing. The second
  slice of the auditable RL supervisor candidate track.
- Per-knob attribution for autotune candidates (`autotune.knob_attribution`):
  `attribute_knob_policy` credits each knob that differs between a candidate and a
  baseline with its Shapley contribution to the total reward and to every reward
  component, plus its leave-one-out marginal — answering *why this knob* rather
  than only *how good overall*. Shapley values are exact over all coalitions for a
  small number of active knobs and deterministically Monte-Carlo sampled with a
  reported standard error above a threshold; the value function is caller-supplied
  (a fixed-observation reward, a replay evaluator, or any scorer), and the module
  actuates nothing. The first slice of the auditable RL supervisor candidate
  track.
- Architecture-decisions document (`docs/architecture_decisions.md`): records the
  major architectural decisions and their rationale — the four enforced product
  tiers, review-only actuation, the fastest-first parity-gated polyglot chain,
  optional heavy dependencies with deterministic fallbacks, the cited
  Koopman→MPC→assurance dVOC chain, evidence-as-product, the two safety tiers, the
  machine-checked public API, the two build backends with the abi3 wheel, and the
  environment-aware coverage gate — so a new contributor understands why the code
  is shaped this way, not just what it does.
- Hard security scan for `spo validate` (`binding.security_scan` +
  `spo validate --security --hard`): in addition to the spec-level security pass,
  `--hard` statically scans the domainpack's Python scenarios and YAML
  configuration for the patterns that let an untrusted domainpack run arbitrary
  code — dynamic evaluation (`eval` / `exec`), insecure deserialisation
  (`pickle.load`), unsafe YAML deep loads (`yaml.load` without a safe loader or
  `!!python/` tags), and shell command execution — and reports each match with
  its file, line and category. The scan is review-only: it never edits, executes
  or imports the scanned files, so it is safe to run on a domainpack of unknown
  provenance.
- Grounded LLM operator copilot (`reporting.operator_copilot`): turns an
  `ExplainabilityReport` into a question-answering surface for a control-room
  operator. It renders the audit evidence — regime distribution, transitions,
  every control action with its recorded reason and evidence, the metric summary
  — into the prompt and instructs the model to answer only from that evidence and
  to decline when it is silent, so the model explains and locates what the audit
  records rather than inventing control history or recommending actuation. The
  model is any `complete(prompt) -> str` provider (a local HTTP model, or a stub
  for tests), so no network backend is imposed and the prompt is fully testable.
- FMI 3.0 co-simulation export of the Koopman MPC
  (`adapters.fmi_cosimulation`): wraps the controller as an FMI 3.0
  co-simulation slave so a simulation master (Dymola, OpenModelica, FMPy) can
  drive the SPO controller as a block — set the measured state and set point,
  call `do_step`, read back the proposed control. The slave, the
  `modelDescription.xml` generator and the `.fmu` packager are pure NumPy and
  emit a conformant FMI 3.0 model interface; loading inside a third-party FMI
  tool additionally needs the C-ABI binary shim from a separate toolchain. The
  slave reproduces the wrapped controller's control exactly. The reverse import
  direction is `cosimulate`, a co-simulation master that drives the controller
  slave against a plant supplied as a step callable, closing the loop (an
  external plant FMU plugs in by wrapping its FMI runtime such as `fmpy` as that
  callable); on a coupled linear oscillator the master damps the plant.
- Learned phase-autoencoder Koopman observables (`monitor.phase_koopman`): a
  trained phase autoencoder (frozen to the pure-NumPy `oscillators.phase_reduction`
  evaluator) is used as the Koopman observable map, so the EDMD fit and the
  condensed Koopman MPC operate in the learned coordinate where a nonlinear
  oscillator's dynamics are close to linear. `LearnedKoopmanDictionary` satisfies
  the new `KoopmanObservables` protocol (which both the analytic dictionaries and
  the learned map fulfil), and the state-inclusive lift keeps state reconstruction
  exact; on a controlled Stuart–Landau oscillator the learned observables yield a
  predictor competitive with the identity dictionary, typically cutting the
  multi-step state-prediction error (RMSE ratio 0.58–0.88 across seeds). No JAX on
  the control path.
- Closed-loop Koopman-MPC oscillation damping (`runtime.dvoc_oscillation_damping` +
  `spo koopman-mpc`): an underdamped oscillator rings down and the matrix-pencil
  estimator plus the NERC PRC screener flag its poorly-damped mode; an
  EDMD-with-control Koopman predictor is fitted and driven in closed loop by the
  Koopman MPC; the controlled ringdown is re-screened and the weakest mode is
  better damped. The result carries both hash-sealed PRC evidence records, so the
  damping improvement is auditable end to end. This closes the dVOC
  monitor→model→control→assurance chain; it is review-only and offline.
- Model-free phase reduction. `nn.phase_autoencoder` learns the asymptotic
  phase, isochrons and phase-sensitivity function of a limit-cycle oscillator
  from state time series (Yawata, Fukami, Taira & Nakao 2024): a JAX/equinox
  encoder maps the state to a unit-circle latent that evolves by an
  exactly-linear normal-form flow with learnable frequency and decay, trained
  against a four-term loss. The trained weights are extracted to the new
  pure-NumPy `oscillators.phase_reduction` evaluator, which reproduces the
  asymptotic phase and the phase response curve `Z(θ)` with no JAX on the
  control path; the analytic `Z(θ)` matches a finite-difference gradient to
  ~1e-10 and on Stuart–Landau data training recovers the true frequency.
- One-command golden-path demo (`spo quickstart power`): validates, runs,
  replays (audit hash-chain verification) and reports an end-to-end orchestration
  on a bundled research-tier power-grid binding, composing the existing
  validate/run/replay/report APIs. The bundled binding is research-tier so the
  local runtime may execute it; the production `power_grid` domainpack still
  requires the formal-export pipeline. The fastest path from install to a real
  result.
- Review-only Koopman model-predictive controller (`actuation.koopman_mpc`):
  builds the condensed convex quadratic programme of a fitted Koopman predictor
  (Korda & Mezić 2018, eq. 24) over a finite horizon with output tracking, input
  effort, actuator bounds and optional move limits, and returns a content-hashed
  `KoopmanMPCDecision` whose first input is handed to the safety envelope. The
  quadratic programme is solved by a deterministic operator-splitting (ADMM) QP
  floor with adaptive step sizing (the OSQP algorithm of Stellato et al. 2020),
  with an optional `osqp` backend (the `mpc` extra) held to the floor by a
  parity gate. It composes with the foundation-model governor and the control
  barrier filter.
- Koopman EDMD-with-control linear predictor (`monitor.koopman_edmd`): fits a
  data-driven linear model `z_{k+1}=Az_k+Bu_k`, `x̂=Cz_k` of a nonlinear
  controlled system (Korda & Mezić 2018) from snapshot triples through
  Tikhonov-regularised least squares, with identity / polynomial / RBF /
  phase-Fourier observable dictionaries and a frozen `KoopmanPredictor` carrying
  `(A, B, C)`. The least-squares solve runs on the five-language backend chain
  (Rust, Mojo, Julia, Go, Python) at machine-precision cross-backend parity. It
  is the model layer feeding the convex Koopman-MPC controller.
- Foundation-model actuation governor (`actuation.foundation_model_governor`):
  `FoundationModelGovernor.govern` admits an externally-proposed (e.g.
  foundation-model) scalar control only after running it through SPO's safety
  envelope — actuator bounds, a rate limit, an optional Control Barrier Function
  projection (flagging `h(x) < 0`), and named safety predicates that veto — and
  seals each outcome into a content-addressed `GovernorDecision`
  (`admitted` / `constrained` / `rejected`, with the applied stages and
  violations). It competes on governance, not prediction, and is review-only: it
  returns a safe action and an audited decision, never actuating a plant.
- NERC PRC oscillation-monitoring compliance evidence (`assurance.prc_oscillation`):
  `screen_oscillation_modes` screens the damping ratios of detected modes against
  the oscillation-monitoring practice underlying NERC PRC-028 / the proposed
  PRC-030 (undamped and poorly-damped modes are flagged) and seals the result into
  a content-addressed, review-only `PRCOscillationEvidence` record. The capture
  timestamp is caller-supplied so the record is deterministic; it is a technical
  evidence-mapping aid, not a legal conformity assessment, and never actuates.
- Modal participation and damping controllability (`monitor.modal_participation`):
  the model-based companion to the oscillation-mode estimator.
  `phase_network_jacobian` builds the Sakaguchi–Kuramoto small-signal Jacobian at
  an operating point, and `analyse_network_modes` eigen-decomposes any
  continuous-time state matrix into modes carrying frequency, damping ratio, mode
  shape, participation factors (Pérez-Arriaga, Verghese & Schweppe 1982), and
  per-input modal controllability (Kundur 1994). It answers which oscillators
  swing in a poorly-damped inter-area mode and which actuator damps it best;
  conjugate pairs report one non-negative-frequency mode, and a defective state
  matrix is rejected. Diagnostic only.
- Inter-area oscillation mode estimator (`monitor.oscillation_modes`): the
  matrix-pencil method (Hua & Sarkar 1990) recovers the damped-sinusoid modes of
  a grid ringdown — frequency, damping ratio, amplitude, and phase per mode — and
  flags modes whose damping ratio falls below a screening threshold
  (`DEFAULT_DAMPING_THRESHOLD = 0.03`, NERC PRC-028). Conjugate pairs merge into
  one positive-frequency mode; unstable modes report a negative damping ratio.
  Diagnostic only.
- Verified neural Control Barrier Function safety filter
  (`actuation.control_barrier`): a barrier `h(x) ≥ 0` defines a safe set and the
  filter admits the supervisor action closest to its proposal that still
  satisfies the discrete-time CBF condition — an analytic projection onto a
  state-dependent half-space plus an actuator-bounds clip, strictly stronger than
  a fixed clamp. `NeuralBarrier` is a pure-NumPy ReLU network (value, reverse-mode
  gradient, sound interval-bound-propagation bounds); `verify_forward_invariance`
  returns a sound `BarrierCertificate` (IBP over a state-box partition, never a
  false guarantee). Review-only: it shapes a proposed action, never actuates.
- Post-quantum seal over the audit hash chain (`runtime.audit_pqc`):
  `seal_audit_log` signs the chain tip (the SHA-256 commitment to the whole log)
  with ML-DSA (FIPS 204, via `cryptography`), and `verify_audit_log_seal`
  rejects the seal if the log's tip or record count changed after sealing. This
  is an additive, publicly verifiable, post-quantum complement to the existing
  symmetric HMAC record signing — it does not change the HMAC flow. ML-DSA-65 is
  the default (ML-DSA-44/87 selectable); the seal records its algorithm so
  SLH-DSA (FIPS 205) can be added later without breaking existing seals.
- Deterministic (bounded-jitter, hard-deadline) execution mode
  (`runtime.deterministic`): `run_deterministic_loop` drives any per-step
  callable against a fixed period on the monotonic clock, times each step
  against a worst-case execution-time budget (recording or, under
  `miss_policy='abort'`, raising on a deadline miss), and freezes and disables
  the cyclic garbage collector for the hot path so GC pauses leave the jitter
  budget. Returns an `ExecutionTimingReport` with per-step latencies and jitters
  plus mean / max / p99 latency, max absolute jitter, and deadline-miss counts.
  Timing-only and non-actuating.
- Ordinal-pattern transition entropy monitor (`monitor.opt_entropy`,
  `monitor.explosive_sync`): Bandt–Pompe ordinal patterns and the normalised
  Shannon entropy of the consecutive-pattern transition distribution, with a
  five-language backend chain (Rust, Mojo, Julia, Go, Python) at bit-exact
  parity. `explosive_sync_warning` slides this entropy across a multi-node
  signal and raises an early warning when it collapses ahead of a first-order
  (explosive) synchronisation onset, where variance / autocorrelation
  indicators react late. Review-only: it emits a warning record, never actuates.
- Supply-chain provenance for released artefacts, signed keylessly through
  sigstore: PyPI wheels and sdist use PEP 740 attestations; the GitHub-release
  sdist and CycloneDX SBOM are attested with `actions/attest-build-provenance`;
  the container image is pushed with BuildKit provenance and SBOM attestations,
  attested, and signed with cosign. Verification commands are in `SECURITY.md`.
- Conformal twin-confidence admission gate (`monitor.twin_conformal_gate`): turns
  the twin-confidence score into a coverage-valid admit/flag gate. From a nominal
  calibration window it learns a distribution-free threshold on the composite
  z-deviation (target `1 − alpha` coverage) and adapts it online by Adaptive
  Conformal Inference (Gibbs & Candès, 2021), optionally conditioned per detected
  regime. Review-only: a flagged tick signals the twin drifted beyond its
  calibrated band and autonomy should narrow.
- Chaos-engineering resilience injection (`runtime.chaos`, `spo chaos`): inject
  non-actuating faults — coupling drops, frequency drift, sensor noise, and drive
  dropout — into a controlled simulation via the `scenario_hook` boundary, then
  score recovery time, peak coherence drop, stability-margin erosion, and final
  deviation by comparing the nominal and perturbed order-parameter trajectories.
  Review-only; the heavy compute reuses the existing multi-language UPDE engine.
- Online digital-twin confidence scoring (`monitor.twin_confidence`): a
  review-only health observable that turns model–observation disagreement into a
  calibrated confidence in `[0, 1]` plus an operator status, from a phase
  Jensen–Shannon divergence and an order-parameter Wasserstein-1 distance. Ships
  the fastest-first polyglot divergence kernel (Rust, Mojo, Julia, Go, NumPy)
  with bit-exact Rust/Julia/Go parity and a documented `1e-8` Mojo
  text-protocol budget, a calibrator with normal-quantile operating bands, a
  composite-z confidence map, deterministic audit records, multi-angle algorithm
  / parity / stability tests, a Python dispatcher benchmark plus a Rust criterion
  benchmark, and an API reference page.
- Interactive WASM Kuramoto playground (`spo-kernel/crates/spo-wasm/example`):
  the console demo is replaced by a browser simulator with sliders for the
  oscillator count, coupling, time step, and frequency spread, a live phase-ring
  and mean-field canvas, and an order-parameter time series, driven by the
  `WasmEngine` class. Page logic is factored into a pure `simulation.mjs` helper
  module with a `node --test` suite (covering the helpers and a WASM
  synchronisation cross-check) bridged into the Python test run.
- MQTT edge bridge (`adapters.mqtt_bridge`, `mqtt` extra): read-only ingestion of
  edge/IoT sensor measurements from MQTT topics, decoding raw or JSON payloads and
  mapping each topic's sampled waveform to a physical-channel phase state via the
  Hilbert transform. Config, decoding, ingestion, and extraction work without a
  broker; `collect_live` subscribes through `paho-mqtt`. Extends the real-time
  edge-bridge track (ROS2/MQTT/OPC-UA).
- OPC-UA SCADA bridge (`adapters.opcua_bridge`, `opcua` extra): read-only
  ingestion of industrial process tags (temperatures, pressures, flow rates)
  from an OPC-UA server, mapped to physical-channel phase states via the Hilbert
  transform. `OpcUaTag` / `OpcUaBridgeConfig` validate the endpoint and tag
  mapping; `extract_phases` and `collect_samples` work without a network
  dependency, and `read_live` / `collect_live` read from a connected `asyncua`
  client. Closes the OPC-UA adapter request (issue #27).
- Twin-confidence operator surfaces: a `TwinConfidenceSummary` aggregate and
  Prometheus renderer, a `RuntimeObservability.twin_confidence_prometheus_text`
  exporter, and the `spo twin-confidence` CLI command that scores a JSONL
  observation stream against a calibrated baseline with human / JSON / Prometheus
  output and a `--fail-on-critical` gate.

### Repository hygiene

- Version bumped to 0.10.0 across package metadata, citation metadata, the Rust
  workspace, public release docs, and generated capability inventory.
- Enabled strict mypy (`[tool.mypy] strict = true`) and parametrised the
  generic annotations it surfaced across the runtime, binding, adapter,
  reporting, and autotune modules; the package type-checks clean over 502
  source files.
- Adopted NumPy-convention docstrings (ruff `D`) on the public library
  surface under `src/`, with the docstring gate scoped away from tests,
  scripts, benchmarks, vertical packs, fuzz harnesses, examples, and
  notebooks.

## [0.9.0] - 2026-06-15

### Added

- Fastest-first polyglot compute chain (Rust, Mojo, Julia, Go, Python) with
  per-backend parity gates registered in the aggregate reference suite for
  time-delayed Kuramoto integration, time-series Williams-Beer PID
  decomposition, combinatorial Hodge decomposition, and E/I-balance
  interaction typing.
- Plain-language introduction on the README and documentation landing page
  covering the problem, cross-domain applications, and value ahead of the
  technical and evidence boundaries.

### Changed

- E/I balance now resolves into the four EI-Kuramoto interaction types.
- Williams-Beer PID rebuilt as a time-series redundancy and synergy estimator
  over a phase history, replacing the constant-target formulation that returned
  zero for all inputs.
- Hodge analysis replaced with a true combinatorial Hodge decomposition across
  the full polyglot chain.
- Version bumped to 0.9.0 across package metadata, the Rust workspace, the
  citation file, and the generated capability inventory.

### Fixed

- Swarmalator coupling uses the canonical OHS inverse-distance repulsion across
  the full polyglot chain.
- Winding-number phase increments wrap to the documented (-pi, pi] interval.
- Poincare phase-section interpolation corrected and covered by a polyglot
  parity gate.

## [0.8.0] - 2026-06-05

### Added

- Released the completed PHA-C formal-acceptance boundary across the public
  documentation, package metadata, generated capability inventory, reference
  benchmark snapshot, and release-readiness notes.

- Added acceptance kinematic-equation provenance to
  `PHACKinematicProofObligation` and the PHA-C acceptance benchmark gate so
  Lean-facing formal manifests must remain bound to verified final-position,
  maximum-velocity, and path-length replay evidence.
- Added explicit final-position, maximum-velocity, and path-length equation
  replay to `PHACAcceptanceRecord` and the PHA-C acceptance benchmark gate so
  aggregate acceptance must preserve the moving-frame kinematic summary
  equations before Rust, Go, Julia, Mojo, or Python rows can pass.
- Added explicit final-position, maximum-velocity, and path-length equation
  replay to the PHA-C moving-frame benchmark gate so kinematic summaries must
  derive from the row-major velocity schedule before acceptance passes.
- Added explicit signed-margin equation replay to the PHA-C merge-window
  benchmark gate so phase and spatial lock margins must equal tolerance minus
  dispersion before merge-window acceptance passes.
- Added explicit signed-margin equation replay to the PHA-C handoff verifier
  and polyglot benchmark gate so per-sample phase and spatial margins must
  equal tolerance minus dispersion before handoff acceptance passes.
- Added explicit signed-margin equation replay to the PHA-C event-timeline
  verifier and polyglot benchmark gate so trajectory-level phase and spatial
  margins must equal tolerance minus maximum dispersion before timeline
  acceptance passes.
- Added explicit signed-margin equation replay to the PHA-C acceptance
  verifier and polyglot benchmark gate so phase and spatial safety margins must
  equal tolerance minus maximum dispersion before acceptance passes.
- Added explicit `phase_budget_discharged` replay to
  `PHACKinematicProofObligation` and PHA-C acceptance benchmarks so Lean
  phase-budget theorem metadata must agree with the fixed-point certificate
  arithmetic.
- Added Lean `PhaseBudgetBounds` for PHA-C fixed-point phase-lock budgets,
  including theorem metadata in `PHACKinematicProofObligation`, smoke proof
  coverage, benchmark acceptance fields, and API documentation updates.
- Added explicit predictive phase-drift slack to
  `PHACKinematicProofObligation`, including fixed-point phase-budget
  provenance, fail-closed verifier checks, module-specific tests, PHA-C
  benchmark acceptance fields, and API documentation updates.
- Added explicit predictive coupling-residual slack to
  `PHACKinematicProofObligation`, including fixed-point residual-bound
  provenance, fail-closed verifier checks, module-specific tests, and PHA-C
  documentation updates.
- Added `SPOFormal.Continuous` for PHA-C fixed-point continuous-envelope
  certificates, including horizon-drive sampling, Python manifest fields,
  benchmark row propagation, proof-gate integration, and API documentation.
- Added sampled continuous-rate evidence to the PHA-C runtime-to-Lean
  kinematic proof bridge, including fixed-point time-step fields,
  per-second velocity and residual rate bounds, Lean
  `SampledRateKinematicBounds` smoke proofs, benchmark acceptance fields,
  module-specific tests, API docs, README, roadmap, and performance-guide
  updates.
- Generalised the PHA-C runtime-to-Lean kinematic proof bridge from the
  zero-gain replay certificate to the finite-horizon Gronwall
  `budget_certificate_discharges_budget` theorem, including non-zero
  Lipschitz-gain manifest fields, trace hashing, Lean smoke proofs,
  benchmark acceptance fields, module-specific tests, API docs, README, and
  performance-guide updates.
- Added `PHACKinematicProofObligation` as the runtime-to-Lean PHA-C formal
  bridge, including fixed-point `KinematicBounds` manifest hashing, lazy UPDE
  exports, Lean `zeroGainCertificate` theorem discharge, benchmark acceptance
  fields, module-specific tests, API docs, roadmap, README, and benchmark
  snapshot integration.
- Added signed PHA-C moving-frame kinematic residual evidence across
  `MovingFrameUPDEEngine`, `moving_frame_run(...)`, the end-to-end acceptance
  record, Rust/Go/Julia/Mojo source-contract validation, benchmark thresholds,
  module-specific tests, API docs, roadmap, README, and benchmark snapshots.
- Added signed PHA-C merge-window safety margins across `MergeReport`,
  handoff, event timeline, and end-to-end acceptance records, with replay
  verifiers, Rust/Go/Julia/Mojo source-contract parity checks, benchmark
  acceptance fields, module-specific tests, API docs, roadmap, and README
  updates.
- Added PHA-C hash-replay verifiers for handoff, event-timeline, and
  end-to-end acceptance records, wired them through the Rust/Go/Julia/Mojo
  source-contract validation helpers, benchmark acceptance thresholds, module
  tests, public API exports, and documentation.
- Added explicit source-contract versus native-kernel provenance to PHA-C
  handoff, timeline, and acceptance benchmark records so Rust/Go/Julia/Mojo
  adapters cannot be mistaken for native execution until reviewed kernels land.
- Added a PHA-C end-to-end acceptance gate that spans spatial modulation,
  Doppler correction, moving-frame propagation, merge-window timeline
  conversion, deterministic schedule/trajectory/hash evidence, Rust/Go/Julia/Mojo
  source-contract parity adapters, aggregate PHA-C subgate benchmark evidence,
  module-specific tests, public API documentation, and a dedicated
  local-regression benchmark snapshot with canonical reference-suite inclusion.
- Added PHA-C event timeline records that consume moving-frame phase/position
  trajectories through the handoff contract, report first lock, lock losses,
  reset counts, tolerance-profile provenance, deterministic trajectory hashes,
  Rust/Go/Julia/Mojo source-contract parity adapters, module-specific tests,
  public API documentation, and a dedicated local-regression benchmark snapshot.
- Added PHA-C event/state handoff records that bind moving-frame phase/position
  samples to merge-window lock evidence, Kuramoto order-parameter evidence,
  source-chain hashes, a fixed non-actuating claim boundary, Rust/Go/Julia/Mojo
  source-contract parity adapters, module-specific tests, public API
  documentation, and a dedicated local-regression benchmark snapshot.
- Added PHA-C merge-window tolerance profiles for the reviewed 1x baseline,
  3x buffer, and 5x review envelopes, including handoff provenance, Rust source
  coverage, module-specific tests, benchmark gates, and public API
  documentation.
- Added PHA-C.4 `MergeWindowMonitor` support for joint wrapped-phase and axial
  spatial merge detection, including consecutive-sample lock evidence,
  Rust/Go/Julia/Mojo source-contract surfaces, module-specific tests, public
  API documentation, and a polyglot benchmark gate.
- Added PHA-C.6 Lean 4 kinematic safety templates for finite-horizon
  fixed-point relative-distance bounds, including a discrete Gronwall-style
  budget proof, zero-gain merge-window invariant, Boolean phase-plus-spatial
  lock mirror, smoke instantiation, proof-gate integration, and public
  documentation.

### Security

- Raised the FastAPI/Starlette deployment floor so QueueWaves-style services
  require Starlette `>=1.0.1`, which includes the Host-header validation fix
  for GHSA-86qp-5c8j-p5mr.

## [0.6.6] - 2026-06-04

### Added

- Added PHA-C.3 `MovingFrameUPDEEngine` support for joint phase and axial-position UPDE runs, including distance-modulated coupling, Doppler-corrected moving-frame schedules, collision/crossing predicates, Rust/Go/Julia/Mojo source surfaces, module-specific merger coverage, and a polyglot benchmark gate.
- Added PHA-C.2 `DopplerEngine` support for velocity-corrected UPDE runs, including scalar/vector velocity handling, Rust/Go/Julia/Mojo schedule source surfaces, module-specific tests, Mach-1 counter-propagating lock coverage, and a polyglot benchmark gate.
- Added PHA-C.5 time-varying `omega(t)` support for `UPDEEngine`, including configured fixed or callable frequencies, schedule-resolved backend dispatch, Rust/Go/Julia/Mojo schedule entry points, module-specific tests, and a polyglot benchmark gate.
- Added `SpatialCouplingModulator` and `spatial_modulate` as the PHA-C.1 spatial coupling surface, including Euclidean distance kernels, analytic Jacobians, Rust/Go/Julia/Mojo adapter contracts, and a polyglot benchmark gate.

- Added Lyapunov/STL/safety-cost constrained replay acceptance for
  RL/autotune policy proposals, including audit serialisation, learner-wrapper
  forwarding, reference-suite gates, and public API documentation.
- Added deterministic formal runtime-control certificates that bind package
  hashes, checker readiness, reviewed checker results, and finite runtime
  bounds into non-actuating fail-closed audit records.
- Added a fractal-dimension polyglot benchmark gate that records
  Rust/Mojo/Julia/Go/Python full-pairs correlation-integral parity,
  monotonicity, unit-interval bounds, and Kaplan-Yorke parity in the
  reference-suite snapshot.
- Added Strogatz/Acebrón Kuramoto reference acceptance fields for bounded
  coherence, zero self-coupling, and the exact two-oscillator locked phase-lag
  law in the reference-suite snapshot.
- Added Stuart-Landau/Pikovsky reference acceptance fields for Hopf
  limit-cycle radius convergence, subcritical amplitude decay, zero
  self-coupling, and wrapped phase-domain evidence in the reference-suite
  snapshot.
- Added Petri-net reference acceptance fields for exact four-marking
  reachability, one-token conservation, deterministic transition order, and
  expected final marking evidence in the reference-suite snapshot.
- Added a Lyapunov spectrum polyglot benchmark gate that records
  Rust/Mojo/Julia/Go/Python status, timing, and numerical parity against the
  Python reference in the reference-suite snapshot.
- Added an NPE polyglot benchmark gate that records Rust/Mojo/Julia/Go/Python
  status, circular-distance parity, scalar persistent-entropy parity, and
  unavailable-toolchain reasons in the reference-suite snapshot.
- Added an ITPC polyglot benchmark gate that records Rust/Mojo/Julia/Go/Python
  status, inter-trial phase-coherence vector parity, pause-persistence parity,
  aligned-trial unit coherence, and opposite-phase zero coherence in the
  reference-suite snapshot.
- Added a chimera polyglot benchmark gate that records Rust/Mojo/Julia/Go/Python
  status, Kuramoto-Battogtokh local-order parity, global phase-gauge
  invariance, synchronised unit local order, disconnected zero local order, and
  the exact uniform-circle all-to-all reference in the reference-suite snapshot.
- Added a spectral graph polyglot benchmark gate that records
  Rust/Mojo/Julia/Go/Python algebraic-connectivity parity, Fiedler-vector
  direction parity, non-negative spectral gap, Laplacian row-sum and
  positive-semidefinite contracts, and exact uniform-path plus complete-graph
  spectra in the reference-suite snapshot.
- Added a Hodge decomposition polyglot benchmark gate that records
  Rust/Mojo/Julia/Go/Python gradient, curl, and harmonic parity, reconstruction
  error, harmonic-residual bounds, global phase-shift invariance,
  symmetric/antisymmetric special cases, two-node antisymmetric closed-form
  evidence, scale covariance, and local non-isolated benchmark evidence labels.
- Added a Takens delay-embedding polyglot benchmark gate that records
  Rust/Mojo/Julia/Go/Python delay-indexing parity, standalone mutual
  information and nearest-neighbour primitive parity where exposed, public
  dispatch parity, constant-signal mutual-information zero contracts,
  zero-lag information dominance, time-shift row consistency, and
  nearest-neighbour self-exclusion evidence.
- Added a transfer-entropy polyglot benchmark gate that records
  Rust/Mojo/Julia/Go/Python exact histogram-estimator scalar and matrix parity,
  causal-direction preservation, scalar-matrix consistency, zero-diagonal
  matrix structure, entropy bounds, phase-wrapping invariance, public dispatch
  parity, and local non-isolated benchmark evidence labels.
- Added an entropy-production polyglot benchmark gate that records
  Rust/Mojo/Julia/Go/Python exact overdamped-Kuramoto dissipation parity,
  non-negative rate contracts, fixed-point and zero-timestep limits, linear
  timestep scaling, quadratic coupling-scalar scaling, phase-shift invariance,
  permutation invariance, public dispatch parity, and local non-isolated
  benchmark evidence labels.
- Added an order-parameter polyglot benchmark gate that records
  Rust/Mojo/Julia/Go/Python parity for Kuramoto `R`, mean phase, PLV, and layer
  coherence in the reference-suite snapshot.
- Added a recurrence polyglot benchmark gate that records
  Rust/Mojo/Julia/Go/Python exact threshold parity for recurrence,
  cross-recurrence, self-cross identity, and bounded RQA reference statistics
  in the reference-suite snapshot.
- Added a winding-number polyglot benchmark gate that records
  Rust/Mojo/Julia/Go/Python exact integer parity against the wrapped-increment
  topological reference in the reference-suite snapshot.
- Added the `julia` optional dependency extra and wired `juliacall` into the
  `dev` and `full` dependency sets so installed Julia runtimes resolve through
  the Python bridge for polyglot benchmark gates.

### Changed

- Polished the README, documentation home page, onboarding path, use-case
  guide, notebook/demo inventory, and API reference routing so new readers can
  understand the product purpose, evaluation order, market applications, and
  evidence boundaries before entering the full API tree.
- Bumped package metadata and regenerated the public capability inventory for
  the release-preparation pass.

## [0.6.5] - 2026-06-02

### Changed

- Polished the public README, documentation home page, onboarding route, and
  Python facade API reference with clearer use-case, operator-value,
  evidence-boundary, release-posture, and reader-routing guidance.
- Added an executive overview page for buyer, operator, and technical
  evaluation paths across domainpacks, dynamics, supervision, evidence, and
  frontier tracks.
- Bumped release metadata and regenerated the public capability inventory for
  the release-preparation pass.

## [0.6.4] - 2026-06-02

### Changed

- Expanded the public documentation spine with clearer product-value framing,
  use-case qualification criteria, API-by-reader routing, and notebook-to-
  production evidence boundaries.
- Removed obsolete tracked planning artefacts from the public documentation
  surface; internal planning records now remain under ignored internal paths
  only.

## [0.6.3] - 2026-06-01

### Added

- Added a release-orientation documentation spine covering use cases, market
  value, onboarding routes, tutorial selection, notebook production paths, and
  API-by-job navigation.
- Added JAX-backed information-geometry and multiverse rollout paths, expanded
  multiverse scenario coverage, added strange-loop drift scenario gates, and
  added review-only sheaf obstruction control proposals with deterministic
  evidence surfaces.
- Added public Studio facade exports for the integrated-information,
  strange-loop, and morphogenetic-field passive review panels.
- Added passive Studio surfacing for multiverse counterfactual rollout
  manifests and branch-risk reports.
- Added explicit local NumPy statevector and density-matrix simulator backend
  contracts plus passive Studio surfacing for hybrid classical-quantum
  entanglement order-parameter evidence.
- Added passive Studio surfacing for information-geometry control proposal
  audit records and deterministic domain scenario evidence.
- Added passive Studio surfacing for Topos semantic-binding validation reports
  and deterministic domain obligation examples.
- Added passive Studio surfacing for evolutionary supervisor policy-search
  reports, enriched domain examples, and policy-DSL mutation evidence.
- Added a standalone Studio product manifest that registers passive physics
  review panels, carries a deterministic manifest hash, and exposes them to the
  packaged Streamlit shell without enabling execution, transport, hardware, or
  actuation paths.
- Added explicit Pareto objective constraints to the value-alignment supervisor
  guard, including fail-closed missing-objective evidence, counterfactual
  Pareto violation audit records, and fallback preservation.
- Added a lightweight Python API layer with `Orchestrator.from_yaml(...)` and
  `Orchestrator.run(...)`, plus the `scpn` import alias for onboarding scripts
  that should not depend on CLI invocation.
- Added a real-data review demo for PhysioNet heart-rate-belt data through
  `spo demo --dataset heartbeat.csv --target coherence --steps N`, including
  dataset citation output, review-only auto-binding, and dashboard guidance.

### Changed

- Changed runtime request limiting from fixed minute windows to token-bucket
  semantics so callers cannot consume a full per-minute allowance in a single
  burst without bucket capacity.
- Made action-projector slew limits binding-configurable through
  `actuators[].rate_limit_per_step` while preserving conservative defaults for
  omitted binding metadata.
- Documented Modbus/TLS as requiring server certificate verification for both
  deployment CA bundles and the operating-system trust store path.

### Fixed

- Hardened UPDE, Hodge decomposition, E/I balance, chimera, Lyapunov,
  plasticity, coupling-lag, K_nm geometry, spectral-coupling, SSGF, NPE,
  ITPC, embedding, order-parameter, swarmalator, splitting, simplicial,
  reduction, PAC, and market numerical boundaries around real-valued inputs,
  zero self-coupling, exact backend-output preservation, typed direct
  Go/Julia/Mojo validation, and object-dtype complex alias rejection.
- Hardened auto-binding YAML generation by emitting structured YAML instead of
  interpolating raw source column names into text.
- Hardened symbolic binding compilation with intent sanitisation, schema
  validation, and explicit review-gate metadata before any generated binding is
  treated as operational evidence.
- Hardened demo domainpack loading against path traversal outside
  `domainpacks/`.
- Seeded audit hash chains with the header record content so replay integrity
  includes the stream header.
- Hardened QueueWaves WebSocket ingress to accept only keepalive messages from
  clients and reject arbitrary inbound payloads.
- Hardened Petri-net guard evaluation by rejecting unknown guard context keys
  and non-finite guard values before transition evaluation.
- Hardened bifurcation continuation and critical-coupling fast paths by
  rejecting non-zero self-coupling diagonals, invalid composite Rust
  `R(K)` arrays, and invalid Rust `K_c` results.
- Hardened typed-array maintenance by replacing residual runtime-only
  `np.ndarray` annotations in monitor and direct accelerator validation helpers
  with parameterised NumPy payload aliases, and strengthened the source hygiene
  test to block regressions.
- Hardened multiverse counterfactual rollouts by rejecting object-dtype boolean
  and complex aliases before phase, frequency, coupling, phase-lag, or topology
  mask payloads are accepted for non-actuating branch simulation.
- Hardened information-geometry control proposals by rejecting complex
  distribution and gradient aliases before simplex normalisation or
  natural-gradient proposal generation.
- Hardened value-alignment policy boundaries by rejecting NumPy boolean
  aliases in direct constraint, score-threshold, and Pareto objective scalars.
- Hardened information-geometry scenario fixtures by rejecting complex
  distribution and record-gradient aliases before deterministic audit hashing.
- Hardened multiverse domain scenario fixtures by rejecting boolean and complex
  phase, frequency, and branch-knob aliases before deterministic review hashing.
- Hardened the FusionCore bridge boundary by rejecting non-positive q-profile
  bounds, negative fusion observables, negative stability ratios, and empty
  phase-feedback vectors before phase encoding or order-parameter export.
- Hardened the SCPNControl bridge boundary by rejecting empty, boolean-alias,
  complex-alias, and non-zero self-coupled `K_nm` imports plus empty or
  non-real natural-frequency imports before orchestration state conversion.
- Hardened the SNN controller bridge by bounding UPDE order-parameter
  magnitudes, rejecting negative spike rates, and rejecting boolean or complex
  aliases before LIF current, rate, and neuromorphic schedule conversion.
- Hardened the Neurocore bridge by rejecting negative deterministic seeds and
  boolean-alias rate vectors before action projection or Rust backend output
  acceptance.
- Hardened the LSL BCI bridge by rejecting boolean EEG samples and malformed
  sample timestamps before buffered Hilbert phase extraction.
- Hardened the hardware I/O boundary by rejecting boolean and complex
  sample/frequency aliases before buffering or synthetic EEG generation.
- Hardened the Prometheus adapter decoded sample-pair boundary by rejecting
  boolean, negative, and non-real sample timestamps before returning range or
  instant metric values.
- Closed the named Gaian/Prometheus JSON deserialisation roadmap scope and
  moved future adjacent JSON reviews into public boundary maintenance.
- Expanded the artifacts API reference with QPU data artifact schema, safety,
  hash, JSON, failure-mode, and file I/O contracts plus a dedicated docs guard.
- Expanded the scaffold API reference with review-only proposal, provider,
  validation, audit-record, CLI, and operator-review contracts plus a dedicated
  docs guard.
- Expanded the Python facade API reference with import, binding-validation,
  deterministic-run, state-record, and safety-boundary contracts plus a
  dedicated docs guard.
- Expanded the distributed sync API reference with phase-gossip wire-message,
  digest, sequence-watermark, bounded-correction, replay, and audit contracts
  plus a dedicated docs guard.
- Expanded the coupling inference API reference with transfer-entropy,
  orientation, thresholding, backend-failure, audit-record, CLI, and
  review-boundary contracts plus a dedicated docs guard.
- Expanded the visualization API reference with JSON-encoder, streamer,
  validation, deterministic-rounding, pipeline-wiring, typed-array, and
  presentation-boundary contracts plus a dedicated docs guard.
- Expanded the Poincare monitor API reference with recurrence, result-record,
  backend-validation, accelerator-parity, fallback, sample-time, and
  observational-boundary contracts plus a dedicated docs guard.
- Aligned Gaian mesh peer and local phase validation with circular phase
  semantics by wrapping finite negative `psi` values modulo `2*pi`.
- Hardened the PlasmaControl bridge boundary by rejecting boolean numeric
  aliases, non-zero layer self-coupling, empty phase snapshots, negative plasma
  ratios, and non-positive safety-factor minima before coupling expansion or
  phase-state export.
- Aligned the Python Lyapunov reference QR routine with the Rust/Go/Mojo
  two-pass modified Gram-Schmidt tangent-basis contract so finite-horizon
  spectra remain reproducible across built backend artifacts.

## [0.6.2] - 2026-05-24

### Changed

- Removed generic coverage, integration, smoke, and fallback catch-all test
  files in favour of dedicated module-owned test surfaces and lowered the
  coverage gate to 60% while the suite is rebuilt around per-module production
  tests.
- Rebuilt physics and mathematics regression coverage around module-specific
  behavioural contracts for UPDE, Stuart-Landau, splitting, Hodge, plasticity,
  coupling lags, K_nm geometry, spectral coupling, E/I balance, universal
  priors, causal coupling inference, and bifurcation interpolation.

### Fixed

- Hardened numerical boundary validation for phase-domain outputs, zero
  self-coupling diagonals, finite coherence/order-parameter calculations,
  boolean numeric aliases, prior hyperparameters, and transfer-entropy coupling
  inference scalar configuration.

## [0.6.1] - 2026-05-21

### Added

- Added the plugin execution lifecycle stack: deterministic planning,
  approval, request, revocation, revocation-list, storage-bundle,
  storage-adapter, lifecycle-status, lifecycle-summary, and
  lifecycle-policy-report artefacts with CLI surfaces, hash validation,
  fail-closed revocation handling, and operator action queues.

## [0.6.0] - 2026-05-20

### Added

- Added deterministic time-series discovery evidence for auto-binding
  proposals, including regular time-column sample-rate inference,
  sparse-derivative regression summaries, phase-aware Kuramoto SINDy evidence,
  residual-scored SINDy library selection, correlation graph edges, lagged
  directed graph inference, clustering evidence, CLI zero-config support,
  tests, and documentation.
- Added review-only extractor-parameter proposals and an `auto_initial_k`
  binding template for time-series auto-binding, including per-family source
  statistics, validator-accepted `cross_channel_couplings`, audit provenance,
  CLI JSON exposure, tests, and documentation.
- Added synthetic reference-suite benchmark coverage for auto-binding proposal
  quality, measuring extractor coverage, validator acceptance, expected
  initial-K support recall, generated edge count, and wall-clock throughput in
  the dated benchmark snapshot.
- Added crate-owned Kani formal safety harnesses and function contracts for
  supervisor action projection and regime classification invariants.
- Added an adaptive fixed-point rate-limit contract for certifiable actuator
  envelopes, including exact integer projection helpers and Rust regression
  tests.
- Added a WebGPU UPDE backend package generator with WGSL compute shader,
  browser ES-module runner, dispatcher registration, tests, and documentation.
- Added a protobuf-backed audit event stream with hash-chained envelopes,
  `spo watch` live replay, tests, and documentation.
- Added `auto-coupling-estimation` for transfer-entropy causal discovery of
  directed coupling matrices from phase time-series data, with CLI, audit
  records, tests, and API documentation.
- Added Bayesian UPDE uncertainty propagation over sampled `omega` and `K_nm`
  distributions, reporting posterior-predictive `R ± sigma`, credible
  intervals, audit records, tests, and API documentation.
- Added fail-closed LLM-guided domainpack scaffolding through
  `spo scaffold --llm`, including strict JSON proposal validation,
  deterministic binding YAML generation, audit records, tests, and
  documentation.
- Added a transport-neutral distributed phase synchronisation protocol for
  UPDE nodes, with canonical wire messages, digest checks, sequence
  watermarks, bounded circular phase correction, deterministic lossy-gossip
  replay, tests, and API documentation.

### Changed

- Updated the public documentation inventory and contributor documentation
  duties to reflect the current API-page, example, and module-docstring
  coverage state.
- Replaced external Kani proof stubs with `spo-supervisor` harnesses that call
  the same Rust functions used at runtime, and made the Kani workflow fail on
  proof failures.

## [0.5.11] - 2026-05-13

### Added

- Added SPO Studio operator workflow surfaces for deployment commands,
  readiness checks, connector planning, canvas review, topology patch export,
  package materialisation, and beginner walkthroughs.
- Added hierarchy, digital-twin, STL policy, morphogenetic-field, sheaf
  obstruction, integrated-information, network-security, biology, and
  domain-value alignment manifests and demonstrations.
- Added value guards across active domainpacks and demo surfaces so generated
  scenarios carry explicit domain, safety, and output-shape expectations.

### Changed

- Bumped release and development tooling pins for CodeQL, Ruff, maturin, mypy,
  build, twine, and related publish locks.
- Tightened public documentation hygiene by removing internal planning files
  from the published documentation surface.

### Fixed

- Bounded reported coherence/order-parameter magnitudes to the physical
  interval `[0, 1]`, eliminating floating-point roundoff leakage above unity.
- Hardened runtime validation across Kuramoto, UPDE, monitor, topology,
  FEP hierarchy, causal rollout, Petri, policy, supervisor, and domainpack
  configuration surfaces.
- Stabilised CI, benchmark, cargo-audit, pre-push, type-check, and publish
  gates, including idempotent cargo-audit installation.
- Raised the `urllib3` security floor and refreshed lockfiles for current
  advisory compliance.

## [0.5.10] - 2026-05-06

### Fixed

- Moved the Linux ARM Rust wheel build to GitHub's native
  `ubuntu-24.04-arm` runner so maturin executes the ARM manylinux CPython 3.12
  interpreter instead of failing with an x86 `Exec format error`.
- Moved the release container to the pinned Python 3.13 slim digest so the
  runtime image no longer carries the Python 3.12 HIGH finding reported by
  Grype.
- Tightened container scanner policy so Trivy and Grype still scan all layers
  while failing releases only on fixable HIGH or CRITICAL findings.

### Added

- Extended release-workflow hygiene tests to guard the native Linux ARM runner
  selection, the Python 3.13 container base-image digest, and fixable
  vulnerability scanner gates.

## [0.5.9] - 2026-05-06

### Fixed

- Forced Linux manylinux Rust wheel builds to use the explicit CPython 3.12
  interpreter path provided by the PyPA manylinux images, avoiding maturin's
  ambiguous default `python3` discovery path.
- Refreshed stale pinned Docker base-image digests for the release container
  build after the previous Rust image digest stopped resolving from Docker Hub,
  then aligned the FFI builder with the runtime CPython 3.12 image while
  installing the stable Rust 1.95 toolchain inside that builder.

### Added

- Added release-workflow regression tests for Linux maturin interpreter
  selection and container base-image digest pins.

## [0.5.8] - 2026-05-06

### Fixed

- Aligned PyPI publish preflight test scope with the protected CI Python matrix
  so tag-triggered releases do not run the CPU-JAX physics-validation suite that
  is intentionally excluded from the standard CI path.
- Replaced invalid pinned publish-workflow action refs for `PyO3/maturin-action`,
  `pypa/gh-action-pypi-publish`, and `aquasecurity/trivy-action` with
  resolvable commit pins.
- Added `tools/check_github_action_refs.py` and tests so release preflight fails
  before artifact fan-out when a pinned GitHub Action ref cannot be resolved.
- Moved release metadata from the setup-failed `v0.5.7` publish attempt to
  `0.5.8`; the `v0.5.7` run passed preflight and built pure-Python artifacts,
  but failed before PyPI upload because multiple pinned action refs were invalid.
- Moved release metadata from the timed-out `v0.5.6` publish attempt to
  `0.5.8`; the `v0.5.6` run timed out before artifact build or PyPI publish.
- Added a bounded, verbose PyPI publish preflight test step so release runs
  fail with actionable diagnostics instead of hanging indefinitely during
  full-suite pytest execution.
- Moved release metadata from the canceled `v0.5.5` publish attempt to
  `0.5.6`; the `v0.5.5` run was canceled before artifact build or PyPI publish.
- Added `tools/check_release_tag_version.py` and focused tests so tag-triggered
  release workflows fail early when `GITHUB_REF_NAME` does not match the Python
  package version in `pyproject.toml`.
- Regenerated `requirements/publish-tools.txt` from
  `requirements/publish-tools.in` as a complete hashed lock for `build`,
  `twine`, and their runtime dependencies; the PyPI publish workflow no longer
  installs these tools with `--no-deps`.
- Added publish workflow and publish lock paths to the ClusterFuzzLite path
  filter so required `python-fuzz` checks run on release-infrastructure PRs.
- Documented why publish tooling must include dependency graphs for isolated
  artifact builds and `twine check`.

- `pac_matrix_compute` docstring now matches the implementation
  (row-major, not column-major). Callers must pass `ravel(order="C")`.
- `spo-engine/benches/upde_bench.rs` failed to compile; three call
  sites now pass `&mut cs.knm` to match the `UPDEStepper.step/run`
  mutability contract.
- 26 ruff errors and 8 cargo warnings introduced by this session's
  commits — all cleaned. `cargo check --all` and
  `ruff check src/ tests/ tools/` are zero-warning.

### Added (2026-04-18 — coupling.spectral multi-backend)

- `julia/spectral.jl`, `go/spectral.go` (→ `libspectral.so`),
  `mojo/spectral.mojo` (→ `spectral_mojo`) implementing the
  symmetric eigendecomposition of the combinatorial graph
  Laplacian ``L = D − |W|`` (Dörfler-Bullo 2014, 2013).
- Python bridges `coupling/_spectral_{julia,go,mojo}.py`.
- `coupling/spectral.py` upgraded to a five-backend dispatcher
  on the ``spectral_eig(W, n) → (eigvals, fiedler)`` primitive.
  Rust retains its five pre-existing per-function FFI fast paths
  (``fiedler_value``, ``fiedler_vector``, ``spectral_gap``,
  ``critical_coupling``, ``sync_convergence_rate``); Julia, Go,
  Mojo, Python route through the shared primitive.
- Julia uses ``LinearAlgebra.eigen(Symmetric(L))`` (LAPACK
  ``dsyev``). Go uses ``gonum.org/v1/gonum/mat.EigenSym`` —
  pure-Go symmetric solver, no LAPACK. Mojo calls LAPACK
  ``dsyev_`` via the ``std.ffi.OwnedDLHandle`` pattern unlocked
  in commit ``6be6f9e``. Explicit symmetrisation
  (``0.5 (L + Lᵀ)``) in Julia/Go/Mojo guards against
  floating-point asymmetry introduced during ``L = D − W``
  construction that would otherwise trip gonum / LAPACK's
  triangle-specific solvers.
- Python reference realigned to the same construction
  (``np.linalg.eigh`` on the explicit ``graph_laplacian``).
- 36 new tests — `tests/test_spectral_algorithm.py` (18 incl.
  Hypothesis: Laplacian row-sums, ``λ_min = 0``, complete-graph
  closed form ``K_c = Δω / N``, disconnected-graph
  ``K_c = ∞``, partition disjointness),
  `tests/test_spectral_backends.py` (14 cross-backend parity
  checking eigenvalue arrays and eigen-equation residual
  ``||L·v₂ − λ₂·v₂||`` to handle the ``±sign`` eigenvector
  ambiguity), `tests/test_spectral_stability.py` (4 long-run
  invariants — N=50 scale-up, Fiedler-1973 ``λ₂``-monotonicity
  under edge addition, disconnected-component detection,
  Anderson-Morley ``λ_max ≤ 2 d_max`` bound).
- Regression-green: pre-existing `test_spectral.py`,
  `test_prop_hodge_spectral.py`, `test_convergence_topology.py`,
  `test_roundtrip_consistency.py` — **149 existing tests still
  pass**.
- Parity: eigenvalues agree to ``~1e-12`` across LAPACK-based
  backends (Rust, Julia, Mojo, Python) and ``~1e-11`` for
  Go's ``gonum.EigenSym`` — tight enough for all consumers
  (``ssgf.costs`` and ``ssgf.ethical`` both consume
  ``fiedler_value`` scalar outputs).
- `benchmarks/spectral_benchmark.py` — per-backend wall-clock
  harness at ``N ∈ {16, 64, 128}``. Measured numbers show Go
  winning at ``N=128`` (78 ms vs Julia 159 ms vs Rust 198 ms
  vs Python 597 ms vs Mojo 1099 ms) — ``gonum.EigenSym``'s
  pure-Go implementation outperforms LAPACK's divide-and-conquer
  path for medium-sized dense Laplacians; Julia leads at
  ``N=64``; Rust carries real per-call overhead from the
  Laplacian allocator on small problems. Canonical
  Rust → Mojo → Julia → Go → Python ordering retained per
  ``feedback_fallback_chain_ordering.md``.

### Added (2026-04-18 — market multi-backend)

- `julia/market.jl`, `go/market.go` (→ `libmarket.so`),
  `mojo/market.mojo` (→ `market_mojo`) implementing two
  financial-Kuramoto compute kernels:
  - ``market_order_parameter(phases, T, N) → R[T]`` — per-row
    Kuramoto order parameter, ``O(T · N)``.
  - ``market_plv(phases, T, N, window) → PLV[n_windows, N, N]``
    — rolling phase-locking-value matrix with a sincos
    precompute that eliminates trig from the inner loop,
    ``O((T − W + 1) · N² · W)``.
- Python bridges `upde/_market_{julia,go,mojo}.py`.
- `upde/market.py` upgraded to five-backend dispatcher for both
  kernels; ``extract_phase`` (scipy ``hilbert``) stays Python-
  side because the compiled backends do not ship an FFT;
  ``detect_regimes`` and ``sync_warning`` remain ``O(T)``
  masking / comparison operations.
- 33 new tests — `tests/test_market_algorithm.py` (18 incl.
  Hypothesis: locked-ensemble ``R ≈ 1``, uniform-ensemble
  ``R ≈ 0``, PLV diagonal == 1, PLV bounds, regime
  classification, crossing detection, Hilbert shape invariants),
  `tests/test_market_backends.py` (10 cross-backend parity for
  both kernels with Hypothesis sweeps for Rust / Go),
  `tests/test_market_stability.py` (5 long-run invariants:
  bounds over T=5000, PLV symmetry, locked subpopulation
  staying near PLV = 1, empty-input edge case).
- Parity measured at ``~1e-15`` tolerance — identity-level drift
  between the native-backend sincos form and the Python
  reference's ``|np.mean(exp(iθ))|``; mathematically identical
  but with different rounding accumulation.
- Regression-green: pre-existing ``test_market.py`` (18 tests)
  still passes.
- `benchmarks/market_benchmark.py` — per-backend wall-clock
  harness for both kernels. Rust leads at production sizes
  (PLV at ``T=500, N=16, W=50``: 16.76 ms Rust vs 24.75 ms
  Julia vs 36.43 ms Go vs 30.45 ms Python). Go wins only on
  the small ``T=100, N=8, W=20`` PLV problem where the rayon
  fork-join overhead dominates.

### Changed (2026-04-18 — bifurcation DRY refactor)

- `upde/bifurcation.py` now delegates its single-trial Kuramoto
  integrator to :func:`basin_stability.steady_state_r` instead
  of carrying a local duplicate. The Python-composite branch of
  ``trace_sync_transition`` / ``find_critical_coupling``
  therefore inherits the full 5-backend dispatcher (Rust / Mojo
  / Julia / Go / Python) automatically.
- The two composite Rust fast paths
  (``trace_sync_transition_rust``,
  ``find_critical_coupling_bif_rust``) are preserved: they batch
  the whole ``K``-sweep inside Rust, amortising per-``K``
  boundary overhead better than N_points × dispatch calls.
- Pre-existing ``test_bifurcation.py`` (16) still passes; added
  ``tests/test_bifurcation_dispatch.py`` (3) which forces the
  Python composite branch and verifies each per-``K`` trial
  actually routes through ``basin_stability.steady_state_r``.

### Added (2026-04-18 — geometric (torus) multi-backend)

- `julia/geometric.jl`, `go/geometric.go` (→ `libgeometric.so`),
  `mojo/geometric.mojo` (→ `geometric_mojo`) implementing the
  torus-preserving symplectic Euler integrator on
  ``T^N = (S¹)^N``. Each phase is lifted to ``z_i = exp(iθ_i)``
  and advanced by the exponential map
  ``z_i → z_i·exp(i·ω_eff_i·dt)``, eliminating the ``mod 2π``
  discontinuity artefacts of standard integrators.
- Python bridges `upde/_geometric_{julia,go,mojo}.py`.
- `upde/geometric.py` upgraded to five-backend dispatcher on
  the composite ``run(phases, omegas, knm, ζ, ψ, α, n_steps)``
  kernel. Python reference realigned to the Rust kernel's
  sincos expansion (``sin(θ_j − θ_i) = z_im[j]·z_re[i] −
  z_re[j]·z_im[i]``) and keeps ``(z_re, z_im)`` state between
  steps (no per-step atan2 round-trip).
- 25 new tests — `tests/test_geometric_algorithm.py` (12 incl.
  Hypothesis, zero-coupling pure rotation, zero-everywhere
  fixed point, ζ-forcing linearisation, torus preservation),
  `tests/test_geometric_backends.py` (9 cross-backend parity
  for α=0 / α≠0 regimes with Hypothesis sweeps for Rust / Go),
  `tests/test_geometric_stability.py` (4 long-run invariants).
- Regression-green: pre-existing ``test_torus_engine.py``,
  ``test_torus_engine_deep.py``, ``test_engine_parity.py``,
  ``test_coverage_sprint2_4.py``, ``test_pipeline_wiring_audit.py``,
  ``test_upde_math.py`` — 112 tests still pass. A private
  ``_derivative`` helper is retained on ``TorusEngine`` for the
  inspection tests in ``test_torus_engine_deep``.
- Parity: bit-exact 0.0 across Rust / Julia / Go / Python on
  the α=0 branch; ≈1e-15 on the α≠0 branch (atan2 per-step
  reconstruction). Mojo ≤ 9e-16.
- `benchmarks/geometric_benchmark.py` — per-backend wall-clock
  harness at ``N ∈ {8, 32, 128}``. Go / Julia outperform Rust
  for N ≥ 32 (same rayon fork-join finding as hypergraph and
  simplicial); at N=128 Julia leads at 1.69 ms vs Rust 2.99 ms.
  Canonical Rust → Mojo → Julia → Go → Python ordering
  retained per ``feedback_fallback_chain_ordering.md``.

### Added (2026-04-18 — reduction (Ott-Antonsen) multi-backend)

- `julia/reduction.jl`, `go/reduction.go` (→ `libreduction.so`),
  `mojo/reduction.mojo` (→ `reduction_mojo`) implementing the
  Ott-Antonsen mean-field RK4 integrator for the complex-scalar
  ODE ``dz/dt = −(Δ + iω₀)·z + (K/2)·(z − |z|²·z)``
  (Ott & Antonsen 2008, *Chaos* 18(3):037113).
- Python bridges `upde/_reduction_{julia,go,mojo}.py`.
- `upde/reduction.py` upgraded to five-backend dispatcher on the
  composite ``run(z0, n_steps)`` kernel via ``_run_scalar``.
  Python reference realigned to the Rust operation order
  (``half_k = K/2`` factoring + explicit real/imaginary
  decomposition of the cubic term) for bit-exact parity.
- The scalar-output helpers ``K_c``, ``steady_state_R``, and
  ``predict_from_oscillators`` stay Python + optional Rust —
  O(1) arithmetic and O(N) percentile work do not benefit from
  multi-language chains.
- 26 new tests — `tests/test_reduction_algorithm.py` (14 incl.
  Hypothesis: constructor validation, ``K_c = 2Δ`` analytic
  relation, ``R_ss = √(1 − 2Δ/K)`` above criticality, zero
  below, trajectory convergence check, z=0 fixed point,
  Lorentzian fit from samples), `tests/test_reduction_backends.py`
  (8 cross-backend parity incl. subcritical + Hypothesis sweeps
  for Rust / Go), `tests/test_reduction_stability.py` (4
  long-run invariants: unit-disc invariance, subcritical
  attraction, supercritical convergence, monotone radius
  decay below criticality).
- Parity measured bit-exact (0.0) across Rust / Julia / Go /
  Python after 500 RK4 steps; Mojo ≤ 1.1e-16.
- Regression check: pre-existing test_ott_antonsen.py (12),
  test_upde_engine_validation.py (19), test_upde_math.py (25),
  test_stress_scale.py (10) — 66 tests still pass.
- `benchmarks/reduction_benchmark.py` — per-backend wall-clock
  harness at ``n_steps ∈ {500, 5000, 50000}``. Rust leads at
  every size (1.82 ms vs Julia 1.92 ms vs Go 1.86 ms for
  50k steps — the native compiled backends cluster within 6 %
  of each other, Python is 27× slower, Mojo's subprocess
  overhead dominates small workloads).

### Added (2026-04-18 — splitting multi-backend)

- `julia/splitting.jl`, `go/splitting.go` (→ `libsplitting.so`),
  `mojo/splitting.mojo` (→ `splitting_mojo`) implementing the
  Strang second-order operator splitting integrator
  (Hairer-Lubich-Wanner 2006, *Geometric Numerical Integration*
  §II.5). Scheme: A(dt/2) → B(dt) → A(dt/2) with A = exact
  rotation by ω and B = RK4 on the coupling-only derivative.
- Python bridges `upde/_splitting_{julia,go,mojo}.py`.
- `upde/splitting.py` upgraded to five-backend dispatcher on the
  composite ``run(phases, omegas, knm, ζ, ψ, α, n_steps)``
  kernel. Python reference realigned to the Rust sincos
  expansion (plus the ``ζ·sin(ψ−θ) = ζ·sin(ψ)·cos(θ) −
  ζ·cos(ψ)·sin(θ)`` identity) for bit-exact parity.
- 25 new tests — `tests/test_splitting_algorithm.py` (13 incl.
  Hypothesis: constructor validation, K=0 exact-rotation
  collapse, zero-coupling-zero-drive fixed point, ζ-forcing
  linearisation, run-matches-stepped composition),
  `tests/test_splitting_backends.py` (9 cross-backend parity
  for alpha=0 / alpha≠0 regimes with Hypothesis sweeps for
  Rust / Go), `tests/test_splitting_stability.py` (4 long-run
  invariants including the Strang promise that the pure-ω
  direction carries **zero truncation error**, verified over
  1000 Euler steps).
- Constructor now accepts negative ``dt`` so the pre-existing
  symplectic-reversibility test in ``test_splitting.py``
  continues to work: Strang is time-reversible, and negative
  ``dt`` falls through to the Python reference because the
  Rust/Julia/Go/Mojo kernels all validate ``dt > 0``.
- Parity measured bit-exact (0.0) across Rust / Julia / Go /
  Python under {alpha=0, alpha≠0} × {ζ=0, ζ>0}; Mojo ≤ 2.8e-17.
- `benchmarks/splitting_benchmark.py` rewritten as a per-backend
  wall-clock harness at ``N ∈ {8, 32, 128}``. Rust outperforms
  every other backend at all sizes (0.07 ms at N=8, 5.72 ms at
  N=128) because the splitting kernel is sequential — no
  ``par_iter_mut`` thread-pool overhead, unlike the hypergraph
  and simplicial kernels.

### Added (2026-04-18 — simplicial multi-backend)

- `julia/simplicial.jl`, `go/simplicial.go`
  (→ `libsimplicial.so`), `mojo/simplicial.mojo`
  (→ `simplicial_mojo`) implementing pairwise + 3-body
  all-to-all simplicial Kuramoto (Gambuzza et al. 2023,
  Tang et al. 2025) using the closed-form
  ``Σ_{j,k} sin(θ_j + θ_k − 2θ_i) = 2 · S_i · C_i``
  identity with two global sin/cos sums — O(N²) total.
- Python bridges `upde/_simplicial_{julia,go,mojo}.py`.
- `upde/simplicial.py` upgraded to five-backend dispatcher
  on the ``run(phases, omegas, knm, ζ, ψ, α, n_steps)``
  composite; pairwise path uses the Rust kernel's sincos
  expansion on the alpha-zero branch for bit-exact parity.
- 29 new tests — `tests/test_simplicial_algorithm.py` (14
  incl. Hypothesis: constructor validation, σ₂=0 Kuramoto
  limit, brute-force ``2·S_i·C_i`` identity check on N=4,
  ζ-forcing), `tests/test_simplicial_backends.py` (11
  cross-backend parity for {alpha=0, alpha≠0, σ₂=0} regimes
  with Hypothesis sweeps for Rust / Go),
  `tests/test_simplicial_stability.py` (4 long-run invariants).
- Parity measured bit-exact (0.0) across Rust / Julia / Go /
  Python under every combination of {alpha=0, alpha≠0} ×
  {σ₂=0, σ₂>0} × {ζ=0, ζ>0}; Mojo agrees within the
  subprocess text-round-trip epsilon.
- `benchmarks/simplicial_benchmark.py` rewritten as a
  per-backend wall-clock harness at
  ``N ∈ {8, 32, 128}``, ``σ₂=0.5``. Measured numbers mirror
  the hypergraph finding: Go / Julia outperform Rust on small
  N because rayon fork-join overhead in the Rust
  ``par_iter_mut`` path dominates the O(N²) per-step compute.
  Canonical Rust → Mojo → Julia → Go → Python ordering is
  retained per ``feedback_fallback_chain_ordering.md``.

### Added (2026-04-18 — hypergraph multi-backend)

- `julia/hypergraph.jl`, `go/hypergraph.go`
  (→ `libhypergraph.so`), `mojo/hypergraph.mojo`
  (→ `hypergraph_mojo`) implementing the generalised k-body
  Kuramoto stepper (Tanaka-Aoyagi 2011, Skardal-Arenas 2019,
  Bick et al. 2023) with an optional dense pairwise ``K`` term
  and external ``(ζ, ψ)`` drive.
- Python bridges `upde/_hypergraph_{julia,go,mojo}.py`.
- `upde/hypergraph.py` upgraded to five-backend dispatcher
  operating on the ``run(phases, omegas, n_steps, …)`` entry
  point (composite-step batching matches the Rust FFI).
- Python reference realigned to the Rust sincos expansion
  ``sin(θ_j − θ_i) = s_j·c_i − c_j·s_i`` on the ``alpha == 0``
  fast path; nonzero alpha uses the direct ``sin(diff)`` form
  in all five backends, matching Rust bit-for-bit.
- 29 new tests — `tests/test_hypergraph_algorithm.py` (13 incl.
  Hypothesis: Hyperedge API, phase wrap, zero-coupling rotation,
  pairwise-only Kuramoto limit, triadic fixed-point preservation,
  near-sync local stability, ζ-forcing),
  `tests/test_hypergraph_backends.py` (11 cross-backend parity
  for pairwise / alpha≠0 / no-pairwise regimes with Hypothesis
  sweeps for Rust / Go),
  `tests/test_hypergraph_stability.py` (5 long-run invariants).
- Parity measured bit-exact (0.0) across Rust / Julia / Go /
  Python on pairwise+triadic+4-body ICs with alpha=0,
  alpha≠0, and ζ≠0; Mojo agrees within the subprocess
  text-round-trip epsilon.
- `benchmarks/hypergraph_benchmark.py` rewritten as a per-backend
  wall-clock harness at ``N ∈ {8, 32, 64}`` with 2·N random
  triadic edges. Measured numbers show Go outperforming Rust
  for small N: the kernel's inner loop is mostly sequential
  hyperedge accumulation, so the rayon fork-join overhead in
  the Rust ``par_iter_mut`` path dominates at sub-O(10⁴) work
  per step. The canonical Rust → Mojo → Julia → Go → Python
  ordering is retained per
  ``feedback_fallback_chain_ordering.md``; the benchmark
  records what actually happens on this workload.

### Added (2026-04-18 — inertial multi-backend)

- `julia/inertial.jl`, `go/inertial.go` (→ `libinertial.so`),
  `mojo/inertial.mojo` (→ `inertial_mojo`) implementing the
  second-order (swing-equation) Kuramoto RK4 stepper
  (Filatrella-Nielsen-Mallick 2008).
- Python bridges `upde/_inertial_{julia,go,mojo}.py`.
- `upde/inertial.py` upgraded to five-backend dispatcher. The
  Python reference was realigned to use the same
  ``sin(θ_j − θ_i) = sin(θ_j)·cos(θ_i) − cos(θ_j)·sin(θ_i)``
  expansion as the Rust kernel (``spo-engine/src/inertial.rs``),
  giving bit-exact parity across Rust / Julia / Go / Python. Mojo
  drifts only by the subprocess text-round-trip epsilon.
- 21 new tests — `tests/test_inertial_algorithm.py` (13 incl.
  Hypothesis: RK4 exactness under zero coupling + zero damping,
  exponential ω-decay under damping, phase wrap, shapes, helpers)
  and `tests/test_inertial_backends.py` (8 cross-backend +
  multi-step parity with Hypothesis sweeps for Rust / Go).
- Parity measured 0.0 bit-exact across Rust / Julia / Go / Python
  and 1.7e-18 on Mojo for one RK4 step on the canonical N=8
  all-to-all test problem.
- `benchmarks/inertial_benchmark.py` rewritten as a per-backend
  wall-clock harness at ``N ∈ {8, 32, 128}`` (the earlier single-
  backend stub is replaced; no historical numbers are lost since
  it printed only a single throughput figure).

### Added (2026-04-18 — basin_stability multi-backend)

- `julia/basin_stability.jl`, `go/basin_stability.go`
  (→ `libbasin_stability.so`), `mojo/basin_stability.mojo`
  (→ `basin_stability_mojo`) implementing the one-trial Kuramoto
  ``steady_state_r`` kernel (explicit Euler, transient discarded,
  time-averaged order parameter).
- Python bridges `upde/_basin_stability_{julia,go,mojo}.py`.
- `upde/basin_stability.py` upgraded to five-backend dispatcher on
  the single-trial kernel. Rust's ``steady_state_r_rust`` FFI is
  now the active path; ``basin_stability(...)`` owns the Monte
  Carlo loop + RNG in Python (``np.random.default_rng(seed)``) and
  calls the dispatched trial kernel once per IC. This is the
  ``dimension`` pattern — Python owns randomness so the compute
  primitive stays deterministic and parity-testable.
- 26 new tests — `tests/test_basin_stability_algorithm.py` (16
  algorithmic + Hypothesis incl. physics limits, threshold
  monotonicity, ``multi_basin_stability`` keys, shape / bounds /
  determinism), `tests/test_basin_stability_backends.py` (10
  cross-backend parity with Hypothesis sweeps for Rust / Go).
- Parity measured bit-exact (0.0) across all five backends for
  the canonical all-to-all test problem.
- `benchmarks/basin_stability_benchmark.py` — per-backend
  wall-clock harness at ``N ∈ {8, 32, 64}``, ``n_transient=200``,
  ``n_measure=100``.

### Added (2026-04-18 — swarmalator multi-backend)

- `julia/swarmalator.jl`, `go/swarmalator.go`
  (→ `libswarmalator.so`), `mojo/swarmalator.mojo`
  (→ `swarmalator_mojo`) implementing the O(N²·d) swarmalator
  step (O'Keeffe & Strogatz 2017) with position attraction /
  repulsion coupled to Kuramoto-style phase dynamics.
- Python bridges `upde/_swarmalator_{julia,go,mojo}.py`.
- `upde/swarmalator.py` upgraded to five-backend dispatcher.
  `SwarmalatorEngine` keeps ``(n_agents, dim, dt)`` state;
  the step itself stays stateless ``(pos, phases, omegas) →
  (new_pos, new_phases)``.
- Python reference fallback re-aligned to the Rust kernel:
  repulse uses ``b / (dist · d²ₛᵤₘ + eps)`` (pre-eps squared
  sum), not the earlier ``b / (dist³ + eps)`` variant. The two
  agree as ``eps → 0`` but drift at small distances; all four
  non-Rust backends now match Rust exactly.
- 19 new tests — `tests/test_swarmalator_algorithm.py` (11
  algorithmic + Hypothesis: phase wrap invariant, translation
  invariance of velocity, coincident-agents regularisation,
  ``k = 0`` decouples phases from positions),
  `tests/test_swarmalator_backends.py` (8 cross-backend parity
  with Hypothesis sweeps for Rust / Go).
- Parity: Rust 5.5e-17, Julia 0.0 exact, Go 2.8e-17, Mojo
  1.1e-16 (all under the 1e-9 tolerance).
- `benchmarks/swarmalator_benchmark.py` — per-backend wall-clock
  harness at ``N ∈ {8, 32, 128}``, ``dim=2``, 5 calls.

### Added (2026-04-18 — retrofitted per-backend benchmarks)

- `benchmarks/psychedelic_benchmark.py`,
  `benchmarks/hodge_benchmark.py`,
  `benchmarks/envelope_benchmark.py` — per-backend wall-clock
  harnesses for the three earlier migrations whose
  benchmark step had been skipped. Each sweeps a representative
  size range and records ``ms_per_call`` for every available
  backend.

### Added (2026-04-18 — envelope multi-backend)

- `julia/envelope.jl`, `go/envelope.go` (→ `libenvelope.so`),
  `mojo/envelope.mojo` (→ `envelope_mojo`) implementing
  sliding-window RMS (O(T) cumulative-sum form) + modulation depth.
- Python bridges `upde/_envelope_{julia,go,mojo}.py`.
- `upde/envelope.py` upgraded to five-backend dispatcher on the
  1-D path. The 2-D batched ``(T, N)`` path stays pure NumPy (Rust
  FFI is 1-D-only; vectorised NumPy is already near-optimal).
- Python fallback handles the ``window > T`` edge case (all-zero
  output to match Rust canonical behaviour); parity tests restrict
  Hypothesis to the physically meaningful ``window ≤ T`` regime.
- 20 new tests — `tests/test_envelope_algorithm.py` (12 algorithmic +
  Hypothesis), `tests/test_envelope_backends.py` (8 cross-backend
  parity with Hypothesis sweeps for Rust / Go).
- Parity bit-equivalent (0.0 exact) on Rust / Julia / Go; 3.3e-15
  on Mojo.

### Added (2026-04-18 — hodge multi-backend)

- `julia/hodge.jl`, `go/hodge.go` (→ `libhodge.so`),
  `mojo/hodge.mojo` (→ `hodge_mojo`) implementing the Hodge
  decomposition of coupling dynamics into symmetric (gradient),
  antisymmetric (curl), and harmonic (residual) per-oscillator
  components (Jiang et al. 2011).
- Python bridges `coupling/_hodge_{julia,go,mojo}.py`.
- `coupling/hodge.py` upgraded to five-backend dispatcher.
- 15 new tests — `tests/test_hodge_algorithm.py` (8 algorithmic +
  Hypothesis incl. symmetric-K → zero curl, antisymmetric-K → zero
  gradient, gradient+curl+harmonic reconstructs total),
  `tests/test_hodge_backends.py` (7 cross-backend parity with
  Hypothesis sweeps for Rust / Go).
- Parity measured bit-equivalent (4.4e-16) on Rust/Julia/Go.
  Mojo 8.9e-16.

### Added (2026-04-18 — psychedelic entropy multi-backend)

- `julia/psychedelic.jl`, `go/psychedelic.go`
  (→ `libpsychedelic.so`), `mojo/psychedelic.mojo`
  (→ `psychedelic_mojo`) implementing the circular-phase Shannon
  entropy kernel (wrap to ``[0, 2π)`` + histogram + entropy in nats).
- Python bridges `monitor/_psychedelic_{julia,go,mojo}.py`.
- `monitor/psychedelic.py` upgraded to five-backend dispatcher for
  `entropy_from_phases`. `reduce_coupling` and
  `simulate_psychedelic_trajectory` stay as they are —
  `reduce_coupling` is a scalar matrix multiplication, not a compute
  kernel, and `simulate_psychedelic_trajectory` is a wrapper that
  composes `UPDEEngine.run`, `compute_itpc`, `detect_chimera`,
  and the new `entropy_from_phases` dispatcher.
- 16 new tests — `tests/test_psychedelic_algorithm.py` (9
  algorithmic + Hypothesis incl. translation invariance,
  log(n_bins) upper bound, n_bins parameter effect),
  `tests/test_psychedelic_backends.py` (7 cross-backend parity,
  Hypothesis sweeps for Rust / Go).
- Parity measured at 4.4e-16 on Rust / Julia / Go and 1.2e-12 on
  Mojo (under the 1e-9 tolerance).

### Added (2026-04-18 — poincare multi-backend)

- `julia/poincare.jl`, `go/poincare.go` (→ `libpoincare.so`),
  `mojo/poincare.mojo` (→ `poincare_mojo`) implementing the
  generic hyperplane Poincaré section and the phase-oscillator
  variant (2π wrap detection) with linear interpolation.
- Python bridges `monitor/_poincare_julia.py`,
  `monitor/_poincare_go.py`, `monitor/_poincare_mojo.py`.
- `monitor/poincare.py` upgraded to five-backend dispatcher with a
  caller-preallocated output convention: both kernels return
  ``(crossings_flat, times, n_crossings)`` where the output
  buffers are sized to ``T * d`` / ``T * N`` (worst case) and the
  dispatcher reshapes the populated prefix.
- 19 new tests — `tests/test_poincare_algorithm.py` (10
  algorithmic + Hypothesis + direction filtering),
  `tests/test_poincare_backends.py` (5 cross-backend parity with
  array-exact crossing counts and 1e-9 coord tolerances),
  `tests/test_poincare_stability.py` (4 long-run invariants,
  `pytest.mark.slow`).
- Parity measured bit-exact across Rust / Julia / Go and 1.5e-18
  on Mojo (subprocess text round-trip).

### Added (2026-04-18 — embedding primitives multi-backend)

- `julia/embedding.jl`, `go/embedding.go` (→ `libembedding.so`),
  `mojo/embedding.mojo` (→ `embedding_mojo`) implementing three
  delay-embedding primitives: `delay_embed`, `mutual_information`
  (Fraser-Swinney 1986), `nearest_neighbor_distances` (k=1 brute
  kNN for FNN).
- Python bridges `monitor/_embedding_julia.py`,
  `monitor/_embedding_go.py`, `monitor/_embedding_mojo.py`.
- `monitor/embedding.py` upgraded to five-backend dispatcher.
  Rust has no standalone MI or kNN FFI — the dispatcher falls
  through to the next available backend for those two, while
  keeping Rust's native `optimal_delay_rust` and
  `optimal_dimension_rust` fast paths for the wrappers.
- 25 new tests — `tests/test_embedding_algorithm.py` (12
  algorithmic + Hypothesis), `tests/test_embedding_backends.py`
  (10 cross-backend parity including Rust-active MI/NN
  fall-through), `tests/test_embedding_stability.py` (3 long-run
  invariants, `pytest.mark.slow`).
- Parity: `delay_embed` array-exact, `nearest_neighbor_distances`
  within 3e-17 and array-exact indices, `mutual_information`
  within 1e-9 (histogram bin-edge rounding vs `np.histogram2d`).

### Added (2026-04-18 — recurrence multi-backend)

- `julia/recurrence.jl`, `go/recurrence.go`
  (→ `librecurrence.so`), `mojo/recurrence.mojo`
  (→ `recurrence_mojo`) implementing the Eckmann 1987 recurrence
  matrix and cross-recurrence matrix with both euclidean and
  angular (chord-distance) metrics.
- Python bridges `monitor/_recurrence_julia.py`,
  `monitor/_recurrence_go.py`, `monitor/_recurrence_mojo.py`.
- `monitor/recurrence.py` upgraded to five-backend dispatcher.
  `rqa` and `cross_rqa` now always use the dispatched matrix and
  a Python-side line-length analysis for uniform behaviour across
  backends.
- Rewrote `benchmarks/recurrence_benchmark.py` as a multi-backend
  wall-clock harness (was a Rust-only Criterion-style print).
- 29 new tests — `tests/test_recurrence_algorithm.py` (14
  algorithmic + Hypothesis incl. angular-metric correctness),
  `tests/test_recurrence_backends.py` (12 cross-backend parity
  with **array-exact** boolean equality; both metrics),
  `tests/test_recurrence_stability.py` (3 long-run invariants,
  `pytest.mark.slow`).
- `docs/reference/api/monitor_recurrence.md` (475 lines) with
  Eckmann / Marwan formalism, per-backend build notes, measured
  benchmarks, failure modes, and references.

### Added (2026-04-18 — winding multi-backend)

- `julia/winding.jl`, `go/winding.go` (→ `libwinding.so`),
  `mojo/winding.mojo` (→ `winding_mojo`) implementing the
  cumulative winding-number tracker (integer int64 output).
- Python bridges `monitor/_winding_julia.py`,
  `monitor/_winding_go.py`, `monitor/_winding_mojo.py`.
- `monitor/winding.py` upgraded to five-backend dispatcher.
- 20 new tests — `tests/test_winding_algorithm.py` (10
  algorithmic + Hypothesis), `tests/test_winding_backends.py` (7
  cross-backend parity with **array-exact** integer equality
  across every backend), `tests/test_winding_stability.py` (3
  long-run invariants incl. additivity across splits, N=64×T=10000
  stress, noise robustness; `pytest.mark.slow`).
- `benchmarks/winding_benchmark.py` multi-backend wall-clock
  harness.
- `docs/reference/api/monitor_winding.md` (395 lines) with winding
  formalism, per-backend build notes, measured benchmarks, failure
  modes, and references.

### Added (2026-04-18 — chimera multi-backend)

- `julia/chimera.jl`, `go/chimera.go` (→ `libchimera.so`),
  `mojo/chimera.mojo` (→ `chimera_mojo`) implementing the
  Kuramoto & Battogtokh 2002 local order parameter per oscillator.
- Python bridges `monitor/_chimera_julia.py`,
  `monitor/_chimera_go.py`, `monitor/_chimera_mojo.py`.
- `monitor/chimera.py` upgraded to five-backend dispatcher.
  Classification thresholds + partition stay Python-side.
- 24 new tests — `tests/test_chimera_algorithm.py` (13 algorithmic +
  Hypothesis + exact uniform-circle identity),
  `tests/test_chimera_backends.py` (8 cross-backend parity with
  Hypothesis sweeps for Rust / Go), `tests/test_chimera_stability.py`
  (3 long-run invariants incl. narrow-kernel ring chimera,
  `pytest.mark.slow`).
- `benchmarks/chimera_benchmark.py` multi-backend wall-clock
  harness.
- `docs/reference/api/monitor_chimera.md` (420 lines) with
  Kuramoto-Battogtokh formalism, per-backend build notes,
  measured benchmarks, failure modes, and references.

### Added (2026-04-18 — dimension multi-backend)

- `julia/dimension.jl`, `go/dimension.go`
  (→ `libdimension.so`), `mojo/dimension.mojo`
  (→ `dimension_mojo`) implementing the Grassberger-Procaccia 1983
  correlation integral and Kaplan-Yorke 1979 dimension.
- Python bridges `monitor/_dimension_julia.py`,
  `monitor/_dimension_go.py`, `monitor/_dimension_mojo.py`.
- `monitor/dimension.py` upgraded to five-backend dispatcher.
  Pair-subsampling RNG is now Python-owned and threaded through to
  every non-Rust backend for deterministic cross-backend parity on
  the full-pairs branch; Rust retains its in-kernel RNG for API
  stability.
- 28 new tests — `tests/test_dimension_algorithm.py` (14
  algorithmic + Hypothesis + analytic KY limits),
  `tests/test_dimension_backends.py` (11 cross-backend parity with
  Hypothesis sweeps for Rust / Go), `tests/test_dimension_stability.py`
  (3 long-run invariants, `pytest.mark.slow`).
- `benchmarks/dimension_benchmark.py` multi-backend wall-clock
  harness.
- `docs/reference/api/monitor_dimension.md` (457 lines) with
  Grassberger-Procaccia + Kaplan-Yorke formalism, per-backend build
  notes, measured benchmarks, failure modes, and references.

### Added (2026-04-18 — entropy_prod multi-backend)

- `julia/entropy_prod.jl`, `go/entropy_prod.go`
  (→ `libentropy_prod.so`), `mojo/entropy_prod.mojo`
  (→ `entropy_prod_mojo`) implementing the overdamped-Kuramoto
  dissipation rate Σ (dθ/dt)² · dt.
- Python bridges `monitor/_entropy_prod_julia.py`,
  `monitor/_entropy_prod_go.py`, `monitor/_entropy_prod_mojo.py`.
- `monitor/entropy_prod.py` upgraded to five-backend dispatcher
  (`ACTIVE_BACKEND`, `AVAILABLE_BACKENDS`).
- 21 new tests — `tests/test_entropy_prod_algorithm.py` (11
  algorithmic + Hypothesis + dispatcher), `tests/test_entropy_prod_backends.py`
  (7 cross-backend parity at 1e-12 / 1e-9),
  `tests/test_entropy_prod_stability.py` (3 long-run invariants
  including a UPDEEngine-coupled synchronisation trace,
  `pytest.mark.slow`).
- `benchmarks/entropy_prod_benchmark.py` multi-backend wall-clock
  harness across N ∈ {16, 64, 256, 1024}.
- `docs/reference/api/monitor_entropy_prod.md` (548 lines) with
  Acebrón 2005 formalism, per-backend build notes, measured
  benchmarks on the local host, failure-mode audit, and references.

### Added (2026-04-18 — itpc multi-backend)

- `julia/itpc.jl`, `go/itpc.go` (→ `libitpc.so`), `mojo/itpc.mojo`
  (→ `itpc_mojo`) implementing Lachaux 1999 inter-trial phase
  coherence (`compute_itpc` + `itpc_persistence`).
- Python bridges `monitor/_itpc_julia.py`, `monitor/_itpc_go.py`,
  `monitor/_itpc_mojo.py`.
- `monitor/itpc.py` upgraded to five-backend dispatcher
  (`ACTIVE_BACKEND`, `AVAILABLE_BACKENDS`).
- 31 new tests — `tests/test_itpc_algorithm.py` (18 algorithmic +
  Hypothesis), `tests/test_itpc_backends.py` (10 cross-backend
  parity at 1e-12 for Rust / Julia / Go, 1e-9 for Mojo),
  `tests/test_itpc_stability.py` (3 long-run invariants,
  `pytest.mark.slow`).
- `benchmarks/itpc_benchmark.py` multi-backend wall-clock harness.
- `docs/reference/api/monitor_itpc.md` (453 lines) with Lachaux
  1999 formalism, per-backend build notes, measured benchmarks on
  the local host, and failure-mode audit.

### Added (2026-04-18 — upde engine multi-backend)

- `julia/upde_engine.jl`, `go/upde_engine.go`
  (→ `libupde_engine.so`), `mojo/upde_engine.mojo`
  (→ `upde_engine_mojo`) implementing the Sakaguchi-Kuramoto UPDE
  batched integrator with Euler, RK4 and Dormand-Prince RK45 with
  adaptive step-size control.
- Python bridges `upde/_engine_julia.py`, `upde/_engine_go.py`,
  `upde/_engine_mojo.py`.
- Module-level `upde_run` stateless kernel in `upde/engine.py` with
  5-backend dispatcher (`ACTIVE_BACKEND`, `AVAILABLE_BACKENDS`).
  `UPDEEngine.run` now routes through `upde_run` so every available
  toolchain is exercised.
- Python reference `_upde_run_python` with RK4 / Euler substepping +
  inline Dormand-Prince tableau matching
  `spo-engine/src/upde.rs` bit-for-bit (verified against Rust to
  1e-12, Mojo to 1e-6).
- 42 new tests — `tests/test_upde_run_algorithm.py` (13
  algorithmic properties incl. Hypothesis),
  `tests/test_upde_run_backends.py` (26 cross-backend parity across
  3 methods × multiple seeds), `tests/test_upde_run_stability.py` (3
  long-run invariants, `pytest.mark.slow`).
- `benchmarks/upde_engine_benchmark.py` multi-backend wall-clock
  harness across sizes × methods.
- `docs/reference/api/upde_engine.md` extended with 5-backend
  section + measured benchmark table on the local host.

### Added (2026-04-18 — lyapunov spectrum multi-backend)

- `julia/lyapunov.jl`, `go/lyapunov.go` (→ `liblyapunov.so`),
  `mojo/lyapunov.mojo` (→ `lyapunov_mojo`) implementing the Benettin
  1980 / Shimada-Nagashima 1979 spectrum with RK4 integration and
  periodic row-oriented Modified Gram-Schmidt.
- Python bridges `monitor/_lyapunov_julia.py`, `monitor/_lyapunov_go.py`,
  `monitor/_lyapunov_mojo.py`.
- `monitor/lyapunov.py` upgraded to five-backend dispatcher
  (`ACTIVE_BACKEND`, `AVAILABLE_BACKENDS`). `LyapunovGuard` is
  preserved unchanged as a stateful single-backend observer.
- Reference Python kernel switched from forward Euler + coupling-only
  Jacobian to RK4 + driver-diagonal Jacobian + row-oriented QR so all
  backends (Rust, Mojo, Julia, Go, Python) agree bit-for-bit on the
  same problem instance.
- 32 new tests — `tests/test_lyapunov_algorithm.py` (14 algorithmic
  properties + Hypothesis), `tests/test_lyapunov_backends.py` (15
  cross-backend parity, including driver and phase-lag cases),
  `tests/test_lyapunov_stability.py` (3 long-run invariants, marked
  `pytest.mark.slow`).
- `benchmarks/lyapunov_benchmark.py` multi-backend wall-clock harness
  (warm-up + sized sweep at `N ∈ {4, 8, 16, 32}`).
- `docs/reference/api/monitor_lyapunov.md` (643 lines) covering the
  variational equation, Benettin algorithm, row-MGS convention,
  per-backend build notes, measured benchmarks on the local host,
  failure modes, and references.

### Added (2026-04-17 — transfer_entropy multi-backend)

- `julia/transfer_entropy.jl`, `go/transfer_entropy.go`
  (→ `libtransfer_entropy.so`), `mojo/transfer_entropy.mojo`
  (→ `transfer_entropy_mojo`) implementing Schreiber 2000 phase
  transfer entropy (pairwise and full matrix).
- Python bridges `monitor/_te_julia.py`, `monitor/_te_go.py`,
  `monitor/_te_mojo.py`.
- `monitor/transfer_entropy.py` upgraded to five-backend dispatcher.
- 14 new tests (8 per-backend parity + 6 stability/slow).
- `benchmarks/transfer_entropy_benchmark.py` multi-backend harness.
- `docs/reference/api/monitor_transfer_entropy.md` (600 lines)
  covering Schreiber TE formalism, 5-backend chain, measured
  benchmarks, physical invariants, comparisons with Granger / PLV /
  PID.

### Added (2026-04-17 — NPE multi-backend)

- `julia/npe.jl`, `go/npe.go` (→ `libnpe.so`), `mojo/npe.mojo`
  (→ `npe_mojo`) implementing the normalised persistent entropy
  and the circular phase-distance matrix.
- Python bridges `monitor/_npe_julia.py`, `monitor/_npe_go.py`,
  `monitor/_npe_mojo.py`.
- `monitor/npe.py` upgraded to five-backend dispatcher.
- 17 new tests (12 per-backend parity + 5 stability/slow).
- `benchmarks/npe_benchmark.py` multi-backend harness.

### Added (2026-04-17 — PAC multi-backend)

- Julia port `julia/pac.jl`, Go port `go/pac.go` (→ `libpac.so`),
  Mojo port `mojo/pac.mojo` (→ `pac_mojo` executable) for Tort 2010
  phase-amplitude coupling.
- Python bridges `upde/_pac_julia.py`, `upde/_pac_go.py`,
  `upde/_pac_mojo.py`.
- `upde/pac.py` now exposes `ACTIVE_BACKEND` / `AVAILABLE_BACKENDS`
  and dispatches `modulation_index` / `pac_matrix` fastest-first
  across the five backends.
- `tests/test_pac_backends.py` — per-backend parity (Rust/Julia/Go
  bit-exact, Mojo ≤ 1e-10).
- `tests/test_pac_stability.py` — MI bounded in [0, 1], monotonic in
  modulation depth, diagonal-vs-off for locked signals. Marked
  `pytest.mark.slow`.
- `benchmarks/pac_benchmark.py` — multi-backend wall-clock harness.

### Added (2026-04-17 — order_params multi-backend)

- Julia port `julia/order_params.jl`, Go port `go/order_params.go`
  (→ `liborder_params.so`), Mojo port `mojo/order_params.mojo`
  (→ `order_params_mojo` executable).
- PyO3 export for `compute_layer_coherence`.
- `upde/order_params.py` upgraded to five-backend dispatcher.
- 39 new tests (20 algorithm + 13 per-backend parity + 6 stability).

### Changed — AttnRes upgraded to full multi-head (2026-04-17)

Following the new ``feedback_no_simplistic_models.md`` rule, the
Phase-3 AttnRes spike was upgraded from a single-equation Hebbian
proxy to the full arXiv:2603.15031 Transformer architecture:

- **Full multi-head implementation** — Fourier-feature phase
  embedding (``d_model = 8``), ``H = 4`` attention heads with
  learnable Q/K/V projections (seeded Xavier init via new
  ``default_projections()``), scaled dot-product softmax attention
  (paper-faithful full-N scope; optional ``block_size`` local mask),
  output projection ``W_O``, symmetric cosine-similarity
  aggregation onto ``K_nm``.
- **All 5 backends re-ported** — Rust, Julia, Go, Mojo, Python all
  now carry the full multi-head kernel. Parity: bit-exact
  (5.55e-17) for Rust/Julia/Go; 1.55e-14 for Mojo (text-protocol
  rounding budget).
- **PyO3 signature extended** to carry the four projection buffers
  plus ``n_heads`` and a signed ``block_size`` (``-1`` = unbounded
  full attention).
- **Test coverage** — 20 algorithm tests, 14 per-backend parity
  tests, 3 stability tests (marked slow); 37 AttnRes-specific
  tests total, all pass.
- **Old single-head ports deleted** per the option-B clause in the
  new rule: the simplified kernels would have shipped as toys
  alongside the full model, so they were removed from main rather
  than left to decay.

### Added — AttnRes multi-language fallback chain (Phase-3 spike)

- `coupling/attention_residuals.py` — new ``attnres_modulate`` pure
  function plus multi-backend dispatcher following the global
  fastest-first rule (Rust → Mojo → Julia → Go → Python). Two public
  attributes ``ACTIVE_BACKEND`` and ``AVAILABLE_BACKENDS`` let callers
  see which backends loaded on the current host.
- `spo-kernel/crates/spo-engine/src/attnres.rs` — Rust implementation
  with single-scratch-buffer design, no Rayon (measured slower at
  SPO-realistic N ≤ 64), 11 pure-Rust unit tests, criterion bench in
  ``utility_bench``. PyO3 binding returns
  ``Bound<PyArray1<f64>>`` directly to avoid Vec → PyList overhead.
- `julia/attnres.jl` + `coupling/_attnres_julia.py` — Julia port with
  lazy ``juliacall`` bridge. Bit-exact parity with the NumPy reference.
- `go/attnres.go` + `coupling/_attnres_go.py` — Go port compiled to
  c-shared ``libattnres.so``; ctypes bridge. Bit-exact parity.
- `mojo/attnres.mojo` + `coupling/_attnres_mojo.py` — Mojo port with
  subprocess bridge using a single-line text protocol (Mojo 0.26
  ``UnsafePointer`` C-ABI is in transition; documented upgrade path
  to ``@export(ABI="C")`` + shared library once the pointer surface
  stabilises in 0.27+). Parity within 7.72e-15.
- `benchmarks/attnres_modulation_benchmark.py` — multi-backend
  overhead measurement against the baseline ``UPDEEngine.step``.
  Verified Rust speedup of 2.5–4.5× over the NumPy fallback on
  N ∈ {16, 64, 128, 256}.
- `tests/test_attention_residuals.py` (17 tests) + new
  `tests/test_attention_residuals_backends.py` (13 tests) —
  per-backend parity, symmetry, zero-diagonal, no-new-edges,
  block-window, lambda=0 identity, contract failures, R-within-5 %
  validation against the baseline.
- New global rule at
  `feedback_fallback_chain_ordering.md` — every multi-language
  compute dispatcher across GOTM orders backends fastest-first.

### Changed — type discipline (continued)

- `attention_residuals.py` dispatcher uses a canonical
  ``_BackendFn`` Callable alias so loader functions are strictly
  typed; the only remaining ``type: ignore`` is on the juliacall
  import (juliacall ships no py.typed marker) and is documented
  inline with its reason.

### Security

- `adapters/modbus_tls.py` no longer echoes the full private-key or
  certificate path in `ConnectionError` messages — only the filename.
- `binding/loader.py` scrubs paths from YAML / JSON / missing-file
  errors via `path.name` + `OSError.strerror`.
- `adapters/lsl_bci_bridge.py` stops echoing the configured
  `stream_name` in the "Could not connect" RuntimeError.
- `adapters/remanentia_bridge.py` stops echoing the offending URL
  when rejecting a non-http(s) scheme.
- `modbus_tls` enables `CERT_REQUIRED` + hostname verification when
  a CA bundle is configured (previously `CERT_NONE` by default).

### Added — amplitude metric chain in QueueWaves pipeline

- `PhaseComputePipeline.tick()` now populates `mean_amplitude`,
  `subcritical_fraction`, and `pac_max` on the emitted `UPDEState`
  using a 32-tick rolling window of Hilbert amplitudes. Policy rules
  referencing those metrics now fire as documented.
- `ServiceSnapshot.amplitude` reports the real Hilbert envelope
  instead of a hard-coded 1.0.

### Added — criterion bench suite expansion

- `spo-kernel/crates/spo-engine/benches/parallel_bench.rs` extended
  to cover all salvaged Rayon compute paths (chimera, bifurcation,
  dimension, poincare, market, coupling_est, sindy, kaplan_yorke).
- `spo-kernel/crates/spo-engine/benches/monitors_bench.rs` (new) —
  8 sequential compute paths (spectral, lyapunov, transfer_entropy,
  embedding, recurrence, hodge, entropy_prod, pid).
- `spo-kernel/crates/spo-engine/benches/utility_bench.rs` (new) —
  12 remaining compute paths (basin_stability, itpc, ei_balance,
  splitting, imprint, npe, evs, phase_extract, carrier, ethical,
  connectome, oa_run).
- Coverage across 4 bench binaries is now ~24 spo-engine modules.

### Changed — type discipline

- `src/scpn_phase_orchestrator/server.py` `_lifespan` annotated
  `AsyncIterator[None]` (was missing a return type).
- `tools/benchmark_summary.py` rewritten to use an argv list plus
  `env=` parameter in place of `shell=True` with a `noqa: S602`
  suppression; canonical SPDX header added (the file had none).
- `tools/coverage_guard.py` shebang moved to line 1 (was at line 9
  after SPDX, where the kernel does not honour it); `evaluate()`
  narrows the `dict[str, object]` global threshold via isinstance
  rather than casting directly.
- `tools/generate_header.py` modernised matplotlib calls:
  `add_axes` / `imshow extent` take float tuples; `plt.cm.cool`
  replaced with `plt.get_cmap("cool")`.
- `tools/gpu_benchmark.py` `BENCHMARKS` annotated
  `list[tuple[str, Callable[[], dict]]]`.
- Combined `mypy src/scpn_phase_orchestrator tools/` reaches 176
  files, 0 errors (from 16).

### Added — cross-platform tooling

- `tools/normalise_spdx_headers.py` — one-shot normaliser that
  converts the 6-line merged SPDX variant to the canonical 7-line
  form with `--dry-run` / `--apply` / `--verify` modes. Applied to
  632 files in this release.
- `tools/generate_grpc.py` — cross-platform Python port of
  `generate_grpc.sh`, callable from Windows without WSL.

### Added — FPGA synthesisable Verilog

- `KuramotoVerilogCompiler` now emits Q16.16 fixed-point Verilog that
  instantiates `cordic_sincos` from `spo-fpga/kuramoto_core.v` for
  every non-zero K_ij entry — replacing the previous simulation-only
  `$sin(...)` placeholder. 30-case test suite covers encoding,
  module structure, synthesisability, CORDIC instantiation and the
  summation chain.

### Added — observability

- Structured `logging.getLogger(__name__)` instrumentation on
  `server.py` (lifespan startup / shutdown, api.reset, api.step),
  `server_grpc.py` (Step / Reset RPCs) and `supervisor/policy.py`
  (regime + action count + knob list extras on every `decide()` call).

### Added — concurrent-safety primitives

- `threading.RLock()` around `UPDEEngine.step/run` and
  `StuartLandauEngine.step` so shared pre-allocated scratch arrays
  cannot be corrupted by concurrent callers (multi-client gRPC /
  WebSocket deployments).
- `SimulationState._lock` unified to `threading.Lock`; REST and gRPC
  now serialise against the same mutex.
- `GaianMeshNode` gained `__enter__` / `__exit__` so
  `with GaianMeshNode(...)` releases sockets on exit, including on
  exception paths. FastAPI `create_app` installs an
  `asynccontextmanager` lifespan that clears the event bus on
  shutdown.

### Added — constructor validation

- `UPDEEngine`, `SwarmalatorEngine`, `SimplicialEngine`, `DelayBuffer`,
  `DelayedEngine`, `InertialKuramotoEngine`, `OttAntonsenReduction`,
  `JaxUPDEEngine`, `JaxStuartLandauEngine` raise `ValueError` on
  non-positive `n` / `dt`, negative `sigma²`, zero dim, unknown
  integration method.
- `WebhookAlerter.cooldown_seconds`, `MetricBuffer.maxlen`,
  `PhaseSINDy.threshold / max_iter`, `LyapunovGuard.basin_threshold`,
  `EventBus.maxlen`, `PGBO.cost_weights` all gain up-front validation.

### Performance

- `reporting/plots.py` defers the matplotlib import to the first
  plot call. Importing `CoherencePlot` no longer triggers matplotlib
  backend init or font cache loading on CLI / server paths.
- Salvaged Rayon parallelisation for `chimera::local_order_parameter`,
  `bifurcation::trace_sync_transition`, `dimension`, `market`,
  `poincare`, `coupling_est`, `sindy`, `spo-wasm`, `active_inference`
  from the stalled perf branches. Tests + SPDX / ORCID / Contact
  headers preserved throughout. Dedicated criterion benchmarks added
  in `spo-engine/benches/parallel_bench.rs`.

### Changed

- SPDX headers normalised to canonical 7-line format across 632
  files (Python, Rust, YAML, TOML, Shell, Markdown). The previous
  6-line merged `SPDX-License-Identifier: ... | Commercial license
  available` variant is no longer present in-repo.
- `docs/reference/api/{coupling,monitor,upde}.md`, CHANGELOG and
  README no longer use internal quality tier names. Neutral
  descriptive language replaces them.
- Incidental `protoscience@anylum.li` email typo corrected to
  `protoscience@anulum.li` in 9 files.

- Preflight excludes JAX nn/ tests (CPU XLA too slow; tests run on GPU or in CI)
- Preflight excludes test_quantum_bridge_live.py (Qiskit Aer segfault on Windows)
- `pyproject.toml`: nn extras (`jax>=0.4, equinox>=0.11`), per-file E402 ignores
- Coverage/mypy: nn/ excluded from CI gate (JAX not available in CI environment)
- pip-audit: ignore CVE-2026-4539 (pygments transitive dep, no fix available)
- Ruff bumped 0.15.6 → 0.15.7
- Pre-commit ruff pinned to v0.15.7 (was v0.15.6, caused CI format divergence)
- GitHub Actions bumped: codeql-action 4.34.1, rust-toolchain, actions/cache 5.0.4, action-gh-release 2.6.1

### Tests — Phase-7 property-based invariants

- `test_property_monitors.py` (new, 6 tests) — PID non-negativity and
  empty-group zero-return; phase transfer entropy bounded by
  `log(n_bins)` for independent signals and for self-TE; Kuramoto
  supercritical monotonicity (R at K=1.0 is at least R at K=0.4 within
  a narrow frequency spread) and incoherent-state ceiling at K=0.
- `test_property_engine.py` (new, 4 tests) — UPDE ``step`` is
  equivariant under oscillator-index permutations (compared modulo
  2π on the torus); identity permutation is fixed bit-for-bit;
  Dense↔Sparse CSR parity for both Euler and RK4 across Hypothesis
  sparsity masks (10–90%).

### Tests — CI-tool defensive coverage

- `test_bench_compare_baseline.py` (new, 14 tests) — the CI
  benchmark-regression guard is now under test: PASS/FAIL branches,
  list + dict baseline layouts, missing-key / zero-baseline skip,
  CLI argv length and malformed JSON surfaces.
- `test_tools_normalise_spdx.py` (new, 23 tests) — SPDX split logic
  (`#` / `//` / bare), typo fix, `HEADER_SCAN_LIMIT`, excluded dirs
  and `.venv` prefixes, iter filter, dry-run vs apply atomicity,
  verify mode exit codes.
- `test_tools_coverage_guard.py` (new, 32 tests) — validator bounds
  (NaN/Inf rejected), domain parser (Windows-style paths included),
  Cobertura XML parser, thresholds schema, per-global / per-domain /
  per-file evaluation branches, main() integration.
- `test_tools_check_version_sync.py` (new, 9 tests) — pyproject /
  CITATION / Cargo version extraction; nested `[dependencies]
  version = ...` not mis-matched; mismatch and missing-file exits.
- `test_tools_check_module_linkage.py` (new, 15 tests) — module
  discovery (`__init__.py` excluded), import-path construction,
  linkage via dotted import or `test_<stem>` reference, allowlist
  schema validation, stale-entry detection, `--allow-stale-allowlist`
  bypass.

### Tests — S6 THIN file strengthening

- `test_ffi_parity.py` 4 → 15 (Sakaguchi lag, external drive,
  negative / asymmetric coupling, N=64 scale, degenerate zero state,
  run() batch, determinism, N=1 / antiphase / full-sync order
  parameters).
- `test_pac_parity.py` 3 → 14 (true Python ↔ Rust parity restored;
  parametrised bin counts; degenerate n_bins < 2; constant amplitude;
  fully synchronous; short series; matrix shape + diagonal).
- `test_sindy.py` 1 → 8 (zero-coupling sparsification; N=5 stability;
  threshold sparsifier contract; equation-dump format; empty input).
- `test_sparse_engine.py` 3 → 9 (zero CSR parity, RK45 50% density,
  fully-dense parity, Sakaguchi lag, invalid method, N=1 decouple).
- `test_sheaf_engine.py` 2 → 7 (zero restriction maps, D=1 long-run
  parity, per-dim external drive, single oscillator, wrap contract).
- `test_semantic_compiler.py` 2 → 12 (default layers / base freq;
  fusion / cell keyword routing; case-insensitive regex; decade
  scaling; eight oscillators per layer; empty prompt fallback).
- `test_quantum_bridge.py` 2 → 17 (constructor guards; import_artifact
  defaults and edges; import_knm validation; round-trip).
- `test_active_inference_agent.py` 2 → 11 (directionality,
  target_r bounds, learning rate effect, repeated-call stability).
- `test_viz_streamer.py` 2 → 11 (defaults, primitives, empty
  containers, multi-dim, list-of-arrays, numpy dtypes, broadcast
  no-client and before-start fast paths, deep nesting).
- `test_lsl_bridge.py` 3 → 12 (constructor defaults,
  HAS_LSL=False short-circuit, no-stream-found case, stop-before-start
  idempotence, pure / noisy / empty phase extraction, scrubbed
  error message).

### Added — Rust Path Expansion (36 → 53 spo-engine modules)

- 17 new Rust engine modules: simplicial, hypergraph, geometric, envelope, reduction, splitting, te_adaptive, prior, ethical, sleep_staging, evs, sindy, coupling_est, phase_extract, carrier, connectome, freq_id
- 17 new reference documentation pages (567+ lines each, 8 sections, verified benchmarks) for all new Rust modules
- Python `_HAS_RUST` auto-select wiring for 15 of 17 modules (coupling_est and phase_extract disabled — LAPACK/FFT faster)
- Rust test count: 243 → 567 (+324 tests across 17 modules)
- spo-ffi bindings: ~387 lines of new FFI wrapper functions
- Refactored 7 mega-functions (>50 lines) into composable helpers
- Benchmarked all 17 modules: speedups range from 2.4x (prior) to 96x (OA reduction), with 2 modules where Python/LAPACK is faster

### Added — nn/ Physics Validation Suite (194 tests, 13 phases)

- `tests/test_nn_physics_validation.py` through `_p13.py`: 194 automated physics tests validating the JAX nn/ module against analytical results
- `docs/reference/nn.md`: complete 677-line API reference for nn/ module (16 source files, 90+ symbols)
- `docs/reference/nn_physics_validation_plan.md`: validation plan with results, 14 findings register, full-suite verification
- `docs/guide/differentiable_kuramoto.md`: 7 new sections (Winfree, theta neuron, chimera, spectral, analytical inverse, training loop, GPU benchmarks)
- `benchmarks/results/gpu_benchmark_2026-03-29.json`: first local GPU validation (GTX 1060 6GB, JAX 0.9.2)
- 14 findings documented: K symmetry broken by training (#7, HIGH, confirmed by 3 codebases), UDE extrapolation NaN (#4, HIGH), BKT vs mean-field topology-dependent (#11, CRITICAL), inverse ill-conditioned at K=0 (#12), and 10 more
- First automated FIM (strange loop) validation: sync at K=0, gradient trainable, Lyapunov function V = -ΣK cos(Δθ) - λR²
- Cross-project sync with scpn-quantum-control (NB37-43) and sc-neurocore (v3.14.0)

### Added — Final Examples + Strategic Docs (23 → 25)

- `imprint_memory.py`: coupling that remembers past synchronisation (Hebbian memory)
- `petri_policy_demo.py`: Petri net FSM regime transitions + event bus
- `docs/guide/digital_twin.md`: how SPO fits into digital twin architectures
- `docs/guide/notebook_to_production.md`: exploration → deployment lifecycle
- `docs/competitive_comparison.md`: capability comparison table vs Brian2/TVB/neurolib/pyDSTool

### Added — Deep Physics Examples (17 → 23)

- `plasticity_learning.py`: Hebbian eligibility + TE-adaptive coupling evolving over time
- `ssgf_closure_loop.py`: geometry → dynamics → cost → gradient → geometry self-organisation
- `hodge_decomposition.py`: gradient vs curl vs harmonic coupling flow (3 cases)
- `stochastic_resonance.py`: noise improves synchronisation at optimal D*
- `multi_engine_comparison.py`: UPDE Euler/RK4 vs TorusEngine vs SplittingEngine
- `audit_replay_demo.py`: SHA-256 chain, deterministic replay, tamper detection

### Added — Interactive Tools & Media

- `tools/spo_studio.py`: Streamlit GUI — browse 33 domainpacks, tune K/ζ/Ψ knobs, live R(t) chart, regime timeline, per-layer breakdown (`streamlit run tools/spo_studio.py`)
- `docs/demo/index.html`: WASM interactive demo — 66KB Rust→WebAssembly Kuramoto in browser, real-time R(t) + phase portrait, sliders for N/K/spread/dt
- `docs/video_scripts.md`: 7 × 60-second demo scripts with voiceover text for Loom/OBS recording

### Added — Showcase Examples (12 → 17)

- `supervisor_advantage.py`: open-loop vs closed-loop coherence, quantified % improvement
- `failure_recovery.py`: inject coupling fault, detect R drop, boost remaining links, recover
- `cross_domain_universality.py`: same 4-line pattern across plasma, cardiac, power, traffic, neuro
- `scaling_showcase.py`: N=4 to N=1000 with wall-clock timing per step
- `inverse_coupling_demo.py`: learn hidden coupling matrix from observed phase trajectories

### Added — Adoption & Ecosystem

- `spo demo` CLI command: one-command full-stack demo for any domainpack
- 32-domainpack benchmark table in domainpack gallery (measured R values, Kaggle Linux)
- Kaggle reproducibility scripts: `tools/kaggle_demo_all32.py`, `tools/kaggle_mutation_test.py`
- 5 papers + 2 validation docs published on mkdocs site
- `.github/FUNDING.yml`: Polar.sh added for sponsorship
- 3 good first issues created (#27 OPC-UA, #28 ROS2, #29 theta neuron Equinox)
- Real-data ingestion examples: EEG file → Hilbert → phases, Prometheus → QueueWaves

### Added — Infrastructure Hardening

- `/api/health` deep health endpoint (engine + R + regime checks)
- `test_grpc_integration.py`: 6 in-process gRPC servicer tests (GetState, Step, Reset, GetConfig, layers)
- Trivy container security scanning in publish pipeline (blocks on CRITICAL/HIGH)
- GHCR image push (`ghcr.io/anulum/scpn-phase-orchestrator`) with version + latest tags
- Dockerfile HEALTHCHECK upgraded from import-only to `/api/health`
- Production guide: health check docs, GHCR registry, Trivy scanning, updated Dockerfile examples

### Added — Mutation Testing & Killer Tests

- `test_mutation_killers.py`: 32 tests targeting mutants that survived mutmut analysis (order_params.py: 16 survivors killed, numerics.py: 5 survivors killed)
- Mutation testing pipeline on Kaggle (mutmut 2.4.5, kernel: anulum/spo-mutmut-v2)
- Testing guide: mutation testing results, methodology, Kaggle/WSL instructions

### Added — Domain Examples (3 → 10)

- `examples/neuroscience_eeg.py`: 8-electrode EEG alpha-band synchronization with chimera detection
- `examples/cardiac_rhythm.py`: SA node pacemaker, AV block scenario, external drive recovery
- `examples/plasma_control.py`: tokamak MHD mode locking with Lyapunov guard
- `examples/traffic_flow.py`: 8-intersection green wave, link failure, coupling boost recovery
- `examples/epidemic_sir.py`: 6-region epidemic synchronization with transfer entropy causality
- `examples/swarmalator_dynamics.py`: phase-spatial coupling sweep (J=0 to J=2)
- `examples/stuart_landau_bifurcation.py`: Hopf bifurcation μ sweep, r → √μ analytical comparison

### Added — Cross-Engine Parity & Analytical Validation

- `test_engine_parity.py`: UPDE vs TorusEngine vs SplittingEngine vs Simplicial equivalence matrix; free rotation exact match across 3 engines; spectral K_c vs bifurcation simulation; Stuart-Landau r → √μ property-based proof
- `test_engine_rigor.py`: 27 dedicated tests for HypergraphEngine, market module, envelope solver, adjoint gradients, DelayBuffer/DelayedEngine
- `test_stress_scale.py`: N=1000 oscillators, T=50000 steps, OA analytical validation (K_c = 2Δ, R_ss formula, OA vs UPDE on Lorentzian)

### Added — Property-Based Test Suite (680+ new tests)

- 14 property-based test files (`test_prop_*.py`) proving mathematical invariants via hypothesis: Lyapunov spectrum bounds, Kaplan-Yorke dimension, basin stability, transfer entropy, Hodge decomposition, spectral graph theory, recurrence/RQA, chimera detection, winding numbers, Boltzmann weights, SSGF costs, delay embedding, EI balance, NPE, simplicial reduction, swarmalator/inertial dynamics, plasticity, stochastic injection
- `test_degenerate_edges.py`: 98 boundary tests (N=1, dt=0, zero coupling) across all 5 engine types
- `test_roundtrip_consistency.py`: 86 cross-module mathematical consistency proofs
- 6 new module test files: `test_ssgf_modules.py`, `test_upde_math.py`, `test_coupling_modules.py`, `test_drivers_oscillators.py`, `test_supervisor_modules.py`, `test_imprint_actuation.py`
- Expanded coverage-gap tests for bifurcation, dimension, embedding, recurrence, predictive supervisor
- Total: 2,420 → 3,008 tests (24.3% increase), 99.33% coverage

### Added — Testing Documentation

- `docs/guide/testing.md`: testing guide with hypothesis profiles, test architecture, invariant catalogue, contribution patterns

### Added — Differentiable Phase Dynamics (`nn/` module)

- `nn/functional.py`: `kuramoto_step`, `kuramoto_rk4_step`, `kuramoto_forward` — JAX differentiable Kuramoto with JIT, vmap, autodiff
- `nn/functional.py`: `simplicial_step`, `simplicial_rk4_step`, `simplicial_forward` — first differentiable 3-body Kuramoto (Gambuzza 2023)
- `nn/functional.py`: `stuart_landau_step`, `stuart_landau_rk4_step`, `stuart_landau_forward` — differentiable phase + amplitude dynamics
- `nn/functional.py`: `saf_order_parameter`, `saf_loss`, `coupling_laplacian` — spectral alignment function for topology optimization (Skardal & Taylor 2016)
- `nn/kuramoto_layer.py`: `KuramotoLayer` — equinox.Module with learnable K and ω
- `nn/stuart_landau_layer.py`: `StuartLandauLayer` — equinox.Module with learnable K, K_r, ω, μ
- `nn/bold.py`: `bold_from_neural`, `bold_signal` — Balloon-Windkessel BOLD generator (Friston 2000)
- `nn/reservoir.py`: `reservoir_drive`, `ridge_readout`, `reservoir_predict` — Kuramoto reservoir computing
- `nn/ude.py`: `UDEKuramotoLayer`, `CouplingResidual` — physics backbone + learned neural residual (UDE)
- `nn/inverse.py`: `infer_coupling`, `inverse_loss`, `coupling_correlation` — gradient-based inverse Kuramoto
- `nn/oim.py`: `oim_forward`, `extract_coloring`, `coloring_energy` — oscillator Ising machine for graph coloring

### Added — NumPy Dynamics Engines

- `upde/inertial.py`: `InertialKuramotoEngine` — second-order swing equation for power grids (Filatrella 2008)
- `upde/market.py`: `extract_phase`, `market_order_parameter`, `detect_regimes`, `sync_warning` — financial market regime detection
- `upde/swarmalator.py`: `SwarmalatorEngine` — coupled spatial + phase dynamics (O'Keeffe 2017)

### Added — Documentation

- 4 guide pages: Advanced Dynamics, Control Systems, Analysis Toolkit, Hardware & Deployment
- API reference page for nn/ module (mkdocstrings)
- Usage guide with code examples for all nn/ modules
- README capabilities section with full feature inventory

### Added — Rich API Documentation for Pre-existing Modules

- API reference pages rewritten for: stochastic engine, geometric engine,
  delay engine, Ott-Antonsen reduction, variational predictor, adjoint
  gradients, Hodge decomposition, three-factor plasticity, TE adaptive
  coupling, HCP connectome, MPC supervisor, chimera detection, EVS,
  PID, Lyapunov, entropy production, winding number, ITPC, transfer entropy
- Each page includes theory background, equations, usage examples, paper refs

### Added — Documentation Audit (2026-03-25)

- ARCHITECTURE.md rewritten: 9 UPDE engines, 15 monitors, nn/ module, ssgf/,
  autotune/, visualization/ — all 14 subpackages + 5 top-level modules documented
- Competitive analysis updated: JAX GPU, Lyapunov, AKOrN/XGI comparison, 10 use cases
- FAQ expanded: nn/ module, 9 engines, SSGF, inverse Kuramoto, OIM, stochastic
  resonance, Ott-Antonsen reduction (8 new entries)
- docs/index.md: 4 new feature cards (Differentiable, 9 Engines, 16 Monitors, Inverse)
- Gallery: notebooks table expanded 7 → 19 entries with descriptions
- Test/domainpack counts corrected across all docs (2200+ Python, 211 Rust, 32 packs)
- identity_coherence domainpack added to gallery, README, and all count references

## [0.5.0] - 2026-03-22

### Added

- Auto-tune pipeline: Hilbert phase extraction, DMD frequency ID, coupling estimation
- Visualization: D3 network graph, coupling heatmap, Three.js torus, phase wheel
- 7 new domainpacks (32 total): financial_markets, gene_oscillator, vortex_shedding, robotic_cpg, sleep_architecture, musical_acoustics, brain_connectome
- Information theory: transfer entropy, entropy production, PID synergy/redundancy
- Topology: Hodge decomposition, winding numbers, NPE
- SSGF: free energy (Langevin noise, Boltzmann weight)
- Safety: STL runtime monitor (rtamt), Modbus TLS adapter, Kani proof stubs
- Production: Helm chart, docker-compose (Redis+Prometheus+Grafana), Prometheus metrics exporter, Redis state store, gRPC streaming, WASM crate
- Publication: 4 paper drafts (JOSS, dual R+p_h1, SSGF identity, safety cert)
- Hardware: FPGA Verilog kuramoto_core.v (Zynq-7020, CORDIC)
- Clinical: ITPC, sleep staging, validation study protocol
- Consciousness model: chimera detection, 3-factor plasticity, psychedelic simulation, HCP connectome
- `bench/bench_stuart_landau.py` — Stuart-Landau engine benchmark harness
- `bench/baseline.json` — UPDE + SL baseline timing data (Python + Rust)
- `tests/test_geometry_walk.py` — geometry_walk domainpack spec/run/policy tests
- `tests/test_queuewaves_pipeline.py` — QueueWaves ConfigCompiler + PhaseComputePipeline tests
- `tests/test_coverage_gaps.py` — 119 tests covering CLI, PAC, physical oscillator, binding, validator, supervisor, order_params, audit, Stuart-Landau RK45 edge cases
- `tests/apps/queuewaves/test_server_coverage.py` — async FastAPI route tests (health, state, history, anomalies, WebSocket)
- `tests/apps/queuewaves/test_alerter_coverage.py` — Slack webhook formatting, cooldown edge cases
- `tests/apps/queuewaves/test_collector_coverage.py` — httpx error handling paths
- `# pragma: no cover` on Rust-only FFI import branches (12 source files)
- `ARCHITECTURE.md` — system overview, pipeline diagram, module map
- `SUPPORT.md` — help channels, security advisories link
- `GOVERNANCE.md` — decision process, project lead
- `CONTRIBUTORS.md` — contributor attribution
- `NOTICE.md` — AGPL compliance boundary table, third-party attribution
- `REUSE.toml` — REUSE 3.0 license compliance
- `Makefile` — 20 convenience targets (test, lint, fmt, docs, bench, bridge, etc.)
- `requirements.txt` / `requirements-dev.txt` — pinned dependency files
- `.gitattributes` — LF normalization, linguist overrides
- `_typos.toml` — domain-specific allowlist for typos checker
- `.github/FUNDING.yml` — sponsorship links
- `.github/workflows/pre-commit.yml` — pre-commit hook enforcement in CI
- `.github/workflows/codeql.yml` — CodeQL semantic security analysis (weekly + PR)
- `.github/workflows/scorecard.yml` — OpenSSF Scorecard (weekly + push)
- `.github/workflows/stale.yml` — auto-close stale issues/PRs (60+14 day lifecycle)
- `.github/workflows/release.yml` — automated GitHub Release with changelog extraction and SBOM
- `src/scpn_phase_orchestrator/exceptions.py` — centralized exception hierarchy (`SPOError`, `BindingError`, `ValidationError`, `ExtractorError`, `EngineError`, `PolicyError`, `AuditError`)
- `resolve_extractor_type()` in `binding/types.py` — maps aliases (`physical`/`informational`/`symbolic`) to algorithm names (`hilbert`/`event`/`ring`)
- `Discussions` link in `[project.urls]`
- `spo report` command: coherence summary from audit log (text + `--json-out`)
- `spo replay --verify` for Stuart-Landau logs (chained phase-amplitude replay)
- `ReplayEngine.verify_determinism_sl_chained()` for SL audit log verification
- `linux-aarch64` wheel target in `publish.yml`

### Fixed

- **Contract drift**: Loader now resolves extractor_type aliases to algorithm names at parse time. Both `physical` and `hilbert` are valid input; internally normalized to algorithm names.
- **Audit hash chain**: `_write_record` strips `_hash` key before digest to prevent user-data collision
- **Stuart-Landau coupling**: clamp `r >= 0` in `_derivative` to prevent sign-flip in RK intermediate stages
- **CLI audit logger**: simulation loop wrapped in `try/finally` to guarantee `close()` on exception
- **Hilbert guard**: `PhysicalExtractor.extract()` validates signal shape before transform
- **Lag model**: `build_alpha_matrix` uses `carrier_freq_hz` for correct seconds→radians conversion
- **Exception swallowing**: `except Exception` → `except ImportError` in stuart_landau.py and pac.py
- **Coupling diagonal**: layer-scoped K update zeros `knm[idx,idx]` after row/column scaling
- **Regime state machine**: CRITICAL must pass through RECOVERY before NOMINAL
- **Geometry projection**: `project_knm` zeros diagonal after constraint projection (Rust parity)
- **Zeta lower bound**: `cli.py` zeta accumulation clamped to `max(0.0, ...)` to prevent negative drive
- **Control period**: `control_period_s` from binding spec now gates supervisor/policy evaluation interval
- **Gallery doc**: corrected "all notebooks validated in CI" to reflect actual 5/24 coverage

### Changed

- `build_nengo_network()` replaced with pure-NumPy `build_numpy_network()` (old name kept as alias)
- `nengo` optional extra is now empty (nengo 4.x incompatible with NumPy 2.x)
- Coverage guard thresholds raised to 95% global and per-domain
- CI installs `plot` extra for full matplotlib coverage
- `SECURITY.md` — updated supported versions, added Security Advisories link
- `__init__.py` public API expanded: +`AuditLogger`, `BoundaryObserver`, `CouplingBuilder`, `RegimeManager`, `SPOError`, `SupervisorPolicy`
- FFI: `PyStuartLandauStepper.run()` exposed via PyO3
- Coverage guard: reporting threshold raised from 40% to 90%
- `system_overview.md`: added RK45 to methods list, 5 missing data structures to key structures table
- `CONTRIBUTING.md`: added `boundaries:`, `actuators:`, and `policy.yaml` examples
- `ROADMAP.md`: corrected v0.4.1 test counts (1011 Python, 180 Rust)
- `ASSUMPTIONS.md`: corrected CFL and max_dt line references
- `upde_numerics.md`: CFL formula corrected from `1` to `pi` (matching code and ASSUMPTIONS.md)
- `policy_dsl.md`: domainpack count corrected (12/17 → 24/24), added 5 amplitude metrics to fields table
- `index.md`: Policy DSL label changed from "planned v0.2" to "v0.2+"
- `01_new_domain_checklist.md`: policy.yaml example updated to current schema
- `README.md`: 3 missing domainpacks added (autonomous_vehicles, network_security, satellite_constellation)
- `VALIDATION.md`: test counts and domain count updated (1011/180/24)
- `CITATION.cff`: added `abstract` field
- `bio_stub/README.md`: corrected boundary severity (lower: soft, not hard)
- `safety_tier` runtime warning for non-research tiers
- `pyproject.toml`: `scpn-all` extra now requires `spo-kernel>=0.2.0` (was stale `>=0.1.1`)
- `docs/index.md`: added 6 missing nav entries to match `mkdocs.yml` (concepts, specs, gallery)
- `mkdocs.yml`: added `references.bib` to Reference nav section
- `README.md`: quickstart now includes `spo scaffold` example
- `ruff.lint.ignore`: added `S603` (subprocess in tests is expected)
- `CHANGELOG.md`: corrected QueueWaves path from `apps/queuewaves/` to full module path

## [0.4.1] - 2026-03-04

### Added

- **Rust `StuartLandauStepper`** — phase-amplitude ODE integrator in `spo-engine/src/stuart_landau.rs` with Euler/RK4/RK45, zero-alloc scratch, 12 inline tests
- **Rust PAC** — `modulation_index` and `pac_matrix` in `spo-engine/src/pac.rs` (Tort et al. 2010), 5 inline tests
- **FFI `PyStuartLandauStepper`** — PyO3 wrapper delegating to Rust Stuart-Landau stepper
- **FFI `pac_modulation_index` / `pac_matrix_compute`** — PAC functions exposed to Python
- Python `StuartLandauEngine` auto-delegates to Rust when `spo_kernel` available
- Python `modulation_index()` auto-delegates to Rust when `spo_kernel` available
- PAC-driven policy rules: `pac_max`, `mean_amplitude`, `subcritical_fraction`, `amplitude_spread`, `mean_amplitude_layer` metrics in `_extract_metric`
- Amplitude configs (`amplitude:` YAML block) for 6 domainpacks: neuroscience_eeg, cardiac_rhythm, plasma_control, firefly_swarm, rotating_machinery, power_grid
- `pac_gating_alert` and `subcritical_recovery` policy rules for all 6 amplitude domainpacks
- `CoherencePlot` matplotlib implementations: `plot_r_timeline`, `plot_regime_timeline`, `plot_action_audit`, `plot_amplitude_timeline`, `plot_pac_heatmap`
- 4 Rust benchmarks: `sl_euler_step_n64`, `sl_rk4_step_n64`, `sl_1000steps_n64`, `pac_mi_n1000`
- ~30 new Python tests across 5 test files (total ~895)

## [0.4.0] - 2026-03-04

### Added

- **Stuart-Landau amplitude engine** — `StuartLandauEngine` integrates coupled phase-amplitude ODEs (Acebrón et al. 2005, Rev. Mod. Phys.): `dr_i/dt = (μ - r²)r + ε Σ K^r_ij r_j cos(θ_j - θ_i)`. Euler/RK4/RK45 methods, pre-allocated scratch arrays, amplitude clamping, weighted order parameter.
- **Phase-amplitude coupling (PAC)** — `modulation_index()` (Tort et al. 2010), `pac_matrix()`, `pac_gate()` in `upde/pac.py`
- **Modulation envelopes** — `extract_envelope()` (sliding-window RMS), `envelope_modulation_depth()`, `EnvelopeState` in `upde/envelope.py`
- `AmplitudeSpec` dataclass in binding types; `amplitude:` YAML block activates Stuart-Landau mode
- `CouplingState.knm_r` — amplitude coupling matrix alongside phase coupling
- `CouplingBuilder.build_with_amplitude()` for joint phase + amplitude coupling
- `ImprintModel.modulate_mu()` — imprint-dependent bifurcation parameter modulation
- `LayerState.mean_amplitude`, `LayerState.amplitude_spread` (backward-compatible defaults)
- `UPDEState.mean_amplitude`, `UPDEState.pac_max`, `UPDEState.subcritical_fraction`
- CLI `run` command branches on amplitude mode: builds `StuartLandauEngine`, computes PAC, tracks envelope metrics
- Audit logger records `amplitude_mode` in header; replay reconstructs correct engine type
- ~80 new tests across 7 new test files (total ~860)

### Changed

- `AuditLogger.log_header()` accepts `amplitude_mode` parameter
- `ReplayEngine.build_engine()` returns `StuartLandauEngine` when header has `amplitude_mode=True`
- Binding validator rejects `amplitude.epsilon < 0` and non-finite `amplitude.mu`

## [0.3.0] - 2026-03-04

### Added

- **Petri net regime FSM** — `PetriNet`, `Place`, `Arc`, `Transition`, `Marking`, `Guard` for multi-phase protocol sequencing
- **`PetriNetAdapter`** — maps Petri net markings to `Regime` values with highest-severity-wins priority
- **`ProtocolNetSpec`** — binding spec `protocol_net:` key for declarative protocol sequencing in YAML
- **Event-driven transitions** — `EventBus` + `RegimeEvent` pub/sub system with bounded history
- **`RegimeManager.force_transition()`** — bypasses cooldown and hysteresis hold
- **`RegimeManager.transition_history`** — deque of (step, prev, new) tuples (maxlen=100)
- **`hysteresis_hold_steps`** — consecutive-step requirement for soft downward transitions
- **`BoundaryObserver` event wiring** — posts `boundary_breach` events to EventBus
- **SNN controller bridge** (`SNNControllerBridge`) — pure-numpy LIF rate model + Nengo/Lava optional backends
- `nengo` and `lava` optional dependency groups
- Event kinds: `boundary_breach`, `r_threshold`, `regime_transition`, `manual`, `petri_transition`
- CLI wires EventBus, BoundaryObserver events, and Petri net when binding spec declares `protocol_net:`
- Rust `RegimeManager.force_transition()` and `transition_log` for FFI contract parity
- ~90 new tests across 5 new test files

### Changed

- `SupervisorPolicy` accepts optional `petri_adapter` argument; when present, `decide()` delegates regime to Petri net
- `BoundaryObserver.observe()` accepts optional `step` kwarg for event attribution
- `RegimeManager` constructor accepts `event_bus` and `hysteresis_hold_steps` params
- `adapters/__init__.py` exports `SNNControllerBridge`

## [0.2.0] - 2026-03-04

### Added

- **Compound policy DSL** — `CompoundCondition` with AND/OR logic over multiple `PolicyCondition` triggers
- **Action chains** — `PolicyRule.actions` accepts a list of `PolicyAction` items fired on a single trigger
- **Rule rate-limiting** — per-rule `cooldown_s` and `max_fires` fields
- **`stability_proxy` metric** in policy conditions (global mean R)
- **OpenTelemetry export** — `OTelExporter` with span instrumentation, gauge metrics (`spo.r_global`, `spo.stability_proxy`), step counter; no-op fallback when `opentelemetry-api` is absent
- `otel` optional dependency group (`opentelemetry-api>=1.20`, `opentelemetry-sdk>=1.20`)
- Pre-commit hook for version consistency check across pyproject.toml, CITATION.cff, Cargo.toml
- **QueueWaves** — real-time microservice cascade failure detector (`src/scpn_phase_orchestrator/apps/queuewaves/`)
  - PrometheusCollector with persistent async httpx client and ring buffers
  - PhaseComputePipeline wrapping UPDE engine for Kuramoto phase analysis
  - AnomalyDetector: retry-storm, cascade-propagation, chronic-degradation
  - WebhookAlerter with deduplication and Slack/generic webhook formats
  - FastAPI server with REST API, WebSocket streaming, Prometheus exposition
  - Single-file HTML dashboard (R timeline, phase wheel, alert table)
  - CLI subcommands: `spo queuewaves serve`, `spo queuewaves check`
  - Graceful shutdown with task cancellation and resource cleanup
  - 60 tests, coverage >90%
- 12 new domainpacks: cardiac_rhythm, circadian_biology, chemical_reactor, epidemic_sir, firefly_swarm, laser_array, manufacturing_spc (upgraded), neuroscience_eeg, pll_clock, power_grid, rotating_machinery, swarm_robotics (total: 21)
- 3 adapter bridges: FusionCoreBridge, PlasmaControlBridge, QuantumControlBridge
- RK45 adaptive integration with configurable tolerance and max-step limits
- PolicyEngine: declarative YAML rules with regime/metric triggers
- ActionProjector wiring for supervisor → actuation pipeline
- BindingLoadError exception and validator guards for malformed specs
- Phase-synchronization control theory docs (scope-of-competence, hardware pipeline)
- Synchronization manifold header image
- Queuewaves retry-storm demo notebook
- **Deterministic replay** from audit.jsonl with chained phase-vector verification
  - `AuditLogger.log_header()` writes engine config (n, dt, method, seed)
  - `AuditLogger.log_step()` now records full UPDE inputs (phases, omegas, knm, alpha, zeta, psi)
  - `ReplayEngine.verify_determinism_chained()` replays logged steps and compares output phases
  - `ReplayEngine.build_engine()` reconstructs UPDEEngine from header record
  - CLI `spo replay --verify` validates reproducibility within tolerance (atol=1e-6)
  - CLI `spo run --seed` makes initial RNG seed configurable and logged

### Fixed

- **[P0]** Rust `ImprintModel.modulate_lag` added row-wise `m[i]` offset; now uses `m[i] - m[j]` preserving antisymmetry
- **[P0]** CLI `run` silently dropped `K` and `Psi` supervisor actions; now applies coupling scaling and target phase
- **[P0]** CLI `stability_proxy` used only first layer R; now uses mean R across all layers
- **[P1]** Rust `PhysicalExtractor` quality hardcoded to 1.0; now computes envelope coefficient-of-variation
- **[P1]** `compute_plv` silently truncated mismatched arrays; now raises `ValueError` / `SpoError::InvalidDimension`
- All domainpack binding specs use semver (`0.1.0` not `0.1`)
- 9 mypy type errors in bridges and CLI resolved
- CI: queuewaves optional deps installed for test coverage
- Ruff format violations in audit/logger.py and tests/test_audit_replay.py

### Changed

- `PolicyRule` now uses `actions: list[PolicyAction]` instead of top-level knob/scope/value/ttl_s fields
- `PolicyRule.condition` accepts both `PolicyCondition` and `CompoundCondition`
- `PolicyEngine` tracks per-rule fire counts and cooldown timestamps
- `OTelAdapter` stub replaced by production `OTelExporter` class
- FFI `PyUPDEStepper` accepts `n_substeps` parameter
- FFI `PyCoherenceMonitor` exposes `detect_phase_lock` with full CLA matrix
- `ImprintState` and `CouplingState` are frozen dataclasses
- CI: PRs to `develop` branch trigger CI; FFI test job runs full test suite
- CI: install `.[dev,queuewaves]` in all jobs for full coverage
- Previous sprints 1–9 entries moved to [0.1.1] section below
- Repo hygiene: PEP 639 classifier fix, pre-commit pins, stub exports

## [0.1.1] - 2026-03-02

### Fixed

- **[P0]** `verify_determinism` compared global R against mean-of-layer-R (different quantities); now compares against `stability_proxy`
- **[P0]** `UPDEEngine.step()` accepted shape-mismatched arrays silently; now validates all input shapes
- **[P0]** Rust `UPDEStepper` validated `n_substeps` but ignored it (always 1); now loops `n_substeps` iterations at `sub_dt = dt / n_substeps`
- **[P0]** Rust `LagModel` propagated NaN distances into alpha matrix; now rejects NaN/Inf distances with `IntegrationDiverged`
- **[P0]** `RegimeManager.transition()` took redundant `current` param that could diverge from `self._current`; removed for Python↔Rust parity
- **[P0]** Merge duplicate `validate_binding_spec` — canonical version now in `validator.py` with all checks merged
- **[P1]** `InformationalExtractor` theta always cancelled to ~0; use median freq × total time
- **[P1]** Python `ImprintModel.modulate_lag` added row-wise offset; use `m[i] - m[j]` (antisymmetric)
- **[P1]** CLI scaffold generated `version: '0.1'` (fails validator); now `'0.1.0'`
- **[P1]** CLI `run` did not compute `cross_layer_alignment`; now uses `compute_plv` between layer pairs
- **[P1]** CLI zeta had no TTL expiry; now decrements TTL counter and resets to 0 on expiry
- **[P1]** Rust UPDE stepper did not check omegas/knm for NaN/Inf; now rejects with `IntegrationDiverged`
- **[P1]** `PhysicalExtractor._snr_estimate` always returned ~1.0; replaced with envelope-CV metric
- **[P1]** `UPDEEngine.compute_order_parameter` reimplemented inline; now delegates to canonical implementation
- **[P1]** `AuditLogger` file writes never flushed; switched to line-buffered I/O
- **[P1]** CLI `run` command ignored spec drivers, boundaries, and actuators; rewritten to wire supervisor

### Changed

- `BoundaryState.soft_warnings` renamed to `soft_violations` for Rust parity
- 7 source files import `TWO_PI`/`HAS_RUST` from `_compat` instead of redefining
- `RegimeManager.transition()` takes only `proposed` param (breaking: callers updated)
- Rust `event_phase` uses median freq × total time (matches Python fix)
- ROADMAP domainpack names match actual directory names
- CONTRIBUTING import path corrected: `extractors/` → `oscillators/`
- `spo-types`: `serde_json` moved to `[dev-dependencies]`
- CHANGELOG heading `Improved` → `Changed` per Keep a Changelog spec
- CLI import path uses canonical `from scpn_phase_orchestrator.binding import validate_binding_spec`
- `oscillators/__init__.py` exports `PhysicalExtractor`, `InformationalExtractor`, `SymbolicExtractor`, `PhaseQualityScorer`
- `adapters/__init__.py` exports `SCPNControlBridge`
- Rust: `Debug` impl for `UPDEStepper`, `#[derive(Debug)]` for `ImprintModel`, `LagModel`
- Rust: doc comments on all public types
- Migrate remaining probe-imports to `importlib.util.find_spec` with lazy imports
- Remove dead `_HAS_RUST` assignments from regimes.py, coherence.py
- Add `#[must_use]` to all pure public Rust functions
- Add crate-level `//!` doc comments to all crates
- Refactor physical.rs Pass 1 to `iter_mut().zip()` iterators
- Make `LockSignature`, `LayerState`, `UPDEState` frozen dataclasses
- CI: add pip + cargo caching, replace manual `cargo-audit` install with `rustsec/audit-check` action
- Add `Documentation` and `Changelog` URLs to `project.urls` (PyPI sidebar)

### Added

- `src/scpn_phase_orchestrator/_compat.py` — shared `TWO_PI`, `HAS_RUST` constants
- `src/scpn_phase_orchestrator/py.typed` — PEP 561 marker
- `tools/check_version_sync.py` — version sync check across pyproject.toml, CITATION.cff, Cargo.toml
- `.dockerignore` — excludes .git, target, caches, site
- CI lint job runs `check_version_sync.py`
- Publish preflight runs Rust clippy + tests
- PyPI and docs badges in README
- `repository` field in Cargo workspace metadata
- 4 new validator tests, 5 hypothesis property tests, 4 coupling lags tests, 4 coupling templates tests, 2 physical extractor tests

## [0.1.0] - 2026-03-01

### Added

- UPDE engine with Euler/RK4 integration and pre-allocated scratch arrays
- 3-channel oscillator model: Physical, Informational, Symbolic (P/I/S)
- Coupling matrix (Knm) management with exponential decay and template switching
- Supervisor with RegimeManager (NOMINAL/DEGRADED/CRITICAL/RECOVERY) and policy actions
- Actuation mapper and ActionProjector for domain-agnostic output binding
- Memory imprint model with exponential decay and coupling/lag modulation
- Boundary observer (soft/hard violations) feeding regime decisions
- CLI entry point (`spo`) with init, run, replay, status commands
- 4 domainpacks: minimal_domain, queuewaves, geometry_walk, bio_stub
- Binding spec JSON Schema for domainpack configuration and validation
- PhaseExtractor base class for domain-specific signal intake
- Assumption registry (`docs/ASSUMPTIONS.md`) documenting all empirical thresholds
- Bibliography (`docs/references.bib`) with 10 canonical references (Kuramoto, Acebrón, Sakaguchi, Strogatz, Dörfler, Lachaux, Gabor, Pikovsky, Hairer, Courant)
- Citation metadata (`CITATION.cff`) for Zenodo and academic databases
- Coverage regression guard (`tools/coverage_guard.py`) enforcing 90% line coverage
- Module linkage guard (`tools/check_test_module_linkage.py`) requiring test files for all source modules
- Rust kernel (`spo-kernel/`) with PyO3 bindings for UPDEEngine, RegimeManager, CoherenceMonitor

[Unreleased]: https://github.com/anulum/scpn-phase-orchestrator/compare/v2.0.0...HEAD
[2.0.0]: https://github.com/anulum/scpn-phase-orchestrator/compare/v1.7.1...v2.0.0
[1.7.1]: https://github.com/anulum/scpn-phase-orchestrator/compare/v1.7.0...v1.7.1
[1.7.0]: https://github.com/anulum/scpn-phase-orchestrator/compare/v1.6.0...v1.7.0
[1.6.0]: https://github.com/anulum/scpn-phase-orchestrator/compare/v1.5.0...v1.6.0
[1.5.0]: https://github.com/anulum/scpn-phase-orchestrator/compare/v1.4.3...v1.5.0
[1.4.3]: https://github.com/anulum/scpn-phase-orchestrator/compare/v1.4.2...v1.4.3
[1.4.2]: https://github.com/anulum/scpn-phase-orchestrator/compare/v1.4.1...v1.4.2
[1.4.1]: https://github.com/anulum/scpn-phase-orchestrator/compare/v1.4.0...v1.4.1
[1.4.0]: https://github.com/anulum/scpn-phase-orchestrator/compare/v1.3.1...v1.4.0
[1.3.1]: https://github.com/anulum/scpn-phase-orchestrator/compare/v1.3.0...v1.3.1
[1.3.0]: https://github.com/anulum/scpn-phase-orchestrator/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/anulum/scpn-phase-orchestrator/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/anulum/scpn-phase-orchestrator/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/anulum/scpn-phase-orchestrator/compare/v0.12.0...v1.0.0
[0.11.0]: https://github.com/anulum/scpn-phase-orchestrator/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/anulum/scpn-phase-orchestrator/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/anulum/scpn-phase-orchestrator/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/anulum/scpn-phase-orchestrator/compare/v0.6.6...v0.8.0
[0.6.6]: https://github.com/anulum/scpn-phase-orchestrator/compare/v0.6.5...v0.6.6
[0.6.5]: https://github.com/anulum/scpn-phase-orchestrator/compare/v0.6.4...v0.6.5
[0.6.4]: https://github.com/anulum/scpn-phase-orchestrator/compare/v0.6.3...v0.6.4
[0.6.3]: https://github.com/anulum/scpn-phase-orchestrator/compare/v0.6.2...v0.6.3
[0.6.2]: https://github.com/anulum/scpn-phase-orchestrator/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/anulum/scpn-phase-orchestrator/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/anulum/scpn-phase-orchestrator/compare/v0.5.11...v0.6.0
[0.5.11]: https://github.com/anulum/scpn-phase-orchestrator/compare/v0.5.10...v0.5.11
[0.5.10]: https://github.com/anulum/scpn-phase-orchestrator/compare/v0.5.9...v0.5.10
[0.5.9]: https://github.com/anulum/scpn-phase-orchestrator/compare/v0.5.8...v0.5.9
[0.5.8]: https://github.com/anulum/scpn-phase-orchestrator/compare/v0.5.0...v0.5.8
[0.5.0]: https://github.com/anulum/scpn-phase-orchestrator/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/anulum/scpn-phase-orchestrator/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/anulum/scpn-phase-orchestrator/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/anulum/scpn-phase-orchestrator/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/anulum/scpn-phase-orchestrator/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/anulum/scpn-phase-orchestrator/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/anulum/scpn-phase-orchestrator/releases/tag/v0.1.0
