<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SCPN Phase Orchestrator — threat model -->

# Threat Model — SCPN Phase Orchestrator

This document states what SPO protects, who can supply input to it, which threats
are answered by code in this repository and which are not. Each rule names the
module that implements it. [SECURITY.md](https://github.com/anulum/scpn-phase-orchestrator/blob/main/SECURITY.md)
gives the reporting route and the operational detail of the audit keys and the
dependency audits. [Safety Analysis](SAFETY_ANALYSIS.md) covers hazards of the
controlled process, which are not security threats.

---

## 1. Scope

SPO is a library and a set of optional local services. It computes phase
dynamics, supervises regimes and **proposes** control actions. It is not a
safety instrumented system, and it holds no credential for a plant, a device or a
quantum backend.

In scope: the Python package, the Rust kernel, the optional servers, the
adapters, the audit log, the release artefacts and the CI that builds them.

Out of scope: the security of the host, the network and the plant; the
correctness of a domainpack's physics; the Studio frontend's browser
environment; third-party services an adapter connects to.

## 2. Assets

| Asset | Why it matters |
|-------|----------------|
| Integrity of a proposed control action | A wrong proposal can mislead an operator or a downstream controller |
| Integrity and order of the audit log | It is the evidence of what the supervisor saw and proposed |
| Audit signing keys | Whoever holds the HMAC key can sign records |
| Integrity of released artefacts | Users install wheels, the sdist and the container image |
| Availability of a running service | A supervisor that stops responding stops supervising |

## 3. Trust boundaries and entry points

| Entry point | Supplied by | Trust | Handling |
|-------------|-------------|-------|----------|
| Binding specification and policy YAML | Domainpack author | Untrusted until validated | Loaded with safe YAML loaders only. Binding specifications are checked against the schema and refuse duplicate keys in `binding/loader.py`. Policy files are read with `yaml.safe_load` in `supervisor/policy_rules.py`, which does not refuse duplicate keys. The executable-payload check in `binding/validator.py` runs only when asked for with `spo validate --security` or `--hard` (`runtime/cli/binding.py`), not on every load |
| Files shipped beside a binding | Domainpack author | Untrusted | `binding/security_scan.py` reports dynamic evaluation, unsafe deserialisation, unsafe YAML tags and shell execution without importing or running the files |
| Phase arrays and coupling matrices | Caller | Untrusted values | Shape, finiteness and sign checks at the public boundary and in the kernel |
| Quantum receipts | Another producer or a file | Untrusted bytes | Byte and nesting limits before parsing, duplicate members refused, digests recomputed; see `adapters/quantum_import_receipt.py`, `adapters/quantum_program_receipt.py` |
| QPU data artefacts | Another producer or a file | Untrusted bytes | `artifacts/qpu_data.py` checks the schema version and the label types and recomputes the digests. It reads at most 32 MiB of a file and refuses a larger one |
| Supervisor checkpoints and phase array files | A file | Untrusted bytes | `nn/supervisor/checkpoint.py` verifies the state digest of a version 2 checkpoint before deserialising it; a version 1 checkpoint carries no digest and is refused unless the caller passes `accept_unverified_v1=True`. Phase arrays are read with pickling disabled in `runtime/cli/binding.py` |
| HTTP, WebSocket and gRPC requests | Network peer | Untrusted | `runtime/server.py`, `apps/queuewaves/server.py`, `runtime/server_grpc.py`, and the broadcast-only WebSocket of `visualization/streamer.py`; see section 4 and the residual risks |
| JSON text from outside the process | A file, a message or a network peer | Untrusted | `_json_input.py` refuses more than 100 nested levels and integers of more than 308 digits as malformed JSON, so a text cannot make a reader raise an error it does not handle |
| UDP mesh heartbeats | Network peer | Untrusted | `adapters/gaian_mesh_bridge.py` drops a malformed datagram and keeps listening; see the residual risks |
| Outbound HTTP endpoints | Configuration | Semi-trusted | `_http.py` restricts openers to HTTP and HTTPS; QueueWaves scrapes and alerts through an HTTP client in `apps/queuewaves/collector.py` and `apps/queuewaves/alerter.py` |
| Industrial, telemetry and hub endpoints | Configuration | Semi-trusted | `adapters/modbus_tls.py` and `adapters/redis_store.py` enforce transport security (the second for any host other than loopback). `adapters/hardware_io.py` (Modbus TCP, including register writes), `adapters/mqtt_bridge.py` (TLS off by default), `adapters/opcua_bridge.py` (open unless a security policy is configured, which it then enforces), `adapters/synchrophasor_client.py` and `adapters/synapse_channel_bridge.py` leave transport security to the operator's configuration and network |
| Plugin capabilities | Plugin author | Untrusted until admitted | `plugins/registry/policy.py`: runtime loading is off unless a policy permits it |
| Native accelerators | This repository's build | Trusted build output | Loaded from repository-owned paths; see the residual risks |
| Environment variables | Operator | Trusted | Carry the API keys and the audit keys |

## 4. Threats and the rules that answer them

| ID | Threat | Rule | Where |
|----|--------|------|-------|
| T-1 | A binding or policy file executes code when loaded | Only safe YAML loaders are used; the package contains no unsafe YAML load, `eval`, `exec`, `pickle` or `marshal` call. A separate check for executable-looking payloads is available on request (`spo validate --security`) | `binding/loader.py`, `supervisor/policy_rules.py`, `binding/validator.py`, `runtime/cli/binding.py` |
| T-2 | A domainpack of unknown origin runs code when its scenarios are executed | A review-only static scan lists dangerous patterns before the user decides to trust the pack | `binding/security_scan.py` |
| T-3 | Non-finite or malformed numeric input corrupts the dynamics | Inputs are checked for shape and finiteness before use; the kernel rejects non-finite values | `_validation.py`, `spo-kernel/crates/spo-engine/src/upde.rs` |
| T-4 | A stored record is altered, or a record of another shape is read as valid | Readers recompute digests, refuse unknown schema versions and refuse non-string layer labels by name before any digest check | `artifacts/qpu_data.py` |
| T-5 | A crafted receipt exhausts memory or the parser | Byte and nesting limits are checked before any object is built; an evaluation over its budget reports a reading state without doing matrix work | `adapters/quantum_import_receipt.py`, `adapters/quantum_program_receipt.py` |
| T-6 | An unauthenticated peer drives a production service | In production mode a service refuses to start without an API key and keys are compared in constant time. Authentication and rate limiting cover every QueueWaves API route and its stream and every gRPC call. Every address of `runtime/server.py` except `GET /api/health` needs the key or the session of a browser that signed in with it; the rate limit covers its two state-changing routes (`POST /api/step`, `POST /api/reset`), and the number of its streams is bounded | `runtime/network_security.py`, `runtime/http_access.py`, `runtime/server.py`, `apps/queuewaves/server.py`, `runtime/server_grpc.py` |
| T-7 | A service is reachable from the network by accident | The HTTP servers, the visualisation stream and the mesh node bind to the loopback address unless the operator chooses another. The container images choose another; see the residual risks | `runtime/cli/serve.py`, `apps/queuewaves/server.py`, `apps/queuewaves/config.py`, `visualization/streamer.py`, `adapters/gaian_mesh_bridge.py` |
| T-8 | An outbound request is redirected to a local file or another scheme | Openers carry no file, FTP or data handler | `_http.py` |
| T-9 | A Modbus endpoint is impersonated | Server certificate verification and host-name checking are always on; the client authenticates with a certificate | `adapters/modbus_tls.py` |
| T-10 | A plugin runs without consent | Plugin runtime loading is disabled by default and needs an explicit load policy | `plugins/registry/policy.py` |
| T-11 | The audit log is altered after the fact | Each record carries the hash of the previous one; records are HMAC-signed when a key is configured; the chain tip can be sealed with a post-quantum signature; deterministic replay detects divergence | `runtime/audit_logger.py`, `runtime/audit_signing.py`, `runtime/audit_pqc.py`, `runtime/replay.py` |
| T-12 | A proposal changes a parameter faster or further than the actuator allows | Projection onto bounds and rate limits; hard violations force the critical regime; limits are observed independently of the supervisor | `actuation/constraints.py`, `supervisor/regimes.py`, `monitor/boundaries.py` |
| T-13 | A co-simulation master repeats a step to move a rate-limited proposal twice | A step must advance time; a refused call changes no state | `adapters/fmi_cosimulation.py` |
| T-14 | A dependency with a known vulnerability, or a tampered action, enters a build | Actions are pinned by commit; locks are audited on every run; runner egress is recorded; pull requests get a dependency review | `.github/workflows/ci-security-assurance.yml`, `.github/workflows/dependency-review.yml`, `tools/pnpm_audit_gate.py` |
| T-15 | A released artefact is replaced | The container image is scanned, gets a build provenance attestation and a keyless signature. Wheels and the sdist are published to PyPI through trusted publishing, without a long-lived token. The release sdist and its SBOM get a build provenance attestation, and an optional post-quantum signed one when a signing seed is configured | `.github/workflows/publish.yml`, `.github/workflows/release.yml` |
| T-16 | A parser crashes on hostile policy input | The policy loader is fuzzed on pull requests and on demand | `.github/workflows/clusterfuzzlite.yml` |

## 5. Residual risks

These are known and not removed by this repository.

- **Development mode is unauthenticated.** Outside production mode the HTTP,
  WebSocket and gRPC services accept requests without a key when none is
  configured. They bind to loopback by default; binding them to another address
  without production mode exposes them.
- **The health of the simulation server stays open in production mode.**
  `GET /api/health` in `runtime/server.py` says to any peer that can reach the
  port whether the engine, the coherence and the regime are in order, so that a
  probe needs no key. It gives no values.
- **A browser session of the simulation server is a bearer token.** Whoever
  copies the cookie from a browser uses the server until the session ends after
  twelve hours, at the sign-out or with the process. Scripts cannot read the
  cookie, and another page can neither change the simulation nor open the stream
  with it. Without TLS in front of the server the key and the cookie cross the
  network in clear.
- **The visualisation stream has no authentication.**
  `visualization/streamer.py` broadcasts phase states to every client that
  connects. It accepts no commands and binds to loopback by default; it has no
  key, no production mode and no limit on the number of clients. A browser on
  the same machine can read it only from a page that this machine serves or that
  the caller names in `origins`; every other page is refused.
- **The container images listen on all interfaces.** `Dockerfile` and
  `docker/Dockerfile.queuewaves` start the service with `--host 0.0.0.0`, both as
  an unprivileged user. `Dockerfile` does not set production mode: publish its port
  on the host's loopback address, or configure production mode, a key and access
  control in front of the container. The QueueWaves image runs in production and
  does not start without `QUEUEWAVES_API_KEY`, unless its configuration names
  `security.mode: development`.
- **Some stored files are read without a digest.** A
  version 1 supervisor checkpoint carries no digest; `nn/supervisor/checkpoint.py`
  refuses it unless the caller passes `accept_unverified_v1=True`, and then
  deserialises it as found. Pass it only for a file from a source you trust.
- **Several field-bus and telemetry clients do not enforce transport
  security.** See the entry points: plain Modbus TCP can write registers, and
  MQTT uses TLS only when configured. Use them on a network you control.
- **Mesh heartbeats are not authenticated.** `adapters/gaian_mesh_bridge.py`
  accepts a UDP heartbeat only from a configured peer address and holds at most
  one entry per such address, so the peer table is bounded by the configured
  peers. UDP source addresses can be forged: a sender that can spoof a
  configured peer's address can still bias the mesh drive proposal. The node
  exchanges only two reduced numbers per peer, binds to loopback by default,
  and its output is a proposal. Use it only on a network you control.
- **The HMAC audit key is a shared secret.** Whoever can verify can also sign.
  Third-party verification needs the post-quantum seal, which needs the `pqc`
  extra and a recent OpenSSL.
- **Native accelerators run with the process's privileges.** A shared library
  or an executable placed at a repository-owned accelerator path is loaded or
  started as is (`experimental/accelerators/_go_runtime.py`,
  `experimental/accelerators/_mojo_runtime.py`), and Julia side-files are
  included into the process (`experimental/accelerators/_julia_runtime.py`).
  Commands are started without a shell. Protect the installation directory.
- **One advisory is tolerated for a limited time.** The CI dependency audit
  ignores one advisory in a transitive dependency that has no fixed release.
  `.github/workflows/ci-security-assurance.yml` names the package, the reason
  and the review date; `SECURITY.md` states the rule for such exceptions.
- **No third-party security assessment** has been made of this repository.
- **A proposal is not a safe action.** SPO does not prove that a proposed action
  is safe for a plant. The receiving system must apply its own limits.

## 6. Assumptions

- The operator controls the host, its environment variables and the
  installation directory.
- A production deployment sets production mode and an API key, terminates TLS
  in front of the HTTP services, and restricts who can reach their ports.
- Domainpacks from an unknown source are scanned and reviewed before use.

## 7. Review

This document is reviewed when an entry point is added or changed, and before
each minor release. `tests/test_threat_model.py` fails when a module named here
no longer exists.
