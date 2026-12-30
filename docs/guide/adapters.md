# Adapter Bridges

Adapters translate SPO phase state into domain-specific telemetry and back.
Each adapter works without its target package installed -- methods accept and
return plain dicts and numpy arrays. Domain-specific features (circuit
construction, SNN process creation) require the target package.

## Available Adapters

### FusionCoreBridge

Bidirectional coupling with [scpn-fusion-core](https://github.com/anulum/scpn-fusion-core).
Maps 6 Grad-Shafranov equilibrium observables (q-profile, beta_n, tau_e,
sawtooth count, ELM count, MHD amplitude) to oscillator phases and back.
The bridge is a review and feedback boundary: it rejects non-positive safety
factor bounds, negative beta/confinement/MHD observables, empty phase feedback
vectors, and non-finite values before any equilibrium state is translated into
SPO phase feedback.

```python
from scpn_phase_orchestrator.adapters import FusionCoreBridge

bridge = FusionCoreBridge(n_layers=6)
phases = bridge.observables_to_phases({"q_profile": 2.1, "beta_n": 1.5, "tau_e": 2.0})
feedback = bridge.phases_to_feedback(phases, omegas)
violations = bridge.check_stability({"q_min": 0.8, "beta_n": 3.0})
```

### PlasmaControlBridge

Interface to [scpn-control](https://github.com/anulum/scpn-control) plasma
telemetry. Imports Knm specs via Kronecker expansion, converts tick results
to `UPDEState`, exports control actions, and checks physics invariants
(Kruskal-Shafranov, Troyon, Greenwald limits).
The bridge rejects boolean numeric aliases, non-zero layer self-coupling,
empty phase snapshots, negative beta/Greenwald ratios, and non-positive
safety-factor minima before any plasma payload is expanded into `K_nm` or
exported as a phase-state review record.

```python
from scpn_phase_orchestrator.adapters import PlasmaControlBridge

bridge = PlasmaControlBridge(n_layers=8)
coupling = bridge.import_knm_spec({"matrix": layer_knm, "n_osc_per_layer": 2})
state = bridge.import_snapshot({"phases": phases_array, "regime": "NOMINAL"})
omegas = bridge.import_plasma_omega(n_osc_per_layer=1)
```

A tick of scpn-control's `RealtimeMonitor` holds the verdict of its guard but no
phases, so take these from the monitor:

```python
tick = monitor.tick()
verdict = bridge.import_lyapunov_verdict(tick["director_ai"])
state = bridge.import_snapshot({
    "phases": np.concatenate(monitor.theta_layers),
    "layer_sizes": [len(layer) for layer in monitor.theta_layers],
    "stability": tick["guard_score"],
    "regime": "NOMINAL" if verdict["stable"] else "DEGRADED",
})
```

`stable` is true only when the deviation does not grow (a score of at least 0.5)
and the guard has not refused the state.

To run a scpn-control `KnmSpec` in the UPDE engine with the same phase
velocities, import its layer matrix, lags and driver gain together with the
natural frequencies, then pass the returned values on:

```python
imported = PlasmaControlBridge.import_layer_coupling(
    spec.K,
    n_osc_per_layer=[len(layer) for layer in omega_layers],
    omega=np.concatenate(omega_layers),
    alpha=spec.alpha,
    zeta=spec.zeta,
)
phases = engine.step(
    phases,
    imported.omega,
    imported.coupling.knm,
    imported.zeta,
    psi_driver,
    imported.coupling.alpha,
)
```

Use `imported.omega`, not the original frequencies: it includes the constant
drift that a phase lag inside a layer causes.

`psi_driver` is the driver phase of scpn-control's `psi_mode="external"`. With
`psi_mode="global_mean_field"` that phase follows the layers, so compute it
again from the current phases before every step, as the angle of the sum of the
layers' order parameters. A constant value drifts away from scpn-control.

### QuantumControlBridge

Interface to [scpn-quantum-control](https://github.com/anulum/scpn-quantum-control).
Imports quantum calibration results (phases, fidelity, layer assignments) into
`UPDEState`. Exports state back. Optionally builds Trotterised XY-Hamiltonian
circuits (requires scpn-quantum-control).

```python
from scpn_phase_orchestrator.adapters import QuantumControlBridge

bridge = QuantumControlBridge(n_oscillators=4, trotter_order=1)
state = bridge.import_artifact({"phases": [0.1, 0.5, 1.2, 2.3], "fidelity": 0.95})
export = bridge.export_artifact(state)
coupling = bridge.import_knm(knm_array)
compiler_manifest = bridge.build_quantum_compiler_manifest(
    knm_array,
    omega_array,
    dt=0.01,
)
edge_import = bridge.import_scpn_upde_edge(quantum_edge_payload)
```

`build_quantum_compiler_manifest()` emits dependency-free OpenQASM 3 review
text for Qiskit and PennyLane handoff: one first-order Trotter step of
exp(-i H dt) for scpn-quantum-control's Hamiltonian
H = -sum_{i<j} K_sym[i,j] (X_i X_j + Y_i Y_j) - sum_i omega_i Z_i, with
K_sym = (K + K^T)/2 and qubit 0 as the least significant bit. Each field term
becomes `rz(-2 omega dt)`, and each XX and YY coupling term becomes an
`rz(-2 K_sym dt)` between CNOTs in the X basis (for YY, conjugated by `s`),
so the program uses only gates that `stdgates.inc` defines. The manifest
(schema version 2) records the convention, the terms, and SHA-256 hashes for
the QASM and manifest payloads.

Angles are written as their shortest exact literal (for example `-0.09375` or
`-1.6000000000000003e-13`), so the text round-trips every angle bit for bit and
never prints a negative zero.

The manifest's `status` is an evidence level, decided on the emitted program,
not on the term list that produced it. Every gate call must match the expected
skeleton with each rotation angle equal to -2 x coefficient x dt, and registers
of up to eight qubits are simulated and compared with the Trotter step built
from K and omega directly (spectral-norm distance at most 1e-9 after aligning
the global phase). The manifest also records the `requested_evolution` (Trotter
order, steps and total time: the bridge's `trotter_order` by default, or the
QUANTUM edge's `trotter` block on import) beside the `emitted_evolution`, which
is always one first-order step of `dt`:

- `co_simulation_parity_passed`: the checks pass, the operator was simulated,
  and the emitted step is the requested evolution;
- `structural_parity_passed`: as above, but the register is too large to
  simulate, so only the skeleton and the angles were checked;
- `single_step_inspection`: the checks pass for the one emitted step, but the
  request asks for a higher order, more steps or a longer time; this is an
  explicit downgrade, never parity of the requested evolution;
- `co_simulation_parity_failed`: a check failed. The emitted text also runs through `check_openqasm3()`, whose result is
embedded under `openqasm_conformance`. The manifest keeps QPU execution and live
actuation disabled until an operator runs external simulator parity and target
handoff checks.

`orchestrator_to_quantum(state, binding=...)` needs an explicit binding of the
quantum specification's orchestrator oscillator IDs to UPDE layer indices. The
binding must cover exactly the IDs the specification uses, checked with the
specification's own inverse mapping, so a missing ID is refused instead of
becoming a zero phase.

`import_scpn_upde_edge()` accepts the QUANTUM `knm.scpn-upde.v1` payload only
when its `scope_envelope` is `computational-agreement`, its K/omega and edge
SHA-256 digests recompute, and both QPU execution and actuation permissions are
false. It imports the K_nm matrix into `CouplingState` and rebuilds SPO's own
compiler manifest; it does not promote Paper-27 couplings into canonical
physical evidence. Its v1 record keeps the status `accepted_computational_agreement`
as released: that status says the input was admitted, not that the compiler
reproduced the requested evolution.

`import_scpn_upde_edge_v2()` runs the same input checks and returns the
authoritative `spo.quantum-control.scpn-upde-import.v2` record. Its `status` is
`input_admitted`, its `compiler_status` repeats the nested manifest's status
(`single_step_inspection` when the emitted program is not the requested
evolution), and its `import_sha256` binds `compiler_manifest_sha256`. Read it
back with `read_scpn_upde_import_v2()`. It rebuilds the embedded manifest from its
own inputs, binds the record to that rebuild, and requires exactly the v2 fields,
so a record bound to another import's manifest, a manifest edited without its
rebuild, or any missing or extra field is refused. That establishes consistency,
not authenticity: the rebuild binds the forward and reverse couplings of every
pair whose average yields a term, but the diagonal of K and any pair whose
average yields no term are bound only by `import_sha256`, which any holder can
recompute. Re-import the source edge to authenticate the whole K (below). The
record carries the
admitted coupling matrix as `coupling_knm`; the reader rebuilds the manifest from
it and returns a `CouplingState` rehydrated from it, refusing a carried
`coupling_state` that differs in any field, the amplitude coupling `knm_r`
included. Store or send the record with
`encode_scpn_upde_import_v2()`, whose canonical bytes leave the live object out.

Two record bodies carry the one schema ID `spo.quantum-control.scpn-upde-import.v2`:
the first body, without `coupling_knm`, and the matrix-bearing body. Neither
reader accepts the other's records, so stored records are carried by the
`spo.quantum-control.import-receipt-envelope.v1` envelope in
`scpn_phase_orchestrator.adapters.quantum_import_receipt`. The envelope links the
receipt's exact bytes by SHA-256 and length and names its reader profile
(`scpn-upde-import-v2-pre-matrix`, read by `read_scpn_upde_import_v2_pre_matrix()`,
or `scpn-upde-import-v2-matrix-bearing`), its issuer, its source edge (canonical
digest plus the raw artifact's digest, length and provenance), its subject digests,
its lineage and an optional predecessor. `receive_import_receipt()` checks the
envelope and the receipt bytes before any re-derivation and refuses with a typed
`ImportReceiptError` (`envelope-bytes`, `missing-custody`, `unsupported-profile`,
`receipt-bytes`, `conflicting-shape-revision`, `semantic-mismatch`, each with a
subreason). A reading establishes local consistency only; issuer authority is
never established by SPO, a predecessor is an annotation, and both permissions
stay false. `verify_import_receipt_against_source()` re-imports the source edge
and compares the whole K. A receipt's portable form is its exact bytes: an
ordinary JSON re-serialisation changes number tokens and no longer matches the
envelope. A manifest's `co_simulation_parity.operator_error` is measured by the
host and its last bits depend on the BLAS kernel, so every reader compares the
rebuilt manifest field by field except that value, which must give the same
parity verdict, and source re-import compares
`compiler_manifest_content_sha256()` instead of a host-bound digest. The ceilings (4096-byte envelope, 65,536-byte receipt and source,
nesting depth 16) are provisional and apply to these artifacts only.

`receive_static_v2_request()` receives a `knm.scpn-upde.v2` static evolution
request as exact bytes and returns its verified schedule. The bytes must be their
own canonical JSON, with every scientific scalar written as the 16 hex digits of
an IEEE 754 binary64 and every other number a canonical decimal integer, within the `xg21-static-cpu-witness-v1` profile (at most 8
sites, 32 steps, 4064 logical rotations and 16,384 bytes). The receiver
recomputes the effective Z, XX and YY terms from the raw couplings and
frequencies, checks the raw, effective and request digests, and builds the
first- or second-order unmerged schedule whose angles are compared bit for bit.
A refusal is a `StaticV2RequestError` whose `reason` names the failed check. The
schedule reports the exact rational drift `|steps * dt - T|` and the transport
length and digest beside the request digest, and grants neither QPU execution
nor actuation. The schedule is immutable, and its `to_dict()` returns detached
data. `render_static_v2_openqasm()` takes the request bytes, verifies them again
and writes the program in stdgates only, so a program is never rendered from an
edited preview.

`issue_static_program_receipt()` issues three artifacts for a static request:
the `spo.quantum-control.static-program-receipt.v1` receipt (profile
`static-v2-phase-sensitive-v1`), the exact program bytes and a detached
measurement. The receipt binds the request's identity and the digest and length
of its exact bytes, the schedule, the program's digest, length, width, wire
order and literal policy, the renderer's version and source digest, the
comparison and four fixed authority constants, and carries no floats. The
comparison is `‖U_program − U_target‖₂` with no phase alignment, where
`U_target` is the declared product of `exp(-i θ P / 2)` over every step, judged
against exact binary64 constants by comparing bit patterns: within the
threshold at most `1e-10`, and an experimental band from `9e-11` to `1.1e-10`
in which the issuer does not issue. `semantic_sha256` is equal on every host;
`receipt_sha256` adds the raw source custody; the measurement, which names the
receipt's `semantic_sha256` and carries the issuer's host-measured error, is
outside both. `receive_static_program_receipt()` checks bounds, canonical
bytes, shape, the authority constants and the digests before reading anything
else, then the custody of the program and source, the source itself, the
renderer (a qualified source digest that is not withdrawn), a complete replay
of the program bytes, the policy, an optional measurement and finally its own
evaluation, refusing with a typed `ProgramReceiptError`. A replay in the band
reads `boundary-unsettled`, and a replay over its `EvaluationBudget`, checked
before any matrix work, reads `evaluation-exhausted`; neither asserts a
verdict. `static_program_error_bits()` is the evaluator alone, for
qualification with edited programs; `classify_static_comparison()` applies the
constants. A reading grants no issuer authority, current use, QPU execution or
actuation.

`receive_target_compilation_receipt()` reads the
`scpn.quantum.target-compilation-receipt.v1` receipt that the quantum hardware
abstraction layer issues when it compiles a static program for one concrete
Target; SPO does not compile for Targets. The receipt is admitted as exact bytes
(at most 16 KiB, ASCII, no duplicate names, integers only, the frozen closed
schema shipped with the package, canonical bytes and its domain-separated
`receipt_sha256`). The accompanying static program receipt is then re-read with
`receive_static_program_receipt()`, whose replay must confirm its verdict, and
the Target receipt must name the SHA-256 of those exact receipt bytes, the
program's `program.sha256` and its width. Only then are the Target snapshot,
compiler environment, compile policy, lowered program and comparison evidence
in `TargetCompilationArtifacts` checked against their digests, and the issuer's
status (`compiled_qualified`, `target_incompatible` or `unavailable`) reported.
For `compiled_qualified` every lowered gate must be a Target instruction on the
same physical sites, the error and tolerance must satisfy
`0 <= error <= tolerance <= 1e-12`, and SPO replays the phase-aligned spectral
norm of the lowered program against the static program itself; a wider Target
is refused rather than embedded. Refusals are typed `TargetReceiptError`
reasons. The reading carries the issuer role as a description only and grants
no issuer authority, current use, QPU execution or actuation.

Use `audit_qpu_target_readiness()` to produce a non-executing target-readiness
record for a reviewed manifest:

```python
readiness = bridge.audit_qpu_target_readiness(
    compiler_manifest,
    target_backend="qiskit_openqasm3",
    provider="ibm_quantum",
)
```

The readiness record validates the requested backend against the manifest, then
authenticates the manifest before grading it: the manifest must hash to its
`manifest_sha256`, and SPO rebuilds it from its own couplings, frequencies, step
and requested evolution, rerunning the program checks and the operator parity; a
manifest that differs from its rebuild is refused, so the record never vouches
for edited evidence. It records a status other than
`co_simulation_parity_passed`, missing credentials and missing operator approval
as blockers, and keeps `qpu_execution_permitted=false` plus
`actuation_permitted=false` even when all preconditions are present. It is
release/operator evidence, not a QPU submitter.

### SCPNControlBridge

Generic bridge for the SCPN ecosystem. Imports Knm matrices and omega vectors,
exports `UPDEState` as a telemetry dict with lock signatures. Imported
coupling matrices must be non-empty, finite, real-valued, square, and
zero-self-coupled; imported natural-frequency vectors must be non-empty,
finite, real-valued, one-dimensional, and strictly positive.

```python
from scpn_phase_orchestrator.adapters import SCPNControlBridge

bridge = SCPNControlBridge(scpn_config={"n_layers": 16})
coupling = bridge.import_knm(knm_16x16)
omega = bridge.import_omega(omega_array)
telemetry = bridge.export_state(upde_state)
```

### SNNControllerBridge

Spiking neural network controller with three backends: pure-numpy LIF (always
available), Nengo-style pure-numpy schedules, and Lava schedule handoff.
`lava-nc` is intentionally not installed by SPO extras: its releases up to
0.10.0 run on none of the Python versions that SPO supports, and they pin a
vulnerable `asteval` range. Export the schedule manifest and run it in an
operator environment of its own; `build_lava_process()` raises `ImportError`
without Lava. Converts `UPDEState` R-values to LIF input currents and spike
rates to `ControlAction` objects. Imported layer order parameters must be finite
magnitudes in `[0, 1]`; current, rate, and cross-alignment arrays reject boolean
and complex aliases before numeric coercion, and spike rates must remain
non-negative.

```python
from scpn_phase_orchestrator.adapters import SNNControllerBridge

bridge = SNNControllerBridge(n_neurons=100, tau_rc=0.02, tau_ref=0.002)
currents = bridge.upde_state_to_input_current(state, i_scale=2.0)
rates = bridge.lif_rate_estimate(currents)
actions = bridge.spike_rates_to_actions(rates, layer_assignments=[0, 0, 1, 1])
network = bridge.build_numpy_network(n_layers=4, seed=0)
schedule = bridge.build_neuromorphic_schedule_manifest(state, i_scale=2.0)
```

LIF rate estimate uses Abbott 1999, Eq. 1:
`rate = 1 / (tau_ref - tau_rc * ln(1 - 1/J))` for J > 1.

`build_neuromorphic_schedule_manifest()` emits a deterministic review artefact
for Lava and PyNN handoff. It records one population per UPDE layer, positive
cross-layer projections, control-action review records, simulator parity
evidence, and a SHA-256 schedule hash. It also emits
a portable NIR-structural graph of the populations and projections via
`to_nir_graph()` under the manifest's `neuromorphic_ir` key (with a `nir_sha256`
digest) — an honestly-labelled structural subset of `neuromorphs/NIR` that
carries only the LIF parameters the Abbott-rate model defines and lists the
unmodelled NIR physical parameters rather than fabricating them. The manifest
keeps `actuation_permitted` and `hardware_write_permitted` false; it is a
simulator-parity handoff, not a live neuromorphic target run.

The parity evidence compares the rate estimate with one simulated second of the
exported neurons, step by step in numpy (`LIFStepModel`). The status is
`simulator_parity_passed` only if every interval between spikes agrees within 1.5
steps. `time_step_ms` (0.1 by default) is the length of a step; run Lava with one
step per `time_step_ms` and PyNN with this value as `timestep`.

| Input current | Estimate | Numpy steps | Lava 0.10.0 | PyNN 0.14.1 on Brian2 2.10.1 |
|---------------|----------|-------------|-------------|-------------------------------|
| 0.6 | 0 Hz | 0 Hz | 0 Hz | 0 Hz |
| 0.9 | 0 Hz | 0 Hz | 0 Hz | 0 Hz |
| 1.2 | 26.43 Hz | 26.39 Hz | 26.39 Hz | 26.46 Hz |
| 1.8 | 54.89 Hz | 54.64 Hz | 54.64 Hz | 54.95 Hz |

Measured on 2026-12-23 with the exported parameters, the default time constants
and steps of 0.1 ms. The weights of the projections are cross-layer alignment
values, not synaptic weights; scale them for the target before a run with
connected populations.

Manifests with `schema_version` 1 are refused by both readiness audits. They
declared parity without a simulation and carried wrong neuron parameters; build
them again.

### SynchrophasorFrameCodec

`SynchrophasorFrameCodec` decodes IEEE C37.118.2-2011 synchrophasor CONFIG-2 and
DATA frames from raw bytes with no network dependency. A CONFIG-2 frame yields
each PMU's measurement layout, and a DATA frame is then decoded against that
layout into phasor, frequency, and analog/digital measurements. The integer
FORMAT sends FREQ as a deviation from the PMU nominal frequency in millihertz,
the floating-point FORMAT as the frequency itself in hertz; both give an
absolute value in hertz. A value that the PMU marked as absent becomes NaN.
Every frame is CRC-CCITT validated before its body is read; a truncated frame, a
wrong SYNC word, a framesize mismatch, or a checksum mismatch raises a typed
`SynchrophasorFrameError` subclass rather than returning partial data. The byte
layout and CRC parameters were cross-checked against two independent open-source
implementations of the standard rather than a paywalled clause reference.
`data_frames_to_frequency_series` emits a `(time_s, frequency_hz)` series in the
exact two-column layout the PMU ringdown screener consumes, so a decoded
synchrophasor stream feeds the existing hash-sealed ringdown evidence path. Live
socket ingestion is provided by `C37118SessionClient` (pure-standard-library
`asyncio`, no optional extra required); this codec deliberately handles only
bytes already read.

### C37118PhaseBridge

`C37118PhaseBridge` maps decoded PMU phasors (from `SynchrophasorFrameCodec`) to
oscillator phase states. A PMU phasor already carries a magnitude and an angle,
so the bridge reads the phase directly rather than running a waveform extractor:
`theta` is the phasor angle (rectangular `atan2(imag, real)` — scale-independent
— or a floating-point polar angle in radians), `omega` is `2*pi` times the
frame's measured line frequency, and `amplitude` is the phasor magnitude in
engineering units (integer components scaled by the verified PHUNIT `10**-5` V/A
per-bit factor). `quality` derives only from the STAT word's data-error and
time-sync bits. Integer *polar* phasors are an explicit honest boundary: the
standard scales an integer polar angle differently from its magnitude and the
open-source references disagree, so the bridge raises rather than emit a
fabricated angle. Each binding names the PMU and phasor index and the target
oscillator; the bridge is review-only (`non_actuating` / `execution_disabled`)
and never actuates.

### C37118SessionClient

`C37118SessionClient` is a live asynchronous reader for a phasor data
concentrator or PMU over TCP, built on the standard library's `asyncio` with no
third-party dependency. It issues the standard C37.118.2 command frames to drive
the stream — request CONFIG-2, turn data transmission on, read the requested
number of DATA frames, then turn transmission off — and delegates decoding to
`SynchrophasorFrameCodec`. Those command frames are a benign protocol handshake
that controls only the measurement data stream; the client never writes device
setpoints and cannot actuate grid equipment (`non_actuating`). The command-word
values (`0x0001` data-off, `0x0002` data-on, `0x0005` send CONFIG-2, …) were
verified at source against the pypmu `CommandFrame` table and the Wireshark
synchrophasor dissector, which cites the standard's Table 15. `read_frame`
reassembles a single frame from the stream via its SYNC/FRAMESIZE prefix, so a
partial or malformed prefix fails closed with a typed error.

### Hardware I/O

The sample buffer and simulated hardware board provide deterministic
real-valued sensor ingress for local pipeline tests. Samples must be finite real
amplitudes, and custom frequencies must be finite positive real values; boolean
and complex aliases are rejected before buffering or waveform generation so
digital flags and phasors cannot enter oscillator sensor channels.

`BrainFlowAdapter` reads the EEG channels of a board that BrainFlow supports.
Install it with `pip install "scpn-phase-orchestrator[brainflow]"` on Python 3.12
or later. On Python 3.11 BrainFlow asks for `pkg_resources`, which current releases
of setuptools do not contain, so the extra installs nothing there. This example
uses the synthetic board of BrainFlow and needs no hardware:

```python
import time

from brainflow.board_shim import BoardIds
from scpn_phase_orchestrator.adapters.hardware_io import BrainFlowAdapter

adapter = BrainFlowAdapter(board_id=BoardIds.SYNTHETIC_BOARD.value)
adapter.start()
time.sleep(1.5)
samples = adapter.get_channel_data(0, n_samples=256)  # the newest is the last
adapter.stop()
```

There are fewer samples than asked for until the board has sent that many.
`start()` raises `ConnectionError` if the board does not answer or is in use, and
a read raises `RuntimeError` before `start()` and after `stop()`. BrainFlow does not
report a board that has stopped sending: the samples then stay the same. The
adapter refuses the three OpenBCI WiFi Shield boards with `ValueError`, because it
has no setting for their network address.

### GaianMeshNode

Distributed mesh coupling exchanges reduced peer order parameters. Peer and
local phases use circular semantics: finite real negative `psi` values are
wrapped modulo `2*pi`, while non-finite and boolean aliases remain invalid.

A node accepts heartbeats only from the addresses in `peer_addresses`. Each
host is resolved to its IPv4 addresses when the node is built, and a host that
does not resolve is refused. A peer sends from the port it listens on, so its
configured `(host, port)` is also its source address. Each configured address
holds at most one node id: a new id from the same address replaces the old
entry, and an id already held by another address is ignored. A malformed
datagram is dropped. A node built without `peer_addresses` neither sends nor
accepts heartbeats.

A node runs once. `stop()` ends both threads and releases the socket, and
`start()` on a stopped node raises `RuntimeError`; build a new node instead.

### LSLBCIBridge

Estimates the phase of one EEG rhythm from a Lab Streaming Layer stream. Install
it with `pip install "scpn-phase-orchestrator[lsl]"`.

```python
from scpn_phase_orchestrator.adapters.lsl_bci_bridge import LSLBCIBridge

bridge = LSLBCIBridge("EEG", target_channel=3, band_hz=(8.0, 12.0))
bridge.start()
try:
    theta = bridge.get_instantaneous_phase()
except RuntimeError as reason:  # no current phase
    print(reason)
bridge.stop()
```

The phase belongs to the newest sample and is zero at a maximum of the rhythm.
There is no phase, and the call raises `RuntimeError`, until the window of
`buffer_size_s` is full, when no sample came for `max_sample_age_s`, after the end
of the stream, and when the channel has nothing measurable in the band. A sample
that is not finite, a negative timestamp or a pause starts the window again.

`is_running` turns false when the stream ends; `start()` connects again. The bridge
does not correct for the time that a sample travels: at 10 Hz the phase advances by
0.06 rad per millisecond.

### Hybrid Neuromorphic-Quantum Co-Compiler

The hybrid co-compiler combines a quantum compiler manifest and a neuromorphic
schedule manifest under one shared audit envelope.

```python
from scpn_phase_orchestrator.adapters import build_hybrid_cocompiler_manifest

hybrid = build_hybrid_cocompiler_manifest(
    compiler_manifest,
    schedule,
    n_channel_semantics=("Q_control", "S_spike", "audit"),
)
```

The combined manifest records target backends, component hashes,
co-simulation parity status, and N-channel semantics in a deterministic JSON
payload. It blocks if either component parity check fails or if a component
tries to enable execution. `qpu_execution_permitted`,
`hardware_write_permitted`, and `actuation_permitted` remain false.

### NeurocoreBridge

Live integration with [sc-neurocore](https://github.com/anulum/sc-neurocore)
`StochasticLIFNeuron` ensembles. Maps UPDE layer coherence R to neuron input
currents, runs a stochastic LIF ensemble, converts spike rates to coupling
boost `ControlAction` objects. Seeds must be non-negative when provided,
UPDE layer coherences must remain finite magnitudes in `[0, 1]`, and
backend/action rate vectors reject boolean aliases before float coercion.

Three backends, selected automatically (best available):

| Backend | Implementation | N=10000 × 100 substeps | Speedup |
|---------|---------------|------------------------|---------|
| **Rust** (spo_kernel) | `spo-engine::lif_ensemble` via PyO3 | 0.004 s | 325× |
| **NumPy** | Vectorised Euler-Maruyama | 0.014 s | 93× |
| **Scalar** | Per-neuron sc-neurocore objects | 1.306 s | 1× |

LIF dynamics match sc-neurocore v3.13.3 defaults exactly (Gerstner & Kistler
2002: v_rest=0, v_threshold=1, tau_mem=20ms, R=1, dt=1ms, no noise).

```python
from scpn_phase_orchestrator.adapters import NeurocoreBridge

# Auto-selects Rust if spo_kernel installed, else numpy
bridge = NeurocoreBridge(n_layers=10, neurons_per_layer=1000, current_scale=2.5)
print(bridge.backend)  # "rust" or "numpy"

# Step the ensemble — returns per-layer firing rates (Hz)
rates = bridge.step(upde_state, n_substeps=100)

# Convert rates above threshold to coupling boost actions
actions = bridge.rates_to_actions(rates)

# Or do both in one call
actions = bridge.step_and_act(upde_state, n_substeps=100)

# Force a specific backend
bridge_np = NeurocoreBridge(n_layers=10, neurons_per_layer=1000, backend="numpy")
bridge_sc = NeurocoreBridge(n_layers=10, neurons_per_layer=100, backend="scalar")
```

A historical local benchmark recorded about 4 ms for 100 substeps at N=10,000
on one Rust build. That is kernel-throughput evidence only: transport,
actuation, scheduling jitter, and worst-case latency were not measured, so it
does not establish a 250 Hz control-loop deadline.

### OTelExporter

OpenTelemetry trace and metric export. Records `spo.r_global` and
`spo.stability_proxy` gauges, `spo.steps_total` counter, and creates spans
for UPDE steps and regime transitions. Falls back to no-op when
`opentelemetry-api` is not installed.

```python
from scpn_phase_orchestrator.runtime.observability import OTelExporter

exporter = OTelExporter(service_name="spo")
with exporter.span("upde_step", {"spo.n": 64}):
    phases = engine.step(...)
exporter.record_step(upde_state, step_idx=42)
exporter.record_regime_change("nominal", "degraded")
```

### PrometheusAdapter

Fetches range and instant metrics from a Prometheus endpoint with validated
HTTP(S) endpoint, timeout, query parameters, decoded response shape, sample
timestamps, and sample values. Decoded JSON rejects non-finite constants and
duplicate object keys before status, data, result, or sample fields can be
overwritten by last-value-wins parsing. Range and instant samples are accepted
only when their Prometheus timestamps are finite and non-negative and their
metric values are finite real numbers, so malformed telemetry cannot enter
downstream oscillator-control metrics.

```python
from scpn_phase_orchestrator.adapters import PrometheusAdapter

prom = PrometheusAdapter("https://prometheus.internal", timeout=5.0)
series = prom.fetch_metric("avg(up)", start=0.0, end=60.0, step=5.0)
instant = prom.fetch_instant("avg(up)")
```

The query must select one series. `up` alone returns one series for every scraped
target, and the adapter refuses such a result with a `ValueError`.

## Production Defaults (Auth + Rate Limits)

- Modbus/TLS: use mutual-TLS certificates. `SecureModbusAdapter` always keeps
  server verification enabled; pass `ca_cert_path` for a deployment CA bundle,
  or omit it only when the operating-system trust store contains the server CA.
- Plain Modbus TCP (`ModbusAdapter`) is a local-lab or isolated-network adapter.
  Do not use it for production writes across routable networks. Its
  `read_holding_registers()` raises `ConnectionError` when the device refuses a
  read; it never returns values that the device did not send.
- QueueWaves network endpoints: use `security.mode: production`,
  `api_key_env`, and positive `security.rate_limit_per_minute`.
- Prometheus access: terminate auth at a reverse proxy and inject
  short-lived bearer credentials upstream; never commit token-bearing URLs.

### Adapter Schema + Rate-Limit Patterns

For network/file-bound adapters, keep transport inputs explicit and bounded:

```python
import os
from pathlib import Path
from scpn_phase_orchestrator.adapters import SecureModbusAdapter
from scpn_phase_orchestrator.adapters import RedisStateStore
from scpn_phase_orchestrator.runtime.network_security import FixedWindowRateLimiter, env_int

# Strictly parse transport schema before constructing adapters.
with SecureModbusAdapter(
    host="plc.internal.example",
    port=802,
    tls_cert_path=Path("/etc/scada/pki/client.pem"),
    tls_key_path=Path("/etc/scada/pki/client.key"),
    ca_cert_path=Path("/etc/scada/pki/ca.pem"),
) as modbus:
    if not modbus.validate_connection():
        raise RuntimeError("Modbus/TLS connection is not active")

store = RedisStateStore(
    host="redis.internal.example",
    port=6379,
    db=0,
    key="spo:sim_state",
    password=os.environ["REDIS_PASSWORD"],
    ssl_ca_certs=Path("/etc/scada/pki/ca.pem"),
)

rate_limit = env_int("SPO_ADAPTER_RATE_LIMIT_PER_MINUTE", 120)
limiter = FixedWindowRateLimiter(limit_per_minute=rate_limit)
if not limiter.allow("modbus-client-01"):
    raise RuntimeError("rate limit exceeded for modbus writes")
```

Keep this pattern in deployment-specific code: validate config first, then
instantiate adapters with sanitised defaults.

## Optional Dependencies

Install extras to pull in adapter-specific packages:

```bash
pip install scpn-phase-orchestrator[quantum]   # scpn-quantum-control
pip install scpn-phase-orchestrator[otel]      # opentelemetry-api + opentelemetry-sdk
pip install scpn-phase-orchestrator[brainflow] # brainflow, Python 3.12 or later
pip install scpn-phase-orchestrator[lsl]       # pylsl
pip install scpn-phase-orchestrator[redis]     # redis
```

The plasma control bridge needs no extra. SCPN Control requires this package, so
install `scpn-control` itself to have both.

The `[fusion]` extra installs `scpn-fusion`, the public PyPI distribution of the
separate SCPN Fusion Core product. The adapter itself exchanges the wire format
and does not import it; see the *PyPI availability boundary* section of the
[Install Profiles](install_profiles.md) guide.

All adapters work without their extras installed -- they degrade to dict-based
operation and raise `ImportError` only when domain-specific methods are called
(circuit construction, Lava process creation).

## Writing a Custom Adapter

No base class required. An adapter is any class that translates between
domain data and SPO types (`UPDEState`, `CouplingState`, `ControlAction`).
Follow this pattern:

```python
from scpn_phase_orchestrator.upde.metrics import UPDEState
from scpn_phase_orchestrator.coupling.knm import CouplingState

class MyDomainBridge:
    def __init__(self, domain_config: dict):
        self._config = domain_config

    def import_state(self, domain_data: dict) -> UPDEState:
        """Domain telemetry -> SPO state."""
        ...

    def export_actions(self, actions: list) -> dict:
        """SPO control actions -> domain commands."""
        ...
```

Place the module in `src/scpn_phase_orchestrator/adapters/` and add it to
`adapters/__init__.py`.
