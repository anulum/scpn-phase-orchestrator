# Adapters

Bridges between SPO and external systems in the SCPN ecosystem,
observability platforms, and hardware controllers. Each adapter
translates SPO's internal representations (phases, coupling matrices,
regime states) into the wire format expected by the target system.

## Pipeline position

```text
UPDEEngine ──→ UPDEState ──→ Adapters (output)
                                │
                  ┌─────────────┼──────────────────┐
                  ↓             ↓                  ↓
          SCPN Ecosystem   Observability      Hardware
          │                │                  │
          ├─ scpn_control  ├─ OpenTelemetry   ├─ Modbus/TLS
          ├─ fusion_core   ├─ Prometheus      └─ gRPC
          ├─ neurocore     └─ Grafana
          ├─ plasma_control
          ├─ quantum_control
          └─ snn_bridge

External Systems ──→ Adapters (input) ──→ Oscillator Extractors
```

Adapters are bidirectional: **output** adapters export SPO state to
external systems; **input** adapters import external signals for
phase extraction.

## SCPN Ecosystem Bridges

These adapters connect SPO to sibling packages in the SCPN ecosystem.
They share the Kuramoto/UPDE phase representation but differ in scope:

| Adapter | Target | Data flow |
|---------|--------|-----------|
| `scpn_control_bridge` | scpn-control (v0.18.0) | Bidirectional: phases, coupling, regime |
| `fusion_core_bridge` | SCPN-Fusion-Core (v3.9.3) | Export: sync metrics for fusion analysis |
| `neurocore_bridge` | sc-neurocore (v3.13.3) | Export: phase states for SNN processing |
| `plasma_control_bridge` | Plasma control systems | Import: magnetic diagnostics as P-channel |
| `quantum_control_bridge` | scpn-quantum-control (v0.9.1) | Export: coherence metrics for QPU scheduling |
| `hybrid_cocompiler` | Quantum + neuromorphic review package | Export: shared audit envelope for simulator handoff |
| `snn_bridge` | local SNN daemon | Export: local phase-dynamics signal packets |

### scpn-control Bridge

`SCPNControlBridge(scpn_config: dict)` — bidirectional adapter.

| Method | Signature | Description |
|--------|-----------|-------------|
| `import_knm` | `(scpn_knm: NDArray) → CouplingState` | Wrap external K_nm |
| `import_omega` | `(scpn_omega: NDArray) → NDArray` | Validate frequencies |
| `export_state` | `(upde_state: UPDEState) → dict` | Telemetry export |

`import_knm` validates non-empty finite real-valued square matrices with a zero
self-coupling diagonal. `import_omega` validates non-empty finite real-valued
1-D vectors with strictly positive natural frequencies. `export_state` produces
a dict with `regime`, `stability`, `layers` (each with R, ψ, lock signatures).

::: scpn_phase_orchestrator.adapters.scpn_control_bridge

### Fusion Core Bridge

`FusionCoreBridge` is a non-executing review bridge for
`scpn-fusion-core` equilibrium summaries. It maps positive q-profile
bounds, non-negative normalised beta, confinement time, sawtooth/ELM event
counts, and non-negative MHD amplitude into bounded phase channels. The
feedback path rejects empty phase vectors before computing the complex order
parameter, so exported `R_global`, mean phase, and mean frequency records stay
finite. Stability checks also reject negative beta and confinement-ratio
payloads instead of silently converting them into ordinary soft violations.

::: scpn_phase_orchestrator.adapters.fusion_core_bridge

### Plasma Control Bridge

`PlasmaControlBridge` is the non-actuating plasma telemetry boundary. It
accepts finite layer-coupling matrices, phase snapshots, Lyapunov review
scores, and invariant payloads only after rejecting boolean numeric aliases,
non-zero layer self-coupling, empty phase snapshots, negative beta and
Greenwald ratios, and non-positive safety-factor minima. This keeps the
Kronecker-expanded `K_nm` graph off-diagonal and prevents placeholder
phase-state exports from entering downstream review paths.

`PlasmaControlBridge.import_layer_coupling` imports a scpn-control `KnmSpec`
instead. scpn-control couples layers through their order parameters, and its
layer diagonal is the synchronising coupling inside each layer, so that diagonal
is accepted. With source layer `n` of size `N_n` and target layer `m`, every
oscillator `i` in `m` and `j` in `n` receive

- `knm[i, j] = gain * K[n, m] / N_n`,
- `alpha[i, j] = alpha_layer[n, m]`.

This is the same phase velocity written as a sum over oscillators. The own term
of each oscillator is the constant `-gain * K[m, m] * sin(alpha[m, m]) / N_m`.
The engine keeps a zero coupling diagonal, so the import returns natural
frequencies that already contain it, and reports it as `omega_offset`.

The match holds for `pac_gamma = 0`, because phase-amplitude gating depends on
the running order parameters. It also needs one driver gain for all layers; an
import with different gains is refused.

::: scpn_phase_orchestrator.adapters.plasma_control_bridge

### Quantum Control Bridge

::: scpn_phase_orchestrator.adapters.quantum_control_bridge

### Static Evolution Request v2

::: scpn_phase_orchestrator.adapters.quantum_static_v2

### Import Receipt Envelope

::: scpn_phase_orchestrator.adapters.quantum_import_receipt

### Static Program Receipt

::: scpn_phase_orchestrator.adapters.quantum_program_receipt

### Concrete Target Compilation Receipt

::: scpn_phase_orchestrator.adapters.quantum_target_receipt

### OpenQASM 3 Conformance

`check_openqasm3` statically validates the structural conformance of the
OpenQASM 3 text the quantum-control bridge emits: version header, includes,
qubit-register declarations, custom `gate` declarations, and every gate
application's parameter/qubit arity and register bounds. Its gate registry is
split into honestly-labelled tiers — the gates `stdgates.inc` actually defines
versus the two-qubit Pauli-rotation extensions (`rxx`/`ryy`/`rzz`/`rzx`) that
Qiskit and PennyLane provide as builtins — so a program using the extensions is
recorded as portable-to-those-backends rather than mislabelled as pure-standard
conformant. The bridge embeds the report under the manifest's
`openqasm_conformance` key and surfaces `qasm_parse_ok` in the co-simulation
parity evidence.

::: scpn_phase_orchestrator.adapters.openqasm_conformance

### Hybrid Co-Compiler

::: scpn_phase_orchestrator.adapters.hybrid_cocompiler

### SNN Bridge

`SNNControllerBridge` maps finite UPDE layer order-parameter magnitudes in
`[0, 1]` to LIF input currents, validates non-negative real-valued spike rates
before action projection, and rejects boolean or complex array aliases before
schedule-manifest generation.

::: scpn_phase_orchestrator.adapters.snn_bridge

### LIF Step Model

`LIFStepModel` is the neuron of the SNN bridge as a recurrence over time steps.
It translates the neuron into the parameters of Lava and PyNN and compares its
firing with the rate in closed form.

::: scpn_phase_orchestrator.adapters.lif_step_model

### Neuromorphic IR Export

`to_nir_graph` serialises a schedule's LIF populations and inter-population
projections into a deterministic, SHA-256-hashed graph in the *shape* of the
Neuromorphic Intermediate Representation (`neuromorphs/NIR`): nodes are neuron
populations, edges are weighted `(source, target)` connections. The export is an
honestly-labelled **structural subset** (`conformance = "structural_subset"`),
not a spec-validated NIR export: the SCPN Abbott-rate LIF defines only the
membrane/refractory time constants and a normalised firing threshold, so the
NIR physical parameters it does not model (`R`, `v_leak`, `v_reset`) are listed
in `unmodelled_nir_lif_parameters` rather than fabricated. The SNN bridge embeds
the graph under the schedule manifest's `neuromorphic_ir` key with a `nir_sha256`
digest.

::: scpn_phase_orchestrator.adapters.neuromorphic_ir_export

### Neurocore Bridge

`NeurocoreBridge` maps bounded UPDE layer coherence to stochastic LIF input
currents, accepts only non-negative deterministic seeds, and validates
real-valued non-negative rate vectors from action inputs or Rust backend output
before producing coupling actions.

::: scpn_phase_orchestrator.adapters.neurocore_bridge

### Decoded NeuroCore captures

`read_decoded_capture(packet, waveform, raster)` reads one capture that
SC-NeuroCore wrote for the `phase_decoded_1` profile of
`scpn_neurocore.datastream.v1`: the packet as UTF-8 JSON (no byte-order mark),
the waveform as little-endian int16 samples and the raster as 0/1 cells, both
`[rows, channels]`. It imports no SC-NeuroCore code and models no neuron. The
capture must declare its clock (`tick_hz`, `timestamp_origin`,
`ticks_per_sample`, `window_stop_tick`), its channel labels and a
`channel_to_layer` map covering every layer; a capture that leaves any of them
out, puts a time off the integer-nanosecond grid, repeats a JSON key, uses
`NaN` or `Infinity`, or whose byte lengths do not match its shape is refused
with `DecodedCaptureError`. Each component is capped at 65,536 bytes and the
raster at 32,768 cells. The result reports the half-open window in nanoseconds
and each layer's rate as an exact `Fraction` (spikes divided by the layer's
monitored columns and the interval), with a float view; nothing is applied.

::: scpn_phase_orchestrator.adapters.neurocore_decoded

## Observability

Adapters for production monitoring and tracing.

### OpenTelemetry

Exports SPO metrics and traces to any OTLP-compatible backend
through the providers that the process sets up; see the
[production guide](../../guide/production.md#opentelemetry). Requires the `otel`
extra (`opentelemetry-api` and `opentelemetry-sdk` 1.45.2 or later).

**OTelExporter API:**

| Method | Signature | Description |
|--------|-----------|-------------|
| `record_step` | `(upde_state, step_idx)` | Record metrics for one engine step |
| `record_regime_change` | `(old, new)` | Record a `spo.regime_change` span |
| `span` | `(name, attributes=None)` | Trace a block of code as a span |

**Metrics exported**, each with the attribute `spo.regime`:

| Metric | Type | Description |
|--------|------|-------------|
| `spo.r_global` | gauge | Mean order parameter R of the layers |
| `spo.stability_proxy` | gauge | `stability_proxy` of the recorded state |
| `spo.steps_total` | counter | Number of recorded steps |

::: scpn_phase_orchestrator.adapters.opentelemetry

### Prometheus

Fetches Prometheus instant and range metrics as a validated telemetry input
boundary. The adapter rejects malformed decoded JSON, malformed result/sample
structures, non-finite JSON constants, boolean/negative/non-real sample
timestamps, and non-finite sample values before returning arrays or scalars.

**PrometheusAdapter API:**

```python
PrometheusAdapter(endpoint: str, timeout: float = 10.0)
```

| Method | Signature | Description |
|--------|-----------|-------------|
| `fetch_metric` | `(query, start, end, step) -> NDArray[np.float64]` | Fetch the finite values of at most one series |
| `fetch_instant` | `(query) -> float` | Fetch a scalar or the value of exactly one series |

A result with several series raises `ValueError`, because the adapter cannot know
which one is meant; aggregate or filter in the query. A query that Prometheus
refuses raises `ValueError`, an unreachable server `ConnectionError`.

::: scpn_phase_orchestrator.adapters.prometheus

### Metrics Exporter

Lightweight metrics export helpers used by services that do not need the full
OpenTelemetry adapter.

::: scpn_phase_orchestrator.adapters.metrics_exporter

### Redis Store

Optional Redis-backed state exchange for deployments that need shared runtime
state outside the local process. Install it with the extra `redis`. A server on
another host needs TLS, a CA bundle, a certificate that is valid for the host name,
and a password. A server that does not answer raises `ConnectionError`, a refused
command `RuntimeError`.

::: scpn_phase_orchestrator.adapters.redis_store

## Hardware Adapters

### Modbus/TLS

Industrial control interface for power grids, HVAC, and manufacturing.
Translates ControlAction to Modbus register writes over TLS. The adapter needs
pymodbus 3.8.6 or later. The certificate of the device must name the `host` that
the adapter is given. A failed exchange raises `ConnectionError`, and the next
call opens a new connection.

::: scpn_phase_orchestrator.adapters.modbus_tls

### OPC-UA SCADA Bridge

Read-only ingestion from OPC-UA servers for Industry 4.0 SCADA/DCS systems.
`OpcUaTag` and `OpcUaBridgeConfig` validate the endpoint and tag mapping;
`OpcUaPhaseBridge.extract_phases` turns decoded process-tag sample series
(temperatures, pressures, flow rates) into physical-channel phase states with
the tag's declared waveform extractor (`hilbert`/`physical`, `wavelet`, or
`zero_crossing`), with no network dependency. Live reads use the optional
`asyncua` dependency (`opcua` extra): `collect_live` connects, reads
`samples_per_tag` values per tag, and disconnects; `read_live` reads from an
already-connected client. Each tag is read at its `sample_rate_hz`, so 128 samples
at 10 Hz take 12.7 s, and a reading late by more than one period ends in
`TimeoutError`. On Windows a wait can end 17 ms late, so read a tag at 50 Hz or
less there. With `interval_s` you choose the spacing yourself, and late readings
are not refused. The bridge never writes to the server.

Without a security policy the connection is neither signed nor encrypted. A
secured connection names the policy, the mode and three files, and the bridge
connects with exactly these or not at all:

| Setting | Values |
|---|---|
| `security_policy` | `Basic256Sha256`, `Aes128Sha256RsaOaep`, `Aes256Sha256RsaPss` |
| `security_mode` | `Sign`, `SignAndEncrypt` |
| `client_certificate`, `client_private_key` | certificate with the application URI, and its key without a password |
| `server_certificate` | certificate of the expected server |

`collect_live` applies them. For a connection you keep open, use
`client = await bridge.prepare_client()`; the synchronous `connect()` refuses a
secured configuration.

```python
from scpn_phase_orchestrator.adapters import OpcUaTag, OpcUaPhaseBridge

bridge = OpcUaPhaseBridge.from_tags(
    "opc.tcp://plc.local:4840/scada",
    [
        OpcUaTag(
            node_id="ns=2;s=Reactor.Temp",
            name="reactor_temp",
            sample_rate_hz=10.0,
            extractor_type="wavelet",
        )
    ],
)
samples = await bridge.collect_live(samples_per_tag=128)
phases = bridge.extract_phases(samples)
```

::: scpn_phase_orchestrator.adapters.opcua_bridge

### MQTT Edge Bridge

Read-only ingestion from MQTT brokers for edge/IoT sensor fleets. `MqttTag` and
`MqttBridgeConfig` validate the broker endpoint and topic mapping;
`decode_payload` parses raw or JSON payloads, `ingest_messages` folds a batch of
received `(topic, payload)` messages into per-tag sample series, and
`extract_phases` turns those series into physical-channel phase states with the
tag's declared waveform extractor (`hilbert`/`physical`, `wavelet`, or
`zero_crossing`) — all with no network dependency. `collect_live` subscribes via
the optional `paho-mqtt` dependency (`mqtt` extra) and accumulates messages. It
raises `ValueError` at the first message it cannot decode, and `ConnectionError`
when the broker refuses the login or a topic or when there is no connection at the
end of the time limit. A topic that delivers too little leaves a short or empty
series. The bridge never publishes to the broker.

A tag names one topic; wildcards and shared subscriptions are refused. A value the
broker retained is left out, because it may be of any age. After a lost connection
every series starts anew, so that no series has a gap. The time limit is 10 s
unless you set `timeout_s`; allow more than `samples_per_tag / sample_rate_hz`.
Pass your own `client` for a user name or a private certificate authority.

```python
from scpn_phase_orchestrator.adapters import MqttTag, MqttPhaseBridge

bridge = MqttPhaseBridge.from_tags(
    "broker.local",
    [
        MqttTag(
            topic="plant/reactor/temp",
            name="reactor_temp",
            sample_rate_hz=10.0,
            extractor_type="zero_crossing",
        )
    ],
)
samples = bridge.collect_live(samples_per_tag=128, timeout_s=20.0)
phases = bridge.extract_phases(samples)
```

::: scpn_phase_orchestrator.adapters.mqtt_bridge

### IEEE C37.118.2 Synchrophasor Codec

Dependency-free decoder for IEEE C37.118.2-2011 synchrophasor CONFIG-2 and DATA
frames from raw bytes (no network I/O). `SynchrophasorFrameCodec.decode_config2`
recovers each PMU's measurement layout (FORMAT flags, phasor/analog/digital
counts, nominal frequency); `decode_data` then decodes the phasor, frequency,
and analog/digital measurements. An integer FREQ is the deviation from nominal
in millihertz, a float FREQ the frequency itself in hertz, and a value that the
PMU marked as absent becomes NaN. Every frame is CRC-CCITT validated before its
body is read, and malformed input raises a typed `SynchrophasorFrameError`
subclass rather than returning partial data. The byte layout and CRC parameters
were cross-checked against two independent open-source implementations
(`iicsys/pypmu` and `marsolla/Open-C37.118`). `data_frames_to_frequency_series`
assembles a `(time_s, frequency_hz)` series in the exact layout the PMU ringdown
screener consumes, so a decoded stream feeds directly into hash-sealed ringdown
evidence. The live-socket ingestion path is `C37118SessionClient`
(pure-standard-library `asyncio`, no optional extra required); this codec
handles only bytes already read.

```python
from scpn_phase_orchestrator.adapters import (
    SynchrophasorFrameCodec,
    data_frames_to_frequency_series,
)

codec = SynchrophasorFrameCodec()
config = codec.decode_config2(config2_bytes)
frames = tuple(codec.decode_data(data_bytes, config) for data_bytes in stream)
time_s, frequency_hz = data_frames_to_frequency_series(config, frames, pmu_index=0)
```

::: scpn_phase_orchestrator.adapters.synchrophasor_c37118

### IEEE C37.118.2 Phase Bridge

Review-only bridge mapping decoded PMU phasors to oscillator `PhaseState`s. A PMU
phasor is already phase-resolved, so — unlike the OPC-UA/MQTT waveform bridges —
`C37118PhaseBridge` reads the phase directly instead of running a waveform
extractor: `theta` is the phasor angle (rectangular `atan2(imag, real)`, which is
scale-independent, or a floating-point polar angle in radians), `omega` is
`2*pi` times the frame's measured frequency, `amplitude` is the phasor magnitude
in engineering units (integer components scaled by the PHUNIT `10**-5` V/A
factor), and `quality` derives from the STAT data-error and time-sync bits.
Integer *polar* phasors raise rather than emit a fabricated angle (the standard
and the reference implementations disagree on the integer polar angle scale). The
bridge never actuates (`non_actuating` / `execution_disabled`).

```python
from scpn_phase_orchestrator.adapters import (
    C37118PhaseBridge,
    PhasorBinding,
    SynchrophasorFrameCodec,
)

codec = SynchrophasorFrameCodec()
config = codec.decode_config2(config2_bytes)
frames = [codec.decode_data(data_bytes, config) for data_bytes in stream]
bridge = C37118PhaseBridge.from_bindings([PhasorBinding("bus1_va", phasor_index=0)])
phases = bridge.extract_phases(config, frames)
```

::: scpn_phase_orchestrator.adapters.synchrophasor_phase_bridge

### IEEE C37.118.2 Live Session Client

`C37118SessionClient` reads synchrophasor frames from a PDC/PMU over a TCP stream
using only the standard library's `asyncio` (no third-party dependency). It
issues the standard C37.118.2 command frames — request CONFIG-2, turn data on,
turn data off — which are a benign protocol handshake that controls only the
measurement data stream; the client writes no device setpoints and cannot
actuate grid equipment (`non_actuating`). `build_command_frame` constructs a
CRC-sealed COMMAND frame and `read_frame` reassembles one frame from the stream
via its SYNC/FRAMESIZE prefix. The command-word values were verified at source
against the pypmu `CommandFrame` table and the Wireshark synchrophasor dissector
(which cites the standard's Table 15). Decoding is delegated to
`SynchrophasorFrameCodec`.

```python
from scpn_phase_orchestrator.adapters import C37118SessionClient

client = C37118SessionClient(id_code=7)
reader, writer = await client.open_connection("pdc.local", 4712)
try:
    config = await client.request_configuration(reader, writer)
    frames = await client.collect_data_frames(reader, writer, config, count=30)
finally:
    writer.close()
```

::: scpn_phase_orchestrator.adapters.synchrophasor_client

### Hardware I/O

Sensor input from BrainFlow boards (extra `brainflow`), a simulated board, and
registers over plain Modbus TCP.

Hardware I/O sample buffers and simulated-board frequency configuration
accept only finite real sensor amplitudes and finite positive real frequencies;
boolean and complex aliases are rejected before buffering or synthetic EEG
generation so flags and phasors cannot enter real sensor channels.

::: scpn_phase_orchestrator.adapters.hardware_io

## Gaian Mesh Bridge

The  implements **Layer 12: Distributed Mesh** of the SCPN architecture. It provides decentralized inter-node synchronization via stateless UDP heartbeats.

Multiple independent instances of SPO running across different machines can "couple" together. Instead of exchanging raw (N)$ phases, nodes exchange their macroscopic **Order Parameters** ({global}, \Psi_{global}$). The bridge integrates the peer fields and translates them into external forcing parameters ($\zeta$, $\Psi$) for the local .

### Features

- **Stateless UDP Broadcasting:** Designed for high-frequency, loss-tolerant mesh topologies.
- **Topological Consensus:** Enables thousands of independent agents (drones, servers) to synchronize without a central command node.
- **Timeout-Aware:** Automatically drops stale peers from the mean-field calculation to prevent phantom drag.

Peer and local `psi` values are finite real phases on the circle; negative
finite phases are canonicalised modulo `2*pi` before mesh-drive computation.

::: scpn_phase_orchestrator.adapters.gaian_mesh_bridge

## LSL BCI Entrainment Bridge

The `LSLBCIBridge` implements **Phase 9: Biological Integration** of the SCPN
augmentation roadmap. It establishes a real-time feedback loop between human
neural oscillations and the phase orchestrator.

By utilizing the **Lab Streaming Layer (LSL)** protocol, the bridge can ingest
live EEG data from a wide range of hardware (OpenBCI, Muse, Neuralink, etc.).
It extracts the instantaneous phase of target brainwaves (e.g., Alpha or Gamma
rhythms) and provides them as input to the `ActiveInferenceAgent` for
predictive entrainment.

Without a current phase the bridge raises an error and never returns a
substitute. The guide lists the cases.

### Features

- **Real-Time Phase Extraction:** Uses the endpoint-corrected Hilbert transform
  of one frequency band on a sliding window (`oscillators.endpoint_phase`).
- **Hardware Agnostic:** Supports any EEG device with an LSL outlet.
- **Review-only stimulation targets (research scaffold):** can compute proposed
  auditory/visual stimulation targets from the measured phase, for offline
  research use only. This is an unvalidated experimental adapter — it makes no
  clinical claim and must not be used to drive stimulation of a person.

::: scpn_phase_orchestrator.adapters.lsl_bci_bridge

## Remanentia Bridge

::: scpn_phase_orchestrator.adapters.remanentia_bridge

## Synapse Bridges

The synapse bridges translate phase-channel and coupling data into sibling
service contracts while keeping the normal audit path unchanged.
The channel bridge treats hub WebSocket frames as untrusted JSON: decoded
messages must use finite JSON values and unique object keys before sender,
type, or payload fields can affect phase-channel state. When the hub ends the
connection, `listen_once()` logs it and `connected` becomes `False`; the caller
then calls `connect()` again and the agents keep their state.

::: scpn_phase_orchestrator.adapters.synapse_channel_bridge

::: scpn_phase_orchestrator.adapters.synapse_coupling_bridge

## FMI 3.0 Co-Simulation Export

`adapters.fmi_cosimulation` wraps the Koopman MPC controller as an FMI 3.0
co-simulation slave so a simulation master (Dymola, OpenModelica, FMPy) can drive
the SPO controller as a block: set the measured state and set point, call
`do_step`, read back the proposed control. The slave, the `modelDescription.xml`
generator and the `.fmu` packager are pure NumPy, and the description follows the
FMI 3.0 schema. The archive has no C-ABI binary: a third-party FMI tool can read
its interface, but to run it needs a runtime (made for example with `unifmu`)
that rebuilds the controller from `resources/model.json`. That file has the three
matrices, the dictionary and the whole controller configuration, with `null` for
a missing bound. A predictor with other observables than a `KoopmanDictionary` is
refused. The reverse import
direction is `cosimulate`, a co-simulation master that drives the controller
slave against a plant supplied as a step callable — an external plant FMU plugs
in by wrapping its FMI runtime (e.g. `fmpy`) as that callable.

::: scpn_phase_orchestrator.adapters.fmi_cosimulation

## Adapter selection guidance

Choose adapter layers by failure tolerance and change management profile:

| Deployment pattern | Recommended adapter set | Primary constraint |
|--------------------|-----------------------|-------------------|
| Internal production control loop | `control` or `hardware` adapters only where bounded actuators are required | bounded actuation and deterministic replay |
| Observability-first rollout | `opentelemetry`, `metrics_exporter`, `prometheus` | low-latency visibility before actuation |
| Cross-repo data exchange | `fusion_core_bridge`, `scpn_control_bridge`, `neurocore_bridge` | schema compatibility and replayability |
| Hardware field trial | `modbus_tls`, `hardware_io` with explicit opt-in flags | physical safety and rollback path |
| Research and co-compilation | `hybrid_cocompiler`, `quantum_control_bridge` | review-only policy and explicit scope notes |

`spo doctor` reports the package-local FMI and hybrid co-compiler review/export
surfaces as optional adapter diagnostics. A warning there means the package is
missing an expected local adapter export; it does not mean SPO is connected to a
live FMI runtime, QPU, neuromorphic backend, or actuator.

Every adapter contributes a conversion boundary. Production changes should only
depend on adapters that are covered by active parity and boundary tests for the
target release.

## Security and quality boundary

Adapter boundaries should remain explicit in runtime runbooks:

- validate all external payloads before deriving phase or coupling state,
- keep non-production adapters out of critical paths by default,
- keep adapter version, endpoint, and mode in audit metadata so post-hoc reviews
  can identify where control decisions changed.

That boundary allows teams to reuse the same internal core while keeping
external dependencies isolated from safety-critical decision flow.
