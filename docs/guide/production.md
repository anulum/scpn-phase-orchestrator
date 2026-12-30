# Production Deployment

## Production Purpose and Risk Scope

## Reader intent for this guide

This guide is for teams that have already completed a replay-validated control
loop and now need to move under operational governance. It is not a first-step
tuning tutorial; it is the transition contract from validated simulation to service
runtime.

Treat every subsection as a governance checkpoint, and keep the audit/replay
surface active until the review policy explicitly allows external action.

This guide is for teams promoting SPO from a controlled simulation path to a
reviewable service path. The key control objective is not speed first, but
failure predictability and controlled blast radius.

SPO is suitable for production only when each layer in the path has clear
evidence and boundaries:

- container and dependency immutability for repeatable startup,
- explicit health checks for simulator and regime state,
- bounded actuator interfaces and explicit rate limits,
- durable audit logging plus replay checks,
- clear separation between simulation outputs and any external write action.

That structure is what makes the deployment claim auditable instead of merely
operational.

## Docker

The repository includes a production-ready `Dockerfile` with three stages:

1. **Rust builder** (`python:3.13-slim`, digest-pinned, Rust 1.101.0 from a
   checksum-verified rustup installer) — builds spo-kernel via maturin
2. **Python builder** (`python:3.13-slim`, same digest) — installs hash-locked
   server dependencies and build tools, then builds SPO and installs the Rust wheel
3. **Production** (`python:3.13-slim`, same digest) — minimal image, non-root user

```bash
docker build -t spo .
docker run --rm --restart=no -p 127.0.0.1:8000:8000 spo
```

The default command serves `domainpacks/minimal_domain/binding_spec.yaml` with
verified native computation. The listener inside the container uses
`0.0.0.0:8000`; the command above publishes it only on host loopback. Ctrl-C
stops the foreground process and `--rm` removes its container.

For a checkout environment, install with
`uv sync --locked --extra server --extra rust` and run
`.venv/bin/spo serve domainpacks/minimal_domain/binding_spec.yaml`. The host
kernel stays in the project's `.venv` and runs within that process.

The default Compose file starts only SPO and uses `restart: "no"`:

```bash
docker compose -f deploy/docker-compose.yml up --build spo-server
# Stop with Ctrl-C, then remove this stack's stopped container and network.
docker compose -f deploy/docker-compose.yml down
```

The optional monitoring stack lives in `deploy/docker-compose.monitoring.yml`.
Start it only when needed, using that additional file and an explicitly supplied
`GRAFANA_ADMIN_PASSWORD`. Its password requirement remains mandatory.
The standalone SPO stack requires no Redis or monitoring service.

`GET /api/config` reports the selected backend, required-native admission and
verified kernel version/digest. `POST /api/step` advances the actual simulation.
See [Runtime API](../reference/api/runtime.md).

## Deployment readiness checkpoints

The production deployment path is treated as an evidence gate, not a one-step
promotion. Before external traffic reaches this path, operators should record:

- backend selection evidence (Python fallback or `spo-kernel`),
- reproducible image metadata (`--sha`-pinned base images and lockfiles),
- health endpoint behaviour under restart, degraded, and normal modes,
- deterministic audit replay command and retention policy,
- explicit actuator approval policy (policy DSL + projection + execution mapper).

These checkpoints are meant to separate simulation-only validation from any
runtime write path. The same checklist is reused in incident response:
if any checkpoint fails to produce a fresh artifact, suspend deployment and
continue in replay-only mode.

The image runs as non-root user `spo` (UID 1000) and includes a deep
HEALTHCHECK against `/api/health`. Base images are pinned by SHA digest
for reproducible builds.

### Production defaults

The container defaults are intentionally locked down for production:

- non-root runtime user (`spo`, UID 1000),
- pinned base-image digests for reproducibility,
- hash-locked dependency installation,
- healthcheck wired to `/api/health`,
- entrypoint constrained to SPO CLI execution.

For hardened deployments, keep these defaults and override only runtime
configuration (bind mounts, environment, network policy).

## QueueWaves Server

Run behind uvicorn with a reverse proxy:

```bash
export QUEUEWAVES_API_KEY="$(openssl rand -hex 32)"
spo queuewaves serve --config /etc/queuewaves/config.yaml --host 127.0.0.1 --port 8080
```

Without the key the server does not start, unless the file names
`security.mode: development`.

For other server settings, write a module with
`app = create_app(load_config(Path("config.yaml")))` and start it with
`uvicorn module:app --workers 1 --loop asyncio`. With uvloop 0.24.0 clients that
read the stream slowly received cut messages; both `spo` commands use the standard
event loop.

QueueWaves runs in one process, which holds the memory of the watch. Do not use
several workers. Place behind nginx or Traefik for TLS, rate limiting, and static file
serving.

Example nginx config:

```nginx
upstream queuewaves {
    server 127.0.0.1:8080;
}

server {
    listen 443 ssl;
    server_name qw.example.com;

    location / {
        proxy_pass http://queuewaves;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
    }
}
```

The `Upgrade`/`Connection` headers are required for WebSocket passthrough.

## OpenTelemetry

`OTelExporter` records into the tracer and meter provider of the process. Set
both up once and point them at an OpenTelemetry collector:

```bash
pip install "scpn-phase-orchestrator[otel]" opentelemetry-exporter-otlp-proto-grpc
```

```python
from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from scpn_phase_orchestrator.runtime.observability import OTelExporter

collector = "http://otel-collector:4317"
resource = Resource.create({"service.name": "spo-production"})

tracer_provider = TracerProvider(resource=resource)
tracer_provider.add_span_processor(
    BatchSpanProcessor(OTLPSpanExporter(endpoint=collector, insecure=True))
)
trace.set_tracer_provider(tracer_provider)

reader = PeriodicExportingMetricReader(
    OTLPMetricExporter(endpoint=collector, insecure=True)
)
metrics.set_meter_provider(MeterProvider(metric_readers=[reader], resource=resource))

exporter = OTelExporter(service_name="spo-production")
```

`insecure=True` sends the data without TLS; use it only inside a trusted network.
The name given to `OTelExporter` is the instrumentation scope. The name that a
backend shows as the service comes from `service.name` of the resource.

Exported metrics, each with the attribute `spo.regime`:

| Metric | Type | Description |
|--------|------|-------------|
| `spo.r_global` | gauge | Global Kuramoto order parameter R |
| `spo.stability_proxy` | gauge | Mean R across layers |
| `spo.steps_total` | counter | Total UPDE integration steps |

Spans: `spo.regime_change` with attributes `spo.regime.old`, `spo.regime.new`,
and one span for every `exporter.span(name)`.

Without a provider the spans and metrics are discarded, also when the `otel`
extra is installed.

## Prometheus

QueueWaves exposes a `/api/v1/metrics/prometheus` endpoint in text exposition
format:

```text
queuewaves_r_good 0.123456
queuewaves_r_bad 0.654321
queuewaves_r_bad_limit 0.512000
queuewaves_regime{name="degraded"} 1
queuewaves_tick 42
queuewaves_phase{service="order-api"} 3.141592
queuewaves_imprint{service="order-api"} 0.523000
```

Add this endpoint as a Prometheus scrape target. Build Grafana dashboards from
`queuewaves_r_good`, `queuewaves_r_bad` against `queuewaves_r_bad_limit` (what
independent services reach by chance), and the per-service `queuewaves_phase` and
`queuewaves_imprint` series.

## Audit Logging

Enable audit logging for deterministic replay and compliance:

```bash
spo run binding_spec.yaml --steps 10000 --audit /var/log/spo/run.jsonl
```

For a parallel protobuf event stream, add `--audit-stream`. The shared
simulation core flushes and verifies that event stream once at run end and
surfaces the result on the returned `SimulationResult`; it does not run an
O(n) stream scan before every control proposal.

```bash
spo run binding_spec.yaml \
  --steps 10000 \
  --audit /var/log/spo/run.jsonl \
  --audit-stream /var/log/spo/run.spoa
```

The audit log is a JSONL file containing:

- Header record (oscillator count, dt, seed, amplitude mode)
- Per-step records (phases, omegas, knm, alpha, zeta, psi, state, actions)
- Event records (regime transitions, boundary violations)
- SHA-256 hash chain that shows changed records, and HMAC signatures with `SPO_AUDIT_KEY`

Verify integrity and determinism:

```bash
spo replay /var/log/spo/run.jsonl --verify
```

This re-executes the simulation from the header parameters and checks that
every transition matches the logged state. Hash chain integrity is verified
independently.

Write audit logs to a persistent volume. Do not write to ephemeral container
storage.

## Access to the simulation server

With `SPO_API_KEY` set, which production mode requires, only `/api/health`
answers without the key.

- Programs send the key as the `X-API-Key` header, also with the WebSocket.
- A browser opens `/`, signs in once and stays signed in for twelve hours. Its
  cookie is marked `Secure` when the request came over HTTPS; behind a proxy that
  ends TLS, let the proxy send `X-Forwarded-Proto` and `Host $host`, and name the
  address of the proxy in `FORWARDED_ALLOW_IPS` if it is another computer.
- Prometheus sends the key of `/api/metrics` with `http_headers`:

```yaml
scrape_configs:
  - job_name: spo-server
    metrics_path: /api/metrics
    http_headers:
      X-API-Key:
        files: [/etc/prometheus/spo-api-key]
    static_configs:
      - targets: ["spo-server:8000"]
```

`SPO_MAX_STREAMS` (32) bounds the open streams; a further one is refused.
`SPO_RATE_LIMIT_PER_MINUTE` (120 in production) bounds the requests that change
the simulation.

## Health Checks

### Core API (`/api/health`)

The core REST API exposes a deep health endpoint that checks engine state,
R finiteness, and regime subsystem:

```json
GET /api/health → 200
{
  "status": "healthy",
  "checks": {
    "engine": "ok",
    "R_finite": "ok",
    "regime": "ok"
  }
}
```

If any subsystem degrades, `status` changes to `"degraded"` with the
failing check identified. Use as a Kubernetes readiness probe:

```yaml
readinessProbe:
  httpGet:
    path: /api/health
    port: 8000
  initialDelaySeconds: 5
  periodSeconds: 15
```

The Dockerfile HEALTHCHECK uses this endpoint to verify the server
is genuinely functional, not just importable.

### QueueWaves (`/api/v1/health`)

QueueWaves has its own health endpoint returning `{"status": "ok", "tick": N}`.
Use as a liveness probe:

```yaml
livenessProbe:
  httpGet:
    path: /api/v1/health
    port: 8080
  initialDelaySeconds: 10
  periodSeconds: 30
```

For batch `spo run`, health is indicated by the exit code (0 = success).

## Container Registry (GHCR)

Tagged releases are built, scanned, and pushed to GitHub Container Registry:

```bash
# Pull the latest release
docker pull ghcr.io/anulum/scpn-phase-orchestrator:latest

# Pull a specific version
docker pull ghcr.io/anulum/scpn-phase-orchestrator:2.0.0
```

## Kubernetes

`deploy/helm` holds a chart with one Deployment and one Service. It is not in a
chart repository; install it from a checkout of the release tag:

```bash
git clone --branch v2.0.0 --depth 1 https://github.com/anulum/scpn-phase-orchestrator.git
helm install coherence scpn-phase-orchestrator/deploy/helm
```

The chart takes the image of its own release unless `image.tag` names another.

The chart in release 1.7.1 and before differs in three points:

- It names an image that was never published; add `--set image.tag=1.7.1`.
- `service.port` changes the port of the container too, while the image listens
  on 8000; leave it at 8000.
- It does not know `apiKeySecret`. Helm ignores the setting without a word, both
  calls below stay open, and only the network can protect the Service.

The container listens on port 8000; `service.port` changes only the Service. It
runs as UID 1000 without capabilities and with a read-only root file system, and
CI starts the image under the same restrictions and the same memory limit.

Anyone who reaches the Service can read and change the simulation unless
`apiKeySecret.name` names a Secret. With it the container runs in production
mode, and every address except `/api/health` needs the value of its entry
`api-key` as `X-API-Key`, or a browser that signed in with it on `/`:

```bash
kubectl create secret generic spo-api-key --from-file=api-key=./api-key.txt
helm install coherence scpn-phase-orchestrator/deploy/helm --set apiKeySecret.name=spo-api-key
```

The probes read `/api/health`, which needs no key.

The publish pipeline (`.github/workflows/publish.yml`) performs:

1. **Build** — multi-stage Dockerfile with Rust FFI + Python
2. **Scan** — Trivy and Grype checks for CRITICAL/HIGH CVEs (either gate blocks publish on failure)
3. **Push** — tagged version + `latest` to `ghcr.io/anulum/`

Container images include the Rust kernel for maximum performance.
The pure-Python fallback wheel is published separately to PyPI.

## Security

- **AGPL compliance**: all deployments must make source available per AGPL v3
  terms. Commercial licensing available for proprietary use.
- **No secrets in binding specs**: binding YAML files are checked into
  version control. Prometheus URLs with auth tokens should use environment
  variable substitution or a secrets manager.
- **Audit log integrity**: the SHA-256 hash chain shows a changed record. Whoever
  can write the whole log can compute a new chain, so production needs
  `SPO_AUDIT_KEY`, which signs every record. Store logs on append-only storage for
  compliance workloads.
- **Evidence files**: in production a monitor takes its operating point only from a
  file that `SPO_AUDIT_KEY` signed; see
  [Signed evidence](../reference/api/monitor_grid_modal_stream.md#signed-evidence).
- **WebSocket**: in production mode, the default, the QueueWaves stream asks for
  the `X-API-Key` header. A browser cannot send it with a WebSocket, so let the
  reverse proxy add it after its own login. Development mode asks for nothing.

For hardening adapter traffic, deploy sane environment defaults:

```bash
export SPO_ADAPTER_RATE_LIMIT_PER_MINUTE=120
export QUEUEWAVES_API_KEY="$(openssl rand -hex 32)"
export PROMETHEUS_TOKEN_PATH=/run/secrets/prometheus/token

# TLS client certs for SCADA bindings come from mounted secret volume.
export SPO_MODBUS_TLS_CERT_PATH=/run/secrets/scada/client.pem
export SPO_MODBUS_TLS_KEY_PATH=/run/secrets/scada/client.key
export SPO_MODBUS_CA_CERT_PATH=/run/secrets/scada/ca.pem
```

Use host/port validation and rate-limit checks before each write path so malformed
production inputs fail fast with generic errors.

## Scaling

One SPO instance per domain. The UPDE engine is stateful (phases, coupling,
imprint) and not designed for horizontal scaling within a single domain.

For QueueWaves monitoring multiple clusters, run one instance per Prometheus
source. Each instance maintains its own phase state and alert cooldown timers.

## Monitoring Checklist

Track these signals via OTel gauges or Prometheus metrics:

| Signal | Source | Alert condition |
|--------|--------|-----------------|
| `R_global` | order parameter | Sustained drop below 0.3 |
| Regime | `RegimeManager.current` | Transition to `critical` |
| Boundary violations | `BoundaryObserver` | Any `hard` violation |
| Policy actions | `SupervisorPolicy.decide()` | Action rate spike |
| Step latency | wall clock per step | >20% above baseline |
| Audit log size | file system | Disk usage threshold |
