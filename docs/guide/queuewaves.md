# QueueWaves Cascade Failure Detector

QueueWaves watches health metrics of microservices and reports when several
services fail together. Errors of independent services come at their own times;
clients that retry together make them rise and fall as one (a "retry storm").
QueueWaves measures that agreement as phase coherence.

It is a research application. The repository measures it on simulated services
only and does not show that it warns earlier than ordinary alerts on error
rates and latency. Compare it with those on your own traces before you rely on
it.

## Architecture

```text
PrometheusCollector ──► PhaseComputePipeline ──► AnomalyDetector ──► WebhookAlerter
  (one sample per         (phases and coherence    (three types)       (Slack or generic
   scrape and service)     of one window)                               webhook POST)
                                 │
                                 └──► REST API + WebSocket ──► dashboard
```

Services are grouped into layers: `micro` is watched, `meso` and `macro` are
context. At every scrape the pipeline takes the last `buffer_length` samples of
all services and

1. removes mean and trend from every signal and reads its phase at each sample
   (Hilbert transform);
2. measures the coherence of a group: the root of the mean correlation between
   the phases of its pairs, 0 for services that move independently and 1 for
   services that move as one. `R_bad` belongs to the watched layer, `R_good` to
   the others together;
3. estimates how large the coherence of independent services with the same memory
   gets by chance (`r_bad_limit`). A value below that limit is no evidence;
4. measures how firmly the mean phases of two layers are locked (PLV);
5. sets the regime from the thresholds: `critical` above `r_bad_critical`,
   `degraded` or `recovery` above `r_bad_warn`, otherwise `nominal`;
6. raises the imprint of the services that take part in a storm and lets it fade
   afterwards.

QueueWaves observes. In a storm the snapshot lists proposals (`actions`), always
towards looser coupling; nothing applies them.

## Configuration

`QueueWavesConfig` is loaded from YAML:

```yaml
prometheus_url: http://prometheus:9090
scrape_interval_s: 15.0
buffer_length: 64

services:
  - name: order-api
    promql: "(sum(rate(http_requests_total{service='order-api',code=~'5..'}[1m])) or vector(0)) / clamp_min(sum(rate(http_requests_total{service='order-api'}[1m])), 1)"
    layer: micro
    channel: P
  - name: payment-svc
    promql: "(sum(rate(http_requests_total{service='payment-svc',code=~'5..'}[1m])) or vector(0)) / clamp_min(sum(rate(http_requests_total{service='payment-svc'}[1m])), 1)"
    layer: micro
    channel: P
  - name: inventory
    promql: "(sum(rate(http_requests_total{service='inventory',code=~'5..'}[1m])) or vector(0)) / clamp_min(sum(rate(http_requests_total{service='inventory'}[1m])), 1)"
    layer: micro
    channel: P
  - name: gateway-p99
    promql: "histogram_quantile(0.99, sum by (le) (rate(http_request_duration_seconds_bucket{service='gateway'}[5m])))"
    layer: meso
    channel: P
  - name: total-throughput
    promql: "sum(rate(http_requests_total[5m]))"
    layer: macro
    channel: P
  - name: retry-budget
    promql: "sum(retry_budget_remaining)"
    layer: macro
    channel: RetryBudget
    extractor_type: event

thresholds:
  r_bad_warn: 0.50
  r_bad_critical: 0.70
  plv_cascade: 0.85
  imprint_chronic: 1.5
  chance_sigma: 2.4
  cooldown_seconds: 300.0

coupling:
  strength: 0.50
  decay: 0.25

server:
  host: 0.0.0.0
  port: 8080

alert_sinks:
  - url: https://hooks.slack.com/services/T.../B.../xxx
    format: slack
  - url: https://ops.example.com/api/alert
    format: generic

security:
  mode: production
  api_key_env: QUEUEWAVES_API_KEY
  rate_limit_per_minute: 120
```

The production-ready template lives at
`domainpacks/queuewaves/queuewaves.production.yaml`. It sets
`security.mode: production`, `api_key_env: QUEUEWAVES_API_KEY`, and a positive
request rate limit, so deployments do not need to remember those fields from
scratch.

Every `promql` must select one series, so aggregate over instances and labels,
for example with `sum(...)`. A query that selects several is logged as
`malformed Prometheus response` and gives no sample.

A scrape without a finite sample, such as the `NaN` of a rate divided by zero,
repeats the last value, so that the samples of all services stay at the same
moments. When a quarter of `buffer_length` in a row is missing, the service
starts again with an empty buffer. Services with fewer than 16 samples, or with
less than half of what the longest signal has, take no part; the snapshot names
them in `missing`.

### Choosing the signals

- **Watch failures, not load.** Put the share of failed requests into `micro`.
  Request rates of all services follow the common load, and that looks like a
  storm. The template returns 0 while a service has no failure; a signal that
  does not change has no phase and agrees with nothing.
- **Give at least three watched services.** Two have a single pair, whose
  agreement is hard to tell from chance; one has none.
- **Keep `rate(...[1m])` short against the window.** A long range makes signals
  slow, slow signals agree by chance more often, and `r_bad_limit` rises.

### Key Fields

| Field | Default | Meaning |
|-------|---------|---------|
| `prometheus_url` | required | Prometheus base URL |
| `scrape_interval_s` | 15.0 | Seconds between scrape cycles |
| `buffer_length` | 64 | Samples per window and service, at least 16 |
| `services[].channel` | P | Binding channel ID. `P`, `I`, and `S` have default extractors; named channels are allowed. |
| `services[].extractor_type` | channel default | Required for named channels; accepts the normal binding extractor names and aliases. Only for the compiled `BindingSpec`: the watch reads the phase of every signal in the same way |
| `thresholds.r_bad_warn` | 0.50 | `R_bad` of a warning |
| `thresholds.r_bad_critical` | 0.70 | `R_bad` of a critical alarm |
| `thresholds.chance_sigma` | 2.4 | Standard deviations between chance and evidence; 0 turns the comparison off |
| `thresholds.plv_cascade` | 0.85 | PLV between a watched layer and another one |
| `thresholds.imprint_chronic` | 1.5 | Imprint of a service, between 0 and 5 |
| `thresholds.cooldown_seconds` | 300.0 | Time without a repeated alert per sink |
| `coupling.strength`, `coupling.decay` | 0.50, 0.25 | Only for the compiled `BindingSpec`; the watch does not use them |
| `server.host`, `server.port` | 127.0.0.1, 8080 | Address of the server without `--host` and `--port` |
| `security.mode` | production | `production` requires API key auth and limits the rate; `development` opens every address to whoever reaches the port |
| `security.api_key_env` | QUEUEWAVES_API_KEY | Environment variable containing the API key |
| `security.rate_limit_per_minute` | 120 | Per-key request limit in production mode |

### ConfigCompiler

`ConfigCompiler.compile(cfg)` converts `QueueWavesConfig` into a `BindingSpec`:

- Each layer group becomes a `HierarchyLayer`
- `micro` goes to `bad_layers`, `meso` and `macro` to `good_layers`
- `coupling.strength` and `coupling.decay` become its coupling
- Boundaries set from `r_bad_warn` (soft) and `r_bad_critical` (hard)

## Running

### Continuous server

```bash
export QUEUEWAVES_API_KEY="$(openssl rand -hex 32)"
spo queuewaves serve --config domainpacks/queuewaves/queuewaves.production.yaml
```

Starts a FastAPI application. It scrapes Prometheus on each interval, analyses
the window, sends alerts and pushes the state over the WebSocket. The first
result comes after 16 scrapes. The address comes from `--host` and `--port`, else
from the `server` section of the file, else it is `127.0.0.1:8080`.

Unless the file names `security.mode: development`, REST and WebSocket clients must send
`X-API-Key: <value of QUEUEWAVES_API_KEY>`.

### One-shot check

```bash
spo queuewaves check --config queuewaves.yaml
```

Fetches one window of every service with one range query each, analyses it, and
prints `R_good`, `R_bad` and the regime. It exits with 0 without anomalies, with
1 if there are any, and with 2 if a service returned too little data (for example
because Prometheus cannot be reached): 2 means "unknown", never "healthy". One
window cannot tell a chronic state, which needs the memory of the server. Use it
in CI or cron.

## REST API

All endpoints are prefixed with `/api/v1/`.

| Method | Path | Returns |
|--------|------|---------|
| GET | `/api/v1/health` | `{"status": "ok", "tick": N}`; status 503 and `"stopped"` when an error ended the watch |
| GET | `/api/v1/state` | Latest `PipelineSnapshot` dict |
| GET | `/api/v1/state/history?n=100` | Last N snapshots |
| GET | `/api/v1/anomalies` | Active anomaly list |
| GET | `/api/v1/services` | Layer, phase, frequency, imprint and coherence of every service |
| GET | `/api/v1/plv` | PLV matrix of the layers |
| GET | `/api/v1/metrics/prometheus` | Prometheus text exposition format |
| POST | `/api/v1/check` | The one-shot check; 503 if a service has too little data. It does not touch the watch |

## WebSocket

Connect to `/ws/stream`. Messages are JSON:

```json
{"type": "tick", "data": {"r_good": 0.12, "r_bad": 0.55, "regime": "degraded", ...}}
{"type": "anomaly", "data": {"type": "retry_storm_forming", "severity": "warning", ...}}
```

The server pushes a `tick` message after each scrape cycle and an `anomaly`
message for each detected anomaly. Up to 64 messages wait for a client that
reads slowly; after that it misses the oldest ones. A client never holds up the
watch.

Client-to-server WebSocket content is deliberately narrow. The server accepts
only keepalive messages: an empty text frame, `ping`, `pong`, or JSON objects
whose only key is the string `type` with value `ping` or `pong`. JSON constants
such as `NaN`, duplicate object keys, extra fields, arrays, booleans, and
command-like payloads are rejected with close code `1003`; text frames above
1024 UTF-8 bytes are rejected with close code `1009`. QueueWaves is a telemetry
stream, not a command channel; control, configuration, or actuation requests
must use reviewed SPO operator workflows instead of the WebSocket.

## Anomaly Types

| Type | Trigger | Severity |
|------|---------|----------|
| `retry_storm_forming` | `R_bad > r_bad_warn` and `R_bad > r_bad_limit` | warning |
| `retry_storm_forming` | `R_bad > r_bad_critical` and `R_bad > r_bad_limit` | critical |
| `cascade_propagation` | PLV of a watched layer and another one `> plv_cascade` | warning |
| `chronic_degradation` | Imprint of a service `> imprint_chronic` | warning |

**retry_storm_forming**: the failures of the watched services rise and fall
together.

**cascade_propagation**: the failures keep a fixed phase relation to another
layer, for example to the latency of the gateway. A lag does not matter. Layers
that are not watched may follow one load together; that is not reported.

**chronic_degradation**: the service has taken part in a storm for a good part
of a window. The imprint fades to a third within one window after the storm.

### What was measured

`tests/apps/queuewaves/test_e2e_retry_storm.py` watches simulated services over
300 ticks with the default thresholds and holds these bounds:

- independent services, 1, 2, 3 or 6 watched ones, with and without memory between
  the samples: an alarm in at most 5 % of the ticks, never a critical regime;
- a storm that quadruples the errors of 3 or 6 services in common bursts: an
  alarm in at least 90 % of the ticks, a critical one in at least 60 %;
- a storm that begins during the watch: reported within one window.

Real services depend on each other in more ways than these signals.

## Alerting

### Slack format

```json
{
  "attachments": [{
    "color": "#FF0000",
    "blocks": [{
      "type": "section",
      "text": {"type": "mrkdwn", "text": ":rotating_light: *retry_storm_forming* [critical]\nR_bad=0.75 > 0.70 -- retry storm imminent"}
    }]
  }]
}
```

### Generic webhook format

```json
{
  "type": "retry_storm_forming",
  "severity": "critical",
  "service": "cluster",
  "value": 0.75,
  "threshold": 0.70,
  "tick": 42,
  "message": "R_bad=0.750 > 0.7 -- retry storm imminent",
  "suppressed_count": 3
}
```

After a sink accepted an alert, the same type for the same service in the same
severity is held back from that sink for `cooldown_seconds`. A storm that turns
from warning to critical is sent at once. A sink that refuses an alert or does
not answer within ten seconds gets it again at the next tick; the other sinks
receive theirs all the same.
`suppressed_count` tells how many alerts the cooldown held back since the last
delivery.

## Dashboard

A single-file HTML dashboard is served at `/`. It connects to `/ws/stream` and
shows `R_good` and `R_bad` over the last 120 ticks, the regime, the phase of
every service and the last 50 alerts. In production mode a browser cannot send
the `X-API-Key` header with the WebSocket; let the reverse proxy add it after its
own login.

## Production Deployment

```bash
export QUEUEWAVES_API_KEY="$(openssl rand -hex 32)"
spo queuewaves serve --config domainpacks/queuewaves/queuewaves.production.yaml
```

QueueWaves runs in one process, which holds the memory of the watch. Run behind nginx or
Traefik for TLS termination. The production template already sets
`security.mode: production`; the server refuses to start unless
`QUEUEWAVES_API_KEY` is present. For multiple clusters, run one QueueWaves
instance per Prometheus source.
