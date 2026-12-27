# QueueWaves

Research application that watches microservices and reports when several of them
fail together. A crossed threshold is not proof that a cascade is in progress,
and this repository does not establish that QueueWaves warns earlier than
ordinary service telemetry. The [guide](../../guide/queuewaves.md) explains the
measurement, the settings and what was measured.

## Pipeline position

QueueWaves uses parts of SPO on measured signals; it does not simulate them:

```text
PrometheusCollector.scrape()      one sample per service
         │
PhaseComputePipeline.tick()       phases, coherence, PLV, regime, imprint
         │                        (BoundaryObserver, RegimeManager, ImprintModel)
AnomalyDetector.detect()          retry storm, cascade, chronic degradation
         │
WebhookAlerter.send()             Slack or generic webhook
```

## Configuration

::: scpn_phase_orchestrator.apps.queuewaves.config

## Pipeline

::: scpn_phase_orchestrator.apps.queuewaves.pipeline

## Coherence

::: scpn_phase_orchestrator.apps.queuewaves.coherence

## One-shot check

::: scpn_phase_orchestrator.apps.queuewaves.oneshot

## Detector

::: scpn_phase_orchestrator.apps.queuewaves.detector

## Alerter

::: scpn_phase_orchestrator.apps.queuewaves.alerter

## Collector

::: scpn_phase_orchestrator.apps.queuewaves.collector

## Server

::: scpn_phase_orchestrator.apps.queuewaves.server
