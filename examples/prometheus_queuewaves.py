#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — QueueWaves on simulated error rates
#
# Watches five simulated services through the pipeline and the detector of
# QueueWaves. After three minutes the clients of three services begin to retry
# together, so their errors come in common bursts.
#
# Usage: python examples/prometheus_queuewaves.py
# Requires: pip install scpn-phase-orchestrator

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator.apps.queuewaves.config import QueueWavesConfig, ServiceDef
from scpn_phase_orchestrator.apps.queuewaves.detector import AnomalyDetector
from scpn_phase_orchestrator.apps.queuewaves.pipeline import PhaseComputePipeline

ERRORS = ("order-api", "payment-svc", "inventory")
INTERVAL_S = 15.0
WINDOW = 64
TICKS = 140
STORM_BEGINS = WINDOW + 12


def simulated_metrics(seed: int = 7) -> dict[str, NDArray[np.float64]]:
    """Return one sample per scrape, as range queries to Prometheus would."""
    rng = np.random.default_rng(seed)
    samples = WINDOW + TICKS
    retries = rng.random(samples) < 1.0 / 12.0
    retries[:STORM_BEGINS] = False
    burst = np.convolve(retries, np.ones(3))[:samples] > 0
    metrics = {}
    for name in ERRORS:
        errors = rng.poisson(np.where(burst, 8.0, 2.0)).astype(np.float64)
        metrics[name] = np.convolve(errors, np.ones(4) / 4.0)[:samples]
    metrics["gateway-p99"] = 0.2 + 0.02 * rng.standard_normal(samples)
    metrics["total-throughput"] = 900.0 + 40.0 * rng.standard_normal(samples)
    return metrics


def main() -> None:
    """Slide the window over the metrics and print what an operator would see."""
    services = [ServiceDef(name, "simulated", "micro") for name in ERRORS]
    services += [
        ServiceDef("gateway-p99", "simulated", "meso"),
        ServiceDef("total-throughput", "simulated", "macro"),
    ]
    cfg = QueueWavesConfig(
        "http://localhost:9090",
        services,
        scrape_interval_s=INTERVAL_S,
        buffer_length=WINDOW,
    )
    pipeline = PhaseComputePipeline(cfg)
    detector = AnomalyDetector(cfg.thresholds)
    metrics = simulated_metrics()

    print("minute  R_bad  by chance  regime    alarms")
    for tick in range(TICKS + 1):
        window = {
            name: values[tick : tick + WINDOW] for name, values in metrics.items()
        }
        snap = pipeline.tick(window)
        alarms = sorted({(a.type, a.severity) for a in detector.detect(snap)})
        if tick % 10 == 0:
            told = ", ".join(f"{kind} ({severity})" for kind, severity in alarms) or "-"
            print(
                f"{tick * INTERVAL_S / 60.0:6.1f}  {snap.r_bad:.3f}  "
                f"{snap.r_bad_limit:9.3f}  {snap.regime:8}  {told}"
            )
    print("\nAgainst a real Prometheus: spo queuewaves serve --config queuewaves.yaml")


if __name__ == "__main__":
    main()
