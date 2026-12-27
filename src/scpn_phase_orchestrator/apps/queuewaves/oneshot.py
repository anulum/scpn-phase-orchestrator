# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — QueueWaves one-shot check

"""One health check from the recent history of every service.

The check asks Prometheus for one window per service and analyses it with its own
collector and pipeline. It shares nothing with a running watch, so that asking
for a check neither adds samples to the watch nor moves its regime.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from scpn_phase_orchestrator.apps.queuewaves.collector import PrometheusCollector
from scpn_phase_orchestrator.apps.queuewaves.config import QueueWavesConfig
from scpn_phase_orchestrator.apps.queuewaves.detector import Anomaly, AnomalyDetector
from scpn_phase_orchestrator.apps.queuewaves.pipeline import (
    PhaseComputePipeline,
    PipelineSnapshot,
)

__all__ = ["CheckResult", "MissingDataError", "check_once"]


class MissingDataError(Exception):
    """Prometheus returned too little data for the named services."""

    def __init__(self, services: list[str]):
        self.services = services
        super().__init__(f"not enough data for {', '.join(services)}")


@dataclass(frozen=True)
class CheckResult:
    """The snapshot of one check and the anomalies in it."""

    snapshot: PipelineSnapshot
    anomalies: list[Anomaly]


async def check_once(cfg: QueueWavesConfig) -> CheckResult:
    """Fetch one window of every service and analyse it.

    Parameters
    ----------
    cfg : QueueWavesConfig
        The deployment to check.

    Returns
    -------
    CheckResult
        The measured state and its anomalies.

    Raises
    ------
    MissingDataError
        If a service has too little data. A partial check never reads as healthy.
    """
    collector = PrometheusCollector(
        cfg.prometheus_url,
        {svc.name: svc.promql for svc in cfg.services},
        cfg.buffer_length,
    )
    try:
        await collector.backfill(
            end=time.time(), samples=cfg.buffer_length, step_s=cfg.scrape_interval_s
        )
    finally:
        await collector.close()
    snapshot = PhaseComputePipeline(cfg).tick(collector.get_signal_arrays())
    if snapshot.missing:
        raise MissingDataError(snapshot.missing)
    return CheckResult(snapshot, AnomalyDetector(cfg.thresholds).detect(snapshot))
