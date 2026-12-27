# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — QueueWaves E2E retry storm tests

"""End to end: watches over healthy services and over a retry storm."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_phase_orchestrator.apps.queuewaves.alerter import WebhookAlerter
from scpn_phase_orchestrator.apps.queuewaves.config import (
    QueueWavesConfig,
    ServiceDef,
    ThresholdConfig,
)
from scpn_phase_orchestrator.apps.queuewaves.detector import Anomaly, AnomalyDetector
from scpn_phase_orchestrator.apps.queuewaves.pipeline import (
    PhaseComputePipeline,
    PipelineSnapshot,
)
from tests.queuewaves_signals import common_bursts, slow_noise

FloatArray = NDArray[np.float64]
Alarms = list[list[Anomaly]]


THRESHOLDS = ThresholdConfig()
WATCHED = 300
"""Ticks of one watch; a window holds 64 samples."""


def _watch(micro: int, signals: FloatArray) -> tuple[list[PipelineSnapshot], Alarms]:
    """Slide the window over the signals as the server does, one sample per tick."""
    services = [ServiceDef(f"svc-{k}", "up", "micro") for k in range(micro)]
    services += [
        ServiceDef("gateway", "up", "meso"),
        ServiceDef("total", "up", "macro"),
    ]
    cfg = QueueWavesConfig("http://localhost:9090", services)
    pipeline = PhaseComputePipeline(cfg)
    detector = AnomalyDetector(cfg.thresholds)
    snaps, alarms = [], []
    for tick in range(WATCHED):
        window = {
            svc.name: signals[row, tick : tick + cfg.buffer_length]
            for row, svc in enumerate(services)
        }
        snaps.append(pipeline.tick(window))
        alarms.append(detector.detect(snaps[-1]))
    return snaps, alarms


@pytest.mark.parametrize("memory", [0.0, 0.8])
@pytest.mark.parametrize("micro", [1, 2, 3, 6])
def test_independent_services_raise_no_lasting_alarm(micro: int, memory: float) -> None:
    """The former pipeline raised a cascade alarm at every tick of such a watch."""
    rng = np.random.default_rng(100 * micro)
    signals = slow_noise(rng, micro + 2, WATCHED + 64, memory) + 20.0
    snaps, alarms = _watch(micro, signals)
    assert sum(bool(found) for found in alarms) <= 0.05 * WATCHED
    assert sum(snap.regime == "critical" for snap in snaps) == 0


@pytest.mark.parametrize("micro", [3, 6])
def test_a_retry_storm_is_reported_while_it_lasts(micro: int) -> None:
    rng = np.random.default_rng(micro)
    storm = common_bursts(rng, micro, WATCHED + 64)
    others = slow_noise(rng, 2, WATCHED + 64, 0.8)
    _, alarms = _watch(micro, np.concatenate([storm, others]))
    storms = [a for found in alarms for a in found if a.type == "retry_storm_forming"]
    assert len(storms) >= 0.9 * WATCHED
    assert sum(a.severity == "critical" for a in storms) >= 0.6 * WATCHED
    chronic = {a.service for a in alarms[-1] if a.type == "chronic_degradation"}
    assert chronic == {f"svc-{k}" for k in range(micro)}


def test_a_storm_is_reported_within_a_window_of_its_beginning() -> None:
    rng = np.random.default_rng(11)
    begin = 150
    micro = slow_noise(rng, 4, WATCHED + 64, 0.5)
    micro[:, begin:] += 3.0 * common_bursts(rng, 1, WATCHED + 64 - begin)
    signals = np.concatenate([micro, slow_noise(rng, 2, WATCHED + 64, 0.5)])
    _, alarms = _watch(4, signals)
    storms = [any(a.type == "retry_storm_forming" for a in found) for found in alarms]
    first_sample = begin - 64
    assert sum(storms[:first_sample]) == 0
    assert 0 < storms.index(True) - first_sample <= 64
    assert all(storms[-50:])


def test_an_operator_receives_a_storm_once_per_cooldown() -> None:
    rng = np.random.default_rng(3)
    storm = common_bursts(rng, 3, WATCHED + 64)
    others = slow_noise(rng, 2, WATCHED + 64, 0.8)
    _, alarms = _watch(3, np.concatenate([storm, others]))
    alerter = WebhookAlerter([], cooldown_seconds=THRESHOLDS.cooldown_seconds)
    sent = [a for found in alarms for a in alerter.send_sync(found)]
    keys = [(a.type, a.service, a.severity) for a in sent]
    assert len(keys) == len(set(keys))
    assert ("retry_storm_forming", "cluster", "critical") in keys
