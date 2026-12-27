# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — QueueWaves anomaly detector

"""Pure anomaly detection over QueueWaves pipeline snapshots.

The detector classifies retry-storm formation, cascade propagation, and chronic
degradation from an immutable snapshot and validated thresholds. It returns
structured anomaly records with severity, service, value, threshold, tick, and
message fields only; dispatch, suppression, operator notification, and runtime
control decisions are handled by separate modules.
"""

from __future__ import annotations

from dataclasses import dataclass

from scpn_phase_orchestrator.apps.queuewaves.config import ThresholdConfig
from scpn_phase_orchestrator.apps.queuewaves.pipeline import PipelineSnapshot

__all__ = ["Anomaly", "AnomalyDetector"]


@dataclass(frozen=True)
class Anomaly:
    """A detected anomaly: retry storm, cascade propagation, or chronic degradation."""

    type: str  # retry_storm_forming | cascade_propagation | chronic_degradation
    severity: str  # warning | critical
    service: str
    value: float
    threshold: float
    tick: int
    message: str


def _storm_msg(r_bad: float, threshold: float, label: str) -> str:
    """Return the alert message for a detected storm."""
    return f"R_bad={r_bad:.3f} > {threshold} — {label}"


class AnomalyDetector:
    """Detects three anomaly types from pipeline snapshots."""

    def __init__(self, thresholds: ThresholdConfig):
        self._t = thresholds

    def detect(self, snap: PipelineSnapshot) -> list[Anomaly]:
        """Run all anomaly checks against a pipeline snapshot.

        Parameters
        ----------
        snap : PipelineSnapshot
            The runtime snapshot.

        Returns
        -------
        list[Anomaly]
            All anomaly checks against a pipeline snapshot.
        """
        anomalies: list[Anomaly] = []
        anomalies.extend(self._check_retry_storm(snap))
        anomalies.extend(self._check_cascade(snap))
        anomalies.extend(self._check_chronic(snap))
        return anomalies

    def _check_retry_storm(self, snap: PipelineSnapshot) -> list[Anomaly]:
        """Return the retry storm that the watched coherence shows, if any."""
        r_bad = snap.r_bad
        if r_bad <= snap.r_bad_limit:
            return []
        if r_bad > self._t.r_bad_critical:
            return [
                Anomaly(
                    type="retry_storm_forming",
                    severity="critical",
                    service="cluster",
                    value=r_bad,
                    threshold=self._t.r_bad_critical,
                    tick=snap.tick,
                    message=_storm_msg(
                        r_bad, self._t.r_bad_critical, "retry storm imminent"
                    ),
                )
            ]
        if r_bad > self._t.r_bad_warn:
            return [
                Anomaly(
                    type="retry_storm_forming",
                    severity="warning",
                    service="cluster",
                    value=r_bad,
                    threshold=self._t.r_bad_warn,
                    tick=snap.tick,
                    message=_storm_msg(
                        r_bad, self._t.r_bad_warn, "retry storm forming"
                    ),
                )
            ]
        return []

    def _check_cascade(self, snap: PipelineSnapshot) -> list[Anomaly]:
        """Return the layers that are locked with a watched one.

        Layers that are not watched may follow one load together without a failure.
        """
        anomalies: list[Anomaly] = []
        plv = snap.plv_matrix
        n = len(plv)
        for i in range(n):
            for j in range(i + 1, n):
                if not {i, j} & set(snap.watched_layers):
                    continue
                val = plv[i][j]
                if val > self._t.plv_cascade:
                    msg = f"PLV(L{i},L{j})={val:.3f} > {self._t.plv_cascade} — cascade"
                    anomalies.append(
                        Anomaly(
                            type="cascade_propagation",
                            severity="warning",
                            service=f"layer_{i}_to_{j}",
                            value=val,
                            threshold=self._t.plv_cascade,
                            tick=snap.tick,
                            message=msg,
                        )
                    )
        return anomalies

    def _check_chronic(self, snap: PipelineSnapshot) -> list[Anomaly]:
        """Return whether a chronic condition is detected."""
        anomalies: list[Anomaly] = []
        for svc in snap.services:
            if svc.imprint > self._t.imprint_chronic:
                msg = (
                    f"{svc.name} imprint={svc.imprint:.3f}"
                    f" > {self._t.imprint_chronic} — chronic"
                )
                anomalies.append(
                    Anomaly(
                        type="chronic_degradation",
                        severity="warning",
                        service=svc.name,
                        value=svc.imprint,
                        threshold=self._t.imprint_chronic,
                        tick=snap.tick,
                        message=msg,
                    )
                )
        return anomalies
