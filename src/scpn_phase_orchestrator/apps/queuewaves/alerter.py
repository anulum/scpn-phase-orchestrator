# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — QueueWaves webhook alerter

"""Webhook alert dispatch with cooldown-based anomaly deduplication.

The alerter formats QueueWaves anomalies for generic JSON or Slack-style sinks,
and keeps one cooldown for each sink and each anomaly type, service and severity.
A cooldown begins with a delivery: an alert that a sink refused is offered again
at the next tick, and a storm that becomes critical is reported at once. HTTP
failures are logged and never raised.
"""

from __future__ import annotations

import logging
import time
from math import isfinite
from numbers import Real
from typing import Any, TypeAlias

from scpn_phase_orchestrator.apps.queuewaves.config import AlertSink
from scpn_phase_orchestrator.apps.queuewaves.detector import Anomaly

__all__ = ["WebhookAlerter"]

logger = logging.getLogger(__name__)

_SEND_ERRORS: tuple[type[BaseException], ...] = (OSError, RuntimeError)
try:
    from httpx import HTTPError, InvalidURL
except ImportError:  # pragma: no cover
    # httpx is optional; without it no alert is sent and none of its errors occur.
    pass
else:
    _SEND_ERRORS += (HTTPError, InvalidURL)

_Key: TypeAlias = tuple[int, str, str, str]

_NO_SINK = -1
"""Sink number of the dry run."""

_SEVERITY_COLORS = {"critical": "#FF0000", "warning": "#FFA500"}
_SEVERITY_EMOJI = {"critical": ":rotating_light:", "warning": ":warning:"}


def _require_cooldown_seconds(value: object) -> float:
    """Return the cooldown seconds as a validated non-negative value, else raise."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("cooldown_seconds must be a finite non-negative real")
    cooldown = float(value)
    if not isfinite(cooldown) or cooldown < 0.0:
        raise ValueError("cooldown_seconds must be a finite non-negative real")
    return cooldown


def _format_slack(anomaly: Anomaly, suppressed: int = 0) -> dict[str, Any]:
    """Format an alert as a Slack message payload."""
    emoji = _SEVERITY_EMOJI.get(anomaly.severity, ":question:")
    color = _SEVERITY_COLORS.get(anomaly.severity, "#808080")
    text = anomaly.message
    if suppressed > 0:
        text += f" ({suppressed} suppressed since last alert)"
    return {
        "attachments": [
            {
                "color": color,
                "blocks": [
                    {
                        "type": "section",
                        "text": {
                            "type": "mrkdwn",
                            "text": (
                                f"{emoji} *{anomaly.type}* [{anomaly.severity}]\n{text}"
                            ),
                        },
                    }
                ],
            }
        ],
    }


def _format_generic(anomaly: Anomaly, suppressed: int = 0) -> dict[str, Any]:
    """Format an alert as a generic webhook payload."""
    return {
        "type": anomaly.type,
        "severity": anomaly.severity,
        "service": anomaly.service,
        "value": anomaly.value,
        "threshold": anomaly.threshold,
        "tick": anomaly.tick,
        "message": anomaly.message,
        "suppressed_count": suppressed,
    }


class WebhookAlerter:
    """Posts anomaly alerts to configured webhook sinks with deduplication."""

    def __init__(self, sinks: list[AlertSink], cooldown_seconds: float = 300.0):
        cooldown = _require_cooldown_seconds(cooldown_seconds)
        self._sinks = sinks
        self._cooldown = cooldown
        self._delivered_at: dict[_Key, float] = {}
        self._suppressed: dict[_Key, int] = {}

    async def send(self, anomalies: list[Anomaly]) -> list[Anomaly]:
        """Post the anomalies whose cooldown is over to every sink.

        Parameters
        ----------
        anomalies : list[Anomaly]
            Detected anomaly records.

        Returns
        -------
        list[Anomaly]
            The anomalies that at least one sink accepted.
        """
        import httpx

        now = time.monotonic()
        due = [
            (index, anomaly)
            for index in range(len(self._sinks))
            for anomaly in anomalies
            if self._is_due(index, anomaly, now)
        ]
        if not due:
            return []
        accepted: set[Anomaly] = set()
        unreachable: set[int] = set()
        async with httpx.AsyncClient(timeout=10.0) as client:
            for index, anomaly in due:
                if index in unreachable:
                    continue
                sink = self._sinks[index]
                form = _format_slack if sink.format == "slack" else _format_generic
                waiting = self._suppressed.get(_key(index, anomaly), 0)
                try:
                    resp = await client.post(sink.url, json=form(anomaly, waiting))
                except _SEND_ERRORS:
                    # One wait per tick is enough for a sink that does not answer.
                    unreachable.add(index)
                    logger.warning("alert POST failed for configured sink")
                    continue
                if resp.is_success:
                    self._begin_cooldown(index, anomaly, now)
                    accepted.add(anomaly)
                else:
                    logger.warning("alert POST refused by configured sink")
        return [anomaly for anomaly in anomalies if anomaly in accepted]

    def send_sync(self, anomalies: list[Anomaly]) -> list[Anomaly]:
        """Return the anomalies that a sink without a network would receive.

        Parameters
        ----------
        anomalies : list[Anomaly]
            Detected anomaly records.

        Returns
        -------
        list[Anomaly]
            The anomalies whose cooldown is over; it begins again for them.
        """
        now = time.monotonic()
        due = [a for a in anomalies if self._is_due(_NO_SINK, a, now)]
        for anomaly in due:
            self._begin_cooldown(_NO_SINK, anomaly, now)
        return due

    def _is_due(self, sink: int, anomaly: Anomaly, now: float) -> bool:
        """Return whether a sink may receive the anomaly, and count it if not."""
        key = _key(sink, anomaly)
        last = self._delivered_at.get(key)
        if last is None or now - last >= self._cooldown:
            return True
        self._suppressed[key] = self._suppressed.get(key, 0) + 1
        return False

    def _begin_cooldown(self, sink: int, anomaly: Anomaly, now: float) -> None:
        """Note a delivery and start to count the suppressed ones again."""
        key = _key(sink, anomaly)
        self._delivered_at[key] = now
        self._suppressed.pop(key, None)


def _key(sink: int, anomaly: Anomaly) -> _Key:
    """Return what one cooldown belongs to."""
    return sink, anomaly.type, anomaly.service, anomaly.severity
