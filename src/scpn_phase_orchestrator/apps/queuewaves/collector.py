# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — QueueWaves Prometheus collector

"""Prometheus metric collection into per-service finite ring buffers.

``MetricBuffer`` stores timestamp/value samples for one monitored service, and
``PrometheusCollector`` scrapes configured PromQL instant queries into those
buffers through an optional httpx client. Scrape failures are logged per service
and do not mutate unrelated buffers. A sample without a finite value, such as the
``NaN`` of a rate divided by zero, is skipped, and so is a query that selects
several series. The collector only returns ready signal arrays for downstream
phase extraction; it does not infer anomalies or send alerts.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Iterable
from math import isfinite
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

__all__ = ["MetricBuffer", "PrometheusCollector"]
FloatArray: TypeAlias = NDArray[np.float64]

logger = logging.getLogger(__name__)

_HTTPError: type[Exception]
try:
    from httpx import HTTPError as _HTTPXError
except ImportError:  # pragma: no cover
    # httpx is optional; without it a base I/O error stands in for its HTTPError.
    _HTTPError = OSError
else:
    _HTTPError = _HTTPXError

_SCRAPE_ERRORS: tuple[type[BaseException], ...] = (OSError, RuntimeError, _HTTPError)
_ANSWER_ERRORS = (KeyError, TypeError, ValueError, OverflowError)


class MetricBuffer:
    """Fixed-size ring buffer of (timestamp, value) pairs for one service."""

    def __init__(self, maxlen: int = 64):
        if maxlen < 1:
            raise ValueError(f"maxlen must be >= 1, got {maxlen}")
        self._maxlen = maxlen
        self._buf: deque[tuple[float, float]] = deque(maxlen=maxlen)

    def push(self, timestamp: float, value: float) -> None:
        """Append a (timestamp, value) pair to the ring buffer.

        Parameters
        ----------
        timestamp : float
            The sample timestamp.
        value : float
            The value.
        """
        self._buf.append((timestamp, value))

    @property
    def ready(self) -> bool:
        """True when at least 4 samples are buffered (minimum for phase extraction).

        Returns
        -------
        bool
            True when at least 4 samples are buffered (minimum for phase extraction).
        """
        return len(self._buf) >= 4

    @property
    def full(self) -> bool:
        """True when the buffer has reached maximum capacity.

        Returns
        -------
        bool
            True when the buffer has reached maximum capacity.
        """
        return len(self._buf) >= self._maxlen

    def values_array(self) -> FloatArray:
        """Return buffered values as a float64 array (timestamps excluded).

        Returns
        -------
        FloatArray
            Buffered values as a float64 array (timestamps excluded).
        """
        return np.array([v for _, v in self._buf], dtype=np.float64)

    def __len__(self) -> int:
        return len(self._buf)


class PrometheusCollector:
    """Scrapes Prometheus instant query API for configured services.

    Requires httpx (installed via pip install scpn-phase-orchestrator[queuewaves]).
    """

    def __init__(
        self,
        prometheus_url: str,
        queries: dict[str, str],
        buffer_length: int = 64,
    ):
        self._base_url = prometheus_url.rstrip("/")
        self._queries = queries
        self._buffers: dict[str, MetricBuffer] = {
            name: MetricBuffer(maxlen=buffer_length) for name in queries
        }
        self._client: Any = None

    @property
    def buffers(self) -> dict[str, MetricBuffer]:
        """Per-service metric ring buffers keyed by service name.

        Returns
        -------
        dict[str, MetricBuffer]
            Per-service metric ring buffers keyed by service name.
        """
        return self._buffers

    async def _get_client(self) -> Any:
        """Return the cached HTTP client, creating it if needed."""
        if self._client is None:
            import httpx

            self._client = httpx.AsyncClient(timeout=10.0)
        return self._client

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def scrape(self) -> dict[str, MetricBuffer]:
        """Fire one PromQL instant query per service, push results into buffers.

        Returns
        -------
        dict[str, MetricBuffer]
            Fire one PromQL instant query per service, push results into buffers.
        """
        client = await self._get_client()
        for name, promql in self._queries.items():
            try:
                resp = await client.get(
                    f"{self._base_url}/api/v1/query",
                    params={"query": promql},
                )
                resp.raise_for_status()
                data = resp.json()["data"]
                result = data["result"]
                if data.get("resultType") == "scalar":
                    self._store(name, [result])
                else:
                    series = _only_series(result)
                    self._store(name, [] if series is None else [series["value"]])
            except _SCRAPE_ERRORS:
                logger.warning("scrape failed for %s", name, exc_info=True)
            except _ANSWER_ERRORS:
                # A 2xx response of another form must not abort the scrape of the
                # remaining services; log and skip this one, honouring the
                # per-service isolation contract stated in the module docstring.
                logger.warning(
                    "malformed Prometheus response for %s", name, exc_info=True
                )
        return self._buffers

    async def backfill(
        self, *, end: float, samples: int, step_s: float
    ) -> dict[str, MetricBuffer]:
        """Fill each buffer from one PromQL range query per service.

        A one-shot health check needs a phase history, not a single instant
        sample, so it asks Prometheus for the last ``samples`` points spaced
        ``step_s`` apart ending at ``end``. Failures are logged per service and
        leave that buffer unfilled, as :meth:`scrape` does.

        Parameters
        ----------
        end : float
            Unix timestamp of the most recent sample to request.
        samples : int
            Number of points to request per service (at least 1).
        step_s : float
            Spacing between points in seconds (positive).

        Returns
        -------
        dict[str, MetricBuffer]
            The per-service buffers after the range queries.

        Raises
        ------
        ValueError
            If ``samples`` is below 1 or ``step_s`` is not positive.
        """
        if samples < 1:
            raise ValueError("samples must be at least 1")
        if not step_s > 0.0:
            raise ValueError("step_s must be positive")
        client = await self._get_client()
        start = end - (samples - 1) * step_s
        for name, promql in self._queries.items():
            try:
                resp = await client.get(
                    f"{self._base_url}/api/v1/query_range",
                    params={
                        "query": promql,
                        "start": start,
                        "end": end,
                        "step": step_s,
                    },
                )
                resp.raise_for_status()
                series = _only_series(resp.json()["data"]["result"])
                self._store(name, [] if series is None else series["values"])
            except _SCRAPE_ERRORS:
                logger.warning("range query failed for %s", name, exc_info=True)
            except _ANSWER_ERRORS:
                logger.warning(
                    "malformed Prometheus range response for %s", name, exc_info=True
                )
        return self._buffers

    def _store(self, name: str, samples: Iterable[Any]) -> None:
        """Push the finite samples of one answer and log how many had no value."""
        parsed = [(float(ts), float(value)) for ts, value in samples]
        finite = [pair for pair in parsed if all(map(isfinite, pair))]
        for ts, value in finite:
            self._buffers[name].push(ts, value)
        if len(finite) < len(parsed):
            logger.warning(
                "%d samples without a finite value for %s",
                len(parsed) - len(finite),
                name,
            )

    def scrape_sync(
        self,
        values: dict[str, tuple[float, float]],
    ) -> dict[str, MetricBuffer]:
        """Push values synchronously for testing: {name: (timestamp, value)}.

        Parameters
        ----------
        values : dict[str, tuple[float, float]]
            The scalar values.

        Returns
        -------
        dict[str, MetricBuffer]
            Push values synchronously for testing: {name: (timestamp, value)}.
        """
        for name, (ts, val) in values.items():
            if name in self._buffers:
                self._buffers[name].push(ts, val)
        return self._buffers

    def get_signal_arrays(self) -> dict[str, FloatArray]:
        """Return value arrays for all ready buffers.

        Returns
        -------
        dict[str, FloatArray]
            Value arrays for all ready buffers.
        """
        return {
            name: buf.values_array() for name, buf in self._buffers.items() if buf.ready
        }


def _only_series(results: Any) -> Any:
    """Return the only series, ``None`` without one, and raise for several.

    Prometheus does not define the order of the series of an instant query, so
    the first of several could be another target at every scrape.
    """
    if len(results) > 1:
        raise ValueError(f"the query selects {len(results)} series, not one")
    return results[0] if results else None
