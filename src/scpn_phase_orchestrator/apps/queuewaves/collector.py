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
import time
from collections import deque
from collections.abc import Iterable, Mapping
from http.client import HTTPException
from math import isfinite
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator._http import MAX_ANSWER_BYTES, AnswerTooLargeError
from scpn_phase_orchestrator._json_input import decode_json
from scpn_phase_orchestrator.apps.queuewaves.config import MIN_SAMPLES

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

_SCRAPE_ERRORS: tuple[type[BaseException], ...] = (
    OSError,
    RuntimeError,
    HTTPException,
    _HTTPError,
)
_ANSWER_ERRORS = (KeyError, TypeError, ValueError, OverflowError)


class MetricBuffer:
    """Fixed-size ring buffer of (timestamp, value) pairs for one service.

    The buffers of all services advance together, one sample per scrape, so that
    equal positions from the end mean the same moment.
    """

    def __init__(self, maxlen: int = 64):
        if maxlen < 1:
            raise ValueError(f"maxlen must be >= 1, got {maxlen}")
        self._maxlen = maxlen
        self._buf: deque[tuple[float, float]] = deque(maxlen=maxlen)
        self._missed = 0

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
        self._missed = 0

    def miss(self, timestamp: float) -> None:
        """Advance over a scrape without a sample.

        The last value is held, as Prometheus itself holds a sample that is not
        renewed. After a quarter of the buffer without a sample the service has
        no current signal: the buffer is emptied and begins again with the next
        sample.

        Parameters
        ----------
        timestamp : float
            The time of the scrape.
        """
        if not self._buf:
            return
        self._missed += 1
        if 4 * self._missed > self._maxlen:
            self._buf.clear()
            self._missed = 0
        else:
            self._buf.append((timestamp, self._buf[-1][1]))

    @property
    def ready(self) -> bool:
        """True when the buffer holds enough samples for an analysis.

        Returns
        -------
        bool
            True when at least ``MIN_SAMPLES`` samples are buffered.
        """
        return len(self._buf) >= MIN_SAMPLES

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

    async def _ask(self, client: Any, path: str, params: Mapping[str, object]) -> Any:
        """Return the JSON of an accepted query, read up to the common limit."""
        body = bytearray()
        async with client.stream(
            "GET", f"{self._base_url}/api/v1/{path}", params=params
        ) as answer:
            answer.raise_for_status()
            async for part in answer.aiter_bytes():
                body += part
                if len(body) > MAX_ANSWER_BYTES:
                    raise AnswerTooLargeError(MAX_ANSWER_BYTES)
        return decode_json(bytes(body))

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def scrape(self) -> dict[str, MetricBuffer]:
        """Fire one PromQL instant query per service, push results into buffers.

        A service without a finite sample holds its last value, see
        :meth:`MetricBuffer.miss`.

        Returns
        -------
        dict[str, MetricBuffer]
            The per-service buffers, all one scrape further.
        """
        now = time.time()
        client = await self._get_client()
        for name, promql in self._queries.items():
            samples: list[tuple[float, float]] = []
            try:
                data = (await self._ask(client, "query", {"query": promql}))["data"]
                result = data["result"]
                if data.get("resultType") == "scalar":
                    samples = _finite_samples(name, [result])
                else:
                    series = _only_series(result)
                    samples = _finite_samples(
                        name, [] if series is None else [series["value"]]
                    )
            except _SCRAPE_ERRORS:
                logger.warning("scrape failed for %s", name, exc_info=True)
            except _ANSWER_ERRORS:
                # A 2xx response of another form must not abort the scrape of the
                # remaining services; log and skip this one, honouring the
                # per-service isolation contract stated in the module docstring.
                logger.warning(
                    "malformed Prometheus response for %s", name, exc_info=True
                )
            if samples:
                self._buffers[name].push(*samples[0])
            else:
                self._buffers[name].miss(now)
        return self._buffers

    async def backfill(
        self, *, end: float, samples: int, step_s: float
    ) -> dict[str, MetricBuffer]:
        """Fill each buffer from one PromQL range query per service.

        A one-shot health check needs a phase history, not a single instant
        sample, so it asks Prometheus for the last ``samples`` points spaced
        ``step_s`` apart ending at ``end``. Failures are logged per service and
        leave that buffer unfilled. A point without a finite value holds the one
        before it, as a missed :meth:`scrape` does.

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
                answer = await self._ask(
                    client,
                    "query_range",
                    {"query": promql, "start": start, "end": end, "step": step_s},
                )
                series = _only_series(answer["data"]["result"])
                values = _finite_samples(
                    name, [] if series is None else series["values"]
                )
                self._fill(name, values, start, samples, step_s)
            except _SCRAPE_ERRORS:
                logger.warning("range query failed for %s", name, exc_info=True)
            except _ANSWER_ERRORS:
                logger.warning(
                    "malformed Prometheus range response for %s", name, exc_info=True
                )
        return self._buffers

    def _fill(
        self,
        name: str,
        values: list[tuple[float, float]],
        start: float,
        samples: int,
        step_s: float,
    ) -> None:
        """Push one range answer point by point, holding over the points it lacks."""
        by_point = {round((ts - start) / step_s): value for ts, value in values}
        for point in range(samples):
            at = start + point * step_s
            if point in by_point:
                self._buffers[name].push(at, by_point[point])
            else:
                self._buffers[name].miss(at)

    def scrape_sync(
        self,
        values: dict[str, tuple[float, float]],
    ) -> dict[str, MetricBuffer]:
        """Take the values of one scrape from the caller: {name: (timestamp, value)}.

        Parameters
        ----------
        values : dict[str, tuple[float, float]]
            Timestamp and value by service. Unknown names are ignored; the
            buffer of a service that is not named stays as it is.

        Returns
        -------
        dict[str, MetricBuffer]
            The per-service buffers.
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


def _finite_samples(name: str, samples: Iterable[Any]) -> list[tuple[float, float]]:
    """Return the samples of one answer with a value and log how many had none."""
    parsed = [(float(ts), float(value)) for ts, value in samples]
    finite = [pair for pair in parsed if all(map(isfinite, pair))]
    if len(finite) < len(parsed):
        logger.warning(
            "%d samples without a finite value for %s", len(parsed) - len(finite), name
        )
    return finite


def _only_series(results: Any) -> Any:
    """Return the only series, ``None`` without one, and raise for several.

    Prometheus does not define the order of the series of an instant query, so
    the first of several could be another target at every scrape.
    """
    if len(results) > 1:
        raise ValueError(f"the query selects {len(results)} series, not one")
    return results[0] if results else None
