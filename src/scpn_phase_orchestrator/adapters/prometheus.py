# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Prometheus metrics adapter

"""Prometheus HTTP adapter for validated instant and range metric queries.

``PrometheusAdapter`` validates endpoint URLs, timeouts, query text, range
bounds, and step size before issuing standard Prometheus API requests. Network
failures are reported as ``ConnectionError``; refused queries, results with
several series and malformed responses as ``ValueError``. The adapter fetches
metric values only; it does not run a server or mutate orchestration state.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from http.client import HTTPException
from math import isfinite
from typing import Any, TypeAlias, cast
from urllib.error import HTTPError
from urllib.parse import urlencode, urlparse
from urllib.request import Request

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator._http import http_opener, read_answer
from scpn_phase_orchestrator._json_input import decode_json

FloatArray: TypeAlias = NDArray[np.float64]
FloatLike: TypeAlias = str | bytes | bytearray | memoryview | int | float

# Prometheus answers 400 to a query it cannot read and 422 to one it cannot execute.
_REFUSED_QUERY = (400, 422)


def _reject_json_constant(value: str) -> None:
    """Raise if the JSON value is a forbidden constant."""
    raise ValueError(f"non-finite JSON constant {value!r} is not allowed")


def _reject_duplicate_json_key(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Raise if the JSON object has duplicate keys."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r} is not allowed")
        result[key] = value
    return result


class PrometheusAdapter:
    """Fetch time-series metrics from a Prometheus endpoint."""

    def __init__(self, endpoint: str, timeout: float = 10.0):
        if not isinstance(endpoint, str) or not endpoint:
            raise ValueError("Prometheus endpoint must be a non-empty http(s) URL")
        parsed = urlparse(endpoint)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("Prometheus endpoint must be a non-empty http(s) URL")
        if isinstance(timeout, bool):
            raise ValueError("Prometheus timeout must be finite and positive")
        try:
            parsed_timeout = float(timeout)
        except (TypeError, ValueError) as exc:
            raise ValueError("Prometheus timeout must be finite and positive") from exc
        if not isfinite(parsed_timeout) or parsed_timeout <= 0.0:
            raise ValueError("Prometheus timeout must be finite and positive")
        self._endpoint = endpoint.rstrip("/")
        self._timeout = parsed_timeout

    def fetch_metric(
        self, query: str, start: float, end: float, step: float
    ) -> FloatArray:
        """Query Prometheus range API, return values as 1-D float array.

        The query must select at most one series. Without a series the array is
        empty.

        Parameters
        ----------
        query : str
            PromQL query string.
        start : float
            Range start time as a UNIX timestamp.
        end : float
            Range end time as a UNIX timestamp.
        step : float
            Sampling step in seconds.

        Returns
        -------
        FloatArray
            The range query values as a 1-D float array.

        Raises
        ------
        ConnectionError
            If the Prometheus server is unreachable or its answer is cut off.
        ValueError
            If Prometheus refuses the query, the result holds several series, or
            the query or response is invalid.
        """
        query_text = _require_query_text(query)
        start_f = _require_finite_float(start, "start")
        end_f = _require_finite_float(end, "end")
        step_f = _require_finite_float(step, "step")
        if end_f < start_f:
            raise ValueError("Prometheus end must be >= start")
        if step_f <= 0.0:
            raise ValueError("Prometheus step must be positive")
        data = self._query(
            "query_range",
            {"query": query_text, "start": start_f, "end": end_f, "step": step_f},
        )
        series = _single_series(_response_results(data))
        values = [] if series is None else _range_values(series)
        result: FloatArray = np.array(values, dtype=np.float64)
        return result

    def fetch_instant(self, query: str) -> float:
        """Query Prometheus instant API, return scalar value.

        The query must yield a scalar or exactly one series.

        Parameters
        ----------
        query : str
            PromQL query string.

        Returns
        -------
        float
            The instant query scalar value.

        Raises
        ------
        ConnectionError
            If the Prometheus server is unreachable or its answer is cut off.
        ValueError
            If Prometheus refuses the query, the result holds several series, or
            the query or response is invalid.
        """
        query_text = _require_query_text(query)
        data = self._query("query", {"query": query_text})
        results = _response_results(data)
        if data.get("resultType") == "scalar":
            return _sample_value(results, field_name="scalar result")
        series = _single_series(results)
        if series is None:
            raise ValueError("Prometheus returned empty result set")
        return _instant_value(series)

    def _query(self, path: str, params: Mapping[str, object]) -> Mapping[str, Any]:
        """Return the ``data`` object of an accepted query, else raise."""
        url = f"{self._endpoint}/api/v1/{path}?{urlencode(params)}"
        req = Request(url, headers={"Accept": "application/json"})
        try:
            with http_opener().open(req, timeout=self._timeout) as resp:
                body = _load_response_body(read_answer(resp))
        except HTTPError as exc:
            exc.close()
            if exc.code in _REFUSED_QUERY:
                raise ValueError("Prometheus refused the query") from None
            raise ConnectionError("Prometheus query failed") from None
        except (HTTPException, OSError):
            raise ConnectionError("Prometheus query failed") from None
        if body.get("status") != "success":
            raise ValueError(f"Prometheus returned status={body.get('status')}")
        data = body.get("data")
        if not isinstance(data, Mapping):
            raise ValueError("Prometheus response data must be an object")
        return data


def _require_query_text(query: str) -> str:
    """Return the validated non-empty PromQL query text, else raise."""
    if not isinstance(query, str):
        raise ValueError("Prometheus query must be a non-empty string")
    query_text = query.strip()
    if not query_text:
        raise ValueError("Prometheus query must be a non-empty string")
    return query_text


def _require_finite_float(value: object, field_name: str) -> float:
    """Return ``value`` as a finite float, else raise ``ValueError``."""
    if isinstance(value, bool):
        raise ValueError(f"Prometheus {field_name} must be finite")
    if not isinstance(value, (str, bytes, bytearray, memoryview, int, float)):
        raise ValueError(f"Prometheus {field_name} must be finite")
    try:
        parsed = float(cast(FloatLike, value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Prometheus {field_name} must be finite") from exc
    if not isfinite(parsed):
        raise ValueError(f"Prometheus {field_name} must be finite")
    return parsed


def _load_response_body(raw: bytes) -> Mapping[str, Any]:
    """Return the parsed JSON body from a Prometheus response, else raise."""
    try:
        body = decode_json(
            raw,
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_json_key,
        )
    except json.JSONDecodeError as exc:
        raise ValueError("Prometheus returned malformed JSON") from exc
    except ValueError as exc:
        raise ValueError(
            "Prometheus JSON must contain finite JSON numbers and unique object keys"
        ) from exc
    if not isinstance(body, Mapping):
        raise ValueError("Prometheus response must be a JSON object")
    return body


def _response_results(data: Mapping[str, Any]) -> Sequence[Any]:
    """Return the result list of a Prometheus response, else raise."""
    results = data.get("result")
    if not isinstance(results, list):
        raise ValueError("Prometheus response result must be a list")
    return results


def _single_series(results: Sequence[Any]) -> object | None:
    """Return the only series, ``None`` without one, and raise for several."""
    if len(results) > 1:
        raise ValueError(
            f"Prometheus returned {len(results)} series; the query must select one"
        )
    return results[0] if results else None


def _require_sample_pair(sample: object, *, field_name: str) -> Sequence[Any]:
    """Return a validated [timestamp, value] sample pair, else raise."""
    if (
        not isinstance(sample, Sequence)
        or isinstance(sample, (bytes, str))
        or len(sample) != 2
    ):
        raise ValueError(f"Prometheus {field_name} must contain sample pairs")
    return sample


def _require_sample_timestamp(value: object) -> float:
    """Return the validated sample timestamp, else raise."""
    timestamp = _require_finite_float(value, "sample timestamp")
    if timestamp < 0.0:
        raise ValueError("Prometheus sample timestamp must be non-negative")
    return timestamp


def _range_values(series: object) -> list[float]:
    """Return the (timestamp, value) series from a range query result."""
    if not isinstance(series, Mapping):
        raise ValueError("Prometheus result series must be an object")
    samples = series.get("values")
    if not isinstance(samples, list):
        raise ValueError("Prometheus range result values must be a list")

    values: list[float] = []
    for sample in samples:
        values.append(_sample_value(sample, field_name="range result values"))
    return values


def _instant_value(series: object) -> float:
    """Return the single (timestamp, value) from an instant query result."""
    if not isinstance(series, Mapping):
        raise ValueError("Prometheus result series must be an object")
    return _sample_value(series.get("value"), field_name="instant result value")


def _sample_value(sample: object, *, field_name: str) -> float:
    """Return the value of one [timestamp, value] pair, else raise."""
    pair = _require_sample_pair(sample, field_name=field_name)
    _require_sample_timestamp(pair[0])
    return _require_finite_float(pair[1], "sample value")
