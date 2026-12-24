# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Prometheus adapter tests

"""Tests of the Prometheus adapter against an HTTP server on a local port.

The answers have the form that Prometheus 2.45.3 gives to the same queries.
"""

from __future__ import annotations

import json
import socket
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import TypeVar, get_type_hints
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

from scpn_phase_orchestrator.adapters.prometheus import PrometheusAdapter
from tests.typing_contracts import assert_precise_ndarray_hint

_R = TypeVar("_R")

REFUSED = {"status": "error", "errorType": "bad_data", "error": "parse error"}


class _Prometheus(ThreadingHTTPServer):
    """Give every request the same answer and keep what was asked."""

    def __init__(self, status: int, body: bytes) -> None:
        self.status, self.body = status, body
        self.asked: list[tuple[str, dict[str, list[str]], str | None]] = []
        super().__init__(("127.0.0.1", 0), _Handler)

    @property
    def url(self) -> str:
        """Address of the server."""
        return f"http://127.0.0.1:{self.server_port}"


class _Handler(BaseHTTPRequestHandler):
    server: _Prometheus

    def do_GET(self) -> None:
        """Record the request and send the answer."""
        target = urlsplit(self.path)
        accept = self.headers["Accept"]
        self.server.asked.append((target.path, parse_qs(target.query), accept))
        self.send_response(self.server.status)
        self.send_header("Content-Length", str(len(self.server.body)))
        self.end_headers()
        self.wfile.write(self.server.body)

    def log_message(self, format: str, *args: object) -> None:
        """Keep the test output free of request lines."""


@contextmanager
def _prometheus(answer: object, status: int = 200) -> Iterator[_Prometheus]:
    """Run a server whose answer is ``answer``, encoded unless it is bytes."""
    body = answer if isinstance(answer, bytes) else json.dumps(answer).encode()
    with _Prometheus(status, body) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def _call(fn: Callable[..., _R], *args: object, **kwargs: object) -> _R:
    """Call ``fn`` with arguments that are deliberately outside its types."""
    return fn(*args, **kwargs)


def _success(kind: str, result: object) -> dict[str, object]:
    return {"status": "success", "data": {"resultType": kind, "result": result}}


def _series(**samples: object) -> dict[str, object]:
    return {"metric": {"__name__": "up"}, **samples}


def _range(answer: object, status: int = 200) -> object:
    with _prometheus(answer, status) as server:
        return PrometheusAdapter(server.url).fetch_metric("up", 0, 10, 1).tolist()


def _instant(answer: object, status: int = 200) -> float:
    with _prometheus(answer, status) as server:
        return PrometheusAdapter(server.url).fetch_instant("up")


@pytest.mark.parametrize("endpoint", ["", "localhost:9090", "file:///tmp/prom", 9090])
def test_endpoint_must_be_an_http_url(endpoint: object) -> None:
    """Other schemes and types are refused before anything is sent."""
    with pytest.raises(ValueError, match="endpoint must be a non-empty http"):
        _call(PrometheusAdapter, endpoint)


@pytest.mark.parametrize(
    "timeout", [0.0, -1.0, float("inf"), float("nan"), True, object()]
)
def test_timeout_must_be_finite_and_positive(timeout: object) -> None:
    """A timeout that could wait for ever or not at all is refused."""
    with pytest.raises(ValueError, match="timeout must be finite and positive"):
        _call(PrometheusAdapter, "http://localhost:9090", timeout=timeout)


def test_silent_server_ends_in_the_timeout() -> None:
    """The given timeout, here a whole number, limits the wait."""
    with socket.create_server(("127.0.0.1", 0)) as silent:
        endpoint = f"http://127.0.0.1:{silent.getsockname()[1]}"
        adapter = PrometheusAdapter(endpoint, timeout=1)
        with pytest.raises(ConnectionError, match="^Prometheus query failed$"):
            adapter.fetch_instant("up")


def test_range_query_sends_its_bounds_and_returns_the_values() -> None:
    """The query text arrives unchanged and the samples come back in order."""
    query = 'sum(rate(http_requests_total{job="api"}[5m]))'
    values = [[1000, "0.5"], [1005.5, "0.8"], [1010, "-3e-1"]]
    with _prometheus(_success("matrix", [_series(values=values)])) as server:
        adapter = PrometheusAdapter(f"{server.url}/")
        result = adapter.fetch_metric(f" {query} ", 1000, 1010, 5)
    np.testing.assert_array_equal(result, [0.5, 0.8, -0.3])
    asked = {"query": [query], "start": ["1000.0"], "end": ["1010.0"], "step": ["5.0"]}
    assert server.asked == [("/api/v1/query_range", asked, "application/json")]


def test_range_query_without_a_series_is_an_empty_array() -> None:
    """No match is a valid answer to a range query."""
    with _prometheus(_success("matrix", [])) as server:
        result = PrometheusAdapter(server.url).fetch_metric("missing", 0, 10, 1)
    assert result.shape == (0,)
    assert result.dtype == np.float64


@pytest.mark.parametrize(
    ("answer", "value"),
    [
        (_success("vector", [_series(value=[1798034562.093, "42.5"])]), 42.5),
        (_success("scalar", [1798034562.123, "3"]), 3.0),
    ],
    ids=["vector", "scalar"],
)
def test_instant_query_returns_one_value(answer: object, value: float) -> None:
    """A vector with one series and a scalar both hold one value."""
    with _prometheus(answer) as server:
        assert PrometheusAdapter(server.url).fetch_instant("up") == value
    assert server.asked == [("/api/v1/query", {"query": ["up"]}, "application/json")]


def test_instant_query_without_a_series_is_refused() -> None:
    """There is no value to return."""
    with pytest.raises(ValueError, match="empty result set"):
        _instant(_success("vector", []))


def test_several_series_are_refused() -> None:
    """The adapter does not pick one of several targets."""
    message = "Prometheus returned 2 series; the query must select one"
    with pytest.raises(ValueError, match=f"^{message}$"):
        _instant(_success("vector", [_series(value=[1, "1"]), _series(value=[1, "0"])]))
    with pytest.raises(ValueError, match=f"^{message}$"):
        _range(_success("matrix", [_series(values=[[1, "1"]]), _series(values=[])]))


@pytest.mark.parametrize("fetch", [_range, _instant])
@pytest.mark.parametrize(
    ("status", "error"),
    [
        (400, ValueError("Prometheus refused the query")),
        (422, ValueError("Prometheus refused the query")),
        (200, ValueError("Prometheus returned status=error")),
        (401, ConnectionError("Prometheus query failed")),
        (503, ConnectionError("Prometheus query failed")),
    ],
)
def test_refused_query_differs_from_a_server_that_fails(
    fetch: Callable[[object, int], object], status: int, error: Exception
) -> None:
    """Neither message carries the text of the server or the address."""
    with pytest.raises(type(error)) as raised:
        fetch(REFUSED, status)
    assert str(raised.value) == str(error)
    assert raised.value.__cause__ is None


def test_unreachable_server_is_a_connection_error() -> None:
    """The message names neither the endpoint nor the query."""
    with _prometheus({}) as server:
        adapter = PrometheusAdapter(f"{server.url}/private")
    with pytest.raises(ConnectionError, match="^Prometheus query failed$") as raised:
        adapter.fetch_metric("tenant_secret", 0, 10, 1)
    assert raised.value.__cause__ is None
    with pytest.raises(ConnectionError, match="^Prometheus query failed$"):
        adapter.fetch_instant("tenant_secret")


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ((1, 0, 10, 1), "query must be a non-empty string"),
        (("  ", 0, 10, 1), "query must be a non-empty string"),
        (("up", object(), 10, 1), "start must be finite"),
        (("up", 0, True, 1), "end must be finite"),
        (("up", 0, float("inf"), 1), "end must be finite"),
        (("up", 0, 10, "soon"), "step must be finite"),
        (("up", 10, 0, 1), "end must be >= start"),
        (("up", 0, 10, 0), "step must be positive"),
    ],
)
def test_unusable_arguments_are_refused_before_sending(
    arguments: tuple[object, ...], message: str
) -> None:
    """The server never sees such a query."""
    with _prometheus({}) as server:
        adapter = PrometheusAdapter(server.url)
        with pytest.raises(ValueError, match=message):
            _call(adapter.fetch_metric, *arguments)
        with pytest.raises(ValueError, match="query must be a non-empty string"):
            adapter.fetch_instant("")
    assert server.asked == []


@pytest.mark.parametrize("fetch", [_range, _instant])
@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (b"not json", "malformed JSON"),
        (b'{"status":"success","data":{"result":[NaN]}}', "finite JSON numbers"),
        (b'{"status":"error","status":"success"}', "unique object keys"),
        ([], "response must be a JSON object"),
        ({"status": "success"}, "data must be an object"),
        ({"status": "success", "data": []}, "data must be an object"),
        (_success("vector", {}), "result must be a list"),
        (_success("vector", [[]]), "series must be an object"),
    ],
)
def test_malformed_answers_are_refused(
    fetch: Callable[[object], object], answer: object, message: str
) -> None:
    """Both queries read the envelope of an answer in the same way."""
    with pytest.raises(ValueError, match=message):
        fetch(answer)


@pytest.mark.parametrize(
    ("sample", "message"),
    [
        (["bad"], "sample pairs"),
        ("12", "sample pairs"),
        ([True, "0.5"], "sample timestamp must be finite"),
        (["noon", "0.5"], "sample timestamp must be finite"),
        ([-1, "0.5"], "sample timestamp must be non-negative"),
        ([1, "NaN"], "sample value must be finite"),
        ([1, "+Inf"], "sample value must be finite"),
        ([1, None], "sample value must be finite"),
    ],
)
def test_malformed_samples_are_refused(sample: object, message: str) -> None:
    """No unusable sample becomes a value, whatever the query was."""
    with pytest.raises(ValueError, match=message):
        _range(_success("matrix", [_series(values=[[0, "1"], sample])]))
    with pytest.raises(ValueError, match=message):
        _instant(_success("vector", [_series(value=sample)]))


def test_series_without_values_is_refused() -> None:
    """A range answer needs a list of samples, an instant answer one sample."""
    with pytest.raises(ValueError, match="values must be a list"):
        _range(_success("matrix", [_series()]))
    with pytest.raises(ValueError, match="sample pairs"):
        _instant(_success("vector", [_series()]))
    with pytest.raises(ValueError, match="sample value must be finite"):
        _instant(_success("scalar", [1, "NaN"]))


def test_public_array_contracts_are_parameterised() -> None:
    """The return type names the element type of the array."""
    hint = get_type_hints(PrometheusAdapter.fetch_metric)["return"]
    assert_precise_ndarray_hint(hint)
    assert "float64" in str(hint)
