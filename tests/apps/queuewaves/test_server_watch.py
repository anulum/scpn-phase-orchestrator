# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — QueueWaves server watch tests

"""The server's watch over a Prometheus that answers on a loopback socket."""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from scpn_phase_orchestrator.apps.queuewaves.config import (
    AlertSink,
    QueueWavesConfig,
    SecurityConfig,
    ServiceDef,
    ThresholdConfig,
)
from tests.prometheus_range_server import prometheus_range_server

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

import httpx
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient
from websockets.sync.client import connect

from scpn_phase_orchestrator.apps.queuewaves.server import create_app

_ALWAYS = ThresholdConfig(r_bad_warn=0.0, r_bad_critical=0.0, cooldown_seconds=0.0)
_STORM = ("svc-a", "svc-b", "svc-c", "svc-d", "total")
_NEVER = ThresholdConfig(
    r_bad_warn=99.0, r_bad_critical=99.0, plv_cascade=99.0, imprint_chronic=99.0
)


def _app(
    url: str,
    thresholds: ThresholdConfig = _NEVER,
    names: tuple[str, ...] = ("svc-a", "svc-b"),
    sinks: tuple[str, ...] = (),
) -> FastAPI:
    """Serve micro services and, as the last one, a macro service."""
    layers = ["micro"] * (len(names) - 1) + ["macro"]
    app = create_app(
        QueueWavesConfig(
            prometheus_url=url,
            services=[
                ServiceDef(name=name, promql=f"rate_{chr(97 + k)}", layer=layer)
                for k, (name, layer) in enumerate(zip(names, layers, strict=True))
            ],
            scrape_interval_s=0.01,
            buffer_length=16,
            thresholds=thresholds,
            alert_sinks=[AlertSink(url=sink) for sink in sinks],
            security=SecurityConfig(mode="development"),
        )
    )
    assert isinstance(app, FastAPI)
    return app


def _client(url: str) -> TestClient:
    return TestClient(_app(url))


def _storm(_query: str, turn: int) -> float:
    """Return a value that every query answers alike and that repeats nowhere."""
    return 5.0 + math.sin(0.35 * turn) + math.sin(0.35 * turn * math.sqrt(5.0))


@contextmanager
def _listening(app: FastAPI) -> Iterator[str]:
    """Serve the application on a loopback port and yield its address."""
    config = uvicorn.Config(app, host="127.0.0.1", port=0, loop="asyncio")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        _wait_until(lambda: server.started)
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=600)
        assert not thread.is_alive()


def _instant(value: str) -> dict[str, object]:
    series = [{"metric": {}, "value": [1.0, value]}]
    return {"status": "success", "data": {"resultType": "vector", "result": series}}


def _wait_for_health(
    client: TestClient, accepted: Callable[[int, dict[str, Any]], bool]
) -> tuple[int, dict[str, Any]]:
    """Ask for the health until the answer is accepted, for at most ten minutes."""
    answers: list[tuple[int, dict[str, Any]]] = []

    def ask() -> bool:
        answer = client.get("/api/v1/health")
        answers.append((answer.status_code, answer.json()))
        return accepted(*answers[-1])

    _wait_until(ask)
    return answers[-1]


def _wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 600.0
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_watch_goes_on_when_a_query_yields_no_number() -> None:
    responses: dict[str, dict[str, object]] = {}
    with prometheus_range_server(responses=responses) as url, _client(url) as client:
        _, before = _wait_for_health(client, lambda _, body: body["tick"] >= 1)
        responses["rate_a"] = _instant("NaN")
        status, after = _wait_for_health(
            client,
            lambda status, body: status != 200 or body["tick"] >= before["tick"] + 5,
        )
    assert status == 200
    assert after["status"] == "ok"


def test_health_reports_a_watch_that_an_error_ended(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Samples near the largest float overflow the phase extraction."""
    responses = {"rate_a": _instant("1.7e308")}
    with prometheus_range_server(responses=responses) as url, _client(url) as client:
        _, body = _wait_for_health(client, lambda status, _: status == 503)
        later = client.get("/api/v1/health")
    assert body["status"] == "stopped"
    assert later.json() == body
    assert "the pipeline loop ended" in caplog.text
    assert "signal must have a finite mean" in caplog.text


def test_watch_outlives_an_unreachable_prometheus(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with prometheus_range_server() as url:
        pass  # the server is shut down: its port refuses connections
    with _client(url) as client:
        # Windows refuses a loopback connection only after about two seconds.
        _wait_until(lambda: caplog.text.count("scrape failed for svc-a") >= 2)
        assert client.get("/api/v1/health").json() == {"status": "ok", "tick": 0}
        assert client.get("/api/v1/state").status_code == 503


def test_watch_outlives_a_missing_certificate_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """httpx reads SSL_CERT_FILE when it builds a client, for a scrape and an alert."""
    missing = str(tmp_path / "missing.pem")
    with prometheus_range_server(instant_value=_storm) as url:
        monkeypatch.setenv("SSL_CERT_FILE", missing)
        app = _app(url, _ALWAYS, _STORM, ("http://127.0.0.1:1/alert",))
        with TestClient(app) as client:
            _wait_until(lambda: "scrape cycle failed" in caplog.text)
            assert client.get("/api/v1/health").json() == {"status": "ok", "tick": 0}
            monkeypatch.delenv("SSL_CERT_FILE")
            _, before = _wait_for_health(client, lambda _, body: body["tick"] >= 1)
            assert "alert send failed" not in caplog.text
            monkeypatch.setenv("SSL_CERT_FILE", missing)
            _wait_until(lambda: "alert send failed" in caplog.text)
            _wait_for_health(client, lambda _, body: body["tick"] >= before["tick"] + 5)


def test_endpoints_show_the_latest_snapshot() -> None:
    with prometheus_range_server() as url, _client(url) as client:
        _wait_for_health(client, lambda _, body: body["tick"] >= 3)
        state = client.get("/api/v1/state").json()
        history = client.get("/api/v1/state/history?n=2").json()
        services = client.get("/api/v1/services").json()
        matrix = client.get("/api/v1/plv").json()["matrix"]
        metrics = client.get("/api/v1/metrics/prometheus").text
        anomalies = client.get("/api/v1/anomalies").json()
    assert state["tick"] >= 3
    assert [entry["tick"] for entry in history][0] + 1 == history[1]["tick"]
    assert [entry["name"] for entry in services] == ["svc-a", "svc-b"]
    assert [entry["layer"] for entry in services] == ["micro", "macro"]
    assert len(matrix) == len(state["plv_matrix"])
    assert "queuewaves_r_good " in metrics
    assert 'queuewaves_phase{service="svc-b"} ' in metrics
    assert anomalies == []


def test_stream_sends_every_tick_and_its_anomalies() -> None:
    with (
        prometheus_range_server(instant_value=_storm) as url,
        TestClient(_app(url, _ALWAYS, _STORM)) as client,
        client.websocket_connect("/ws/stream") as stream,
    ):
        messages = [stream.receive_json() for _ in range(6)]
        listed = client.get("/api/v1/anomalies").json()
    ticks = [m["data"]["tick"] for m in messages if m["type"] == "tick"]
    anomalies = [m["data"] for m in messages if m["type"] == "anomaly"]
    assert ticks == list(range(ticks[0], ticks[0] + len(ticks)))
    assert anomalies[0]["type"] == "retry_storm_forming"
    assert anomalies[0]["severity"] == "critical"
    assert listed[0]["type"] == "retry_storm_forming"


def test_watch_ends_its_analysis_when_prometheus_is_gone() -> None:
    """Held values are analysed for a quarter of the buffer and not for ever."""
    responses: dict[str, dict[str, object]] = {}
    with prometheus_range_server(responses=responses) as url, _client(url) as client:
        _wait_for_health(client, lambda _, body: body["tick"] >= 1)
        nothing: dict[str, object] = {"data": {"resultType": "vector", "result": []}}
        responses.update(rate_a=nothing, rate_b=nothing)
        ticks = [-1]

        def has_ended() -> bool:
            ticks.append(client.get("/api/v1/health").json()["tick"])
            time.sleep(0.2)
            return ticks[-1] == ticks[-2]

        _wait_until(has_ended)
        responses.clear()
        _wait_for_health(client, lambda _, body: body["tick"] > ticks[-1])


def test_client_that_stops_reading_does_not_hold_up_the_watch() -> None:
    """Long names make one tick larger than what the sockets buffer of a few."""
    names = ("a" * 400_000, "b" * 400_000)

    with (
        prometheus_range_server(instant_value=_storm) as url,
        _listening(_app(url, names=names)) as host,
        httpx.Client(timeout=600.0) as http,
    ):

        def tick() -> int:
            answer = http.get(f"http://{host}/api/v1/health")
            assert answer.status_code == 200, answer.text
            return int(answer.json()["tick"])

        _wait_until(lambda: tick() >= 1)
        with connect(
            f"ws://{host}/ws/stream", max_size=None, max_queue=1, compression=None
        ) as stream:
            seen = [json.loads(stream.recv())["data"]["tick"]]
            _wait_until(lambda: tick() >= seen[0] + 100)
            while seen[-1] < seen[0] + 100:
                seen.append(json.loads(stream.recv())["data"]["tick"])
        left = tick()
        _wait_until(lambda: tick() >= left + 5)
    assert seen == sorted(set(seen))
    assert len(seen) < seen[-1] - seen[0]
