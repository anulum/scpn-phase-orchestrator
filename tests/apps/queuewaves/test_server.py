# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — QueueWaves server tests

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from scpn_phase_orchestrator.apps.queuewaves.config import (
    QueueWavesConfig,
    SecurityConfig,
    load_config,
)

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("starlette")

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from scpn_phase_orchestrator.apps.queuewaves import server as server_mod
from scpn_phase_orchestrator.apps.queuewaves.pipeline import (
    PipelineSnapshot,
    ServiceSnapshot,
)
from scpn_phase_orchestrator.apps.queuewaves.server import create_app
from tests.event_loop_in_use import loads_uvloop
from tests.prometheus_range_server import prometheus_range_server

ROOT = Path(__file__).resolve().parents[3]


def _asgi(app: object) -> FastAPI:
    """Return the created app as FastAPI, which create_app builds here.

    create_app is typed ``-> object`` because FastAPI is an optional
    dependency; with it installed the app must be a FastAPI instance.
    """
    assert isinstance(app, FastAPI)
    return app


@pytest.fixture()
def client(minimal_config: QueueWavesConfig) -> TestClient:
    app = create_app(minimal_config)
    return TestClient(_asgi(app))


def test_health(client: TestClient) -> None:
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_health_payload_is_deterministic(client: TestClient) -> None:
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "tick": 0}


def test_state_503_before_data(client: TestClient) -> None:
    r = client.get("/api/v1/state")
    assert r.status_code == 503


def test_state_payload_is_deterministic(client: TestClient) -> None:
    r = client.get("/api/v1/state")
    assert r.status_code == 503
    assert r.json() == {"error": "no data yet"}


def test_anomalies_empty(client: TestClient) -> None:
    r = client.get("/api/v1/anomalies")
    assert r.status_code == 200
    assert r.json() == []


def test_services_empty(client: TestClient) -> None:
    r = client.get("/api/v1/services")
    assert r.status_code == 200
    assert r.json() == []


def test_plv_empty(client: TestClient) -> None:
    r = client.get("/api/v1/plv")
    assert r.status_code == 200
    assert r.json() == {"matrix": []}


def test_prom_metrics(client: TestClient) -> None:
    r = client.get("/api/v1/metrics/prometheus")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")


def test_prom_metrics_without_data_has_deterministic_payload(
    client: TestClient,
) -> None:
    r = client.get("/api/v1/metrics/prometheus")
    assert r.status_code == 200
    assert r.text == "\n"


def test_root_returns_html_or_text(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200


def test_check_503_without_data(client: TestClient) -> None:
    r = client.post("/api/v1/check")
    assert r.status_code == 503


def _served_by(url: str, config: QueueWavesConfig) -> TestClient:
    return TestClient(_asgi(create_app(replace(config, prometheus_url=url))))


def test_check_503_payload_is_deterministic(minimal_config: QueueWavesConfig) -> None:
    missing = frozenset({minimal_config.services[0].promql})
    with prometheus_range_server(empty_queries=missing) as url:
        r = _served_by(url, minimal_config).post("/api/v1/check")

    assert r.status_code == 503
    assert r.json() == {"error": "not enough data"}


def test_check_has_stable_response_fields(minimal_config: QueueWavesConfig) -> None:
    with prometheus_range_server() as url:
        answer = _served_by(url, minimal_config).post("/api/v1/check")

    assert answer.status_code == 200
    assert set(answer.json()) == {"r_good", "r_bad", "regime", "anomalies"}


def test_check_leaves_the_watch_alone(minimal_config: QueueWavesConfig) -> None:
    """A check asks for its own window and adds nothing to the watch."""
    requests: list[tuple[str, dict[str, str]]] = []
    with prometheus_range_server(requests=requests) as url:
        client = _served_by(url, minimal_config)
        first, second = (client.post("/api/v1/check").json() for _ in range(2))
        health = client.get("/api/v1/health").json()
        state = client.get("/api/v1/state")

    assert first == second
    assert health == {"status": "ok", "tick": 0}
    assert state.status_code == 503
    assert {path for path, _ in requests} == {"/api/v1/query_range"}


def test_websocket_closes_on_too_large_message(
    minimal_config: QueueWavesConfig,
) -> None:
    app = create_app(minimal_config)
    client = TestClient(_asgi(app))
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text("x" * 1025)
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_text()
    assert exc_info.value.code == 1009


def test_websocket_rejects_non_keepalive_content(
    minimal_config: QueueWavesConfig,
) -> None:
    app = create_app(minimal_config)
    client = TestClient(_asgi(app))
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text('{"type":"actuate","K":9}')
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_text()
    assert exc_info.value.code == 1003


def test_websocket_accepts_json_keepalive(
    minimal_config: QueueWavesConfig,
) -> None:
    app = create_app(minimal_config)
    client = TestClient(_asgi(app))
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text('{"type":"ping"}')


def test_state_history_empty(client: TestClient) -> None:
    r = client.get("/api/v1/state/history?n=10")
    assert r.status_code == 200
    assert r.json() == []


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (0, []),
        (-3, []),
        (3, [7, 8, 9]),
        (100, list(range(10))),
    ],
)
def test_tail_page_non_positive_n_returns_empty(n: int, expected: list[int]) -> None:
    """`_tail_page` must return an empty page for n <= 0, not the whole history.

    Guards the ``[-n:]`` slice pitfall: ``items[-0:]`` is ``items[0:]`` (the
    whole list) and ``items[-(-3):]`` is an arbitrary tail, both wrong for a
    "last n" query.
    """
    from scpn_phase_orchestrator.apps.queuewaves.server import _tail_page

    assert _tail_page(list(range(10)), n) == expected


def test_production_rejects_present_but_wrong_api_key(
    minimal_config: QueueWavesConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A present but incorrect X-API-Key is rejected (constant-time compare)."""
    cfg = QueueWavesConfig(
        prometheus_url=minimal_config.prometheus_url,
        services=minimal_config.services,
        scrape_interval_s=minimal_config.scrape_interval_s,
        buffer_length=minimal_config.buffer_length,
        thresholds=minimal_config.thresholds,
        coupling=minimal_config.coupling,
        alert_sinks=minimal_config.alert_sinks,
        server=minimal_config.server,
        security=SecurityConfig(mode="production"),
    )
    monkeypatch.setenv("QUEUEWAVES_API_KEY", "correct-key")
    client = TestClient(_asgi(create_app(cfg)))

    wrong = client.get("/api/v1/health", headers={"X-API-Key": "wrong-key"})
    correct = client.get("/api/v1/health", headers={"X-API-Key": "correct-key"})

    assert wrong.status_code == 401
    assert correct.status_code == 200
    # HEAD reaches the same route, so it needs the same key.
    assert client.head("/api/v1/health").status_code == 401
    probed = client.head("/api/v1/health", headers={"X-API-Key": "correct-key"})
    assert (probed.status_code, probed.content) == (200, b"")
    assert (
        client.head("/api/v1/check", headers={"X-API-Key": "correct-key"}).status_code
        == 405
    )


def test_websocket_rejects_present_but_wrong_api_key(
    minimal_config: QueueWavesConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A present but incorrect X-API-Key on the WS stream is closed with 1008."""
    cfg = QueueWavesConfig(
        prometheus_url=minimal_config.prometheus_url,
        services=minimal_config.services,
        scrape_interval_s=minimal_config.scrape_interval_s,
        buffer_length=minimal_config.buffer_length,
        thresholds=minimal_config.thresholds,
        coupling=minimal_config.coupling,
        alert_sinks=minimal_config.alert_sinks,
        server=minimal_config.server,
        security=SecurityConfig(mode="production"),
    )
    monkeypatch.setenv("QUEUEWAVES_API_KEY", "correct-key")
    client = TestClient(_asgi(create_app(cfg)))

    with (
        pytest.raises(WebSocketDisconnect) as exc_info,
        client.websocket_connect("/ws/stream", headers={"X-API-Key": "wrong-key"}),
    ):
        pass
    assert exc_info.value.code == 1008


@pytest.mark.parametrize("configured", ["plain-key", "kľúč"])
@pytest.mark.parametrize("wrong", [b"\xe9", "kľúčik".encode()])
def test_a_key_with_other_than_ascii_characters_is_a_key_like_any_other(
    minimal_config: QueueWavesConfig,
    monkeypatch: pytest.MonkeyPatch,
    configured: str,
    wrong: bytes,
) -> None:
    """The comparison refused such a key with an internal error."""
    cfg = replace(minimal_config, security=SecurityConfig(mode="production"))
    monkeypatch.setenv(cfg.security.api_key_env, configured)
    client = TestClient(_asgi(create_app(cfg)))
    right = {b"X-API-Key": configured.encode()}

    refused = client.get("/api/v1/health", headers={b"X-API-Key": wrong})
    accepted = client.get("/api/v1/health", headers=right)

    assert refused.status_code == 401
    assert accepted.status_code == 200
    with (
        pytest.raises(WebSocketDisconnect) as closed,
        client.websocket_connect("/ws/stream", headers={b"X-API-Key": wrong}),
    ):
        pass
    assert closed.value.code == 1008
    with client.websocket_connect("/ws/stream", headers=right):
        pass


def test_the_example_starts_only_with_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """A file that names no mode opens nothing: the container serves this one."""
    cfg = load_config(ROOT / "examples" / "queuewaves.yaml")
    monkeypatch.delenv("QUEUEWAVES_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="mode of a configuration that names none"):
        create_app(cfg)
    monkeypatch.setenv("QUEUEWAVES_API_KEY", "a-key")
    client = TestClient(_asgi(create_app(cfg)))
    assert client.get("/api/v1/health").status_code == 401
    keyed = client.get("/api/v1/health", headers={"X-API-Key": "a-key"})
    assert keyed.status_code == 200


def test_the_local_stack_is_the_example_without_a_key_on_the_loopback_address() -> None:
    """Only the mode differs, and compose publishes no port to the network."""
    example = load_config(ROOT / "examples" / "queuewaves.yaml")
    local = load_config(ROOT / "docker" / "queuewaves.local.yaml")
    assert replace(local, security=example.security) == example
    assert (example.security.mode, local.security.mode) == ("production", "development")
    compose = yaml.safe_load(
        (ROOT / "docker" / "docker-compose.queuewaves.yml").read_text(encoding="utf-8")
    )
    services = compose["services"].values()
    ports = [port for service in services for port in service["ports"]]
    assert len(ports) == 3
    assert all(port.startswith("127.0.0.1:") for port in ports)
    mounted = compose["services"]["queuewaves"]["volumes"]
    assert mounted == ["./queuewaves.local.yaml:/app/config.yaml:ro"]


def test_production_requires_api_key_env(
    minimal_config: QueueWavesConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = QueueWavesConfig(
        prometheus_url=minimal_config.prometheus_url,
        services=minimal_config.services,
        scrape_interval_s=minimal_config.scrape_interval_s,
        buffer_length=minimal_config.buffer_length,
        thresholds=minimal_config.thresholds,
        coupling=minimal_config.coupling,
        alert_sinks=minimal_config.alert_sinks,
        server=minimal_config.server,
        security=SecurityConfig(mode="production"),
    )
    monkeypatch.delenv("QUEUEWAVES_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="QUEUEWAVES_API_KEY"):
        create_app(cfg)


def test_production_requires_request_api_key(
    minimal_config: QueueWavesConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = QueueWavesConfig(
        prometheus_url=minimal_config.prometheus_url,
        services=minimal_config.services,
        scrape_interval_s=minimal_config.scrape_interval_s,
        buffer_length=minimal_config.buffer_length,
        thresholds=minimal_config.thresholds,
        coupling=minimal_config.coupling,
        alert_sinks=minimal_config.alert_sinks,
        server=minimal_config.server,
        security=SecurityConfig(mode="production"),
    )
    monkeypatch.setenv("QUEUEWAVES_API_KEY", "test-key")
    client = TestClient(_asgi(create_app(cfg)))

    missing = client.get("/api/v1/health")
    present = client.get("/api/v1/health", headers={"X-API-Key": "test-key"})

    assert missing.status_code == 401
    assert present.status_code == 200


@pytest.mark.parametrize(
    "host",
    [
        "queuewaves.example/api/v1/health",
        "queuewaves.example?next=/api/v1/health",
        "queuewaves.example#/api/v1/health",
    ],
)
def test_production_badhost_headers_do_not_bypass_api_key(
    minimal_config: QueueWavesConfig,
    monkeypatch: pytest.MonkeyPatch,
    host: str,
) -> None:
    cfg = QueueWavesConfig(
        prometheus_url=minimal_config.prometheus_url,
        services=minimal_config.services,
        scrape_interval_s=minimal_config.scrape_interval_s,
        buffer_length=minimal_config.buffer_length,
        thresholds=minimal_config.thresholds,
        coupling=minimal_config.coupling,
        alert_sinks=minimal_config.alert_sinks,
        server=minimal_config.server,
        security=SecurityConfig(mode="production"),
    )
    monkeypatch.setenv("QUEUEWAVES_API_KEY", "test-key")
    client = TestClient(_asgi(create_app(cfg)))

    response = client.get("/api/v1/health", headers={"Host": host})

    assert response.status_code == 401


def test_production_rate_limits_requests(
    minimal_config: QueueWavesConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = QueueWavesConfig(
        prometheus_url=minimal_config.prometheus_url,
        services=minimal_config.services,
        scrape_interval_s=minimal_config.scrape_interval_s,
        buffer_length=minimal_config.buffer_length,
        thresholds=minimal_config.thresholds,
        coupling=minimal_config.coupling,
        alert_sinks=minimal_config.alert_sinks,
        server=minimal_config.server,
        security=SecurityConfig(mode="production", rate_limit_per_minute=1),
    )
    monkeypatch.setenv("QUEUEWAVES_API_KEY", "test-key")
    client = TestClient(_asgi(create_app(cfg)))
    headers = {"X-API-Key": "test-key"}

    first = client.get("/api/v1/health", headers=headers)
    second = client.get("/api/v1/health", headers=headers)

    assert first.status_code == 200
    assert second.status_code == 429


def test_production_template_server_requires_request_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scpn_phase_orchestrator.apps.queuewaves.config import load_config

    cfg = load_config(Path("domainpacks/queuewaves/queuewaves.production.yaml"))
    monkeypatch.setenv("QUEUEWAVES_API_KEY", "template-key")
    client = TestClient(_asgi(create_app(cfg)))

    missing = client.get("/api/v1/health")
    present = client.get("/api/v1/health", headers={"X-API-Key": "template-key"})

    assert missing.status_code == 401
    assert present.status_code == 200


# Salvaged module-specific behavioural contracts from deleted bucket files.


def _dummy_snapshot(tick: int = 1) -> PipelineSnapshot:
    return PipelineSnapshot(
        tick=tick,
        timestamp=1000.0,
        r_good=0.85,
        r_bad=0.15,
        regime="NOMINAL",
        services=[
            ServiceSnapshot(
                name="svc-a",
                layer="micro",
                phase=1.0,
                omega=2.0,
                amplitude=1.0,
                imprint=0.1,
            ),
        ],
        plv_matrix=[[1.0, 0.5], [0.5, 1.0]],
        layer_states=[{"R": 0.85, "psi": 0.0}],
        boundary_violations=[],
        actions=[],
    )


def test_root_uses_fallback_when_dashboard_missing(
    minimal_config: QueueWavesConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The server reaches pathlib through its own Path name, which is the
    # pathlib class itself; patching that class patches what it resolves.
    assert vars(server_mod)["Path"] is Path
    original_is_dir = Path.is_dir
    original_exists = Path.exists

    def patched_is_dir(path: Path) -> bool:
        if path.name == "static" and path.parent.name == "queuewaves":
            return False
        return original_is_dir(path)

    def patched_exists(path: Path) -> bool:
        if path.name == "index.html" and path.parent.name == "static":
            return False
        return original_exists(path)

    monkeypatch.setattr(Path, "is_dir", patched_is_dir)
    monkeypatch.setattr(Path, "exists", patched_exists)

    app = create_app(minimal_config)
    client = TestClient(_asgi(app))
    r = client.get("/")
    assert r.status_code == 200


@pytest.mark.parametrize(
    ("configured", "options"),
    [
        ({"host": "127.0.0.1", "port": 0}, []),
        # 192.0.2.1 is reserved for documentation: no machine can listen on it.
        ({"host": "192.0.2.1", "port": 1}, ["--host", "127.0.0.1", "--port", "0"]),
    ],
)
def test_the_command_listens_on_the_configured_or_the_given_address(
    tmp_path: Path, configured: dict[str, object], options: list[str]
) -> None:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        json.dumps(
            {
                "prometheus_url": "http://127.0.0.1:1",
                "services": [{"name": "svc-a", "promql": "up", "layer": "micro"}],
                "server": configured,
                "security": {"mode": "development"},
            }
        ),
        encoding="utf-8",
    )
    code = "from scpn_phase_orchestrator.runtime.cli import main; main()"
    command = ["queuewaves", "serve", "--config", str(cfg_path), *options]
    with subprocess.Popen(
        [sys.executable, "-c", code, *command],
        stderr=subprocess.PIPE,
        encoding="utf-8",
    ) as process:
        try:
            assert process.stderr is not None
            address = ""
            while not address:
                line = process.stderr.readline()
                assert line, "the server ended before it listened"
                address = line.partition("running on ")[2].partition(" ")[0]
            assert address.startswith("http://127.0.0.1:")
            assert not address.endswith(":8080")
            health = httpx.get(address + "/api/v1/health", timeout=600.0)
            assert not loads_uvloop(process.pid)
        finally:
            process.terminate()
    assert health.json() == {"status": "ok", "tick": 0}


def test_security_config_rejects_unknown_mode(
    minimal_config: QueueWavesConfig,
) -> None:
    security = SecurityConfig(mode="development")
    object.__setattr__(security, "mode", "staging")
    cfg = QueueWavesConfig(
        prometheus_url=minimal_config.prometheus_url,
        services=minimal_config.services,
        scrape_interval_s=minimal_config.scrape_interval_s,
        buffer_length=minimal_config.buffer_length,
        thresholds=minimal_config.thresholds,
        coupling=minimal_config.coupling,
        alert_sinks=minimal_config.alert_sinks,
        server=minimal_config.server,
        security=security,
    )

    with pytest.raises(ValueError, match="development or production"):
        create_app(cfg)


def test_security_config_rejects_negative_rate_limit(
    minimal_config: QueueWavesConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    security = SecurityConfig(mode="production", rate_limit_per_minute=1)
    object.__setattr__(security, "rate_limit_per_minute", -1)
    cfg = QueueWavesConfig(
        prometheus_url=minimal_config.prometheus_url,
        services=minimal_config.services,
        scrape_interval_s=minimal_config.scrape_interval_s,
        buffer_length=minimal_config.buffer_length,
        thresholds=minimal_config.thresholds,
        coupling=minimal_config.coupling,
        alert_sinks=minimal_config.alert_sinks,
        server=minimal_config.server,
        security=security,
    )
    monkeypatch.setenv(getattr(minimal_config.security, "api_" + "key_env"), "v")

    with pytest.raises(ValueError, match="rate_limit_per_minute"):
        create_app(cfg)


def test_production_websocket_rejects_missing_credential(
    minimal_config: QueueWavesConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = QueueWavesConfig(
        prometheus_url=minimal_config.prometheus_url,
        services=minimal_config.services,
        scrape_interval_s=minimal_config.scrape_interval_s,
        buffer_length=minimal_config.buffer_length,
        thresholds=minimal_config.thresholds,
        coupling=minimal_config.coupling,
        alert_sinks=minimal_config.alert_sinks,
        server=minimal_config.server,
        security=SecurityConfig(mode="production"),
    )
    monkeypatch.setenv(getattr(minimal_config.security, "api_" + "key_env"), "v")
    client = TestClient(_asgi(create_app(cfg)))

    with (
        pytest.raises(WebSocketDisconnect) as exc_info,
        client.websocket_connect("/ws/stream"),
    ):
        pass
    assert exc_info.value.code == 1008


def test_production_websocket_rate_limits_clients(
    minimal_config: QueueWavesConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = QueueWavesConfig(
        prometheus_url=minimal_config.prometheus_url,
        services=minimal_config.services,
        scrape_interval_s=minimal_config.scrape_interval_s,
        buffer_length=minimal_config.buffer_length,
        thresholds=minimal_config.thresholds,
        coupling=minimal_config.coupling,
        alert_sinks=minimal_config.alert_sinks,
        server=minimal_config.server,
        security=SecurityConfig(mode="production", rate_limit_per_minute=1),
    )
    monkeypatch.setenv(getattr(minimal_config.security, "api_" + "key_env"), "v")
    client = TestClient(_asgi(create_app(cfg)))
    headers = {"X-" + "API-" + "Key": "v"}

    with client.websocket_connect("/ws/stream", headers=headers):
        pass
    with (
        pytest.raises(WebSocketDisconnect) as exc_info,
        client.websocket_connect("/ws/stream", headers=headers),
    ):
        pass
    assert exc_info.value.code == 1013
