# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Tests for cut-off HTTP answers

"""Every HTTP client reports an answer that breaks off or has no end."""

from __future__ import annotations

import socket
import ssl
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from click.testing import CliRunner
from cryptography import x509

from scpn_phase_orchestrator._http import MAX_ANSWER_BYTES
from scpn_phase_orchestrator.adapters.prometheus import PrometheusAdapter
from scpn_phase_orchestrator.adapters.remanentia_bridge import RemanentiaBridge
from scpn_phase_orchestrator.apps.queuewaves.collector import PrometheusCollector
from scpn_phase_orchestrator.runtime.cli import main
from scpn_phase_orchestrator.scaffold.llm import LocalHTTPScaffoldProvider
from tests.local_pki import issue

HOST = "127.0.0.1"
DEADLINE_S = 20.0
BROKEN = {
    "short-body": b'HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n{"status":',
    "short-chunk": b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n40\r\n{",
    "no-status-line": b"garbage\r\n\r\n",
    "nothing": b"",
    "too-large": b"HTTP/1.1 200 OK\r\n\r\n" + b" " * MAX_ANSWER_BYTES + b"{}",
}
broken_answer = pytest.mark.parametrize("answer", BROKEN.values(), ids=BROKEN)


@contextmanager
def _server(
    answer: bytes,
    context: ssl.SSLContext | None = None,
    tunnel: list[bytes] | None = None,
) -> Iterator[int]:
    """Give every client the answer, close the connection and yield the port.

    With ``tunnel`` the server is an HTTPS proxy that answers for the other host
    itself; the list receives the request for the tunnel and the one inside it.
    """
    listener = socket.create_server((HOST, 0))
    listener.settimeout(0.1)
    stopping = threading.Event()

    def _reply(connection: socket.socket) -> None:
        request = connection.recv(65536)
        if tunnel is not None:
            tunnel.append(request)
        connection.sendall(answer)

    def _serve() -> None:
        while not stopping.is_set():
            try:
                connection, _ = listener.accept()
            except TimeoutError:
                continue
            connection.settimeout(DEADLINE_S)
            with connection:
                if context is None:
                    _reply(connection)
                    continue
                if tunnel is not None:
                    tunnel.append(connection.recv(65536))
                    connection.sendall(b"HTTP/1.1 200 Connected\r\n\r\n")
                with context.wrap_socket(connection, server_side=True) as tls:
                    _reply(tls)

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    try:
        yield listener.getsockname()[1]
    finally:
        stopping.set()
        thread.join(DEADLINE_S)
        listener.close()


def _https(
    folder: Path, monkeypatch: pytest.MonkeyPatch, host: str = "localhost"
) -> ssl.SSLContext:
    """Return the context of a local HTTPS server that this process trusts."""
    authority = issue(folder, "authority", [], None)
    issue(folder, "server", [x509.DNSName(host)], authority)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(folder / "server.pem", folder / "server.key")
    monkeypatch.setenv("SSL_CERT_FILE", str(folder / "authority.pem"))
    return context


@broken_answer
def test_prometheus_adapter_raises_a_connection_error(answer: bytes) -> None:
    """Both queries have the error that the documentation names."""
    with _server(answer) as port:
        adapter = PrometheusAdapter(f"http://{HOST}:{port}")
        with pytest.raises(ConnectionError, match="^Prometheus query failed$"):
            adapter.fetch_instant("up")
        with pytest.raises(ConnectionError, match="^Prometheus query failed$"):
            adapter.fetch_metric("up", start=0.0, end=60.0, step=5.0)


@broken_answer
def test_remanentia_bridge_treats_it_like_an_unreachable_server(answer: bytes) -> None:
    """The bridge goes on with what it knew before."""
    with _server(answer) as port:
        bridge = RemanentiaBridge(f"http://{HOST}:{port}")
        assert bridge.health_check() is False
        assert bridge.trigger_consolidation() is False
        assert bridge.get_entity_count() == 0


@broken_answer
async def test_collector_misses_one_sample(
    answer: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    """Both queries of the collector log it, and the collector goes on."""
    with _server(answer) as port:
        collector = PrometheusCollector(f"http://{HOST}:{port}", {"a": "up"}, 8)
        try:
            assert len((await collector.scrape())["a"]) == 0
            assert len((await collector.backfill(end=5, samples=5, step_s=1))["a"]) == 0
        finally:
            await collector.close()
    assert "scrape failed for a" in caplog.text
    assert "range query failed for a" in caplog.text


@broken_answer
def test_scaffold_provider_raises_a_runtime_error(answer: bytes) -> None:
    """A model server that breaks off is a failed request."""
    with _server(answer) as port:
        provider = LocalHTTPScaffoldProvider(f"http://{HOST}:{port}/v1", "model")
        with pytest.raises(RuntimeError, match="^LLM scaffold provider request failed"):
            provider.complete("a pendulum")


@pytest.mark.parametrize(
    "answer", [body for name, body in BROKEN.items() if name != "too-large"]
)
def test_demo_command_ends_with_a_message(
    answer: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command shows one line and no traceback."""
    with _server(answer, _https(tmp_path, monkeypatch)) as port:
        result = CliRunner().invoke(
            main, ["demo", "--dataset", f"https://localhost:{port}/heartbeat.csv"]
        )
    assert result.exit_code == 1
    assert result.output == (
        "Error: demo dataset download failed: no complete answer from the server\n"
    )


def test_demo_command_does_not_use_the_first_part_of_a_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rows that arrived before the connection broke are not the dataset."""
    rows = "time,rr_ms\n" + "".join(f"{n / 10},{800 + n % 7}\n" for n in range(32))
    context = _https(tmp_path, monkeypatch)
    for announced, exit_code in ((len(rows), 0), (len(rows) + 1, 1)):
        answer = f"HTTP/1.1 200 OK\r\nContent-Length: {announced}\r\n\r\n{rows}"
        with _server(answer.encode(), context) as port:
            url = f"https://localhost:{port}/heartbeat.csv"
            result = CliRunner().invoke(main, ["demo", "--dataset", url])
        assert result.exit_code == exit_code, result.output


def test_demo_command_downloads_the_heartbeat_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The request for PhysioNet ends at a proxy on this machine."""
    rows = "Time,msgid,rr_ms,hr_bpm\n" + "".join(
        f"01:22:{n:02d}.835205Z,{237 + n},{800 + n % 7},{75 - n % 3}\n"
        for n in range(32)
    )
    answer = f"HTTP/1.1 200 OK\r\nContent-Length: {len(rows)}\r\n\r\n{rows}"
    requests: list[bytes] = []
    for name in ("no_proxy", "NO_PROXY", "HTTPS_PROXY"):
        monkeypatch.delenv(name, raising=False)
    context = _https(tmp_path, monkeypatch, "physionet.org")
    with _server(answer.encode(), context, requests) as port:
        monkeypatch.setenv("https_proxy", f"http://{HOST}:{port}")
        command = ["demo", "--dataset", "heartbeat.csv", "--target", "coherence"]
        result = CliRunner().invoke(main, [*command, "--steps", "4"])

    assert result.exit_code == 0, result.output
    assert "SPO Real-Data Demo" in result.output
    assert "PhysioNet" in result.output
    assert "Proposal mode: review_only" in result.output
    assert "Replay status: proposal_only" in result.output
    assert "name: heartbeat_coherence_demo" in result.output
    connect, get = requests
    assert connect.startswith(b"CONNECT physionet.org:443 HTTP/1.")
    assert get.startswith(b"GET /files/respiratory-heartrate-dataset/")
    assert b"\r\nUser-Agent: scpn-phase-orchestrator-demo/1\r\n" in get


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (b"HTTP/1.1 503 Busy\r\nContent-Length: 0\r\n\r\n", "failed with HTTP 503"),
        (b"HTTP/1.1 302 Found\r\nLocation: /b\r\n\r\n", "failed with HTTP 302"),
        (b"HTTP/1.1 200 OK\r\n\r\n" + b"0" * 512_001, "demo dataset is too large"),
    ],
    ids=["error", "redirect", "too-large"],
)
def test_demo_command_refuses_other_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: bytes, message: str
) -> None:
    """Errors, redirects and more than 512000 bytes are no dataset."""
    with _server(answer, _https(tmp_path, monkeypatch)) as port:
        url = f"https://localhost:{port}/heartbeat.csv"
        result = CliRunner().invoke(main, ["demo", "--dataset", url])
    assert result.exit_code == 1
    assert message in result.output


def test_demo_command_refuses_plain_http() -> None:
    """Without TLS nothing is requested."""
    with _server(b"HTTP/1.1 200 OK\r\n\r\n") as port:
        url = f"http://{HOST}:{port}/heartbeat.csv"
        result = CliRunner().invoke(main, ["demo", "--dataset", url])
    assert result.exit_code == 1
    assert "dataset URL must be an absolute HTTPS URL" in result.output


def test_demo_command_names_a_server_that_is_not_there() -> None:
    """A refused connection has the same message."""
    with _server(b"") as port:
        pass
    result = CliRunner().invoke(
        main, ["demo", "--dataset", f"https://{HOST}:{port}/heartbeat.csv"]
    )
    assert result.exit_code == 1
    assert "no complete answer from the server" in result.output
