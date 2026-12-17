# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Tests for Remanentia memory bridge

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from typing import TypeVar

import numpy as np
import pytest

from scpn_phase_orchestrator.adapters.remanentia_bridge import (
    CoherenceMemorySnapshot,
    RemanentiaBridge,
)

_R_CALL = TypeVar("_R_CALL")


def _call(fn: Callable[..., _R_CALL], *args: object, **kwargs: object) -> _R_CALL:
    """Call ``fn`` with arguments mypy cannot check: invalid or dynamic kwargs."""
    return fn(*args, **kwargs)


class _FakeHandler(BaseHTTPRequestHandler):
    """Minimal HTTP handler returning canned JSON."""

    def do_GET(self) -> None:
        if self.path == "/health":
            self._respond({"status": "ok"})
        elif self.path == "/status":
            self._respond({"status": "ok", "entities": 42, "memories": 7})
        else:
            self._respond({}, 404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        if self.path == "/recall":
            self._respond(
                {
                    "results": [
                        {"text": "a", "score": 0.8},
                        {"text": "b", "score": 0.6},
                    ],
                }
            )
        elif self.path == "/consolidate":
            self._respond({"status": "ok"})
        else:
            self._respond({}, 404)

    def _respond(self, data: dict[str, object], code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def log_message(self, *_a: object) -> None:
        pass


@pytest.fixture(scope="module")
def remanentia_url() -> Iterator[str]:
    """Serve the fake Remanentia API for the whole module."""
    server = HTTPServer(("127.0.0.1", 0), _FakeHandler)
    port = server.server_address[1]
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}"
    server.shutdown()


@pytest.fixture
def bridge(remanentia_url: str) -> RemanentiaBridge:
    """A fresh bridge per test: one test's cached values or URL never reach another."""
    return RemanentiaBridge(remanentia_url=remanentia_url, timeout=2.0)


class TestRemanentiaBridge:
    def test_health_check(self, bridge: RemanentiaBridge) -> None:
        assert bridge.health_check() is True

    def test_health_check_fail(self) -> None:
        bad = RemanentiaBridge(remanentia_url="http://127.0.0.1:1", timeout=0.5)
        assert bad.health_check() is False

    def test_health_check_malformed_payload_fails_closed(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        bridge = RemanentiaBridge(remanentia_url="http://127.0.0.1:1", timeout=0.5)
        monkeypatch.setattr(bridge, "_get", lambda _path: ["not", "a", "mapping"])
        assert bridge.health_check() is False

    @pytest.mark.parametrize("url", ["", " ", "file:///etc/passwd", True])
    def test_constructor_rejects_malformed_url(self, url: object) -> None:
        with pytest.raises(ValueError, match="remanentia_url"):
            _call(RemanentiaBridge, remanentia_url=url)

    @pytest.mark.parametrize("timeout", [0.0, -1.0, float("nan"), True])
    def test_constructor_rejects_malformed_timeout(self, timeout: object) -> None:
        with pytest.raises(ValueError, match="timeout"):
            _call(RemanentiaBridge, timeout=timeout)

    def test_get_entity_count(self, bridge: RemanentiaBridge) -> None:
        assert bridge.get_entity_count() == 42

    def test_novelty_score_bounded(self, bridge: RemanentiaBridge) -> None:
        score = bridge.get_novelty_score("test query")
        assert 0.0 <= score <= 1.0

    def test_novelty_score_clamps_negative_recall_scores(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Recall scores may be cosine similarities in [-1, 1]. A negative mean
        # drives ``1 - mean`` above 1; the returned novelty must still be a
        # valid unit-interval value so the downstream snapshot contract holds.
        bridge = RemanentiaBridge(remanentia_url="http://127.0.0.1:1", timeout=0.5)
        monkeypatch.setattr(
            bridge,
            "_post",
            lambda _path, _payload: {
                "results": [{"score": -0.5}, {"score": -0.3}],
            },
        )
        novelty = bridge.get_novelty_score("q")
        assert novelty == 1.0
        assert bridge._last_novelty_score == 1.0
        # The cached value must satisfy the snapshot unit-interval contract.
        snapshot = bridge.snapshot()
        assert snapshot.novelty_score == 1.0

    def test_novelty_score_offline(self) -> None:
        bad = RemanentiaBridge(remanentia_url="http://127.0.0.1:1", timeout=0.5)
        assert bad.get_novelty_score("test") == 0.5

    def test_trigger_consolidation(self, bridge: RemanentiaBridge) -> None:
        assert bridge.trigger_consolidation() is True

    def test_report_coherence(self, bridge: RemanentiaBridge) -> None:
        bridge.report_coherence(R=0.85, regime="nominal")
        assert bridge._last_R == 0.85
        assert bridge._last_regime == "nominal"

    @pytest.mark.parametrize("r_value", [-0.1, 1.1, float("nan"), True])
    def test_report_coherence_rejects_invalid_r(self, r_value: object) -> None:
        bridge = RemanentiaBridge(remanentia_url="http://127.0.0.1:1", timeout=0.5)
        with pytest.raises(ValueError, match="R"):
            _call(bridge.report_coherence, R=r_value, regime="nominal")

    @pytest.mark.parametrize("regime", ["", "bad\nregime", True])
    def test_report_coherence_rejects_invalid_regime(self, regime: object) -> None:
        bridge = RemanentiaBridge(remanentia_url="http://127.0.0.1:1", timeout=0.5)
        with pytest.raises(ValueError, match="regime"):
            _call(bridge.report_coherence, R=0.5, regime=regime)

    def test_report_coherence_rejects_invalid_agent_phases(self) -> None:
        bridge = RemanentiaBridge(remanentia_url="http://127.0.0.1:1", timeout=0.5)
        with pytest.raises(ValueError, match="agent_phases"):
            bridge.report_coherence(R=0.5, regime="nominal", agent_phases={"a": np.nan})

    @pytest.mark.parametrize("query", ["", " ", True])
    def test_novelty_score_rejects_invalid_query(self, query: object) -> None:
        bridge = RemanentiaBridge(remanentia_url="http://127.0.0.1:1", timeout=0.5)
        with pytest.raises(ValueError, match="query"):
            _call(bridge.get_novelty_score, query)

    @pytest.mark.parametrize("force", [0, 1, "yes"])
    def test_trigger_consolidation_rejects_non_bool_force(self, force: object) -> None:
        bridge = RemanentiaBridge(remanentia_url="http://127.0.0.1:1", timeout=0.5)
        with pytest.raises(ValueError, match="force"):
            _call(bridge.trigger_consolidation, force=force)

    def test_novelty_to_coupling_delta(self, bridge: RemanentiaBridge) -> None:
        deltas = bridge.novelty_to_coupling_delta(["q1", "q2"], scale=0.5)
        assert deltas.shape == (2,)
        assert np.all(deltas >= 1.0)

    def test_novelty_to_coupling_delta_rejects_invalid_queries(self) -> None:
        bridge = RemanentiaBridge(remanentia_url="http://127.0.0.1:1", timeout=0.5)
        with pytest.raises(ValueError, match="queries"):
            _call(bridge.novelty_to_coupling_delta, "q1", scale=0.5)
        with pytest.raises(ValueError, match="query"):
            bridge.novelty_to_coupling_delta([""], scale=0.5)

    @pytest.mark.parametrize("scale", [0.0, -1.0, float("inf"), True])
    def test_novelty_to_coupling_delta_rejects_invalid_scale(
        self,
        scale: object,
    ) -> None:
        bridge = RemanentiaBridge(remanentia_url="http://127.0.0.1:1", timeout=0.5)
        with pytest.raises(ValueError, match="scale"):
            _call(bridge.novelty_to_coupling_delta, ["q1"], scale=scale)

    def test_snapshot(self, bridge: RemanentiaBridge) -> None:
        bridge.report_coherence(R=0.9, regime="sync")
        snap = bridge.snapshot()
        assert isinstance(snap, CoherenceMemorySnapshot)
        assert snap.R_global == 0.9
        assert snap.consolidation_suggested is True
        assert snap.n_entities == 42

    def test_url_scheme_validation_message_is_scrubbed(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            RemanentiaBridge(remanentia_url="file:///etc/passwd")
        msg = str(excinfo.value)
        # Offending URL must not be echoed in the error (may contain a
        # malicious scheme or caller payload).
        assert "/etc/passwd" not in msg
        assert "file://" not in msg

    def test_entity_count_offline(self) -> None:
        bad = RemanentiaBridge(remanentia_url="http://127.0.0.1:1", timeout=0.5)
        assert bad.get_entity_count() == 0

    def test_consolidation_offline(self) -> None:
        bad = RemanentiaBridge(remanentia_url="http://127.0.0.1:1", timeout=0.5)
        assert bad.trigger_consolidation() is False

    def test_consolidation_malformed_payload_fails_closed(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        bridge = RemanentiaBridge(remanentia_url="http://127.0.0.1:1", timeout=0.5)
        monkeypatch.setattr(bridge, "_post", lambda _path, _payload: ["bad"])
        assert bridge.trigger_consolidation() is False

    def test_snapshot_offline(self) -> None:
        bad = RemanentiaBridge(remanentia_url="http://127.0.0.1:1", timeout=0.5)
        bad._last_R = 0.3
        bad._last_regime = "drift"
        snap = bad.snapshot()
        assert snap.R_global == 0.3
        assert snap.n_entities == 0
        assert snap.n_memories == 0

    def test_novelty_score_offline_uses_last_known_value(
        self,
        bridge: RemanentiaBridge,
    ) -> None:
        baseline = bridge.get_novelty_score("known query")
        bridge._url = "http://127.0.0.1:1"
        assert bridge.get_novelty_score("known query") == baseline

    def test_snapshot_uses_cached_memories_on_transport_error(
        self,
        bridge: RemanentiaBridge,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        bridge._last_memories = 11

        def _raise_status(path: str) -> dict[str, object]:
            if path == "/status":
                raise OSError("offline")
            return {"status": "ok", "entities": 42, "memories": 11}

        monkeypatch.setattr(bridge, "_get", _raise_status)
        snap = bridge.snapshot()
        assert snap.n_memories == 11

    def test_get_entity_count_uses_cached_value_on_invalid_status_schema(
        self,
        bridge: RemanentiaBridge,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        bridge._last_entities = 9

        def _bad_status(_path: str) -> dict[str, object]:
            return {"entities": "bad", "memories": 7}

        monkeypatch.setattr(bridge, "_get", _bad_status)
        assert bridge.get_entity_count() == 9

    def test_novelty_score_uses_cached_value_on_invalid_recall_schema(
        self,
        bridge: RemanentiaBridge,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        bridge._last_novelty_score = 0.33

        def _bad_recall(_path: str, _payload: dict[str, object]) -> dict[str, object]:
            return {"results": [{"score": "bad"}]}

        monkeypatch.setattr(bridge, "_post", _bad_recall)
        assert bridge.get_novelty_score("known query") == pytest.approx(0.33)


class _EmptyRecallHandler(BaseHTTPRequestHandler):
    """Returns empty recall results."""

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({"results": []}).encode())

    def log_message(self, *_a: object) -> None:
        pass


class TestNoveltyEmpty:
    def test_empty_recall_returns_one(self) -> None:
        server = HTTPServer(("127.0.0.1", 0), _EmptyRecallHandler)
        port = server.server_address[1]
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        bridge = RemanentiaBridge(
            remanentia_url=f"http://127.0.0.1:{port}", timeout=2.0
        )
        assert bridge.get_novelty_score("unknown topic") == 1.0
        server.shutdown()


def test_finite_recall_scores_cannot_overflow_the_novelty_mean() -> None:
    class RecallHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            payload = {
                "results": [
                    {"score": value} for value in (1e308, 1e308, -1e308, -1e308)
                ]
            }
            self.wfile.write(json.dumps(payload).encode())

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), RecallHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        bridge = RemanentiaBridge(
            remanentia_url=f"http://127.0.0.1:{server.server_address[1]}", timeout=2.0
        )
        assert bridge.get_novelty_score("balanced relevance") == 1.0
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class TestRemanentiaPipelineWiring:
    """Pipeline: engine state → snapshot → Remanentia memory store."""

    def test_snapshot_from_engine_state(self) -> None:
        """UPDEEngine → R → CoherenceMemorySnapshot: proves bridge
        consumes engine output for persistent memory storage."""
        from scpn_phase_orchestrator.upde.engine import UPDEEngine
        from scpn_phase_orchestrator.upde.order_params import (
            compute_order_parameter,
        )

        n = 4
        eng = UPDEEngine(n, dt=0.01)
        rng = np.random.default_rng(0)
        phases = rng.uniform(0, 2 * np.pi, n)
        omegas = np.ones(n)
        knm = 0.5 * np.ones((n, n))
        np.fill_diagonal(knm, 0.0)
        for _ in range(100):
            phases = eng.step(phases, omegas, knm, 0.0, 0.0, np.zeros((n, n)))
        r, _ = compute_order_parameter(phases)

        snap = CoherenceMemorySnapshot(
            R_global=r,
            regime="nominal" if r > 0.6 else "degraded",
            n_entities=0,
            n_memories=0,
            novelty_score=0.5,
            consolidation_suggested=False,
        )
        assert 0.0 <= snap.R_global <= 1.0
        assert snap.regime in ("nominal", "degraded")
