# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Gaian mesh bridge tests

from __future__ import annotations

import json
import socket
import time
from collections.abc import Callable, Iterator
from typing import TypeVar

import numpy as np
import pytest

from scpn_phase_orchestrator.adapters.gaian_mesh_bridge import (
    GaianMeshNode,
    PeerState,
)

_R_CALL = TypeVar("_R_CALL")


def _call(fn: Callable[..., _R_CALL], *args: object, **kwargs: object) -> _R_CALL:
    """Call ``fn`` with arguments mypy cannot check: invalid or dynamic kwargs."""
    return fn(*args, **kwargs)


def _unchecked_peer_state(
    node_id: object,
    r_value: object,
    psi: object,
    timestamp: object,
) -> PeerState:
    peer = object.__new__(PeerState)
    # Bypass the typed fields on purpose: these peers carry invalid values.
    for field_name, value in (
        ("node_id", node_id),
        ("R", r_value),
        ("psi", psi),
        ("timestamp", timestamp),
    ):
        setattr(peer, field_name, value)
    return peer


@pytest.fixture()
def node() -> Iterator[GaianMeshNode]:
    """Create a mesh node on a random port, stop after test."""
    import socket

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    n = GaianMeshNode(node_id="test-node", host="127.0.0.1", port=port)
    yield n
    n._running = False
    n._sock.close()


class TestPeerState:
    def test_fields(self) -> None:
        ps = PeerState(node_id="a", R=0.8, psi=1.5, timestamp=100.0)
        assert ps.node_id == "a"
        assert ps.R == 0.8
        assert ps.psi == 1.5

    def test_negative_peer_phase_is_wrapped(self) -> None:
        ps = PeerState(node_id="a", R=0.8, psi=-0.25, timestamp=100.0)
        assert ps.psi == pytest.approx((2 * np.pi) - 0.25)


class TestNodeInit:
    def test_default_values(self, node: GaianMeshNode) -> None:
        assert node.node_id == "test-node"
        assert node.mesh_coupling_strength == 1.0
        assert node.peer_timeout_s == 1.0

    def test_custom_params(self) -> None:
        import socket

        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        n = GaianMeshNode(
            node_id="custom",
            host="127.0.0.1",
            port=port,
            mesh_coupling_strength=2.5,
            peer_timeout_s=3.0,
        )
        assert n.mesh_coupling_strength == 2.5
        assert n.peer_timeout_s == 3.0
        n._sock.close()

    @pytest.mark.parametrize(
        ("field", "kwargs"),
        [
            ("node_id", {"node_id": ""}),
            ("host", {"host": " "}),
            ("port", {"port": 0}),
            ("mesh_coupling_strength", {"mesh_coupling_strength": -0.1}),
            ("heartbeat_interval_s", {"heartbeat_interval_s": 0.0}),
            ("peer_timeout_s", {"peer_timeout_s": float("nan")}),
        ],
    )
    def test_rejects_malformed_constructor_config(
        self,
        field: str,
        kwargs: dict[str, object],
    ) -> None:
        config: dict[str, object] = {"node_id": "valid-node"}
        config.update(kwargs)
        # Config values are deliberately malformed, so bind the class loosely.
        make_node: Callable[..., GaianMeshNode] = GaianMeshNode
        with pytest.raises(ValueError, match=field):
            make_node(**config)

    def test_rejects_malformed_peer_address(self) -> None:
        with pytest.raises(ValueError, match="peer_addresses"):
            GaianMeshNode(
                node_id="valid-node",
                peer_addresses=[("127.0.0.1", 0)],
            )

    @pytest.mark.parametrize(
        ("peer_addresses", "match"),
        [
            (("127.0.0.1", 9000), "must be a list of"),
            ([("127.0.0.1",)], r"must contain \(host, port\) tuples"),
            (["127.0.0.1:9000"], r"must contain \(host, port\) tuples"),
        ],
    )
    def test_rejects_peer_address_containers_of_the_wrong_shape(
        self, peer_addresses: object, match: str
    ) -> None:
        """Peers must be given as a list of (host, port) tuples."""
        make_node: Callable[..., GaianMeshNode] = GaianMeshNode
        with pytest.raises(ValueError, match=match):
            make_node(node_id="valid-node", peer_addresses=peer_addresses)


class TestUpdateLocalState:
    def test_updates(self, node: GaianMeshNode) -> None:
        node.update_local_state(R=0.9, psi=1.23)
        assert node._local_R == 0.9
        assert node._local_psi == 1.23

    def test_negative_local_phase_is_wrapped(self, node: GaianMeshNode) -> None:
        node.update_local_state(R=0.9, psi=-0.5)
        assert node._local_psi == pytest.approx((2 * np.pi) - 0.5)

    @pytest.mark.parametrize(
        ("r_value", "psi"),
        [
            (-0.1, 0.0),
            (1.1, 0.0),
            (np.nan, 0.0),
            (True, 0.0),
            (0.5, np.inf),
            (0.5, True),
        ],
    )
    def test_rejects_invalid_local_state(
        self,
        node: GaianMeshNode,
        r_value: object,
        psi: object,
    ) -> None:
        with pytest.raises(ValueError, match="R|psi"):
            _call(node.update_local_state, R=r_value, psi=psi)


class TestComputeMeshDrive:
    def test_no_peers_returns_zero(self, node: GaianMeshNode) -> None:
        zeta, psi = node.compute_mesh_drive()
        assert zeta == 0.0
        assert psi == 0.0

    def test_single_peer(self, node: GaianMeshNode) -> None:
        node._peers["p1"] = PeerState(
            node_id="p1", R=0.8, psi=0.5, timestamp=time.time()
        )
        zeta, psi = node.compute_mesh_drive()
        assert zeta == pytest.approx(0.8, abs=0.01)
        assert 0.0 <= psi < 2 * np.pi

    def test_two_aligned_peers(self, node: GaianMeshNode) -> None:
        now = time.time()
        node._peers["p1"] = PeerState(node_id="p1", R=1.0, psi=0.0, timestamp=now)
        node._peers["p2"] = PeerState(node_id="p2", R=1.0, psi=0.0, timestamp=now)
        zeta, psi = node.compute_mesh_drive()
        assert zeta == pytest.approx(1.0, abs=0.01)

    def test_opposing_peers_cancel(self, node: GaianMeshNode) -> None:
        now = time.time()
        node._peers["p1"] = PeerState(node_id="p1", R=1.0, psi=0.0, timestamp=now)
        node._peers["p2"] = PeerState(node_id="p2", R=1.0, psi=np.pi, timestamp=now)
        zeta, _ = node.compute_mesh_drive()
        assert zeta < 0.1  # nearly cancel

    def test_stale_peers_excluded(self, node: GaianMeshNode) -> None:
        node._peers["stale"] = PeerState(
            node_id="stale", R=1.0, psi=0.0, timestamp=time.time() - 100.0
        )
        zeta, psi = node.compute_mesh_drive()
        assert zeta == 0.0

    def test_coupling_strength_scales(self, node: GaianMeshNode) -> None:
        node.mesh_coupling_strength = 3.0
        node._peers["p1"] = PeerState(
            node_id="p1", R=0.5, psi=0.0, timestamp=time.time()
        )
        zeta, _ = node.compute_mesh_drive()
        assert zeta == pytest.approx(1.5, abs=0.01)

    def test_psi_non_negative(self, node: GaianMeshNode) -> None:
        node._peers["p1"] = PeerState(
            node_id="p1", R=1.0, psi=5.0, timestamp=time.time()
        )
        _, psi = node.compute_mesh_drive()
        assert psi >= 0.0

    @pytest.mark.parametrize(
        "peer",
        [
            _unchecked_peer_state(node_id="", r_value=1.0, psi=0.0, timestamp=0.0),
            _unchecked_peer_state(
                node_id="bad-r",
                r_value=np.nan,
                psi=0.0,
                timestamp=0.0,
            ),
            _unchecked_peer_state(
                node_id="bad-r-high",
                r_value=1.1,
                psi=0.0,
                timestamp=0.0,
            ),
            _unchecked_peer_state(
                node_id="text-r",
                r_value="0.5",
                psi=0.0,
                timestamp=0.0,
            ),
            _unchecked_peer_state(
                node_id="bool-psi",
                r_value=1.0,
                psi=True,
                timestamp=0.0,
            ),
            _unchecked_peer_state(
                node_id="bad-psi",
                r_value=1.0,
                psi=np.inf,
                timestamp=0.0,
            ),
            _unchecked_peer_state(
                node_id="bad-time",
                r_value=1.0,
                psi=0.0,
                timestamp=np.nan,
            ),
        ],
    )
    def test_invalid_peer_state_is_ignored(
        self,
        node: GaianMeshNode,
        peer: PeerState,
    ) -> None:
        peer.timestamp = time.time() if np.isfinite(peer.timestamp) else peer.timestamp
        node._peers["bad"] = peer

        zeta, psi = node.compute_mesh_drive()

        assert zeta == 0.0
        assert psi == 0.0


class TestStartStop:
    def test_start_stop_cycle(self, node: GaianMeshNode) -> None:
        node.start()
        assert node._running is True
        node.stop()
        assert node._running is False

    def test_double_stop_safe(self, node: GaianMeshNode) -> None:
        node.start()
        node.stop()
        node.stop()  # should not raise

    def test_second_start_keeps_the_running_threads(self, node: GaianMeshNode) -> None:
        """Starting a running node again leaves its live threads in place."""
        node.start()
        try:
            listen_thread = node._listen_thread
            broadcast_thread = node._broadcast_thread
            node.start()
            assert node._listen_thread is listen_thread
            assert node._broadcast_thread is broadcast_thread
            assert listen_thread is not None and listen_thread.is_alive()
        finally:
            node.stop()
        assert node._running is False


def test_peer_with_a_non_numeric_timestamp_is_ignored(node: GaianMeshNode) -> None:
    """A peer whose timestamp is not a real number never drives the mesh."""
    node._peers["bad-time-text"] = _unchecked_peer_state(
        node_id="bad-time-text",
        r_value=1.0,
        psi=0.0,
        timestamp="now",
    )
    assert node.compute_mesh_drive() == (0.0, 0.0)


class TestListenLoop:
    def test_receives_peer_data(self) -> None:
        import socket as sock

        sender = sock.socket(sock.AF_INET, sock.SOCK_DGRAM)
        sender.bind(("127.0.0.1", 0))
        sender_port: int = sender.getsockname()[1]

        # After the sender is bound, or it could be given this very port.
        s = sock.socket(sock.AF_INET, sock.SOCK_DGRAM)
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()

        node = GaianMeshNode(
            node_id="rx",
            host="127.0.0.1",
            port=port,
            peer_addresses=[("127.0.0.1", sender_port)],
        )
        node.start()

        msg = json.dumps({"node_id": "tx", "R": 0.75, "psi": 1.2})
        sender.sendto(msg.encode(), ("127.0.0.1", port))
        heard = _wait_for(lambda: "tx" in node._peers)
        sender.close()
        node.stop()

        assert heard
        assert pytest.approx(0.75) == node._peers["tx"].R

    def test_ignores_own_id(self) -> None:
        import socket as sock

        sender = sock.socket(sock.AF_INET, sock.SOCK_DGRAM)
        sender.bind(("127.0.0.1", 0))
        sender_port: int = sender.getsockname()[1]

        # After the sender is bound, or it could be given this very port.
        s = sock.socket(sock.AF_INET, sock.SOCK_DGRAM)
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()

        node = GaianMeshNode(
            node_id="self-node",
            host="127.0.0.1",
            port=port,
            peer_addresses=[("127.0.0.1", sender_port)],
        )
        node.start()

        for name in ("self-node", "tx"):
            msg = json.dumps({"node_id": name, "R": 0.5, "psi": 0.0})
            sender.sendto(msg.encode(), ("127.0.0.1", port))
        heard = _wait_for(lambda: "tx" in node._peers)
        sender.close()
        node.stop()

        assert heard
        assert "self-node" not in node._peers


def _bound_udp_socket() -> tuple[socket.socket, int]:
    """Return a UDP socket bound to a free loopback port, and that port."""
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sender.bind(("127.0.0.1", 0))
    port: int = sender.getsockname()[1]
    return sender, port


def _wait_for(condition: Callable[[], bool], timeout_s: float = 600.0) -> bool:
    """Poll ``condition`` until it holds or ``timeout_s`` passes."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


class TestHeartbeatAdmission:
    def test_heartbeat_from_an_unconfigured_sender_is_ignored(self) -> None:
        """Only a configured peer address feeds the peer table."""
        configured, configured_port = _bound_udp_socket()
        stranger, _ = _bound_udp_socket()
        rx_sock, rx_port = _bound_udp_socket()
        rx_sock.close()
        node = GaianMeshNode(
            node_id="rx",
            host="127.0.0.1",
            port=rx_port,
            peer_addresses=[("127.0.0.1", configured_port)],
        )
        try:
            node.start()
            stranger.sendto(
                json.dumps({"node_id": "stranger", "R": 1.0, "psi": 0.0}).encode(),
                ("127.0.0.1", rx_port),
            )
            configured.sendto(
                json.dumps({"node_id": "peer", "R": 0.5, "psi": 0.0}).encode(),
                ("127.0.0.1", rx_port),
            )
            assert _wait_for(lambda: "peer" in node._peers)
        finally:
            node.stop()
            configured.close()
            stranger.close()
        assert set(node._peers) == {"peer"}

    @pytest.mark.parametrize(
        "datagram",
        [
            b"[" * 1024,
            b'{"node_id": "peer", "R": 1' + b"0" * 400 + b', "psi": 0.0}',
            b'{"node_id": "peer", "R": NaN, "psi": 0.0}',
            b"\xff\xfe",
        ],
        ids=["nested", "integer too large for a float", "not finite", "not text"],
    )
    def test_no_datagram_ends_the_listener(self, datagram: bytes) -> None:
        """After a malformed datagram the node still hears its peer."""
        peer, peer_port = _bound_udp_socket()
        rx_sock, rx_port = _bound_udp_socket()
        rx_sock.close()
        node = GaianMeshNode(
            node_id="rx",
            host="127.0.0.1",
            port=rx_port,
            peer_addresses=[("127.0.0.1", peer_port)],
        )
        try:
            node.start()
            peer.sendto(datagram, ("127.0.0.1", rx_port))
            peer.sendto(
                json.dumps({"node_id": "peer", "R": 0.5, "psi": 0.0}).encode(),
                ("127.0.0.1", rx_port),
            )
            assert _wait_for(lambda: "peer" in node._peers)
        finally:
            node.stop()
            peer.close()

    def test_one_address_holds_at_most_one_node_id(self) -> None:
        """A configured address that changes its node id replaces its entry."""
        sender, sender_port = _bound_udp_socket()
        sender.close()
        rx_sock, rx_port = _bound_udp_socket()
        rx_sock.close()
        node = GaianMeshNode(
            node_id="rx",
            host="127.0.0.1",
            port=rx_port,
            peer_addresses=[("127.0.0.1", sender_port)],
        )
        try:
            now = time.time()
            for index in range(50):
                node._admit_heartbeat(
                    ("127.0.0.1", sender_port),
                    PeerState(node_id=f"id-{index}", R=0.5, psi=0.0, timestamp=now),
                )
        finally:
            node.stop()
        assert list(node._peers) == ["id-49"]
        assert node._sender_of_node == {"id-49": ("127.0.0.1", sender_port)}

    def test_a_node_id_held_by_another_address_is_not_displaced(self) -> None:
        """A second configured address cannot take over a held node id."""
        first, first_port = _bound_udp_socket()
        second, second_port = _bound_udp_socket()
        first.close()
        second.close()
        rx_sock, rx_port = _bound_udp_socket()
        rx_sock.close()
        node = GaianMeshNode(
            node_id="rx",
            host="127.0.0.1",
            port=rx_port,
            peer_addresses=[("127.0.0.1", first_port), ("127.0.0.1", second_port)],
        )
        try:
            now = time.time()
            node._admit_heartbeat(
                ("127.0.0.1", first_port),
                PeerState(node_id="shared", R=0.2, psi=0.0, timestamp=now),
            )
            node._admit_heartbeat(
                ("127.0.0.1", second_port),
                PeerState(node_id="shared", R=0.9, psi=1.0, timestamp=now),
            )
        finally:
            node.stop()
        assert pytest.approx(0.2) == node._peers["shared"].R
        assert node._node_of_sender == {("127.0.0.1", first_port): "shared"}

    def test_a_host_name_is_resolved_to_its_address(self) -> None:
        """``localhost`` is accepted as the loopback address it resolves to."""
        rx_sock, rx_port = _bound_udp_socket()
        rx_sock.close()
        node = GaianMeshNode(
            node_id="rx",
            host="127.0.0.1",
            port=rx_port,
            peer_addresses=[("localhost", 12001)],
        )
        node.stop()
        assert ("127.0.0.1", 12001) in node._accepted_senders

    def test_an_unresolvable_peer_host_is_refused(self) -> None:
        """A peer host that resolves to no IPv4 address fails construction."""
        with pytest.raises(ValueError, match="does not resolve"):
            GaianMeshNode(
                node_id="rx",
                host="127.0.0.1",
                port=12002,
                peer_addresses=[("peer.invalid", 12003)],
            )
