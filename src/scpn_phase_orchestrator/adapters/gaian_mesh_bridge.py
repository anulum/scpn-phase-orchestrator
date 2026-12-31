# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Layer 12 Distributed Gaian Mesh Bridge

"""UDP Gaian mesh bridge for exchanging reduced macroscopic order parameters.

``GaianMeshNode`` validates peer addresses and local order-parameter updates,
then uses background UDP loops to broadcast and receive reduced ``R``/``psi``
heartbeats. A heartbeat is accepted only from a configured peer address, and
each such address holds at most one node id, so the peer table never has more
entries than there are configured peers. Mesh drive computation filters stale
or malformed peer state and returns an external drive proposal only. The bridge
exchanges no raw phases, coupling matrices, credentials, or actuation commands.
Heartbeats are not authenticated: a sender that can forge a configured peer's
source address can still bias the drive proposal.
"""

from __future__ import annotations

import contextlib
import json
import socket
import threading
import time
from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np

from scpn_phase_orchestrator._json_input import decode_json
from scpn_phase_orchestrator.adapters._schema import (
    require_non_empty_str,
    require_tcp_port,
)
from scpn_phase_orchestrator.upde._phase_wrap import wrap_phase

__all__ = ["GaianMeshNode", "PeerState"]

_RECEIVE_TIMEOUT_S = 0.2
_JOIN_TIMEOUT_S = 5.0


@dataclass
class PeerState:
    """State received from a peer node in the mesh."""

    node_id: str
    R: float
    psi: float
    timestamp: float

    def __post_init__(self) -> None:
        self.node_id = require_non_empty_str(self.node_id, field="node_id")
        if any(ord(char) < 32 for char in self.node_id):
            raise ValueError("node_id must not contain control characters")
        self.R = _require_unit_interval(self.R, field="R")
        self.psi = _require_phase(self.psi, field="psi")
        self.timestamp = _require_finite_real(
            self.timestamp,
            field="timestamp",
            positive=False,
        )


def _require_finite_real(
    value: object,
    *,
    field: str,
    positive: bool,
) -> float:
    """Return ``value`` as a finite real float, else raise ``ValueError``."""
    if (
        not isinstance(value, Real)
        or isinstance(value, bool)
        or not isfinite(float(value))
    ):
        raise ValueError(f"{field} must be finite")
    result = float(value)
    if positive and result <= 0.0:
        raise ValueError(f"{field} must be positive")
    if not positive and result < 0.0:
        raise ValueError(f"{field} must be non-negative")
    return result


def _require_unit_interval(value: object, *, field: str) -> float:
    """Return ``value`` as a float in [0, 1], else raise ``ValueError``."""
    result = _require_finite_real(value, field=field, positive=False)
    if result > 1.0:
        raise ValueError(f"{field} must be in [0, 1]")
    return result


def _require_phase(value: object, *, field: str) -> float:
    """Return ``value`` as a validated phase in radians, else raise."""
    if (
        not isinstance(value, Real)
        or isinstance(value, bool)
        or not isfinite(float(value))
    ):
        raise ValueError(f"{field} must be finite")
    return wrap_phase(float(value))


def _valid_peer_state(peer: PeerState, *, now: float, timeout_s: float) -> bool:
    """Return whether a peer state payload is valid."""
    if not isinstance(peer.node_id, str) or not peer.node_id:
        return False
    if not isinstance(peer.R, Real) or isinstance(peer.R, bool):
        return False
    if not isinstance(peer.psi, Real) or isinstance(peer.psi, bool):
        return False
    if not isinstance(peer.timestamp, Real) or isinstance(peer.timestamp, bool):
        return False
    return (
        isfinite(float(peer.R))
        and 0.0 <= float(peer.R) <= 1.0
        and isfinite(float(peer.psi))
        and isfinite(float(peer.timestamp))
        and 0.0 <= now - float(peer.timestamp) < timeout_s
    )


def _decode_peer_state_payload(
    payload: object,
    *,
    local_node_id: str,
    timestamp: float,
) -> PeerState | None:
    """Return the decoded peer state from a payload, else raise."""
    if not isinstance(payload, dict):
        return None

    peer_id = payload.get("node_id")
    if not isinstance(peer_id, str) or not peer_id or peer_id == local_node_id:
        return None
    if "R" not in payload or "psi" not in payload:
        return None

    return PeerState(
        node_id=peer_id,
        R=payload["R"],
        psi=payload["psi"],
        timestamp=timestamp,
    )


def _resolved_peer_senders(
    peer_addresses: list[tuple[str, int]],
) -> frozenset[tuple[str, int]]:
    """Return the IPv4 ``(address, port)`` pairs heartbeats may come from.

    Parameters
    ----------
    peer_addresses : list[tuple[str, int]]
        Validated ``(host, port)`` pairs of the configured peers.

    Returns
    -------
    frozenset[tuple[str, int]]
        Every IPv4 address each host resolves to, paired with its port. A peer
        sends from the socket it listens on, so its source port is the
        configured port.

    Raises
    ------
    ValueError
        If a host does not resolve to an IPv4 address.
    """
    senders: set[tuple[str, int]] = set()
    for host, port in peer_addresses:
        try:
            infos = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_DGRAM)
        except (OSError, UnicodeError):
            raise ValueError(
                f"peer_addresses host {host!r} does not resolve to an IPv4 address"
            ) from None
        senders.update((str(info[4][0]), port) for info in infos)
    return frozenset(senders)


def _validated_peer_addresses(
    peer_addresses: list[tuple[str, int]] | None,
) -> list[tuple[str, int]]:
    """Return the validated peer addresses, else raise."""
    if peer_addresses is None:
        return []
    if not isinstance(peer_addresses, list):
        raise ValueError("peer_addresses must be a list of (host, port) tuples")

    validated: list[tuple[str, int]] = []
    for peer in peer_addresses:
        if not isinstance(peer, tuple) or len(peer) != 2:
            raise ValueError("peer_addresses must contain (host, port) tuples")
        host, port = peer
        validated.append(
            (
                require_non_empty_str(host, field="peer_addresses host"),
                require_tcp_port(port, field="peer_addresses port"),
            )
        )
    return validated


class GaianMeshNode:
    """Distributed Gaian Mesh (Layer 12) Coupling Bridge.

    Allows multiple independent instances of scpn-phase-orchestrator
    running on different servers/machines to 'couple' together over UDP.
    They exchange aggregate Order Parameters (R, Psi) acting as a massive,
    decentralized super-oscillator.

    The peers' macroscopic fields are combined into a resultant vector,
    which is then applied to the local integration engine via the external
    driver parameters `zeta` and `psi`.

    A node owns its UDP socket from construction to ``stop`` and runs once: a
    stopped node cannot start again. Calls are safe from several threads.
    """

    def __init__(
        self,
        node_id: str,
        host: str = "127.0.0.1",
        port: int = 12000,
        peer_addresses: list[tuple[str, int]] | None = None,
        mesh_coupling_strength: float = 1.0,
        heartbeat_interval_s: float = 0.05,
        peer_timeout_s: float = 1.0,
    ):
        self.node_id = require_non_empty_str(node_id, field="node_id")
        self.host = require_non_empty_str(host, field="host")
        self.port = require_tcp_port(port, field="port")
        self.peer_addresses = _validated_peer_addresses(peer_addresses)
        self.mesh_coupling_strength = _require_finite_real(
            mesh_coupling_strength,
            field="mesh_coupling_strength",
            positive=False,
        )
        self.heartbeat_interval_s = _require_finite_real(
            heartbeat_interval_s,
            field="heartbeat_interval_s",
            positive=True,
        )
        self.peer_timeout_s = _require_finite_real(
            peer_timeout_s,
            field="peer_timeout_s",
            positive=True,
        )

        self._accepted_senders = _resolved_peer_senders(self.peer_addresses)
        self._peers: dict[str, PeerState] = {}
        self._node_of_sender: dict[tuple[str, int], str] = {}
        self._sender_of_node: dict[str, tuple[str, int]] = {}
        self._peers_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._stop_requested = threading.Event()
        self._running = False
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))

        self._local_R = 0.0
        self._local_psi = 0.0

        self._listen_thread: threading.Thread | None = None
        self._broadcast_thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the mesh networking threads; a running node keeps its threads.

        Raises
        ------
        RuntimeError
            If the node was stopped before, or the system refuses a thread.
        """
        with self._lifecycle_lock:
            if self._running:
                return
            if self._stop_requested.is_set():
                raise RuntimeError("a stopped mesh node cannot start again")
            self._sock.settimeout(_RECEIVE_TIMEOUT_S)
            self._running = True
            self._listen_thread = threading.Thread(
                target=self._listen_loop,
                name=f"mesh-listen-{self.node_id}",
                daemon=True,
            )
            self._broadcast_thread = threading.Thread(
                target=self._broadcast_loop,
                name=f"mesh-send-{self.node_id}",
                daemon=True,
            )
            try:
                self._listen_thread.start()
                self._broadcast_thread.start()
            except RuntimeError:
                self._shut_down()
                raise

    def stop(self) -> None:
        """Stop the networking threads and release the UDP socket."""
        with self._lifecycle_lock:
            self._shut_down()

    def _shut_down(self) -> None:
        """End both threads, then close the socket they use."""
        self._running = False
        self._stop_requested.set()
        for thread in (self._listen_thread, self._broadcast_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=_JOIN_TIMEOUT_S)
        self._sock.close()

    def __enter__(self) -> GaianMeshNode:
        """Start networking threads on ``with GaianMeshNode(...) as node:``."""
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Stop networking threads and release the UDP socket on context exit."""
        self.stop()

    def update_local_state(self, R: float, psi: float) -> None:
        """Update the local macro state to be broadcasted to peers.

        A refused value leaves both parts of the state as they were.

        Parameters
        ----------
        R : float
            Kuramoto order parameter.
        psi : float
            Mean phase in radians.
        """
        checked = _require_unit_interval(R, field="R"), _require_phase(psi, field="psi")
        with self._state_lock:
            self._local_R, self._local_psi = checked

    def compute_mesh_drive(self) -> tuple[float, float]:
        """Compute the effective external drive (zeta, psi) from the mesh.

        Returns
        -------
            zeta: The magnitude of the mesh mean field.
            psi_target: The phase angle of the mesh mean field.
        """
        with self._peers_lock:
            peers = list(self._peers.values())
            now = time.time()

        # Filter out stale peers. A heartbeat from the future means that the
        # clock was set back; its true age is unknown, so it is stale too.
        active_peers = [
            p
            for p in peers
            if _valid_peer_state(p, now=now, timeout_s=self.peer_timeout_s)
        ]

        if not active_peers:
            return 0.0, 0.0

        # Combine peer order parameters into a resultant complex vector
        z_mesh = 0j
        for p in active_peers:
            z_mesh += p.R * np.exp(1j * p.psi)

        z_mesh /= len(active_peers)

        # Multiply by coupling strength
        zeta = self.mesh_coupling_strength * float(np.abs(z_mesh))
        psi_target = float(np.angle(z_mesh))
        if psi_target < 0:
            psi_target += 2 * np.pi

        return zeta, psi_target

    def _admit_heartbeat(self, sender: tuple[str, int], peer_state: PeerState) -> None:
        """Store a decoded heartbeat from a configured peer address.

        Each sender address holds at most one node id: a new id from the same
        address replaces its previous entry. A node id already held by another
        address is ignored, so one peer cannot displace another.

        Parameters
        ----------
        sender : tuple[str, int]
            Source address of the datagram, one of the accepted senders.
        peer_state : PeerState
            Decoded heartbeat.
        """
        node_id = peer_state.node_id
        with self._peers_lock:
            holder = self._sender_of_node.get(node_id)
            if holder is not None and holder != sender:
                return
            previous = self._node_of_sender.get(sender)
            if previous is not None and previous != node_id:
                self._peers.pop(previous, None)
                self._sender_of_node.pop(previous, None)
            self._node_of_sender[sender] = node_id
            self._sender_of_node[node_id] = sender
            self._peers[node_id] = peer_state

    def _listen_loop(self) -> None:
        """Background loop to receive UDP heartbeats from configured peers."""
        while not self._stop_requested.is_set():
            try:
                data, addr = self._sock.recvfrom(1024)
                sender = (str(addr[0]), int(addr[1]))
                if sender not in self._accepted_senders:
                    continue
                msg = decode_json(data.decode("utf-8"))
                peer_state = _decode_peer_state_payload(
                    msg,
                    local_node_id=self.node_id,
                    timestamp=time.time(),
                )
                if peer_state is not None:
                    self._admit_heartbeat(sender, peer_state)
            except (
                TimeoutError,
                OSError,
                TypeError,
                ValueError,
                json.JSONDecodeError,
                UnicodeDecodeError,
            ):
                continue

    def _broadcast_loop(self) -> None:
        """Background loop to broadcast local state to peers."""
        while not self._stop_requested.is_set():
            with self._state_lock:
                state = {
                    "node_id": self.node_id,
                    "R": self._local_R,
                    "psi": self._local_psi,
                }
            msg = json.dumps(state, allow_nan=False).encode("utf-8")
            for addr in self.peer_addresses:
                with contextlib.suppress(OSError):
                    self._sock.sendto(msg, addr)

            self._stop_requested.wait(self.heartbeat_interval_s)
