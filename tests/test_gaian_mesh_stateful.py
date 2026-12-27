# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Stateful mesh node tests

"""A mesh node says what it does, in any order of calls.

The machine is the configured peer of one node: it reads the heartbeats of the node
from a real UDP socket and answers from it, so nothing private is looked at.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
import time
from math import inf, nan

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from scpn_phase_orchestrator.adapters.gaian_mesh_bridge import GaianMeshNode

PATIENCE_S = 600.0
UNIT = st.floats(0.0, 1.0)
PHASE = st.floats(0.0, 6.0)


def _bound_socket() -> tuple[socket.socket, int]:
    """Return a UDP socket on the loopback address and its port."""
    bound = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    bound.bind(("127.0.0.1", 0))
    return bound, int(bound.getsockname()[1])


def _unused_port() -> int:
    """Return a UDP port that was free a moment ago."""
    probe, port = _bound_socket()
    probe.close()
    return port


class MeshNodeLife(RuleBasedStateMachine):
    """Start, stop, feed and read one node from the side of its peer."""

    def __init__(self) -> None:
        super().__init__()
        self.peer, peer_port = _bound_socket()
        self.peer.settimeout(PATIENCE_S)
        self.port = _unused_port()
        self.name = f"node-{self.port}"
        self.node = GaianMeshNode(
            self.name,
            port=self.port,
            peer_addresses=[("127.0.0.1", peer_port)],
            heartbeat_interval_s=0.01,
            peer_timeout_s=PATIENCE_S,
        )
        self.running = False
        self.stopped = False
        self.states = [(0.0, 0.0)]

    @rule()
    def start(self) -> None:
        if self.stopped:
            with pytest.raises(RuntimeError, match="cannot start again"):
                self.node.start()
        else:
            self.node.start()
            self.running = True

    @rule()
    def stop(self) -> None:
        self.node.stop()
        self.running = False
        self.stopped = True

    @rule(order=UNIT, phase=PHASE)
    def update(self, order: float, phase: float) -> None:
        self.states.append((order, phase))
        self.node.update_local_state(order, phase)

    @rule(
        pair=st.one_of(
            st.tuples(UNIT, st.sampled_from([nan, inf])),
            st.tuples(st.sampled_from([nan, -0.1, 1.1]), PHASE),
        )
    )
    def refuse(self, pair: tuple[float, float]) -> None:
        with pytest.raises(ValueError, match="must be"):
            self.node.update_local_state(*pair)

    @precondition(lambda self: self.running)
    @rule()
    def hear(self) -> None:
        """The peer hears the latest state, and never one that was not given."""
        while True:
            heartbeat = json.loads(self.peer.recv(1024))
            assert heartbeat["node_id"] == self.name
            state = (heartbeat["R"], heartbeat["psi"])
            assert state in self.states
            if state == self.states[-1]:
                return

    @precondition(lambda self: self.running)
    @rule(order=st.floats(0.1, 1.0), phase=PHASE)
    def answer(self, order: float, phase: float) -> None:
        """One peer drives the node with its own order parameter and phase."""
        sent = {"node_id": "peer", "R": order, "psi": phase}
        self.peer.sendto(json.dumps(sent).encode(), ("127.0.0.1", self.port))
        deadline = time.monotonic() + PATIENCE_S
        while self.node.compute_mesh_drive() != pytest.approx((order, phase)):
            assert time.monotonic() < deadline
            time.sleep(0.002)

    @invariant()
    def threads_live_as_long_as_the_node_runs(self) -> None:
        names = [thread.name for thread in threading.enumerate()]
        live = sorted(name for name in names if name.endswith(self.name))
        expected = [f"mesh-listen-{self.name}", f"mesh-send-{self.name}"]
        assert live == (expected if self.running else [])

    def teardown(self) -> None:
        self.node.stop()
        self.peer.close()


TestMeshNodeLife = MeshNodeLife.TestCase
TestMeshNodeLife.settings = settings(
    max_examples=25, stateful_step_count=12, deadline=None
)


def test_stop_does_not_wait_for_the_next_heartbeat() -> None:
    """The sender ends with ``stop``, not after its interval of five minutes."""
    before = set(threading.enumerate())
    node = GaianMeshNode("slow", port=_unused_port(), heartbeat_interval_s=300.0)
    node.start()
    node.stop()
    assert set(threading.enumerate()) <= before


@pytest.mark.skipif(sys.platform != "linux", reason="limits threads through Linux")
def test_a_refused_thread_leaves_no_half_started_node() -> None:
    """When the system has no thread left, the error arrives and nothing runs."""
    script = f"""
import resource, threading
from scpn_phase_orchestrator.adapters.gaian_mesh_bridge import GaianMeshNode
node = GaianMeshNode("full", port={_unused_port()})
most = resource.getrlimit(resource.RLIMIT_NPROC)[1]
resource.setrlimit(resource.RLIMIT_NPROC, (1, most))
for expected in ("can't start new thread", "a stopped mesh node cannot start again"):
    try:
        node.start()
    except RuntimeError as refusal:
        assert str(refusal) == expected, refusal
    else:
        raise SystemExit("a node started without a thread")
assert threading.active_count() == 1
node.stop()
"""
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert (done.returncode, done.stderr) == (0, "")
