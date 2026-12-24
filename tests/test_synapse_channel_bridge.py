# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Tests for SYNAPSE_CHANNEL bridge

"""Contracts of the SYNAPSE_CHANNEL bridge with a real WebSocket hub."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from collections.abc import AsyncIterator

import numpy as np
import pytest
import websockets

from scpn_phase_orchestrator.adapters.synapse_channel_bridge import (
    AgentState,
    SynapseChannelBridge,
)

DEADLINE_S = 20.0
AGENTS = ["Agent-A", "Agent-B", "Agent-C"]
MARKER = "Marker"


class Hub:
    """A hub and the bridge under test, which is not connected at first."""

    bridge: SynapseChannelBridge

    def __init__(self) -> None:
        self.peers: asyncio.Queue[websockets.ServerConnection] = asyncio.Queue()
        self.registrations: list[object] = []

    async def serve(self, peer: websockets.ServerConnection) -> None:
        """Note who connects and keep the connection until it ends."""
        self.registrations.append(json.loads(await peer.recv()))
        self.peers.put_nowait(peer)
        await peer.wait_closed()

    async def connect(self) -> websockets.ServerConnection:
        """Connect the bridge and return the hub's side of the connection."""
        await self.bridge.connect()
        return await self.peers.get()

    async def deliver(
        self, peer: websockets.ServerConnection, *messages: object
    ) -> None:
        """Send the messages and let the bridge process every one of them.

        A text or bytes is sent as it is, anything else as JSON. The bridge
        has read them all when it has counted the marker that follows them.
        """
        done = self.bridge.get_agent_summary()[MARKER]["messages"] + 1
        for message in [*messages, {"sender": MARKER, "type": "chat"}]:
            if isinstance(message, (str, bytes)):
                await peer.send(message)
            else:
                await peer.send(json.dumps(message))
        while self.bridge.get_agent_summary()[MARKER]["messages"] < done:
            await self.bridge.listen_once()

    async def lose(self, peer: websockets.ServerConnection) -> None:
        """End the connection and let the bridge find out."""
        await peer.close()
        while self.bridge.connected:
            await self.bridge.listen_once()


@pytest.fixture
async def hub() -> AsyncIterator[Hub]:
    """Yield a running hub on a free port."""
    running = Hub()
    async with (
        asyncio.timeout(DEADLINE_S),
        websockets.serve(running.serve, "127.0.0.1", 0) as server,
    ):
        port = next(iter(server.sockets)).getsockname()[1]
        running.bridge = SynapseChannelBridge(
            hub_uri=f"ws://127.0.0.1:{port}", agents=[*AGENTS, MARKER]
        )
        yield running
        await running.bridge.close()


def claim(agent: str, task: object = "task") -> dict[str, object]:
    """Return the message that grants a task to an agent."""
    return {"sender": agent, "type": "claim_granted", "payload": task}


def heartbeat(agent: str) -> dict[str, object]:
    """Return a heartbeat of an agent."""
    return {"sender": agent, "type": "heartbeat"}


@pytest.mark.parametrize("hub_uri", ["", "http://localhost:8876", "ws://", None])
def test_rejects_invalid_hub_uri(hub_uri: str) -> None:
    """The hub address is a WebSocket URL with a host."""
    with pytest.raises(ValueError, match="hub_uri"):
        SynapseChannelBridge(hub_uri=hub_uri)


@pytest.mark.parametrize(
    "agents", [["Agent-A", "Agent-A"], [""], ["bad\nagent"], [None], "Agent-A"]
)
def test_rejects_invalid_agents(agents: list[str]) -> None:
    """Agents are a list of unique names without control characters."""
    with pytest.raises(ValueError, match="agents|agent names"):
        SynapseChannelBridge(agents=agents)


def test_agent_state_keeps_a_valid_task() -> None:
    """A task name without control characters is kept as it is."""
    assert AgentState(current_task="review").current_task == "review"


def test_agents_are_copied() -> None:
    """A later change of the caller's list does not change the bridge."""
    agents = ["Agent-A"]
    bridge = SynapseChannelBridge(agents=agents)
    agents.append("Agent-B")
    assert bridge.n_oscillators == 1
    assert list(bridge.get_agent_summary()) == ["Agent-A"]


def test_bridge_without_agents_is_empty() -> None:
    """Without agents there are no oscillators."""
    bridge = SynapseChannelBridge()
    assert bridge.n_oscillators == 0
    assert bridge.get_phases().shape == (0,)
    assert bridge.get_coupling().shape == (0, 0)


async def test_new_bridge_is_silent_and_not_connected() -> None:
    """Before ``connect`` all values are zero and the other calls do nothing."""
    bridge = SynapseChannelBridge(agents=AGENTS)
    await bridge.listen_once()
    await bridge.close()
    assert not bridge.connected
    np.testing.assert_array_equal(bridge.get_phases(), np.zeros(3))
    np.testing.assert_array_equal(bridge.get_coupling(), np.zeros((3, 3)))


async def test_connect_registers_the_bridge_as_an_observer(hub: Hub) -> None:
    """The hub learns who is listening."""
    await hub.connect()
    assert hub.bridge.connected
    assert hub.registrations == [
        {
            "type": "chat",
            "sender": "SPO-Bridge",
            "target": "all",
            "payload": "SPO coherence bridge connected",
        }
    ]


async def test_connect_without_a_hub_raises() -> None:
    """A failed connection is reported and leaves the bridge unconnected."""
    async with websockets.serve(lambda peer: peer.close(), "127.0.0.1", 0) as gone:
        port = next(iter(gone.sockets)).getsockname()[1]
    bridge = SynapseChannelBridge(hub_uri=f"ws://127.0.0.1:{port}")
    with pytest.raises(OSError, match="refused|Connect call failed"):
        await bridge.connect()
    assert not bridge.connected


async def test_connect_names_the_missing_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without ``websockets`` the bridge says what to install."""
    monkeypatch.setitem(sys.modules, "websockets", None)
    with pytest.raises(ImportError, match="websockets required: pip install"):
        await SynapseChannelBridge().connect()


async def test_tasks_couple_the_agents_that_hold_them(hub: Hub) -> None:
    """Two holders couple fully, one holder weakly, agents without a task not."""
    peer = await hub.connect()
    await hub.deliver(peer, claim("Agent-A", "review"), claim("Agent-B", "build"))
    assert hub.bridge.get_agent_summary()["Agent-A"]["task"] == "review"
    np.testing.assert_array_equal(
        hub.bridge.get_coupling()[:3, :3],
        [[0.0, 1.0, 0.3], [1.0, 0.0, 0.3], [0.3, 0.3, 0.0]],
    )
    await hub.deliver(
        peer,
        {"sender": "Agent-A", "type": "release_granted"},
        {"sender": "Agent-B", "type": "release_granted"},
    )
    assert hub.bridge.get_agent_summary()["Agent-A"]["task"] is None
    np.testing.assert_array_equal(hub.bridge.get_coupling(), np.zeros((4, 4)))


async def test_phase_follows_the_measured_heartbeat_interval(hub: Hub) -> None:
    """One call advances the phase by the heartbeat frequency of the agent."""
    peer = await hub.connect()
    before_first = time.monotonic()
    await hub.deliver(peer, heartbeat("Agent-B"))
    after_first = time.monotonic()
    np.testing.assert_array_equal(hub.bridge.get_phases(), np.zeros(4))
    await asyncio.sleep(0.6)
    before_second = time.monotonic()
    await hub.deliver(peer, heartbeat("Agent-B"))
    after_second = time.monotonic()
    phases = hub.bridge.get_phases()
    turns = phases[1] / (2.0 * np.pi) + np.arange(4)
    intervals = 1.0 / turns[turns > 0.0]
    # A coarse clock gives the bound itself, which the phase returns rounded.
    rounding = 1e-9
    assert np.any(
        (intervals >= before_second - after_first - rounding)
        & (intervals <= after_second - before_first + rounding)
    )
    np.testing.assert_array_equal(phases[[0, 2, 3]], np.zeros(3))
    assert hub.bridge.get_agent_summary()["Agent-B"]["heartbeats"] == 1


async def test_only_the_last_twenty_events_are_kept(hub: Hub) -> None:
    """A long session does not grow the state of an agent."""
    peer = await hub.connect()
    await hub.deliver(peer, *[heartbeat("Agent-A")] * 25)
    await hub.deliver(peer, *[claim("Agent-A", f"task {n}") for n in range(25)])
    summary = hub.bridge.get_agent_summary()["Agent-A"]
    assert (summary["heartbeats"], summary["task"]) == (20, "task 24")


@pytest.mark.parametrize(
    "message",
    [
        [],
        "null",
        {"sender": "Agent-C"},
        {"type": "claim_granted"},
        {"sender": "", "type": "chat"},
        {"sender": "Agent-C", "type": 3, "payload": "task"},
        {"sender": "Agent-C", "type": "chat\n"},
        {"sender": "Agent-C", "type": "claim_granted"},
        claim("Agent-C", 42),
        claim("Agent-C", ""),
        claim("Agent-C", "bad\ntask"),
        claim("Agent-D"),
        {"sender": "Agent-C", "type": "unknown"},
    ],
)
async def test_messages_outside_the_protocol_change_nothing(
    hub: Hub, message: object
) -> None:
    """Malformed messages, unknown agents and unknown types are ignored."""
    peer = await hub.connect()
    await hub.deliver(peer, message)
    idle = {"phase": 0.0, "task": None, "messages": 0, "heartbeats": 0}
    summary = hub.bridge.get_agent_summary()
    assert [summary[agent] for agent in AGENTS] == [idle] * 3


@pytest.mark.parametrize(
    "payload",
    [
        "{invalid",
        '{"sender": "Agent-A", "type": "chat", "load": NaN}',
        '{"sender": "Agent-A", "type": "chat", "type": "chat"}',
        b"\xff\xfe",
    ],
    ids=["syntax", "not-finite", "duplicate-key", "not-text"],
)
async def test_refused_json_is_logged(
    hub: Hub, caplog: pytest.LogCaptureFixture, payload: str | bytes
) -> None:
    """What is not strict JSON is logged and the connection stays."""
    peer = await hub.connect()
    await hub.deliver(peer, payload)
    assert "synapse.listen_once_invalid_json" in caplog.text
    assert hub.bridge.get_agent_summary()["Agent-A"]["messages"] == 0
    assert hub.bridge.connected


async def test_silent_hub_keeps_the_connection(hub: Hub) -> None:
    """Without a message the call returns and the bridge stays connected."""
    peer = await hub.connect()
    await hub.bridge.listen_once()
    assert hub.bridge.connected
    await hub.deliver(peer, {"sender": "Agent-A", "type": "chat"})
    assert hub.bridge.get_agent_summary()["Agent-A"]["messages"] == 1


async def test_second_listener_at_the_same_time_is_logged(
    hub: Hub, caplog: pytest.LogCaptureFixture
) -> None:
    """Only one call can wait for a message; the other one returns."""
    await hub.connect()
    await asyncio.gather(hub.bridge.listen_once(), hub.bridge.listen_once())
    assert "synapse.listen_once_transport_error" in caplog.text
    assert hub.bridge.connected


async def test_lost_connection_is_reported_and_can_be_renewed(
    hub: Hub, caplog: pytest.LogCaptureFixture
) -> None:
    """After the hub closes, the bridge says so and can connect again."""
    peer = await hub.connect()
    await hub.deliver(peer, claim("Agent-A", "review"))
    await hub.lose(peer)
    assert "synapse.listen_once_connection_closed" in caplog.text
    peer = await hub.connect()
    assert hub.bridge.connected
    assert hub.bridge.get_agent_summary()["Agent-A"]["task"] == "review"
    await hub.deliver(peer, {"sender": "Agent-A", "type": "chat"})
    assert hub.bridge.get_agent_summary()["Agent-A"]["messages"] == 1


async def test_connect_again_closes_the_earlier_connection(hub: Hub) -> None:
    """A bridge holds one connection."""
    first = await hub.connect()
    await hub.connect()
    await first.wait_closed()
    assert hub.bridge.connected


async def test_close_ends_the_connection(hub: Hub) -> None:
    """The hub sees the end, and listening does nothing afterwards."""
    peer = await hub.connect()
    await hub.bridge.close()
    await peer.wait_closed()
    assert not hub.bridge.connected
    await hub.bridge.listen_once()
