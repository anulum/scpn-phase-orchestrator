# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — stateful tests of buffers, boards, streams and limits

"""Small classes with a memory, played against a plain model of what they promise."""

from __future__ import annotations

from typing import TypeAlias

import hypothesis.extra.numpy as hnp
import numpy as np
import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
    invariant,
    precondition,
    rule,
)
from numpy.typing import NDArray

from scpn_phase_orchestrator.adapters.hardware_io import (
    SampleBuffer,
    SimulatedBoardAdapter,
)
from scpn_phase_orchestrator.monitor.grid_modal_stream import GridModalStreamMonitor
from scpn_phase_orchestrator.runtime.distributed.sync import (
    DistributedSyncConfig,
    PhaseGossipNode,
)
from scpn_phase_orchestrator.runtime.network_security import TokenBucketRateLimiter

FloatArray: TypeAlias = NDArray[np.float64]

RATE = 256
SETTINGS = settings(max_examples=60, stateful_step_count=30, deadline=None)


class LimiterMachine(RuleBasedStateMachine):
    """Callers whose clocks may also run backwards."""

    @initialize(limit=st.integers(1, 120), data=st.data())
    def begin(self, limit: int, data: st.DataObject) -> None:
        self.limit = limit
        self.burst = data.draw(st.integers(1, limit))
        self.limiter = TokenBucketRateLimiter(limit, burst_capacity=self.burst)
        self.accepted = {"a": 0, "b": 0}
        self.first: dict[str, float] = {}
        self.latest: dict[str, float] = {}

    @rule(caller=st.sampled_from("ab"), now=st.floats(-500.0, 500.0))
    def ask(self, caller: str, now: float) -> None:
        self.first.setdefault(caller, now)
        self.latest[caller] = max(now, self.latest.get(caller, now))
        self.accepted[caller] += self.limiter.allow(caller, now=now)
        # Never more than the burst and what the time passed has refilled.
        passed = self.latest[caller] - self.first[caller]
        refilled = passed * self.limit / 60.0
        assert self.accepted[caller] <= self.burst + refilled + 1e-6

    @precondition(lambda self: self.latest)
    @rule(data=st.data())
    def ask_after_a_token_has_refilled(self, data: st.DataObject) -> None:
        caller = data.draw(st.sampled_from(sorted(self.latest)))
        self.latest[caller] += 60.0 / self.limit * (1.0 + 1e-6)
        assert self.limiter.allow(caller, now=self.latest[caller])
        self.accepted[caller] += 1


class BufferMachine(RuleBasedStateMachine):
    """A ring buffer beside the plain list of every sample it was given."""

    @initialize(capacity=st.integers(1, 9), channels=st.integers(1, 3))
    def begin(self, capacity: int, channels: int) -> None:
        self.capacity = capacity
        self.channels = channels
        self.buffer = SampleBuffer(capacity, channels)
        self.pushed: FloatArray = np.zeros((channels, 0))
        self.handed_out: list[tuple[FloatArray, FloatArray]] = []

    @rule(data=st.data(), width=st.integers(0, 12))
    def push(self, data: st.DataObject, width: int) -> None:
        block = data.draw(
            hnp.arrays(np.float64, (self.channels, width), elements=st.floats(-9, 9))
        )
        self.buffer.push(block)
        self.pushed = np.concatenate([self.pushed, block], axis=1)

    @rule(n=st.integers(1, 12))
    def read(self, n: int) -> None:
        recent = self.buffer.get_recent(n)
        held = self.pushed[:, -self.capacity :]
        np.testing.assert_array_equal(recent, held[:, -n:])
        self.handed_out.append((recent, recent.copy()))

    @rule()
    def write_into_an_answer(self) -> None:
        if self.handed_out:
            self.handed_out.pop()[0][:] = 77.0
            held = self.pushed[:, -self.capacity :]
            np.testing.assert_array_equal(self.buffer.get_recent(self.capacity), held)

    @invariant()
    def answers_do_not_change(self) -> None:
        for answer, as_given in getattr(self, "handed_out", []):
            np.testing.assert_array_equal(answer, as_given)


class BoardMachine(RuleBasedStateMachine):
    """A simulated board beside the time that each channel has reached."""

    FREQUENCIES = np.array([3.0, 11.0, 20.0])

    @initialize()
    def begin(self) -> None:
        self.board = SimulatedBoardAdapter(3, RATE, self.FREQUENCIES)
        self.running = False
        self.read = [0, 0, 0]

    def _expected(self, channel: int, first: int, n: int) -> FloatArray:
        t = np.arange(first, first + n) / RATE
        return np.asarray(np.sin(2.0 * np.pi * self.FREQUENCIES[channel] * t))

    @rule()
    def start(self) -> None:
        self.board.start()
        if not self.running:
            self.running, self.read = True, [0, 0, 0]

    @rule()
    def stop(self) -> None:
        self.board.stop()
        self.running = False

    @rule(channel=st.integers(0, 2), n=st.integers(1, 40))
    def read_channel(self, channel: int, n: int) -> None:
        if not self.running:
            with pytest.raises(RuntimeError, match="call start"):
                self.board.get_channel_data(channel, n)
            return
        samples = self.board.get_channel_data(channel, n)
        np.testing.assert_allclose(
            samples, self._expected(channel, self.read[channel], n), atol=1e-9
        )
        self.read[channel] += n

    @rule(n=st.integers(1, 40))
    def read_all(self, n: int) -> None:
        if not self.running:
            with pytest.raises(RuntimeError, match="call start"):
                self.board.get_all_eeg(n)
            return
        first = max(self.read)
        samples = self.board.get_all_eeg(n)
        for channel in range(3):
            np.testing.assert_allclose(
                samples[channel], self._expected(channel, first, n), atol=1e-9
            )
        self.read = [first + n] * 3


class StreamMachine(RuleBasedStateMachine):
    """A monitor that also gets frames it refuses, beside one that does not."""

    @initialize(step=st.sampled_from([0.1, 0.3]), persistence=st.integers(1, 3))
    def begin(self, step: float, persistence: int) -> None:
        self.monitors = [
            GridModalStreamMonitor(
                rate=10.0,
                threshold=0.0,
                window_seconds=0.8,
                step_seconds=step,
                persistence=persistence,
            )
            for _ in range(2)
        ]
        self.feed_both(np.ones(2))  # the first frame sets the number of buses

    @rule(frame=hnp.arrays(np.float64, 2, elements=st.floats(0.8, 1.2)))
    def feed_both(self, frame: FloatArray) -> None:
        troubled, clean = self.monitors
        assert troubled.update(frame) == clean.update(frame)

    @rule(
        frame=st.sampled_from(
            [[1e308, 1e308], [1.7e308, -1.7e308], [np.nan, 1.0], [1.0, 1.0, 1.0]]
        )
    )
    def offer_a_bad_frame(self, frame: list[float]) -> None:
        with pytest.raises(ValueError, match="sample"):
            self.monitors[0].update(np.array(frame))

    @invariant()
    def both_are_in_the_same_state(self) -> None:
        if hasattr(self, "monitors"):
            troubled, clean = self.monitors
            assert troubled.samples_seen == clean.samples_seen
            np.testing.assert_equal(troubled.latest_score, clean.latest_score)


TestLimiter = LimiterMachine.TestCase
TestBuffer = BufferMachine.TestCase
TestBoard = BoardMachine.TestCase
TestStream = StreamMachine.TestCase
TestLimiter.settings = SETTINGS
TestBuffer.settings = SETTINGS
TestBoard.settings = SETTINGS
TestStream.settings = SETTINGS


@pytest.mark.parametrize("name", ["node-a ", " node-a", "node-a\n"])
def test_a_gossip_node_id_is_taken_as_it_is_written(name: str) -> None:
    """Such a node was accepted, and then no peer accepted its messages."""
    with pytest.raises(ValueError, match="only letters, numbers"):
        DistributedSyncConfig(name, 1)
    plain = PhaseGossipNode(DistributedSyncConfig("node-a", 1))
    peer = PhaseGossipNode(DistributedSyncConfig("node-b", 1))
    message = plain.observe_local(np.zeros(1), wall_time_s=1.0)
    assert peer.ingest(message.to_wire()).accepted
