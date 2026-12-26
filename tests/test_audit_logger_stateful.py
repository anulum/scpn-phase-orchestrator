# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Stateful tests of the audit logger

"""Whatever a run logs, refuses, closes and reopens, its log must verify.

A model keeps the records that the logger accepted. After every rule the JSONL
log and the event stream hold exactly those, and both chains verify.
"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
    invariant,
    precondition,
    rule,
)

from scpn_phase_orchestrator.exceptions import AuditError
from scpn_phase_orchestrator.runtime.audit_logger import AuditLogger
from scpn_phase_orchestrator.runtime.audit_stream import read_event_stream
from scpn_phase_orchestrator.runtime.replay import ReplayEngine

# Every character is allowed, and so is every number: a refused record is as
# much a part of the history as an accepted one.
TEXT = st.text(st.characters(exclude_categories=()), max_size=6)
KEYS = TEXT | st.integers(-20, 20) | st.booleans() | st.none() | st.floats()
VALUES = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | TEXT,
    lambda inner: (
        st.lists(inner, max_size=3)
        | st.lists(inner, max_size=3).map(tuple)
        | st.dictionaries(KEYS, inner, max_size=3)
    ),
    max_leaves=6,
)
NAMES = st.sampled_from(["event", "ts", "step", "header", "_hash", "_audit_sequence"])
DATA = st.dictionaries(NAMES | TEXT, VALUES, max_size=3)


class LoggedRun(RuleBasedStateMachine):
    """One log, signed or not, with or without an event stream."""

    @initialize(signed=st.booleans(), streamed=st.booleans())
    def begin(self, signed: bool, streamed: bool) -> None:
        """Open a new log in a folder of its own."""
        self.folder = TemporaryDirectory()
        self.environment = pytest.MonkeyPatch()
        self.environment.delenv("SPO_AUDIT_KEY", raising=False)
        if signed:
            self.environment.setenv("SPO_AUDIT_KEY", "a key of the stateful test")
        self.path = Path(self.folder.name, "run.jsonl")
        self.stream = Path(self.folder.name, "run.pb") if streamed else None
        self.accepted = 0
        self.log = AuditLogger(self.path, event_stream=self.stream)

    @rule(kind=TEXT, data=DATA)
    def event(self, kind: str, data: dict[str, Any]) -> None:
        """Log an event; a refusal is an AuditError and changes nothing."""
        try:
            self.log.log_event(kind, data)
        except AuditError:
            return
        self.accepted += 1

    @rule(oscillators=st.integers(-1, 3), dt=st.floats(-1, 1))
    def header(self, oscillators: int, dt: float) -> None:
        """Log a header, valid or not."""
        try:
            self.log.log_header(n_oscillators=oscillators, dt=dt)
        except AuditError:
            return
        self.accepted += 1

    @rule(lose_the_line_end=st.booleans())
    def reopen(self, lose_the_line_end: bool) -> None:
        """Close the log and continue it, also after its last byte was lost."""
        self.log.close()
        written = self.path.read_bytes()
        if lose_the_line_end and written:
            self.path.write_bytes(written.removesuffix(b"\n"))
        self.log = AuditLogger(self.path, event_stream=self.stream)

    @precondition(lambda self: self.stream is not None)
    @rule()
    def look_at_the_stream(self) -> None:
        """Verify the stream in the middle of the run."""
        result = self.log.verify_event_stream_integrity()
        assert result is not None
        assert (result.ok, result.verified_events) == (True, self.accepted)

    @invariant()
    def both_files_hold_the_accepted_records(self) -> None:
        """Every line parses, both chains verify and agree with the model."""
        records = ReplayEngine(self.path).load()
        assert ReplayEngine.verify_integrity(records) == (True, self.accepted)
        if self.stream is not None:
            events = read_event_stream(self.stream)
            assert [json.loads(event.payload_json) for event in events] == records

    def teardown(self) -> None:
        """Close the log; its summary counts every accepted record."""
        self.log.close()
        summary = self.log.event_stream_integrity
        if self.stream is None:
            assert summary is None
        else:
            assert summary is not None
            assert (summary.ok, summary.verified_events) == (True, self.accepted)
        self.environment.undo()
        self.folder.cleanup()


TestLoggedRun = LoggedRun.TestCase
