# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — audit stream writer/reader contract tests

"""The audit stream writer must only emit envelopes its reader accepts.

One envelope the reader refuses makes the whole stream unreadable, including
every event before it, and blocks reopening the stream for append. A refused
write must also leave the writer's sequence untouched, or the next valid event
opens a gap that fails integrity verification.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import pytest

from scpn_phase_orchestrator.exceptions import AuditError
from scpn_phase_orchestrator.runtime.audit_logger import AuditLogger
from scpn_phase_orchestrator.runtime.audit_stream import (
    EventStreamWriter,
    read_event_stream,
    verify_event_stream_integrity,
)
from scpn_phase_orchestrator.runtime.replay import ReplayEngine

_R_CALL = TypeVar("_R_CALL")


def _call(fn: Callable[..., _R_CALL], *args: object, **kwargs: object) -> _R_CALL:
    """Call ``fn`` with arguments mypy cannot check: invalid or dynamic kwargs."""
    return fn(*args, **kwargs)


_BAD_EVENTS = [
    pytest.param({"event": "x" * 129}, None, id="derived-type-too-long"),
    pytest.param({"event": "bad\ntype"}, None, id="derived-type-control-char"),
    pytest.param({"note": 1}, "x" * 129, id="explicit-type-too-long"),
    pytest.param({"note": 1}, "bad\ttype", id="explicit-type-control-char"),
    pytest.param({"note": 1}, "", id="explicit-type-empty"),
    pytest.param({"event": "\ud800"}, None, id="derived-type-surrogate"),
    pytest.param({"note": 1}, "\udfff", id="explicit-type-surrogate"),
    pytest.param([1, 2], None, id="payload-not-mapping"),
    pytest.param({"value": float("nan")}, None, id="payload-non-finite"),
    pytest.param({"value": object()}, None, id="payload-not-json"),
    pytest.param({"value": {1: "a", "b": 2}}, None, id="payload-keys-do-not-sort"),
]


@pytest.fixture(autouse=True)
def _unsigned_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPO_AUDIT_KEY", raising=False)
    monkeypatch.delenv("SPO_AUDIT_KEYRING", raising=False)


@pytest.mark.parametrize(("payload", "event_type"), _BAD_EVENTS)
def test_refused_write_keeps_stream_readable_and_chain_intact(
    tmp_path: Path, payload: object, event_type: str | None
) -> None:
    path = tmp_path / "audit.spoa"
    writer = EventStreamWriter(path)
    writer.write({"step": 1})
    with pytest.raises(ValueError):
        _call(writer.write, payload, event_type=event_type)
    writer.write({"step": 2})
    writer.close()

    events = read_event_stream(path)
    assert [event.sequence for event in events] == [1, 2]
    assert verify_event_stream_integrity(events) == (True, 2)

    reopened = EventStreamWriter(path)
    reopened.write({"step": 3})
    reopened.close()
    assert verify_event_stream_integrity(read_event_stream(path)) == (True, 3)


@pytest.mark.parametrize(("payload", "event_type"), _BAD_EVENTS)
def test_resolve_event_type_refuses_what_write_refuses(
    tmp_path: Path, payload: object, event_type: str | None
) -> None:
    writer = EventStreamWriter(tmp_path / "audit.spoa")
    try:
        with pytest.raises(ValueError):
            _call(writer.resolve_event_type, payload, event_type=event_type)
    finally:
        writer.close()


def test_resolve_event_type_matches_recorded_type(tmp_path: Path) -> None:
    path = tmp_path / "audit.spoa"
    writer = EventStreamWriter(path)
    cases: list[tuple[dict[str, object], str | None]] = [
        ({"header": True}, None),
        ({"event": "regime_change"}, None),
        ({"step": 4}, None),
        ({"other": 1}, None),
        ({"other": 1}, "operator_note"),
        ({"event": "y" * 128}, None),
    ]
    expected = [writer.resolve_event_type(p, event_type=t) for p, t in cases]
    for payload, event_type in cases:
        writer.write(payload, event_type=event_type)
    writer.close()
    recorded = [event.event_type for event in read_event_stream(path)]
    assert recorded == expected
    assert expected[:5] == [
        "header",
        "regime_change",
        "step",
        "record",
        "operator_note",
    ]


def test_logger_refuses_unsealable_event_before_either_sink(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "audit.jsonl"
    stream_path = tmp_path / "audit.spoa"
    with AuditLogger(jsonl_path, event_stream=stream_path) as logger:
        logger.log_event("first", {"n": 1})
        with pytest.raises(AuditError, match="event stream"):
            logger.log_event("e" * 200, {"n": 2})
        logger.log_event("second", {"n": 3})

    lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    events = read_event_stream(stream_path)
    assert len(lines) == len(events) == 2
    assert [event.event_type for event in events] == ["first", "second"]
    assert verify_event_stream_integrity(events) == (True, 2)


def test_logger_without_stream_keeps_long_event_names(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "audit.jsonl"
    with AuditLogger(jsonl_path) as logger:
        logger.log_event("e" * 200, {"n": 1})
    assert len(jsonl_path.read_text(encoding="utf-8").strip().splitlines()) == 1


def _verified_records(path: Path) -> list[dict[str, object]]:
    records = ReplayEngine(path).load()
    assert ReplayEngine.verify_integrity(records) == (True, len(records))
    return records


@pytest.mark.parametrize("value", [float("inf"), object()])
def test_a_refused_record_leaves_no_gap_in_a_signed_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: object
) -> None:
    """The sequence is signed, so a number spent on nothing breaks the log."""
    monkeypatch.setenv("SPO_AUDIT_KEY", "a key of this test")
    path = tmp_path / "run.jsonl"
    with AuditLogger(path) as log:
        log.log_event("before", {})
        with pytest.raises(AuditError, match="finite JSON values"):
            log.log_event("refused", {"value": value})
        with pytest.raises(AuditError, match="finite JSON values"):
            log.log_event("refused", {"_audit_note": value})
        log.log_event("after", {})
    assert [r["_audit_sequence"] for r in _verified_records(path)] == [1, 2]


def test_number_keys_are_hashed_as_the_text_that_a_reader_sees(
    tmp_path: Path,
) -> None:
    """``2`` sorts before ``10`` as a number and after it as text."""
    data = {"by_layer": [{2: "b", 10: ({True: 1, False: 0},)}]}
    path, stream = tmp_path / "run.jsonl", tmp_path / "run.spoa"
    with AuditLogger(path, event_stream=stream) as log:
        log.log_event("layers", data)
    (record,) = _verified_records(path)
    expected = [{"2": "b", "10": [{"true": 1, "false": 0}]}]
    assert record["by_layer"] == expected
    (event,) = read_event_stream(stream)
    assert json.loads(event.payload_json) == record
    assert list(data["by_layer"][0]) == [2, 10]


def test_the_summary_at_the_end_counts_what_came_after_an_earlier_look(
    tmp_path: Path,
) -> None:
    """A result of the middle of the run is not the result of the run."""
    log = AuditLogger(tmp_path / "run.jsonl", event_stream=tmp_path / "run.spoa")
    log.log_event("first", {})
    middle = log.verify_event_stream_integrity()
    log.log_event("second", {})
    assert log.event_stream_integrity is None
    log.close()
    end = log.event_stream_integrity
    assert middle is not None
    assert end is not None
    assert (middle.verified_events, end.verified_events) == (1, 2)


def test_a_log_that_lost_its_last_line_end_can_be_continued(tmp_path: Path) -> None:
    """The next record begins a line of its own."""
    path = tmp_path / "run.jsonl"
    with AuditLogger(path) as log:
        log.log_event("first", {})
    path.write_bytes(path.read_bytes().removesuffix(b"\n"))
    with AuditLogger(path) as log:
        log.log_event("second", {})
    assert [r["event"] for r in _verified_records(path)] == ["first", "second"]


def test_closing_beside_a_damaged_stream_still_closes_both_files(
    tmp_path: Path,
) -> None:
    """The damage is reported, and no later write reaches the files."""
    path, stream = tmp_path / "run.jsonl", tmp_path / "run.spoa"
    log = AuditLogger(path, event_stream=stream)
    log.log_event("first", {})
    stream.write_bytes(b"not a stream")
    with pytest.raises(ValueError, match="not an SPO audit event stream"):
        log.close()
    with pytest.raises(ValueError, match="closed file"):
        log.log_event("second", {})
    assert len(_verified_records(path)) == 1
