# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Tests for check_dead_code_triage.py

"""``tools/check_dead_code_triage.py`` run on reports and records in files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools import check_dead_code_triage as triage

ROOT = Path(__file__).resolve().parents[1]
REPORT = """\
src/engine.py:3: unused import 'os' (90% confidence)
src/engine.py:9: unused function 'step' (60% confidence)
src/engine.py:40: unused function 'step' (60% confidence)
src/model.py:7: unreachable code after 'return' (100% confidence)
"""
IMPORT = "src/engine.py: unused import 'os'"
STEP = "src/engine.py: unused function 'step'"
CODE = "src/model.py: unreachable code after 'return'"


def _run(
    folder: Path,
    capsys: pytest.CaptureFixture[str],
    groups: list[dict[str, object]],
    report: str = REPORT,
) -> tuple[int, str]:
    """Return the exit status and the output for one report and one record."""
    (folder / "report.txt").write_text(report, encoding="utf-8")
    (folder / "record.json").write_text(json.dumps(groups), encoding="utf-8")
    paths = [str(folder / "report.txt"), "--record", str(folder / "record.json")]
    status = triage.main(paths)
    return status, capsys.readouterr().out


def _group(verdict: str, *findings: str, reason: str = "A route.") -> dict[str, object]:
    """Return one group of the record."""
    return {
        "verdict": verdict,
        "reason": reason,
        "reviewed": "2026-12-27",
        "findings": list(findings),
    }


def test_open_and_gone_findings_are_named_and_do_not_fail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The report asks for a review; it does not stop anybody."""
    gone = "src/engine.py: unused class 'Old'"
    groups = [_group("used by name", STEP, gone), _group("to remove", IMPORT)]
    assert _run(tmp_path, capsys, groups) == (
        0,
        "## Unused code: 3 findings\n"
        f"\n### Without a verdict: 1\n\n- `{CODE}`\n"
        f"\n### To remove: 1\n\n- `{IMPORT}`\n"
        f"\n### Reviewed, but gone: 1\n\n- `{gone}`\n",
    )


def test_an_empty_report_is_a_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """vulture prints nothing when it finds nothing."""
    status, printed = _run(tmp_path, capsys, [], "")
    assert status == 0
    assert printed.startswith("## Unused code: 0 findings\n")
    assert printed.count("None.") == 3


@pytest.mark.parametrize(
    ("groups", "report", "message"),
    [
        ([], "Traceback\n", "not a finding of vulture: 'Traceback'"),
        ([_group("fine", STEP)], REPORT, "unknown verdict or no reason: 'fine'"),
        (
            [_group("kept", STEP, reason=" ")],
            REPORT,
            "unknown verdict or no reason: 'kept'",
        ),
        ([_group("kept", STEP, STEP)], REPORT, f"reviewed twice: {STEP}"),
    ],
)
def test_an_unreadable_file_fails(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    groups: list[dict[str, object]],
    report: str,
    message: str,
) -> None:
    """A run that could not read its input must not look like a clean one."""
    assert _run(tmp_path, capsys, groups, report) == (1, f"FAIL: {message}\n")


def test_the_record_of_the_repository_is_valid() -> None:
    """Each group names its day, and its findings stand in order."""
    text = triage.RECORD.read_text(encoding="utf-8")
    assert triage.reviewed(text)
    for group in json.loads(text):
        assert set(group) == {"verdict", "reason", "reviewed", "findings"}
        assert group["findings"] == sorted(group["findings"])
