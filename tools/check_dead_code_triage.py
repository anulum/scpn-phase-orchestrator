#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Triage of the unused-code report

"""Compare a vulture report with the reviewed findings.

vulture reads the sources and names what it sees nobody use. It does not see a use by
name: a lazy export, a plugin, a route of a web framework, an attribute that a caller
reads. So each finding is a question for a reader, and ``tools/dead_code_triage.json``
holds the answers: the verdict, its reason, the day and the findings it covers.

The program prints the findings without a verdict and the verdicts whose finding is
gone. Neither fails, and nothing is removed or hidden: the report still names every
finding. Only a report or a record that cannot be read fails.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path

RECORD = Path(__file__).resolve().parent / "dead_code_triage.json"
VERDICTS = ("used by name", "public interface", "kept", "to remove")
_FINDING = re.compile(r"(?P<path>.+?):\d+: (?P<what>.+) \(\d+% confidence\)")


def findings(report: str) -> list[str]:
    """Return the findings of a report without their line numbers.

    Parameters
    ----------
    report : str
        What vulture printed.

    Returns
    -------
    list[str]
        One ``path: what`` for each finding, sorted and without repetitions.

    Raises
    ------
    ValueError
        If a line is no finding.
    """
    found = set()
    for line in report.splitlines():
        match = _FINDING.fullmatch(line)
        if match is None:
            raise ValueError(f"not a finding of vulture: {line!r}")
        found.add(f"{match['path']}: {match['what']}")
    return sorted(found)


def reviewed(record: str) -> dict[str, str]:
    """Return the verdict of each reviewed finding.

    Parameters
    ----------
    record : str
        The text of the record.

    Returns
    -------
    dict[str, str]
        The verdict by finding.

    Raises
    ------
    ValueError
        If a verdict is unknown, has no reason or covers a finding twice.
    """
    verdicts: dict[str, str] = {}
    for group in json.loads(record):
        verdict = group["verdict"]
        if verdict not in VERDICTS or not group["reason"].strip():
            raise ValueError(f"unknown verdict or no reason: {verdict!r}")
        for finding in group["findings"]:
            if finding in verdicts:
                raise ValueError(f"reviewed twice: {finding}")
            verdicts[finding] = verdict
    return verdicts


def main(argv: Sequence[str] | None = None) -> int:
    """Print what the record leaves open as Markdown and return the exit status.

    Parameters
    ----------
    argv : Sequence[str] | None, optional
        The options; those of the process by default.

    Returns
    -------
    int
        0 when both files could be read, else 1.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("report", type=Path, help="the output of vulture")
    parser.add_argument("--record", type=Path, default=RECORD, help="the triage record")
    options = parser.parse_args(argv)
    try:
        found = findings(options.report.read_text("utf-8"))
        verdicts = reviewed(options.record.read_text("utf-8"))
    except ValueError as error:
        print(f"FAIL: {error}")
        return 1
    lists = {
        "Without a verdict": [item for item in found if item not in verdicts],
        "To remove": [item for item in found if verdicts.get(item) == "to remove"],
        "Reviewed, but gone": sorted(set(verdicts) - set(found)),
    }
    print(f"## Unused code: {len(found)} findings")
    for title, items in lists.items():
        print(f"\n### {title}: {len(items)}\n")
        print("\n".join(f"- `{item}`" for item in items) or "None.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
