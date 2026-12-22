# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — expiring pip-audit suppressions

"""Every ``--ignore-vuln`` in the security workflow is named and expires.

SECURITY.md (Dependency Security) allows a pip-audit suppression only while no
fixed release exists, with an inline comment naming the package, the reason and
a review-by date. These tests make that date binding: the suite fails once it
has passed, so a suppression cannot outlive its review unnoticed, the same way
the npm exception gate refuses an expired exception.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "ci-security-assurance.yml"

_IGNORED = re.compile(r"--ignore-vuln\s+(\S+)")
_REVIEW_BY = re.compile(r"[Rr]eview\s+by\s*(?:\n\s*#\s*)?(\d{4}-\d{2}-\d{2})")


def suppressions(text: str) -> tuple[set[str], list[dt.date], str]:
    """Return the ignored IDs, review-by dates and comment text of a workflow."""
    ignored = set(_IGNORED.findall(text))
    comments = "\n".join(
        line.strip() for line in text.splitlines() if line.strip().startswith("#")
    )
    dates = [dt.date.fromisoformat(value) for value in _REVIEW_BY.findall(text)]
    return ignored, dates, comments


def review_dates(text: str) -> dict[str, dt.date]:
    """Return the review-by date of each ignored ID.

    Every suppression has its own comment paragraph, which names its IDs and
    gives one date; an empty comment line or any other line ends a paragraph.
    An ID without such a paragraph is missing from the result.
    """
    paragraphs: list[list[str]] = [[]]
    for line in text.splitlines():
        words = line.strip()
        if words.startswith("#") and words.strip("# "):
            paragraphs[-1].append(words)
        else:
            paragraphs.append([])
    found: dict[str, dt.date] = {}
    ignored = set(_IGNORED.findall(text))
    for paragraph in ("\n".join(lines) for lines in paragraphs):
        dates = [dt.date.fromisoformat(day) for day in _REVIEW_BY.findall(paragraph)]
        if len(dates) == 1:
            named = ignored & set(re.findall(r"[A-Za-z0-9-]+", paragraph))
            found.update(dict.fromkeys(named, dates[0]))
    return found


def expired(dates: list[dt.date], today: dt.date) -> bool:
    """Return ``True`` when any review-by date lies before ``today``."""
    return any(date < today for date in dates)


def test_every_suppression_is_named_and_dated() -> None:
    ignored, dates, comments = suppressions(WORKFLOW.read_text(encoding="utf-8"))
    if not ignored:
        return
    assert dates, "a pip-audit suppression needs an inline review-by date"
    for identifier in sorted(ignored):
        assert identifier in comments, f"{identifier} is ignored but not named"


def test_every_suppression_has_its_own_review_by_date() -> None:
    """A second suppression cannot borrow the date of the first."""
    text = WORKFLOW.read_text(encoding="utf-8")
    assert set(review_dates(text)) == suppressions(text)[0]


def test_no_suppression_outlives_its_review_by_date() -> None:
    ignored, dates, _ = suppressions(WORKFLOW.read_text(encoding="utf-8"))
    today = dt.datetime.now(dt.UTC).date()
    assert not (ignored and expired(dates, today)), (
        f"pip-audit suppressions {sorted(ignored)} passed their review-by date: "
        "remove them or renew the review with a fresh rationale"
    )


@pytest.mark.parametrize(
    ("text", "expected_ids", "expected_dates"),
    [
        ("run: pip-audit\n", set(), []),
        (
            "      # review by\n      # 2027-01-15: pkg 1.0, CVE-1.\n"
            "      - run: pip-audit --ignore-vuln CVE-1 --ignore-vuln GHSA-x\n",
            {"CVE-1", "GHSA-x"},
            [dt.date(2027, 1, 15)],
        ),
        (
            "# one suppression, review by 2026-03-01 (CVE-2)\n"
            "run: pip-audit --ignore-vuln CVE-2\n",
            {"CVE-2"},
            [dt.date(2026, 3, 1)],
        ),
    ],
)
def test_suppressions_are_read_from_the_workflow_text(
    text: str, expected_ids: set[str], expected_dates: list[dt.date]
) -> None:
    ignored, dates, _ = suppressions(text)
    assert ignored == expected_ids
    assert dates == expected_dates


def test_expiry_is_strictly_after_the_review_by_date() -> None:
    review = [dt.date(2027, 1, 15)]
    assert not expired(review, dt.date(2027, 1, 15))
    assert expired(review, dt.date(2027, 1, 16))
    assert not expired([], dt.date(2099, 1, 1))


_FLAGS = "- run: pip-audit --ignore-vuln CVE-1 --ignore-vuln CVE-2\n"


@pytest.mark.parametrize(
    ("comments", "expected"),
    [
        (
            "# Review by 2027-01-15: a, CVE-1.\n#\n# Review by 2027-01-05: b, CVE-2.\n",
            {"CVE-1": dt.date(2027, 1, 15), "CVE-2": dt.date(2027, 1, 5)},
        ),
        (
            "# review by\n# 2027-01-15: pkg, CVE-1.\n\n# other, CVE-2.\n",
            {"CVE-1": dt.date(2027, 1, 15)},
        ),
        ("# review by 2027-01-15, review by 2027-01-05: CVE-1, CVE-2.\n", {}),
        ("# review by 2027-01-15: CVE-10 and XCVE-2.\n", {}),
    ],
    ids=["one-each", "second-undated", "two-dates", "longer-ids"],
)
def test_a_review_date_belongs_to_the_paragraph_that_names_the_advisory(
    comments: str, expected: dict[str, dt.date]
) -> None:
    """Only a paragraph with one date and the exact ID dates a suppression."""
    assert review_dates(comments + _FLAGS) == expected
