# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — scaffold CLI contract tests

from __future__ import annotations

import json
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from scpn_phase_orchestrator.runtime.cli import main
from scpn_phase_orchestrator.runtime.cli import scaffold as scaffold_mod


def _heartbeat_csv(rows: tuple[tuple[float, float], ...]) -> str:
    lines = ["rr_ms,hr_bpm"]
    lines.extend(f"{rr_ms},{hr_bpm}" for rr_ms, hr_bpm in rows)
    return "\n".join(lines) + "\n"


def test_scaffold_llm_requires_description_before_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(main, ["scaffold", "traffic_grid", "--llm"])

    assert result.exit_code != 0
    assert "--description is required with --llm" in result.output
    assert not (tmp_path / "domainpacks" / "traffic_grid").exists()


def test_scaffold_llm_wraps_invalid_offline_provider_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    response_path = tmp_path / "response.json"
    response_path.write_text(
        json.dumps({"name": "traffic_grid", "oscillators": []}),
        encoding="utf-8",
    )

    result = CliRunner().invoke(
        main,
        [
            "scaffold",
            "traffic_grid",
            "--llm",
            "--description",
            "traffic signals and queue pressure",
            "--llm-response-json",
            str(response_path),
        ],
    )

    assert result.exit_code != 0
    assert "at least one oscillator" in result.output
    assert not (tmp_path / "domainpacks" / "traffic_grid").exists()


def test_real_data_demo_rejects_invalid_controls() -> None:
    with pytest.raises(click.BadParameter, match="steps must be positive"):
        scaffold_mod._run_real_data_demo(
            dataset="heartbeat.csv",
            target="coherence",
            steps=0,
            port=8000,
        )

    with pytest.raises(click.BadParameter, match="only target=coherence"):
        scaffold_mod._run_real_data_demo(
            dataset="heartbeat.csv",
            target="phase",
            steps=1,
            port=8000,
        )


def test_real_data_demo_reads_a_local_dataset(tmp_path: Path) -> None:
    """A path to an existing file is read and named as the source."""
    csv_path = tmp_path / "recording.csv"
    rows = "".join(f"{n / 10},{800 + n % 7}\n" for n in range(32))
    csv_path.write_text("time,rr_ms\n" + rows, encoding="utf-8")
    result = CliRunner().invoke(main, ["demo", "--dataset", str(csv_path)])
    assert result.exit_code == 0, result.output
    assert f"  Source: {csv_path}\n" in result.output
    assert "  Rows used: 32\n" in result.output


@pytest.mark.parametrize(
    "content",
    [b"", b"time,rr_ms\n", b"rr_ms\n800\n810\n", b"time,rr_ms\n0,x\n", b"\xff\xfe"],
    ids=["empty", "no-samples", "no-time", "not-numeric", "not-utf-8"],
)
def test_real_data_demo_says_what_a_dataset_needs(
    tmp_path: Path, content: bytes
) -> None:
    """A file that is no usable dataset ends with a message, not a traceback."""
    csv_path = tmp_path / "recording.csv"
    csv_path.write_bytes(content)
    result = CliRunner().invoke(main, ["demo", "--dataset", str(csv_path)])
    assert result.exit_code == 1
    assert "Error: demo dataset must be UTF-8 CSV with a header" in result.output


def test_load_demo_dataset_rejects_unknown_dataset() -> None:
    with pytest.raises(click.BadParameter, match="dataset must be heartbeat.csv"):
        scaffold_mod._load_demo_dataset("missing.csv")


def test_normalise_heartbeat_csv_limits_rows_and_writes_time_column() -> None:
    normalised = scaffold_mod._normalise_heartbeat_csv(
        _heartbeat_csv(
            (
                (800.0, 75.0),
                (810.0, 74.0),
                (790.0, 76.0),
                (805.0, 75.5),
            )
        ),
        max_rows=3,
    )

    assert normalised.splitlines() == [
        "time,rr_ms,hr_bpm",
        "0.000000,800,75",
        "0.800000,810,74",
        "1.600000,790,76",
    ]


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("time,value\n0,1\n", "must include rr_ms and hr_bpm"),
        (_heartbeat_csv(((800.0, 75.0), (810.0, 74.0))), "at least 3 rows"),
        (_heartbeat_csv(((0.0, 75.0), (0.0, 74.0), (0.0, 76.0))), "invalid RR"),
    ],
)
def test_normalise_heartbeat_csv_rejects_malformed_payloads(
    raw: str,
    match: str,
) -> None:
    with pytest.raises(click.ClickException, match=match):
        scaffold_mod._normalise_heartbeat_csv(raw, max_rows=256)


@pytest.mark.parametrize(
    ("value", "match"),
    [
        (None, "non-numeric rr_ms"),
        ("not-a-number", "non-numeric rr_ms"),
        ("nan", "non-finite rr_ms"),
    ],
)
def test_finite_csv_float_rejects_invalid_fields(value: object, match: str) -> None:
    with pytest.raises(click.ClickException, match=match):
        scaffold_mod._finite_csv_float(value, "rr_ms")


def test_contained_domainpack_spec_rejects_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "domainpacks"
    outside = tmp_path / "outside"
    outside.mkdir(parents=True)
    root.mkdir()
    (root / "escape").symlink_to(outside, target_is_directory=True)

    with pytest.raises(click.BadParameter, match="outside domainpack root"):
        scaffold_mod._contained_domainpack_spec(root, "escape")
