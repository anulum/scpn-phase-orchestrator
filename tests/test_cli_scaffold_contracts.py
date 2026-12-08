# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — scaffold CLI contract tests

from __future__ import annotations

import json
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from scpn_phase_orchestrator.runtime.cli import main
from scpn_phase_orchestrator.runtime.cli import scaffold as scaffold_mod


class _HTTPResponse:
    """Context-managed response double for scaffold dataset-download tests."""

    def __init__(self, *, payload: bytes) -> None:
        self._payload = payload

    def __enter__(self) -> _HTTPResponse:
        """Return the response itself."""

        return self

    def __exit__(self, *exc: object) -> None:
        """Record that the response was closed."""

        _Opener.closed = True

    def read(self, _size: int) -> bytes:
        """Return the configured payload regardless of requested size."""

        return self._payload


class _Opener:
    """HTTPS-only opener double that records requests and serves one status."""

    status = 200
    payload = b"ok"
    requests: list[str] = []
    closed = False

    def __init__(self) -> None:
        self.addheaders: list[tuple[str, str]] = []

    def open(self, url: str, timeout: float) -> _HTTPResponse:
        """Record the URL; raise HTTPError for a non-success status."""

        assert self.addheaders == [("User-Agent", "scpn-phase-orchestrator-demo/1")]
        assert timeout == 20
        _Opener.requests.append(url)
        if not 200 <= self.status < 300:
            raise urllib.error.HTTPError(url, self.status, "status", Message(), None)
        return _HTTPResponse(payload=self.payload)


def _https_only_opener(*, https_only: bool, follow_redirects: bool) -> _Opener:
    """Return the opener double for an HTTPS-only download without redirects."""

    assert https_only is True
    assert follow_redirects is False
    return _Opener()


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


def test_load_demo_dataset_accepts_local_paths_and_https_urls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = tmp_path / "heartbeat.csv"
    csv_text = _heartbeat_csv(((800.0, 75.0), (810.0, 74.0), (790.0, 76.0)))
    csv_path.write_text(csv_text, encoding="utf-8")

    local_text, local_source = scaffold_mod._load_demo_dataset(str(csv_path))
    assert local_text == csv_text
    assert local_source == str(csv_path)

    _Opener.status = 200
    _Opener.payload = b"remote,csv\n"
    _Opener.requests = []
    _Opener.closed = False
    monkeypatch.setattr(scaffold_mod, "http_opener", _https_only_opener)

    remote_text, remote_source = scaffold_mod._load_demo_dataset(
        "https://example.test/data.csv?run=1"
    )

    assert remote_text == "remote,csv\n"
    assert remote_source == "https://example.test/data.csv?run=1"
    assert _Opener.requests == ["https://example.test/data.csv?run=1"]
    assert _Opener.closed is True


def test_load_demo_dataset_rejects_unknown_dataset() -> None:
    with pytest.raises(click.BadParameter, match="dataset must be heartbeat.csv"):
        scaffold_mod._load_demo_dataset("missing.csv")


def test_download_text_rejects_non_https_and_bad_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(click.ClickException, match="absolute HTTPS URL"):
        scaffold_mod._download_text("http://example.test/data.csv", max_bytes=16)

    monkeypatch.setattr(scaffold_mod, "http_opener", _https_only_opener)

    _Opener.status = 503
    _Opener.payload = b"unavailable"
    with pytest.raises(click.ClickException, match="HTTP 503"):
        scaffold_mod._download_text("https://example.test/data.csv", max_bytes=16)

    _Opener.status = 200
    _Opener.payload = b"0123456789"
    with pytest.raises(click.ClickException, match="too large"):
        scaffold_mod._download_text("https://example.test/data.csv", max_bytes=4)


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
