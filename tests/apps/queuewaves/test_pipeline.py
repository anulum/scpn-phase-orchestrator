# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — QueueWaves pipeline tests

from __future__ import annotations

import itertools
from typing import Any, get_type_hints

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_phase_orchestrator.apps.queuewaves.config import (
    QueueWavesConfig,
    ServerConfig,
    ServiceDef,
    ThresholdConfig,
)
from scpn_phase_orchestrator.apps.queuewaves.pipeline import (
    PhaseComputePipeline,
    PipelineSnapshot,
)
from tests.queuewaves_signals import common_bursts, slow_noise
from tests.typing_contracts import assert_precise_ndarray_hint

FloatArray = NDArray[np.float64]


def test_pipeline_tick_returns_snapshot(minimal_config: QueueWavesConfig) -> None:
    pipe = PhaseComputePipeline(minimal_config)
    rng = np.random.default_rng(0)
    buffers = {svc.name: rng.standard_normal(16) for svc in minimal_config.services}
    snap = pipe.tick(buffers)
    assert isinstance(snap, PipelineSnapshot)
    assert snap.tick == 1
    assert 0.0 <= snap.r_good <= 1.0
    assert 0.0 <= snap.r_bad <= 1.0
    assert snap.regime in ("nominal", "degraded", "critical", "recovery")


def test_pipeline_accumulates_ticks(minimal_config: QueueWavesConfig) -> None:
    pipe = PhaseComputePipeline(minimal_config)
    rng = np.random.default_rng(1)
    buffers = {svc.name: rng.standard_normal(16) for svc in minimal_config.services}
    for _ in range(5):
        snap = pipe.tick(buffers)
    assert snap.tick == 5
    assert pipe.tick_count == 5


def test_pipeline_snapshot_to_dict(minimal_config: QueueWavesConfig) -> None:
    pipe = PhaseComputePipeline(minimal_config)
    rng = np.random.default_rng(2)
    buffers = {svc.name: rng.standard_normal(16) for svc in minimal_config.services}
    snap = pipe.tick(buffers)
    d = snap.to_dict()
    assert "r_good" in d
    assert "r_bad" in d
    assert "services" in d
    assert isinstance(d["plv_matrix"], list)


def test_pipeline_services_in_snapshot(minimal_config: QueueWavesConfig) -> None:
    pipe = PhaseComputePipeline(minimal_config)
    rng = np.random.default_rng(3)
    buffers = {svc.name: rng.standard_normal(16) for svc in minimal_config.services}
    snap = pipe.tick(buffers)
    names = {s.name for s in snap.services}
    assert "svc-a" in names
    assert "throughput" in names


def test_pipeline_empty_buffers_still_ticks(minimal_config: QueueWavesConfig) -> None:
    pipe = PhaseComputePipeline(minimal_config)
    snap = pipe.tick({})
    assert snap.tick == 1


def test_pipeline_single_micro_layer_produces_zero_r_good(
    minimal_config: QueueWavesConfig,
) -> None:
    cfg = QueueWavesConfig(
        prometheus_url=minimal_config.prometheus_url,
        services=[ServiceDef(name="svc-a", promql="up", layer="micro")],
        scrape_interval_s=minimal_config.scrape_interval_s,
        buffer_length=minimal_config.buffer_length,
        thresholds=minimal_config.thresholds,
        coupling=minimal_config.coupling,
        alert_sinks=minimal_config.alert_sinks,
        server=ServerConfig(port=0),
        security=minimal_config.security,
    )
    pipe = PhaseComputePipeline(cfg)
    rng = np.random.default_rng(6)
    buffers = {"svc-a": rng.standard_normal(16)}
    snap = pipe.tick(buffers)

    assert snap.r_good == 0.0
    assert snap.plv_matrix == [[0.0]]


def test_pipeline_single_macro_layer_produces_zero_r_bad(
    minimal_config: QueueWavesConfig,
) -> None:
    cfg = QueueWavesConfig(
        prometheus_url=minimal_config.prometheus_url,
        services=[ServiceDef(name="svc-a", promql="up", layer="macro")],
        scrape_interval_s=minimal_config.scrape_interval_s,
        buffer_length=minimal_config.buffer_length,
        thresholds=minimal_config.thresholds,
        coupling=minimal_config.coupling,
        alert_sinks=minimal_config.alert_sinks,
        server=ServerConfig(port=0),
        security=minimal_config.security,
    )
    pipe = PhaseComputePipeline(cfg)
    rng = np.random.default_rng(7)
    buffers = {"svc-a": rng.standard_normal(16)}
    snap = pipe.tick(buffers)

    assert snap.r_bad == 0.0
    assert snap.r_good >= 0.0


def test_pipeline_plv_matrix_shape(minimal_config: QueueWavesConfig) -> None:
    pipe = PhaseComputePipeline(minimal_config)
    rng = np.random.default_rng(4)
    buffers = {svc.name: rng.standard_normal(16) for svc in minimal_config.services}
    snap = pipe.tick(buffers)
    n_layers = len({svc.layer for svc in minimal_config.services})
    assert len(snap.plv_matrix) == n_layers
    for row in snap.plv_matrix:
        assert len(row) == n_layers


def test_pipeline_regime_property(minimal_config: QueueWavesConfig) -> None:
    pipe = PhaseComputePipeline(minimal_config)
    assert pipe.regime in ("nominal", "degraded", "critical", "recovery")


def test_pipeline_imprint_levels_property(minimal_config: QueueWavesConfig) -> None:
    pipe = PhaseComputePipeline(minimal_config)
    levels = pipe.imprint_levels
    assert levels.shape == (len(minimal_config.services),)
    np.testing.assert_allclose(levels, 0.0)


def _config(micro: int = 4, **changes: Any) -> QueueWavesConfig:
    services = [ServiceDef(f"svc-{k}", "up", "micro") for k in range(micro)]
    services += [
        ServiceDef("gateway", "up", "meso"),
        ServiceDef("total", "up", "macro"),
    ]
    return QueueWavesConfig("http://localhost:9090", services, **changes)


def _by_name(cfg: QueueWavesConfig, signals: FloatArray) -> dict[str, FloatArray]:
    names = [svc.name for svc in cfg.services]
    return dict(zip(names, signals, strict=True))


def _storm(cfg: QueueWavesConfig, seed: int = 0) -> dict[str, FloatArray]:
    """Return common bursts of the micro services beside two independent ones."""
    rng = np.random.default_rng(seed)
    micro = common_bursts(rng, len(cfg.services) - 2, 64)
    return _by_name(cfg, np.concatenate([micro, slow_noise(rng, 2, 64, 0.8)]))


def _calm(cfg: QueueWavesConfig, seed: int = 0) -> dict[str, FloatArray]:
    noise = slow_noise(np.random.default_rng(seed), len(cfg.services), 64, 0.5)
    return _by_name(cfg, noise)


def test_a_storm_is_measured_on_the_signals_of_one_window() -> None:
    cfg = _config()
    snap = PhaseComputePipeline(cfg).tick(_storm(cfg))
    assert snap.r_bad > max(0.7, snap.r_bad_limit)
    assert snap.r_good < 0.5
    assert snap.layer_states[0]["R"] == snap.r_bad
    assert [state["R"] for state in snap.layer_states[1:]] == [0.0, 0.0]
    assert snap.regime == "critical"
    by_name = {service.name: service for service in snap.services}
    assert all(by_name[f"svc-{k}"].coherence > 0.6 for k in range(4))
    assert by_name["gateway"].coherence == by_name["total"].coherence == 0.0


def test_calm_services_are_nominal_and_change_nothing() -> None:
    cfg = _config()
    pipe = PhaseComputePipeline(cfg)
    snaps = [pipe.tick(_calm(cfg, seed)) for seed in range(20)]
    assert {snap.regime for snap in snaps} == {"nominal"}
    assert all(snap.actions == [] for snap in snaps)
    np.testing.assert_array_equal(pipe.imprint_levels, 0.0)


def test_a_threshold_below_chance_reports_no_storm() -> None:
    """Agreement that independent services reach does not cross a boundary."""
    cfg = _config(2, thresholds=ThresholdConfig(r_bad_warn=0.01, r_bad_critical=0.02))
    snaps = [PhaseComputePipeline(cfg).tick(_calm(cfg, seed)) for seed in range(30)]
    by_chance = [snap for snap in snaps if snap.r_bad > 0.02]
    assert len(by_chance) > 5
    assert all(snap.boundary_violations == [] for snap in by_chance)
    bare = _config(
        2,
        thresholds=ThresholdConfig(
            r_bad_warn=0.01, r_bad_critical=0.02, chance_sigma=0.0
        ),
    )
    storms = [PhaseComputePipeline(bare).tick(_calm(bare, seed)) for seed in range(30)]
    assert sum(snap.regime == "critical" for snap in storms) == len(by_chance)


def test_the_regime_calms_through_recovery() -> None:
    cfg = _config()
    pipe = PhaseComputePipeline(cfg)
    regimes = [pipe.tick(_storm(cfg)).regime]
    regimes += [pipe.tick(_calm(cfg)).regime for _ in range(25)]
    order = [regimes[0]] + [b for a, b in itertools.pairwise(regimes) if a != b]
    assert order == ["critical", "recovery", "nominal"]


def test_a_warning_is_degraded_from_above_and_recovery_from_below() -> None:
    warn_only = ThresholdConfig(r_bad_warn=0.5, r_bad_critical=1.0)
    cfg = _config(thresholds=warn_only)
    pipe = PhaseComputePipeline(cfg)
    assert [pipe.tick(_storm(cfg)).regime for _ in range(12)][-1] == "degraded"
    level = pipe.tick(_storm(cfg)).r_bad
    both = _config(
        thresholds=ThresholdConfig(r_bad_warn=0.5, r_bad_critical=level + 0.02)
    )
    pipe = PhaseComputePipeline(both)
    wave = np.sin(0.35 * np.arange(64)) + np.sin(0.8 * np.arange(64))
    alike = _by_name(both, np.tile(wave, (6, 1)))
    assert pipe.tick(alike).regime == "critical"
    assert [pipe.tick(_storm(both)).regime for _ in range(12)][-1] == "recovery"


def test_proposals_loosen_and_never_tighten_the_services() -> None:
    cfg = _config()
    critical = PhaseComputePipeline(cfg).tick(_storm(cfg))
    assert critical.actions == [
        {"knob": "zeta", "scope": "global", "value": 0.1},
        {"knob": "K", "scope": "layer_0", "value": -0.03},
    ]
    warn_only = _config(thresholds=ThresholdConfig(r_bad_critical=1.0))
    pipe = PhaseComputePipeline(warn_only)
    snaps = [pipe.tick(_storm(warn_only)) for _ in range(12)]
    assert snaps[-1].regime == "degraded"
    assert snaps[-1].actions == [{"knob": "K", "scope": "layer_0", "value": -0.03}]


def test_the_imprint_names_the_services_of_a_long_storm() -> None:
    """It passes the default threshold within a window and fades afterwards."""
    cfg = _config()
    pipe = PhaseComputePipeline(cfg)
    signals = _storm(cfg)
    signals["svc-3"] = slow_noise(np.random.default_rng(9), 1, 64, 0.5)[0]
    levels = []
    for _ in range(64):
        pipe.tick(signals)
        levels.append(pipe.imprint_levels.copy())
    assert levels[4].max() < cfg.thresholds.imprint_chronic < levels[-1][:3].min()
    assert levels[-1][3] < 0.5 * levels[-1][:3].min()
    np.testing.assert_array_equal(levels[-1][4:], 0.0)
    for _ in range(64):
        pipe.tick(_calm(cfg))
    np.testing.assert_allclose(pipe.imprint_levels, levels[-1] / np.e, rtol=1e-9)


def test_a_signal_that_two_layers_follow_locks_them() -> None:
    cfg = _config(3)
    rng = np.random.default_rng(3)
    followed = common_bursts(rng, 1, 64) + 0.3 * slow_noise(rng, 4, 64, 0.5)
    other = slow_noise(rng, 1, 64, 0.5)
    snap = PhaseComputePipeline(cfg).tick(
        _by_name(cfg, np.concatenate([followed, other]))
    )
    assert snap.watched_layers == snap.to_dict()["watched_layers"] == [0]
    matrix = np.array(snap.plv_matrix)
    np.testing.assert_array_equal(matrix, matrix.T)
    np.testing.assert_array_equal(np.diag(matrix), 0.0)
    assert matrix[0, 1] > cfg.thresholds.plv_cascade
    assert matrix[0, 2] < 0.5


def test_services_without_enough_data_are_named_and_left_out() -> None:
    cfg = _config()
    signals = _storm(cfg)
    signals["svc-0"] = signals["svc-0"][:15]
    signals["svc-1"] = signals["svc-1"][:31]
    del signals["total"]
    snap = PhaseComputePipeline(cfg).tick(signals)
    assert snap.missing == ["svc-0", "svc-1", "total"]
    assert [s.name for s in snap.services] == ["svc-2", "svc-3", "gateway"]
    assert snap.to_dict()["missing"] == snap.missing


def test_a_shorter_signal_is_compared_at_the_same_moments() -> None:
    cfg = _config()
    full = _storm(cfg)
    cut = {name: signal[-40:] for name, signal in full.items()}
    mixed = {**full, "svc-0": full["svc-0"][-40:]}
    first = PhaseComputePipeline(cfg).tick(cut)
    second = PhaseComputePipeline(cfg).tick(mixed)
    assert first.r_bad == second.r_bad
    assert first.services == second.services


def test_a_tick_without_watched_services_keeps_the_regime() -> None:
    cfg = _config()
    pipe = PhaseComputePipeline(cfg)
    assert pipe.tick(_storm(cfg)).regime == "critical"
    calm = _calm(cfg)
    for _ in range(12):
        snap = pipe.tick({"gateway": calm["gateway"], "total": calm["total"]})
    assert snap.regime == "critical"


def test_a_service_snapshot_reports_its_frequency_and_envelope() -> None:
    cfg = _config(2, scrape_interval_s=5.0)
    time = np.arange(64) * 5.0
    signals = _calm(cfg)
    signals["svc-0"] = 100.0 + 3.0 * np.cos(2.0 * np.pi * time / 80.0)
    service = PhaseComputePipeline(cfg).tick(signals).services[0]
    assert service.omega == pytest.approx(2.0 * np.pi / 80.0, rel=0.02)
    assert service.amplitude == pytest.approx(3.0, rel=0.05)
    assert service.phase == pytest.approx(2.0 * np.pi * 63 / 16 % (2 * np.pi), abs=0.3)


def test_pipeline_array_annotations_use_float64_ndarray() -> None:
    tick_hints = get_type_hints(PhaseComputePipeline.tick)
    imprint_levels = vars(PhaseComputePipeline)["imprint_levels"]
    assert isinstance(imprint_levels, property)
    assert imprint_levels.fget is not None
    imprint_hints = get_type_hints(imprint_levels.fget)
    assert_precise_ndarray_hint(tick_hints["buffers"])
    assert "numpy.float64" in str(tick_hints["buffers"])
    assert_precise_ndarray_hint(imprint_hints["return"])
    assert "numpy.float64" in str(imprint_hints["return"])
