# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Prometheus and OpenTelemetry export the same r_global

"""Both runtime exporters publish ``r_global`` as the mean layer ``R``.

The OpenTelemetry exporter set its ``spo.r_global`` gauge from
``stability_proxy``, a producer-defined quantity (a weighted mean, a
fidelity), while Prometheus published the mean layer ``R`` under the same
name. It also skipped the layer-``R`` validation Prometheus applies.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from scpn_phase_orchestrator.runtime.observability import MetricsExporter, OTelExporter
from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState
from tests.telemetry_backend import telemetry_backend


def _state(r_values: list[float], *, stability_proxy: float) -> UPDEState:
    return UPDEState(
        layers=[LayerState(R=r, psi=0.0) for r in r_values],
        cross_layer_alignment=np.eye(len(r_values)),
        stability_proxy=stability_proxy,
        regime_id="nominal",
    )


@pytest.mark.parametrize("bad_r", [math.nan, math.inf])
def test_otel_record_step_validates_layer_r_like_prometheus(bad_r: float) -> None:
    state = _state([0.4, bad_r], stability_proxy=0.9)
    with pytest.raises(ValueError, match="layer 1 R"):
        MetricsExporter().export(state, "nominal", 1.0)
    with pytest.raises(ValueError, match="layer 1 R"):
        OTelExporter().record_step(state, step_idx=0)


def test_prometheus_r_global_is_the_mean_layer_r() -> None:
    text = MetricsExporter().export(
        _state([0.2, 0.6], stability_proxy=0.97), "nominal", 1.0
    )
    assert 'spo_r_global{regime="nominal"} 0.400000' in text
    assert 'spo_stability_proxy{regime="nominal"} 0.970000' in text


def test_otel_r_global_gauge_is_the_mean_layer_r() -> None:
    backend = telemetry_backend()
    state = _state([0.2, 0.6], stability_proxy=0.97)
    OTelExporter("parity").record_step(state, step_idx=0)

    values = {
        name: [value for value, _attributes in points]
        for name, points in backend.points("parity").items()
    }
    assert values["spo.r_global"] == [pytest.approx(0.4)]
    assert values["spo.stability_proxy"] == [pytest.approx(0.97)]
    assert values["spo.steps_total"] == [1]
