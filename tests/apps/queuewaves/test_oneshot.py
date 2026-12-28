# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — QueueWaves one-shot check over real HTTP

"""One check asks for one window per service and answers only from complete data."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest

from scpn_phase_orchestrator.apps.queuewaves.config import (
    QueueWavesConfig,
    ServiceDef,
    ThresholdConfig,
)
from scpn_phase_orchestrator.apps.queuewaves.oneshot import (
    MissingDataError,
    check_once,
)
from tests.prometheus_range_server import prometheus_range_server


def _in_step(config: QueueWavesConfig, thresholds: ThresholdConfig) -> QueueWavesConfig:
    """Return the deployment with two services that retry on one signal."""
    return replace(
        config,
        services=[
            ServiceDef(name="svc-a", promql="retries", layer="micro"),
            ServiceDef(name="svc-b", promql="retries", layer="micro"),
            ServiceDef(name="throughput", promql="served", layer="macro"),
        ],
        thresholds=thresholds,
    )


def test_a_check_asks_once_for_the_whole_window(
    minimal_config: QueueWavesConfig,
) -> None:
    """Every service gets one range query of ``buffer_length`` points."""
    requests: list[tuple[str, dict[str, str]]] = []
    with prometheus_range_server(requests=requests) as url:
        result = asyncio.run(check_once(replace(minimal_config, prometheus_url=url)))

    assert [path for path, _ in requests] == ["/api/v1/query_range"] * 3
    asked = [params for _, params in requests]
    assert [params["query"] for params in asked] == [
        service.promql for service in minimal_config.services
    ]
    for params in asked:
        window = float(params["end"]) - float(params["start"])
        assert float(params["step"]) == minimal_config.scrape_interval_s
        assert window == pytest.approx(minimal_config.buffer_length - 1)
    assert result.snapshot.missing == []
    assert [service.name for service in result.snapshot.services] == [
        service.name for service in minimal_config.services
    ]


def test_services_in_step_are_reported_as_a_storm(
    minimal_config: QueueWavesConfig,
) -> None:
    """Two services with one signal are fully coherent, which is the storm."""
    config = _in_step(minimal_config, ThresholdConfig(chance_sigma=0.0))
    with prometheus_range_server() as url:
        result = asyncio.run(check_once(replace(config, prometheus_url=url)))

    assert result.snapshot.r_bad == pytest.approx(1.0)
    storm = result.anomalies[0]
    assert (storm.type, storm.severity) == ("retry_storm_forming", "critical")
    assert storm.value == result.snapshot.r_bad


def test_the_thresholds_of_the_deployment_decide(
    minimal_config: QueueWavesConfig,
) -> None:
    """The same storm is no anomaly for a deployment that never warns."""
    never = ThresholdConfig(
        r_bad_warn=99.0,
        r_bad_critical=99.0,
        plv_cascade=99.0,
        imprint_chronic=99.0,
        chance_sigma=0.0,
    )
    with prometheus_range_server() as url:
        config = replace(_in_step(minimal_config, never), prometheus_url=url)
        result = asyncio.run(check_once(config))

    assert result.snapshot.r_bad == pytest.approx(1.0)
    assert result.anomalies == []


def test_the_services_without_data_are_named(
    minimal_config: QueueWavesConfig,
) -> None:
    """One silent service ends the check, although the others have answered."""
    silent = frozenset({minimal_config.services[1].promql})
    with prometheus_range_server(empty_queries=silent) as url:
        config = replace(minimal_config, prometheus_url=url)
        with pytest.raises(MissingDataError, match="^not enough data for svc-b$") as e:
            asyncio.run(check_once(config))
    assert e.value.services == ["svc-b"]


def test_a_server_that_does_not_answer_leaves_every_service_without_data(
    minimal_config: QueueWavesConfig,
) -> None:
    """A refused connection is missing data for all services, never health."""
    with prometheus_range_server() as url:
        config = replace(minimal_config, prometheus_url=url)
    with pytest.raises(MissingDataError) as refused:
        asyncio.run(check_once(config))
    assert refused.value.services == [service.name for service in config.services]
