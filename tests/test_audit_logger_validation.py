# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Audit logger validation contracts

"""
Validation contracts for AuditLogger path, header, step, event, and finite-array
payload boundaries.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import numpy as np
import pytest

from scpn_phase_orchestrator.exceptions import AuditError
from scpn_phase_orchestrator.runtime.audit_logger import AuditLogger
from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState

_R = TypeVar("_R")


def _call(fn: Callable[..., _R], *args: object, **kwargs: object) -> _R:
    """Call ``fn`` with arguments that are deliberately outside its types."""
    return fn(*args, **kwargs)


def test_u1_audit_logger_rejects_directory_path(tmp_path: Path) -> None:
    with pytest.raises(Exception, match="directory"):
        AuditLogger(tmp_path)


def test_u1_audit_logger_rejects_blank_event_stream_path(tmp_path: Path) -> None:
    with pytest.raises(Exception, match="event_stream path must be non-empty"):
        AuditLogger(tmp_path / "audit.jsonl", event_stream=" ")


def test_u1_audit_logger_rejects_non_path_type() -> None:
    with pytest.raises(Exception, match="str or Path"):
        _call(AuditLogger, 123)


def test_u1_audit_logger_rejects_non_path_event_stream_type(tmp_path: Path) -> None:
    with pytest.raises(Exception, match="str, Path, or None"):
        _call(AuditLogger, tmp_path / "audit.jsonl", event_stream=123)


def test_u1_audit_logger_header_rejects_non_positive_dt(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        with pytest.raises(Exception, match="finite positive real"):
            logger.log_header(n_oscillators=4, dt=0.0)
    finally:
        logger._fh.close()


def test_u1_audit_logger_header_rejects_boolean_dt(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        with pytest.raises(Exception, match="finite positive real"):
            _call(logger.log_header, n_oscillators=4, dt=True)
    finally:
        logger._fh.close()


def test_u1_audit_logger_header_rejects_non_finite_dt(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        with pytest.raises(Exception, match="finite positive real"):
            logger.log_header(n_oscillators=4, dt=float("inf"))
    finally:
        logger._fh.close()


def test_u1_audit_logger_header_rejects_boolean_n_oscillators(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        with pytest.raises(Exception, match="positive integer"):
            _call(logger.log_header, n_oscillators=True, dt=0.1)
    finally:
        logger._fh.close()


def test_u1_audit_logger_header_rejects_non_positive_n_oscillators(
    tmp_path: Path,
) -> None:
    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        with pytest.raises(Exception, match="positive integer"):
            logger.log_header(n_oscillators=0, dt=0.1)
    finally:
        logger._fh.close()


def test_u1_audit_logger_header_rejects_blank_method(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        with pytest.raises(Exception, match="non-empty string"):
            logger.log_header(n_oscillators=4, dt=0.1, method=" ")
    finally:
        logger._fh.close()


def test_u1_audit_logger_header_rejects_boolean_seed(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        with pytest.raises(Exception, match="seed must be integer or None"):
            _call(logger.log_header, n_oscillators=4, dt=0.1, seed=True)
    finally:
        logger._fh.close()


def test_u1_audit_logger_header_rejects_non_dict_binding_config(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        with pytest.raises(Exception, match="binding_config"):
            _call(logger.log_header, n_oscillators=4, dt=0.1, binding_config=["bad"])
    finally:
        logger._fh.close()


def test_u1_audit_logger_header_rejects_non_bool_amplitude_mode(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        with pytest.raises(Exception, match="amplitude_mode must be bool"):
            _call(logger.log_header, n_oscillators=4, dt=0.1, amplitude_mode=1)
    finally:
        logger._fh.close()


def test_u1_audit_logger_header_rejects_non_dict_binding_summary(
    tmp_path: Path,
) -> None:
    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        with pytest.raises(Exception, match="binding_summary"):
            _call(
                logger.log_header,
                n_oscillators=4,
                dt=0.1,
                binding_summary=["bad"],
            )
    finally:
        logger._fh.close()


def test_u1_audit_logger_log_step_rejects_negative_step(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        with pytest.raises(Exception, match="non-negative integer"):
            _call(
                logger.log_step,
                -1,
                object(),
                [],
            )
    finally:
        logger._fh.close()


def test_u1_audit_logger_log_step_rejects_boolean_step(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        with pytest.raises(Exception, match="non-negative integer"):
            _call(
                logger.log_step,
                True,
                object(),
                [],
            )
    finally:
        logger._fh.close()


def test_u1_audit_logger_log_step_rejects_non_upde_state(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        with pytest.raises(Exception, match="UPDEState"):
            _call(logger.log_step, 0, object(), [])
    finally:
        logger._fh.close()


def test_u1_audit_logger_log_step_rejects_non_action_entries(tmp_path: Path) -> None:
    from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState

    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        state = _call(
            UPDEState,
            regime_id="nominal",
            stability_proxy=0.0,
            layers=[LayerState(0.0, 0.0)],
            cross_layer_alignment=[],
        )
        with pytest.raises(Exception, match="actions\\[0\\]"):
            _call(logger.log_step, 0, state, [object()])
    finally:
        logger._fh.close()


def test_u1_audit_logger_log_step_rejects_non_list_actions(tmp_path: Path) -> None:
    from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState

    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        state = _call(
            UPDEState,
            regime_id="nominal",
            stability_proxy=0.0,
            layers=[LayerState(0.0, 0.0)],
            cross_layer_alignment=[],
        )
        with pytest.raises(Exception, match="actions must be list"):
            _call(logger.log_step, 0, state, {})
    finally:
        logger._fh.close()


def test_u1_audit_logger_log_step_rejects_non_dict_channel_runtime(
    tmp_path: Path,
) -> None:
    from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState

    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        state = _call(
            UPDEState,
            regime_id="nominal",
            stability_proxy=0.0,
            layers=[LayerState(0.0, 0.0)],
            cross_layer_alignment=[],
        )
        with pytest.raises(Exception, match="channel_runtime"):
            _call(
                logger.log_step,
                0,
                state,
                [],
                channel_runtime=["bad"],
            )
    finally:
        logger._fh.close()


def test_u1_audit_logger_log_step_rejects_non_finite_epsilon(tmp_path: Path) -> None:
    from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState

    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        state = _call(
            UPDEState,
            regime_id="nominal",
            stability_proxy=0.0,
            layers=[LayerState(0.0, 0.0)],
            cross_layer_alignment=[],
        )
        with pytest.raises(Exception, match="epsilon must be finite real"):
            logger.log_step(0, state, [], epsilon=float("inf"))
    finally:
        logger._fh.close()


def test_u1_audit_logger_log_step_rejects_boolean_epsilon(tmp_path: Path) -> None:
    from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState

    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        state = _call(
            UPDEState,
            regime_id="nominal",
            stability_proxy=0.0,
            layers=[LayerState(0.0, 0.0)],
            cross_layer_alignment=[],
        )
        with pytest.raises(Exception, match="epsilon must be finite real"):
            _call(logger.log_step, 0, state, [], epsilon=True)
    finally:
        logger._fh.close()


def test_u1_audit_logger_log_event_rejects_non_string_event_type(
    tmp_path: Path,
) -> None:
    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        with pytest.raises(Exception, match="event_type must be a non-empty string"):
            _call(logger.log_event, 1, {})
    finally:
        logger._fh.close()


def test_u1_audit_logger_log_event_rejects_boolean_event_type(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        with pytest.raises(Exception, match="event_type must be a non-empty string"):
            _call(logger.log_event, True, {})
    finally:
        logger._fh.close()


def test_u1_audit_logger_log_event_rejects_blank_event_type(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        with pytest.raises(Exception, match="event_type must be a non-empty string"):
            logger.log_event(" ", {})
    finally:
        logger._fh.close()


def test_u1_audit_logger_log_event_rejects_non_dict_data(tmp_path: Path) -> None:
    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        with pytest.raises(Exception, match="data must be dict"):
            _call(logger.log_event, "evt", ["bad"])
    finally:
        logger._fh.close()


def test_u1_audit_logger_log_step_rejects_non_finite_phases_payload(
    tmp_path: Path,
) -> None:
    from scpn_phase_orchestrator.actuation.mapper import ControlAction
    from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState

    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        state = _call(
            UPDEState,
            regime_id="nominal",
            stability_proxy=0.0,
            layers=[LayerState(0.0, 0.0)],
            cross_layer_alignment=[],
        )
        with pytest.raises(Exception, match="phases must contain only finite values"):
            logger.log_step(
                0,
                state,
                [ControlAction("K", "global", 0.1, 1.0, "u1-test")],
                phases=np.array([0.0, np.nan], dtype=float),
                omegas=np.array([1.0, 1.0], dtype=float),
                knm=np.ones((2, 2), dtype=float),
                alpha=np.zeros((2, 2), dtype=float),
            )
    finally:
        logger._fh.close()


def test_u1_audit_logger_log_step_rejects_non_finite_omegas_payload(
    tmp_path: Path,
) -> None:
    from scpn_phase_orchestrator.actuation.mapper import ControlAction
    from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState

    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        state = _call(
            UPDEState,
            regime_id="nominal",
            stability_proxy=0.0,
            layers=[LayerState(0.0, 0.0)],
            cross_layer_alignment=[],
        )
        with pytest.raises(Exception, match="omegas must contain only finite values"):
            logger.log_step(
                0,
                state,
                [ControlAction("K", "global", 0.1, 1.0, "u1-test")],
                phases=np.array([0.0, 0.1], dtype=float),
                omegas=np.array([1.0, np.inf], dtype=float),
                knm=np.ones((2, 2), dtype=float),
                alpha=np.zeros((2, 2), dtype=float),
            )
    finally:
        logger._fh.close()


def test_u1_audit_logger_log_step_rejects_non_finite_knm_payload(
    tmp_path: Path,
) -> None:
    from scpn_phase_orchestrator.actuation.mapper import ControlAction
    from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState

    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        state = _call(
            UPDEState,
            regime_id="nominal",
            stability_proxy=0.0,
            layers=[LayerState(0.0, 0.0)],
            cross_layer_alignment=[],
        )
        with pytest.raises(Exception, match="knm must contain only finite values"):
            logger.log_step(
                0,
                state,
                [ControlAction("K", "global", 0.1, 1.0, "u1-test")],
                phases=np.array([0.0, 0.1], dtype=float),
                omegas=np.array([1.0, 1.0], dtype=float),
                knm=np.array([[1.0, 0.0], [0.0, np.nan]], dtype=float),
                alpha=np.zeros((2, 2), dtype=float),
            )
    finally:
        logger._fh.close()


def test_u1_audit_logger_log_step_rejects_non_finite_alpha_payload(
    tmp_path: Path,
) -> None:
    from scpn_phase_orchestrator.actuation.mapper import ControlAction
    from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState

    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        state = _call(
            UPDEState,
            regime_id="nominal",
            stability_proxy=0.0,
            layers=[LayerState(0.0, 0.0)],
            cross_layer_alignment=[],
        )
        with pytest.raises(Exception, match="alpha must contain only finite values"):
            logger.log_step(
                0,
                state,
                [ControlAction("K", "global", 0.1, 1.0, "u1-test")],
                phases=np.array([0.0, 0.1], dtype=float),
                omegas=np.array([1.0, 1.0], dtype=float),
                knm=np.ones((2, 2), dtype=float),
                alpha=np.array([[0.0, 0.0], [0.0, np.inf]], dtype=float),
            )
    finally:
        logger._fh.close()


@pytest.mark.parametrize("value", [0, -1, True, 1.0, "1"])
def test_header_rejects_an_unusable_control_interval(
    tmp_path: Path, value: object
) -> None:
    """Only a positive integer is an interval, and nothing is written otherwise."""
    log = tmp_path / "audit.jsonl"
    with (
        AuditLogger(log) as logger,
        pytest.raises(AuditError, match="control_interval must be a positive integer"),
    ):
        _call(logger.log_header, n_oscillators=2, dt=0.1, control_interval=value)
    assert log.read_text(encoding="utf-8") == ""


@pytest.mark.parametrize("value", ["", " ", 1, True])
def test_step_rejects_an_unusable_control_regime(tmp_path: Path, value: object) -> None:
    """Only a name is a regime, and nothing is written otherwise."""
    state = UPDEState(
        layers=[LayerState(R=0.5, psi=0.0)],
        cross_layer_alignment=np.zeros((1, 1)),
        stability_proxy=0.5,
        regime_id="nominal",
    )
    log = tmp_path / "audit.jsonl"
    with (
        AuditLogger(log) as logger,
        pytest.raises(AuditError, match="control_regime must be a non-empty string"),
    ):
        _call(logger.log_step, 0, state, [], control_regime=value)
    assert log.read_text(encoding="utf-8") == ""


def test_fields_for_the_policy_are_left_out_when_unknown(tmp_path: Path) -> None:
    """A caller that knows no interval or regime records none."""
    state = UPDEState(
        layers=[LayerState(R=0.5, psi=0.0, mean_amplitude=0.7, amplitude_spread=0.1)],
        cross_layer_alignment=np.zeros((1, 1)),
        stability_proxy=0.5,
        regime_id="nominal",
        pac_max=0.3,
        boundary_violation_count=2,
    )
    log = tmp_path / "audit.jsonl"
    with AuditLogger(log) as logger:
        logger.log_header(n_oscillators=2, dt=0.1)
        logger.log_step(0, state, [])
        logger.log_header(n_oscillators=2, dt=0.1, control_interval=4)
        logger.log_step(0, state, [], control_regime="degraded")
    records = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    assert "control_interval" not in records[0]
    assert "control_regime" not in records[1]
    assert records[2]["control_interval"] == 4
    assert records[3]["control_regime"] == "degraded"
    assert records[1]["metrics"] == records[3]["metrics"]
    assert records[1]["metrics"] == {
        "mean_amplitude": 0.0,
        "pac_max": 0.3,
        "subcritical_fraction": 0.0,
        "boundary_violation_count": 2,
        "imprint_mean": 0.0,
        "layer_mean_amplitude": [0.7],
        "layer_amplitude_spread": [0.1],
    }
