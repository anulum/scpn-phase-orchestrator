# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Market monitor validation and fallback guards

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from scpn_phase_orchestrator.upde.market import (
    detect_regimes,
    extract_phase,
    market_order_parameter,
)
from tests.defective_native import (
    Call,
    checkout_with_own_native_files,
    outcomes,
    write_kernel,
)


class TestSeriesGuards:
    def test_extract_phase_rejects_non_coercible_series(self) -> None:
        series = np.array([["a"], ["b"]], dtype=object)
        with pytest.raises(ValueError, match="one- or two-dimensional"):
            extract_phase(series)

    def test_extract_phase_rejects_zero_channel_series(self) -> None:
        with pytest.raises(ValueError, match="at least one channel"):
            extract_phase(np.zeros((3, 0)))


class TestPhaseMatrixGuards:
    def test_order_parameter_rejects_non_coercible_phases(self) -> None:
        phases = np.array([["a", "b"], ["c", "d"]], dtype=object)
        with pytest.raises(ValueError, match=r"finite \(T, N\) array"):
            market_order_parameter(phases)


class TestSignalVectorGuards:
    def test_detect_regimes_rejects_non_coercible_signal(self) -> None:
        with pytest.raises(ValueError, match="finite one-dimensional array"):
            detect_regimes(np.array(["a", "b"], dtype=object))

    def test_detect_regimes_rejects_two_dimensional_signal(self) -> None:
        with pytest.raises(ValueError, match="must be one-dimensional"):
            detect_regimes(np.zeros((2, 2)))

    def test_detect_regimes_rejects_non_real_threshold(self) -> None:
        # A widened view lets the deliberately ill-typed threshold reach validation.
        unchecked_detect: Callable[..., object] = detect_regimes
        with pytest.raises(ValueError, match="sync_threshold must be a finite real"):
            unchecked_detect(np.array([0.5, 0.6]), sync_threshold="high")


def test_regimes_with_a_kernel_that_does_not_know_them(tmp_path: Path) -> None:
    root = checkout_with_own_native_files(tmp_path)
    write_kernel(root, "")
    thresholds: dict[str, object] = {"sync_threshold": 0.7, "desync_threshold": 0.3}
    call = Call("", "upde.market:detect_regimes", [[0.1, 0.5, 0.9]], thresholds)
    assert outcomes(root, [call]) == [[0, 1, 2]]
