# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator - public accelerator boundary wrapper

"""Production accelerator boundary forwarding module."""

from __future__ import annotations

from ..experimental.accelerators.monitor._embedding_mojo import (
    _ensure_exe,
    delay_embed_mojo,
    mutual_information_mojo,
    nearest_neighbor_distances_mojo,
)

__all__ = [
    "_ensure_exe",
    "delay_embed_mojo",
    "mutual_information_mojo",
    "nearest_neighbor_distances_mojo",
]
