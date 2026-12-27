# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — event loop of a running server

"""Tell from outside whether a server process loaded uvloop."""

from __future__ import annotations

from pathlib import Path


def loads_uvloop(pid: int) -> bool:
    """Return whether a process mapped the library of uvloop into its memory.

    Uvicorn imports uvloop only for a server that runs on it. A system without a
    process file system gives no answer and counts as not loaded.
    """
    maps = Path(f"/proc/{pid}/maps")
    return maps.exists() and "/uvloop/" in maps.read_text(encoding="utf-8")
