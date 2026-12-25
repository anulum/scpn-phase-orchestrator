# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — experimental Julia runtime probe

"""Shared Julia runtime probe for direct experimental accelerator bridges."""

from __future__ import annotations

import importlib
import sys
from typing import Any

from ._native_run import NativeRunError

__all__ = ["require_julia_main", "run_julia"]


def require_julia_main() -> Any:
    """Return the runtime-injected ``juliacall.Main`` symbol.

    Returns
    -------
    Any
        The dynamic ``juliacall.Main`` object used to include Julia side-files
        and access exported Julia modules.

    Raises
    ------
    ImportError
        Raised when ``juliacall`` is unavailable, or when it imports without
        the ``Main`` symbol required by direct Julia bridge loaders.
    """
    try:
        juliacall = importlib.import_module("juliacall")
    except ImportError:
        raise
    except Exception as exc:
        # juliacall and juliapkg report a broken Julia set-up (a missing
        # executable, an inconsistent environment) with ValueError or a bare
        # Exception; the backend is then unavailable, not the package.
        raise ImportError(
            f"juliacall could not start Julia: {type(exc).__name__}: {exc}"
        ) from exc
    main = getattr(juliacall, "Main", None)
    if main is None:
        raise ImportError("juliacall.Main unavailable; Julia runtime not initialised")
    return main


def run_julia(function: Any, *arguments: object) -> Any:
    """Call a function of a loaded Julia module.

    Parameters
    ----------
    function : Any
        The Julia function.
    *arguments : object
        Its validated arguments.

    Returns
    -------
    Any
        The unchecked answer for the output validator of the adapter.

    Raises
    ------
    NativeRunError
        If the function throws. The Julia exception is the cause.
    """
    try:
        return function(*arguments)
    except getattr(sys.modules.get("juliacall"), "JuliaError", ()) as exc:
        reason = str(exc).partition("\n")[0]
        raise NativeRunError(f"Julia {function} failed: {reason}") from exc
