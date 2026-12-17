# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — tests for the declared module-state contract

"""Every stateful source module declares its state, and the shared fixture restores it.

The governance test reads the whole source tree, so a new module cache that is not
declared fails here instead of leaking between tests in some later random order.
"""

from __future__ import annotations

import functools
import json
import subprocess
import sys
import textwrap
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_phase_orchestrator.upde import _run as run_mod
from tests.declared_state import (
    CACHES,
    HANDLES,
    SOURCE_ROOT,
    contract_violations,
    declaring_modules,
    import_declaring_modules,
    restored_caches,
)


def _violations(source: str) -> list[str]:
    return contract_violations(textwrap.dedent(source))


def test_every_source_module_declares_its_state() -> None:
    problems = [
        f"{path.relative_to(SOURCE_ROOT)}: {problem}"
        for path in sorted(SOURCE_ROOT.rglob("*.py"))
        for problem in contract_violations(path.read_text(encoding="utf-8"))
    ]
    assert problems == []


def test_the_declaring_modules_import_and_bind_what_they_declare() -> None:
    names = declaring_modules()
    assert "scpn_phase_orchestrator.upde._run" in names
    assert "scpn_phase_orchestrator.coupling.connectome" in names
    for module in import_declaring_modules(names):
        for attribute in getattr(module, CACHES):
            assert hasattr(module, attribute), (module.__name__, attribute)


def test_a_declared_cache_and_a_runtime_handle_pass() -> None:
    assert (
        _violations(
            """
            import functools
            _BACKEND_CACHE: dict[str, object] = {}
            _SEEN = set()
            _LIB = None
            _TABLE = {"a": 1}

            @functools.lru_cache(maxsize=1)
            def _load():
                return 1

            def _ensure():
                global _LIB
                _LIB = object()

            __spo_caches__: tuple[str, ...] = ("_BACKEND_CACHE", "_SEEN", "_load")
            __spo_runtime_handles__: tuple[str, ...] = ("_LIB",)
            """
        )
        == []
    )


def test_a_module_without_state_needs_no_declaration() -> None:
    assert _violations("_TABLE = {'a': 1}\n_NAMES = ('x',)\n") == []


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "_BACKEND_CACHE = None\n",
            "_BACKEND_CACHE keeps state but is not in __spo_caches__",
        ),
        ("_SEEN: set[str] = set()\n", "_SEEN keeps state but is not in __spo_caches__"),
        ("_ROWS = []\n", "_ROWS keeps state but is not in __spo_caches__"),
        ("_MAP = dict()\n", "_MAP keeps state but is not in __spo_caches__"),
        (
            "from functools import cache\n@cache\ndef f():\n    return 1\n",
            "f keeps state but is not in __spo_caches__",
        ),
        (
            "_LIB = None\ndef g():\n    global _LIB\n    _LIB = 1\n",
            "_LIB is rebound with global but is in neither __spo_caches__ nor "
            "__spo_runtime_handles__",
        ),
        (
            '__spo_caches__ = ("_ABSENT",)\n',
            "__spo_caches__ names _ABSENT, which the module does not bind",
        ),
        (
            '__spo_caches__ = ["_X"]\n_X = {}\n',
            "__spo_caches__ must be a tuple of string literals",
        ),
        (
            "__spo_runtime_handles__ = (1,)\n",
            "__spo_runtime_handles__ must be a tuple of string literals",
        ),
        (
            '_X = {}\n__spo_caches__ = ("_X",)\n__spo_caches__ = ("_X",)\n',
            "__spo_caches__ is declared twice",
        ),
        (
            '_X = {}\n__spo_caches__ = ("_X", "_X")\n',
            "__spo_caches__ names a binding twice",
        ),
        (
            '_X = {}\n__spo_caches__ = ("_X",)\n__spo_runtime_handles__ = ("_X",)\n',
            "_X is declared both a cache and a runtime handle",
        ),
    ],
)
def test_an_undeclared_or_malformed_state_is_refused(
    source: str, expected: str
) -> None:
    assert expected in _violations(source)


def test_unusual_bindings_are_not_mistaken_for_state() -> None:
    source = """
    a, b = {}, []
    obj = type("O", (), {})()
    obj.attr = {}
    _TABLE = dict(a=1)
    _ITEMS = list(range(3))

    @staticmethod
    def f():
        return 1

    @(lambda fn: fn)
    def g():
        return 2
    """
    assert _violations(source) == []


def _module(name: str) -> ModuleType:
    module = ModuleType(name)
    module.__dict__.update(
        _CACHE={"kept": 1},
        _SEEN={"a"},
        _ROWS=[1],
        _RUST=None,
        _memo=functools.lru_cache(maxsize=4)(lambda value: [value]),
    )
    module.__dict__[CACHES] = ("_CACHE", "_SEEN", "_ROWS", "_RUST", "_memo")
    module.__dict__[HANDLES] = ()
    return module


def test_restore_undoes_contents_rebinding_and_memo() -> None:
    module = _module("declared_state_probe")
    cache, seen, rows, memo = module._CACHE, module._SEEN, module._ROWS, module._memo
    first = memo(1)
    restore = restored_caches((module,))
    next(restore)
    cache["stand-in"] = 2
    seen.add("b")
    rows.append(2)
    module.__dict__["_RUST"] = object()
    module.__dict__["_CACHE"] = {}
    with pytest.raises(StopIteration):
        next(restore)
    assert module._CACHE is cache and cache == {"kept": 1}
    assert seen == {"a"} and rows == [1] and module._RUST is None
    assert memo(1) is not first


def test_restore_reads_the_module_bound_in_sys_modules() -> None:
    stale = _module("declared_state_swap")
    current = _module("declared_state_swap")
    sys.modules["declared_state_swap"] = current
    try:
        restore = restored_caches((stale,))
        next(restore)
        current._CACHE["leak"] = 1
        with pytest.raises(StopIteration):
            next(restore)
    finally:
        del sys.modules["declared_state_swap"]
    assert current._CACHE == {"kept": 1}


def test_restore_runs_when_the_test_body_fails() -> None:
    module = _module("declared_state_failure")
    restore = restored_caches((module,))
    next(restore)
    module._CACHE["leak"] = 1
    with pytest.raises(RuntimeError):
        restore.throw(RuntimeError("test body failed"))
    assert module._CACHE == {"kept": 1}


def _stand_in(*args: object) -> NDArray[np.float64]:
    return np.zeros(len(args))


def test_the_shared_fixture_restores_a_real_backend_cache() -> None:
    restore = restored_caches((run_mod,))
    next(restore)
    run_mod._BACKEND_CACHE["stand-in"] = _stand_in
    with pytest.raises(StopIteration):
        next(restore)
    assert "stand-in" not in run_mod._BACKEND_CACHE


def test_declaring_modules_reads_a_package_init(tmp_path: Path) -> None:
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text(
        '_C = {}\n__spo_caches__ = ("_C",)\n', encoding="utf-8"
    )
    (package / "plain.py").write_text("X = 1\n", encoding="utf-8")
    assert declaring_modules(tmp_path) == ("pkg",)


def _handle_module(name: str, handle: object) -> ModuleType:
    module = ModuleType(name)
    module.__dict__["_LIB"] = handle
    module.__dict__[CACHES] = ()
    module.__dict__[HANDLES] = ("_LIB",)
    return module


def test_a_loaded_handle_a_test_rebinds_is_bound_back() -> None:
    loaded = object()
    module = _handle_module("declared_state_handle", loaded)
    sys.modules["declared_state_handle"] = module
    try:
        restore = restored_caches((), ("declared_state_handle",))
        next(restore)
        module.__dict__["_LIB"] = object()
        with pytest.raises(StopIteration):
            next(restore)
    finally:
        del sys.modules["declared_state_handle"]
    assert module._LIB is loaded


def test_a_first_load_and_an_unimported_module_are_left_alone() -> None:
    module = _handle_module("declared_state_first_load", None)
    sys.modules["declared_state_first_load"] = module
    try:
        restore = restored_caches(
            (), ("declared_state_first_load", "declared_state_absent")
        )
        next(restore)
        loaded = object()
        module.__dict__["_LIB"] = loaded
        with pytest.raises(StopIteration):
            next(restore)
    finally:
        del sys.modules["declared_state_first_load"]
    assert module._LIB is loaded
    assert "declared_state_absent" not in sys.modules


def test_the_shared_fixture_keeps_a_real_first_load_of_a_runtime_handle() -> None:
    """In a fresh interpreter, matplotlib loaded during a test stays loaded after it."""
    program = """
import json
from tests.declared_state import restored_caches
import scpn_phase_orchestrator.reporting.plots as plots
assert plots._plt is None
restore = restored_caches((), ("scpn_phase_orchestrator.reporting.plots",))
next(restore)
loaded = plots._require_matplotlib()[0]
try:
    next(restore)
except StopIteration:
    pass
print(json.dumps({"kept": plots._plt is loaded}))
"""
    result = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        cwd=SOURCE_ROOT.parent,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == {"kept": True}


def test_handle_modules_are_found_by_their_marker() -> None:
    names = declaring_modules(marker=HANDLES)
    assert "scpn_phase_orchestrator.reporting.plots" in names
    assert "scpn_phase_orchestrator.upde._run" not in names
