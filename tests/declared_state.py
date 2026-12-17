# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — declared module state: contract check and per-test restore

"""The module-state contract of the source tree, and its per-test restore.

A source module that keeps state between calls declares it:

- ``__spo_caches__`` names state a test may change and the next test must not see:
  backend dispatch caches, memo sets, ``functools.lru_cache`` functions. The shared
  fixture snapshots every declared cache before each test and restores it after.
- ``__spo_runtime_handles__`` names handles to a loaded foreign runtime (a Go shared
  library, a Julia module, a lazily imported plotting module). Loading one again is
  costly and gives the same handle, so a handle a test loads for the first time is kept.
  A handle that was already loaded when the test started and that the test rebinds is
  bound back afterwards. Only modules already imported when the test starts are
  snapshotted: a module a test imports first starts unloaded, so its handles are first
  loads. A stand-in set over an unloaded handle also looks like a first load, so tests
  install stand-in handles only through ``monkeypatch``.

:func:`contract_violations` reads a module's source and names every stateful
module-level binding that neither tuple declares, and every declaration that names
nothing. State it detects: a name containing ``CACHE``, an empty ``dict``/``list``/
``set`` bound at module level (filled at run time), a function decorated with
``lru_cache`` or ``cache``, and a name some function rebinds with ``global``.
"""

from __future__ import annotations

import ast
import importlib
import sys
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

CACHES = "__spo_caches__"
HANDLES = "__spo_runtime_handles__"
SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"
_MEMO_DECORATORS = frozenset({"lru_cache", "cache"})
_CONTAINER_CALLS = frozenset({"dict", "list", "set"})


def _decorator_name(node: ast.expr) -> str:
    target = node.func if isinstance(node, ast.Call) else node
    if isinstance(target, ast.Name):
        return target.id
    if isinstance(target, ast.Attribute):
        return target.attr
    return ""


def _is_empty_container(value: ast.expr | None) -> bool:
    if isinstance(value, ast.Dict):
        return not value.keys
    if isinstance(value, (ast.List, ast.Set)):
        return not value.elts
    return (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id in _CONTAINER_CALLS
        and not value.args
        and not value.keywords
    )


def _declared(node: ast.stmt) -> tuple[str, list[str] | None] | None:
    """Return ``(dunder, names)`` of a contract declaration; None names if malformed."""
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        name, value = node.target.id, node.value
    elif (
        isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
    ):
        name, value = node.targets[0].id, node.value
    else:
        return None
    if name not in (CACHES, HANDLES):
        return None
    if not isinstance(value, ast.Tuple) or not all(
        isinstance(item, ast.Constant) and isinstance(item.value, str)
        for item in value.elts
    ):
        return name, None
    return name, [
        item.value
        for item in value.elts
        if isinstance(item, ast.Constant) and isinstance(item.value, str)
    ]


def contract_violations(source: str) -> list[str]:
    """Return every breach of the module-state contract in ``source``."""
    tree = ast.parse(source)
    rebound = {
        name
        for node in ast.walk(tree)
        if isinstance(node, ast.Global)
        for name in node.names
    }
    stateful: set[str] = set()
    bound: set[str] = set()
    declarations: dict[str, list[str]] = {}
    problems: list[str] = []
    for node in tree.body:
        declaration = _declared(node)
        if declaration is not None:
            dunder, names = declaration
            if names is None:
                problems.append(f"{dunder} must be a tuple of string literals")
            elif dunder in declarations:
                problems.append(f"{dunder} is declared twice")
            else:
                declarations[dunder] = names
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            bound.add(node.name)
            if any(
                _decorator_name(item) in _MEMO_DECORATORS
                for item in node.decorator_list
            ):
                stateful.add(node.name)
            continue
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name, value = node.target.id, node.value
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            name, value = node.targets[0].id, node.value
        else:
            continue
        bound.add(name)
        if "CACHE" in name or _is_empty_container(value):
            stateful.add(name)
    caches = declarations.get(CACHES, [])
    handles = declarations.get(HANDLES, [])
    for dunder, names in ((CACHES, caches), (HANDLES, handles)):
        if len(set(names)) != len(names):
            problems.append(f"{dunder} names a binding twice")
        problems.extend(
            f"{dunder} names {name}, which the module does not bind"
            for name in names
            if name not in bound
        )
    problems.extend(
        f"{name} is declared both a cache and a runtime handle"
        for name in sorted(set(caches) & set(handles))
    )
    problems.extend(
        f"{name} keeps state but is not in {CACHES}"
        for name in sorted(stateful - set(caches))
    )
    problems.extend(
        f"{name} is rebound with global but is in neither {CACHES} nor {HANDLES}"
        for name in sorted((rebound & bound) - stateful - set(caches) - set(handles))
    )
    return problems


def declaring_modules(
    root: Path = SOURCE_ROOT, marker: str = CACHES
) -> tuple[str, ...]:
    """Return the dotted names of the source modules that declare ``marker``."""
    names = []
    for path in sorted(root.rglob("*.py")):
        if marker not in path.read_text(encoding="utf-8"):
            continue
        parts = path.relative_to(root).with_suffix("").parts
        names.append(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    return tuple(names)


@dataclass(frozen=True)
class _Saved:
    module: ModuleType
    attribute: str
    value: object
    contents: object


def _snapshot(modules: tuple[ModuleType, ...]) -> list[_Saved]:
    saved = []
    for module in modules:
        for attribute in getattr(module, CACHES):
            value = getattr(module, attribute)
            contents: object = None
            if isinstance(value, dict):
                contents = dict(value)
            elif isinstance(value, (set, list)):
                contents = value.copy()
            saved.append(_Saved(module, attribute, value, contents))
    return saved


def _restore(saved: list[_Saved]) -> None:
    for entry in saved:
        setattr(entry.module, entry.attribute, entry.value)
        value = entry.value
        if (isinstance(value, dict) and isinstance(entry.contents, dict)) or (
            isinstance(value, set) and isinstance(entry.contents, set)
        ):
            value.clear()
            value.update(entry.contents)
        elif isinstance(value, list) and isinstance(entry.contents, list):
            value[:] = entry.contents
        cache_clear = getattr(value, "cache_clear", None)
        if callable(cache_clear):
            cache_clear()


@dataclass(frozen=True)
class _Handle:
    module: ModuleType
    attribute: str
    value: object


def _snapshot_handles(names: tuple[str, ...]) -> list[_Handle]:
    """Record the loaded handles of the named modules that are already imported."""
    handles = []
    for name in names:
        module = sys.modules.get(name)
        if module is None:
            continue
        for attribute in getattr(module, HANDLES):
            value = getattr(module, attribute)
            if value is not None:
                handles.append(_Handle(module, attribute, value))
    return handles


def _restore_handles(handles: list[_Handle]) -> None:
    """Bind back every recorded handle a test rebound; first loads are not recorded."""
    for handle in handles:
        if getattr(handle.module, handle.attribute) is not handle.value:
            setattr(handle.module, handle.attribute, handle.value)


def import_declaring_modules(names: tuple[str, ...]) -> tuple[ModuleType, ...]:
    """Import every module that declares caches, so each snapshot covers all of them."""
    return tuple(importlib.import_module(name) for name in names)


def restored_caches(
    modules: tuple[ModuleType, ...],
    handle_modules: tuple[str, ...] = (),
) -> Generator[None, None, None]:
    """Snapshot the declared caches of ``modules`` and the loaded handles of the
    already imported ``handle_modules``, then restore both after the test."""
    current = tuple(sys.modules.get(module.__name__, module) for module in modules)
    saved = _snapshot(current)
    handles = _snapshot_handles(handle_modules)
    try:
        yield
    finally:
        _restore(saved)
        _restore_handles(handles)
