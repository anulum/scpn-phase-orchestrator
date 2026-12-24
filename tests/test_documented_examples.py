# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — the Python examples of the documentation

"""Every documented call of the package exists and takes the given arguments.

Forty-eight calls and imports in seventeen pages named functions, methods or
arguments that the package does not have, among them the first quick start. The
examples were never compared with the code. A block that is not valid Python is
taken for the listing of a signature; it must not import anything.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import re
import runpy
from collections.abc import Iterator
from pathlib import Path

import pytest

_ROOT = Path(__file__).parents[1]
_PACKAGE = "scpn_phase_orchestrator"
_BLOCK = re.compile(r"^```(?:python|py)\n(.*?)^```$", re.MULTILINE | re.DOTALL)
_PAGES = sorted(
    page.relative_to(_ROOT).as_posix()
    for page in [*(_ROOT / "docs").rglob("*.md"), _ROOT / "README.md"]
    if "internal" not in page.relative_to(_ROOT).parts
    and _BLOCK.search(page.read_text(encoding="utf-8"))
)


def _load(module: str, name: str | None = None) -> object:
    """Return what an import statement binds, or ``None`` without its extra.

    A page may import a part of the package whose optional dependency is not
    installed. Its calls are then compared where the dependency is present.
    """
    try:
        owner = importlib.import_module(module)
        if name is None:
            return owner
        try:
            return getattr(owner, name)
        except AttributeError as error:
            if isinstance(error.__cause__, ImportError):  # ``nn`` without JAX
                raise error.__cause__ from None
        return importlib.import_module(f"{module}.{name}")
    except ImportError as error:
        if (error.name or "").startswith(_PACKAGE):
            raise
        return None


def _refusal(target: object, call: ast.Call, *, bound: bool = False) -> str | None:
    """Return why ``target`` does not take the arguments of ``call``."""
    if not callable(target):
        return None
    if any(keyword.arg is None for keyword in call.keywords) or any(
        isinstance(argument, ast.Starred)
        or (isinstance(argument, ast.Constant) and argument.value is ...)
        for argument in call.args
    ):
        return None
    try:
        signature = inspect.signature(target)
    except ValueError:  # some compiled callables carry no signature
        return None
    positional = [None] * (len(call.args) + int(bound))
    named = {keyword.arg: None for keyword in call.keywords if keyword.arg}
    try:
        signature.bind(*positional, **named)
    except TypeError as reason:
        return str(reason)
    return None


class _Names:
    """What the names of a page stand for, as far as the package defines them."""

    def __init__(self) -> None:
        self.imported: dict[str, object] = {}
        self.instances: dict[str, type] = {}

    def read(self, tree: ast.Module) -> Iterator[str]:
        """Add the imports and constructed objects, yield imports that fail."""
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] == _PACKAGE:
                    for name in node.names:
                        try:
                            value = _load(node.module, name.name)
                        except ImportError:
                            yield f"{node.module}.{name.name} does not exist"
                            continue
                        self.imported[name.asname or name.name] = value
            elif isinstance(node, ast.Import):
                for name in node.names:
                    if name.name.split(".")[0] == _PACKAGE:
                        self.imported[name.asname or name.name] = _load(name.name)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
                continue
            function = node.value.func
            made = (
                self.imported.get(function.id)
                if isinstance(function, ast.Name)
                else None
            )
            for target in node.targets:
                if isinstance(target, ast.Name):
                    self.instances.pop(target.id, None)
                    if inspect.isclass(made):
                        self.instances[target.id] = made

    def faults(self, tree: ast.Module) -> Iterator[str]:
        """Yield the calls of a block that the package refuses."""
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            function = node.func
            if isinstance(function, ast.Name) and function.id in self.imported:
                reason = _refusal(self.imported[function.id], node)
                if reason:
                    yield f"{function.id}: {reason}"
            elif isinstance(function, ast.Attribute) and isinstance(
                function.value, ast.Name
            ):
                yield from self._method_faults(function.value.id, function.attr, node)

    def _method_faults(self, owner: str, name: str, call: ast.Call) -> Iterator[str]:
        made = self.instances.get(owner)
        target = made or self.imported.get(owner)
        if not (inspect.isclass(target) or inspect.ismodule(target)):
            return
        if not hasattr(target, name):
            if name not in getattr(target, "__annotations__", {}):
                yield f"{owner}.{name} does not exist"
            return
        found = inspect.getattr_static(target, name)
        method = made is not None and not isinstance(found, classmethod | staticmethod)
        reason = _refusal(getattr(target, name), call, bound=method)
        if reason:
            yield f"{owner}.{name}: {reason}"


def _faults(text: str) -> list[str]:
    """Return the faults of all blocks of a page, with the line of the block."""
    names = _Names()
    found = []
    for block in _BLOCK.finditer(text):
        line = text[: block.start()].count("\n") + 1
        try:
            tree = ast.parse(block.group(1))
        except SyntaxError as error:
            if re.search(r"^\s*(?:from|import) ", block.group(1), re.MULTILINE):
                found.append(f"line {line}: {error.msg}")
            continue
        for fault in [*names.read(tree), *names.faults(tree)]:
            found.append(f"line {line}: {fault}")
    return found


@pytest.mark.parametrize("page", _PAGES)
def test_documented_calls_exist(page: str) -> None:
    """The names, methods and arguments of the examples exist."""
    assert _faults((_ROOT / page).read_text(encoding="utf-8")) == []


@pytest.mark.parametrize(
    ("example", "fault"),
    [
        ("UPDEEngine(n=8)", "missing a required argument: 'n_oscillators'"),
        ("UPDEEngine(8, 0.01, speed=1)", "unexpected keyword argument 'speed'"),
        ("engine = UPDEEngine(8, 0.01)\nengine.walk()", "engine.walk does not exist"),
        ("engine = UPDEEngine(8, 0.01)\nengine.step()", "required argument: 'phases'"),
        ("from scpn_phase_orchestrator import Nothing", "Nothing does not exist"),
        ("import )", "line 1: "),
    ],
)
def test_a_wrong_example_is_found(example: str, fault: str) -> None:
    """The comparison reports each kind of fault that the pages had."""
    source = f"from {_PACKAGE} import UPDEEngine\n{example}\n"
    (found,) = _faults(f"```python\n{source}```\n")
    assert fault in found


@pytest.mark.parametrize(
    ("page", "start", "count"),
    [
        ("docs/getting-started/start_here.md", "CouplingBuilder().build", 1),
        ("docs/concepts/oscillators_PIS.md", "extract_initial_phases", 1),
        ("docs/guide/advanced_dynamics.md", "VariationalPredictor", 1),
        ("docs/guide/advanced_dynamics.md", "SwarmalatorEngine", 1),
        ("docs/reference/api/distributed.md", "sender = PhaseGossipNode", 6),
        ("docs/reference/api/drivers.md", "eng = UPDEEngine", 2),
        ("docs/reference/api/ssgf_carrier.md", "coupling_cost", 1),
        ("docs/reference/api/upde_engine.md", "BoundaryDef", 1),
        ("docs/reference/api/upde_hypergraph.md", "CouplingBuilder()", 1),
        ("docs/specs/phase_contract.md", "InformationalExtractor(node_id", 1),
    ],
)
def test_the_repaired_examples_run(
    tmp_path: Path, page: str, start: str, count: int
) -> None:
    """The examples that could not run before run to their end."""
    text = (_ROOT / page).read_text(encoding="utf-8")
    blocks = _BLOCK.findall(text)
    first = next(index for index, block in enumerate(blocks) if start in block)
    script = tmp_path / "example.py"
    script.write_text("\n".join(blocks[first : first + count]), encoding="utf-8")
    runpy.run_path(str(script))
