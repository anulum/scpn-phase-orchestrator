# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Native accelerator files that answer wrongly

"""Run the accelerator adapters against real native files that answer wrongly.

An adapter finds its file in ``go/``, ``julia/`` or ``mojo/`` beside the ``src``
folder it was loaded from. A copy of the adapters in a scratch folder therefore
loads what lies there: a compiled library, a Julia module or a program that breaks
the contract of the backend on purpose. A module ``spo_kernel`` beside the package
takes the place of the installed Rust kernel.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "src" / "scpn_phase_orchestrator"

_PROGRAM = """
import importlib, json, os, sys
from dataclasses import fields, is_dataclass
import numpy as np


def plain(value):
    if isinstance(value, dict):
        value = tuple(value.values())
    if is_dataclass(value):
        value = tuple(getattr(value, field.name) for field in fields(value))
    if isinstance(value, complex):
        value = value.real, value.imag
    if isinstance(value, tuple):
        return [plain(item) for item in value]
    return np.asarray(value).tolist()


def found(function, geometry=()):
    module, _, name = f"scpn_phase_orchestrator.{function}".partition(":")
    call = importlib.import_module(module)
    for part in name.split("."):
        call = getattr(call, part)
        call = call(*geometry) if isinstance(call, type) else call
    return call


def argument(value):
    if isinstance(value, dict):
        return found(*value.popitem())
    return np.array(value) if isinstance(value, list) else value


seen = []
for answer, function, arguments, options, geometry, state in json.load(sys.stdin):
    os.environ["ANSWER"] = answer
    try:
        call = found(function, geometry)
        module = f"scpn_phase_orchestrator.{function.partition(':')[0]}"
        for name, value in state.items():
            setattr(sys.modules[module], name, value)
        if callable(call):
            options = {name: argument(value) for name, value in options.items()}
            call = call(*map(argument, arguments), **options)
        seen.append(plain(call))
    except (ImportError, RuntimeError, TypeError, ValueError) as refusal:
        seen.append(str(refusal))
print(json.dumps(seen))
"""

_ANSWERING_PROGRAM = """
import os, sys
if input() == "PROTOCOL":  # asked by the attention adapter before it computes
    print(2)
    raise SystemExit
if os.environ["ANSWER"] == "refusal":
    raise SystemExit("no memory")
sys.stdout.write(os.environ["ANSWER"])
"""

unix_files = pytest.mark.skipif(
    sys.platform == "win32",
    reason="the files are a Unix shared library and a script run as a program",
)


class Call(NamedTuple):
    """One call; the native file reads ``answer`` from the variable ``ANSWER``.

    A name that is not a function, such as ``AVAILABLE_BACKENDS``, gives its value.
    """

    answer: str
    function: str  # ``package.module:name`` below ``scpn_phase_orchestrator``
    arguments: list[object]
    options: Mapping[str, object] = {}
    geometry: Sequence[object] = ()  # what the class of a method is made with
    state: Mapping[str, object] = {}  # public names of the module, set to stay


def _link_except(source: Path, target: Path, name: str) -> Path:
    """Link all of ``source`` but ``name`` into ``target``; return its place there.

    ``juliapkg.json`` is left out as well. juliapkg would take the one of a scratch
    checkout for changed requirements, resolve the shared Julia project again, and do
    the same for the next interpreter without the checkout, which then prints it.
    """
    target.mkdir(parents=True)
    for entry in source.iterdir():
        if entry.name not in {name, "__pycache__", "juliapkg.json"}:
            (target / entry.name).symlink_to(entry)
    return target / name


def checkout_with_own_native_files(folder: Path) -> Path:
    """Make a checkout whose adapters are copies and whose native folders are empty.

    Parameters
    ----------
    folder : Path
        Existing scratch folder, usually from ``tmp_path_factory``.

    Returns
    -------
    Path
        Root with ``src``, ``go``, ``julia`` and ``mojo``. Its name is the one that
        ``[tool.coverage.paths]`` maps back to the real source.
    """
    root = folder / "defective-native"
    place = _link_except(SOURCE, root / "src" / SOURCE.name, "experimental")
    place = _link_except(SOURCE / "experimental", place, "accelerators")
    shutil.copytree(
        SOURCE / "experimental" / "accelerators",
        place,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for name in ("go", "julia", "mojo"):
        (root / name).mkdir()
    return root


def write_library(target: Path, source: str) -> None:
    """Compile C source to the shared library ``target`` with the system compiler.

    Parameters
    ----------
    target : Path
        File to create, such as ``go/libwinding.so`` below the checkout.
    source : str
        C source that exports the symbols of the Go library.
    """
    compiler = shutil.which("cc")
    assert compiler is not None, "the tests need a C compiler"
    subprocess.run(
        [compiler, "-shared", "-fPIC", "-o", str(target), "-x", "c", "-"],
        input=source,
        text=True,
        check=True,
        timeout=600,
    )


def write_program(target: Path) -> None:
    """Write the program ``target`` that prints ``ANSWER`` or ends with ``refusal``.

    Parameters
    ----------
    target : Path
        File to create, such as ``mojo/winding_mojo`` below the checkout.
    """
    target.write_text(f"#!{sys.executable}\n{_ANSWERING_PROGRAM}", encoding="utf-8")
    target.chmod(0o755)


def kernel_names() -> tuple[list[str], list[str]]:
    """Return the names of the functions and of the classes of the Rust kernel."""
    bindings = (
        SOURCE.parents[1] / "spo-kernel" / "crates" / "spo-ffi" / "src" / "lib.rs"
    )
    text = bindings.read_text("utf-8")
    functions = re.findall(r"wrap_pyfunction!\(\s*(?:\w+::)*(\w+)", text)
    return functions, re.findall(r"add_class::<(\w+)>", text)


def write_kernel(root: Path, source: str) -> None:
    """Write the module ``spo_kernel`` that the checkout ``root`` loads first.

    Parameters
    ----------
    root : Path
        Result of :func:`checkout_with_own_native_files`.
    source : str
        Module text with the functions of the Rust kernel that the test calls.
    """
    (root / "src" / "spo_kernel.py").write_text(source, encoding="utf-8")


def outcomes(root: Path, calls: Sequence[Call]) -> list[object]:
    """Make the calls with the package of the checkout ``root``, in one interpreter.

    Parameters
    ----------
    root : Path
        Result of :func:`checkout_with_own_native_files`.
    calls : Sequence[Call]
        The calls. A list among the arguments and options becomes an array, and a
        class that stands for its own arguments, ``{"package.module:Class": [1.0]}``,
        an object.

    Returns
    -------
    list[object]
        For every call the result as plain values, or the text of the
        ``ImportError``, ``RuntimeError``, ``TypeError`` or ``ValueError`` that it
        raised.
    """
    result = subprocess.run(
        [sys.executable, "-c", _PROGRAM],
        input=json.dumps(calls),  # Windows refuses a command line of this length
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
        env={**os.environ, "PYTHONPATH": str(root / "src")},
    )
    assert result.returncode == 0, result.stderr
    observed: list[object] = json.loads(result.stdout.strip().splitlines()[-1])
    return observed
