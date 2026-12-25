# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Tables of native functions that answer wrongly

"""Write the native files of a table of functions and check what is made of them.

A test names each native function once: how it is called, its right answer and the
answers that break its contract. This module writes the Go library, the Mojo program,
the Julia module and the Rust kernel that give these answers, makes the calls and checks
that the right answer passes and every other one is refused.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import pytest

from tests.defective_native import (
    Call,
    outcomes,
    write_kernel,
    write_library,
    write_program,
)

ALIASES = [("boolean", "real", "scalar"), ("numeric", "real")]  # what refusals name

_KERNEL = """
import os


def value(word):
    if word == "True":
        return True
    return word[1:] if word[0] == "'" else float(word)


def answer(*results):
    if os.environ["ANSWER"] == "refusal":
        raise RuntimeError("no memory")
    numbers = [value(word) for word in os.environ["ANSWER"].split()]
    parts = []
    for count in results:
        parts.append(numbers[:count] if count else numbers[0])
        del numbers[: count or 1]
    return parts[0] if len(parts) == 1 else tuple(parts)

"""


class Function(NamedTuple):
    """One native function behind three adapters, and what its files answer."""

    module: str  # of the adapters, as in ``coupling._hodge`` for ``_hodge_go``
    name: str  # without the owner, as in ``hodge_decomposition_go``
    arguments: list[object]
    symbol: str
    signature: str  # of the Go function: see ``_KINDS``; without ``o`` it returns
    results: list[int]  # how many numbers each result holds, 0 for a scalar
    julia: str  # module, and function if its name differs, as in ``PAC.pac_matrix``
    lines: str  # how the Mojo adapter begins to refuse a wrong number of them
    right: str
    wrong: Mapping[str, str]  # answer and what its refusal says
    file: str = ""  # name of the native files if it is not that of the module
    as_given: bool = True  # the numbers are checked before they become floats

    @property
    def stem(self) -> str:
        """Return the name that the native files share."""
        return self.file or self.module.partition("._")[2]


class Public(NamedTuple):
    """One public function over the functions of the kernel, or over a program."""

    function: str
    arguments: list[object]
    results: list[int]
    right: str
    wrong: Mapping[str, str]
    options: Mapping[str, object] = {}
    geometry: Sequence[object] = ()
    as_given: bool = True  # the numbers are checked before they become floats
    share: bool = False  # the first number is a share of one
    falls_back: bool = False  # on the reference when the program fails


_KINDS = {
    "o": "double *",  # one result
    "p": "const double *",
    "l": "const long long *",
    "i": "int ",
    "q": "long long ",
    "u": "unsigned long long ",
    "d": "double ",
    "z": "size_t ",
}


def _library(functions: Sequence[Function]) -> str:
    """Return C source with the Go functions of one library."""
    source = "#include <math.h>\n#include <stdlib.h>\n"
    for function in functions:
        given = [f"{_KINDS[kind]}a{i}" for i, kind in enumerate(function.signature)]
        places = [i for i, kind in enumerate(function.signature) if kind == "o"]
        source += f"{'int' if places else 'double'} {function.symbol}"
        source += f'({", ".join(given)}) {{\n  char *rest = getenv("ANSWER");\n'
        source += f"  if (rest[0] == 'r') return {'7' if places else 'NAN'};\n"
        for place, count in zip(places, function.results, strict=False):
            source += f"  for (int i = 0; i < {count or 1}; i++)"
            source += f" a{place}[i] = strtod(rest, &rest);\n"
        source += f"  return {'0' if places else 'strtod(rest, &rest)'};\n}}\n"
    return source


def _julia(functions: Sequence[Function]) -> str:
    """Return the Julia module of ``functions``; the last list takes what is left."""
    source = f"""module {functions[0].julia.partition(".")[0]}
value(word) = word == "True" ? true : parse(Float64, word)
answer() = [w[1] == '\'' ? String(w[2:end]) : value(w) for w in split(ENV["ANSWER"])]
"""
    for function in functions:
        parts, start = [], 1
        for i, count in enumerate(function.results):
            end = "end" if i == len(function.results) - 1 else start + count - 1
            place = f"answer()[{start}:{end}]" if count else f"answer()[{start}]"
            parts.append(f"identity.({place})")  # a list of numbers gets their type
            start += count or 1
        name = function.julia.partition(".")[2] or function.name
        source += f"{name}(state...) = ({', '.join(parts)})\n"
    return source + "end\n"


def write_functions(root: Path, functions: Sequence[Function]) -> None:
    """Write the library, the program and the Julia module of all ``functions``.

    Parameters
    ----------
    root : Path
        Result of :func:`tests.defective_native.checkout_with_own_native_files`.
    functions : Sequence[Function]
        The table of the test. Functions with the same file share it.
    """
    for stem in {function.stem for function in functions}:
        own = [function for function in functions if function.stem == stem]
        write_library(root / "go" / f"lib{stem}.so", _library(own))
        write_program(root / "mojo" / f"{stem}_mojo")
    write_julia_functions(root, functions)


def write_julia_functions(root: Path, functions: Sequence[Function]) -> None:
    """Write only the Julia modules of ``functions``.

    Parameters
    ----------
    root : Path
        Result of :func:`tests.defective_native.checkout_with_own_native_files`.
    functions : Sequence[Function]
        A table whose results are divided as Julia returns them.
    """
    for stem in {function.stem for function in functions}:
        own = [function for function in functions if function.stem == stem]
        (root / "julia" / f"{stem}.jl").write_text(_julia(own), "utf-8")


def write_kernel_functions(root: Path, source: str) -> None:
    """Write the kernel of ``root`` whose functions call ``answer`` with their results.

    Parameters
    ----------
    root : Path
        Result of :func:`tests.defective_native.checkout_with_own_native_files`.
    source : str
        Python text. ``answer(2, 0)`` gives a list of two numbers and one number.
    """
    write_kernel(root, _KERNEL + source)


def _changed(right: str, word: str) -> str:
    """Return the answer ``right`` with ``word`` in its first place."""
    return " ".join([word, *right.split()[1:]])


def _aliases(function: Function | Public) -> list[str]:
    """Return answers with a boolean, with a text and, for a list, one number less."""
    right = function.right
    short = [right.rpartition(" ")[0]] if function.results[-1] else []
    if not function.as_given:
        return short
    return [_changed(right, "True"), _changed(right, "'0.5"), *short]


def _numbers(value: object) -> list[float]:
    """Return all numbers of a result, which may be a tuple of nested lists."""
    if isinstance(value, list):
        return [number for item in value for number in _numbers(item)]
    assert isinstance(value, (int, float)), value
    return [value]


def _answers(
    root: Path,
    functions: Sequence[Function | Public],
    calls: Sequence[Call],
    more: Sequence[list[str]],
) -> list[tuple[str, list[object]]]:
    """Give every answer to every function, in one interpreter, and check the first.

    ``calls`` holds the call of each function without its answer, ``more`` the answers
    that follow the right one and the wrong ones. Each function comes back with the
    outcomes of these.
    """
    answers = [
        [function.right, *function.wrong, *others]
        for function, others in zip(functions, more, strict=True)
    ]
    seen = outcomes(
        root,
        [  # one number per line, as a program prints them
            call._replace(answer=answer.replace(" ", "\n"))
            for call, own in zip(calls, answers, strict=True)
            for answer in own
        ],
    )
    rest = []
    for function, call, own in zip(functions, calls, answers, strict=True):
        first, *others = seen[: len(own)]
        del seen[: len(own)]
        right = [float(word) for word in function.right.split()]
        assert _numbers(first)[: len(right)] == pytest.approx(right), call.function
        for outcome, (answer, words) in zip(
            others, function.wrong.items(), strict=False
        ):
            assert isinstance(outcome, str), (call.function, answer, outcome)
            assert words in outcome, (call.function, answer)
        rest.append((call.function, others[len(function.wrong) :]))
    return rest


def _adapters(functions: Sequence[Function], owner: str) -> list[Call]:
    """Return one call of the adapter of ``owner`` for each function."""
    return [
        Call(
            "",
            f"experimental.accelerators.{function.module}_{owner}:"
            f"{function.name}_{owner}",
            function.arguments,
        )
        for function in functions
    ]


def _check_aliases(function: Function | Public, name: str, seen: list[object]) -> None:
    """Check the outcomes of the answers that :func:`_aliases` returns."""
    for outcome in seen:
        assert isinstance(outcome, str), (name, outcome)
    if function.as_given:
        for words, alias in zip(ALIASES, map(str, seen), strict=False):
            assert any(word in alias for word in words), (name, alias)


def check_go(root: Path, functions: Sequence[Function]) -> None:
    """Check the Go adapters, also with a library that returns an error code.

    Parameters
    ----------
    root : Path
        Checkout with the files of :func:`write_functions`.
    functions : Sequence[Function]
        The table of the test.
    """
    more = [["refusal"]] * len(functions)
    seen = _answers(root, functions, _adapters(functions, "go"), more)
    for function, (name, (refusal,)) in zip(functions, seen, strict=True):
        if "o" in function.signature:
            assert str(refusal) in {
                f"Go {function.symbol} rc=7",
                f"Go {function.symbol} returned error code 7",
            }, name
        else:  # the library has no other sign of a failure than NaN
            assert "finite" in str(refusal), name


def check_mojo(root: Path, functions: Sequence[Function]) -> None:
    """Check the Mojo adapters, also with too few, too many and unreadable lines.

    Parameters
    ----------
    root : Path
        Checkout with the files of :func:`write_functions`.
    functions : Sequence[Function]
        The table of the test.
    """
    more = [
        ["refusal", "", f"{f.right} 1", _changed(f.right, "bad")] for f in functions
    ]
    seen = _answers(root, functions, _adapters(functions, "mojo"), more)
    for function, (name, rest) in zip(functions, seen, strict=True):
        refusal, silence, long, word = map(str, rest)
        count = len(function.right.split())
        assert refusal.startswith("Mojo "), name
        assert refusal.endswith("exit 1: no memory"), name
        assert silence.startswith(f"{function.lines} 0 "), name
        assert silence.endswith(f" {count}"), name
        assert long.startswith(f"{function.lines} {count + 1} "), name
        assert "finite" in word or "non-scalar" in word, name


def check_julia(root: Path, functions: Sequence[Function]) -> None:
    """Check the Julia adapters, also with a boolean, a text and too few numbers.

    Parameters
    ----------
    root : Path
        Checkout with the files of :func:`write_functions`.
    functions : Sequence[Function]
        The table of the test.
    """
    more = [_aliases(function) for function in functions]
    seen = _answers(root, functions, _adapters(functions, "julia"), more)
    for function, (name, aliases) in zip(functions, seen, strict=True):
        _check_aliases(function, name, aliases)


def check_public(root: Path, functions: Sequence[Public]) -> None:
    """Check the public functions, which keep the error of the kernel.

    Parameters
    ----------
    root : Path
        Checkout with the kernel of :func:`write_kernel_functions`.
    functions : Sequence[Public]
        The table of the test.
    """
    calls = [
        Call("", public.function, public.arguments, public.options, public.geometry)
        for public in functions
    ]
    more = [
        ["refusal", _changed(public.right, "1.0000000000000002"), *_aliases(public)]
        for public in functions
    ]
    seen = _answers(root, functions, calls, more)
    for public, (name, (refusal, above, *aliases)) in zip(functions, seen, strict=True):
        if public.falls_back:
            assert not isinstance(refusal, str), name
        else:
            assert str(refusal).endswith("no memory"), name
        if public.share:  # a rounding error above one is one
            assert _numbers(above)[0] == 1.0, name
        _check_aliases(public, name, aliases)
