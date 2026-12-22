# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — JSON text from outside the process

"""Decode JSON from outside the process so that every bad text fails one way.

:func:`json.loads` reports a malformed text as :class:`json.JSONDecodeError`,
but texts that follow the JSON grammar can fail as something else, there or in
the code that uses the value:

* A text nested past the interpreter's recursion limit raises
  :class:`RecursionError`, which is not a :class:`ValueError`. The limit differs
  between Python versions, and a text below it can still exhaust the stack of
  Python code that walks the value.
* An integer above the interpreter's digit limit raises a plain
  :class:`ValueError`, and one below it that is too large for a float raises
  :class:`OverflowError` in the reader's ``float(value)``.

A reader that handles ``ValueError`` then lets a sender choose an exception it
does not handle. :func:`decode_json` refuses more than :data:`MAX_NESTING` levels
and integers of more than :data:`MAX_INTEGER_DIGITS` digits as
``JSONDecodeError``, the same on every Python version. A reader that names the
field of a too large integer in its own error converts the integers itself, with
``parse_int``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

__all__ = ["MAX_INTEGER_DIGITS", "MAX_NESTING", "decode_json"]

MAX_NESTING = 100
"""The most arrays and objects that may enclose one another in a text."""

MAX_INTEGER_DIGITS = 308
"""The most digits of an integer; every such integer is a finite float."""

# An unterminated string runs to the end of the text, so that a malformed text is
# read once and not again from each of its quotation marks.
_STRING = re.compile(r'"[^"\\]*+(?:\\.?[^"\\]*+)*+"?', re.DOTALL)
_BRACKET = re.compile(r"[\[\]{}]")
# Matching from the start of a run of digits only reads each run once.
_MANY_DIGITS = re.compile(rf"(?<![0-9])[0-9]{{{MAX_INTEGER_DIGITS + 1}}}")


def _refuse_deep_nesting(text: str) -> None:
    """Raise ``JSONDecodeError`` if a text nests deeper than ``MAX_NESTING``."""
    if text.count("[") + text.count("{") <= MAX_NESTING:
        return
    depth = 0
    for bracket in _BRACKET.findall(_STRING.sub("", text)):
        depth += 1 if bracket in "[{" else -1
        if depth > MAX_NESTING:
            raise json.JSONDecodeError(
                f"Nesting is deeper than {MAX_NESTING} levels", "", 0
            )


def _integer(token: str) -> int:
    """Return an integer token's value, refusing one with too many digits."""
    if len(token.removeprefix("-")) > MAX_INTEGER_DIGITS:
        raise json.JSONDecodeError(
            f"Integer has more than {MAX_INTEGER_DIGITS} digits", "", 0
        )
    return int(token)


def decode_json(
    text: str | bytes,
    *,
    object_pairs_hook: Callable[[list[tuple[str, Any]]], Any] | None = None,
    parse_constant: Callable[[str], Any] | None = None,
    parse_int: Callable[[str], Any] | None = None,
) -> Any:
    """Return the value of a JSON text that comes from outside the process.

    Parameters
    ----------
    text : str or bytes
        The JSON text; bytes are decoded as :func:`json.loads` decodes them.
    object_pairs_hook : callable, optional
        Called with the members of each object, as in :func:`json.loads`.
    parse_constant : callable, optional
        Called with ``NaN``, ``Infinity`` or ``-Infinity``, as in
        :func:`json.loads`.
    parse_int : callable, optional
        Called with each integer, as in :func:`json.loads`, in place of the limit
        on digits. A caller that passes ``int`` handles integers too large for a
        float itself.

    Returns
    -------
    Any
        The decoded value.

    Raises
    ------
    json.JSONDecodeError
        If the text is not JSON, nests deeper than :data:`MAX_NESTING` or, without
        ``parse_int``, holds an integer of more than :data:`MAX_INTEGER_DIGITS`
        digits. An exception raised by a hook, and the ``UnicodeDecodeError`` of
        undecodable bytes, pass through.
    """
    if isinstance(text, bytes):
        text = text.decode(json.detect_encoding(text), "surrogatepass")
    _refuse_deep_nesting(text)
    # A Python function for integers halves the speed, so a text without a long
    # run of digits is left to the decoder's own.
    if parse_int is None and _MANY_DIGITS.search(text):
        parse_int = _integer
    return json.loads(
        text,
        object_pairs_hook=object_pairs_hook,
        parse_constant=parse_constant,
        parse_int=parse_int,
    )
