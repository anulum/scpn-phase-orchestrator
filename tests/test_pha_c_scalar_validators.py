# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — PHA-C scalar validator input contract

"""Input contract of the PHA-C scalar validators.

Each validator accepts exactly what ``float()`` accepts, apart from booleans,
and refuses everything else with its own message: an object ``float()``
cannot take, and a string ``float()`` cannot parse.
"""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from scpn_phase_orchestrator.upde import (
    pha_c_acceptance,
    pha_c_formal_obligation,
    pha_c_handoff,
    pha_c_timeline,
)

Validator = Callable[..., float]

_VALIDATORS: list[tuple[str, Validator, str]] = [
    (
        "timeline-real",
        pha_c_timeline._validate_real_scalar,
        "x must be a finite real scalar",
    ),
    (
        "handoff-real",
        pha_c_handoff._validate_real_scalar,
        "x must be a finite real scalar",
    ),
    (
        "acceptance-real",
        pha_c_acceptance._validate_real_scalar,
        "x must be a finite real scalar",
    ),
    (
        "obligation-positive",
        pha_c_formal_obligation._validate_positive_scale,
        "x must be a finite positive scalar",
    ),
    (
        "obligation-nonnegative",
        pha_c_formal_obligation._validate_nonnegative_scalar,
        "x must be a finite non-negative scalar",
    ),
]
_IDS = [case[0] for case in _VALIDATORS]


@pytest.mark.parametrize(("label", "validator", "message"), _VALIDATORS, ids=_IDS)
@pytest.mark.parametrize(
    "value",
    [object(), None, [1.0], {"x": 1.0}, 1.0 + 2.0j],
    ids=["object", "none", "list", "dict", "complex"],
)
def test_validators_refuse_an_input_float_cannot_take(
    label: str, validator: Validator, message: str, value: object
) -> None:
    """A value ``float()`` cannot take is refused with the validator's message."""
    with pytest.raises(ValueError, match=f"^{message}$"):
        validator(value, name="x")


@pytest.mark.parametrize(("label", "validator", "message"), _VALIDATORS, ids=_IDS)
@pytest.mark.parametrize(
    "value", ["two", b"1.5x", bytearray(b"")], ids=["text", "bytes", "empty"]
)
def test_validators_refuse_an_unparsable_string(
    label: str, validator: Validator, message: str, value: object
) -> None:
    """A string or buffer ``float()`` cannot parse is refused the same way."""
    with pytest.raises(ValueError, match=f"^{message}$") as info:
        validator(value, name="x")

    assert isinstance(info.value.__cause__, ValueError)


@pytest.mark.parametrize(("label", "validator", "message"), _VALIDATORS, ids=_IDS)
@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (2, 2.0),
        (2.5, 2.5),
        (np.float32(0.5), 0.5),
        (np.int64(3), 3.0),
        (Fraction(1, 4), 0.25),
        (Decimal("1.5"), 1.5),
        ("1.25", 1.25),
        (b"4", 4.0),
        (memoryview(b"0.75"), 0.75),
    ],
    ids=[
        "int",
        "float",
        "np-float32",
        "np-int64",
        "fraction",
        "decimal",
        "str",
        "bytes",
        "memoryview",
    ],
)
def test_validators_accept_every_float_convertible_input(
    label: str, validator: Validator, message: str, value: object, expected: float
) -> None:
    """Every input ``float()`` converts is still accepted, unchanged."""
    assert validator(value, name="x") == pytest.approx(expected)
