# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Integrated-information partition-side input contract

"""Input contract of one side of an integrated-information bipartition.

A side must be an iterable of non-negative integer indices. Objects that are not
iterables, iterables whose iteration fails, and objects that only support the
legacy ``__getitem__`` sequence protocol are refused with the same message.
"""

from __future__ import annotations

import pytest

from scpn_phase_orchestrator.monitor.information_integration import (
    _validate_partition_side,
)

_MESSAGE = "^minimum_partition groups must contain integer indices$"


class _BrokenIterable:
    """An iterable whose iterator protocol is broken."""

    def __iter__(self) -> object:
        """Return a value that is not an iterator, as a faulty container would."""
        return 3


class _LegacySequence:
    """An object that only supports the legacy ``__getitem__`` protocol."""

    def __getitem__(self, index: int) -> int:
        """Return the first two indices, then stop."""
        if index >= 2:
            raise IndexError(index)
        return index


def test_an_iterable_whose_iteration_fails_is_refused() -> None:
    """A ``TypeError`` raised while iterating becomes the side's refusal."""
    with pytest.raises(ValueError, match=_MESSAGE) as info:
        _validate_partition_side(_BrokenIterable(), name="minimum_partition")

    assert isinstance(info.value.__cause__, TypeError)


def test_a_legacy_getitem_sequence_is_refused() -> None:
    """Only ``Iterable`` instances are accepted as a side."""
    with pytest.raises(ValueError, match=_MESSAGE):
        _validate_partition_side(_LegacySequence(), name="minimum_partition")


def test_any_iterable_of_indices_is_accepted() -> None:
    """Tuples, lists, ranges and generators of indices are all accepted."""
    for side in ((0, 1), [0, 1], range(2), (index for index in range(2))):
        assert _validate_partition_side(side, name="minimum_partition") == (0, 1)
