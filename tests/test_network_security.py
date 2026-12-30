# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Network security helper tests

from __future__ import annotations

import importlib.util
import os
import sys
from collections.abc import Callable
from typing import TypeVar

import pytest

from scpn_phase_orchestrator.runtime.network_security import (
    FixedWindowRateLimiter,
    TokenBucketRateLimiter,
    env_int,
    http_api_key_matches,
    is_production_mode,
)

_R_CALL = TypeVar("_R_CALL")


def _call(fn: Callable[..., _R_CALL], *args: object, **kwargs: object) -> _R_CALL:
    """Call ``fn`` with arguments mypy cannot check: invalid or dynamic kwargs."""
    return fn(*args, **kwargs)


def test_presplit_network_security_module_is_removed() -> None:
    assert importlib.util.find_spec("scpn_phase_orchestrator.network_security") is None


@pytest.mark.parametrize(
    ("supplied", "configured", "expected"),
    [
        (b"plain-key", b"plain-key", True),
        (b"plain-kez", b"plain-key", False),
        (b"plain", b"plain-key", False),
        ("kľúč".encode(), "kľúč".encode(), True),
        (b"\xe9", "kľúč".encode(), False),
        pytest.param(
            b"\xe9",
            b"\xe9",
            True,
            marks=pytest.mark.skipif(
                sys.platform == "win32",
                reason="the environment of Windows holds text and no other bytes",
            ),
        ),
        (b"", b"plain-key", False),
    ],
)
def test_an_api_key_is_compared_by_its_bytes(
    supplied: bytes, configured: bytes, expected: bool
) -> None:
    """The header is decoded as the servers do it, the key as the environment."""
    header = supplied.decode("latin-1")
    assert http_api_key_matches(header, os.fsdecode(configured)) is expected
    assert http_api_key_matches(None, os.fsdecode(configured)) is False


def test_is_production_mode_uses_service_specific_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QUEUEWAVES_ENV", "production")
    monkeypatch.setenv("SPO_ENV", "development")

    assert is_production_mode("QUEUEWAVES") is True


def test_is_production_mode_uses_generic_spo_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SPO_GRPC_ENV", raising=False)
    monkeypatch.setenv("SPO_PROFILE", "production")

    assert is_production_mode("SPO_GRPC") is True


def test_is_production_mode_ignores_non_production_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SPO_ENV", "development")
    monkeypatch.setenv("SPO_PROFILE", "local")

    assert is_production_mode("SPO") is False


@pytest.mark.parametrize("prefix", ["", " ", True])
def test_is_production_mode_rejects_malformed_prefix(prefix: object) -> None:
    with pytest.raises(ValueError, match="prefix"):
        _call(is_production_mode, prefix)


def test_env_int_default_and_valid_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPO_RATE_LIMIT_PER_MINUTE", raising=False)
    assert env_int("SPO_RATE_LIMIT_PER_MINUTE", 120) == 120

    monkeypatch.setenv("SPO_RATE_LIMIT_PER_MINUTE", "7")
    assert env_int("SPO_RATE_LIMIT_PER_MINUTE", 120) == 7


@pytest.mark.parametrize("name", ["", " ", True])
def test_env_int_rejects_malformed_name(name: object) -> None:
    with pytest.raises(ValueError, match="name"):
        _call(env_int, name, 120)


def test_env_int_rejects_invalid_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPO_RATE_LIMIT_PER_MINUTE", "not-an-int")
    with pytest.raises(ValueError, match="must be an integer"):
        env_int("SPO_RATE_LIMIT_PER_MINUTE", 120)

    monkeypatch.setenv("SPO_RATE_LIMIT_PER_MINUTE", "-1")
    with pytest.raises(ValueError, match="non-negative"):
        env_int("SPO_RATE_LIMIT_PER_MINUTE", 120)


@pytest.mark.parametrize("default", [True, -1, "5"])
def test_env_int_rejects_malformed_default(
    monkeypatch: pytest.MonkeyPatch,
    default: object,
) -> None:
    monkeypatch.delenv("SPO_RATE_LIMIT_PER_MINUTE", raising=False)

    with pytest.raises(ValueError, match="default"):
        _call(env_int, "SPO_RATE_LIMIT_PER_MINUTE", default)


def test_rate_limiter_uses_token_bucket_burst_capacity() -> None:
    limiter = TokenBucketRateLimiter(limit_per_minute=60, burst_capacity=2)

    assert limiter.allow("client-a", now=10.0) is True
    assert limiter.allow("client-a", now=10.0) is True
    assert limiter.allow("client-a", now=10.5) is False
    assert limiter.allow("client-a", now=11.0) is True


def test_compat_rate_limiter_does_not_allow_full_minute_burst() -> None:
    limiter = FixedWindowRateLimiter(limit_per_minute=60)

    allowed = sum(1 for _ in range(60) if limiter.allow("client-a", now=10.0))

    assert allowed < 60


def test_rate_limiter_is_per_identity() -> None:
    limiter = TokenBucketRateLimiter(limit_per_minute=1, burst_capacity=1)

    assert limiter.allow("client-a", now=10.0) is True
    assert limiter.allow("client-a", now=11.0) is False
    assert limiter.allow("client-b", now=11.0) is True


def test_rate_limiter_resets_on_new_window() -> None:
    limiter = TokenBucketRateLimiter(limit_per_minute=60, burst_capacity=1)

    assert limiter.allow("client-a", now=59.0) is True
    assert limiter.allow("client-a", now=59.5) is False
    assert limiter.allow("client-a", now=60.0) is True


@pytest.mark.parametrize("now", [True, float("nan"), float("inf"), "10"])
def test_rate_limiter_rejects_malformed_timestamp(now: object) -> None:
    limiter = FixedWindowRateLimiter(limit_per_minute=1)

    with pytest.raises(ValueError, match="now"):
        _call(limiter.allow, "client-a", now=now)


@pytest.mark.parametrize("identity", ["", " ", True, 7])
def test_rate_limiter_rejects_malformed_identity(identity: object) -> None:
    limiter = FixedWindowRateLimiter(limit_per_minute=1)

    with pytest.raises(ValueError, match="identity"):
        _call(limiter.allow, identity, now=10.0)


def test_rate_limiter_rejects_non_positive_limit() -> None:
    with pytest.raises(ValueError, match=">= 1"):
        FixedWindowRateLimiter(limit_per_minute=0)


@pytest.mark.parametrize("limit", [True, 1.5, "10"])
def test_rate_limiter_rejects_malformed_limit(limit: object) -> None:
    with pytest.raises(ValueError, match="limit_per_minute"):
        _call(FixedWindowRateLimiter, limit_per_minute=limit)


@pytest.mark.parametrize("burst_capacity", [0, True, 2.5, "2"])
def test_rate_limiter_rejects_malformed_burst_capacity(
    burst_capacity: object,
) -> None:
    with pytest.raises(ValueError, match="burst_capacity"):
        _call(
            TokenBucketRateLimiter,
            limit_per_minute=10,
            burst_capacity=burst_capacity,
        )


def test_rate_limiter_rejects_burst_above_minute_limit() -> None:
    with pytest.raises(ValueError, match="burst_capacity"):
        TokenBucketRateLimiter(limit_per_minute=2, burst_capacity=3)


def test_rate_limiter_refuses_overflowing_finite_timestamp_difference() -> None:
    limiter = TokenBucketRateLimiter(limit_per_minute=10)
    assert limiter.allow("caller", now=-1e308)
    with pytest.raises(ValueError, match="timestamp difference must remain finite"):
        limiter.allow("caller", now=1e308)
