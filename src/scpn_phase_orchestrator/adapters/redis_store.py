# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Redis persistent state store

"""Redis-backed JSON state persistence adapter with explicit dependency checks.

``RedisStateStore`` validates its parameters before it uses an injected client or
makes one with the optional package ``redis``. Stored payloads must be JSON
objects; a missing key returns ``None``. A server that does not answer raises
``ConnectionError`` and a refused command ``RuntimeError``, both builtin, so a
caller does not need the package to handle them. The adapter stores what the
caller gives it and does not manage the simulation.
"""

from __future__ import annotations

import json
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Any

from scpn_phase_orchestrator._json_input import decode_json
from scpn_phase_orchestrator.adapters._schema import (
    require_non_empty_str,
    require_non_negative_int,
    require_tcp_port,
)

__all__ = ["RedisStateStore"]

_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}

_REDIS: Any = None
_UNREACHABLE: tuple[type[Exception], ...] = ()
_REFUSED: tuple[type[Exception], ...] = ()

try:
    import redis
    from redis.backoff import NoBackoff
    from redis.retry import Retry
except ModuleNotFoundError:
    pass
else:
    _REDIS = redis.Redis
    _UNREACHABLE = (redis.ConnectionError, redis.TimeoutError)
    _REFUSED = (redis.RedisError,)


class RedisStateStore:
    """Persist simulation state in Redis for survival across restarts.

    Parameters
    ----------
    host : str
        Name or address of the server.
    port : int
        Port of the server.
    db : int
        Number of the database.
    key : str
        Key that holds the state.
    client : Any
        A ready client of the package ``redis``; the connection parameters are
        then checked but not used.
    password : str | None
        Password; required for a host other than loopback.
    ssl : bool
        Whether to use TLS. Plain text is possible only on loopback.
    ssl_ca_certs : str | Path | None
        Certificate authorities that sign the server; required for a host other than
        loopback. The certificate must also be valid for ``host``.
    ssl_certfile : str | Path | None
        Certificate of this client, together with ``ssl_keyfile``.
    ssl_keyfile : str | Path | None
        Key of this client.
    timeout_s : float
        Seconds to wait for a connection and for an answer. A command that finds
        its connection broken is sent once more, so a call can wait twice.

    Raises
    ------
    ValueError
        If a parameter is not valid or the connection would not be protected.
    RuntimeError
        If the package ``redis`` is not installed and no client is given.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        key: str = "spo:sim_state",
        client: Any = None,
        password: str | None = None,
        ssl: bool = True,
        ssl_ca_certs: str | Path | None = None,
        ssl_certfile: str | Path | None = None,
        ssl_keyfile: str | Path | None = None,
        timeout_s: float = 5.0,
    ) -> None:
        self._host = require_non_empty_str(host, field="Redis host")
        self._port = require_tcp_port(port, field="Redis port")
        self._db = require_non_negative_int(db, field="Redis db")
        self._key = require_non_empty_str(key, field="Redis key")
        if not isinstance(ssl, bool):
            raise ValueError("Redis ssl must be a bool")
        if password is not None:
            password = require_non_empty_str(password, field="Redis password")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, Real)
            or not (isfinite(float(timeout_s)) and timeout_s > 0.0)
        ):
            raise ValueError("Redis timeout_s must be a finite positive number")
        self._ssl = ssl
        self._password = password
        self._ssl_ca_certs = _optional_path(ssl_ca_certs, "Redis TLS CA bundle")
        self._ssl_certfile = _optional_path(ssl_certfile, "Redis TLS certificate")
        self._ssl_keyfile = _optional_path(ssl_keyfile, "Redis TLS key")
        if (self._ssl_certfile is None) != (self._ssl_keyfile is None):
            raise ValueError("Redis TLS certificate and key must be provided together")
        if not self._ssl and self._host not in _LOOPBACK_HOSTS:
            raise ValueError(
                "plaintext Redis connections are allowed only for loopback hosts"
            )
        if self._host not in _LOOPBACK_HOSTS and self._password is None:
            raise ValueError("remote Redis connections require password authentication")
        if (
            self._host not in _LOOPBACK_HOSTS
            and self._ssl
            and self._ssl_ca_certs is None
        ):
            raise ValueError("remote Redis TLS connections require a CA bundle")
        self._client: Any = client
        if client is not None:
            return
        if _REDIS is None:
            raise RuntimeError(
                "redis package not installed — "
                "pip install 'scpn-phase-orchestrator[redis]'"
            )
        client_kwargs: dict[str, object] = {
            "host": self._host,
            "port": self._port,
            "db": self._db,
            "password": self._password,
            "ssl": self._ssl,
            "socket_timeout": float(timeout_s),
            "socket_connect_timeout": float(timeout_s),
            "retry": Retry(NoBackoff(), 1),
        }
        if self._ssl:
            client_kwargs |= {
                "ssl_cert_reqs": "required",
                # Clients before 6.0 accept the certificate of any other host.
                "ssl_check_hostname": True,
                "ssl_ca_certs": self._ssl_ca_certs,
                "ssl_certfile": self._ssl_certfile,
                "ssl_keyfile": self._ssl_keyfile,
            }
        self._client = _REDIS(**client_kwargs)

    def save_state(self, sim_state: dict[str, Any]) -> None:
        """Serialise state dict to JSON and store in Redis.

        Parameters
        ----------
        sim_state : dict[str, Any]
            The simulation state dict to store.

        Raises
        ------
        ValueError
            If the state dict is not JSON-serialisable.
        ConnectionError
            If the server does not answer or does not accept the password.
        RuntimeError
            If the server refuses the command.
        """
        if not isinstance(sim_state, dict):
            raise ValueError("sim_state must be a JSON-serializable dict")
        try:
            payload = json.dumps(sim_state, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("sim_state must be JSON serializable") from exc
        self._command("set", self._key, payload)

    def load_state(self) -> dict[str, Any] | None:
        """Load state from Redis. Returns None if key does not exist.

        Returns
        -------
        dict[str, Any] | None
            Load state from Redis. Returns None if key does not exist.

        Raises
        ------
        ValueError
            If the stored payload is malformed.
        ConnectionError
            If the server does not answer or does not accept the password.
        RuntimeError
            If the server refuses the command, for example because the key holds
            a value of another type.
        """
        raw = self._command("get", self._key)
        if raw is None:
            return None
        try:
            result = decode_json(raw, parse_constant=_reject_json_constant)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError("Redis payload must be a JSON object") from exc
        if not isinstance(result, dict):
            raise ValueError("Redis payload must be a JSON object")
        _require_finite_json_numbers(result)
        return result

    def delete_state(self) -> None:
        """Remove the stored state key.

        Raises
        ------
        ConnectionError
            If the server does not answer or does not accept the password.
        RuntimeError
            If the server refuses the command.
        """
        self._command("delete", self._key)

    def _command(self, name: str, *arguments: str) -> Any:
        """Send a command and translate the errors of the package."""
        try:
            return getattr(self._client, name)(*arguments)
        except _UNREACHABLE as exc:
            raise ConnectionError("Redis store is not reachable") from exc
        except _REFUSED as exc:
            raise RuntimeError("Redis refused the command") from exc

    @property
    def key(self) -> str:
        """Redis key used for state storage.

        Returns
        -------
        str
            Redis key used for state storage.
        """
        return self._key


def _optional_path(value: str | Path | None, field: str) -> str | None:
    """Return the optional filesystem path, or ``None``."""
    if value is None:
        return None
    return require_non_empty_str(str(value), field=field)


def _reject_json_constant(value: str) -> None:
    """Raise if the JSON value is a forbidden constant."""
    raise ValueError(f"non-finite JSON constant {value!r} is not allowed")


def _require_finite_json_numbers(value: object) -> None:
    """Assert all JSON numbers in the value are finite, else raise."""
    if isinstance(value, dict):
        for item in value.values():
            _require_finite_json_numbers(item)
        return
    if isinstance(value, list):
        for item in value:
            _require_finite_json_numbers(item)
        return
    if isinstance(value, bool):
        return
    if isinstance(value, Real) and not isfinite(float(value)):
        raise ValueError("Redis payload must contain only finite JSON numbers")
