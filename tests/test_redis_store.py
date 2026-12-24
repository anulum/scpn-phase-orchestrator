# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — RedisStateStore tests

"""The state store on Redis servers on this machine."""

from __future__ import annotations

import importlib.util
import math
import shutil
import socket
import ssl
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest
import redis
from cryptography import x509

from scpn_phase_orchestrator.adapters import redis_store
from scpn_phase_orchestrator.adapters.redis_store import RedisStateStore
from scpn_phase_orchestrator.upde.engine import UPDEEngine
from tests.local_pki import issue
from tests.redis_server import DEADLINE_S, HOST, LocalRedis

_PROGRAM = shutil.which("redis-server")
_KEY = "spo:sim_state"


@pytest.fixture(params=["local", "redis-server"] if _PROGRAM else ["local"])
def port(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[int]:
    """Return the port of a running server without a password."""
    if request.param == "local":
        with LocalRedis() as server:
            yield server.port
        return
    assert _PROGRAM is not None
    with socket.create_server((HOST, 0)) as free:
        number = free.getsockname()[1]
    options = {"bind": HOST, "port": number, "save": "", "dir": tmp_path}
    arguments = [word for k, v in options.items() for word in (f"--{k}", str(v))]
    with subprocess.Popen([_PROGRAM, *arguments], stdout=subprocess.DEVNULL) as run:
        try:
            deadline = time.monotonic() + DEADLINE_S
            while not _answers(number):
                assert time.monotonic() < deadline, "redis-server did not start"
                time.sleep(0.02)
            yield number
        finally:
            run.terminate()


def _answers(port: int) -> bool:
    """Return whether a server accepts connections on the port."""
    try:
        socket.create_connection((HOST, port), 1.0).close()
    except OSError:
        return False
    return True


def _store(port: int, **options: object) -> RedisStateStore:
    """Return a store on a server of this machine without TLS."""
    make: Callable[..., RedisStateStore] = RedisStateStore
    return make(**{"host": HOST, "port": port, "ssl": False, **options})


def _write(port: int, value: str | bytes) -> None:
    """Put a value under the key of the store as another program would."""
    with redis.Redis(host=HOST, port=port) as client:
        client.set(_KEY, value)


def test_a_state_comes_back_as_it_was_saved(port: int) -> None:
    engine = UPDEEngine(4, dt=0.01)
    phases = np.linspace(0.0, 3.0, 4)
    coupling = 0.5 * (np.ones((4, 4)) - np.eye(4))
    for _ in range(20):
        phases = engine.step(phases, np.ones(4), coupling, 0.0, 0.0, np.zeros((4, 4)))
    state = {"phases": phases.tolist(), "regime": "nominal", "step": 20, "ok": True}

    _store(port).save_state(state)

    assert _store(port).load_state() == state


def test_a_missing_state_is_none_and_a_deleted_one_too(port: int) -> None:
    store = _store(port)
    assert store.load_state() is None

    store.save_state({"R": 0.5})
    assert store.load_state() == {"R": 0.5}
    store.delete_state()

    assert store.load_state() is None


def test_keys_and_databases_are_separate(port: int) -> None:
    store = _store(port, key="custom:state:v2", db=3)
    store.save_state({"R": 0.5})

    assert store.key == "custom:state:v2"
    assert store.load_state() == {"R": 0.5}
    assert _store(port, key="custom:state:v2").load_state() is None
    assert _store(port, db=3).load_state() is None


@pytest.mark.parametrize(
    "value",
    [
        "[1, 2, 3]",
        '"text"',
        "42",
        "{not-json",
        '{"R": NaN}',
        '{"R": -Infinity}',
        '{"nested": [true, 1e999]}',
        b'{"R": "\xff"}',
        '{"deep": ' + "[" * 5000 + "]" * 5000 + "}",
    ],
)
def test_a_value_that_is_no_state_is_refused(port: int, value: str | bytes) -> None:
    _write(port, value)

    with pytest.raises(ValueError, match="Redis payload must"):
        _store(port).load_state()


@pytest.mark.parametrize("state", [["a", "list"], {"set": {1, 2}}, {"R": math.nan}])
def test_a_state_that_is_no_json_object_is_not_saved(port: int, state: object) -> None:
    store = _store(port)
    save: Callable[..., None] = store.save_state

    with pytest.raises(ValueError, match="sim_state must be"):
        save(state)
    assert store.load_state() is None


def test_a_refused_command_is_an_error_of_its_own(port: int) -> None:
    with redis.Redis(host=HOST, port=port) as client:
        client.lpush(_KEY, "an entry")

    with pytest.raises(RuntimeError, match="Redis refused the command"):
        _store(port).load_state()


def test_a_client_of_the_caller_is_used(port: int) -> None:
    with redis.Redis(host=HOST, port=port, db=5) as client:
        store = RedisStateStore(client=client)
        store.save_state({"R": 0.5})

        assert client.get(_KEY) == b'{"R": 0.5}'
        assert _store(port).load_state() is None


def test_the_password_is_needed() -> None:
    right, wrong = "a long password", "another password"
    with LocalRedis(password=right) as server:
        _store(server.port, password=right).save_state({"R": 0.5})
        assert _store(server.port, password=right).load_state() == {"R": 0.5}

        for password in (wrong, None):
            store = _store(server.port, password=password)
            with pytest.raises(ConnectionError, match="not reachable") as refusal:
                store.load_state()
            assert wrong not in str(refusal.value)


def test_a_server_that_went_away_is_a_connection_error() -> None:
    with LocalRedis() as server:
        store = _store(server.port)
        store.save_state({"R": 0.5})

    for call in (store.load_state, store.delete_state, lambda: store.save_state({})):
        with pytest.raises(ConnectionError, match="Redis store is not reachable"):
            call()


def test_a_connection_that_broke_is_made_again() -> None:
    with LocalRedis() as server:
        store = _store(server.port)
        store.save_state({"R": 0.5})
        server.connections[0].shutdown(socket.SHUT_RDWR)

        assert store.load_state() == {"R": 0.5}


def test_a_silent_server_holds_a_call_for_two_timeouts_at_most() -> None:
    with LocalRedis(silent=True) as server:
        store = _store(server.port, timeout_s=0.3)
        started = time.monotonic()

        with pytest.raises(ConnectionError, match="Redis store is not reachable"):
            store.load_state()

        assert 0.3 <= time.monotonic() - started < DEADLINE_S / 2


@pytest.fixture
def authority(tmp_path: Path) -> Path:
    """Write an authority and certificates for this host, another one and a client."""
    issuer = issue(tmp_path, "ca", [], None)
    issue(tmp_path, "server", [x509.DNSName("localhost")], issuer)
    issue(tmp_path, "other", [x509.DNSName("other.example")], issuer)
    issue(tmp_path, "client", [], issuer)
    return tmp_path


def _tls(folder: Path, name: str) -> ssl.SSLContext:
    """Return the settings of a server that asks for the certificate of a client."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(folder / f"{name}.pem", folder / f"{name}.key")
    context.load_verify_locations(folder / "ca.pem")
    context.verify_mode = ssl.CERT_REQUIRED
    return context


def _protected(folder: Path, port: int, **options: object) -> RedisStateStore:
    """Return a store that shows its certificate over TLS."""
    make: Callable[..., RedisStateStore] = RedisStateStore
    return make(
        **{
            "host": "localhost",
            "port": port,
            "ssl_ca_certs": folder / "ca.pem",
            "ssl_certfile": folder / "client.pem",
            "ssl_keyfile": folder / "client.key",
            **options,
        }
    )


def test_tls_with_certificates_on_both_sides(authority: Path) -> None:
    with LocalRedis(_tls(authority, "server")) as server:
        store = _protected(authority, server.port)
        store.save_state({"R": 0.5})

        assert store.load_state() == {"R": 0.5}
        peer = server.connections[0]
        assert isinstance(peer, ssl.SSLSocket)
        assert peer.getpeercert()


def test_the_certificate_of_another_host_is_refused(authority: Path) -> None:
    """The same authority signed it, so only the name tells the hosts apart."""
    with (
        LocalRedis(_tls(authority, "other")) as server,
        pytest.raises(ConnectionError, match="not reachable") as refusal,
    ):
        _protected(authority, server.port).load_state()

    assert "ostname mismatch" in str(refusal.value.__cause__)


def test_a_server_without_a_known_authority_is_refused(authority: Path) -> None:
    with (
        LocalRedis(_tls(authority, "server")) as server,
        pytest.raises(ConnectionError, match="not reachable"),
    ):
        _protected(authority, server.port, ssl_ca_certs=None).load_state()


def test_a_client_without_the_certificate_it_needs_is_refused(authority: Path) -> None:
    with (
        LocalRedis(_tls(authority, "server")) as server,
        pytest.raises(ConnectionError, match="not reachable"),
    ):
        _protected(
            authority, server.port, ssl_certfile=None, ssl_keyfile=None
        ).load_state()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"host": ""}, "Redis host must be a non-empty string"),
        ({"port": 70000}, "Redis port"),
        ({"db": -1}, "Redis db"),
        ({"key": ""}, "Redis key"),
        ({"password": ""}, "Redis password"),
        ({"ssl": "true"}, "Redis ssl must be a bool"),
        ({"ssl_certfile": "client.pem"}, "must be provided together"),
        ({"ssl_keyfile": "client.key"}, "must be provided together"),
        ({"ssl_ca_certs": ""}, "Redis TLS CA bundle"),
        ({"timeout_s": 0.0}, "timeout_s must be a finite positive number"),
        ({"timeout_s": math.inf}, "timeout_s must be a finite positive number"),
        ({"timeout_s": True}, "timeout_s must be a finite positive number"),
        ({"timeout_s": "5"}, "timeout_s must be a finite positive number"),
        ({"host": "redis.example", "ssl": False}, "only for loopback hosts"),
        ({"host": "redis.example"}, "require password authentication"),
        ({"host": "redis.example", "password": "a word"}, "require a CA bundle"),
    ],
)
def test_parameters_that_are_not_valid_or_not_safe_are_refused(
    options: dict[str, object], message: str
) -> None:
    make: Callable[..., RedisStateStore] = RedisStateStore
    with pytest.raises(ValueError, match=message):
        make(**options)


def test_the_store_says_what_is_missing_without_the_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "redis", None)
    spec = importlib.util.spec_from_file_location(
        "store_without_redis", redis_store.__file__
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with pytest.raises(RuntimeError, match=r"scpn-phase-orchestrator\[redis\]"):
        module.RedisStateStore()
