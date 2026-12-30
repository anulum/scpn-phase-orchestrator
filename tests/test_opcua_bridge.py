# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — OPC-UA SCADA tag bridge tests

"""Tests for the OPC-UA phase bridge.

The configuration and phase-extraction surface is exercised without any server;
the live part runs the real ``asyncua`` client against ``asyncua`` servers on
loopback, one open and one that wants signed and encrypted connections.
"""

from __future__ import annotations

import importlib.util
import json
import socket
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import NamedTuple, TypeVar

import numpy as np
import pytest
from asyncua import ua
from asyncua.crypto import cert_gen
from asyncua.sync import Server
from cryptography import x509
from cryptography.hazmat.primitives.serialization import Encoding

from scpn_phase_orchestrator.adapters import opcua_bridge
from scpn_phase_orchestrator.adapters.opcua_bridge import (
    OpcUaBridgeConfig,
    OpcUaPhaseBridge,
    OpcUaTag,
)

_R_CALL = TypeVar("_R_CALL")


def _call(fn: Callable[..., _R_CALL], *args: object, **kwargs: object) -> _R_CALL:
    """Call ``fn`` with arguments mypy cannot check: invalid or dynamic kwargs."""
    return fn(*args, **kwargs)


ENDPOINT = "opc.tcp://127.0.0.1:48499/spo"


# ---------------------------------------------------------------------
# Configuration validation
# ---------------------------------------------------------------------


def test_tag_round_trips_audit_record() -> None:
    tag = OpcUaTag(
        node_id="ns=2;i=4",
        name="temp",
        scale=2.0,
        offset=1.0,
        extractor_type="physical",
    )
    record = tag.to_audit_record()
    assert record["node_id"] == "ns=2;i=4"
    assert record["channel"] == "P"
    assert record["extractor_type"] == "hilbert"
    assert tag.extractor_type == "hilbert"
    assert json.loads(json.dumps(record)) == record


def test_tag_rejects_empty_node_id() -> None:
    with pytest.raises(ValueError, match="node_id"):
        OpcUaTag(node_id="  ", name="temp")


def test_tag_rejects_empty_name() -> None:
    with pytest.raises(ValueError, match="name"):
        OpcUaTag(node_id="ns=2;i=4", name="")


def test_tag_rejects_unknown_channel() -> None:
    with pytest.raises(ValueError, match="channel"):
        OpcUaTag(node_id="ns=2;i=4", name="temp", channel="Z")


def test_tag_rejects_non_waveform_extractor_type() -> None:
    with pytest.raises(ValueError, match="extractor_type"):
        OpcUaTag(node_id="ns=2;i=4", name="temp", extractor_type="graph")


@pytest.mark.parametrize("scale", [np.inf, np.nan, True])
def test_tag_rejects_non_finite_scale(scale: object) -> None:
    with pytest.raises(ValueError, match="scale"):
        _call(OpcUaTag, node_id="ns=2;i=4", name="temp", scale=scale)


@pytest.mark.parametrize("rate", [0.0, -1.0])
def test_tag_rejects_non_positive_sample_rate(rate: float) -> None:
    with pytest.raises(ValueError, match="sample_rate_hz"):
        OpcUaTag(node_id="ns=2;i=4", name="temp", sample_rate_hz=rate)


def test_config_round_trips_audit_record() -> None:
    config = OpcUaBridgeConfig(
        endpoint_url=ENDPOINT,
        tags=(OpcUaTag(node_id="ns=2;i=4", name="temp"),),
    )
    record = config.to_audit_record()
    assert record["endpoint_url"] == ENDPOINT
    assert json.loads(json.dumps(record)) == record


def test_config_rejects_non_opcua_scheme() -> None:
    with pytest.raises(ValueError, match="opc.tcp"):
        OpcUaBridgeConfig(
            endpoint_url="http://host:4840",
            tags=(OpcUaTag(node_id="ns=2;i=4", name="temp"),),
        )


def test_config_rejects_no_tags() -> None:
    with pytest.raises(ValueError, match="at least one tag"):
        OpcUaBridgeConfig(endpoint_url=ENDPOINT, tags=())


def test_config_rejects_duplicate_node_ids() -> None:
    with pytest.raises(ValueError, match="node_ids must be unique"):
        OpcUaBridgeConfig(
            endpoint_url=ENDPOINT,
            tags=(
                OpcUaTag(node_id="ns=2;i=4", name="a"),
                OpcUaTag(node_id="ns=2;i=4", name="b"),
            ),
        )


def test_config_rejects_duplicate_names() -> None:
    with pytest.raises(ValueError, match="names must be unique"):
        OpcUaBridgeConfig(
            endpoint_url=ENDPOINT,
            tags=(
                OpcUaTag(node_id="ns=2;i=4", name="temp"),
                OpcUaTag(node_id="ns=2;i=5", name="temp"),
            ),
        )


def test_config_rejects_unknown_security_policy() -> None:
    with pytest.raises(ValueError, match="security_policy"):
        OpcUaBridgeConfig(
            endpoint_url=ENDPOINT,
            tags=(OpcUaTag(node_id="ns=2;i=4", name="temp"),),
            security_policy="WeakPolicy",
        )


def test_config_rejects_unknown_security_mode() -> None:
    with pytest.raises(ValueError, match="security_mode"):
        OpcUaBridgeConfig(
            endpoint_url=ENDPOINT,
            tags=(OpcUaTag(node_id="ns=2;i=4", name="temp"),),
            security_mode="Scramble",
        )


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"security_policy": "Basic256Sha256"}, "must be set together"),
        ({"security_mode": "Sign"}, "must be set together"),
        ({"server_certificate": "server.pem"}, "server_certificate has no use"),
        ({"client_private_key": "own.key"}, "client_private_key has no use"),
    ],
)
def test_config_rejects_security_that_would_not_be_used(
    settings: dict[str, str], message: str
) -> None:
    """Half a configuration must not end in an open connection."""
    tags = (OpcUaTag(node_id="ns=2;i=4", name="temp"),)
    with pytest.raises(ValueError, match=message):
        _call(OpcUaBridgeConfig, endpoint_url=ENDPOINT, tags=tags, **settings)


@pytest.mark.parametrize(
    "missing", ["client_certificate", "client_private_key", "server_certificate"]
)
def test_config_needs_every_file_of_a_secured_connection(missing: str) -> None:
    """Without the server's certificate anybody could answer."""
    files = {
        "client_certificate": "own.pem",
        "client_private_key": "own.key",
        "server_certificate": "server.pem",
    }
    settings = {"security_policy": "Basic256Sha256", "security_mode": "Sign", **files}
    tags = (OpcUaTag(node_id="ns=2;i=4", name="temp"),)
    config = _call(OpcUaBridgeConfig, endpoint_url=ENDPOINT, tags=tags, **settings)
    record = config.to_audit_record()
    assert record["server_certificate"] == "server.pem"
    assert "own.key" not in json.dumps(record)
    with pytest.raises(ValueError, match=missing):
        _call(
            OpcUaBridgeConfig,
            endpoint_url=ENDPOINT,
            tags=tags,
            **{**settings, missing: None},
        )


def test_config_rejects_non_positive_timeout() -> None:
    with pytest.raises(ValueError, match="request_timeout_s"):
        OpcUaBridgeConfig(
            endpoint_url=ENDPOINT,
            tags=(OpcUaTag(node_id="ns=2;i=4", name="temp"),),
            request_timeout_s=0.0,
        )


# ---------------------------------------------------------------------
# Phase extraction (dependency-free)
# ---------------------------------------------------------------------


def _bridge() -> OpcUaPhaseBridge:
    return OpcUaPhaseBridge.from_tags(
        ENDPOINT,
        [
            OpcUaTag(node_id="ns=2;i=4", name="temp", sample_rate_hz=64.0),
            OpcUaTag(node_id="ns=2;i=5", name="flow", scale=2.0, offset=1.0),
        ],
    )


def test_extract_phases_returns_state_per_tag() -> None:
    bridge = _bridge()
    sinusoid = (0.5 + 0.1 * np.sin(2.0 * np.pi * 2.0 * np.arange(128) / 64.0)).tolist()
    phases = bridge.extract_phases({"temp": sinusoid, "flow": [0.3, 0.4, 0.5, 0.6]})
    assert set(phases) == {"temp", "flow"}
    assert phases["temp"].channel == "P"
    assert phases["temp"].node_id == "temp"
    assert np.isfinite(phases["temp"].theta)
    assert 0.0 <= phases["temp"].quality <= 1.0


def test_extract_phases_applies_scale_and_offset() -> None:
    bridge = OpcUaPhaseBridge.from_tags(
        ENDPOINT,
        [OpcUaTag(node_id="ns=2;i=4", name="temp", scale=10.0, offset=-1.0)],
    )
    base = bridge.extract_phases({"temp": [0.1, 0.2, 0.3, 0.4]})
    # Calibrated series differs from the raw one, so amplitude scales with it.
    raw = OpcUaPhaseBridge.from_tags(
        ENDPOINT, [OpcUaTag(node_id="ns=2;i=4", name="temp")]
    ).extract_phases({"temp": [0.1, 0.2, 0.3, 0.4]})
    assert base["temp"].amplitude != pytest.approx(raw["temp"].amplitude)


def test_extract_phases_uses_declared_wavelet_extractor() -> None:
    sample_rate_hz = 128.0
    frequency_hz = 8.0
    bridge = OpcUaPhaseBridge.from_tags(
        ENDPOINT,
        [
            OpcUaTag(
                node_id="ns=2;i=44",
                name="vibration",
                sample_rate_hz=sample_rate_hz,
                extractor_type="wavelet",
            )
        ],
    )
    signal = np.sin(
        2.0 * np.pi * frequency_hz * np.arange(512) / sample_rate_hz
    ).tolist()

    phases = bridge.extract_phases({"vibration": signal})

    assert set(phases) == {"vibration"}
    assert phases["vibration"].node_id == "vibration"
    assert phases["vibration"].omega == pytest.approx(
        2.0 * np.pi * frequency_hz, rel=0.25
    )
    assert phases["vibration"].quality > 0.5
    config = bridge.to_audit_record()["config"]
    assert isinstance(config, dict)
    tags = config["tags"]
    assert isinstance(tags, list)
    tag_record = tags[0]
    assert isinstance(tag_record, dict)
    assert tag_record["extractor_type"] == "wavelet"


def test_extract_phases_missing_tag_rejected() -> None:
    bridge = _bridge()
    with pytest.raises(ValueError, match="missing samples for tag 'flow'"):
        bridge.extract_phases({"temp": [0.1, 0.2]})


def test_extract_phases_empty_series_rejected() -> None:
    bridge = OpcUaPhaseBridge.from_tags(
        ENDPOINT, [OpcUaTag(node_id="ns=2;i=4", name="temp")]
    )
    with pytest.raises(ValueError, match="has no samples"):
        bridge.extract_phases({"temp": []})


def test_extract_phases_non_finite_sample_rejected() -> None:
    bridge = OpcUaPhaseBridge.from_tags(
        ENDPOINT, [OpcUaTag(node_id="ns=2;i=4", name="temp")]
    )
    with pytest.raises(ValueError, match="sample"):
        bridge.extract_phases({"temp": [0.1, float("inf")]})


# ---------------------------------------------------------------------
# Injected synchronous reader
# ---------------------------------------------------------------------


def test_collect_samples_polls_each_tag() -> None:
    bridge = _bridge()
    values = {"ns=2;i=4": 1.5, "ns=2;i=5": 2.5}
    samples = bridge.collect_samples(lambda nid: values[nid], samples_per_tag=3)
    assert samples == {"temp": [1.5, 1.5, 1.5], "flow": [2.5, 2.5, 2.5]}


def test_collect_samples_rejects_bad_count() -> None:
    bridge = _bridge()
    with pytest.raises(ValueError, match="samples_per_tag"):
        bridge.collect_samples(lambda nid: 1.0, samples_per_tag=0)


def test_collect_samples_rejects_non_finite_reading() -> None:
    bridge = OpcUaPhaseBridge.from_tags(
        ENDPOINT, [OpcUaTag(node_id="ns=2;i=4", name="temp")]
    )
    with pytest.raises(ValueError, match="reading"):
        bridge.collect_samples(lambda nid: float("nan"), samples_per_tag=1)


def test_bridge_audit_record() -> None:
    bridge = _bridge()
    record = bridge.to_audit_record()
    assert record["asyncua_available"] is True
    assert json.loads(json.dumps(record)) == record


# ---------------------------------------------------------------------
# Live read (real client, two asyncua servers on loopback)
# ---------------------------------------------------------------------


class Endpoint(NamedTuple):
    """The address of a server and the names of its variables."""

    url: str
    node: str
    clocks: tuple[str, ...] = ()


Identities = dict[str, tuple[str, str]]


def _identity(folder: Path, name: str, *names: x509.GeneralName) -> tuple[str, str]:
    """Write a self-signed certificate and its key and return both paths."""
    key = cert_gen.generate_private_key()
    certificate = cert_gen.generate_self_signed_app_certificate(
        key, name, {}, list(names), [], days=1
    )
    paths = folder / f"{name}.pem", folder / f"{name}.key"
    paths[0].write_bytes(certificate.public_bytes(Encoding.PEM))
    paths[1].write_bytes(cert_gen.dump_private_key_as_pem(key))
    return str(paths[0]), str(paths[1])


@pytest.fixture(scope="module")
def identities(tmp_path_factory: pytest.TempPathFactory) -> Identities:
    """Return a server, a client, a stranger and a client without a URI."""
    folder = tmp_path_factory.mktemp("opcua")
    made = {
        name: _identity(folder, name, x509.UniformResourceIdentifier(f"urn:spo:{name}"))
        for name in ("server", "client", "stranger")
    }
    made["nameless"] = _identity(folder, "nameless", x509.DNSName("localhost"))
    return made


@contextmanager
def _serve(identity: tuple[str, str] | None = None) -> Iterator[Endpoint]:
    """Serve one variable; with an identity only over secured connections."""
    with socket.create_server(("127.0.0.1", 0)) as probe:
        url = f"opc.tcp://127.0.0.1:{probe.getsockname()[1]}/spo/test"
    server = Server(sync_wrapper_timeout=600)  # slow to build under coverage
    server.set_endpoint(url)
    if identity is not None:
        server.load_certificate(identity[0])
        server.load_private_key(identity[1], format="pem")
        server.set_security_policy(
            [
                ua.SecurityPolicyType.Basic256Sha256_Sign,
                ua.SecurityPolicyType.Basic256Sha256_SignAndEncrypt,
                ua.SecurityPolicyType.Aes128Sha256RsaOaep_SignAndEncrypt,
                ua.SecurityPolicyType.Aes256Sha256RsaPss_SignAndEncrypt,
            ]
        )
    namespace = server.register_namespace("spo-opcua-test")
    variable = server.nodes.objects.add_variable(namespace, "Temp", 3.5)

    def now(_node: ua.NodeId, _attribute: ua.AttributeIds) -> ua.DataValue:
        """Return the moment of the reading."""
        return ua.DataValue(ua.Variant(time.perf_counter(), ua.VariantType.Double))

    clocks = [
        server.nodes.objects.add_variable(namespace, name, 0.0)
        for name in ("Clock", "Twin")
    ]
    for node in clocks:
        server.set_attribute_value_callback(node.nodeid, now)
    names = tuple(node.nodeid.to_string() for node in clocks)
    with server:
        yield Endpoint(url, variable.nodeid.to_string(), names)


@pytest.fixture(scope="module")
def open_server() -> Iterator[Endpoint]:
    """Return the address and the node of a server without security."""
    with _serve() as endpoint:
        yield endpoint


@pytest.fixture(scope="module")
def secured_server(identities: Identities) -> Iterator[Endpoint]:
    """Return the address and the node of a server that wants security."""
    with _serve(identities["server"]) as endpoint:
        yield endpoint


def _live_bridge(
    endpoint: Endpoint, *, sample_rate_hz: float = 1.0
) -> OpcUaPhaseBridge:
    """Return a bridge without security for the one variable."""
    tag = OpcUaTag(node_id=endpoint[1], name="temp", sample_rate_hz=sample_rate_hz)
    return OpcUaPhaseBridge.from_tags(endpoint[0], [tag])


def _secured_bridge(
    endpoint: Endpoint,
    identities: Identities,
    *,
    policy: str = "Basic256Sha256",
    mode: str = "SignAndEncrypt",
    client: str = "client",
    server: str = "server",
) -> OpcUaPhaseBridge:
    """Return a bridge that expects the certificate of ``server``."""
    return OpcUaPhaseBridge.from_tags(
        endpoint[0],
        [OpcUaTag(node_id=endpoint[1], name="temp")],
        security_policy=policy,
        security_mode=mode,
        client_certificate=identities[client][0],
        client_private_key=identities[client][1],
        server_certificate=identities[server][0],
    )


async def test_read_live_uses_a_connected_client(open_server: Endpoint) -> None:
    """The caller may keep one connection for several readings."""
    bridge = _live_bridge(open_server, sample_rate_hz=4.0)
    client = bridge.connect()
    async with client:
        for count in (1, 2):
            samples = await bridge.read_live(client, samples_per_tag=count)
            assert samples == {"temp": [3.5] * count}


async def test_collect_live_connects_and_reads(open_server: Endpoint) -> None:
    """The series of a live reading goes into the extraction as it is."""
    bridge = _live_bridge(open_server)
    samples = await bridge.collect_live(samples_per_tag=3, interval_s=0.001)
    assert samples == {"temp": [3.5, 3.5, 3.5]}
    assert np.isfinite(bridge.extract_phases(samples)["temp"].theta)


async def test_every_tag_is_read_at_its_own_rate(open_server: Endpoint) -> None:
    """The variables are clocks, so the samples are the times of the readings.

    The bridge refuses a reading that is late by a whole period. A busy machine can
    be late by that much, so the rates fall until it keeps them.
    """
    for stretch in (1, 4, 16, 64):
        periods = {"slow": 0.5 * stretch, "fast": 0.25 * stretch}
        tags = [
            OpcUaTag(node_id=node, name=name, sample_rate_hz=1.0 / period)
            for node, (name, period) in zip(
                open_server.clocks, periods.items(), strict=True
            )
        ]
        bridge = OpcUaPhaseBridge.from_tags(open_server.url, tags)
        with suppress(TimeoutError):
            samples = await bridge.collect_live(samples_per_tag=4)
            break
    else:
        pytest.fail("no reading was in time, not even at one in 16 s")
    for name, period in periods.items():
        elapsed = np.array(samples[name]) - samples[name][0]
        np.testing.assert_allclose(elapsed, period * np.arange(4), atol=1.1 * period)
        assert elapsed[-1] > 2.0 * period


async def test_a_rate_the_server_cannot_keep_is_refused(open_server: Endpoint) -> None:
    """A slower series would shift every frequency without a sign."""
    bridge = _live_bridge(open_server, sample_rate_hz=1e6)
    with pytest.raises(TimeoutError, match=r"'temp' cannot be read at 1e\+06 Hz"):
        await bridge.collect_live(samples_per_tag=50)


async def test_read_live_rejects_bad_count(open_server: Endpoint) -> None:
    bridge = _live_bridge(open_server)
    with pytest.raises(ValueError, match="samples_per_tag"):
        await bridge.read_live(bridge.connect(), samples_per_tag=0)


async def test_read_live_rejects_negative_interval(open_server: Endpoint) -> None:
    bridge = _live_bridge(open_server)
    with pytest.raises(ValueError, match="interval_s"):
        await bridge.read_live(bridge.connect(), samples_per_tag=1, interval_s=-1.0)


async def test_read_live_accepts_a_client_of_another_library() -> None:
    """The documented protocol is ``get_node`` with text and ``read_value``.

    Without a pause between the samples the clock of the machine has no part.
    """

    class Node:
        """A reading of a client that keeps its nodes by text."""

        def __init__(self, value: float) -> None:
            self.value = value

        async def read_value(self) -> float:
            """Return the value of the node."""
            return self.value

    class OtherClient:
        """A client that knows the two nodes of the bridge."""

        def get_node(self, node_id: str) -> Node:
            """Return the node with the configured text."""
            return {"ns=2;i=4": Node(1.0), "ns=2;i=5": Node(2.0)}[node_id]

    samples = await _bridge().read_live(
        OtherClient(), samples_per_tag=2, interval_s=0.0
    )
    assert samples == {"temp": [1.0, 1.0], "flow": [2.0, 2.0]}


@pytest.mark.parametrize(
    ("policy", "mode", "name"),
    [
        ("Basic256Sha256", "Sign", "Basic256Sha256"),
        ("Basic256Sha256", "SignAndEncrypt", "Basic256Sha256"),
        ("Aes128Sha256RsaOaep", "SignAndEncrypt", "Aes128_Sha256_RsaOaep"),
        ("Aes256Sha256RsaPss", "SignAndEncrypt", "Aes256_Sha256_RsaPss"),
    ],
)
async def test_the_configured_security_is_used(
    secured_server: Endpoint, identities: Identities, policy: str, mode: str, name: str
) -> None:
    """The connection has the policy and the mode the configuration names."""
    bridge = _secured_bridge(secured_server, identities, policy=policy, mode=mode)
    client = await bridge.prepare_client()
    async with client:
        used = client.security_policy
        assert await bridge.read_live(client, samples_per_tag=1) == {"temp": [3.5]}
    assert used.URI.endswith(f"/SecurityPolicy#{name}")
    assert used.Mode is ua.MessageSecurityMode[mode]
    assert client.application_uri == "urn:spo:client"


async def test_certificates_may_be_der_files(
    tmp_path: Path, secured_server: Endpoint, identities: Identities
) -> None:
    """The content of a file tells its format, not its name."""
    pem = Path(identities["server"][0]).read_bytes()
    der = tmp_path / "server.crt"
    der.write_bytes(x509.load_pem_x509_certificate(pem).public_bytes(Encoding.DER))
    known = {**identities, "der": (str(der), "")}
    bridge = _secured_bridge(secured_server, known, server="der")
    assert await bridge.collect_live(samples_per_tag=1) == {"temp": [3.5]}


async def test_another_server_is_refused(
    secured_server: Endpoint, identities: Identities
) -> None:
    """A server without the key of the configured certificate gives no value."""
    bridge = _secured_bridge(secured_server, identities, server="stranger")
    with pytest.raises((ConnectionError, TimeoutError, ua.UaError)):
        await bridge.collect_live(samples_per_tag=1)


async def test_an_open_server_gets_no_secured_client(
    open_server: Endpoint, identities: Identities
) -> None:
    """The bridge never falls back to a connection without security."""
    bridge = _secured_bridge(open_server, identities)
    with pytest.raises((ConnectionError, TimeoutError, ua.UaError)):
        await bridge.collect_live(samples_per_tag=1)


def test_connect_does_not_open_a_configured_security(identities: Identities) -> None:
    """The synchronous method cannot read the certificates and says so."""
    bridge = _secured_bridge(Endpoint(ENDPOINT, "ns=2;i=4"), identities)
    with pytest.raises(RuntimeError, match="prepare_client"):
        bridge.connect()


async def test_the_client_certificate_must_name_the_application(
    identities: Identities,
) -> None:
    """Servers compare the application URI, so a certificate without one fails."""
    bridge = _secured_bridge(
        Endpoint(ENDPOINT, "ns=2;i=4"), identities, client="nameless"
    )
    with pytest.raises(ValueError, match="names no application URI"):
        await bridge.prepare_client()


def test_the_bridge_says_what_is_missing_without_the_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without ``asyncua`` the module loads and only live reading is refused."""
    monkeypatch.setitem(sys.modules, "asyncua", None)
    spec = importlib.util.spec_from_file_location(
        "opcua_bridge_without_asyncua", opcua_bridge.__file__
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)

    assert module.HAS_ASYNCUA is False
    tag = module.OpcUaTag(node_id="ns=2;i=4", name="temp")
    with pytest.raises(RuntimeError, match="asyncua is not installed"):
        module.OpcUaPhaseBridge.from_tags(ENDPOINT, [tag]).connect()
