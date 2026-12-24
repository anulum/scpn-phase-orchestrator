# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — MQTT edge sensor bridge tests

"""Tests for the MQTT phase bridge.

The configuration, payload decoding, message ingestion, and phase extraction are
exercised without a broker. The live part runs the real ``paho-mqtt`` client
against a scripted broker on a loopback socket, with and without TLS.
"""

from __future__ import annotations

import importlib.util
import ipaddress
import json
import socket
import ssl
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from cryptography import x509
from paho.mqtt.client import CallbackAPIVersion, Client

from scpn_phase_orchestrator.adapters import mqtt_bridge
from scpn_phase_orchestrator.adapters.mqtt_bridge import (
    HAS_PAHO_MQTT,
    MqttBridgeConfig,
    MqttPhaseBridge,
    MqttTag,
)
from tests.local_pki import issue

HOST = "broker.local"


# ---------------------------------------------------------------------
# Configuration validation
# ---------------------------------------------------------------------


def test_tag_round_trips_audit_record() -> None:
    tag = MqttTag(
        topic="plant/temp",
        name="temp",
        extractor_type="physical",
        payload_format="json",
    )
    record = tag.to_audit_record()
    assert record["topic"] == "plant/temp"
    assert record["extractor_type"] == "hilbert"
    assert record["payload_format"] == "json"
    assert tag.extractor_type == "hilbert"
    assert json.loads(json.dumps(record)) == record


def test_tag_rejects_empty_topic() -> None:
    with pytest.raises(ValueError, match="topic"):
        MqttTag(topic="  ", name="temp")


@pytest.mark.parametrize(
    "topic", ["plant/+/temp", "plant/#", "$share/group/plant/temp", "a\0b", "a\ud800"]
)
def test_tag_rejects_a_topic_no_message_can_carry(topic: str) -> None:
    """Messages arrive under one concrete name, so such a tag stayed empty."""
    with pytest.raises(ValueError, match="topic must name one topic"):
        MqttTag(topic=topic, name="temp")


def test_tag_limits_the_length_of_a_topic() -> None:
    """The protocol counts the bytes of a topic in 16 bits."""
    assert MqttTag(topic="é" * 32767 + "a", name="temp").name == "temp"
    with pytest.raises(ValueError, match="at most 65535 bytes"):
        MqttTag(topic="é" * 32768, name="temp")


def test_tag_rejects_unknown_channel() -> None:
    with pytest.raises(ValueError, match="channel"):
        MqttTag(topic="t", name="temp", channel="Z")


def test_tag_rejects_bad_sample_rate() -> None:
    with pytest.raises(ValueError, match="sample_rate_hz"):
        MqttTag(topic="t", name="temp", sample_rate_hz=0.0)


def test_tag_rejects_non_waveform_extractor_type() -> None:
    with pytest.raises(ValueError, match="extractor_type"):
        MqttTag(topic="t", name="temp", extractor_type="event")


def test_tag_rejects_unknown_payload_format() -> None:
    with pytest.raises(ValueError, match="payload_format"):
        MqttTag(topic="t", name="temp", payload_format="binary")


def test_tag_rejects_non_finite_scale() -> None:
    with pytest.raises(ValueError, match="scale"):
        MqttTag(topic="t", name="temp", scale=float("inf"))


def test_config_round_trips_audit_record() -> None:
    config = MqttBridgeConfig(broker_host=HOST, tags=(MqttTag(topic="t", name="temp"),))
    record = config.to_audit_record()
    assert record["broker_host"] == HOST
    assert json.loads(json.dumps(record)) == record


def test_config_rejects_empty_host() -> None:
    with pytest.raises(ValueError, match="broker_host"):
        MqttBridgeConfig(broker_host="", tags=(MqttTag(topic="t", name="temp"),))


def test_config_rejects_bad_port() -> None:
    with pytest.raises(ValueError, match="broker_port"):
        MqttBridgeConfig(
            broker_host=HOST, tags=(MqttTag(topic="t", name="temp"),), broker_port=0
        )


def test_config_rejects_bad_keepalive() -> None:
    with pytest.raises(ValueError, match="keepalive_s"):
        MqttBridgeConfig(
            broker_host=HOST, tags=(MqttTag(topic="t", name="temp"),), keepalive_s=0
        )


def test_config_rejects_empty_client_id() -> None:
    with pytest.raises(ValueError, match="client_id"):
        MqttBridgeConfig(
            broker_host=HOST, tags=(MqttTag(topic="t", name="temp"),), client_id=""
        )


def test_config_rejects_no_tags() -> None:
    with pytest.raises(ValueError, match="at least one tag"):
        MqttBridgeConfig(broker_host=HOST, tags=())


def test_config_rejects_duplicate_topics() -> None:
    with pytest.raises(ValueError, match="topics must be unique"):
        MqttBridgeConfig(
            broker_host=HOST,
            tags=(MqttTag(topic="t", name="a"), MqttTag(topic="t", name="b")),
        )


def test_config_rejects_duplicate_names() -> None:
    with pytest.raises(ValueError, match="names must be unique"):
        MqttBridgeConfig(
            broker_host=HOST,
            tags=(MqttTag(topic="a", name="x"), MqttTag(topic="b", name="x")),
        )


# ---------------------------------------------------------------------
# Payload decoding
# ---------------------------------------------------------------------


def _bridge() -> MqttPhaseBridge:
    return MqttPhaseBridge.from_tags(
        HOST,
        [
            MqttTag(topic="plant/temp", name="temp", sample_rate_hz=16.0),
            MqttTag(
                topic="plant/flow",
                name="flow",
                scale=2.0,
                offset=1.0,
                payload_format="json",
            ),
        ],
    )


def test_decode_raw_payload() -> None:
    bridge = _bridge()
    assert bridge.decode_payload(bridge.config.tags[0], "0.5") == pytest.approx(0.5)
    assert bridge.decode_payload(bridge.config.tags[0], b"0.25") == pytest.approx(0.25)


def test_decode_raw_rejects_non_number() -> None:
    bridge = _bridge()
    with pytest.raises(ValueError, match="not a number"):
        bridge.decode_payload(bridge.config.tags[0], "hot")


def test_decode_raw_rejects_non_finite() -> None:
    bridge = _bridge()
    with pytest.raises(ValueError, match="must be finite"):
        bridge.decode_payload(bridge.config.tags[0], "inf")


def test_decode_json_number_and_object() -> None:
    bridge = _bridge()
    flow = bridge.config.tags[1]
    assert bridge.decode_payload(flow, "1.0") == pytest.approx(3.0)  # 2*1 + 1
    assert bridge.decode_payload(flow, '{"value": 0.5}') == pytest.approx(2.0)


def test_decode_json_rejects_invalid_json() -> None:
    bridge = _bridge()
    with pytest.raises(ValueError, match="not valid JSON"):
        bridge.decode_payload(bridge.config.tags[1], "{bad}")


def test_decode_json_rejects_non_real_value() -> None:
    bridge = _bridge()
    with pytest.raises(ValueError, match="value"):
        bridge.decode_payload(bridge.config.tags[1], '{"value": "x"}')


# ---------------------------------------------------------------------
# Ingestion and extraction
# ---------------------------------------------------------------------


def test_ingest_messages_groups_by_topic_and_ignores_unknown() -> None:
    bridge = _bridge()
    messages: list[tuple[str, bytes | str]] = [
        ("plant/temp", "1.0"),
        ("plant/flow", "0.5"),
        ("other/topic", "9.9"),
        ("plant/temp", b"1.1"),
    ]
    samples = bridge.ingest_messages(messages)
    assert samples["temp"] == [1.0, 1.1]
    assert samples["flow"] == [2.0]  # json 0.5 -> 2*0.5 + 1


def test_extract_phases_returns_state_per_tag() -> None:
    bridge = _bridge()
    sinusoid = (0.5 + 0.1 * np.sin(2.0 * np.pi * np.arange(64) / 16.0)).tolist()
    phases = bridge.extract_phases({"temp": sinusoid, "flow": [0.3, 0.4, 0.5, 0.6]})
    assert set(phases) == {"temp", "flow"}
    assert phases["temp"].channel == "P"
    assert np.isfinite(phases["temp"].theta)


def test_extract_phases_uses_declared_zero_crossing_extractor() -> None:
    sample_rate_hz = 64.0
    frequency_hz = 4.0
    bridge = MqttPhaseBridge.from_tags(
        HOST,
        [
            MqttTag(
                topic="plant/tach",
                name="tach",
                sample_rate_hz=sample_rate_hz,
                extractor_type="zero_crossing",
            )
        ],
    )
    signal = np.sin(
        2.0 * np.pi * frequency_hz * np.arange(256) / sample_rate_hz
    ).tolist()

    phases = bridge.extract_phases({"tach": signal})

    assert set(phases) == {"tach"}
    assert phases["tach"].node_id == "tach"
    assert phases["tach"].omega == pytest.approx(2.0 * np.pi * frequency_hz, rel=0.05)
    assert phases["tach"].quality > 0.95
    config = bridge.to_audit_record()["config"]
    assert isinstance(config, dict)
    tags = config["tags"]
    assert isinstance(tags, list)
    tag_record = tags[0]
    assert isinstance(tag_record, dict)
    assert tag_record["extractor_type"] == "zero_crossing"


def test_extract_phases_missing_tag_rejected() -> None:
    bridge = _bridge()
    with pytest.raises(ValueError, match="missing samples for tag 'flow'"):
        bridge.extract_phases({"temp": [0.1, 0.2]})


def test_extract_phases_empty_series_rejected() -> None:
    bridge = MqttPhaseBridge.from_tags(HOST, [MqttTag(topic="t", name="temp")])
    with pytest.raises(ValueError, match="has no samples"):
        bridge.extract_phases({"temp": []})


def test_extract_phases_non_finite_sample_rejected() -> None:
    bridge = MqttPhaseBridge.from_tags(HOST, [MqttTag(topic="t", name="temp")])
    with pytest.raises(ValueError, match="sample"):
        bridge.extract_phases({"temp": [0.1, float("nan")]})


def test_bridge_audit_record() -> None:
    bridge = _bridge()
    record = bridge.to_audit_record()
    assert record["paho_mqtt_available"] == HAS_PAHO_MQTT
    assert json.loads(json.dumps(record)) == record


# ---------------------------------------------------------------------
# Live subscribe (real client, scripted broker on loopback)
# ---------------------------------------------------------------------

Message = tuple[str, bytes]


@dataclass(frozen=True)
class _Session:
    """What the broker does with one connection."""

    messages: tuple[Message, ...] = ()
    retained: tuple[Message, ...] = ()
    login: int | None = 0
    granted: int = 0
    topics: int = 1
    hang_up: bool = False


def _packet(kind: int, body: bytes) -> bytes:
    """Return one MQTT 3.1.1 control packet with a body below 128 bytes."""
    return bytes([kind, len(body)]) + body


def _publish(kind: int, messages: tuple[Message, ...]) -> bytes:
    """Return the PUBLISH packets of ``messages`` with quality of service 0."""
    return b"".join(
        _packet(kind, len(topic).to_bytes(2, "big") + topic.encode() + payload)
        for topic, payload in messages
    )


def _serve(connection: socket.socket, session: _Session) -> None:
    """Answer one client until it leaves or the session ends."""
    subscriptions = 0
    with connection, connection.makefile("rb") as stream:
        while header := stream.read(2):
            body = stream.read(header[1])
            if header[0] >> 4 == 1 and session.login is not None:
                connection.sendall(_packet(0x20, bytes([0, session.login])))
            elif header[0] >> 4 == 8:
                subscriptions += 1
                connection.sendall(_packet(0x90, body[:2] + bytes([session.granted])))
                if subscriptions == session.topics:
                    connection.sendall(
                        _publish(0x31, session.retained)
                        + _publish(0x30, session.messages)
                    )
                    if session.hang_up:
                        return


@contextmanager
def _broker(
    *sessions: _Session, context: ssl.SSLContext | None = None
) -> Iterator[int]:
    """Serve one connection after the other on loopback, as the sessions say."""
    server = socket.create_server(("127.0.0.1", 0))
    server.settimeout(10)

    def serve() -> None:
        """Accept one client for every session."""
        for session in sessions:
            connection, _ = server.accept()
            connection.settimeout(10)
            if context is not None:
                try:
                    connection = context.wrap_socket(connection, server_side=True)
                except OSError:  # the client refused the certificate
                    connection.close()
                    return
            _serve(connection, session)

    thread = threading.Thread(target=serve)
    thread.start()
    try:
        yield int(server.getsockname()[1])
    finally:
        thread.join(15)
        server.close()


def _live_bridge(port: int, *names: str, use_tls: bool = False) -> MqttPhaseBridge:
    """Return a bridge for JSON tags, each on the topic of its name."""
    tags = tuple(
        MqttTag(topic=name, name=name, payload_format="json")
        for name in names or ("temp",)
    )
    return MqttPhaseBridge(
        MqttBridgeConfig(
            broker_host="127.0.0.1", tags=tags, broker_port=port, use_tls=use_tls
        )
    )


def test_collect_live_reads_a_broker() -> None:
    """Every series holds the asked number of samples of its own topic."""
    session = _Session(
        messages=(
            ("temp", b"1.5"),
            ("temp", b'{"value": 2.5}'),
            ("temp", b"9"),
            ("other", b"9"),
            ("flow", b"3"),
            ("flow", b"4"),
        ),
        topics=2,
    )
    with _broker(session) as port:
        bridge = _live_bridge(port, "temp", "flow")
        samples = bridge.collect_live(samples_per_tag=2, timeout_s=10.0)
    assert samples == {"temp": [1.5, 2.5], "flow": [3.0, 4.0]}


def test_collect_live_returns_what_arrived_in_time() -> None:
    """A topic that publishes too little leaves a short series."""
    with _broker(_Session(messages=(("temp", b"1"), ("temp", b"2")))) as port:
        samples = _live_bridge(port).collect_live(samples_per_tag=5, timeout_s=1.0)
    assert samples == {"temp": [1.0, 2.0]}


def test_collect_live_leaves_out_a_retained_value() -> None:
    """The stored value of an earlier day is no sample of this series."""
    session = _Session(
        retained=(("temp", b"99"),), messages=(("temp", b"1"), ("temp", b"2"))
    )
    with _broker(session) as port:
        samples = _live_bridge(port).collect_live(samples_per_tag=2, timeout_s=10.0)
    assert samples == {"temp": [1.0, 2.0]}


def test_collect_live_starts_anew_after_a_lost_connection() -> None:
    """The client subscribes again, and no series has a gap in it."""
    first = _Session(messages=(("temp", b"1"), ("temp", b"2")), hang_up=True)
    second = _Session(messages=(("temp", b"7"), ("temp", b"8"), ("temp", b"9")))
    with _broker(first, second) as port:
        samples = _live_bridge(port).collect_live(samples_per_tag=3, timeout_s=20.0)
    assert samples == {"temp": [7.0, 8.0, 9.0]}


@pytest.mark.parametrize(
    ("session", "reason"),
    [
        (_Session(login=5), "refused the login: Not authorized"),
        (_Session(granted=128), "refused topic 'temp'"),
        (_Session(login=None), "no connection to the MQTT broker at the end of 1 s"),
    ],
)
def test_collect_live_says_why_there_is_no_data(session: _Session, reason: str) -> None:
    """A refusal is no empty series, and it does not wait for the time limit."""
    limit = 1.0 if session.login is None else 60.0
    started = time.monotonic()
    with _broker(session) as port, pytest.raises(ConnectionError, match=reason):
        _live_bridge(port).collect_live(samples_per_tag=1, timeout_s=limit)
    assert time.monotonic() - started < 30


@pytest.mark.parametrize(
    ("session", "reason"),
    [(_Session(login=5), "login"), (_Session(granted=128), "topic")],
)
def test_collect_live_understands_the_older_callbacks(
    session: _Session, reason: str
) -> None:
    """A caller's own client may still use the first version of the callbacks."""
    with pytest.warns(DeprecationWarning, match="Callback API version 1"):
        client = Client(CallbackAPIVersion.VERSION1, client_id="own")
    with _broker(session) as port, pytest.raises(ConnectionError, match=reason):
        _live_bridge(port).collect_live(
            samples_per_tag=1, timeout_s=60.0, client=client
        )


@pytest.mark.parametrize("payload", [b"{", b"[]", b"\xff", b"1" + b"0" * 60 + b"x"])
def test_collect_live_reports_a_message_it_cannot_decode(payload: bytes) -> None:
    """The caller gets the decoder's error at once, not a short series in the end."""
    started = time.monotonic()
    session = _Session(messages=(("temp", b"1.5"), ("temp", payload), ("temp", b"2")))
    with _broker(session) as port, pytest.raises(ValueError):
        _live_bridge(port).collect_live(samples_per_tag=3, timeout_s=60.0)
    assert time.monotonic() - started < 30


def test_collect_live_rejects_bad_count() -> None:
    with pytest.raises(ValueError, match="samples_per_tag"):
        _bridge().collect_live(samples_per_tag=0)


def test_collect_live_rejects_bad_timeout() -> None:
    with pytest.raises(ValueError, match="timeout_s"):
        _bridge().collect_live(samples_per_tag=1, timeout_s=0.0)


@pytest.mark.parametrize(
    ("certificate_for", "trusted", "refusal"),
    [
        ("127.0.0.1", True, None),
        ("127.0.0.1", False, "self-signed certificate in certificate chain|issuer"),
        ("127.0.0.2", True, "IP address mismatch"),
    ],
)
def test_collect_live_checks_the_broker_over_tls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    certificate_for: str,
    trusted: bool,
    refusal: str | None,
) -> None:
    """TLS reads only from a broker with a trusted certificate for its address."""
    authority = issue(tmp_path, "authority", [], None)
    issue(tmp_path, "stranger", [], None)
    address = x509.IPAddress(ipaddress.ip_address(certificate_for))
    issue(tmp_path, "broker", [address], authority)
    monkeypatch.setenv(
        "SSL_CERT_FILE",
        str(tmp_path / ("authority.pem" if trusted else "stranger.pem")),
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(tmp_path / "broker.pem", tmp_path / "broker.key")

    with _broker(_Session(messages=(("temp", b"1"),)), context=context) as port:
        bridge = _live_bridge(port, use_tls=True)
        if refusal is None:
            samples = bridge.collect_live(samples_per_tag=1, timeout_s=10.0)
            assert samples == {"temp": [1.0]}
        else:
            with pytest.raises(ssl.SSLCertVerificationError, match=refusal):
                bridge.collect_live(samples_per_tag=1, timeout_s=10.0)


def test_the_bridge_says_what_is_missing_without_the_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without ``paho-mqtt`` the module loads and only live reading is refused."""
    monkeypatch.setitem(sys.modules, "paho.mqtt", None)
    monkeypatch.delitem(sys.modules, "paho.mqtt.client")
    spec = importlib.util.spec_from_file_location(
        "mqtt_bridge_without_paho", mqtt_bridge.__file__
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)

    assert module.HAS_PAHO_MQTT is False
    tag = module.MqttTag(topic="t", name="temp")
    with pytest.raises(RuntimeError, match="install the 'mqtt' extra"):
        module.MqttPhaseBridge.from_tags(HOST, [tag]).connect()
