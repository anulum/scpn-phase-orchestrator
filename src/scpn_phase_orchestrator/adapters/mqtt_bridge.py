# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — MQTT edge sensor bridge

"""MQTT bridge for edge/IoT sensor phase extraction.

Subscribes to MQTT topics carrying oscillator-relevant process measurements and
maps each topic's sampled waveform to a physical-channel phase state via the
tag's declared waveform extractor. Tags default to Hilbert extraction and can
select the wavelet-ridge or zero-crossing extractor where those algorithms match
the measured signal.

Like the OPC-UA bridge, the bulk is testable without a broker:

* **Configuration** — :class:`MqttTag` and :class:`MqttBridgeConfig` validate the
  broker endpoint and topic mapping eagerly.
* **Decoding and ingestion** — :meth:`MqttPhaseBridge.decode_payload` parses raw
  or JSON payloads, :meth:`MqttPhaseBridge.ingest_messages` folds a batch of
  ``(topic, payload)`` messages into per-tag sample series, and
  :meth:`MqttPhaseBridge.extract_phases` turns those series into
  :class:`PhaseState` objects — all with no network or ``paho-mqtt`` dependency.
* **Live subscribe** — :meth:`MqttPhaseBridge.collect_live` uses ``paho-mqtt``
  (optional dependency, ``mqtt`` extra) to subscribe and accumulate messages.

The bridge is read-only: it never publishes to the broker.
"""

from __future__ import annotations

import importlib.util
import json
import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Real
from typing import TYPE_CHECKING, Any

import numpy as np

from scpn_phase_orchestrator._json_input import decode_json
from scpn_phase_orchestrator.adapters._schema import (
    require_non_empty_str,
    require_tcp_port,
    require_waveform_extractor_type,
)
from scpn_phase_orchestrator.oscillators.base import PhaseExtractor, PhaseState
from scpn_phase_orchestrator.oscillators.factory import build_extractor

if TYPE_CHECKING:
    from paho.mqtt.client import Client

__all__ = [
    "HAS_PAHO_MQTT",
    "MqttBridgeConfig",
    "MqttPhaseBridge",
    "MqttTag",
]


# ``paho-mqtt`` is imported lazily inside ``connect`` so importing this module —
# for example under coverage — does not pull the optional dependency.
def _detect_paho_mqtt() -> bool:
    # ``find_spec`` on a submodule raises ModuleNotFoundError when the parent
    # package is absent, so guard the optional-dependency probe.
    """Import and return the paho-mqtt client, else raise."""
    try:
        return importlib.util.find_spec("paho.mqtt.client") is not None
    except (ImportError, ValueError):
        return False


HAS_PAHO_MQTT = _detect_paho_mqtt()

_VALID_CHANNELS = frozenset({"P", "R", "E", "S"})
_VALID_PAYLOAD_FORMATS = frozenset({"raw", "json"})
_MAX_TOPIC_BYTES = 65535
_NOT_IN_A_TOPIC_NAME = re.compile("[+#\\0\ud800-\udfff]")
_REFUSED_SUBSCRIPTION = 128


def _finite_real(value: object, *, field_name: str) -> float:
    """Return ``value`` as a finite real float, else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field_name} must be a finite real number")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{field_name} must be finite")
    return number


def _positive_real(value: object, *, field_name: str) -> float:
    """Return ``value`` as a strictly positive finite real, else raise."""
    number = _finite_real(value, field_name=field_name)
    if number <= 0.0:
        raise ValueError(f"{field_name} must be > 0")
    return number


def _positive_int(value: object, *, field_name: str) -> int:
    """Return ``value`` as a positive integer, else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field_name} must be a positive integer")
    return int(value)


def _require_topic_name(value: str) -> None:
    """Refuse a topic that a broker cannot deliver under the same name."""
    require_non_empty_str(value, field="topic")
    if value.startswith("$share/") or _NOT_IN_A_TOPIC_NAME.search(value):
        raise ValueError(
            "topic must name one topic, without wildcards or a shared subscription"
        )
    if len(value.encode("utf-8")) > _MAX_TOPIC_BYTES:
        raise ValueError(f"topic must have at most {_MAX_TOPIC_BYTES} bytes")


@dataclass(frozen=True)
class MqttTag:
    """Declares how one MQTT topic maps to a physical oscillator.

    Attributes
    ----------
    topic : str
        MQTT topic the sensor publishes to. It names one topic: the wildcards
        ``+`` and ``#`` and shared subscriptions are refused.
    name : str
        Oscillator name the extracted phase state is bound to.
    channel : str
        SPO channel label; one of ``"P"``, ``"R"``, ``"E"``, ``"S"``.
    scale, offset : float
        Affine calibration applied to each decoded value as ``scale * x + offset``.
    sample_rate_hz : float
        Publish rate of the topic in hertz, used by waveform phase extraction.
    extractor_type : str
        Waveform extractor type or channel alias. ``"physical"`` resolves to
        ``"hilbert"``; ``"wavelet"`` and ``"zero_crossing"`` select the
        corresponding physical-channel algorithms.
    payload_format : str
        ``"raw"`` (a decimal number as text) or ``"json"`` (a JSON number or a
        JSON object with a ``"value"`` field).
    """

    topic: str
    name: str
    channel: str = "P"
    scale: float = 1.0
    offset: float = 0.0
    sample_rate_hz: float = 1.0
    extractor_type: str = "hilbert"
    payload_format: str = "raw"

    def __post_init__(self) -> None:
        _require_topic_name(self.topic)
        require_non_empty_str(self.name, field="name")
        if self.channel not in _VALID_CHANNELS:
            raise ValueError(f"channel must be one of {sorted(_VALID_CHANNELS)}")
        _finite_real(self.scale, field_name="scale")
        _finite_real(self.offset, field_name="offset")
        _positive_real(self.sample_rate_hz, field_name="sample_rate_hz")
        object.__setattr__(
            self,
            "extractor_type",
            require_waveform_extractor_type(
                self.extractor_type, field="extractor_type"
            ),
        )
        if self.payload_format not in _VALID_PAYLOAD_FORMATS:
            raise ValueError(
                f"payload_format must be one of {sorted(_VALID_PAYLOAD_FORMATS)}"
            )

    def to_audit_record(self) -> dict[str, object]:
        """Return a JSON-safe audit mapping of the tag.

        Returns
        -------
        dict[str, object]
            Deterministic, JSON-safe mapping of the tag fields.
        """
        return {
            "topic": self.topic,
            "name": self.name,
            "channel": self.channel,
            "scale": self.scale,
            "offset": self.offset,
            "sample_rate_hz": self.sample_rate_hz,
            "extractor_type": self.extractor_type,
            "payload_format": self.payload_format,
        }


@dataclass(frozen=True)
class MqttBridgeConfig:
    """Validated MQTT connection and topic-mapping configuration.

    Attributes
    ----------
    broker_host : str
        MQTT broker hostname or address.
    tags : tuple[MqttTag, ...]
        Topics to subscribe to; topics and oscillator names must be unique.
    broker_port : int
        Broker TCP port (default ``1883``).
    keepalive_s : int
        Keep-alive interval in seconds for the live client.
    client_id : str
        MQTT client identifier.
    use_tls : bool
        Whether the live client should negotiate TLS.
    """

    broker_host: str
    tags: tuple[MqttTag, ...]
    broker_port: int = 1883
    keepalive_s: int = 60
    client_id: str = "spo-mqtt-bridge"
    use_tls: bool = False

    def __post_init__(self) -> None:
        require_non_empty_str(self.broker_host, field="broker_host")
        require_tcp_port(self.broker_port, field="broker_port")
        _positive_int(self.keepalive_s, field_name="keepalive_s")
        require_non_empty_str(self.client_id, field="client_id")
        if not self.tags:
            raise ValueError("at least one tag must be declared")
        topics = [tag.topic for tag in self.tags]
        if len(set(topics)) != len(topics):
            raise ValueError("tag topics must be unique")
        names = [tag.name for tag in self.tags]
        if len(set(names)) != len(names):
            raise ValueError("tag names must be unique")

    def to_audit_record(self) -> dict[str, object]:
        """Return a JSON-safe audit mapping of the configuration.

        Returns
        -------
        dict[str, object]
            Deterministic, JSON-safe mapping of the configuration fields.
        """
        return {
            "broker_host": self.broker_host,
            "broker_port": self.broker_port,
            "keepalive_s": self.keepalive_s,
            "client_id": self.client_id,
            "use_tls": self.use_tls,
            "tags": [tag.to_audit_record() for tag in self.tags],
        }


class _Collection:
    """One live reading: the callbacks of the client and the series they fill.

    The callbacks run in the client's thread. An exception that leaves one ends
    that thread, and the caller would wait for messages in vain, so every problem
    is kept for :meth:`result`.
    """

    def __init__(self, bridge: MqttPhaseBridge, client: Any, count: int) -> None:
        self.finished = threading.Event()
        self._bridge = bridge
        self._client = client
        self._count = count
        self._tags = {tag.topic: tag for tag in bridge.config.tags}
        self._samples: dict[str, list[float]] = {
            tag.name: [] for tag in bridge.config.tags
        }
        self._complete: dict[str, list[float]] = {}
        self._problems: list[Exception] = []
        self._topics: dict[int, str] = {}
        client.on_connect = self._on_connect
        client.on_subscribe = self._on_subscribe
        client.on_message = self._on_message

    def _fail(self, problem: Exception) -> None:
        """Keep the reason for the caller and end the collection."""
        self._problems.append(problem)
        self.finished.set()

    def _on_connect(
        self, _client: Any, _data: Any, _flags: Any, reason: Any, _more: Any = None
    ) -> None:
        """Subscribe after every login, because a new session has no topics."""
        if reason != 0:
            self._fail(ConnectionError(f"the MQTT broker refused the login: {reason}"))
            return
        for series in self._samples.values():
            series.clear()
        for topic in self._tags:
            self._topics[self._client.subscribe(topic)[1]] = topic

    def _on_subscribe(
        self, _client: Any, _data: Any, mid: int, granted: Any, _more: Any = None
    ) -> None:
        """Report a topic that the broker does not let this client read."""
        if any(code >= _REFUSED_SUBSCRIPTION for code in granted):
            topic = self._topics[mid]
            self._fail(ConnectionError(f"the MQTT broker refused topic {topic!r}"))

    def _on_message(self, _client: Any, _data: Any, message: Any) -> None:
        """Add the sample of one message to the series of its topic."""
        tag = self._tags.get(message.topic)
        if tag is None or message.retain or len(self._samples[tag.name]) >= self._count:
            return
        try:
            value = self._bridge.decode_payload(tag, message.payload)
        except ValueError as exc:
            self._fail(exc)
            return
        self._samples[tag.name].append(value)
        if all(len(series) >= self._count for series in self._samples.values()):
            self._complete = {name: list(s) for name, s in self._samples.items()}
            self.finished.set()

    def result(self, *, connected: bool, deadline: float) -> dict[str, list[float]]:
        """Return the series, or raise what kept them from being complete."""
        if self._complete:
            return self._complete
        if self._problems:
            raise self._problems[0]
        if not connected:
            raise ConnectionError(
                f"no connection to the MQTT broker at the end of {deadline:g} s"
            )
        return self._samples


@dataclass
class MqttPhaseBridge:
    """Read-only MQTT topic ingestion mapped to physical phase states.

    Attributes
    ----------
    config : MqttBridgeConfig
        The validated bridge configuration.
    """

    config: MqttBridgeConfig
    _extractors: dict[str, PhaseExtractor] = field(init=False, repr=False)
    _by_topic: dict[str, MqttTag] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._extractors = {
            tag.name: build_extractor(tag.extractor_type, node_id=tag.name)
            for tag in self.config.tags
        }
        self._by_topic = {tag.topic: tag for tag in self.config.tags}

    @classmethod
    def from_tags(
        cls,
        broker_host: str,
        tags: Sequence[MqttTag],
        **config_kwargs: object,
    ) -> MqttPhaseBridge:
        """Build a bridge from a broker host and a tag sequence.

        Parameters
        ----------
        broker_host : str
            MQTT broker hostname or address.
        tags : Sequence[MqttTag]
            The topics to subscribe to.
        **config_kwargs : object
            Forwarded to :class:`MqttBridgeConfig`.

        Returns
        -------
        MqttPhaseBridge
            A configured bridge.
        """
        config = MqttBridgeConfig(
            broker_host=broker_host,
            tags=tuple(tags),
            # type ignore: forwarded **kwargs are validated by
            # MqttBridgeConfig.__post_init__ at construction time.
            **config_kwargs,  # type: ignore[arg-type]
        )
        return cls(config=config)

    def decode_payload(self, tag: MqttTag, payload: bytes | str) -> float:
        """Decode one MQTT payload into a finite calibrated sample value.

        Parameters
        ----------
        tag : MqttTag
            The tag whose ``payload_format`` and calibration apply.
        payload : bytes or str
            The raw message payload.

        Returns
        -------
        float
            The decoded ``scale * value + offset`` sample.

        Raises
        ------
        ValueError
            If the payload cannot be decoded to a finite real value.
        """
        text = payload.decode("utf-8") if isinstance(payload, bytes) else payload
        if tag.payload_format == "json":
            try:
                decoded = decode_json(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"tag {tag.name!r} payload is not valid JSON") from exc
            if isinstance(decoded, Mapping):
                decoded = decoded.get("value")
            raw = _finite_real(decoded, field_name=f"{tag.name} value")
        else:
            try:
                raw = float(text)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"tag {tag.name!r} payload is not a number: {text!r}"
                ) from exc
            if not np.isfinite(raw):
                raise ValueError(f"tag {tag.name!r} payload must be finite")
        return tag.scale * raw + tag.offset

    def ingest_messages(
        self,
        messages: Sequence[tuple[str, bytes | str]],
    ) -> dict[str, list[float]]:
        """Fold a batch of ``(topic, payload)`` messages into per-tag series.

        Messages on unknown topics are ignored. Decoded values are appended in
        arrival order to the series of the tag matching their topic.

        Parameters
        ----------
        messages : Sequence[tuple[str, bytes | str]]
            The received messages.

        Returns
        -------
        dict[str, list[float]]
            Calibrated sample series keyed by tag name (empty list per tag with
            no matching messages).
        """
        samples: dict[str, list[float]] = {tag.name: [] for tag in self.config.tags}
        for topic, payload in messages:
            tag = self._by_topic.get(topic)
            if tag is None:
                continue
            samples[tag.name].append(self.decode_payload(tag, payload))
        return samples

    def extract_phases(
        self,
        topic_samples: Mapping[str, Sequence[float]],
    ) -> dict[str, PhaseState]:
        """Map per-tag sample series to physical phase states.

        Parameters
        ----------
        topic_samples : Mapping[str, Sequence[float]]
            Calibrated sample series keyed by tag name; every declared tag must be
            present with at least one finite sample.

        Returns
        -------
        dict[str, PhaseState]
            The latest instantaneous phase state per tag, keyed by tag name.

        Raises
        ------
        ValueError
            If a declared tag is missing, a series is empty, or a sample is not a
            finite real value.
        """
        phases: dict[str, PhaseState] = {}
        for tag in self.config.tags:
            if tag.name not in topic_samples:
                raise ValueError(f"missing samples for tag {tag.name!r}")
            raw = topic_samples[tag.name]
            if len(raw) == 0:
                raise ValueError(f"tag {tag.name!r} has no samples")
            series = np.asarray(
                [_finite_real(value, field_name=f"{tag.name} sample") for value in raw],
                dtype=np.float64,
            )
            states = self._extractors[tag.name].extract(series, tag.sample_rate_hz)
            phases[tag.name] = states[0]
        return phases

    def connect(self) -> Client:
        """Create a configured (not yet connected) ``paho-mqtt`` client.

        Returns
        -------
        paho.mqtt.client.Client
            A client bound to the configured client id and TLS posture.

        Raises
        ------
        RuntimeError
            If the optional ``paho-mqtt`` dependency is not installed.
        """
        if not HAS_PAHO_MQTT:
            raise RuntimeError(
                "paho-mqtt is not installed; install the 'mqtt' extra to read live"
            )
        from paho.mqtt.client import CallbackAPIVersion, Client

        client = Client(CallbackAPIVersion.VERSION2, client_id=self.config.client_id)
        if self.config.use_tls:
            client.tls_set()
        return client

    def collect_live(
        self,
        *,
        samples_per_tag: int,
        timeout_s: float = 10.0,
        client: Any = None,
    ) -> dict[str, list[float]]:
        """Subscribe to the configured topics and accumulate samples.

        A value the broker retained is left out, because it may be of any age.
        When the connection is lost, the client connects again and every series
        starts anew: the samples missed in between would shift the phase of all
        later ones.

        Parameters
        ----------
        samples_per_tag : int
            Target number of samples to collect for every tag before returning.
        timeout_s : float, optional
            Maximum seconds to wait for the target to be reached (default ``10``).
        client : paho.mqtt.client.Client, optional
            An existing client that is not connected, for example with a user
            name or a private certificate authority; a new one is created via
            :meth:`connect` when omitted. Its callbacks for the connection, the
            subscription and messages are replaced.

        Returns
        -------
        dict[str, list[float]]
            Sample series keyed by tag name, each with at most
            ``samples_per_tag`` samples. A series is shorter, or empty, when the
            topic did not deliver enough of them in time.

        Raises
        ------
        ValueError
            If ``samples_per_tag`` is not positive or ``timeout_s`` is not finite
            and positive, or if a received message cannot be decoded. Collection
            then stops at that message.
        ConnectionError
            If the broker refuses the login or a topic, or if there is no
            connection at the end of ``timeout_s``.
        OSError
            If the first connection cannot be opened, also when the certificate
            of the broker is refused.
        """
        count = _positive_int(samples_per_tag, field_name="samples_per_tag")
        deadline = _positive_real(timeout_s, field_name="timeout_s")
        active = client if client is not None else self.connect()
        collection = _Collection(self, active, count)
        active.connect(
            self.config.broker_host, self.config.broker_port, self.config.keepalive_s
        )
        active.loop_start()
        try:
            collection.finished.wait(deadline)
            connected = active.is_connected()
        finally:
            active.loop_stop()
            active.disconnect()
        return collection.result(connected=connected, deadline=deadline)

    def to_audit_record(self) -> dict[str, object]:
        """Return a JSON-safe audit mapping of the bridge configuration.

        Returns
        -------
        dict[str, object]
            Deterministic, JSON-safe mapping with the configuration and the
            ``paho-mqtt`` availability flag.
        """
        return {
            "config": self.config.to_audit_record(),
            "paho_mqtt_available": HAS_PAHO_MQTT,
        }
