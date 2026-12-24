# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — OPC-UA SCADA tag bridge

"""OPC-UA bridge for industrial SCADA/DCS phase extraction.

Reads oscillator-relevant process tags (temperatures, pressures, flow rates)
from an OPC-UA server and maps each tag's sampled waveform to a physical-channel
phase state via the tag's declared waveform extractor. Tags default to Hilbert
extraction and can select the wavelet-ridge or zero-crossing extractor where
those algorithms match the measured signal.

The bridge separates three concerns so the bulk is testable without a server:

* **Configuration** — :class:`OpcUaTag` and :class:`OpcUaBridgeConfig` validate
  the endpoint URL, tag declarations, and security posture eagerly.
* **Phase extraction** — :meth:`OpcUaPhaseBridge.extract_phases` turns decoded
  tag sample series into per-tag :class:`PhaseState` objects with no network or
  ``asyncua`` dependency, and :meth:`OpcUaPhaseBridge.collect_samples` polls an
  injected synchronous reader callable.
* **Live read** — :meth:`OpcUaPhaseBridge.read_live` and
  :meth:`OpcUaPhaseBridge.collect_live` use ``asyncua`` (optional dependency,
  ``opcua`` extra) to read node values from a connected client.

The bridge never writes to the OPC-UA server; it is a read-only ingestion path.
"""

from __future__ import annotations

import asyncio
import importlib.util
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from scpn_phase_orchestrator.adapters._schema import (
    require_non_empty_str,
    require_waveform_extractor_type,
)
from scpn_phase_orchestrator.oscillators.base import PhaseExtractor, PhaseState
from scpn_phase_orchestrator.oscillators.factory import build_extractor

if TYPE_CHECKING:
    from asyncua import Client

__all__ = [
    "HAS_ASYNCUA",
    "OpcUaBridgeConfig",
    "OpcUaPhaseBridge",
    "OpcUaTag",
]

# ``asyncua`` (and its ``cryptography`` dependency) is imported lazily inside
# ``connect`` so that merely importing this module — e.g. under coverage — does
# not pull a heavy optional dependency that can perturb NumPy/SciPy C-extension
# loading. Availability is detected without importing the package.
HAS_ASYNCUA = importlib.util.find_spec("asyncua") is not None

_VALID_CHANNELS = frozenset({"P", "R", "E", "S"})
_VALID_SECURITY_POLICIES = frozenset(
    {"None", "Basic256Sha256", "Aes128Sha256RsaOaep", "Aes256Sha256RsaPss"}
)
_VALID_SECURITY_MODES = frozenset({"None", "Sign", "SignAndEncrypt"})
_PEM = b"-----BEGIN "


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


def _is_asyncua_client(client: object) -> bool:
    """Return whether ``client`` is a client of the installed ``asyncua``."""
    from asyncua import Client as AsyncuaClient

    return isinstance(client, AsyncuaClient)


async def _secure(client: Client, config: OpcUaBridgeConfig) -> None:
    """Give ``client`` the certificates, policy and mode of ``config``."""
    from asyncua import ua
    from asyncua.crypto import security_policies, uacrypto
    from cryptography import x509

    def located(path: str | None) -> tuple[str, str]:
        """Return a file and its format, which the name need not tell."""
        file = Path(str(path))
        return str(file), "pem" if _PEM in file.read_bytes() else "der"

    certificate = located(config.client_certificate)
    own = await uacrypto.load_certificate(*certificate)
    # Servers compare the application URI of a client with its certificate.
    names = [
        name.value
        for extension in own.extensions
        if isinstance(extension.value, x509.SubjectAlternativeName)
        for name in extension.value
        if isinstance(name, x509.UniformResourceIdentifier)
    ]
    if not names:
        raise ValueError("client_certificate names no application URI")
    client.application_uri = names[0]
    await client.set_security(
        getattr(security_policies, f"SecurityPolicy{config.security_policy}"),
        certificate=uacrypto.CertProperties(*certificate),
        private_key=uacrypto.CertProperties(*located(config.client_private_key)),
        server_certificate=uacrypto.CertProperties(*located(config.server_certificate)),
        mode=ua.MessageSecurityMode[config.security_mode],
    )


@dataclass(frozen=True)
class OpcUaTag:
    """Declares how one OPC-UA node maps to a physical oscillator.

    Attributes
    ----------
    node_id : str
        OPC-UA node identifier (e.g. ``"ns=2;i=4"`` or ``"ns=2;s=Reactor.Temp"``).
    name : str
        Oscillator name the extracted phase state is bound to.
    channel : str
        SPO channel label; one of ``"P"``, ``"R"``, ``"E"``, ``"S"`` (default
        ``"P"`` for the physical channel).
    scale, offset : float
        Affine calibration applied to each raw sample as ``scale * x + offset``.
    sample_rate_hz : float
        Sampling rate of the tag waveform in hertz, used by waveform phase
        extraction.
    extractor_type : str
        Waveform extractor type or channel alias. ``"physical"`` resolves to
        ``"hilbert"``; ``"wavelet"`` and ``"zero_crossing"`` select the
        corresponding physical-channel algorithms.
    """

    node_id: str
    name: str
    channel: str = "P"
    scale: float = 1.0
    offset: float = 0.0
    sample_rate_hz: float = 1.0
    extractor_type: str = "hilbert"

    def __post_init__(self) -> None:
        require_non_empty_str(self.node_id, field="node_id")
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

    def to_audit_record(self) -> dict[str, object]:
        """Return a JSON-safe audit mapping of the tag.

        Returns
        -------
        dict[str, object]
            Deterministic, JSON-safe mapping of the tag fields.
        """
        return {
            "node_id": self.node_id,
            "name": self.name,
            "channel": self.channel,
            "scale": self.scale,
            "offset": self.offset,
            "sample_rate_hz": self.sample_rate_hz,
            "extractor_type": self.extractor_type,
        }


@dataclass(frozen=True)
class OpcUaBridgeConfig:
    """Validated OPC-UA connection and tag-mapping configuration.

    Attributes
    ----------
    endpoint_url : str
        OPC-UA endpoint, must use the ``opc.tcp://`` scheme.
    tags : tuple[OpcUaTag, ...]
        The tags to read; node identifiers and oscillator names must be unique.
    security_policy : str
        OPC-UA security policy (default ``"None"``: neither signed nor encrypted).
    security_mode : str
        Message security mode (default ``"None"``). Policy and mode are either
        both ``"None"`` or both set.
    request_timeout_s : float
        Per-request timeout in seconds for the live client.
    client_certificate, client_private_key : str or None
        Files, PEM or DER, with the certificate of this client and its key
        without a password. The certificate names the application URI. A
        security policy needs both.
    server_certificate : str or None
        File with the certificate of the server. A security policy needs it,
        because a certificate taken from the open connection proves nothing.
    """

    endpoint_url: str
    tags: tuple[OpcUaTag, ...]
    security_policy: str = "None"
    security_mode: str = "None"
    request_timeout_s: float = 4.0
    client_certificate: str | None = None
    client_private_key: str | None = None
    server_certificate: str | None = None

    def __post_init__(self) -> None:
        require_non_empty_str(self.endpoint_url, field="endpoint_url")
        if not self.endpoint_url.startswith("opc.tcp://"):
            raise ValueError("endpoint_url must use the opc.tcp:// scheme")
        if not self.tags:
            raise ValueError("at least one tag must be declared")
        self._require_security_settings()
        _positive_real(self.request_timeout_s, field_name="request_timeout_s")
        node_ids = [tag.node_id for tag in self.tags]
        if len(set(node_ids)) != len(node_ids):
            raise ValueError("tag node_ids must be unique")
        names = [tag.name for tag in self.tags]
        if len(set(names)) != len(names):
            raise ValueError("tag names must be unique")

    def _require_security_settings(self) -> None:
        """Refuse a policy without the mode and the files it needs, and the reverse."""
        if self.security_policy not in _VALID_SECURITY_POLICIES:
            raise ValueError(
                f"security_policy must be one of {sorted(_VALID_SECURITY_POLICIES)}"
            )
        if self.security_mode not in _VALID_SECURITY_MODES:
            raise ValueError(
                f"security_mode must be one of {sorted(_VALID_SECURITY_MODES)}"
            )
        if (self.security_policy == "None") != (self.security_mode == "None"):
            raise ValueError("security_policy and security_mode must be set together")
        for name in ("client_certificate", "client_private_key", "server_certificate"):
            if self.secured:
                require_non_empty_str(getattr(self, name), field=name)
            elif getattr(self, name) is not None:
                raise ValueError(f"{name} has no use without a security_policy")

    @property
    def secured(self) -> bool:
        """Return whether messages are signed, and encrypted if the mode says so."""
        return self.security_policy != "None"

    def to_audit_record(self) -> dict[str, object]:
        """Return a JSON-safe audit mapping of the configuration.

        Returns
        -------
        dict[str, object]
            Deterministic, JSON-safe mapping of the configuration fields.
        """
        return {
            "endpoint_url": self.endpoint_url,
            "tags": [tag.to_audit_record() for tag in self.tags],
            "security_policy": self.security_policy,
            "security_mode": self.security_mode,
            "client_certificate": self.client_certificate,
            "server_certificate": self.server_certificate,
            "request_timeout_s": self.request_timeout_s,
        }


@dataclass
class OpcUaPhaseBridge:
    """Read-only OPC-UA tag ingestion mapped to physical phase states.

    Attributes
    ----------
    config : OpcUaBridgeConfig
        The validated bridge configuration.
    """

    config: OpcUaBridgeConfig
    _extractors: dict[str, PhaseExtractor] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._extractors = {
            tag.name: build_extractor(tag.extractor_type, node_id=tag.name)
            for tag in self.config.tags
        }

    @classmethod
    def from_tags(
        cls,
        endpoint_url: str,
        tags: Sequence[OpcUaTag],
        **config_kwargs: object,
    ) -> OpcUaPhaseBridge:
        """Build a bridge from an endpoint and a tag sequence.

        Parameters
        ----------
        endpoint_url : str
            OPC-UA endpoint (``opc.tcp://`` scheme).
        tags : Sequence[OpcUaTag]
            The tags to read.
        **config_kwargs : object
            Forwarded to :class:`OpcUaBridgeConfig` (security and timeout).

        Returns
        -------
        OpcUaPhaseBridge
            A configured bridge.
        """
        config = OpcUaBridgeConfig(
            endpoint_url=endpoint_url,
            tags=tuple(tags),
            # type ignore: forwarded **kwargs are validated by
            # OpcUaBridgeConfig.__post_init__ at construction time.
            **config_kwargs,  # type: ignore[arg-type]
        )
        return cls(config=config)

    def extract_phases(
        self,
        tag_samples: Mapping[str, Sequence[float]],
    ) -> dict[str, PhaseState]:
        """Map decoded tag sample series to per-tag physical phase states.

        Parameters
        ----------
        tag_samples : Mapping[str, Sequence[float]]
            Sample series keyed by tag name; every declared tag must be present
            with at least one finite sample.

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
            if tag.name not in tag_samples:
                raise ValueError(f"missing samples for tag {tag.name!r}")
            raw = tag_samples[tag.name]
            if len(raw) == 0:
                raise ValueError(f"tag {tag.name!r} has no samples")
            calibrated = np.asarray(
                [_finite_real(value, field_name=f"{tag.name} sample") for value in raw],
                dtype=np.float64,
            )
            calibrated = tag.scale * calibrated + tag.offset
            states = self._extractors[tag.name].extract(calibrated, tag.sample_rate_hz)
            phases[tag.name] = states[0]
        return phases

    def collect_samples(
        self,
        reader: Callable[[str], float],
        *,
        samples_per_tag: int,
    ) -> dict[str, list[float]]:
        """Poll a synchronous reader callable into per-tag sample series.

        Parameters
        ----------
        reader : Callable[[str], float]
            Returns the current value for a node identifier; called
            ``samples_per_tag`` times per tag in declaration order, without a
            pause. The reader keeps the sample rate, for example by waiting for
            the next sample or by reading a record.
        samples_per_tag : int
            Number of samples to collect per tag.

        Returns
        -------
        dict[str, list[float]]
            Sample series keyed by tag name.

        Raises
        ------
        ValueError
            If ``samples_per_tag`` is not a positive integer or a read value is
            not a finite real number.
        """
        count = _positive_int(samples_per_tag, field_name="samples_per_tag")
        samples: dict[str, list[float]] = {tag.name: [] for tag in self.config.tags}
        for _ in range(count):
            for tag in self.config.tags:
                value = _finite_real(
                    reader(tag.node_id), field_name=f"{tag.name} reading"
                )
                samples[tag.name].append(value)
        return samples

    def connect(self) -> Client:
        """Create a (not yet connected) ``asyncua`` client for the endpoint.

        Returns
        -------
        asyncua.Client
            A client configured for the endpoint and request timeout. Use it as
            an async context manager to open and close the connection.

        Raises
        ------
        RuntimeError
            If the optional ``asyncua`` dependency is not installed, or if the
            configuration has a security policy. Reading the certificates needs
            the event loop, so :meth:`prepare_client` makes a secured client.
        """
        if self.config.secured:
            raise RuntimeError("await prepare_client() to connect with security")
        return self._open_client()

    async def prepare_client(self) -> Client:
        """Create a (not yet connected) client with the configured security.

        Returns
        -------
        asyncua.Client
            A client that connects with exactly the configured security policy
            and mode, and only to the server with the configured certificate.

        Raises
        ------
        RuntimeError
            If the optional ``asyncua`` dependency is not installed.
        OSError
            If a certificate or key file cannot be read.
        ValueError
            If a file holds no certificate or key, or if the client certificate
            names no application URI.
        TypeError
            If the key needs a password.
        """
        client = self._open_client()
        if self.config.secured:
            await _secure(client, self.config)
        return client

    def _open_client(self) -> Client:
        """Return a client without security for the endpoint."""
        if not HAS_ASYNCUA:
            raise RuntimeError(
                "asyncua is not installed; install the 'opcua' extra to read live"
            )
        from asyncua import Client as AsyncuaClient

        return AsyncuaClient(
            url=self.config.endpoint_url,
            timeout=self.config.request_timeout_s,
        )

    def _node_references(self, client: object) -> dict[str, Any]:
        """Return each tag's node identifier in the form ``client`` accepts.

        Parameters
        ----------
        client : object
            The client the identifiers are meant for.

        Returns
        -------
        dict[str, Any]
            ``ua.NodeId`` values for an ``asyncua`` client, which refuses text
            since version 3; the configured text for any other client.
        """
        if HAS_ASYNCUA and _is_asyncua_client(client):
            from asyncua import ua

            return {
                tag.name: ua.NodeId.from_string(tag.node_id) for tag in self.config.tags
            }
        return {tag.name: tag.node_id for tag in self.config.tags}

    async def read_live(
        self,
        client: Any,
        *,
        samples_per_tag: int,
        interval_s: float | None = None,
    ) -> dict[str, list[float]]:
        """Read node values from a connected ``asyncua`` client.

        Parameters
        ----------
        client : asyncua.Client
            A connected client. Any other object is accepted that exposes
            ``get_node(node_id)``, called with the configured text, and whose
            nodes have an awaitable ``read_value``.
        samples_per_tag : int
            Number of samples to read per tag.
        interval_s : float, optional
            Seconds between two samples of every tag. By default each tag is
            read at its own ``sample_rate_hz``, the rate from which
            :meth:`extract_phases` computes. With another interval the phases
            and frequencies belong to that rate, not to the signal, and late
            readings are not refused.

        Returns
        -------
        dict[str, list[float]]
            Sample series keyed by tag name.

        Raises
        ------
        ValueError
            If ``samples_per_tag`` is not positive, ``interval_s`` is negative, or
            a read value is not a finite real number.
        TimeoutError
            If a reading is late by more than one sample period, so that the
            series would not have the declared rate.
        """
        count = _positive_int(samples_per_tag, field_name="samples_per_tag")
        periods = [1.0 / tag.sample_rate_hz for tag in self.config.tags]
        if interval_s is not None:
            interval = _finite_real(interval_s, field_name="interval_s")
            if interval < 0.0:
                raise ValueError("interval_s must be >= 0")
            periods = [interval] * len(periods)
        references = self._node_references(client)
        nodes = {name: client.get_node(node) for name, node in references.items()}
        samples: dict[str, list[float]] = {tag.name: [] for tag in self.config.tags}
        # The clock of the event loop has steps of 16 ms on Windows.
        start = time.perf_counter()
        readings = sorted(
            (index * period, position)
            for position, period in enumerate(periods)
            for index in range(count)
        )
        for due, position in readings:
            tag = self.config.tags[position]
            wait = start + due - time.perf_counter()
            if wait > 0.0:
                await asyncio.sleep(wait)
            late = time.perf_counter() - start - due
            if interval_s is None and late > periods[position]:
                raise TimeoutError(
                    f"tag {tag.name!r} cannot be read at {tag.sample_rate_hz:g} Hz"
                )
            value = await nodes[tag.name].read_value()
            samples[tag.name].append(
                _finite_real(value, field_name=f"{tag.name} reading")
            )
        return samples

    async def collect_live(
        self,
        *,
        samples_per_tag: int,
        interval_s: float | None = None,
    ) -> dict[str, list[float]]:
        """Connect, read ``samples_per_tag`` samples per tag, and disconnect.

        Parameters
        ----------
        samples_per_tag : int
            Number of samples to read per tag.
        interval_s : float, optional
            Seconds between two samples of every tag. By default each tag is
            read at its own ``sample_rate_hz``, the rate from which
            :meth:`extract_phases` computes. With another interval the phases
            and frequencies belong to that rate, not to the signal, and late
            readings are not refused.

        Returns
        -------
        dict[str, list[float]]
            Sample series keyed by tag name.

        Raises
        ------
        RuntimeError
            If the optional ``asyncua`` dependency is not installed, or with the
            library's own subclass if the server refuses a request.
        OSError
            If the server cannot be reached. A server without the key of the
            configured certificate does not answer: ``TimeoutError``.
        """
        client = await self.prepare_client()
        async with client:
            return await self.read_live(
                client,
                samples_per_tag=samples_per_tag,
                interval_s=interval_s,
            )

    def to_audit_record(self) -> dict[str, object]:
        """Return a JSON-safe audit mapping of the bridge configuration.

        Returns
        -------
        dict[str, object]
            Deterministic, JSON-safe mapping with the configuration and the
            ``asyncua`` availability flag.
        """
        return {
            "config": self.config.to_audit_record(),
            "asyncua_available": HAS_ASYNCUA,
        }
