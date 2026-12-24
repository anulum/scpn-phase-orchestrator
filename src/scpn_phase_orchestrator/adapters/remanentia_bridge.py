# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Remanentia memory bridge

"""Bidirectional bridge between SPO coherence monitoring and Remanentia memory.

Direction 1 (SPO -> Remanentia):
  Agent coherence metrics feed consolidation decisions.
  High R = agents aligned = consolidate their outputs together.
  Low R = agents diverged = index separately, flag conflicts.

Direction 2 (Remanentia -> SPO):
  Memory recall novelty feeds coupling adaptation.
  Novel recall = agents exploring new ground = boost K.
  Stale recall = repetitive work = decay K.

Requires: Remanentia API running at http://localhost:8001

Authentication: when the Remanentia API is configured with a bearer token, the
bridge sends ``Authorization: Bearer <token>`` on every request. The token comes
from the ``api_token`` or ``api_token_file`` argument, otherwise from the
``REMANENTIA_API_TOKEN`` or ``REMANENTIA_API_TOKEN_FILE`` environment variable.
It never appears in a URL, a log record, an exception message or the bridge's
representation. The bridge refuses to send it over plain ``http://`` to any host
but a loopback one (``localhost``, ``127.0.0.0/8`` or ``::1``); use ``https://``
for every other host.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import logging
import os
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Any, TypeAlias
from urllib.parse import urlparse

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator._http import http_opener
from scpn_phase_orchestrator._json_input import decode_json

__all__ = [
    "RemanentiaBridge",
    "CoherenceMemorySnapshot",
    "RemanentiaAuthenticationError",
]
FloatArray: TypeAlias = NDArray[np.float64]
logger = logging.getLogger(__name__)

ENV_BEARER_VALUE = "REMANENTIA_API_TOKEN"
ENV_BEARER_FILE = "REMANENTIA_API_TOKEN_FILE"
_AUTH_REFUSAL_CODES = frozenset({401, 403})


class RemanentiaAuthenticationError(RuntimeError):
    """The Remanentia API refused the request's credentials (HTTP 401 or 403).

    It is not a transport error, so the bridge never falls back to cached values
    on it: a missing or wrong token surfaces to the caller instead of hiding
    behind stale data. The message names only the status code.
    """


def _is_loopback_host(host: str) -> bool:
    """Return whether ``host`` names this machine's loopback interface.

    Parameters
    ----------
    host : str
        Host name or address taken from a URL; empty when the URL has none.

    Returns
    -------
    bool
        ``True`` for ``localhost`` in any letter case and for any loopback
        address (``127.0.0.0/8``, ``::1``); ``False`` for every other value,
        including one that is not an address.
    """
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _refuse_cleartext_token_to_remote_host(url: str) -> None:
    """Refuse a bearer token over plain HTTP to a host that is not loopback.

    Parameters
    ----------
    url : str
        The validated Remanentia service URL.

    Raises
    ------
    ValueError
        If ``url`` uses ``http://`` and its host is not ``localhost``, an
        address in ``127.0.0.0/8`` or ``::1``.
    """
    parsed = urlparse(url)
    if parsed.scheme == "http" and not _is_loopback_host(parsed.hostname or ""):
        raise ValueError(
            "refusing to send the Remanentia API token over plain http to a host "
            "that is not loopback; use https"
        )


def _validated_api_token(token: object, *, source: str) -> str:
    """Return a stripped bearer token, else raise without echoing it.

    Parameters
    ----------
    token : object
        Candidate token value.
    source : str
        Human-readable name of where the token came from, used in messages.

    Returns
    -------
    str
        The token with surrounding whitespace removed.

    Raises
    ------
    ValueError
        If the token is not a string, is empty, or contains a character outside
        printable ASCII without spaces (which could split or corrupt the header).
    """
    if not isinstance(token, str):
        raise ValueError(f"the Remanentia API token from {source} must be a string")
    value = token.strip()
    if not value:
        raise ValueError(f"the Remanentia API token from {source} is empty")
    if any(not 0x21 <= ord(char) <= 0x7E for char in value):
        raise ValueError(
            f"the Remanentia API token from {source} contains a space, a control "
            "character or a non-ASCII character"
        )
    return value


def _token_from_file(path: str | os.PathLike[str], *, source: str) -> str:
    """Read a bearer token file the way the Remanentia server reads its own.

    Parameters
    ----------
    path : str or os.PathLike
        Path of a UTF-8 text file holding the token.
    source : str
        Human-readable name of where the path came from, used in messages.

    Returns
    -------
    str
        The token with surrounding whitespace removed.

    Raises
    ------
    ValueError
        If the file cannot be read or decoded, or holds no valid token.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        raise ValueError(
            f"the Remanentia API token file from {source} cannot be read"
        ) from None
    return _validated_api_token(text, source=f"the file named by {source}")


def _resolve_api_token(
    api_token: str | None,
    api_token_file: str | os.PathLike[str] | None,
    environ: Mapping[str, str],
) -> str | None:
    """Select the bearer token from the arguments, else from the environment.

    Parameters
    ----------
    api_token : str or None
        Token passed by the caller.
    api_token_file : str, os.PathLike or None
        Path of a token file passed by the caller.
    environ : Mapping[str, str]
        Environment to read ``REMANENTIA_API_TOKEN`` and
        ``REMANENTIA_API_TOKEN_FILE`` from when no argument is given.

    Returns
    -------
    str or None
        The token, or ``None`` when no source is configured.

    Raises
    ------
    ValueError
        If both a value and a file are given at the same level, or the chosen
        source holds no valid token.
    """
    if api_token is not None and api_token_file is not None:
        raise ValueError("pass either api_token or api_token_file, not both")
    if api_token is not None:
        return _validated_api_token(api_token, source="api_token")
    if api_token_file is not None:
        return _token_from_file(api_token_file, source="api_token_file")
    env_token = environ.get(ENV_BEARER_VALUE)
    env_file = environ.get(ENV_BEARER_FILE)
    if env_token is not None and env_file is not None:
        raise ValueError(
            f"set either {ENV_BEARER_VALUE} or {ENV_BEARER_FILE}, not both"
        )
    if env_token is not None:
        return _validated_api_token(env_token, source=ENV_BEARER_VALUE)
    if env_file is not None:
        return _token_from_file(env_file, source=ENV_BEARER_FILE)
    return None


@dataclass
class CoherenceMemorySnapshot:
    """Combined coherence + memory state."""

    R_global: float
    regime: str
    n_entities: int
    n_memories: int
    novelty_score: float
    consolidation_suggested: bool

    def __post_init__(self) -> None:
        self.R_global = _validated_unit_interval(self.R_global, name="R_global")
        self.regime = _validated_label(self.regime, name="regime")
        if (
            not isinstance(self.n_entities, int)
            or isinstance(self.n_entities, bool)
            or self.n_entities < 0
        ):
            raise ValueError("n_entities must be a non-negative integer")
        if (
            not isinstance(self.n_memories, int)
            or isinstance(self.n_memories, bool)
            or self.n_memories < 0
        ):
            raise ValueError("n_memories must be a non-negative integer")
        self.novelty_score = _validated_unit_interval(
            self.novelty_score,
            name="novelty_score",
        )
        if not isinstance(self.consolidation_suggested, bool):
            raise ValueError("consolidation_suggested must be a bool")


def _validated_remanentia_url(remanentia_url: object) -> str:
    """Return the validated Remanentia service URL, else raise."""
    if not isinstance(remanentia_url, str) or not remanentia_url.strip():
        raise ValueError("remanentia_url must be a non-empty http(s) URL")
    url = remanentia_url.strip().rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("remanentia_url must be a non-empty http(s) URL")
    return url


def _validated_timeout(timeout: object) -> float:
    """Return the validated request timeout, else raise."""
    if (
        not isinstance(timeout, Real)
        or isinstance(timeout, bool)
        or not isfinite(float(timeout))
    ):
        raise ValueError("timeout must be a finite positive real value")
    value = float(timeout)
    if value <= 0.0:
        raise ValueError("timeout must be a finite positive real value")
    return value


def _validated_positive_real(value: object, *, name: str) -> float:
    """Return ``value`` as a strictly positive finite real, else raise."""
    if (
        not isinstance(value, Real)
        or isinstance(value, bool)
        or not isfinite(float(value))
    ):
        raise ValueError(f"{name} must be a finite positive real value")
    result = float(value)
    if result <= 0.0:
        raise ValueError(f"{name} must be a finite positive real value")
    return result


def _validated_unit_interval(value: object, *, name: str) -> float:
    """Return ``value`` as a float in [0, 1], else raise ``ValueError``."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite float in [0, 1]")
    result = float(value)
    if not isfinite(result) or result < 0.0 or result > 1.0:
        raise ValueError(f"{name} must be a finite float in [0, 1]")
    return result


def _validated_label(value: object, *, name: str) -> str:
    """Return ``value`` as a validated non-empty label, else raise."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    if any(ord(char) < 32 for char in value):
        raise ValueError(f"{name} must not contain control characters")
    return value


def _validated_query(query: object) -> str:
    """Return the validated recall query, else raise."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    return query


def _validated_status_payload(payload: object) -> tuple[int, int]:
    """Return the validated status payload, else raise."""
    if not isinstance(payload, dict):
        raise ValueError("status payload must be a mapping")
    entities = payload.get("entities")
    memories = payload.get("memories")
    if not isinstance(entities, int) or isinstance(entities, bool) or entities < 0:
        raise ValueError("status.entities must be a non-negative integer")
    if not isinstance(memories, int) or isinstance(memories, bool) or memories < 0:
        raise ValueError("status.memories must be a non-negative integer")
    return entities, memories


def _validated_recall_scores(payload: object) -> list[float]:
    """Return the validated recall scores, else raise."""
    if not isinstance(payload, dict):
        raise ValueError("recall payload must be a mapping")
    results = payload.get("results")
    if not isinstance(results, list):
        raise ValueError("recall.results must be a list")
    scores: list[float] = []
    for index, item in enumerate(results):
        if not isinstance(item, dict):
            raise ValueError(f"recall.results[{index}] must be a mapping")
        score = item.get("score")
        if not isinstance(score, Real) or isinstance(score, bool):
            raise ValueError(f"recall.results[{index}].score must be a real number")
        score_f = float(score)
        if not isfinite(score_f):
            raise ValueError(f"recall.results[{index}].score must be finite")
        scores.append(score_f)
    return scores


def _validated_response_payload(payload: object, *, name: str) -> dict[str, Any]:
    """Return the validated response payload, else raise."""
    if not isinstance(payload, dict):
        raise ValueError(f"{name} payload must be a mapping")
    return payload


def _validated_agent_phases(agent_phases: object) -> dict[str, float] | None:
    """Return the validated per-agent phases, else raise."""
    if agent_phases is None:
        return None
    if not isinstance(agent_phases, dict):
        raise ValueError("agent_phases must map agent names to finite phases")
    validated: dict[str, float] = {}
    for agent, phase in agent_phases.items():
        name = _validated_label(agent, name="agent_phases key")
        if not isinstance(phase, Real) or isinstance(phase, bool):
            raise ValueError("agent_phases values must be finite real numbers")
        parsed = float(phase)
        if not isfinite(parsed):
            raise ValueError("agent_phases values must be finite real numbers")
        validated[name] = parsed
    return validated


class RemanentiaBridge:
    """Bidirectional SPO <-> Remanentia bridge.

    Usage::

        bridge = RemanentiaBridge(remanentia_url="http://localhost:8001")

        # After each SPO step:
        bridge.report_coherence(R=0.85, regime="nominal", agent_phases={...})

        # Get memory-informed coupling adjustment:
        novelty = bridge.get_novelty_score("What coupling topology works?")
        K_boost = novelty * 0.5  # novel = explore more = stronger coupling

        # Trigger consolidation when agents are aligned:
        if R > 0.8:
            bridge.trigger_consolidation()
    """

    def __init__(
        self,
        remanentia_url: str = "http://localhost:8002",
        timeout: float = 5.0,
        *,
        api_token: str | None = None,
        api_token_file: str | os.PathLike[str] | None = None,
    ):
        self._url = _validated_remanentia_url(remanentia_url)
        self._timeout = _validated_timeout(timeout)
        credential = _resolve_api_token(api_token, api_token_file, os.environ)
        if credential is not None:
            _refuse_cleartext_token_to_remote_host(self._url)
        self._authorization = f"Bearer {credential}" if credential is not None else None
        self._last_R = 0.0
        self._last_regime = "unknown"
        self._last_novelty_score = 0.5
        self._last_entities = 0
        self._last_memories = 0

    @staticmethod
    def _is_transport_or_decode_error(exc: BaseException) -> bool:
        """Return whether an exception is a transport or decode error."""
        return isinstance(
            exc,
            (
                http.client.HTTPException,
                urllib.error.URLError,
                TimeoutError,
                OSError,
                ValueError,
                json.JSONDecodeError,
            ),
        )

    def _open(self, req: urllib.request.Request) -> dict[str, Any]:
        """Execute a urllib request, enforcing http(s) scheme."""
        url = req.full_url
        if not url.startswith(("http://", "https://")):
            # Reject without echoing the offending URL — it may contain a
            # malicious scheme or caller-supplied payload.
            raise ValueError(
                "Refusing request: only http:// and https:// URLs are allowed"
            )
        with http_opener().open(req, timeout=self._timeout) as resp:
            return _validated_response_payload(
                decode_json(resp.read()),
                name="response",
            )

    def _authorised(self, req: urllib.request.Request) -> urllib.request.Request:
        """Attach the bearer token, if any, so that it never follows a redirect.

        ``urllib`` copies ordinary headers onto a redirected request, whatever
        host the redirect names; an unredirected header stays on this request
        only. A redirected call therefore reaches its target without the token
        and fails closed if that target requires one.

        Parameters
        ----------
        req : urllib.request.Request
            Request about to be sent.

        Returns
        -------
        urllib.request.Request
            The same request, with the ``Authorization`` header when a token is
            configured.
        """
        if self._authorization is not None:
            req.add_unredirected_header("Authorization", self._authorization)
        return req

    def _call(self, req: urllib.request.Request) -> dict[str, Any]:
        """Send ``req`` with the token attached; refused credentials raise.

        HTTP 401 and 403 become :class:`RemanentiaAuthenticationError`, which is
        not a transport error, so no caller falls back to cached values on it.
        Every other failure propagates unchanged.

        Parameters
        ----------
        req : urllib.request.Request
            Request to send.

        Returns
        -------
        dict[str, Any]
            The validated JSON object of the response.

        Raises
        ------
        RemanentiaAuthenticationError
            If the API answers HTTP 401 or 403.
        """
        try:
            return self._open(self._authorised(req))
        except urllib.error.HTTPError as exc:
            if exc.code not in _AUTH_REFUSAL_CODES:
                raise
            code = exc.code
            exc.close()
            raise RemanentiaAuthenticationError(
                f"the Remanentia API refused the credentials (HTTP {code})"
            ) from None

    def _get(self, path: str) -> dict[str, Any]:
        """GET request to Remanentia API."""
        return self._call(urllib.request.Request(f"{self._url}{path}"))

    def _post(self, path: str, data: dict[str, Any]) -> dict[str, Any]:
        """POST request to Remanentia API."""
        body = json.dumps(data).encode()
        req = urllib.request.Request(
            f"{self._url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        return self._call(req)

    def health_check(self) -> bool:
        """Check if Remanentia is running.

        Returns
        -------
        bool
            Check if Remanentia is running.

        Raises
        ------
        Exception
            Re-raises any non-transport, non-decode error; transport and decode failures
            are caught and ``False`` is returned.
        """
        try:
            resp = _validated_response_payload(self._get("/health"), name="health")
            return resp.get("status") == "ok"
        except BaseException as exc:
            if not self._is_transport_or_decode_error(exc):
                raise
            logger.warning("remanentia.health_check_failed: %s", type(exc).__name__)
            return False

    def report_coherence(
        self,
        R: float,
        regime: str,
        agent_phases: dict[str, float] | None = None,
    ) -> None:
        """Report current SPO coherence state to Remanentia.

        Remanentia can use this to decide when to consolidate:
        high R = aligned agents = good time to merge their traces.

        Parameters
        ----------
        R : float
            Kuramoto order parameter.
        regime : str
            The current control regime label.
        agent_phases : dict[str, float] | None
            Per-agent phase values, or ``None``.

        Raises
        ------
        ValueError
            If ``R``, ``regime``, or ``agent_phases`` is invalid.
        Exception
            Re-raises any non-transport, non-decode error; transport and decode failures
            are caught and logged.
        """
        R = _validated_unit_interval(R, name="R")
        regime = _validated_label(regime, name="regime")
        _validated_agent_phases(agent_phases)
        self._last_R = R
        self._last_regime = regime
        # Store as a reasoning trace that Remanentia can index
        try:
            self._post(
                "/recall",
                {
                    "query": f"SPO coherence report: R={R:.3f} regime={regime}",
                    "top_k": 0,
                },
            )
        except BaseException as exc:
            if not self._is_transport_or_decode_error(exc):
                raise
            logger.warning(
                "remanentia.report_coherence_trace_failed: %s",
                type(exc).__name__,
            )

    def get_novelty_score(self, query: str) -> float:
        """Query Remanentia and estimate novelty from recall results.

        If recall returns many relevant memories -> low novelty (known ground).
        If recall returns few/none -> high novelty (unexplored territory).
        Novelty feeds SPO coupling: novel = boost K (explore together).

        Parameters
        ----------
        query : str
            PromQL query string.

        Returns
        -------
        float
            The estimated novelty score for the query.

        Raises
        ------
        ValueError
            If ``query`` is invalid.
        Exception
            Re-raises any non-transport, non-decode error; transport and decode failures
            fall back to the last novelty score.
        """
        query = _validated_query(query)
        try:
            resp = self._post("/recall", {"query": query, "top_k": 5})
            scores = _validated_recall_scores(resp)
            if not scores:
                self._last_novelty_score = 1.0
                return 1.0  # fully novel — no relevant memories
            # Novelty = 1 - mean relevance score, clamped to [0, 1]. Recall
            # scores may be cosine similarities in [-1, 1]; a negative mean
            # would push 1 - mean above 1 and later violate the unit-interval
            # contract enforced by CoherenceMemorySnapshot.
            score_scale = max(abs(score) for score in scores)
            mean_score = (
                float(np.mean(np.asarray(scores) / score_scale)) * score_scale
                if score_scale
                else 0.0
            )
            novelty = float(min(1.0, max(0.0, 1.0 - mean_score)))
            self._last_novelty_score = novelty
            return novelty
        except BaseException as exc:
            if not self._is_transport_or_decode_error(exc):
                raise
            logger.warning(
                "remanentia.get_novelty_score_failed: %s; using_last=%.6f",
                type(exc).__name__,
                self._last_novelty_score,
            )
            return self._last_novelty_score

    def get_entity_count(self) -> int:
        """Get number of entities in Remanentia's knowledge graph.

        Returns
        -------
        int
            Get number of entities in Remanentia's knowledge graph.

        Raises
        ------
        Exception
            Re-raises any non-transport, non-decode error; transport and decode failures
            fall back to the last entity count.
        """
        try:
            resp = self._get("/status")
            entities, memories = _validated_status_payload(resp)
            self._last_entities = entities
            self._last_memories = memories
            return entities
        except BaseException as exc:
            if not self._is_transport_or_decode_error(exc):
                raise
            logger.warning(
                "remanentia.get_entity_count_failed: %s; using_last=%d",
                type(exc).__name__,
                self._last_entities,
            )
            return self._last_entities

    def trigger_consolidation(self, force: bool = False) -> bool:
        """Trigger memory consolidation in Remanentia.

        Best called when R is high (agents aligned, traces coherent).

        Parameters
        ----------
        force : bool
            Whether to force consolidation regardless of thresholds.

        Returns
        -------
        bool
            ``True`` when consolidation was triggered.

        Raises
        ------
        ValueError
            If the consolidation request is rejected.
        """
        if not isinstance(force, bool):
            raise ValueError("force must be a bool")
        try:
            resp = _validated_response_payload(
                self._post("/consolidate", {"force": force}),
                name="consolidate",
            )
            return resp.get("status") == "ok"
        except BaseException as exc:
            if not self._is_transport_or_decode_error(exc):
                raise
            logger.warning(
                "remanentia.trigger_consolidation_failed: %s",
                type(exc).__name__,
            )
            return False

    def novelty_to_coupling_delta(
        self,
        queries: list[str],
        scale: float = 0.5,
    ) -> FloatArray:
        """Convert per-agent novelty scores to coupling adjustment.

        Each agent's recent work is queried against Remanentia.
        Novel agents get coupling boosted (explore together).
        Redundant agents get coupling decayed (avoid repetition).

        Returns (N,) array of per-agent K multipliers.

        Parameters
        ----------
        queries : list[str]
            Per-agent novelty queries.
        scale : float
            Scaling factor applied to the coupling adjustment.

        Returns
        -------
        FloatArray
            The per-agent coupling adjustments.

        Raises
        ------
        ValueError
            If the queries or scale are invalid.
        """
        if not isinstance(queries, list):
            raise ValueError("queries must be a list of non-empty strings")
        scale = _validated_positive_real(scale, name="scale")
        deltas = []
        for q in queries:
            novelty = self.get_novelty_score(_validated_query(q))
            deltas.append(1.0 + novelty * scale)
        return np.array(deltas, dtype=np.float64)

    def snapshot(self) -> CoherenceMemorySnapshot:
        """Return the combined coherence and memory state.

        Returns
        -------
        CoherenceMemorySnapshot
            Return the combined coherence and memory state.

        Raises
        ------
        Exception
            Re-raises any non-transport, non-decode error; transport and decode failures
            fall back to cached memory counts.
        """
        n_ent = self.get_entity_count()
        try:
            status = self._get("/status")
            entities, n_memories = _validated_status_payload(status)
            self._last_entities = entities
            self._last_memories = n_memories
        except BaseException as exc:
            if not self._is_transport_or_decode_error(exc):
                raise
            logger.warning(
                "remanentia.snapshot_status_failed: %s; using_last=%d",
                type(exc).__name__,
                self._last_memories,
            )
            n_memories = self._last_memories

        return CoherenceMemorySnapshot(
            R_global=self._last_R,
            regime=self._last_regime,
            n_entities=n_ent,
            n_memories=n_memories,
            novelty_score=self._last_novelty_score,
            consolidation_suggested=self._last_R > 0.8,
        )
