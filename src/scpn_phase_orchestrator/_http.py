# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — HTTP-only URL opener

"""HTTP and HTTPS openers that cannot reach the file, FTP or data schemes.

The adapters and the scaffold provider build their requests with
:mod:`urllib.request`. :func:`http_opener` returns an opener with the handlers
``urllib.request.build_opener`` installs by default (environment proxies,
redirects, HTTP error processing) except the file, FTP and data handlers, so a
``file:``, ``ftp:`` or ``data:`` URL fails as an unknown URL type however an
endpoint was validated before it.

A caller that sends a key passes its address to :func:`refuse_secret_in_clear`
first. Plain HTTP is then left for this computer only, and the caller asks for
an opener without the proxies of the environment, because a proxy would read
the key as well.

:func:`read_answer` reads the body of an answer up to a limit. The server is one
that the operator names, but a wrong address or a broken server must not take
the memory of the process.
"""

from __future__ import annotations

import ipaddress
import urllib.request
from http.client import HTTPException, HTTPResponse, IncompleteRead
from urllib.parse import urlparse

__all__ = [
    "MAX_ANSWER_BYTES",
    "AnswerTooLargeError",
    "http_opener",
    "is_loopback_host",
    "read_answer",
    "refuse_secret_in_clear",
]

MAX_ANSWER_BYTES = 16 * 1024 * 1024
"""The most bytes that the body of one answer may have, unless the reader says less."""


class AnswerTooLargeError(HTTPException):
    """The body of an answer has more bytes than its reader takes."""

    def __init__(self, limit: int) -> None:
        super().__init__(f"the answer has more than {limit} bytes")


def read_answer(response: HTTPResponse, *, limit: int = MAX_ANSWER_BYTES) -> bytes:
    """Return the whole body of an answer that is not larger than the limit.

    Parameters
    ----------
    response : http.client.HTTPResponse
        The open answer, whose body has not been read.
    limit : int
        The most bytes that the body may have.

    Returns
    -------
    bytes
        The body.

    Raises
    ------
    AnswerTooLargeError
        If the body has more bytes; the rest of it is not read.
    http.client.IncompleteRead
        If the connection ends before the announced length. A read with a limit
        returns the first part without an error, so the length is compared here.
    """
    body = response.read(limit + 1)
    if len(body) > limit:
        raise AnswerTooLargeError(limit)
    if response.length:
        raise IncompleteRead(body, response.length)
    return body


def is_loopback_host(host: str) -> bool:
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


def refuse_secret_in_clear(url: str, *, what: str) -> None:
    """Refuse to send a secret over plain HTTP to a host that is not loopback.

    Parameters
    ----------
    url : str
        Address that the secret would go to.
    what : str
        What the message calls the secret, never its value.

    Raises
    ------
    ValueError
        If ``url`` uses ``http://`` and its host is not ``localhost``, an
        address in ``127.0.0.0/8`` or ``::1``.
    """
    parsed = urlparse(url)
    if parsed.scheme == "http" and not is_loopback_host(parsed.hostname or ""):
        raise ValueError(
            f"refusing to send {what} over plain http to a host "
            "that is not loopback; use https"
        )


def http_opener(
    *,
    https_only: bool = False,
    follow_redirects: bool = True,
    use_proxies: bool = True,
) -> urllib.request.OpenerDirector:
    """Return an opener restricted to HTTP and HTTPS.

    Parameters
    ----------
    https_only : bool
        Leave out the plain-HTTP handler, so an ``http:`` URL is refused too.
    follow_redirects : bool
        Install the redirect handler. Without it a 3xx answer is an
        :class:`urllib.error.HTTPError` like any other non-success status.
    use_proxies : bool
        Go through the proxies that the environment names. Without it every
        request goes straight to its host.

    Returns
    -------
    urllib.request.OpenerDirector
        A fresh opener; each call that uses proxies reads the environment anew.
    """
    handlers: list[urllib.request.BaseHandler] = [
        urllib.request.ProxyHandler(None if use_proxies else {}),
        urllib.request.UnknownHandler(),
        urllib.request.HTTPSHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
    ]
    if not https_only:
        handlers.append(urllib.request.HTTPHandler())
    if follow_redirects:
        handlers.append(urllib.request.HTTPRedirectHandler())
    opener = urllib.request.OpenerDirector()
    for handler in handlers:
        opener.add_handler(handler)
    return opener
