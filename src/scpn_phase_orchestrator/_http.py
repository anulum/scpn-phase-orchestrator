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
"""

from __future__ import annotations

import urllib.request

__all__ = ["http_opener"]


def http_opener(
    *, https_only: bool = False, follow_redirects: bool = True
) -> urllib.request.OpenerDirector:
    """Return an opener restricted to HTTP and HTTPS.

    Parameters
    ----------
    https_only : bool
        Leave out the plain-HTTP handler, so an ``http:`` URL is refused too.
    follow_redirects : bool
        Install the redirect handler. Without it a 3xx answer is an
        :class:`urllib.error.HTTPError` like any other non-success status.

    Returns
    -------
    urllib.request.OpenerDirector
        A fresh opener; each call reads the proxy environment anew.
    """
    handlers: list[urllib.request.BaseHandler] = [
        urllib.request.ProxyHandler(),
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
