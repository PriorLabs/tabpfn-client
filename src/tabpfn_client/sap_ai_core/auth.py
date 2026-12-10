#  Copyright (c) Prior Labs GmbH 2026.
#  Licensed under the Apache License, Version 2.0
"""OAuth for SAP AI Core: client-credentials tokens, fetched and renewed as needed.

`SAPAICoreAuth` is an `httpx.Auth`, so it plugs into the `auth` argument of the
`tabpfn_client.hosted` estimators (the `tabpfn_client.sap_ai_core` estimators
use it by default). It reads the client credentials of an SAP AI Core service
key, fetches a token from the key's XSUAA URL, signs every request with it, and
fetches a new one shortly before it expires or when the endpoint answers 401.

The credentials are read when a token is needed, from the first of:

1. `service_key_path`, the service key's JSON file;
2. `AICORE_SERVICE_KEY`, the service key's JSON content (as the SAP Cloud SDK
   reads it);
3. `AICORE_AUTH_URL`, `AICORE_CLIENT_ID` and `AICORE_CLIENT_SECRET` (as the SAP
   AI SDK reads them).

Neither the credentials nor a token are pickled: a saved estimator holds at
most the key's path and reads the credentials again where it is loaded.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Dict, Generator, Optional, Tuple, Union

import httpx


# A token is renewed this long before the expiry the server names, at most half
# of its lifetime, so a request never goes out with one that is about to lapse.
_REFRESH_MARGIN_S = 300.0
# Used when the token answer names no lifetime.
_DEFAULT_LIFETIME_S = 3600.0
_TOKEN_PATH = "/oauth/token"


class SAPAICoreAuth(httpx.Auth):
    """Sign requests with an SAP AI Core OAuth token, renewing it as needed.

    Example:
        from tabpfn_client.hosted import TabPFNClassifier
        from tabpfn_client.sap_ai_core import SAPAICoreAuth

        clf = TabPFNClassifier(
            endpoint_url="https://<ai-api>/v2/inference/deployments/<id>/predict",
            auth=SAPAICoreAuth("aicore-service-key.json"),
            extra_headers={"AI-Resource-Group": "default"},
        )
    """

    # Read the body before the flow starts, so a request refused with 401 can
    # be sent again with a new token.
    requires_request_body = True

    def __init__(
        self,
        service_key_path: Optional[Union[str, os.PathLike]] = None,
        timeout_s: float = 30.0,
    ):
        """Create the auth; nothing is read or fetched until the first request.

        Args:
            service_key_path: The SAP AI Core service key's JSON file. When None,
                the credentials come from the environment (see the module
                docstring).
            timeout_s: Timeout of each token request, in seconds.
        """
        self.service_key_path = service_key_path
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._token: Optional[str] = None
        self._renew_at = 0.0

    def auth_flow(
        self, request: httpx.Request
    ) -> Generator[httpx.Request, httpx.Response, None]:
        """Sign `request`; after a 401, sign it with a new token and send it again.

        Args:
            request: The request to sign.

        Yields:
            The signed request, and once more after a 401.
        """
        token = self.token()
        request.headers["Authorization"] = f"Bearer {token}"
        response = yield request
        if response.status_code == 401:
            request.headers["Authorization"] = f"Bearer {self.token(stale=token)}"
            yield request

    def token(self, stale: Optional[str] = None) -> str:
        """A valid access token, fetched when there is none or it is due.

        Args:
            stale: A token the endpoint refused. A new one is fetched unless
                another thread has already replaced it.

        Returns:
            The access token.

        Raises:
            ValueError: If no credentials are found.
            RuntimeError: If the token server refuses the credentials.
        """
        with self._lock:
            refused = stale is not None and self._token == stale
            if self._token is None or refused or time.monotonic() >= self._renew_at:
                self._token, lifetime_s = _fetch_token(
                    *self._credentials(), timeout_s=self.timeout_s
                )
                margin_s = min(_REFRESH_MARGIN_S, lifetime_s / 2)
                self._renew_at = time.monotonic() + lifetime_s - margin_s
            return self._token

    def _credentials(self) -> Tuple[str, str, str]:
        """The token URL, client id and client secret, from the key or environment.

        Raises:
            ValueError: If no source holds complete credentials.
        """
        if self.service_key_path is not None:
            with open(self.service_key_path, encoding="utf-8") as f:
                return _from_service_key(json.load(f), str(self.service_key_path))
        content = os.environ.get("AICORE_SERVICE_KEY")
        if content:
            return _from_service_key(json.loads(content), "AICORE_SERVICE_KEY")
        auth_url = os.environ.get("AICORE_AUTH_URL")
        client_id = os.environ.get("AICORE_CLIENT_ID")
        client_secret = os.environ.get("AICORE_CLIENT_SECRET")
        if auth_url and client_id and client_secret:
            return _token_url(auth_url), client_id, client_secret
        raise ValueError(
            "No SAP AI Core credentials found. Pass the service key's path as "
            "`service_key_path`, put the key's JSON in AICORE_SERVICE_KEY, or set "
            "AICORE_AUTH_URL, AICORE_CLIENT_ID and AICORE_CLIENT_SECRET."
        )

    def __getstate__(self) -> Dict[str, Any]:
        """Pickle only the key's path and the timeout, never a token or the lock."""
        return {"service_key_path": self.service_key_path, "timeout_s": self.timeout_s}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Restore a pickle; the first request fetches a new token."""
        self.__init__(**state)


def _token_url(auth_url: str) -> str:
    """The token endpoint for an XSUAA URL that may already name it."""
    auth_url = auth_url.rstrip("/")
    return auth_url if auth_url.endswith(_TOKEN_PATH) else auth_url + _TOKEN_PATH


def _from_service_key(key: Dict[str, Any], source: str) -> Tuple[str, str, str]:
    """The token URL, client id and secret from a service key's fields.

    Raises:
        ValueError: If the key lacks `url`, `clientid` or `clientsecret`.
    """
    missing = [f for f in ("url", "clientid", "clientsecret") if not key.get(f)]
    if missing:
        raise ValueError(
            f"The SAP AI Core service key from {source} lacks {missing}; use the "
            "service key of the AI Core instance."
        )
    return _token_url(key["url"]), key["clientid"], key["clientsecret"]


def _fetch_token(
    token_url: str, client_id: str, client_secret: str, timeout_s: float
) -> Tuple[str, float]:
    """Run the client-credentials grant; return the token and its lifetime in seconds.

    Raises:
        RuntimeError: If the token server answers with an error.
    """
    resp = httpx.post(
        token_url,
        auth=(client_id, client_secret),
        data={"grant_type": "client_credentials"},
        timeout=timeout_s,
    )
    if resp.status_code != 200:
        # The body names the reason (e.g. invalid_client) and holds no secret.
        raise RuntimeError(
            f"SAP AI Core's token server at {token_url} answered HTTP "
            f"{resp.status_code}: {resp.text[:300]}"
        )
    body = resp.json()
    return body["access_token"], float(body.get("expires_in") or _DEFAULT_LIFETIME_S)
