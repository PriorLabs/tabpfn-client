#  Copyright (c) Prior Labs GmbH 2026.
#  Licensed under the Apache License, Version 2.0
"""scikit-learn estimators for TabPFN deployed in SAP AI Core's generative AI hub.

Thin subclasses of the `tabpfn_client.hosted` estimators: the same wire format
and parameters, with SAP AI Core's defaults filled in.

- The endpoint is the deployment's URL (`deployment_url`, else
  `AICORE_DEPLOYMENT_URL`), with `/predict` appended.
- Requests are signed by `SAPAICoreAuth`, which reads the service key's client
  credentials and renews the OAuth token as needed, unless `auth` or a static
  `api_key` token is passed.
- Every request names the resource group in `AI-Resource-Group`
  (`resource_group`, else `AICORE_RESOURCE_GROUP`, else `"default"`).
- Datasets go as Parquet. A connection that does not open within 30 seconds,
  and an HTTP 429 or 503, is retried three times.

The deployment serves one model (TabPFN-3.5 Plus) and accepts only the
`tabpfn_config` keys SAP documents, so `model_path`, `model_version`,
`n_preprocessing_jobs` and `presets` are refused before a request is sent, as
are the features the deployment does not run: the KV cache, async jobs,
thinking mode and row weights.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from tabpfn_client.hosted.estimator import (
    TabPFNClassifier as _HostedClassifier,
    TabPFNRegressor as _HostedRegressor,
    _HostedBase,
)
from tabpfn_client.sap_ai_core.auth import SAPAICoreAuth


_PREDICT_PATH = "/predict"
_RESOURCE_GROUP_HEADER = "AI-Resource-Group"
_DEFAULT_RESOURCE_GROUP = "default"

# What SAP AI Core's TabPFN deployment does not accept, by the hosted parameter
# that asks for it, as (is it asked for, what to say).
_UNSUPPORTED: Dict[str, Tuple[Callable[[_HostedBase], object], str]] = {
    "model_path": (lambda m: m.model_path is not None, "serves one model"),
    "model_version": (lambda m: m.model_version is not None, "serves one model"),
    "n_preprocessing_jobs": (
        lambda m: m.n_preprocessing_jobs is not None,
        "does not accept this tabpfn_config key",
    ),
    "presets": (
        lambda m: m.presets is not None,
        "does not accept this tabpfn_config key",
    ),
    "use_kv_cache": (
        lambda m: m.use_kv_cache or m.fit_mode == "fit_with_cache",
        "runs without the KV cache",
    ),
    "model_id": (lambda m: m.model_id is not None, "keeps no fitted models"),
    "use_async": (lambda m: m.use_async, "does not run async jobs"),
    "thinking_mode": (lambda m: m._thinking_active, "does not run thinking mode"),
}


class _SAPAICoreBase(_HostedBase):
    """SAP AI Core's endpoint, auth, headers and limits on top of `_HostedBase`."""

    def __init__(
        self,
        deployment_url: Optional[str] = None,
        resource_group: Optional[str] = None,
        **kwargs: Any,
    ):
        """Create the estimator; every other argument is a hosted one.

        Args:
            deployment_url: The deployment's URL as SAP AI Core reports it
                (`.../v2/inference/deployments/<id>`); `/predict` is appended.
                When None, `AICORE_DEPLOYMENT_URL` is read at request time.
            resource_group: The AI Core resource group of the deployment. When
                None, `AICORE_RESOURCE_GROUP` is read, else `"default"`.
            **kwargs: Arguments of `tabpfn_client.hosted.TabPFNClassifier` /
                `TabPFNRegressor` except `endpoint_url`. `payload_format`
                defaults to `"parquet"`, `max_retries` to 3 and
                `connect_timeout_s` to 30.
        """
        kwargs.setdefault("payload_format", "parquet")
        kwargs.setdefault("max_retries", 3)
        kwargs.setdefault("connect_timeout_s", 30.0)
        # Unused: `_url()` builds the URL from `deployment_url` at request time.
        super().__init__(endpoint_url="", **kwargs)
        self.deployment_url = deployment_url
        self.resource_group = resource_group

    @classmethod
    def _get_param_names(cls) -> List[str]:
        """The hosted parameters without `endpoint_url`, plus this class's own."""
        names = set(_HostedBase._get_param_names()) - {"endpoint_url"}
        return sorted(names | {"deployment_url", "resource_group"})

    def _url(self) -> str:
        """The deployment's scoring URL.

        Raises:
            ValueError: If neither `deployment_url` nor `AICORE_DEPLOYMENT_URL`
                is set.
        """
        url = self.deployment_url or os.environ.get("AICORE_DEPLOYMENT_URL")
        if not url:
            raise ValueError(
                "Set `deployment_url` (or AICORE_DEPLOYMENT_URL) to the SAP AI Core "
                "deployment's URL, e.g. https://<ai-api>/v2/inference/deployments/<id>."
            )
        url = url.rstrip("/")
        return url if url.endswith(_PREDICT_PATH) else url + _PREDICT_PATH

    def _auth(self) -> Optional[httpx.Auth]:
        """`auth`, else none for a static `api_key`, else `SAPAICoreAuth` from env."""
        if self.auth is not None:
            return self.auth
        if self.api_key is not None:
            return None
        return SAPAICoreAuth()

    def _headers(self) -> Dict[str, str]:
        """The hosted headers plus `AI-Resource-Group`; `extra_headers` may set it."""
        headers = super()._headers()
        group = (
            self.resource_group
            or os.environ.get("AICORE_RESOURCE_GROUP")
            or _DEFAULT_RESOURCE_GROUP
        )
        if not any(k.lower() == _RESOURCE_GROUP_HEADER.lower() for k in headers):
            headers[_RESOURCE_GROUP_HEADER] = group
        return headers

    def _check_supported(self) -> None:
        """Refuse what the deployment does not accept, before anything is sent.

        Raises:
            ValueError: If a parameter asks for something the deployment does
                not run.
        """
        for name, (asked, why) in _UNSUPPORTED.items():
            if asked(self):
                raise ValueError(
                    f"`{name}` is not available: SAP AI Core's TabPFN deployment {why}."
                )

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Optional[Any] = None,
        label_reliability: Optional[Any] = None,
    ) -> "_SAPAICoreBase":
        """Store the training data; the deployment fits on the next `predict*` call.

        Args:
            X: Training features.
            y: Training targets.
            sample_weight: Not supported by the deployment; must be None.
            label_reliability: Not supported by the deployment; must be None.

        Returns:
            The estimator itself.

        Raises:
            ValueError: If row weights are given, no deployment URL is set, a
                parameter asks for something the deployment does not run, or
                the hosted checks fail.
        """
        if sample_weight is not None or label_reliability is not None:
            raise ValueError(
                "`sample_weight` and `label_reliability` are not available: SAP AI "
                "Core's TabPFN deployment does not take row weights."
            )
        self._url()
        self._check_supported()
        super().fit(X, y)
        return self

    def _invoke(
        self,
        X_test: Any,
        output_type: str,
        predict_params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Check the parameters, then send the hosted predict request."""
        self._check_supported()
        return super()._invoke(X_test, output_type, predict_params)


class TabPFNClassifier(_SAPAICoreBase, _HostedClassifier):
    """TabPFN classifier served by an SAP AI Core deployment.

    Example:
        from tabpfn_client.sap_ai_core import TabPFNClassifier

        # Credentials from AICORE_SERVICE_KEY or AICORE_AUTH_URL /
        # AICORE_CLIENT_ID / AICORE_CLIENT_SECRET.
        clf = TabPFNClassifier(
            deployment_url="https://<ai-api>/v2/inference/deployments/<id>",
        )
        clf.fit(X_train, y_train)
        clf.predict_proba(X_test)
    """


class TabPFNRegressor(_SAPAICoreBase, _HostedRegressor):
    """TabPFN regressor served by an SAP AI Core deployment.

    Example:
        from tabpfn_client.sap_ai_core import SAPAICoreAuth, TabPFNRegressor

        reg = TabPFNRegressor(
            deployment_url="https://<ai-api>/v2/inference/deployments/<id>",
            auth=SAPAICoreAuth("aicore-service-key.json"),
        )
        reg.fit(X_train, y_train)
        reg.predict(X_test, output_type="quantiles", quantiles=[0.1, 0.5, 0.9])
    """
