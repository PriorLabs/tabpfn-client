#  Copyright (c) Prior Labs GmbH 2026.
#  Licensed under the Apache License, Version 2.0
"""scikit-learn estimators for a TabPFN inference container reached over HTTP.

Mirrors the `tabpfn_client.TabPFNClassifier` / `TabPFNRegressor` surface;
each `predict*` call POSTs to the user-supplied `endpoint_url` (the full
scoring URL, including the `/predict` path). `fit()` does not call the
endpoint — it just stores `X` / `y` on the estimator. The training data
is shipped to the endpoint on the next `predict*` call, where the actual
fit runs.

Auth is optional: when `api_key` is set it is sent as `Bearer <api_key>`,
otherwise no `Authorization` header is added. An endpoint whose tokens
expire takes an `httpx.Auth` as `auth` instead, which signs every request
and can fetch a new token mid-run (`tabpfn_client.sap_ai_core.SAPAICoreAuth`
is one). Set one of the two, not both.

`max_retries` sends a request again when the connection does not open, or
after an HTTP 429 or 503, waiting as long as `Retry-After` says (at most
`timeout_s`) or else 1, 2, 4, ... seconds (at most 30). It is 0 by default,
and async jobs
and thinking mode keep their own waiting. `connect_timeout_s` caps the
connect alone, so a connection that never opens fails fast and is retried
instead of waiting the whole `timeout_s`.

`n_preprocessing_jobs` is only sent when set, so the endpoint's own default
applies otherwise and gateways that allow only a fixed set of
`tabpfn_config` keys accept the request.

Cached predict is opt-in via the `model_id` constructor argument.
When set (and `fit()` has not been called), `predict*` sends
`context.model_id` and omits the training data, letting the endpoint
reuse an already-fit model. Calling `fit()` on the estimator supersedes
the constructor `model_id` — the freshly-stored training data is
shipped on the next `predict*`, matching sklearn's re-fit semantics.
To make the endpoint build a reusable cache in the first
place, set `fit_mode="fit_with_cache"`; the endpoint then returns a
`model_id` in its response, captured on the fitted attribute
`self.model_id_` so callers can construct a follow-up estimator with
`model_id=prior.model_id_`. `model_path` is similarly optional and
only sent when set; some deployments reject overrides.

`model_version` selects one of the weights families the endpoint has
baked (e.g. `"v3"`, `"v3.5"`). Only sent when set, so older containers
that don't know the field keep working.

`tabpfn_systems` selects the systems the endpoint runs around the model
(e.g. `["preprocessing", "text"]`, or `[]` for only minimal cleaning).
Only sent when set, so older containers that don't know the field keep
working. The client only checks that it is a list of strings: the
container checks the values and their order, and may accept values
beyond `"preprocessing"`, `"text"` and `"thinking"`.

`fit_mode="fit_with_cache"` also automates that round trip within one
estimator: the first `predict*` after `fit()` ships the training data as
usual, and every later one reuses the `model_id` the endpoint returned.
Workloads that predict many times against a single fit — SHAP, permutation
importance, partial dependence — otherwise pay a full re-fit per call.
The endpoint's cache is bounded, so a `model_id` can be evicted between
predicts; the estimator then ships the training data again, and the
endpoint fits anew (outside thinking mode, whose fit takes minutes: there it
surfaces as an error). `use_kv_cache=True` is a deprecated alias for
`fit_mode="fit_with_cache"`.

A request that sends `context.model_id` also sends it in the
`X-TabPFN-Model-Id` header, so a load balancer can route it to the
replica that holds the model without reading the body.

`model_id` lives on the constructor (not on `predict`) so the sklearn
estimator contract stays intact: `predict(X)` / `predict_proba(X)` work
with `Pipeline`, `GridSearchCV`, `cross_validate`, etc.

`payload_format="parquet"` sends the datasets as multipart Parquet files
instead of inline JSON. Encoding dominates request time on large tables,
and Parquet carries missing and non-finite values exactly. The JSON path
encodes them as the `NaN` / `Infinity` literals Python's `json` accepts
but the standard does not, so a strict endpoint needs Parquet for those.

`use_async=True` runs each `predict*` call as a job on the endpoint
instead of one long request; `predict*` still blocks and returns the same
result. The container must have async jobs turned on, otherwise it
answers 422. Between requests the estimator waits as long as the
endpoint's `Retry-After` header says, and it submits again when the
endpoint is too busy to take the job. If `async_timeout_s` passes first,
`predict*` raises `TimeoutError`, and the job may still run on the
endpoint. Behind more than one replica, the load balancer must send all
requests with the same `X-TabPFN-Job-Id` header to the same replica.

`thinking_mode=True`, or any `thinking_effort`, runs the fit in thinking mode
on an endpoint that serves it. The fit takes minutes, so the estimator reuses
the `model_id` the endpoint returns, as `fit_mode="fit_with_cache"` does. Without
`use_async`, `predict*` sends the same request again while the endpoint
answers that the fit still runs, or while the client times out waiting, until
`async_timeout_s` passes. After a 202 that names the fit's `model_id`, the
resend collects by that id and sends no training data. After a 503 or a client
timeout it sends the same request, which the endpoint maps to the same fit.
Behind more than one replica, such a resend that reaches another replica can
start a second fit. `group_col`, `time_col` and
`group_time_col` name columns of `X`, so they need a DataFrame and
`payload_format="parquet"`.
"""

from __future__ import annotations

import contextlib
import inspect
import io
import json
import threading
import time
import uuid
from typing import Any, Dict, List, Literal, Optional, Tuple

import httpx
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from tabpfn_client.api_models import TabPFNSystem, ThinkingEffort
from tabpfn_client.constants import MIN_TRAIN_ROWS
from tabpfn_client.utils import (
    row_weight_fields,
    row_weights_frame,
    validate_group_columns,
    warn_use_kv_cache,
)


# Multipart form field name -> JSON body key for the same dataset.
_JSON_DATASET_KEYS = {"x_train": "X_train", "y_train": "y_train", "x_test": "X_test"}

_PARQUET_MIME = "application/vnd.apache.parquet"

# A load balancer routes by these without reading the body.
_MODEL_ID_HEADER = "X-TabPFN-Model-Id"
_JOB_ID_HEADER = "X-TabPFN-Job-Id"

# Seconds to wait when the endpoint names no whole number in `Retry-After`.
_DEFAULT_RETRY_AFTER_S = 5.0

# Answers `max_retries` sends again: the endpoint refused the request without
# running it.
_RETRY_STATUSES = frozenset({429, 503})
# Errors `max_retries` sends again: the request never reached the endpoint.
_RETRY_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout)
# The longest backoff `max_retries` waits when the endpoint names no `Retry-After`.
_RETRY_BACKOFF_CAP_S = 30.0

# Guards the creation of every estimator's cached `httpx.Client`.
_CLIENT_LOCK = threading.Lock()

# Bump when a change to the estimator's attributes can't load an older state.
_STATE_VERSION = 1

# Sent for `thinking_mode=True` alone: a level, unlike `tabpfn_systems`, turns
# thinking on without replacing the endpoint's default systems.
_DEFAULT_THINKING_EFFORT = "medium"


def _to_jsonable(X: Any) -> list:
    """Coerce numpy / pandas inputs to plain Python lists for JSON."""
    if isinstance(X, pd.DataFrame):
        return X.values.tolist()
    if isinstance(X, pd.Series):
        return X.tolist()
    if isinstance(X, list):
        return X
    return np.asarray(X).tolist()


def _to_parquet_part(X: Any, name: str) -> Tuple[str, bytes, str]:
    """Serialize one dataset to a multipart Parquet file part."""
    frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    buf = io.BytesIO()
    frame.to_parquet(buf, index=False, compression="zstd")
    return (f"{name}.parquet", buf.getvalue(), _PARQUET_MIME)


def _validate_tabpfn_systems(systems: Any) -> None:
    """Check `tabpfn_systems` is a list of names; the container checks the values.

    Raises:
        ValueError: If it is not a list or tuple, or holds a non-string item.
    """
    if systems is None:
        return
    if not isinstance(systems, (list, tuple)) or any(
        not isinstance(s, str) for s in systems
    ):
        raise ValueError(
            f"tabpfn_systems must be a list of system names, not {systems!r}."
        )


def _routing_headers(
    request: Dict[str, Any], job_id: Optional[str] = None
) -> Dict[str, str]:
    """Headers that name the request's model and job for a load balancer."""
    headers: Dict[str, str] = {}
    model_id = request.get("context", {}).get("model_id")
    if model_id is not None:
        headers[_MODEL_ID_HEADER] = model_id
    if job_id is not None:
        headers[_JOB_ID_HEADER] = job_id
    return headers


def _retry_after_s(response: httpx.Response) -> float:
    """Seconds the response's `Retry-After` header asks to wait, at least one."""
    try:
        seconds = int(response.headers["Retry-After"])
    except (KeyError, ValueError):
        return _DEFAULT_RETRY_AFTER_S
    return max(float(seconds), 1.0)


def _wait(response: httpx.Response, deadline: float, what: str) -> None:
    """Sleep as long as the response asks, or raise if that ends past `deadline`."""
    wait_s = _retry_after_s(response)
    if time.monotonic() + wait_s > deadline:
        raise _out_of_time(what)
    time.sleep(wait_s)


def _out_of_time(what: str) -> TimeoutError:
    """The error for work the endpoint did not finish within `async_timeout_s`."""
    return TimeoutError(
        f"The endpoint did not answer {what} within async_timeout_s. "
        "It may still run on the endpoint."
    )


def _retry_wait_s(
    response: Optional[httpx.Response], attempt: int, max_wait_s: float
) -> float:
    """Seconds to wait before retry number `attempt` (0-based) of a plain request.

    Args:
        response: The answer that is retried, or None after a connect error.
        attempt: How many retries came before this one.
        max_wait_s: The longest `Retry-After` that is honoured.

    Returns:
        The endpoint's `Retry-After`, up to `max_wait_s`, when it names one,
        else 1, 2, 4, ... seconds up to `_RETRY_BACKOFF_CAP_S`.
    """
    if response is not None and "Retry-After" in response.headers:
        return min(_retry_after_s(response), max_wait_s)
    return min(float(2**attempt), _RETRY_BACKOFF_CAP_S)


def _still_running(response: httpx.Response) -> bool:
    """Whether a thinking answer says the fit runs and asks for the request again."""
    if response.status_code == 202:
        return True
    return response.status_code == 503 and "Retry-After" in response.headers


def _running_fit_id(response: httpx.Response) -> Optional[str]:
    """The `model_id` a 202 names its running fit by, or None."""
    if response.status_code != 202:
        return None
    try:
        body = response.json()
    except ValueError:
        return None
    return body.get("model_id") if isinstance(body, dict) else None


def _model_not_held(response: httpx.Response) -> bool:
    """Whether the endpoint answered that it no longer holds the requested `model_id`."""
    if response.status_code != 404:
        return False
    try:
        body = response.json()
    except ValueError:
        body = None
    # Containers from before error codes answer a 404 without one.
    code = body.get("error_code") if isinstance(body, dict) else None
    return code in (None, "MODEL_NOT_CACHED")


def _thinking_fields(
    *,
    effort: Optional[str],
    timeout_s: Optional[float],
    metric: Optional[str],
    group_col: Optional[str | List[str]],
    time_col: Optional[str],
    group_time_col: Optional[str],
) -> Dict[str, Any]:
    """The top-level request fields that run a predict in thinking mode."""
    fields = {
        "thinking_effort": effort or _DEFAULT_THINKING_EFFORT,
        "thinking_timeout_s": timeout_s,
        "thinking_metric": metric,
        "thinking_group_col": group_col,
        "thinking_time_col": time_col,
        "thinking_group_time_col": group_time_col,
    }
    return {name: value for name, value in fields.items() if value is not None}


class _HostedBase(BaseEstimator):
    """Shared HTTP plumbing for the endpoint-backed TabPFN estimators."""

    _TASK: str = ""  # overridden by subclasses

    def __init__(
        self,
        endpoint_url: str,
        api_key: Optional[str] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        model_id: Optional[str] = None,
        model_path: Optional[str] = None,
        model_version: Optional[str] = None,
        fit_mode: Optional[
            Literal["fit_preprocessors", "low_memory", "fit_with_cache", "batched"]
        ] = None,
        n_estimators: int | None = None,
        softmax_temperature: float | None = None,
        balance_probabilities: bool = False,
        average_before_softmax: bool | None = None,
        inference_precision: Literal["autocast", "auto"] | None = None,
        random_state: int | None = 0,
        inference_config: Dict[str, Any] | None = None,
        n_preprocessing_jobs: int | None = None,
        memory_saving_mode: bool | Literal["auto"] | None = None,
        categorical_features_indices: List[int] | None = None,
        timeout_s: float = 300.0,
        payload_format: Literal["json", "parquet"] = "json",
        use_kv_cache: bool = False,
        tabpfn_systems: Optional[List[TabPFNSystem | str]] = None,
        use_async: bool = False,
        async_timeout_s: float = 3600.0,
        thinking_mode: bool = False,
        thinking_effort: Optional[ThinkingEffort] = None,
        thinking_timeout_s: Optional[float] = None,
        thinking_metric: Optional[str] = None,
        group_col: Optional[str | List[str]] = None,
        time_col: Optional[str] = None,
        group_time_col: Optional[str] = None,
        auth: Optional[httpx.Auth] = None,
        max_retries: int = 0,
        connect_timeout_s: Optional[float] = None,
    ):
        self.endpoint_url = endpoint_url
        self.api_key = api_key
        self.extra_headers = extra_headers
        self.model_id = model_id
        self.model_path = model_path
        self.model_version = model_version
        self.fit_mode = fit_mode
        self.n_estimators = n_estimators
        self.softmax_temperature = softmax_temperature
        self.balance_probabilities = balance_probabilities
        self.average_before_softmax = average_before_softmax
        self.inference_precision = inference_precision
        self.random_state = random_state
        self.inference_config = inference_config
        self.n_preprocessing_jobs = n_preprocessing_jobs
        self.memory_saving_mode = memory_saving_mode
        self.categorical_features_indices = categorical_features_indices
        self.timeout_s = timeout_s
        self.payload_format = payload_format
        self.use_kv_cache = use_kv_cache
        self.tabpfn_systems = tabpfn_systems
        self.use_async = use_async
        self.async_timeout_s = async_timeout_s
        self.thinking_mode = thinking_mode
        self.thinking_effort = thinking_effort
        self.thinking_timeout_s = thinking_timeout_s
        self.thinking_metric = thinking_metric
        self.group_col = group_col
        self.time_col = time_col
        self.group_time_col = group_time_col
        self.auth = auth
        self.max_retries = max_retries
        self.connect_timeout_s = connect_timeout_s

    @property
    def _thinking_active(self) -> bool:
        return self.thinking_mode or self.thinking_effort is not None

    def _check_structure_columns(self, X: Any) -> None:
        """Check `group_col`, `time_col` and `group_time_col` against `X`.

        Raises:
            ValueError: If one is set without thinking mode or without the
                Parquet payload, or does not fit `X`.
        """
        columns = (self.group_col, self.time_col, self.group_time_col)
        if all(column is None for column in columns):
            return
        if not self._thinking_active:
            raise ValueError(
                "`group_col`, `time_col` and `group_time_col` need thinking mode. "
                "Set `thinking_mode=True`."
            )
        # The JSON payload sends rows without column names.
        if self.payload_format != "parquet":
            raise ValueError(
                "`group_col`, `time_col` and `group_time_col` need "
                '`payload_format="parquet"`, which keeps the column names.'
            )
        validate_group_columns(
            X,
            enabled=True,
            group_col=self.group_col,
            time_col=self.time_col,
            group_time_col=self.group_time_col,
        )

    def _build_tabpfn_config(self) -> Dict[str, Any]:
        cfg: Dict[str, Any] = {
            "n_estimators": self.n_estimators,
            "softmax_temperature": self.softmax_temperature,
            "average_before_softmax": self.average_before_softmax,
            "inference_precision": self.inference_precision,
            "random_state": self.random_state,
            "inference_config": self.inference_config,
        }
        if self.n_preprocessing_jobs is not None:
            cfg["n_preprocessing_jobs"] = self.n_preprocessing_jobs
        if self.memory_saving_mode is not None:
            cfg["memory_saving_mode"] = self.memory_saving_mode
        if self.categorical_features_indices is not None:
            cfg["categorical_features_indices"] = self.categorical_features_indices
        if self.model_path is not None:
            cfg["model_path"] = self.model_path
        # The endpoint hands back a reusable `model_id` only when asked to keep
        # the cache, so `use_kv_cache` implies that fit_mode; an explicit one
        # still wins. Resolved here to leave the constructor argument untouched.
        fit_mode = self.fit_mode
        if fit_mode is None and self.use_kv_cache:
            fit_mode = "fit_with_cache"
        if fit_mode is not None:
            cfg["fit_mode"] = fit_mode
        if self._TASK == "classification":
            cfg["balance_probabilities"] = self.balance_probabilities
        return cfg

    def _headers(self) -> Dict[str, str]:
        headers: Dict[str, str] = {"Accept": "application/json"}
        if self.payload_format == "json":
            headers["Content-Type"] = "application/json"
        # The API key is optional because some deployments do not require it
        if self.api_key is not None:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.extra_headers:
            headers.update(self.extra_headers)
        return headers

    def _url(self) -> str:
        """The scoring URL every request goes to."""
        return self.endpoint_url

    def _auth(self) -> Optional[httpx.Auth]:
        """The `httpx.Auth` that signs every request, or None."""
        return self.auth

    def _check_auth(self) -> None:
        """Refuse `api_key` and `auth` together: both would set `Authorization`.

        Raises:
            ValueError: If both are set.
        """
        if self.api_key is not None and self.auth is not None:
            raise ValueError("Set `api_key` or `auth`, not both.")

    def _http_client(self) -> httpx.Client:
        # Cache the httpx.Client so repeated predict* calls reuse the TCP /
        # TLS connection (keep-alive) instead of redoing the handshake on
        # every request.
        client = getattr(self, "_cached_client", None)
        if client is not None:
            return client
        with _CLIENT_LOCK:
            client = getattr(self, "_cached_client", None)
            if client is not None:
                return client
            timeout = httpx.Timeout(
                self.timeout_s,
                connect=self.timeout_s
                if self.connect_timeout_s is None
                else self.connect_timeout_s,
            )
            client = httpx.Client(timeout=timeout, auth=self._auth())
            self._cached_client = client
            return client

    def set_params(self, **params: Any) -> Any:
        """Set parameters; the next request builds a client with the new ones."""
        result = super().set_params(**params)
        self.__dict__.pop("_cached_client", None)
        return result

    def __getstate__(self) -> Dict[str, Any]:
        # httpx.Client isn't pickleable; strip the cache for sklearn pickling.
        state = self.__dict__.copy()
        state.pop("_cached_client", None)
        state["_state_version"] = _STATE_VERSION
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Restore a pickle, filling parameters an older version lacks with defaults."""
        # A state pickled before versioning carries none; it loads as version 0.
        version = state.get("_state_version", 0)
        if version > _STATE_VERSION:
            raise ValueError(
                f"This estimator was saved by a newer tabpfn-client (state "
                f"version {version}; this one reads up to {_STATE_VERSION}). "
                "Upgrade tabpfn-client to load it."
            )

        # A state pickled before a parameter existed lacks it; its default
        # keeps `predict*`, `get_params()` and `clone()` working. A subclass
        # may forward most parameters as **kwargs, so every class's own
        # signature counts, the most derived one winning.
        defaults: Dict[str, Any] = {}
        for cls in reversed(type(self).__mro__):
            init = cls.__dict__.get("__init__")
            if init is None or cls is object:
                continue
            for p in inspect.signature(init).parameters.values():
                if p.default is not p.empty:
                    defaults[p.name] = p.default
        restored = {**defaults, **state}
        restored.pop("_state_version", None)
        super().__setstate__(restored)

    def fit(
        self,
        X: Any,
        y: Any,
        sample_weight: Optional[Any] = None,
        label_reliability: Optional[Any] = None,
    ) -> "_HostedBase":
        """Store the training data; the endpoint fits on the next `predict*` call.

        Clears any `model_id_` captured from an earlier fit.

        Args:
            X: Training features.
            y: Training targets.
            sample_weight: How much each row counts in the fit, one value per
                row. Experimental: needs a model that takes weights.
            label_reliability: How far to trust each target, one value in
                [0, 1] per row. Experimental: needs a model that takes weights.

        Returns:
            The estimator itself.

        Raises:
            ValueError: If `X` and `y` have different numbers of samples, there
                are fewer than 2 training samples, or thinking mode is on and
                `y` has only one class.
            ValueError: If `sample_weight` or `label_reliability` is not valid,
                or is given for a fit that the endpoint keeps.
            ValueError: If `group_col`, `time_col` or `group_time_col` is set
                without thinking mode or the Parquet payload, or does not fit
                `X`.
        """
        X_arr = X if isinstance(X, pd.DataFrame) else np.asarray(X)
        y_arr = y if isinstance(y, (pd.DataFrame, pd.Series)) else np.asarray(y)
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(
                f"X and y must have the same number of samples; "
                f"got X={X_arr.shape}, y={y_arr.shape}"
            )
        if X_arr.shape[0] < MIN_TRAIN_ROWS:
            raise ValueError(
                f"Found {X_arr.shape[0]} sample(s) in the training set, but at least "
                f"{MIN_TRAIN_ROWS} are required."
            )
        self._check_auth()
        self._check_structure_columns(X)
        classes = np.unique(y_arr) if self._TASK == "classification" else None
        # Refused here rather than after the first predict has sent the data.
        if classes is not None and self._thinking_active and len(classes) < 2:
            raise ValueError(
                "y contains only one class; thinking mode needs at least 2 classes."
            )
        row_weights = row_weights_frame(
            sample_weight, label_reliability, X_arr.shape[0]
        )
        if row_weights is not None and (
            self.use_kv_cache
            or self.fit_mode == "fit_with_cache"
            or self._thinking_active
        ):
            raise ValueError(
                "`sample_weight` and `label_reliability` are not supported for a fit "
                "that the endpoint keeps: `use_kv_cache`, "
                "`fit_mode='fit_with_cache'` or thinking mode."
            )
        warn_use_kv_cache(self.use_kv_cache)
        self.X_train_ = X_arr
        self.y_train_ = y_arr
        self.row_weights_ = row_weights
        # New training data invalidates any cached model_id captured from a
        # prior predict; otherwise `predict(X, model_id=self.model_id_)` would
        # keep hitting the old server-side model.
        self.model_id_ = None
        self._cached_model_id: Optional[str] = None
        if classes is not None:
            self.classes_ = classes
        return self

    def _invoke(
        self,
        X_test: Any,
        output_type: str,
        predict_params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Send a predict request to the endpoint and return the JSON response.

        Sends the cached or constructor `model_id` in place of the training
        data when applicable, and records a returned `model_id` on
        `model_id_`. Ships the training data again when the endpoint has
        evicted a kept fit.

        Raises:
            ValueError: If `tabpfn_systems` is not a list of strings, or a
                structure column does not fit `X_test`.
            sklearn.exceptions.NotFittedError: If neither training data nor a
                `model_id` is available.
            httpx.HTTPStatusError: If the endpoint answers with a non-2xx
                status.
            TimeoutError: If `use_async` or thinking mode is set and the
                endpoint has not answered within `async_timeout_s`.
        """
        _validate_tabpfn_systems(self.tabpfn_systems)
        self._check_auth()
        self._check_structure_columns(X_test)
        thinking = self._thinking_active
        params: Dict[str, Any] = {"output_type": output_type}
        if predict_params:
            params.update(predict_params)

        request: Dict[str, Any] = {
            "task_config": {
                "task": self._TASK,
                "tabpfn_config": self._build_tabpfn_config(),
                "predict_params": params,
            }
        }
        # Sits at the top level of the request, not under tabpfn_config — the
        # serving container reads it there to resolve a baked checkpoint path.
        # Omitted when unset so older containers that reject unknown fields
        # (422) keep working.
        if self.model_version is not None:
            request["model_version"] = self.model_version
        # Top level and omitted when unset too; `[]` is a real choice, so it is sent.
        if self.tabpfn_systems is not None:
            request["tabpfn_systems"] = list(self.tabpfn_systems)
        # Sent on a collect by `model_id` too: the endpoint routes it by them.
        if thinking:
            request.update(
                _thinking_fields(
                    effort=self.thinking_effort,
                    timeout_s=self.thinking_timeout_s,
                    metric=self.thinking_metric,
                    group_col=self.group_col,
                    time_col=self.time_col,
                    group_time_col=self.group_time_col,
                )
            )
        datasets: Dict[str, Any] = {"x_test": X_test}

        # Precedence: a completed fit() wins over the constructor's model_id.
        # Rationale — if the caller ran fit(new_X, new_y) on an estimator that
        # was constructed with model_id set, they have re-trained; the cached
        # id is now stale relative to the new data. Falls back to the cached
        # path only when fit() was never called.
        has_training_data = hasattr(self, "X_train_") and hasattr(self, "y_train_")
        # An earlier predict against this fit already left a model on the
        # endpoint; reuse it rather than re-sending data it still holds. A
        # thinking endpoint always keeps its fit.
        reuse = self.fit_mode == "fit_with_cache" or self.use_kv_cache or thinking
        cached_id = getattr(self, "_cached_model_id", None) if reuse else None
        if cached_id is not None:
            request["context"] = {"model_id": cached_id}
        elif has_training_data:
            # y_train on the wire is 2D (n_samples, 1).
            y_arr = np.asarray(self.y_train_)
            if y_arr.ndim == 1:
                y_arr = y_arr.reshape(-1, 1)
            datasets["x_train"] = self.X_train_
            datasets["y_train"] = y_arr
            request.update(row_weight_fields(getattr(self, "row_weights_", None)))
        elif self.model_id is not None:
            request["context"] = {"model_id": self.model_id}
        else:
            # Neither path available — raise the standard sklearn error.
            check_is_fitted(self, ["X_train_", "y_train_"])

        if self.use_async:
            resp = self._post_async(request, datasets)
        elif thinking:
            resp = self._post_until_fitted(request, datasets)
        else:
            resp = self._post_with_retries(request, datasets, _routing_headers(request))
        # Not in thinking mode: a fit there takes minutes, which a predict that
        # misses the fit's replica on every call would pay each time.
        evicted = cached_id is not None and not thinking and _model_not_held(resp)
        if evicted and has_training_data:
            # The endpoint evicted the kept fit; the training data is still here.
            self._cached_model_id = None
            return self._invoke(X_test, output_type, predict_params)
        resp.raise_for_status()
        payload = resp.json()

        returned_id = payload.get("model_id")
        if returned_id is not None:
            self.model_id_ = returned_id
            if reuse:
                self._cached_model_id = returned_id

        return payload

    def _post(
        self,
        request: Dict[str, Any],
        datasets: Dict[str, Any],
        headers: Dict[str, str],
    ) -> httpx.Response:
        """POST the request, with the datasets inline or as Parquet files."""
        # Replaces same-named `extra_headers` in any case, so they can't
        # reroute the request.
        sent = httpx.Headers(self._headers())
        sent.update(headers)
        if self.payload_format == "parquet":
            return self._http_client().post(
                self._url(),
                data={"request": json.dumps(request)},
                files={
                    name: _to_parquet_part(value, name)
                    for name, value in datasets.items()
                },
                headers=sent,
            )
        body = dict(request)
        for name, value in datasets.items():
            body[_JSON_DATASET_KEYS[name]] = _to_jsonable(value)
        # Not httpx's `json=`, which rejects non-finite floats outright;
        # `json.dumps` writes the literals Python's own decoder reads back.
        return self._http_client().post(
            self._url(),
            content=json.dumps(body).encode("utf-8"),
            headers=sent,
        )

    def _post_with_retries(
        self,
        request: Dict[str, Any],
        datasets: Dict[str, Any],
        headers: Dict[str, str],
    ) -> httpx.Response:
        """`_post`, sent again up to `max_retries` times while it fails transiently.

        A connection that does not open, and an HTTP 429 or 503, is retried (see `_retry_wait_s` for the waits); any other answer or error
        is returned or raised as it is. Once the retries are used up, the last
        answer is returned, or the last connect error raised.
        """
        attempt = 0
        while True:
            try:
                resp: Optional[httpx.Response] = self._post(request, datasets, headers)
            except _RETRY_ERRORS:
                if attempt >= self.max_retries:
                    raise
                resp = None
            else:
                if (
                    resp.status_code not in _RETRY_STATUSES
                    or attempt >= self.max_retries
                ):
                    return resp
            time.sleep(_retry_wait_s(resp, attempt, self.timeout_s))
            attempt += 1

    def _post_async(
        self, request: Dict[str, Any], datasets: Dict[str, Any]
    ) -> httpx.Response:
        """Run the request as a job on the endpoint and return its final answer."""
        deadline = time.monotonic() + self.async_timeout_s

        while True:
            # A refused submit registers no job, so each try gets a new id.
            job_id = uuid.uuid4().hex
            resp = self._submit(request, datasets, job_id)
            if resp.status_code == 202 or "Retry-After" not in resp.headers:
                break
            _wait(resp, deadline, f"job {job_id}")

        # A final answer never carries `Retry-After`; the endpoint drops those.
        while resp.status_code == 202 or "Retry-After" in resp.headers:
            _wait(resp, deadline, f"job {job_id}")
            # Behind a proxy a poll can queue for longer than `timeout_s`. It
            # only reads, so the loop keeps the last answer and polls again.
            with contextlib.suppress(httpx.TimeoutException):
                resp = self._poll(request, job_id)
        return resp

    def _post_until_fitted(
        self, request: Dict[str, Any], datasets: Dict[str, Any]
    ) -> httpx.Response:
        """POST a thinking request again while its fit runs; return the final answer."""
        deadline = time.monotonic() + self.async_timeout_s
        headers = _routing_headers(request)
        while True:
            # An endpoint without a wait limit holds the request for the whole
            # fit. A resend of the same body joins that fit, so a client
            # timeout means only that the answer is not there yet.
            try:
                resp = self._post(request, datasets, headers)
            except httpx.TimeoutException:
                if time.monotonic() >= deadline:
                    raise _out_of_time("the thinking fit") from None
                continue
            if not _still_running(resp):
                return resp
            _wait(resp, deadline, "the thinking fit")
            model_id = _running_fit_id(resp)
            if model_id is not None:
                # A collect by id sends no training data again, and its
                # model-id header lets a load balancer reach the replica that
                # runs the fit instead of starting a second one elsewhere.
                request = {**request, "context": {"model_id": model_id}}
                datasets = {"x_test": datasets["x_test"]}
                headers = _routing_headers(request)

    def _submit(
        self, request: Dict[str, Any], datasets: Dict[str, Any], job_id: str
    ) -> httpx.Response:
        """POST the request as the job `job_id`."""
        body = {**request, "execution": "async", "job_id": job_id}
        return self._post(body, datasets, _routing_headers(request, job_id))

    def _poll(self, request: Dict[str, Any], job_id: str) -> httpx.Response:
        """Ask the endpoint for the answer to the job `job_id`."""
        headers = httpx.Headers(self._headers())
        # Parquet mode sets no Content-Type, and the endpoint reads only a
        # JSON body as a poll.
        headers.update(
            {"Content-Type": "application/json", **_routing_headers(request, job_id)}
        )
        return self._http_client().post(
            self._url(),
            content=json.dumps({"job_id": job_id}).encode("utf-8"),
            headers=headers,
        )


class TabPFNClassifier(ClassifierMixin, _HostedBase):
    """TabPFN classifier backed by a self-hosted inference endpoint.

    Example:
        from tabpfn_client.hosted import TabPFNClassifier
        clf = TabPFNClassifier(
            endpoint_url="https://<your-endpoint>/predict",
            api_key="<optional-bearer-token>",
        )
        clf.fit(X_train, y_train)
        clf.predict(X_test)
        clf.predict_proba(X_test)
    """

    _TASK = "classification"

    def predict(self, X: Any) -> np.ndarray:
        """Predict class labels for `X`."""
        result = self._invoke(X, output_type="preds")
        return np.asarray(result["prediction"])

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict class probabilities for `X`."""
        result = self._invoke(X, output_type="probas")
        return np.asarray(result["prediction"])


class TabPFNRegressor(RegressorMixin, _HostedBase):
    """TabPFN regressor backed by a self-hosted inference endpoint.

    Example:
        from tabpfn_client.hosted import TabPFNRegressor
        reg = TabPFNRegressor(
            endpoint_url="https://<your-endpoint>/predict",
            api_key="<optional-bearer-token>",
        )
        reg.fit(X_train, y_train)
        reg.predict(X_test)
        reg.predict(X_test, output_type="quantiles", quantiles=[0.1, 0.5, 0.9])
    """

    _TASK = "regression"

    def predict(
        self,
        X: Any,
        output_type: str = "mean",
        quantiles: Optional[list] = None,
    ) -> np.ndarray:
        """Predict regression targets for `X`.

        Args:
            X: Test features.
            output_type: Which prediction to return, e.g. "mean", "median" or
                "quantiles".
            quantiles: Quantile levels to compute when `output_type` is
                "quantiles".

        Returns:
            The endpoint's prediction as an array.
        """
        predict_params: Dict[str, Any] = {}
        if quantiles is not None:
            predict_params["quantiles"] = quantiles
        result = self._invoke(
            X,
            output_type=output_type,
            predict_params=predict_params,
        )
        return np.asarray(result["prediction"])
