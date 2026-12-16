#  Copyright (c) Prior Labs GmbH 2025.
#  Licensed under the Apache License, Version 2.0

"""Hosted TabPFN estimators with a scikit-learn-compatible interface."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from uuid import UUID, uuid4
from collections.abc import Callable, Iterable, Iterator, Mapping, Sized
from typing import Any, Literal, TypeVar, cast, get_args, overload
from typing_extensions import Self

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.base import ClassifierMixin, RegressorMixin
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import check_cv
from sklearn.utils import column_or_1d
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted
from tabpfn_client.client import (
    ServiceClient,
    ClientOptions,
    PredictionResult,
    _cross_validate_resume_hint,
    _resume_hint,
)
from tabpfn_client.config import Config, init
from tabpfn_client.constants import (
    MIN_TRAIN_ROWS,
    URL_TABPFN_EXTENSIONS_GITHUB_MANY_CLASS_CODE,
)
from tabpfn_client.errors import (
    CrossValidateFailedError,
    FitFailedError,
    FittedModelNotFoundError,
    PredictFailedError,
    PredictionGoneError,
)
from tabpfn_client.api_models import ModelVersion
from tabpfn_client.utils import (
    model_limit_from_version,
    model_version_from_path,
    row_weights_frame,
    validate_group_columns,
    validate_text_handling,
)
from tabpfn_client.service_wrapper import InferenceClient
from tabpfn_client.api_models import (
    GetSettingsResponse,
    ModelLimit,
    RegressorTabPFNConfig,
    ClassifierTabPFNConfig,
    RegressorPredictParams,
    ClassifierPredictParams,
    ClassifierOutputType,
    ClassifierConfig,
    RegressorConfig,
    ThinkingConfig,
    ThinkingLimit,
    FitTaskConfig,
    ClassifierFitTaskConfig,
    RegressorFitTaskConfig,
    ThinkingEffort,
    TabPFNSystem,
    TextHandling,
    FitResponse,
    FitStatus,
    FitTimings,
    GetCrossValidateResultResponse,
)
from tabpfn_client.models import (
    ApiMode,
    ClassifierPresetLiteral,
    FitModeLiteral,
    RegressorPresetLiteral,
    TabPFNConfig,
)
from tabpfn_client.persistence import ModelPersistenceMixin, _PendingPredict

try:
    from torch import Tensor  # type: ignore
except ImportError:
    Tensor = None

TORCH_AVAILABLE = Tensor is not None

logger = logging.getLogger(__name__)

# Sentinel values for `model_path` that defer model selection to the server.
# `None` means the caller didn't pick a model; "auto" is the canonical name
# (matches the OSS tabpfn package); "default" is a backward-compatible alias.
_AUTO_MODEL_PATH_ALIASES = (None, "auto", "default")

# One `<version>_default` alias per model version the API schema declares,
# newest first (the order users see in `list_available_models()`). The server
# resolves each alias to its current default checkpoint for that version.
_DEFAULT_MODEL_NAMES = tuple(f"{v.value}_default" for v in reversed(ModelVersion))

# Prediction compute scales with n_train_rows * n_test_rows, so the API caps
# their product. The effective per-call test row limit therefore shrinks as
# the fitted training set grows (e.g. 1M training rows -> 250k test rows).
# The server sends its budget via get_settings (`predict_row_pairs_budget`);
# this is only the fallback for servers that predate that field.
FALLBACK_PREDICT_ROW_PAIRS_BUDGET = 250_000 * 1_000_000

# Most test rows the API predicts in one request against a cached fit.
CACHED_FIT_MAX_TEST_ROWS = 10_000

# The outputs each estimator predicts. The server accepts more, and would bill a
# background prediction whose output the estimator cannot return.
ClassifierOutputLiteral = Literal["preds", "probas"]
RegressorOutputLiteral = Literal["mean", "median", "mode", "quantiles", "full", "main"]

# What `cross_val_predict()` returns: the methods of each estimator, and the
# regressor outputs that are one value per row.
ClassifierCrossValMethodLiteral = Literal["predict", "predict_proba"]
RegressorCrossValMethodLiteral = Literal["predict"]
RegressorCrossValOutputLiteral = Literal["mean", "median", "mode"]


@dataclass(frozen=True)
class _PendingCrossValPredict:
    """A cross-validation the model holds until `wait_for_cross_val_predict()`.

    Attributes:
        cv_job_id: The id of the server's cross-validation job.
        n_rows: The rows of the train set, which the predictions cover.
        method: `"predict"` or `"predict_proba"`.
        classes: The classes of the classifier's targets; None for a regressor.
        split_rows: For `cross_val_predict_splits()`, the test rows of each
            split; None for `cross_val_predict()`.
    """

    cv_job_id: UUID
    n_rows: int
    method: str
    classes: np.ndarray | None = None
    split_rows: tuple[int, ...] | None = None


class TabPFNModelSelection:
    """Base class for TabPFN model selection and path handling."""

    _AVAILABLE_MODELS: list[str] = []

    @classmethod
    def list_available_models(cls) -> list[str]:
        """Return the model names accepted as `model_path`."""
        return cls._AVAILABLE_MODELS

    @classmethod
    def create_default_for_version(
        cls, version: ModelVersion | str, **overrides
    ) -> Self:
        """Construct an estimator that uses the given version of the model.

        Any kwargs will override the default settings, except for `model_path`.

        Args:
            version: The model version to use.
            **overrides: Constructor arguments other than `model_path`.

        Returns:
            The constructed estimator.

        Raises:
            ValueError: If `version` is not a known model version.
        """
        try:
            version = ModelVersion(version)
        except ValueError:
            raise ValueError(
                f"Invalid model version: {version}. "
                f"Available versions are: {', '.join(list(ModelVersion))}."
            )
        options = overrides.copy()
        options["model_path"] = f"{version.value}_default"
        return cls(**options)


class _ServerTimingsMixin:
    """Server-reported timings of an estimator's last `fit()` and `predict()`."""

    # Class-level default so estimators pickled before this attribute existed load.
    _last_timings: dict[str, Any] | None = None
    _last_meta: dict[str, Any]

    def _store_predict_meta(self, results: list[PredictionResult]) -> None:
        """Keep the metadata and timings of a prediction sent in `results`."""
        # Metadata describes the request, and every request of a split
        # prediction shares the same config; the last one stands for them all.
        self._last_meta = results[-1].metadata
        self._last_timings = (
            results[0].timings
            if len(results) == 1
            else _combine_timings([r.timings for r in results])
        )

    @property
    def last_predict_timings(self) -> dict[str, Any] | None:
        """Seconds per stage of the most recent prediction, or None."""
        return self._last_timings

    def get_timings(self) -> dict[str, dict[str, Any] | None]:
        """Seconds the server spent on the last fit and the last prediction.

        Returns ``{"fit": ..., "predict": ...}``:

        - ``fit``: ``elapsed_s``, ``queue_wait_s``, ``train_set_transform_s``,
          ``fit_s``.
        - ``predict``: ``test_set_transform_queue_wait_s``,
          ``test_set_transform_s``, ``predict_queue_wait_s``, ``predict_s``.
          A prediction sent in several requests reports their sum.

        Queue wait is time spent waiting for the server to start the work. An
        entry is None before the first call, while a fit is pending, on a model
        restored with `load_model()` from a completed fit, and when the server
        does not report timings.
        """
        return {
            "fit": getattr(self, "fit_timings_", None),
            "predict": self.last_predict_timings,
        }


def _combine_timings(
    timings: list[dict[str, Any] | None],
) -> dict[str, Any] | None:
    """Timings of one prediction sent in several requests: seconds add up per stage."""
    reported = [t for t in timings if t is not None]
    if not reported:
        return None
    combined: dict[str, Any] = {}
    for key in dict.fromkeys(k for t in reported for k in t):
        values = [t[key] for t in reported if t.get(key) is not None]
        combined[key] = round(sum(values), 3) if values else None
    return combined


def _timings_dict(timings: FitTimings | None) -> dict[str, Any] | None:
    """Return server-reported fit timings as the plain dict `fit_timings_` holds."""
    return timings.model_dump(mode="json") if timings is not None else None


# What a predict request returns: one result, or one per test set.
_PredictOutputT = TypeVar("_PredictOutputT")


class _AsyncMixin(ModelPersistenceMixin):
    """Starts work on the TabPFN server without waiting for it, and waits for it.

    `submit_fit()` returns as soon as the server has accepted the fit, leaving
    the model pending until `wait_for_fit()` sees the fit complete. In between,
    `save_model()` saves the pending fit, for a later run to load and wait for.
    Each estimator's `submit_predict()` does the same for a prediction, which
    the model holds until its `wait_for_predict()` returns it. `predict()`
    holds its own prediction while it waits for it, as `fit()` holds its fit,
    so a wait that stops can be resumed with `wait_for_predict()`.
    """

    # Set by the estimator's `__init__`.
    client_options: ClientOptions
    text_handling: TextHandling
    paper_version: bool
    thinking_mode: bool
    thinking_effort: ThinkingEffort | None
    group_col: str | list[str] | None
    time_col: str | None
    group_time_col: str | None
    categorical_features_indices: list[int] | None
    api_mode: ApiMode
    _fit_count: int

    # Class-level default so models pickled before this attribute existed load.
    _pending_cross_val_predict: _PendingCrossValPredict | None = None

    def submit_fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        sample_weight: npt.ArrayLike | None = None,
        label_reliability: npt.ArrayLike | None = None,
        *,
        description: str | None = None,
    ) -> Self:
        """Start fitting the model on the server, without waiting for the fit.

        Checks and uploads the training data as `fit()` does, but returns as
        soon as the server has accepted the fit, which it then runs as a
        background job, whatever `api_mode` is. Until `wait_for_fit()` sees
        the fit complete, the model is pending: `predict()` raises
        `NotFittedError`, and `save_model()` saves it as a pending fit, which
        a later run can `load_model()` and wait for. The id of the fit is in
        `model_id_` as soon as `submit_fit()` returns, for logs or support
        requests.

        Args:
            X: The input data.
            y: The target variable.
            sample_weight: Experimental. One non-negative weight per training
                row, roughly how many rows it stands for. Only relative values
                matter. Not every model takes weights; the server rejects them
                for one that does not, for thinking mode and for
                `fit_mode="fit_with_cache"`.
            label_reliability: Experimental. One value in [0, 1] per training
                row: how much to trust its label, from 1 (known to be right) to
                0 (carries no information).
            description: Description of the dataset and task for the server.

        Returns:
            self

        Raises:
            ValueError: If the data or the estimator's parameters are invalid,
                or the data exceeds the model limits.
        """
        return self._fit(
            X,
            y,
            description,
            submit=True,
            sample_weight=sample_weight,
            label_reliability=label_reliability,
        )

    def wait_for_fit(self) -> Self:
        """Wait for the server to complete the fit `submit_fit()` started.

        Polls the server until the fit has completed, after which the model
        can predict. A model `load_model()` restored from a record of a pending
        fit is waited for the same way. Returns at once, without a request, if
        the fit has already completed.

        Returns:
            self

        Raises:
            NotFittedError: If the model has no fit to wait for.
            FitFailedError: If the server reports that the fit failed. The
                model is then unfitted.
            FittedModelNotFoundError: If the server does not have the fit, for
                instance because it was deleted. The model is then unfitted.
            TimeoutError: If the fit has not completed within
                `TABPFN_CLIENT_ASYNC_POLL_TIMEOUT` seconds. The model is still
                pending, so `wait_for_fit()` can be called again.
            RuntimeError: If polling for the fit fails 4 times in a row with
                an unexpected error. The model is still pending.
        """
        if not self._fit_pending:
            check_is_fitted(
                self,
                msg="This %(name)s has no fit to wait for. Call submit_fit() first.",
            )
            return self
        # A model restored by `load_model()` can get here without `fit()`, which
        # is what otherwise authorizes the HTTP client.
        init()
        logger.debug(f"Waiting for fit {self.model_id_} to complete.")
        try:
            response = InferenceClient.wait_for_fit(
                self.model_id_, client_options=self.client_options
            )
        except (FitFailedError, FittedModelNotFoundError):
            self._forget_fit()
            raise
        self.fit_timings_ = _timings_dict(response.timings)
        self._fit_pending = False
        return self

    def _fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        description: str | None,
        *,
        submit: bool,
        sample_weight: npt.ArrayLike | None,
        label_reliability: npt.ArrayLike | None,
    ) -> Self:
        """Fit as `fit()` does or, with `submit`, as `submit_fit()` does."""
        raise NotImplementedError  # Each estimator fits its own task.

    def _check_fitted(self) -> None:
        """Raise `NotFittedError` unless the model has a completed fit.

        Asks the server nothing: whether a pending fit has completed is for
        `wait_for_fit()` to find out.
        """
        if self._fit_pending:
            raise NotFittedError(
                f"Fit {self.model_id_} may not have completed yet. Call "
                "wait_for_fit() before predicting."
            )
        check_is_fitted(self)

    def _set_fit(
        self,
        fit_result: FitResponse,
        *,
        n_train_rows: int,
    ) -> None:
        """Assign the fitted state both estimators keep, for one fit.

        A fit the server is still running leaves the model pending. A pending
        prediction belongs to the previous fit, so it is dropped.
        """
        self._drop_pending_predict("a new fit replaced the one it was made with")
        self.model_id_ = fit_result.fitted_train_set_id
        self.fit_timings_ = _timings_dict(fit_result.timings)
        self._n_train_rows = n_train_rows
        self._fit_pending = fit_result.status != FitStatus.COMPLETED

    def _forget_fit(self) -> None:
        """Drop the fit `model_id_` refers to, leaving the model unfitted."""
        for name in ("model_id_", "classes_", "fit_timings_"):
            vars(self).pop(name, None)
        self._n_train_rows = None
        self._fit_pending = False
        self._drop_pending_predict("the model no longer has its fit")

    def _set_pending_predict(self, pending: _PendingPredict) -> None:
        """Hold a prediction the server accepted, in place of any earlier one."""
        self._drop_pending_predict("submit_predict() started a new one")
        self._pending_predict = pending

    def _predict_holding(
        self,
        output_type: str,
        request: Callable[[Callable[[UUID | None], None]], _PredictOutputT],
        *,
        hold: bool = True,
    ) -> _PredictOutputT:
        """Run `predict()`'s request, holding its prediction as `fit()` holds a fit.

        Once the server has accepted the new prediction, it replaces the
        pending one, as with `submit_predict()`. While the client waits for a
        prediction the server runs as a background job, the model holds it, so
        that a wait that stops (a timeout, an interrupt) leaves it pending for
        `wait_for_predict()` and `save_model()`. A request that fails before
        the server accepts the prediction leaves the earlier one pending.

        Args:
            output_type: The output the prediction is asked for.
            request: Sends the prediction and waits for it, calling the
                callback it is given once the server has accepted it.
            hold: Whether to hold a background job. False for a request of
                several jobs, which one pending prediction cannot stand for.

        Returns:
            What `request` returns.
        """
        held: _PendingPredict | None = None

        def accepted(fitted_test_set_id: UUID | None) -> None:
            nonlocal held
            self._drop_pending_predict("predict() started a new one")
            if hold and fitted_test_set_id is not None:
                held = _PendingPredict(fitted_test_set_id, output_type)
                self._pending_predict = held

        try:
            output = request(accepted)
        except (PredictFailedError, PredictionGoneError):
            # Nothing is left to wait for.
            if held is not None:
                self._pending_predict = None
            raise
        if held is not None:
            self._pending_predict = None
        return output

    def _send_predict(
        self,
        X: Any,
        output_type: str,
        task_config: ClassifierConfig | RegressorConfig,
        chunks: list[np.ndarray] | None,
    ) -> list[PredictionResult]:
        """Predict `X` in one request, or in one request per chunk of its rows.

        Args:
            X: The test set, as the caller passed it.
            output_type: The output the prediction is asked for.
            task_config: The task config to send with each request.
            chunks: The positions of the rows of each request, or None for one
                request of all of `X`.

        Returns:
            One result per request, in the order of `chunks`.
        """
        thinking = _resolve_thinking_mode(self.thinking_mode, self.thinking_effort)
        if chunks is None:
            result = self._predict_holding(
                output_type,
                lambda on_accepted: InferenceClient.predict(
                    _clean_text_features(X),
                    fitted_train_set_id=self.model_id_,
                    task_config=task_config,
                    client_options=self.client_options,
                    api_mode=self.api_mode,
                    n_train_rows=self._n_train_rows,
                    thinking=thinking,
                    on_accepted=on_accepted,
                ),
            )
            return [result]
        return self._predict_holding(
            output_type,
            lambda on_accepted: InferenceClient.predict_chunks(
                # A generator, so that each chunk is sliced only when it is sent.
                (_clean_text_features(_take_rows(X, rows)) for rows in chunks),
                fitted_train_set_id=self.model_id_,
                task_config=task_config,
                client_options=self.client_options,
                api_mode=self.api_mode,
                n_train_rows=self._n_train_rows,
                thinking=thinking,
                on_accepted=on_accepted,
            ),
            # Several jobs, whose ids the client logs if the wait stops.
            hold=False,
        )

    def _drop_pending_predict(self, reason: str) -> None:
        """Forget the pending prediction, if there is one, logging its id."""
        pending = self._pending_predict
        if pending is None:
            return
        # The id is the only way back to a prediction the server runs and bills
        # regardless; Python shows only WARNING and above by default.
        logger.warning(
            f"Prediction {pending.fitted_test_set_id} is no longer pending on "
            f"this {type(self).__name__}: {reason}. The server bills it whether "
            "or not anyone waits for it; "
            f"{_resume_hint(pending.fitted_test_set_id)}"
        )
        self._pending_predict = None

    def _await_pending_predict(self) -> tuple[_PendingPredict, PredictionResult]:
        """Wait for the pending prediction.

        The prediction stays pending, so that a wait that stops can be resumed,
        unless the server reports that it failed or that it does not have it;
        the caller drops it once it has its output.

        Raises:
            RuntimeError: If no prediction is pending.
        """
        pending = self._pending_predict
        if pending is None:
            raise RuntimeError(
                f"This {type(self).__name__} has no prediction to wait for. "
                "Call submit_predict() first."
            )
        # A pickled model carries its pending prediction into a process that
        # may not have authorized the HTTP client yet.
        init()
        logger.debug(
            f"Waiting for prediction {pending.fitted_test_set_id} to complete."
        )
        try:
            result = InferenceClient.wait_for_predict(
                pending.fitted_test_set_id, client_options=self.client_options
            )
        except (PredictFailedError, PredictionGoneError):
            # Nothing is left to wait for: no drop warning, whose resume hint
            # would fail.
            self._pending_predict = None
            raise
        return pending, result

    def wait_for_cross_val_predict(self) -> np.ndarray:
        """Wait for the pending cross-validation, and return its predictions.

        The pending cross-validation is the one `submit_cross_val_predict()`
        started, or one `cross_val_predict()` stopped waiting for. Polls the
        server until it has completed. Until then it stays pending, so a wait
        that stops can be resumed by calling `wait_for_cross_val_predict()`
        again. `save_model()` does not save it; a pickled model keeps it.

        Returns:
            The out-of-fold predictions, as `cross_val_predict()` returns them
            for the method the cross-validation was started with.

        Raises:
            RuntimeError: If no cross-validation is pending, the pending one
                came from `cross_val_predict_splits()`, or polling for it fails.
            CrossValidateFailedError: If the server reports that the job
                failed, or does not have it. It is then no longer pending.
            TimeoutError: If the job has not completed within
                `TABPFN_CLIENT_ASYNC_POLL_TIMEOUT` seconds.
        """
        self._check_pending_kind(splits=False)
        return cast("np.ndarray", self._await_cross_val_predict())

    def wait_for_cross_val_predict_splits(self) -> list[np.ndarray]:
        """Wait for the cross-validation `cross_val_predict_splits()` stopped
        waiting for, and return its predictions.

        It stays pending until it has completed, as for
        `wait_for_cross_val_predict()`.

        Returns:
            One array per split, as `cross_val_predict_splits()` returns them.

        Raises:
            RuntimeError: If no cross-validation is pending, the pending one
                did not come from `cross_val_predict_splits()`, or polling for
                it fails.
            CrossValidateFailedError: If the server reports that the job
                failed, or does not have it. It is then no longer pending.
            TimeoutError: If the job has not completed within
                `TABPFN_CLIENT_ASYNC_POLL_TIMEOUT` seconds.
        """
        self._check_pending_kind(splits=True)
        return cast("list[np.ndarray]", self._await_cross_val_predict())

    def _check_pending_kind(self, *, splits: bool) -> None:
        """Raise if the pending cross-validation was started by the other method.

        Raises:
            RuntimeError: If it was.
        """
        pending = self._pending_cross_val_predict
        if pending is not None and (pending.split_rows is not None) != splits:
            wait = (
                "wait_for_cross_val_predict_splits()"
                if pending.split_rows is not None
                else "wait_for_cross_val_predict()"
            )
            raise RuntimeError(
                f"The pending cross-validation {pending.cv_job_id} is waited for "
                f"with {wait}."
            )

    def _await_cross_val_predict(
        self, first_poll_delay_secs: float = 0.0
    ) -> np.ndarray | list[np.ndarray]:
        """Wait for the pending cross-validation, as `wait_for_cross_val_predict()`.

        Polls first after `first_poll_delay_secs`.
        """
        pending = self._pending_cross_val_predict
        if pending is None:
            raise RuntimeError(
                f"This {type(self).__name__} has no cross-validation to wait for. "
                "Call submit_cross_val_predict() first."
            )
        # A pickled model can carry its pending job into a process that has
        # not authorized the HTTP client yet.
        init()
        try:
            result = InferenceClient.wait_for_cross_validate(
                pending.cv_job_id,
                client_options=self.client_options,
                first_poll_delay_secs=first_poll_delay_secs,
            )
        except CrossValidateFailedError:
            self._pending_cross_val_predict = None
            raise
        output = _pending_predictions(result, pending, self.client_options)
        self._pending_cross_val_predict = None
        return output

    def _prepare_cross_val_predict(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        cv: Any,
        groups: Any,
        *,
        classifier: bool,
    ) -> tuple[Any, list[int], TextHandling]:
        """Check the data and the splits as `fit()` checks a train set.

        Returns:
            `X` with its text cleaned, the fold id of each row, and the text
            handling to send.

        Raises:
            ValueError: If thinking mode is on, the data exceeds the model
                limits, the group columns are invalid for `X`, or the splits are
                not disjoint test sets that each train on every other row.
        """
        text_handling = validate_text_handling(self.text_handling)
        if _resolve_thinking_mode(self.thinking_mode, self.thinking_effort):
            raise ValueError("cross_val_predict() does not support thinking mode.")
        init()
        validate_train_set(X, y, model_path=self._get_tabpfn_config().model_path)
        if self.categorical_features_indices is not None:
            _validate_categorical_indices(self.categorical_features_indices, X.shape[1])
        validate_group_columns(
            X,
            enabled=False,
            group_col=self.group_col,
            time_col=self.time_col,
            group_time_col=self.group_time_col,
        )
        fold_ids = _cv_fold_ids(cv, X, y, groups, classifier=classifier)
        return _clean_text_features(X), fold_ids, text_handling

    def _send_cross_val_predict(
        self,
        X_clean: Any,
        y: pd.Series | np.ndarray,
        *,
        fold_ids: list[int],
        row_weights: pd.DataFrame | None,
        text_handling: TextHandling,
        task_config: ClassifierConfig | RegressorConfig,
        method: str,
        classes: np.ndarray | None,
        submit: bool,
    ) -> np.ndarray | None:
        """Start the cross-validation and, unless `submit`, wait for it.

        The model's fit and its pending prediction are left alone. Holds the
        job while waiting for it, as `predict()` holds a prediction.

        Returns:
            The out-of-fold predictions, or None with `submit`.
        """
        client_options = self._cross_val_client_options()
        result = InferenceClient.cross_validate(
            X_clean,
            y,
            fold_ids=[fold_ids],
            row_weights=row_weights,
            task_config=task_config,
            tabpfn_systems=_build_tabpfn_systems(self.paper_version, False),
            text_handling=text_handling,
            api_mode=ApiMode.ASYNC if submit else ApiMode(self.api_mode),
            client_options=client_options,
            wait=False,
        )
        pending = _PendingCrossValPredict(
            cv_job_id=result.cv_job_id,
            n_rows=len(fold_ids),
            method=method,
            classes=classes,
        )
        self._drop_pending_cross_val_predict()
        self._pending_cross_val_predict = pending
        if submit:
            return None
        if result.status == "completed":
            output = _cross_val_predictions(result, pending, self.client_options)
            self._pending_cross_val_predict = None
            return output
        return cast(
            "np.ndarray", self._await_cross_val_predict(result.retry_in_secs or 0.0)
        )

    def _cross_val_client_options(self) -> ClientOptions:
        """The model's client options for a cross-validation.

        It gets a trace of its own, unless the caller set one before any fit.
        """
        client_options = ClientOptions(
            timeout=self.client_options.timeout,
            headers=dict(self.client_options.headers),
        )
        if self._fit_count > 0 or "sentry-trace" not in client_options.headers:
            client_options.headers["sentry-trace"] = uuid4().hex
        return client_options

    def _cross_val_predict_splits(
        self,
        splits: Any,
        categorical_features_indices: list[list[int] | None] | None,
        *,
        sample_weight: list[npt.ArrayLike | None] | None,
        label_reliability: list[npt.ArrayLike | None] | None,
        make_task_config: Callable[[], ClassifierConfig | RegressorConfig],
        method: str,
        validate_targets: Callable[[np.ndarray], np.ndarray | None],
    ) -> list[np.ndarray]:
        """Cross-validate on caller-built splits, as `cross_val_predict_splits()`.

        Raises:
            ValueError: If thinking mode is on, there are no splits, a split's
                data or weights are invalid, or its test rows have other
                columns than its training rows.
        """
        text_handling = validate_text_handling(self.text_handling)
        if _resolve_thinking_mode(self.thinking_mode, self.thinking_effort):
            raise ValueError(
                "cross_val_predict_splits() does not support thinking mode."
            )
        listed = {
            "categorical_features_indices": categorical_features_indices,
            "sample_weight": sample_weight,
            "label_reliability": label_reliability,
        }
        listed = {k: None if v is None else list(v) for k, v in listed.items()}
        given: Iterable[Any] = splits
        if isinstance(splits, Sized):
            if not len(splits):
                raise ValueError("There are no splits to cross-validate.")
            for name, values in listed.items():
                _per_split(name, values, len(splits))
        init()
        model_path = self._get_tabpfn_config().model_path
        split_rows: list[int] = []
        split_categoricals: list[list[int] | None] = []
        targets: list[np.ndarray | None] = []
        found: dict[str, Any] = {}

        def uploads() -> Iterator[tuple[Any, np.ndarray, int, pd.DataFrame | None]]:
            """Each split as uploaded, built only when the upload takes it.

            Once every split is taken, it checks what spans them: the number of
            splits, and a classifier's classes.
            """
            # Not `enumerate()`, whose result tuple would keep the last split
            # alive while the next one is built.
            index = -1
            for split in given:
                index += 1
                X_train, y_train, X_test, own = _unpack_split(index, split)
                del split
                value = {
                    name: _split_value(name, listed[name], index, own)
                    for name in _SPLIT_ARGUMENTS
                }
                try:
                    row_weights = row_weights_frame(
                        value["sample_weight"],
                        value["label_reliability"],
                        len(X_train),
                    )
                except ValueError as e:
                    raise ValueError(f"Split {index}: {e}") from e
                validate_group_columns(
                    X_train,
                    enabled=False,
                    group_col=self.group_col,
                    time_col=self.time_col,
                    group_time_col=self.group_time_col,
                )
                # A classifier's classes span every split's targets; only each
                # split's classes are kept.
                targets.append(validate_targets(column_or_1d(y_train)))
                X, y, num_val_rows = _split_upload(index, X_train, y_train, X_test)
                del X_train, y_train, X_test, own
                # The server takes the training and test rows as one train set.
                validate_train_set(X, y, model_path=model_path)
                indices = value["categorical_features_indices"]
                if indices is not None:
                    try:
                        _validate_categorical_indices(indices, X.shape[1])
                    except ValueError as e:
                        raise ValueError(f"Split {index}: {e}") from e
                split_rows.append(num_val_rows)
                split_categoricals.append(indices)
                yield X, y, num_val_rows, row_weights
                del X, y, row_weights
            if not split_rows:
                raise ValueError("There are no splits to cross-validate.")
            for name, values in listed.items():
                _per_split(name, values, len(split_rows))
            classes = [t for t in targets if t is not None]
            found["classes"] = (
                validate_targets(np.concatenate(classes)) if classes else None
            )

        client_options = self._cross_val_client_options()
        result = InferenceClient.cross_validate_splits(
            uploads(),
            task_config=make_task_config(),
            tabpfn_systems=_build_tabpfn_systems(self.paper_version, False),
            # Filled as the splits are taken; the client reads it after the last.
            categorical_features_indices=split_categoricals,
            text_handling=text_handling,
            api_mode=ApiMode(self.api_mode),
            client_options=client_options,
            wait=False,
        )
        pending = _PendingCrossValPredict(
            cv_job_id=result.cv_job_id,
            n_rows=sum(split_rows),
            method=method,
            classes=found["classes"],
            split_rows=tuple(split_rows),
        )
        self._drop_pending_cross_val_predict()
        self._pending_cross_val_predict = pending
        if result.status == "completed":
            output = _pending_predictions(result, pending, self.client_options)
            self._pending_cross_val_predict = None
        else:
            output = self._await_cross_val_predict(result.retry_in_secs or 0.0)
        return cast("list[np.ndarray]", output)

    def _drop_pending_cross_val_predict(self) -> None:
        """Forget the pending cross-validation, if there is one, logging its id."""
        pending = self._pending_cross_val_predict
        if pending is None:
            return
        logger.warning(
            f"Cross-validation job {pending.cv_job_id} is no longer pending on "
            f"this {type(self).__name__}: a new one replaced it. To get its "
            f"result anyway, {_cross_validate_resume_hint(pending.cv_job_id)}"
        )
        self._pending_cross_val_predict = None

    def _get_tabpfn_config(self) -> TabPFNConfig:
        """Build the model config from the constructor parameters."""
        raise NotImplementedError  # Each estimator builds its own.


class TabPFNClassifier(
    ClassifierMixin, _AsyncMixin, TabPFNModelSelection, _ServerTimingsMixin
):
    """Hosted TabPFN classifier with a scikit-learn-compatible interface.

    Usage guidance:
        - TabPFN-3 and later versions support up to 1,000,000 rows, subject to
          feature count and model/API limits.
        - For large datasets, use per-estimator subsampling,
          e.g. ``inference_config={"SUBSAMPLE_SAMPLES": 100_000}``.
        - Pass raw pandas DataFrames to ``fit`` and ``predict``. Categorical
          strings/categories, raw text, and missing feature values are handled
          automatically; no manual integer/one-hot encoding, imputation, scaling,
          or outlier removal is needed.
    """

    _AVAILABLE_MODELS = [
        # Downstream packages (e.g. tabpfn-time-series) read this list in order
        # to parse model names by substring, so "v2.5_default-2" must precede "v2.5_default".
        "v2.5_default-2",
        *_DEFAULT_MODEL_NAMES,
        "v2.5_large-features-L",
        "v2.5_large-features-XL",
        "v2.5_large-samples",
        "v2.5_real-large-features",
        "v2.5_real-large-samples-and-features",
        "v2.5_real",
        "v2.5_variant",
        "auto",
        # Deprecated alias for "auto"; kept for backward compat with users and
        # downstream packages (e.g. tabpfn-time-series) that read this list.
        "default",
        "gn2p4bpt",
        "llderlii",
        "od3j1g5m",
        "vutqq28w",
        "znskzxi4",
    ]

    def __init__(
        self,
        # start: tabpfn_config
        model_path: str | None = None,
        n_estimators: int | None = None,
        softmax_temperature: float | None = None,
        balance_probabilities: bool = False,
        average_before_softmax: bool | Literal["auto"] | None = None,
        ignore_pretraining_limits: bool = False,
        inference_precision: Literal["autocast", "auto"] | None = None,
        random_state: int | None = 0,
        inference_config: dict[str, Any] | None = None,
        presets: ClassifierPresetLiteral | list[ClassifierPresetLiteral] | None = None,
        categorical_features_indices: list[int] | None = None,
        fit_mode: FitModeLiteral | None = None,
        # end: tabpfn_config
        paper_version: bool = False,
        thinking_mode: bool = False,
        thinking_effort: ThinkingEffort | None = None,
        thinking_timeout_s: float | None = None,
        thinking_metric: str | None = None,
        group_col: str | list[str] | None = None,
        time_col: str | None = None,
        group_time_col: str | None = None,
        api_mode: ApiMode = ApiMode.AUTO,
        client_options: ClientOptions | None = None,
        text_handling: TextHandling = "advanced",
    ):
        """Construct a TabPFN classifier.

        This constructs a classifier using the latest model and settings. If you would
        like to use a previous model version, use `create_default_for_version()`
        instead. You can also use `model_path` to specify a particular model.

        Args:
            model_path:
                The name of the model to use. "auto" (or None) lets the server pick
                the latest default model; "default" is accepted as a backward-compatible
                alias. Use `create_default_for_version()` to pin to a specific major
                version, and `list_available_models()` for the accepted names.

            n_estimators:
                The number of estimators in the TabPFN ensemble. We aggregate the
                predictions of `n_estimators`-many forward passes of TabPFN. Each
                forward pass has (slightly) different input data. Think of this as an
                ensemble of `n_estimators`-many "prompts" of the input data. The
                server accepts at most 8. If None, it applies the model's default:

                - v3.5 (`"v3.5_default"`, the default model): 8.
                - v3.5-fast (`"v3.5-fast_default"`): 4.
                - v3 (`"v3_default"`): 8, raised on wide datasets until every
                  feature is seen by at least one estimator, up to 32.

                These are server defaults and may change with server releases.

            softmax_temperature:
                The temperature for the softmax function. This is used to control the
                confidence of the model's predictions. Lower values make the model's
                predictions more confident. This is only applied when predicting during
                a post-processing step. Set `softmax_temperature=1.0` for no effect. If
                None, the server default is used.

            balance_probabilities:
                Whether to balance the probabilities based on the class distribution
                in the training data. This can help to improve predictive performance
                when the classes are highly imbalanced. This is only applied when
                predicting during a post-processing step.

            average_before_softmax:
                Only used if `n_estimators > 1`. Whether to average the predictions of
                the estimators before applying the softmax function. This can help to
                improve predictive performance when there are many classes or when
                calibrating the model's confidence. This is only applied when predicting
                during a post-processing step. `"auto"` or None take the setting of
                the checkpoint. True or False cannot be combined with
                `AVERAGE_BEFORE_SOFTMAX` in `inference_config`.

            ignore_pretraining_limits:
                Whether to ignore the pre-training limits of the model. The TabPFN
                models have been pre-trained on a specific range of input data. If the
                input data is outside of this range, the model may not perform well. You
                may ignore our limits to use the model on data outside the pre-training
                range.

            inference_precision:
                The precision to use for inference. This can dramatically affect the
                speed and reproducibility of the inference. `"autocast"` enables
                mixed-precision autocast; `"auto"` decides based on the device. If None,
                the server default is used.

            random_state:
                Controls the randomness of the model. Pass a non-negative int for reproducible
                results; pass `None` to use a fresh random seed each run.

            inference_config:
                For advanced users, additional advanced arguments that adjust the
                behavior of the model interface. See `InferenceConfig` in the tabpfn
                package for details and options. For the client, the inference_config
                and the preprocess transforms need to be dictionaries.

            presets:
                Names of bundles of `inference_config` values. `"grouped"` pools the
                predictions of a group and needs `group_col`; predict all rows of a
                group in one call. The keys of `inference_config` win over every
                preset. If None, the model uses the settings of its checkpoint.

            categorical_features_indices:
                The indices of the columns that should be treated as categorical.
                If None, the model infers which columns are categorical.

            fit_mode:
                Controls what the server persists at fit time. None defers to the
                server default, which is "fit_preprocessors".

                - If `"fit_preprocessors"`, only the preprocessing state is fitted, so
                  every predict re-runs the forward pass from the uploaded train set.
                - If `"fit_with_cache"`, a server-side KV cache is additionally built
                  and persisted, keyed by the resulting fitted-train-set id. Later
                  predicts against that id (stored on the estimator as `model_id_`, and
                  persisted across runs by `save_model()`) are served from the cache
                  instead of re-fitting.

            paper_version:
                If True, will use the model described in the paper, instead of the
                newest version available on the API, which e.g. handles text features
                better. Cannot be combined with thinking mode.

            thinking_mode:
                If True, spend extra fit-time compute for higher precision.
                Equivalent to passing `thinking_effort="medium"`; setting any
                `thinking_effort` value also enables thinking, so this flag is
                optional when you've set the level explicitly.

            thinking_effort:
                Effort level for thinking mode, from least to most compute:
                "micro", "mini", "low", "medium", "high", "xhigh", "max". When
                set, thinking is enabled (you don't also need
                `thinking_mode=True`). When None and `thinking_mode=True`,
                defaults to "medium". Levels other than "medium" and "high" are
                not available to every account; the server rejects a level your
                account cannot use.

            thinking_timeout_s:
                Time limit for the fit, in seconds. Only consulted when thinking
                is enabled. Each effort level has a maximum; the server rejects
                a longer value.

            thinking_metric:
                Optimization metric for the fit. Only consulted when thinking
                is enabled.

                Binary classification:
                    "accuracy", "balanced_accuracy", "mcc", "log_loss",
                    "pac", "quadratic_kappa", "roc_auc", "average_precision",
                    "precision", "precision_macro", "precision_micro",
                    "precision_weighted", "recall", "recall_macro",
                    "recall_micro", "recall_weighted", "f1", "f1_macro",
                    "f1_micro", "f1_weighted".

                Multiclass classification:
                    "accuracy", "balanced_accuracy", "mcc", "log_loss",
                    "pac", "quadratic_kappa", "precision_macro",
                    "precision_micro", "precision_weighted", "recall_macro",
                    "recall_micro", "recall_weighted", "f1_macro",
                    "f1_micro", "f1_weighted", "roc_auc_ovo",
                    "roc_auc_ovo_macro", "roc_auc_ovr", "roc_auc_ovr_macro",
                    "roc_auc_ovr_micro", "roc_auc_ovr_weighted".

                Aliases "acc", "nll", "pac_score" are also accepted.

            group_col:
                New since 0.6.0. Column(s) of `X` that identify groups of related
                rows, e.g. a patient or a session id. The model replaces them with
                one categorical feature that holds the group. In thinking mode, the
                rows of one group are also never split between training and
                validation, and the fit may use the other rows of a group to predict
                a row of it. `X` passed to `fit` and `predict` must be a pandas
                DataFrame that holds the column(s).

            time_col:
                New since 0.6.0. Column of `X` that holds time, as datetimes or
                numbers. During the fit, validation uses contiguous blocks of time.
                Cannot be combined with `group_col`. Requires thinking mode, and
                `X` must be a pandas DataFrame that holds the column.

            group_time_col:
                New since 0.6.0. Column of `X` that orders the rows within a group.
                Requires `group_col` and thinking mode, and `X` must be a pandas
                DataFrame that holds the column.

            api_mode:
                How the client calls the API.

                - `SYNC`: for small workloads, where latency matters. The client
                  waits on one open request.
                - `ASYNC`: for larger workloads. The server runs the work as a
                  background job, and the client polls it until it is done.
                - `AUTO`: `ASYNC` for large workloads, `SYNC` otherwise. A fit
                  runs as a job for a large training set. A prediction runs as
                  a job once the fit's training rows or the rows to predict
                  reach the thresholds the server sets; a model fitted with
                  `fit_mode="fit_with_cache"` predicts with one request.

                In every mode `fit()` and `predict()` return once the work is
                done. A thinking-mode fit always runs as a background job, as do
                `submit_fit()` and `submit_predict()`, whatever this setting is.
                In every mode, `fit()` waits for a thinking-mode fit for at most
                `TABPFN_CLIENT_ASYNC_POLL_TIMEOUT` seconds: by default the
                server's 2 hours, which outlasts the server's own deadline for
                a fit. Against a server that does not run predictions as
                background jobs, `predict()` sends one request in every mode.

            client_options:
                Client specific options (e.g. timeout, headers).

            text_handling:
                Text-processing preset. Both choices support text. Advanced preserves
                the default processing; simple is an alternative whose accuracy depends
                on the dataset. Applies when preprocessing is enabled.
        """
        self.model_path = model_path
        self.categorical_features_indices = categorical_features_indices
        self.n_estimators = n_estimators
        self.softmax_temperature = softmax_temperature
        self.balance_probabilities = balance_probabilities
        self.average_before_softmax = average_before_softmax
        self.ignore_pretraining_limits = ignore_pretraining_limits
        self.inference_precision = inference_precision
        self.random_state = random_state
        self.inference_config = inference_config
        self.presets = presets
        self.fit_mode = fit_mode
        self.text_handling = text_handling
        self.paper_version = paper_version
        self.thinking_mode = thinking_mode
        self.thinking_effort = thinking_effort
        self.thinking_timeout_s = thinking_timeout_s
        self.thinking_metric = thinking_metric
        self.group_col = group_col
        self.time_col = time_col
        self.group_time_col = group_time_col
        self.api_mode = api_mode
        self.client_options = client_options or ClientOptions()

        self._last_trace_id = None
        self._last_meta = {}
        self._last_timings = None
        self._fit_count = 0

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        sample_weight: npt.ArrayLike | None = None,
        label_reliability: npt.ArrayLike | None = None,
        *,
        description: str | None = None,
    ):
        """Fit the model.

        Uploads the training data to the server, which fits the model on it,
        and returns once the fit has completed. Every call starts a new fit,
        also on a model with a pending fit. To start a fit without waiting for
        it, use `submit_fit()`.

        The model takes the new fit as soon as the server has accepted it. A
        fit that `fit()` polls for, as an ASYNC or thinking-mode one, is then
        pending until the poll sees it complete: if the poll stops, for a
        timeout or an interrupt, the model stays pending on the new fit, and
        `wait_for_fit()` resumes the wait.

        Args:
            X: The input data.
            y: The target variable.
            sample_weight: Experimental. One non-negative weight per training
                row, roughly how many rows it stands for. Only relative values
                matter. Not every model takes weights; the server rejects them
                for one that does not, for thinking mode and for
                `fit_mode="fit_with_cache"`.
            label_reliability: Experimental. One value in [0, 1] per training
                row: how much to trust its label, from 1 (known to be right) to
                0 (carries no information).
            description: Description of the dataset and task for the server.

        Returns:
            self

        Raises:
            ValueError: If the data or the estimator's parameters are invalid,
                or the data exceeds the model limits.
            FitFailedError: If the server reports that the fit failed while
                `fit()` polled for it. The model is then unfitted.
            FittedModelNotFoundError: If the server no longer has the fit
                while `fit()` polls for it. The model is then unfitted.
            TimeoutError: If a fit that `fit()` polls for has not completed
                within `TABPFN_CLIENT_ASYNC_POLL_TIMEOUT` seconds. The model is
                then pending on the new fit.
        """
        return self._fit(
            X,
            y,
            description,
            submit=False,
            sample_weight=sample_weight,
            label_reliability=label_reliability,
        )

    def _fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        description: str | None,
        *,
        submit: bool,
        sample_weight: npt.ArrayLike | None,
        label_reliability: npt.ArrayLike | None,
    ) -> Self:
        """Fit as `fit()` does or, with `submit`, as `submit_fit()` does."""
        text_handling = validate_text_handling(self.text_handling)
        # assert init() is called
        init()
        tabpfn_config = self._get_tabpfn_config()

        # NOTE: Always resolve, do not re-assign to self.thinking_mode, user could change effort.
        thinking_mode = _resolve_thinking_mode(self.thinking_mode, self.thinking_effort)
        _validate_fit_mode(self.fit_mode, thinking=thinking_mode)
        validate_train_set(
            X, y, model_path=tabpfn_config.model_path, thinking=thinking_mode
        )
        if self.categorical_features_indices is not None:
            _validate_categorical_indices(self.categorical_features_indices, X.shape[1])
        row_weights = row_weights_frame(sample_weight, label_reliability, X.shape[0])
        X_clean = _clean_text_features(X)
        classes = self._validate_targets_and_classes(y)

        # Only thinking needs 2 classes; a standard fit accepts one, like the local
        # package. Checked here so the caller doesn't wait for the upload to find out.
        if thinking_mode and len(classes) < 2:
            raise ValueError(
                "y contains only one class; thinking mode needs at least 2 classes."
            )
        task_config = _build_fit_task_config(tabpfn_config)
        tabpfn_systems = _build_tabpfn_systems(self.paper_version, thinking_mode)
        thinking_config = _build_thinking_config(
            X,
            enabled=thinking_mode,
            model_path=tabpfn_config.model_path,
            effort=self.thinking_effort,
            timeout_secs=self.thinking_timeout_s,
            metric=self.thinking_metric,
            group_col=self.group_col,
            time_col=self.time_col,
            group_time_col=self.group_time_col,
        )

        if Config.use_server:
            # NOTE(@trace_id)
            # Create a new sentry trace at every fit, provided that:
            # - The user has not explicitly set a sentry-trace header.
            # - In any case if we have already called .fit() on this instance.
            if self._fit_count > 0 or "sentry-trace" not in self.client_options.headers:
                self.client_options.headers["sentry-trace"] = uuid4().hex

            self._last_trace_id = self.client_options.headers["sentry-trace"]

            fit_result = InferenceClient.fit_with_result(
                X_clean,
                y,
                task_config=task_config,
                tabpfn_systems=tabpfn_systems,
                text_handling=text_handling,
                thinking_config=thinking_config,
                api_mode=_fit_api_mode(
                    self.api_mode, submit=submit, thinking=thinking_mode
                ),
                client_options=self.client_options,
                description=description,
                # Waited for below, once the model holds the new fit.
                wait=False,
                row_weights=row_weights,
            )
            self._set_fit(fit_result, n_train_rows=X.shape[0])
            # Set only after the server has accepted the fit, so a failed refit
            # can't pair new classes with the old model_id_.
            self.classes_ = classes
            self._fit_count += 1
        else:
            raise NotImplementedError(
                "Only server mode is supported at the moment for init(use_server=False)"
            )
        if not submit and self._fit_pending:
            self.wait_for_fit()
        return self

    def predict(self, X):
        """Predict the class labels for the provided input samples.

        Once the server has accepted the prediction, it replaces the model's
        pending prediction, as `submit_predict()` does. While `predict()` waits
        for a prediction the server runs as a background job, the model holds
        it: if the wait stops, for a timeout or an interrupt, the prediction
        stays pending, for `wait_for_predict()` to resume and `save_model()` to
        save.

        A test set larger than one request accepts, under the server's row,
        cell and training x test row-pair limits, is split over several
        requests and put back together in row order. Those that run as
        background jobs overlap, up to 4 at once, and are not held: if the wait
        for them stops, the client logs the ids of the predictions still
        running. With `group_col`, the rows of a group stay in one request.

        Args:
            X: The input data for prediction.

        Returns:
            The predicted class labels as a NumPy array.

        Raises:
            NotFittedError: If the model has no fit, or its fit is pending:
                call `wait_for_fit()` first.
            ValueError: If `X` exceeds the model's column limit, the group
                columns are invalid, or a single row or group of `X` is more
                than one request accepts.
            PredictFailedError: If the server reports that the prediction
                failed, in answer to the prediction request or to a poll for it.
                Another failed request raises RuntimeError, which
                `PredictFailedError` subclasses.
            RefitRequiredError: If the fitted model can no longer predict:
                call `fit()` again.
            TimeoutError: If a prediction the server runs as a background job
                has not completed within `TABPFN_CLIENT_ASYNC_POLL_TIMEOUT`
                seconds. The model then holds it: call `wait_for_predict()`.
        """
        return self._predict(X, output_type="preds")

    def predict_proba(self, X):
        """Predict the probabilities of the classes for the provided input samples.

        Once the server has accepted the prediction, it replaces the model's
        pending prediction, as `submit_predict()` does. While `predict()` waits
        for a prediction the server runs as a background job, the model holds
        it: if the wait stops, for a timeout or an interrupt, the prediction
        stays pending, for `wait_for_predict()` to resume and `save_model()` to
        save.

        A test set larger than one request accepts, under the server's row,
        cell and training x test row-pair limits, is split over several
        requests and put back together in row order. Those that run as
        background jobs overlap, up to 4 at once, and are not held: if the wait
        for them stops, the client logs the ids of the predictions still
        running. With `group_col`, the rows of a group stay in one request.

        Args:
            X: The input data for prediction.

        Returns:
            The predicted probabilities of the classes as a NumPy array.
            Shape (n_samples, n_classes).

        Raises:
            NotFittedError: If the model has no fit, or its fit is pending:
                call `wait_for_fit()` first.
            ValueError: If `X` exceeds the model's column limit, the group
                columns are invalid, or a single row or group of `X` is more
                than one request accepts.
            PredictFailedError: If the server reports that the prediction
                failed, in answer to the prediction request or to a poll for it.
                Another failed request raises RuntimeError, which
                `PredictFailedError` subclasses.
            RefitRequiredError: If the fitted model can no longer predict:
                call `fit()` again.
            TimeoutError: If a prediction the server runs as a background job
                has not completed within `TABPFN_CLIENT_ASYNC_POLL_TIMEOUT`
                seconds. The model then holds it: call `wait_for_predict()`.
        """
        return self._predict(X, output_type="probas")

    def submit_predict(
        self,
        X: pd.DataFrame | np.ndarray,
        output_type: ClassifierOutputLiteral = "preds",
    ) -> Self:
        """Start predicting on the server, without waiting for the predictions.

        Checks and uploads `X` as `predict()` does, but returns as soon as the
        server has accepted the prediction, which it then runs as a background
        job, whatever `api_mode` is. `wait_for_predict()` waits for it and
        returns the predictions. The model holds one pending prediction: a new
        `submit_predict()` or `predict()` replaces it once the server has
        accepted the new prediction, and a new fit drops it. `save_model()`
        saves it, and a pickled or copied model keeps it; `clone()` does not.

        Args:
            X: The input data for prediction.
            output_type: `"preds"` for the class labels `predict()` returns,
                `"probas"` for the probabilities `predict_proba()` returns.

        Returns:
            self

        Raises:
            NotFittedError: If the model has no fit, or its fit is pending:
                call `wait_for_fit()` first.
            ValueError: If `output_type` is not `"preds"` or `"probas"`, `X`
                exceeds the model limits or is more than one request accepts,
                or the group columns are invalid.
            RuntimeError: If the server does not run predictions as background
                jobs.
            PredictFailedError: If the server reports that the prediction
                failed at once, for example because it could not queue it.
        """
        # IMPORTANT: self._get_predict_params() should be called first to make sure
        # we capture the original user-provided values.
        predict_params = self._get_predict_params(locals())
        task_config, _ = self._prepare_predict(
            X, output_type, predict_params, split=False
        )
        fitted_test_set_id = InferenceClient.submit_predict(
            _clean_text_features(X),
            fitted_train_set_id=self.model_id_,
            task_config=task_config,
            client_options=self.client_options,
        )
        self._set_pending_predict(_PendingPredict(fitted_test_set_id, output_type))
        return self

    def wait_for_predict(self) -> np.ndarray:
        """Wait for the pending prediction, and return it.

        The pending prediction is the one `submit_predict()` started, or one
        `predict()` stopped waiting for. Polls the server until the prediction
        has completed. Until then the prediction is pending, so a wait that
        stops can be resumed by calling `wait_for_predict()` again.

        Returns:
            The predictions, as `predict()` returns them for `"preds"` and
            `predict_proba()` for `"probas"`.

        Raises:
            RuntimeError: If no prediction is pending, polling for it fails,
                or the server no longer has it. In the last case, it is then
                no longer pending.
            PredictFailedError: If the server reports that the prediction
                failed. It is then no longer pending.
            RefitRequiredError: If the fitted model can no longer predict:
                call `fit()` again. The prediction is then no longer pending.
            TimeoutError: If the prediction has not completed within
                `TABPFN_CLIENT_ASYNC_POLL_TIMEOUT` seconds.
        """
        pending, result = self._await_pending_predict()
        output = self._finish_predict([result], pending.output_type, None)
        self._pending_predict = None
        return output

    def cross_val_predict(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        cv: Any = 5,
        *,
        groups: Any = None,
        sample_weight: npt.ArrayLike | None = None,
        label_reliability: npt.ArrayLike | None = None,
        method: ClassifierCrossValMethodLiteral = "predict",
    ) -> np.ndarray:
        """Cross-validate on the server, and return the out-of-fold predictions.

        Like `sklearn.model_selection.cross_val_predict`: each row is predicted
        by a model fitted on the rows outside its test fold. The server fits and
        predicts every fold in one job. This does not fit the model: its fit and
        its pending prediction are left alone. `api_mode` applies as for
        `fit()`; a job the client polls for is held while it waits, so a wait
        that stops can be resumed with `wait_for_cross_val_predict()`.

        Args:
            X: The input data.
            y: The target variable.
            cv: The splits. An int is the number of folds of a
                `StratifiedKFold`, as `sklearn.model_selection.check_cv` makes
                it; also an sklearn splitter, or an iterable of (train, test)
                index pairs. The test sets must be disjoint, and each fold must
                train on every row outside its test set. Rows in no test set
                train every fold and come back as NaN.
            groups: Group labels for the rows, for a splitter that takes them,
                such as `GroupKFold`.
            sample_weight: Experimental. One weight per row, as for `fit()`.
                Each fold fits with the weights of its training rows.
            label_reliability: Experimental. One value in [0, 1] per row, as
                for `fit()`.
            method: `"predict"` for class labels, `"predict_proba"` for the
                probabilities of the classes in sorted order.

        Returns:
            An array of shape (n_samples,) for `"predict"`, or (n_samples,
            n_classes) for `"predict_proba"`. A label array with rows in no
            test set is float, or object for non-numeric labels.

        Raises:
            ValueError: If `method` is unknown, thinking mode is on, the data
                exceeds the model limits, or the splits are invalid.
            CrossValidateFailedError: If the server reports that the job
                failed.
            RuntimeError: If the server rejects the request.
            TimeoutError: If a job the client polls for has not completed
                within `TABPFN_CLIENT_ASYNC_POLL_TIMEOUT` seconds. The model
                then holds it: call `wait_for_cross_val_predict()`.
        """
        output = self._cross_val_predict(
            X,
            y,
            cv,
            groups,
            method,
            submit=False,
            sample_weight=sample_weight,
            label_reliability=label_reliability,
        )
        return cast("np.ndarray", output)

    def submit_cross_val_predict(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        cv: Any = 5,
        *,
        groups: Any = None,
        sample_weight: npt.ArrayLike | None = None,
        label_reliability: npt.ArrayLike | None = None,
        method: ClassifierCrossValMethodLiteral = "predict",
    ) -> Self:
        """Start a cross-validation on the server, without waiting for it.

        Checks and uploads the data as `cross_val_predict()` does, but returns
        as soon as the server has accepted the job, which it runs in the
        background whatever `api_mode` is. `wait_for_cross_val_predict()`
        waits for it and returns the predictions. The model holds one pending
        cross-validation, which a new one replaces.

        Args:
            X: The input data.
            y: The target variable.
            cv: The splits, as for `cross_val_predict()`.
            groups: Group labels for the rows, as for `cross_val_predict()`.
            sample_weight: One weight per row, as for `cross_val_predict()`.
            label_reliability: One value per row, as for `cross_val_predict()`.
            method: `"predict"` or `"predict_proba"`, as for
                `cross_val_predict()`.

        Returns:
            self

        Raises:
            ValueError: If `method` is unknown, thinking mode is on, the data
                exceeds the model limits, or the splits are invalid.
            RuntimeError: If the server rejects the request.
        """
        self._cross_val_predict(
            X,
            y,
            cv,
            groups,
            method,
            submit=True,
            sample_weight=sample_weight,
            label_reliability=label_reliability,
        )
        return self

    def cross_val_predict_splits(
        self,
        splits: Any,
        *,
        method: ClassifierCrossValMethodLiteral = "predict",
        categorical_features_indices: list[list[int] | None] | None = None,
        sample_weight: list[npt.ArrayLike | None] | None = None,
        label_reliability: list[npt.ArrayLike | None] | None = None,
    ) -> list[np.ndarray]:
        """Fit and predict splits you built yourself, in one job on the server.

        Unlike `cross_val_predict()`, each split brings its own rows, so its
        features can come from steps fitted on that split's training rows
        only, such as the preprocessing in a pipeline. Every split is uploaded
        on its own, as it is taken from `splits`: given a generator, only the
        splits still uploading are held at once (see
        `TABPFN_CLIENT_SPLIT_UPLOAD_BUFFER_BYTES`), so a large table's splits
        need not all fit in memory. This does not fit the model. `api_mode`
        applies as for `fit()`, by the total size of the splits.

        Args:
            splits: An iterable of `(X_train, y_train, X_test)`, or of
                `(X_train, y_train, X_test, arguments)`, where `arguments`
                maps any of `"categorical_features_indices"`,
                `"sample_weight"` and `"label_reliability"` to the split's own
                value, as the arguments below take it per split. A split built
                as it is taken can so bring what its building found. `X_test` has the columns of `X_train`, or as many
                when it is an array; the splits may differ in columns. The
                training and test rows are uploaded together, so the model
                limits apply to both.
            method: `"predict"` for class labels, `"predict_proba"` for the
                probabilities of the classes in sorted order.
            categorical_features_indices: Per split, the categorical columns
                of its features; None, or None for a split, keeps the model's
                `categorical_features_indices`, unless the split brings its own.
            sample_weight: Experimental. Per split, one weight per row of its
                `X_train`, as for `fit()`; None, or None for a split, fits it
                unweighted, unless the split brings its own.
            label_reliability: Experimental. Per split, one value in [0, 1]
                per row of its `X_train`, as for `fit()`; None, or None for a
                split, trusts every label, unless the split brings its own.

        Returns:
            One array per split, for its `X_test` rows in order: shape
            (n_test,) for `"predict"`, or (n_test, n_classes) for
            `"predict_proba"`. The classes are those of every split's
            `y_train`; a split whose training rows lack a class predicts it
            with probability 0.

        Raises:
            ValueError: If `method` is unknown, thinking mode is on, there are
                no splits, a split's training and test rows together exceed
                the model limits, a split's `X_test` has other columns, or
                columns of another kind, than its `X_train`, a per-split
                argument is not one entry per split, a split's weights are
                invalid as `fit()` checks them, or a split brings a per-split
                argument that is also given here for it. A split found invalid
                is not uploaded, but earlier ones may have been; no job is
                submitted.
            CrossValidateFailedError: If the server reports that the job
                failed.
            RuntimeError: If the server rejects the request.
            TimeoutError: If the job has not completed within
                `TABPFN_CLIENT_ASYNC_POLL_TIMEOUT` seconds. The model then
                holds it: call `wait_for_cross_val_predict_splits()`.
        """
        _validate_choice("method", method, ClassifierCrossValMethodLiteral)
        return self._cross_val_predict_splits(
            splits,
            categorical_features_indices,
            sample_weight=sample_weight,
            label_reliability=label_reliability,
            make_task_config=lambda: ClassifierConfig(
                tabpfn_config=self._get_tabpfn_config(),
                predict_params=ClassifierPredictParams(
                    output_type=ClassifierOutputType.PROBAS
                ),
            ),
            method=method,
            validate_targets=self._validate_targets_and_classes,
        )

    def _cross_val_predict(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        cv: Any,
        groups: Any,
        method: str,
        *,
        submit: bool,
        sample_weight: npt.ArrayLike | None,
        label_reliability: npt.ArrayLike | None,
    ) -> np.ndarray | None:
        """Cross-validate as `cross_val_predict()` or, with `submit`, as
        `submit_cross_val_predict()` does.
        """
        _validate_choice("method", method, ClassifierCrossValMethodLiteral)
        X_clean, fold_ids, text_handling = self._prepare_cross_val_predict(
            X, y, cv, groups, classifier=True
        )
        row_weights = row_weights_frame(sample_weight, label_reliability, len(fold_ids))
        classes = self._validate_targets_and_classes(y)
        task_config = ClassifierConfig(
            tabpfn_config=self._get_tabpfn_config(),
            predict_params=ClassifierPredictParams(
                output_type=ClassifierOutputType.PROBAS
            ),
        )
        return self._send_cross_val_predict(
            X_clean,
            y,
            fold_ids=fold_ids,
            row_weights=row_weights,
            text_handling=text_handling,
            task_config=task_config,
            method=method,
            classes=classes,
            submit=submit,
        )

    def _predict(
        self,
        X,
        output_type: ClassifierOutputLiteral,
    ) -> np.ndarray:
        """Validate `X` and request `output_type` predictions from the server."""
        # IMPORTANT: self._get_predict_params() should be called first to make sure
        # we capture the original user-provided values.
        predict_params = self._get_predict_params(locals())
        task_config, chunks = self._prepare_predict(
            X, output_type, predict_params, split=True
        )
        results = self._send_predict(X, output_type, task_config, chunks)
        return self._finish_predict(results, output_type, chunks)

    def _prepare_predict(
        self,
        X: Any,
        output_type: str,
        predict_params: ClassifierPredictParams,
        *,
        split: bool,
    ) -> tuple[ClassifierConfig, list[np.ndarray] | None]:
        """Check that the model can predict `X`, and build the request for it.

        `split` says whether the caller splits a test set that one request
        cannot cover, as `predict()` does; otherwise such a test set raises
        `ValueError`.

        Returns:
            The task config to send, and the positions of the rows of each
            request when `X` has to be split, else None.
        """
        # Before `init()`, so that a model with nothing to predict with fails
        # without authenticating first.
        self._check_fitted()
        _validate_output_type(output_type, ClassifierOutputLiteral)

        # An estimator restored by `load_model()` (or whose `model_id_` was
        # assigned directly) can reach `predict` without ever calling `fit()`,
        # so `init()` (which authorizes the HTTP client) must run here too. It
        # short-circuits after the first successful call.
        init()

        tabpfn_config = self._get_tabpfn_config()
        task_config = ClassifierConfig(
            tabpfn_config=tabpfn_config,
            predict_params=predict_params,
        )

        rows_per_call = validate_test_set(
            X,
            output_type,
            tabpfn_config.model_path,
            train_rows=self._n_train_rows,
            split=True,
            inference_config=tabpfn_config.inference_config,
            cached_fit=self.fit_mode == "fit_with_cache"
            and not _resolve_thinking_mode(self.thinking_mode, self.thinking_effort),
        )
        validate_group_columns(
            X,
            enabled=_resolve_thinking_mode(self.thinking_mode, self.thinking_effort),
            group_col=self.group_col,
            time_col=self.time_col,
            group_time_col=self.group_time_col,
        )
        chunks = _test_set_chunks(X, rows_per_call, self.group_col, split=split)

        if (
            "sentry-trace" not in self.client_options.headers
            and self._last_trace_id is not None
        ):
            self.client_options.headers["sentry-trace"] = self._last_trace_id
        return task_config, chunks

    def _finish_predict(
        self,
        results: list[PredictionResult],
        output_type: str,
        chunks: list[np.ndarray] | None,
    ) -> np.ndarray:
        """Store the metadata and timings of a prediction, and return its output.

        `results` holds one result per request the prediction was sent in, for
        the rows `chunks` lists.
        """
        self._store_predict_meta(results)
        if chunks is None:
            return cast("np.ndarray", results[0].y_pred)
        return _merge_predictions([r.y_pred for r in results], output_type, chunks)

    def _get_tabpfn_config(self) -> ClassifierTabPFNConfig:
        """Build the model config from the constructor parameters that are not None."""
        init_params = self.get_params()
        cfg = {
            k: v
            for k, v in init_params.items()
            # Nones are treated as unset
            if k in ClassifierTabPFNConfig.model_fields and v is not None
        }
        presets = [self.presets] if isinstance(self.presets, str) else self.presets
        if "zero_inflated" in (presets or []):
            raise ValueError(
                "The `zero_inflated` preset is for regression only. Use TabPFNRegressor."
            )
        _validate_config_values(
            random_state=self.random_state,
            softmax_temperature=self.softmax_temperature,
        )
        if _resolve_thinking_mode(self.thinking_mode, self.thinking_effort):
            # Thinking mode sends the group columns in its own config.
            cfg.pop("group_col", None)
        return ClassifierTabPFNConfig.model_validate(cfg)

    def _get_predict_params(self, kwargs: dict[str, Any]) -> ClassifierPredictParams:
        """Build the predict parameters from the matching entries of `kwargs`."""
        params = {
            k: v for k, v in kwargs.items() if k in ClassifierPredictParams.model_fields
        }
        return ClassifierPredictParams.model_validate(params)

    def _validate_targets_and_classes(self, y) -> np.ndarray:
        """Validate the targets and return their classes without setting ``classes_``.

        `fit()` assigns fitted state only once the server fit succeeded, so a
        failed re-fit can't leave the old ``model_id_`` paired with the new
        targets' classes.

        Raises:
            ValueError: If `y` contains NaN, is not a valid classification
                target, or has more classes than the server supports.
        """
        y_ = column_or_1d(y, warn=True)
        if sum(pd.isnull(y_)) > 0:
            raise ValueError("Input y contains NaN.")
        check_classification_targets(y)
        # Get classes and encode before type conversion to guarantee correct class labels.
        # TODO: should pass this from the server
        classes = np.unique(y_)

        # TODO: these things should ideally be shared with the local package
        api_settings = ServiceClient.get_settings()
        if api_settings is None:
            return classes

        # We use the most permissive limit across all models as at fit time we
        # don't yet know yet which model will be used.
        limit = api_settings.max_model_limit

        if len(classes) > limit.max_classes:
            raise ValueError(
                f"Number of classes {len(classes)} exceeds the maximal number of "
                f"{limit.max_classes} classes supported by TabPFN. Consider using "
                "the many_class extension to reduce the number of classes. For code see "
                f"{URL_TABPFN_EXTENSIONS_GITHUB_MANY_CLASS_CODE}"
            )
        return classes


class TabPFNRegressor(
    RegressorMixin, _AsyncMixin, TabPFNModelSelection, _ServerTimingsMixin
):
    """Hosted TabPFN regressor with a scikit-learn-compatible interface.

    Usage guidance:
        - TabPFN-3 and later versions support up to 1,000,000 rows, subject to
          feature count and model/API limits.
        - For large datasets, use per-estimator subsampling,
          e.g. ``inference_config={"SUBSAMPLE_SAMPLES": 100_000}``.
        - Pass raw pandas DataFrames to ``fit`` and ``predict``. Categorical
          strings/categories, raw text, and missing feature values are handled
          automatically; no manual integer/one-hot encoding, imputation, scaling,
          or outlier removal is needed.
    """

    _AVAILABLE_MODELS = [
        *_DEFAULT_MODEL_NAMES,
        "v2.5_low-skew",
        "v2.5_quantiles",
        "v2.5_real-variant",
        "v2.5_real",
        "v2.5_small-samples",
        "v2.5_variant",
        "auto",
        # Deprecated alias for "auto"; kept for backward compat with users and
        # downstream packages (e.g. tabpfn-time-series) that read this list.
        "default",
        "2noar4o2",
        "5wof9ojf",
        "09gpqh39",
        "wyl4o83o",
    ]

    def __init__(
        self,
        # start: tabpfn_config
        model_path: str | None = None,
        n_estimators: int | None = None,
        softmax_temperature: float | None = None,
        average_before_softmax: bool | Literal["auto"] | None = None,
        ignore_pretraining_limits: bool = False,
        inference_precision: Literal["autocast", "auto"] | None = None,
        random_state: int | None = 0,
        inference_config: dict[str, Any] | None = None,
        presets: RegressorPresetLiteral | list[RegressorPresetLiteral] | None = None,
        categorical_features_indices: list[int] | None = None,
        fit_mode: FitModeLiteral | None = None,
        # end: tabpfn_config
        paper_version: bool = False,
        thinking_mode: bool = False,
        thinking_effort: ThinkingEffort | None = None,
        thinking_timeout_s: float | None = None,
        thinking_metric: str | None = None,
        group_col: str | list[str] | None = None,
        time_col: str | None = None,
        group_time_col: str | None = None,
        api_mode: ApiMode = ApiMode.AUTO,
        client_options: ClientOptions | None = None,
        text_handling: TextHandling = "advanced",
    ):
        """Construct a TabPFN regressor.

        This constructs a regressor using the latest model and settings. If you would
        like to use a previous model version, use `create_default_for_version()`
        instead. You can also use `model_path` to specify a particular model.

        Args:
            model_path:
                The name of the model to use. "auto" (or None) lets the server pick
                the latest default model; "default" is accepted as a backward-compatible
                alias. Use `create_default_for_version()` to pin to a specific major
                version, and `list_available_models()` for the accepted names.

            n_estimators:
                The number of estimators in the TabPFN ensemble. We aggregate the
                predictions of `n_estimators`-many forward passes of TabPFN. Each
                forward pass has (slightly) different input data. Think of this as an
                ensemble of `n_estimators`-many "prompts" of the input data. The
                server accepts at most 8. If None, it applies the model's default:

                - v3.5 (`"v3.5_default"`, the default model): 8.
                - v3.5-fast (`"v3.5-fast_default"`): 4.
                - v3 (`"v3_default"`): 8, raised on wide datasets until every
                  feature is seen by at least one estimator, up to 32.

                These are server defaults and may change with server releases.

            softmax_temperature:
                The temperature for the softmax function. This is used to control the
                confidence of the model's predictions. Lower values make the model's
                predictions more confident. This is only applied when predicting during
                a post-processing step. Set `softmax_temperature=1.0` for no effect. If
                None, the server default is used.

            average_before_softmax:
                Only used if `n_estimators > 1`. Whether to average the predictions of
                the estimators before applying the softmax function. This can help to
                improve predictive performance when calibrating the model's confidence.
                This is only applied when predicting during a post-processing step.
                `"auto"` or None take the setting of the checkpoint. True or False
                cannot be combined with `AVERAGE_BEFORE_SOFTMAX` in `inference_config`.

            ignore_pretraining_limits:
                Whether to ignore the pre-training limits of the model. The TabPFN
                models have been pre-trained on a specific range of input data. If the
                input data is outside of this range, the model may not perform well. You
                may ignore our limits to use the model on data outside the pre-training
                range.

            inference_precision:
                The precision to use for inference. This can dramatically affect the
                speed and reproducibility of the inference. `"autocast"` enables
                mixed-precision autocast; `"auto"` decides based on the device. If None,
                the server default is used.

            random_state:
                Controls the randomness of the model. Pass a non-negative int for reproducible
                results; pass `None` to use a fresh random seed each run.

            inference_config:
                For advanced users, additional advanced arguments that adjust the
                behavior of the model interface. See `InferenceConfig` in the tabpfn
                package for details and options. For the client, the inference_config
                and the preprocess transforms need to be dictionaries.

            presets:
                Names of bundles of `inference_config` values. `"zero_inflated"` is
                for nonnegative targets with many exact zeros. `"grouped"` pools the
                predictions of a group and needs `group_col`; predict all rows of a
                group in one call. Presets combine, as in
                `["zero_inflated", "grouped"]`, and none overrides another: presets
                that set one setting to different values are rejected. The keys of
                `inference_config` win over every preset. If None, the model uses
                the settings of its checkpoint.

            categorical_features_indices:
                The indices of the columns that should be treated as categorical.
                If None, the model infers which columns are categorical.

            fit_mode:
                Controls what the server persists at fit time. None defers to the
                server default, which is "fit_preprocessors".

                - If `"fit_preprocessors"`, only the preprocessing state is fitted, so
                  every predict re-runs the forward pass from the uploaded train set.
                - If `"fit_with_cache"`, a server-side KV cache is additionally built
                  and persisted, keyed by the resulting fitted-train-set id. Later
                  predicts against that id (stored on the estimator as `model_id_`, and
                  persisted across runs by `save_model()`) are served from the cache
                  instead of re-fitting.

            paper_version:
                If True, will use the model described in the paper, instead of the
                newest version available on the API, which e.g. handles text features
                better. Cannot be combined with thinking mode.

            thinking_mode:
                If True, spend extra fit-time compute for higher precision.
                Equivalent to passing `thinking_effort="medium"`; setting any
                `thinking_effort` value also enables thinking, so this flag is
                optional when you've set the level explicitly.

            thinking_effort:
                Effort level for thinking mode, from least to most compute:
                "micro", "mini", "low", "medium", "high", "xhigh", "max". When
                set, thinking is enabled (you don't also need
                `thinking_mode=True`). When None and `thinking_mode=True`,
                defaults to "medium". Levels other than "medium" and "high" are
                not available to every account; the server rejects a level your
                account cannot use.

            thinking_timeout_s:
                Time limit for the fit, in seconds. Only consulted when thinking
                is enabled. Each effort level has a maximum; the server rejects
                a longer value.

            thinking_metric:
                Optimization metric for the fit. Only consulted when thinking
                is enabled.

                Regression:
                    "r2", "mean_squared_error", "root_mean_squared_error",
                    "mean_absolute_error", "median_absolute_error",
                    "mean_absolute_percentage_error",
                    "symmetric_mean_absolute_percentage_error", "spearmanr",
                    "pearsonr".

                Aliases "mse", "rmse", "mae", "mape", "smape" are also
                accepted.

            group_col:
                New since 0.6.0. Column(s) of `X` that identify groups of related
                rows, e.g. a patient or a session id. The model replaces them with
                one categorical feature that holds the group. In thinking mode, the
                rows of one group are also never split between training and
                validation, and the fit may use the other rows of a group to predict
                a row of it. `X` passed to `fit` and `predict` must be a pandas
                DataFrame that holds the column(s).

            time_col:
                New since 0.6.0. Column of `X` that holds time, as datetimes or
                numbers. During the fit, validation uses contiguous blocks of time.
                Cannot be combined with `group_col`. Requires thinking mode, and
                `X` must be a pandas DataFrame that holds the column.

            group_time_col:
                New since 0.6.0. Column of `X` that orders the rows within a group.
                Requires `group_col` and thinking mode, and `X` must be a pandas
                DataFrame that holds the column.

            api_mode:
                How the client calls the API.

                - `SYNC`: for small workloads, where latency matters. The client
                  waits on one open request.
                - `ASYNC`: for larger workloads. The server runs the work as a
                  background job, and the client polls it until it is done.
                - `AUTO`: `ASYNC` for large workloads, `SYNC` otherwise. A fit
                  runs as a job for a large training set. A prediction runs as
                  a job once the fit's training rows or the rows to predict
                  reach the thresholds the server sets; a model fitted with
                  `fit_mode="fit_with_cache"` predicts with one request.

                In every mode `fit()` and `predict()` return once the work is
                done. A thinking-mode fit always runs as a background job, as do
                `submit_fit()` and `submit_predict()`, whatever this setting is.
                In every mode, `fit()` waits for a thinking-mode fit for at most
                `TABPFN_CLIENT_ASYNC_POLL_TIMEOUT` seconds: by default the
                server's 2 hours, which outlasts the server's own deadline for
                a fit. Against a server that does not run predictions as
                background jobs, `predict()` sends one request in every mode.

            client_options:
                Client specific options (e.g. timeout, headers).

            text_handling:
                Text-processing preset. Both choices support text. Advanced preserves
                the default processing; simple is an alternative whose accuracy depends
                on the dataset. Applies when preprocessing is enabled.
        """
        self.model_path = model_path
        self.categorical_features_indices = categorical_features_indices
        self.n_estimators = n_estimators
        self.softmax_temperature = softmax_temperature
        self.average_before_softmax = average_before_softmax
        self.ignore_pretraining_limits = ignore_pretraining_limits
        self.inference_precision = inference_precision
        self.random_state = random_state
        self.inference_config = inference_config
        self.presets = presets
        self.fit_mode = fit_mode
        self.text_handling = text_handling
        self.paper_version = paper_version
        self.thinking_mode = thinking_mode
        self.thinking_effort = thinking_effort
        self.thinking_timeout_s = thinking_timeout_s
        self.thinking_metric = thinking_metric
        self.group_col = group_col
        self.time_col = time_col
        self.group_time_col = group_time_col
        self.api_mode = api_mode
        self.client_options = client_options or ClientOptions()

        self._last_trace_id = None
        self._last_meta = {}
        self._last_timings = None
        self._fit_count = 0

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        sample_weight: npt.ArrayLike | None = None,
        label_reliability: npt.ArrayLike | None = None,
        *,
        description: str | None = None,
    ):
        """Fit the model.

        Uploads the training data to the server, which fits the model on it,
        and returns once the fit has completed. Every call starts a new fit,
        also on a model with a pending fit. To start a fit without waiting for
        it, use `submit_fit()`.

        The model takes the new fit as soon as the server has accepted it. A
        fit that `fit()` polls for, as an ASYNC or thinking-mode one, is then
        pending until the poll sees it complete: if the poll stops, for a
        timeout or an interrupt, the model stays pending on the new fit, and
        `wait_for_fit()` resumes the wait.

        Args:
            X: The input data.
            y: The target variable.
            sample_weight: Experimental. One non-negative weight per training
                row, roughly how many rows it stands for. Only relative values
                matter. Not every model takes weights; the server rejects them
                for one that does not, for thinking mode and for
                `fit_mode="fit_with_cache"`.
            label_reliability: Experimental. One value in [0, 1] per training
                row: how much to trust its label, from 1 (known to be right) to
                0 (carries no information).
            description: Description of the dataset and task for the server.

        Returns:
            self

        Raises:
            ValueError: If the data or the estimator's parameters are invalid,
                or the data exceeds the model limits.
            FitFailedError: If the server reports that the fit failed while
                `fit()` polled for it. The model is then unfitted.
            FittedModelNotFoundError: If the server no longer has the fit
                while `fit()` polls for it. The model is then unfitted.
            TimeoutError: If a fit that `fit()` polls for has not completed
                within `TABPFN_CLIENT_ASYNC_POLL_TIMEOUT` seconds. The model is
                then pending on the new fit.
        """
        return self._fit(
            X,
            y,
            description,
            submit=False,
            sample_weight=sample_weight,
            label_reliability=label_reliability,
        )

    def _fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        description: str | None,
        *,
        submit: bool,
        sample_weight: npt.ArrayLike | None,
        label_reliability: npt.ArrayLike | None,
    ) -> Self:
        """Fit as `fit()` does or, with `submit`, as `submit_fit()` does."""
        text_handling = validate_text_handling(self.text_handling)
        # assert init() is called
        init()
        tabpfn_config = self._get_tabpfn_config()

        thinking_mode = _resolve_thinking_mode(self.thinking_mode, self.thinking_effort)
        _validate_fit_mode(self.fit_mode, thinking=thinking_mode)
        validate_train_set(
            X, y, model_path=tabpfn_config.model_path, thinking=thinking_mode
        )
        if self.categorical_features_indices is not None:
            _validate_categorical_indices(self.categorical_features_indices, X.shape[1])
        row_weights = row_weights_frame(sample_weight, label_reliability, X.shape[0])
        self._validate_targets(y)
        X_clean = _clean_text_features(X)

        task_config = _build_fit_task_config(tabpfn_config)
        tabpfn_systems = _build_tabpfn_systems(self.paper_version, thinking_mode)
        thinking_config = _build_thinking_config(
            X,
            enabled=thinking_mode,
            model_path=tabpfn_config.model_path,
            effort=self.thinking_effort,
            timeout_secs=self.thinking_timeout_s,
            metric=self.thinking_metric,
            group_col=self.group_col,
            time_col=self.time_col,
            group_time_col=self.group_time_col,
        )

        if Config.use_server:
            if self._fit_count > 0 or "sentry-trace" not in self.client_options.headers:
                self.client_options.headers["sentry-trace"] = uuid4().hex

            self._last_trace_id = self.client_options.headers["sentry-trace"]

            fit_result = InferenceClient.fit_with_result(
                X_clean,
                y,
                task_config=task_config,
                tabpfn_systems=tabpfn_systems,
                text_handling=text_handling,
                thinking_config=thinking_config,
                api_mode=_fit_api_mode(
                    self.api_mode, submit=submit, thinking=thinking_mode
                ),
                client_options=self.client_options,
                description=description,
                # Waited for below, once the model holds the new fit.
                wait=False,
                row_weights=row_weights,
            )
            self._set_fit(fit_result, n_train_rows=X.shape[0])
            self._fit_count += 1
        else:
            raise NotImplementedError(
                "Only server mode is supported at the moment for init(use_server=False)"
            )
        if not submit and self._fit_pending:
            self.wait_for_fit()
        return self

    def predict(
        self,
        X: pd.DataFrame | np.ndarray,
        output_type: RegressorOutputLiteral = "mean",
        quantiles: list[float] | None = None,  # NOTE: captured in _get_predict_params()
    ) -> np.ndarray | list[np.ndarray] | dict[str, np.ndarray]:
        """Predict regression target for X.

        Once the server has accepted the prediction, it replaces the model's
        pending prediction, as `submit_predict()` does. While `predict()` waits
        for a prediction the server runs as a background job, the model holds
        it: if the wait stops, for a timeout or an interrupt, the prediction
        stays pending, for `wait_for_predict()` to resume and `save_model()` to
        save.

        A test set larger than one request accepts, under the server's row,
        cell and training x test row-pair limits, is split over several
        requests and put back together in row order. Those that run as
        background jobs overlap, up to 4 at once, and are not held: if the wait
        for them stops, the client logs the ids of the predictions still
        running. With `group_col`, the rows of a group stay in one request.

        Args:
            X: The input data, of shape (n_samples, n_features).
            output_type: Determines the type of output to return.

                - If `"mean"`, we return the mean over the predicted distribution.
                - If `"median"`, we return the median over the predicted
                  distribution.
                - If `"mode"`, we return the mode over the predicted distribution.
                - If `"quantiles"`, we return the quantiles of the predicted
                  distribution. The parameter `quantiles` determines which
                  quantiles are returned.
                - If `"main"`, we return all the output types above in a dict.
                - If `"full"`, we return the full output of the model, including
                  the logits, the borders and all the output types from "main".
                  The criterion is included when the optional `tabpfn` and
                  `torch` packages are installed. A full output too large for
                  one response is split over several requests; those that run
                  as background jobs overlap, up to 4 at once.

                A thinking-mode fit returns only `"mean"`, `"median"` and
                `"quantiles"`, and its `"mean"` is the prediction that scores
                best on `thinking_metric`: the mean for the default RMSE, the
                median for MAE. Its quantiles range from 0.001 to 0.999. A
                thinking-mode fit of a model version before 3.5 returns only
                `"mean"`.
            quantiles: The quantiles to return if `output_type="quantiles"`.
                By default, the `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]`
                quantiles are returned.

        Returns:
            An array of predictions for `"mean"`, `"median"` and `"mode"`; a
            list with one array per quantile for `"quantiles"`; a dict of arrays
            for `"main"` and `"full"`.

        Raises:
            NotFittedError: If the model has no fit, or its fit is pending:
                call `wait_for_fit()` first.
            ValueError: If `output_type` is not one of the above, `X` exceeds
                the model's column limit, the group columns are invalid, or a
                single row or group of `X` is more than one request accepts.
            RuntimeError: If a `"main"` or `"full"` prediction split across
                several requests returns fields that cannot be combined.
            PredictFailedError: If the server reports that the prediction
                failed, in answer to the prediction request or to a poll for it.
                Another failed request raises RuntimeError, which
                `PredictFailedError` subclasses.
            RefitRequiredError: If the fitted model can no longer predict:
                call `fit()` again.
            TimeoutError: If a prediction the server runs as a background job
                has not completed within `TABPFN_CLIENT_ASYNC_POLL_TIMEOUT`
                seconds. The model then holds it: call `wait_for_predict()`.
        """
        # IMPORTANT: self._get_predict_params() should be called first to make sure
        # we capture the original user-provided values.
        predict_params = self._get_predict_params(locals())
        task_config, chunks = self._prepare_predict(
            X, output_type, predict_params, split=True
        )
        results = self._send_predict(X, output_type, task_config, chunks)
        return self._finish_predict(results, output_type, chunks)

    def submit_predict(
        self,
        X: pd.DataFrame | np.ndarray,
        output_type: RegressorOutputLiteral = "mean",
        quantiles: list[float] | None = None,  # NOTE: captured in _get_predict_params()
    ) -> Self:
        """Start predicting on the server, without waiting for the predictions.

        Checks and uploads `X` as `predict()` does, but returns as soon as the
        server has accepted the prediction, which it then runs as a background
        job, whatever `api_mode` is. `wait_for_predict()` waits for it and
        returns the predictions. The model holds one pending prediction: a new
        `submit_predict()` or `predict()` replaces it once the server has
        accepted the new prediction, and a new fit drops it. `save_model()`
        saves it, and a pickled or copied model keeps it; `clone()` does not.

        Args:
            X: The input data, of shape (n_samples, n_features).
            output_type: The type of output to return, as for `predict()`.
            quantiles: The quantiles to return if `output_type="quantiles"`, as
                for `predict()`.

        Returns:
            self

        Raises:
            NotFittedError: If the model has no fit, or its fit is pending:
                call `wait_for_fit()` first.
            ValueError: If `output_type` is not one `predict()` takes, `X`
                exceeds the model limits or is more than one request accepts
                (`predict()` splits it), or the group columns are invalid.
            RuntimeError: If the server does not run predictions as background
                jobs.
            PredictFailedError: If the server reports that the prediction
                failed at once, for example because it could not queue it.
        """
        # IMPORTANT: self._get_predict_params() should be called first to make sure
        # we capture the original user-provided values.
        predict_params = self._get_predict_params(locals())
        task_config, _ = self._prepare_predict(
            X, output_type, predict_params, split=False
        )
        fitted_test_set_id = InferenceClient.submit_predict(
            _clean_text_features(X),
            fitted_train_set_id=self.model_id_,
            task_config=task_config,
            client_options=self.client_options,
        )
        self._set_pending_predict(_PendingPredict(fitted_test_set_id, output_type))
        return self

    def wait_for_predict(self) -> np.ndarray | list[np.ndarray] | dict[str, np.ndarray]:
        """Wait for the pending prediction, and return it.

        The pending prediction is the one `submit_predict()` started, or one
        `predict()` stopped waiting for. Polls the server until the prediction
        has completed. Until then the prediction is pending, so a wait that
        stops can be resumed by calling `wait_for_predict()` again.

        Returns:
            The predictions, as `predict()` returns them for the `output_type`
            and `quantiles` the prediction was started with.

        Raises:
            RuntimeError: If no prediction is pending, polling for it fails,
                or the server no longer has it. In the last case, it is then
                no longer pending.
            PredictFailedError: If the server reports that the prediction
                failed. It is then no longer pending.
            RefitRequiredError: If the fitted model can no longer predict:
                call `fit()` again. The prediction is then no longer pending.
            TimeoutError: If the prediction has not completed within
                `TABPFN_CLIENT_ASYNC_POLL_TIMEOUT` seconds.
        """
        pending, result = self._await_pending_predict()
        output = self._finish_predict([result], pending.output_type, None)
        self._pending_predict = None
        return output

    def cross_val_predict(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        cv: Any = 5,
        *,
        groups: Any = None,
        sample_weight: npt.ArrayLike | None = None,
        label_reliability: npt.ArrayLike | None = None,
        method: RegressorCrossValMethodLiteral = "predict",
        output_type: RegressorCrossValOutputLiteral = "mean",
    ) -> np.ndarray:
        """Cross-validate on the server, and return the out-of-fold predictions.

        Like `sklearn.model_selection.cross_val_predict`: each row is predicted
        by a model fitted on the rows outside its test fold. The server fits and
        predicts every fold in one job. This does not fit the model: its fit and
        its pending prediction are left alone. `api_mode` applies as for
        `fit()`; a job the client polls for is held while it waits, so a wait
        that stops can be resumed with `wait_for_cross_val_predict()`.

        Args:
            X: The input data.
            y: The target variable.
            cv: The splits. An int is the number of folds of a `KFold`, as
                `sklearn.model_selection.check_cv` makes it; also an sklearn
                splitter, or an iterable of (train, test) index pairs. The test
                sets must be disjoint, and each fold must train on every row
                outside its test set. Rows in no test set train every fold and
                come back as NaN.
            groups: Group labels for the rows, for a splitter that takes them,
                such as `GroupKFold`.
            sample_weight: Experimental. One weight per row, as for `fit()`.
                Each fold fits with the weights of its training rows.
            label_reliability: Experimental. One value in [0, 1] per row, as
                for `fit()`.
            method: `"predict"`, the only method of a regressor.
            output_type: `"mean"`, `"median"` or `"mode"` of the predicted
                distribution, as for `predict()`.

        Returns:
            An array of shape (n_samples,).

        Raises:
            ValueError: If `method` or `output_type` is unknown, thinking mode
                is on, the data exceeds the model limits, or the splits are
                invalid.
            CrossValidateFailedError: If the server reports that the job
                failed.
            RuntimeError: If the server rejects the request.
            TimeoutError: If a job the client polls for has not completed
                within `TABPFN_CLIENT_ASYNC_POLL_TIMEOUT` seconds. The model
                then holds it: call `wait_for_cross_val_predict()`.
        """
        output = self._cross_val_predict(
            X,
            y,
            cv,
            groups,
            method,
            output_type,
            submit=False,
            sample_weight=sample_weight,
            label_reliability=label_reliability,
        )
        return cast("np.ndarray", output)

    def submit_cross_val_predict(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        cv: Any = 5,
        *,
        groups: Any = None,
        sample_weight: npt.ArrayLike | None = None,
        label_reliability: npt.ArrayLike | None = None,
        method: RegressorCrossValMethodLiteral = "predict",
        output_type: RegressorCrossValOutputLiteral = "mean",
    ) -> Self:
        """Start a cross-validation on the server, without waiting for it.

        Checks and uploads the data as `cross_val_predict()` does, but returns
        as soon as the server has accepted the job, which it runs in the
        background whatever `api_mode` is. `wait_for_cross_val_predict()`
        waits for it and returns the predictions. The model holds one pending
        cross-validation, which a new one replaces.

        Args:
            X: The input data.
            y: The target variable.
            cv: The splits, as for `cross_val_predict()`.
            groups: Group labels for the rows, as for `cross_val_predict()`.
            sample_weight: One weight per row, as for `cross_val_predict()`.
            label_reliability: One value per row, as for `cross_val_predict()`.
            method: `"predict"`, as for `cross_val_predict()`.
            output_type: `"mean"`, `"median"` or `"mode"`, as for
                `cross_val_predict()`.

        Returns:
            self

        Raises:
            ValueError: If `method` or `output_type` is unknown, thinking mode
                is on, the data exceeds the model limits, or the splits are
                invalid.
            RuntimeError: If the server rejects the request.
        """
        self._cross_val_predict(
            X,
            y,
            cv,
            groups,
            method,
            output_type,
            submit=True,
            sample_weight=sample_weight,
            label_reliability=label_reliability,
        )
        return self

    def cross_val_predict_splits(
        self,
        splits: Any,
        *,
        method: RegressorCrossValMethodLiteral = "predict",
        output_type: RegressorCrossValOutputLiteral = "mean",
        categorical_features_indices: list[list[int] | None] | None = None,
        sample_weight: list[npt.ArrayLike | None] | None = None,
        label_reliability: list[npt.ArrayLike | None] | None = None,
    ) -> list[np.ndarray]:
        """Fit and predict splits you built yourself, in one job on the server.

        Unlike `cross_val_predict()`, each split brings its own rows, so its
        features can come from steps fitted on that split's training rows
        only, such as the preprocessing in a pipeline. Every split is uploaded
        on its own, as it is taken from `splits`: given a generator, only the
        splits still uploading are held at once (see
        `TABPFN_CLIENT_SPLIT_UPLOAD_BUFFER_BYTES`), so a large table's splits
        need not all fit in memory. This does not fit the model. `api_mode`
        applies as for `fit()`, by the total size of the splits.

        Args:
            splits: An iterable of `(X_train, y_train, X_test)`, or of
                `(X_train, y_train, X_test, arguments)`, where `arguments`
                maps any of `"categorical_features_indices"`,
                `"sample_weight"` and `"label_reliability"` to the split's own
                value, as the arguments below take it per split. A split built
                as it is taken can so bring what its building found. `X_test` has the columns of `X_train`, or as many
                when it is an array; the splits may differ in columns. The
                training and test rows are uploaded together, so the model
                limits apply to both.
            method: `"predict"`, as for `cross_val_predict()`.
            output_type: `"mean"`, `"median"` or `"mode"`, as for
                `cross_val_predict()`.
            categorical_features_indices: Per split, the categorical columns
                of its features; None, or None for a split, keeps the model's
                `categorical_features_indices`, unless the split brings its own.
            sample_weight: Experimental. Per split, one weight per row of its
                `X_train`, as for `fit()`; None, or None for a split, fits it
                unweighted, unless the split brings its own.
            label_reliability: Experimental. Per split, one value in [0, 1]
                per row of its `X_train`, as for `fit()`; None, or None for a
                split, trusts every label, unless the split brings its own.

        Returns:
            One array of shape (n_test,) per split, for its `X_test` rows in
            order.

        Raises:
            ValueError: If `method` or `output_type` is unknown, thinking mode
                is on, there are no splits, a split's training and test rows
                together exceed the model limits, a split's `X_test` has other
                columns, or columns of another kind, than its `X_train`, a
                per-split argument is not one entry per split, a split's
                weights are invalid as `fit()` checks them, or a split brings a
                per-split argument that is also given here for it. A split
                found invalid is not uploaded, but earlier ones may have been;
                no job is submitted.
            CrossValidateFailedError: If the server reports that the job
                failed.
            RuntimeError: If the server rejects the request.
            TimeoutError: If the job has not completed within
                `TABPFN_CLIENT_ASYNC_POLL_TIMEOUT` seconds. The model then
                holds it: call `wait_for_cross_val_predict_splits()`.
        """
        _validate_choice("method", method, RegressorCrossValMethodLiteral)
        _validate_choice("output_type", output_type, RegressorCrossValOutputLiteral)
        return self._cross_val_predict_splits(
            splits,
            categorical_features_indices,
            sample_weight=sample_weight,
            label_reliability=label_reliability,
            make_task_config=lambda: RegressorConfig(
                tabpfn_config=self._get_tabpfn_config(),
                predict_params=RegressorPredictParams.model_validate(
                    {"output_type": output_type}
                ),
            ),
            method=method,
            validate_targets=self._validate_targets,
        )

    def _cross_val_predict(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        cv: Any,
        groups: Any,
        method: str,
        output_type: str,
        *,
        submit: bool,
        sample_weight: npt.ArrayLike | None,
        label_reliability: npt.ArrayLike | None,
    ) -> np.ndarray | None:
        """Cross-validate as `cross_val_predict()` or, with `submit`, as
        `submit_cross_val_predict()` does.
        """
        _validate_choice("method", method, RegressorCrossValMethodLiteral)
        _validate_choice("output_type", output_type, RegressorCrossValOutputLiteral)
        X_clean, fold_ids, text_handling = self._prepare_cross_val_predict(
            X, y, cv, groups, classifier=False
        )
        row_weights = row_weights_frame(sample_weight, label_reliability, len(fold_ids))
        self._validate_targets(y)
        task_config = RegressorConfig(
            tabpfn_config=self._get_tabpfn_config(),
            predict_params=RegressorPredictParams.model_validate(
                {"output_type": output_type}
            ),
        )
        return self._send_cross_val_predict(
            X_clean,
            y,
            fold_ids=fold_ids,
            row_weights=row_weights,
            text_handling=text_handling,
            task_config=task_config,
            method=method,
            classes=None,
            submit=submit,
        )

    def _prepare_predict(
        self,
        X: Any,
        output_type: str,
        predict_params: RegressorPredictParams,
        *,
        split: bool,
    ) -> tuple[RegressorConfig, list[np.ndarray] | None]:
        """Check that the model can predict `X`, and build the request for it.

        `split` says whether the caller splits a test set that one request
        cannot cover, as `predict()` does; otherwise such a test set raises
        `ValueError`.

        Returns:
            The task config to send, and the positions of the rows of each
            request when `X` has to be split, else None.
        """
        # Before `init()`, so that a model with nothing to predict with fails
        # without authenticating first.
        self._check_fitted()
        _validate_output_type(output_type, RegressorOutputLiteral)

        # An estimator restored by `load_model()` (or whose `model_id_` was
        # assigned directly) can reach `predict` without ever calling `fit()`,
        # so `init()` (which authorizes the HTTP client) must run here too. It
        # short-circuits after the first successful call.
        init()

        tabpfn_config = self._get_tabpfn_config()
        task_config = RegressorConfig(
            tabpfn_config=tabpfn_config,
            predict_params=predict_params,
        )

        rows_per_call = validate_test_set(
            X,
            output_type,
            tabpfn_config.model_path,
            train_rows=self._n_train_rows,
            split=True,
            inference_config=tabpfn_config.inference_config,
            cached_fit=self.fit_mode == "fit_with_cache"
            and not _resolve_thinking_mode(self.thinking_mode, self.thinking_effort),
        )
        validate_group_columns(
            X,
            enabled=_resolve_thinking_mode(self.thinking_mode, self.thinking_effort),
            group_col=self.group_col,
            time_col=self.time_col,
            group_time_col=self.group_time_col,
        )
        chunks = _test_set_chunks(X, rows_per_call, self.group_col, split=split)

        # NOTE(@trace_id)
        # If this instance reuses a previous fit (restored by `load_model()` or
        # via a directly-assigned `model_id_`) we assume this is a
        # fit-once-predict-many scenario, so we won't try to link all operations
        # under the same trace. In this case we will let the server create a new
        # trace for every prediction or use the user-supplied one.
        if (
            "sentry-trace" not in self.client_options.headers
            and self._last_trace_id is not None
        ):
            self.client_options.headers["sentry-trace"] = self._last_trace_id
        return task_config, chunks

    def _finish_predict(
        self,
        results: list[PredictionResult],
        output_type: str,
        chunks: list[np.ndarray] | None,
    ) -> np.ndarray | list[np.ndarray] | dict[str, np.ndarray]:
        """Store the metadata and timings of a prediction, and shape its output.

        `results` holds one result per request the prediction was sent in, for
        the rows `chunks` lists.
        """
        self._store_predict_meta(results)
        output = (
            results[0].y_pred
            if chunks is None
            else _merge_predictions([r.y_pred for r in results], output_type, chunks)
        )

        if output_type == "quantiles" and isinstance(output, np.ndarray):
            return list(output) if output.ndim == 2 else [output]
        if output_type == "full":
            # `criterion` is a bar distribution rather than an array, so the
            # full output is looser than the declared `dict[str, np.ndarray]`.
            full = cast("dict[str, Any]", output)
            if "logits" in full:
                full["logits"] = _restore_masked_logits(full["logits"])
            try:
                from tabpfn.regressor import FullSupportBarDistribution  # type: ignore
                import torch  # type: ignore

                full["criterion"] = FullSupportBarDistribution(
                    borders=torch.tensor(full["borders"])
                )
            except ImportError:
                warnings.warn(
                    "Optional dependencies 'tabpfn' and 'torch' are required to "
                    "construct the criterion when output_type='full'. Skipping criterion.",
                    # Points at the user's call of `predict()` or
                    # `wait_for_predict()`, which call this.
                    stacklevel=3,
                )
            return full

        return output

    def _get_tabpfn_config(self) -> RegressorTabPFNConfig:
        """Build the model config from the constructor parameters that are not None."""
        init_params = self.get_params()
        cfg = {
            k: v
            for k, v in init_params.items()
            # Nones are treated as unset
            if k in RegressorTabPFNConfig.model_fields and v is not None
        }
        _validate_config_values(
            random_state=self.random_state,
            softmax_temperature=self.softmax_temperature,
        )
        if _resolve_thinking_mode(self.thinking_mode, self.thinking_effort):
            # Thinking mode sends the group columns in its own config.
            cfg.pop("group_col", None)
        return RegressorTabPFNConfig.model_validate(cfg)

    def _get_predict_params(self, kwargs: dict[str, Any]) -> RegressorPredictParams:
        """Build the predict parameters from the non-None entries of `kwargs`."""
        params = {
            k: v
            for k, v in kwargs.items()
            # Nones are treated as unset
            if k in RegressorPredictParams.model_fields and v is not None
        }
        return RegressorPredictParams.model_validate(params)

    def _validate_targets(self, y) -> None:
        """Check that `y` is one-dimensional and free of NaN.

        Raises:
            ValueError: If `y` contains NaN.
        """
        y_ = column_or_1d(y, warn=True)
        if sum(pd.isnull(y_)) > 0:
            raise ValueError("Input y contains NaN.")


def validate_train_set(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray | None = None,
    model_path: str | None = None,
    *,
    thinking: bool = False,
) -> None:
    """Check the integrity of the training data.

    Args:
        X: The training input data.
        y: The training targets, if available.
        model_path: The model the data is fitted with; selects the limits.
        thinking: Whether the fit runs in thinking mode, which has its own limits.

    Raises:
        ValueError: If `X` has fewer than 2 rows, `X` and `y` differ in length,
            or `X` exceeds the model's row, column or upload-cell limits.
    """
    # check if the number of samples is consistent (ValueError)
    if y is not None:
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of samples")

    # Reject before uploading; the server can't fit fewer rows (issue #73).
    if X.shape[0] < MIN_TRAIN_ROWS:
        raise ValueError(
            f"Found {X.shape[0]} sample(s) in the training set, but at least "
            f"{MIN_TRAIN_ROWS} are required."
        )

    limit: ModelLimit | ThinkingLimit | None = None
    if thinking:
        limit = _thinking_limit(ServiceClient.get_settings(), model_path)
    if limit is None:
        limit = _limit_for_model_path(model_path)
    if limit is None:
        return

    if X.shape[0] > limit.train_set_max_rows:
        raise ValueError(
            f"The number of train rows ({X.shape[0]}) exceeds the maximum of {limit.train_set_max_rows}."
        )
    if X.shape[1] > limit.max_cols:
        raise ValueError(
            f"The number of train columns ({X.shape[1]}) exceeds the maximum of {limit.max_cols}."
        )
    n_cells = X.shape[0] * X.shape[1]
    upload_limit = limit.train_set_max_upload_cells
    if n_cells > upload_limit:
        raise ValueError(
            f"The training upload has {n_cells} cells, exceeding the maximum of {upload_limit}."
        )


def _limit_for_model_path(model_path: str | None) -> ModelLimit | None:
    """Return the row/cell caps for `model_path`, or None if unknown."""
    api_settings = ServiceClient.get_settings()
    if api_settings is None:
        return None
    if model_path in _AUTO_MODEL_PATH_ALIASES:
        return api_settings.model_limits[api_settings.default_model_version]
    model_version = model_version_from_path(model_path, api_settings.model_limits)
    return model_limit_from_version(model_version, api_settings.model_limits)


def _test_row_limit(
    limit: ModelLimit,
    train_rows: int | None,
    inference_config: dict[str, Any] | None,
) -> int:
    """Most test rows one predict call accepts, before the cell and byte limits."""
    max_rows = limit.test_set_max_rows
    subsample = (inference_config or {}).get("SUBSAMPLE_SAMPLES")
    # The server validates context-dependent limits for subsampled requests.
    if train_rows and subsample is None:
        max_rows = min(max_rows, limit.predict_row_pairs_budget // train_rows)
    return max_rows


def _rows_per_call(
    limit: ModelLimit,
    n_cols: int,
    output_type: str | None,
    train_rows: int | None,
    inference_config: dict[str, Any] | None,
    *,
    cached_fit: bool = False,
) -> int:
    """Most test rows one predict call accepts under the row and cell limits."""
    max_rows = min(
        _test_row_limit(limit, train_rows, inference_config),
        limit.test_set_max_cells // max(n_cols, 1),
    )
    if output_type == "full":
        max_rows = min(max_rows, limit.test_set_max_rows_w_full_regression_output)
    if cached_fit:
        max_rows = min(max_rows, CACHED_FIT_MAX_TEST_ROWS)
    return max_rows


def validate_test_set(
    X: pd.DataFrame | np.ndarray,
    output_type: str | None,
    model_path: str | None = None,
    train_rows: int | None = None,
    split_full_output: bool | None = None,
    inference_config: dict[str, Any] | None = None,
    *,
    split: bool = False,
    cached_fit: bool = False,
) -> int | None:
    """Check the integrity of the test data.

    Args:
        X: The test input data.
        output_type: The requested prediction output type.
        model_path: The model the data is predicted with; selects the limits.
        train_rows: Rows of the fitted train set. Caps the test rows through the
            server's row-pairs budget unless `inference_config` subsamples.
        split_full_output: Deprecated, use `split`. Whether the caller
            honours the full-output row cap by splitting the request, so that
            cap alone is not enforced here; every other limit still is.
            Ignored when `split` is set, since `split` lifts that cap too.
        inference_config: The estimator's inference config.
        split: Whether the caller splits `X` across calls of at most the
            returned number of rows, so that the row and cell limits only
            bound one call.
        cached_fit: Whether the model was fit with `fit_mode="fit_with_cache"`,
            whose predictions take fewer rows per call.

    Returns:
        The most test rows one predict call accepts, or None if the server's
        limits are unknown.

    Raises:
        ValueError: If `X` exceeds the model's column limit, or, unless
            `split`, its row or cell limits; with `split`, if not even one row
            fits in a call.
    """
    if split_full_output is not None:
        warnings.warn(
            "`split_full_output` is deprecated and will be removed in a future "
            "release; use `split=True`, which lifts every row and cell limit "
            "and returns the most rows one call accepts.",
            DeprecationWarning,
            stacklevel=2,
        )
    limit = _limit_for_model_path(model_path)
    if limit is None:
        return None

    n_rows, n_cols = X.shape[0], X.shape[1]
    rows_per_call = _rows_per_call(
        limit,
        n_cols,
        output_type,
        train_rows,
        inference_config,
        cached_fit=cached_fit,
    )
    if split:
        if n_cols > limit.max_cols:
            raise ValueError(
                f"The number of test columns ({n_cols}) exceeds the maximum of {limit.max_cols}."
            )
        if rows_per_call < 1:
            raise ValueError(
                "Not even one test row fits in a predict call: "
                f"{_unsplittable_reason(limit, n_cols, train_rows, inference_config)}"
            )
        return rows_per_call

    max_rows = _test_row_limit(limit, train_rows, inference_config)
    if n_rows > max_rows:
        raise ValueError(
            f"The number of test rows ({n_rows}) exceeds the maximum of {max_rows}. "
            "Split the test set across multiple calls to reduce the number of rows."
        )
    if n_cols > limit.max_cols:
        raise ValueError(
            f"The number of test columns ({n_cols}) exceeds the maximum of {limit.max_cols}."
        )
    n_cells = n_rows * n_cols
    if n_cells > limit.test_set_max_cells:
        raise ValueError(
            f"The number of test cells ({n_cells}) exceeds the maximum of {limit.test_set_max_cells}. "
            "Split the test set across multiple calls to reduce the number of cells."
        )
    if output_type == "full" and not split_full_output:
        if n_rows > limit.test_set_max_rows_w_full_regression_output:
            raise ValueError(
                f"The number of test rows ({n_rows}) exceeds the maximum of {limit.test_set_max_rows_w_full_regression_output} "
                "for full regression output."
            )
    return rows_per_call


def _unsplittable_reason(
    limit: ModelLimit,
    n_cols: int,
    train_rows: int | None,
    inference_config: dict[str, Any] | None,
) -> str:
    """Which limit leaves no room for a single test row in a predict call."""
    if _test_row_limit(limit, train_rows, inference_config) < 1:
        return (
            f"the {train_rows} rows of the fitted training set exceed the "
            f"server's budget of {limit.predict_row_pairs_budget} training x test "
            "row pairs per call. Fit on fewer rows."
        )
    if n_cols > limit.test_set_max_cells:
        return (
            f"one row has {n_cols} cells, more than the maximum of "
            f"{limit.test_set_max_cells}."
        )
    return "the server allows no test rows for this output type."


def _test_set_chunks(
    X: Any,
    rows_per_call: int | None,
    group_col: str | list[str] | None,
    *,
    split: bool,
) -> list[np.ndarray] | None:
    """Split the rows of `X` into predict calls of at most `rows_per_call` rows.

    With `group_col`, the rows of a group stay in one call: a prediction may
    pool over the test rows of its group.

    Args:
        X: The test set.
        rows_per_call: The most rows one call accepts; None if unknown.
        group_col: The column(s) whose joint value is a row's group.
        split: Whether the caller sends several calls. A background
            prediction is one call, as a pending prediction holds one id.

    Returns:
        The positions of the rows of each call, or None if one call covers `X`.

    Raises:
        ValueError: If `X` needs several calls and `split` is False, or a group
            has more rows than one call accepts.
    """
    n_rows = X.shape[0]
    if rows_per_call is None or n_rows <= rows_per_call:
        return None
    if not split:
        raise ValueError(
            f"The {n_rows} test rows are too many for one background prediction, "
            f"which covers at most {rows_per_call} rows; use predict(), which "
            "splits them across several."
        )
    if group_col is None:
        return [
            np.arange(start, min(start + rows_per_call, n_rows))
            for start in range(0, n_rows, rows_per_call)
        ]

    group_cols = [group_col] if isinstance(group_col, str) else list(group_col)
    # Numbered in order of first appearance.
    group_of_row = (
        cast(pd.DataFrame, X)[group_cols]
        .groupby(group_cols, sort=False, dropna=False, observed=True)
        .ngroup()
        .to_numpy()
    )
    group_sizes = np.bincount(group_of_row)
    largest = int(group_sizes.argmax())
    if group_sizes[largest] > rows_per_call:
        first_row = int(np.flatnonzero(group_of_row == largest)[0])
        key = cast(pd.DataFrame, X)[group_cols].iloc[first_row].tolist()
        raise ValueError(
            f"The group {key if len(key) > 1 else key[0]!r} has "
            f"{group_sizes[largest]} test rows, but one predict call accepts at "
            f"most {rows_per_call}. The rows of a group are predicted in one "
            "call; predict fewer rows of that group."
        )

    call_of_group = np.empty(len(group_sizes), dtype=np.int64)
    call, filled = 0, 0
    for group, size in enumerate(group_sizes):
        if filled + size > rows_per_call:
            call, filled = call + 1, 0
        call_of_group[group] = call
        filled += size
    call_of_row = call_of_group[group_of_row]
    rows_by_call = np.argsort(call_of_row, kind="stable")
    return np.split(rows_by_call, np.cumsum(np.bincount(call_of_row))[:-1])


def _take_rows(X: Any, rows: np.ndarray) -> Any:
    """Return the rows of `X` at `rows`, keeping its container type."""
    if rows[-1] - rows[0] + 1 == len(rows):
        # Contiguous: a slice, which a tensor and a view-friendly array take as is.
        start, stop = int(rows[0]), int(rows[-1]) + 1
        return X.iloc[start:stop] if isinstance(X, pd.DataFrame) else X[start:stop]
    return X.iloc[rows] if isinstance(X, pd.DataFrame) else X[rows]


def _merge_predictions(
    parts: list[Any], output_type: str, chunks: list[np.ndarray]
) -> Any:
    """Stitch the predictions of each call back into those of the whole test set.

    Args:
        parts: The prediction of each call, in the order of `chunks`.
        output_type: The output the prediction is asked for.
        chunks: The positions in the test set of each call's rows.
    """
    order = np.argsort(np.concatenate(chunks), kind="stable")
    if isinstance(parts[0], dict):
        merged = _merge_full_outputs(parts)
        for key, axis in _FULL_OUTPUT_ROW_AXIS.items():
            if axis is not None and key in merged:
                merged[key] = np.take(merged[key], order, axis=axis)
        return merged
    arrays = [np.asarray(p) for p in parts]
    # Quantiles come as one row of values per quantile.
    axis = 1 if output_type == "quantiles" and arrays[0].ndim == 2 else 0
    return np.take(np.concatenate(arrays, axis=axis), order, axis=axis)


def _restore_masked_logits(logits: np.ndarray) -> np.ndarray:
    """Return `logits` with bars outside a row's support back at -inf.

    The response encoding carries no representation for -inf, so those bars
    arrive as null and land in the array as NaN.
    """
    logits = np.asarray(logits, dtype=float)
    return np.where(np.isnan(logits), -np.inf, logits)


# Axis along which each `output_type="full"` array runs over test rows. None
# marks a row-independent array: `borders` describes the histogram of the
# fitted target, so every chunk returns the same one.
_FULL_OUTPUT_ROW_AXIS: dict[str, int | None] = {
    "mean": 0,
    "median": 0,
    "mode": 0,
    "logits": 0,
    "quantiles": 1,
    "borders": None,
}


def _merge_full_outputs(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Stitch per-chunk full-output predictions back into one result."""
    unknown = sorted(set(parts[0]) - set(_FULL_OUTPUT_ROW_AXIS))
    if unknown:
        raise RuntimeError(
            f"Cannot combine the predictions of a split test set: the server "
            f"returned unrecognised field(s) {unknown}. Upgrade tabpfn-client, "
            f"or split the test set yourself and merge the results."
        )
    merged: dict[str, np.ndarray] = {}
    for key, axis in _FULL_OUTPUT_ROW_AXIS.items():
        if key not in parts[0]:
            continue
        merged[key] = (
            parts[0][key]
            if axis is None
            else np.concatenate([p[key] for p in parts], axis=axis)
        )
    return merged


@overload
def _clean_text_features(X: pd.DataFrame) -> pd.DataFrame: ...
@overload
def _clean_text_features(X: np.ndarray) -> np.ndarray: ...
def _clean_text_features(X):
    """Clean text features in the input data.

    Removes commas and collapses whitespace in text columns so the data
    serializes cleanly, and truncates text to 2500 characters. Numeric arrays
    are returned unchanged and torch tensors are converted to numpy.
    """
    # Convert numpy array to pandas DataFrame if necessary
    # not necessary if numpy array of numbers
    data = X
    if Tensor is not None and isinstance(data, Tensor):
        if data.requires_grad:
            data = data.detach()
        if data.is_cuda:
            data = data.cpu()

        data = data.numpy()

    if isinstance(data, np.ndarray):
        if np.issubdtype(data.dtype, np.number):
            return data
        else:
            df = pd.DataFrame(data.copy())
    else:
        df = data.copy()

    # limit to 2500 chars and remove commas for text features
    for col in df.columns:
        # Only object columns hold text. Other dtypes, such as periods, make
        # pd.to_numeric raise TypeError.
        if df[col].dtype != object:
            continue
        # check if we can't convert to float
        try:
            pd.to_numeric(df[col])
        except ValueError:
            df[col] = (
                df[col]
                .str.replace(",", "")
                .str.replace(r"\s+", " ", regex=True)
                .str.strip()
                .str.slice(0, 2500)
            )

    # Convert back to numpy if input was numpy (or tensor that was converted to numpy)
    if isinstance(data, np.ndarray):
        return df.to_numpy()
    return df


def _build_fit_task_config(tabpfn_config: TabPFNConfig) -> FitTaskConfig:
    """Wrap a classifier or regressor model config in its fit task config."""
    match tabpfn_config:
        case ClassifierTabPFNConfig():
            return ClassifierFitTaskConfig(
                tabpfn_config=tabpfn_config,
            )
        case RegressorTabPFNConfig():
            return RegressorFitTaskConfig(
                tabpfn_config=tabpfn_config,
            )


def _build_tabpfn_systems(
    paper_version: bool, thinking_mode: bool
) -> list[TabPFNSystem]:
    """Return the server-side systems to run for the given mode.

    Raises:
        ValueError: If both `paper_version` and `thinking_mode` are set.
    """
    if paper_version and thinking_mode:
        raise ValueError(
            "Paper version and thinking mode cannot be enabled at the same time"
        )
    if paper_version:
        return []
    if thinking_mode:
        return ["preprocessing", "text", "thinking"]
    return ["preprocessing", "text"]


def _validate_output_type(output_type: str, allowed: Any) -> None:
    """Check `output_type` against the `Literal` of the outputs an estimator predicts.

    Raises:
        ValueError: If `output_type` is not among them.
    """
    _validate_choice("output_type", output_type, allowed)


def _validate_choice(name: str, value: str, allowed: Any) -> None:
    """Check `value` against the `Literal` of the choices for argument `name`.

    Raises:
        ValueError: If `value` is not among them.
    """
    choices = get_args(allowed)
    if value not in choices:
        raise ValueError(
            f"{name} must be one of {', '.join(map(repr, choices))}, not {value!r}."
        )


def _validate_config_values(
    *,
    random_state: int | None,
    softmax_temperature: float | None,
) -> None:
    """Reject values the server refuses, before the upload.

    Raises:
        ValueError: If `random_state` is negative or `softmax_temperature` is not
            positive and finite.
    """
    if random_state is not None and random_state < 0:
        raise ValueError(
            f"random_state must be a non-negative integer or None, not {random_state}."
        )
    if softmax_temperature is not None and not (
        np.isfinite(softmax_temperature) and softmax_temperature > 0
    ):
        raise ValueError(
            "softmax_temperature must be a positive, finite number or None, "
            f"not {softmax_temperature}."
        )


def _validate_categorical_indices(indices: list[int], n_cols: int) -> None:
    """Reject column positions that are negative or past the last column of X.

    Raises:
        ValueError: If an entry of `indices` is not a column position of X.
    """
    negative = [i for i in indices if i < 0]
    if negative:
        raise ValueError(
            "categorical_features_indices must hold non-negative column positions, "
            f"got {negative}."
        )
    out_of_range = [i for i in indices if i >= n_cols]
    if out_of_range:
        raise ValueError(
            "categorical_features_indices must be below the number of columns in X "
            f"({n_cols}), got {out_of_range}."
        )


def _resolve_thinking_mode(enabled: bool, effort: str | None = None) -> bool:
    """Return whether thinking is enabled, either explicitly or by setting an effort."""
    # To honour previous contract, setting effort alone is enough to enable thinking.
    if enabled:
        return True
    if effort:
        return True
    return False


def _validate_fit_mode(fit_mode: str | None, *, thinking: bool) -> None:
    """Reject a fit mode thinking does not run with, before the upload.

    Raises:
        ValueError: If `fit_mode="fit_with_cache"` is combined with thinking mode.
    """
    if thinking and fit_mode == "fit_with_cache":
        raise ValueError(
            'fit_mode="fit_with_cache" is not compatible with thinking mode. '
            "Disable thinking mode or use another fit_mode."
        )


def _fit_api_mode(api_mode: ApiMode, *, submit: bool, thinking: bool) -> ApiMode:
    """Return the mode a fit runs in, for `fit()` or, with `submit`, `submit_fit()`.

    Raises:
        ValueError: If `api_mode` is not a valid mode.
    """
    # Checked on every path, so that an invalid mode fails before any upload,
    # not at the first predict() after a billed fit.
    api_mode = ApiMode(api_mode)
    # Only an ASYNC fit is accepted before it runs, as submit needs. A thinking
    # fit can take most of an hour, too long to hold one request open for.
    if submit or thinking:
        return ApiMode.ASYNC
    return api_mode


def _build_thinking_config(
    X: pd.DataFrame | np.ndarray,
    *,
    enabled: bool,
    model_path: str | None = None,
    effort: str | None = None,
    timeout_secs: float | None = None,
    metric: str | None = None,
    group_col: str | list[str] | None = None,
    time_col: str | None = None,
    group_time_col: str | None = None,
) -> ThinkingConfig | None:
    """Validate the group columns and build the thinking config, or None if disabled."""
    validate_group_columns(
        X,
        enabled=enabled,
        group_col=group_col,
        time_col=time_col,
        group_time_col=group_time_col,
    )
    if not enabled:
        return None
    if timeout_secs is not None:
        _validate_thinking_timeout(timeout_secs, effort=effort, model_path=model_path)
    return ThinkingConfig(
        effort=effort,
        timeout_secs=timeout_secs,
        metric=metric,
        group_col=group_col,
        time_col=time_col,
        group_time_col=group_time_col,
    )


def _validate_thinking_timeout(
    timeout_secs: float, *, effort: str | None, model_path: str | None
) -> None:
    """Reject a `thinking_timeout_s` above the server's limit before the upload.

    The limit is the effort level's when the server reports one, else the longest
    any fit takes. Servers that report neither still reject a too-large value when
    the fit arrives.
    """
    settings = ServiceClient.get_settings()
    if settings is None:
        return
    level_cap = _thinking_level_timeout_cap(
        settings, effort=effort, model_path=model_path
    )
    if level_cap is not None:
        if timeout_secs > level_cap:
            raise ValueError(
                f"thinking_timeout_s={timeout_secs:g} exceeds the maximum of "
                f"{level_cap:g} seconds for thinking_effort={effort!r}."
            )
        return
    max_timeout = settings.thinking_max_timeout_secs
    if max_timeout is not None and timeout_secs > max_timeout:
        raise ValueError(
            f"thinking_timeout_s={timeout_secs:g} exceeds the maximum of "
            f"{max_timeout:g} seconds."
        )


def _thinking_level_timeout_cap(
    settings: GetSettingsResponse, *, effort: str | None, model_path: str | None
) -> float | None:
    """The longest timeout the server takes at `effort` for this fit, if it says."""
    if effort is None:
        return None
    limit = _thinking_limit(settings, model_path)
    if limit is None or limit.max_timeout_secs is None:
        return None
    return limit.max_timeout_secs.get(effort)


def _thinking_limit(
    settings: GetSettingsResponse | None, model_path: str | None
) -> ThinkingLimit | None:
    """The server's limits for a thinking fit of `model_path`, if it advertises them."""
    if settings is None or settings.thinking_model_limits is None:
        return None
    version = (
        settings.thinking_default_model_version
        if model_path is None or model_path in _AUTO_MODEL_PATH_ALIASES
        else model_version_from_path(model_path, settings.thinking_model_limits)
    )
    if version is None:
        return None
    return settings.thinking_model_limits.get(version)


def _cv_fold_ids(
    cv: Any,
    X: Any,
    y: Any,
    groups: Any,
    *,
    classifier: bool,
) -> list[int]:
    """Turn the splits of `cv` into one fold id per row, as the server takes them.

    Fold `k` is the `k`-th split's test set; a row in no test set is `-1`, and
    trains every fold. The server trains each fold on every row outside its
    test set, so a split whose train set is anything else is rejected rather
    than run on different rows.

    Raises:
        ValueError: If `cv` yields no split, a test set is empty, out of
            range or overlaps another, or a train set is not every row outside
            its test set.
    """
    n_rows = X.shape[0]
    splitter = cast(Any, check_cv(cv, y, classifier=classifier))
    splits = [
        (_split_indices(train, n_rows), _split_indices(test, n_rows))
        for train, test in splitter.split(X, y, groups)
    ]
    if not splits:
        raise ValueError("cv yields no splits.")
    fold_ids = np.full(n_rows, -1, dtype=np.int64)
    for fold, (_, test) in enumerate(splits):
        if test.size == 0:
            raise ValueError(f"Split {fold} has an empty test set.")
        if np.unique(test).size != test.size or (fold_ids[test] != -1).any():
            raise ValueError(
                "cross_val_predict only works for partitions: every row may be "
                "in at most one test set."
            )
        fold_ids[test] = fold
    for fold, (train, _) in enumerate(splits):
        if not np.array_equal(np.unique(train), np.flatnonzero(fold_ids != fold)):
            raise ValueError(
                f"Split {fold} does not train on every row outside its test set. "
                "The server trains each fold on all other rows, so splitters "
                "such as TimeSeriesSplit are not supported."
            )
        if train.size == 0:
            raise ValueError(f"Split {fold} has an empty train set.")
    return fold_ids.tolist()


# The per-split arguments of `cross_val_predict_splits()` a split may bring.
_SPLIT_ARGUMENTS = (
    "categorical_features_indices",
    "sample_weight",
    "label_reliability",
)


def _unpack_split(index: int, split: Any) -> tuple[Any, Any, Any, Mapping[str, Any]]:
    """A split's `X_train`, `y_train`, `X_test`, and its own per-split arguments.

    Raises:
        ValueError: If the split is not three or four elements, or its fourth
            is not a mapping of per-split arguments.
    """
    split = tuple(split)
    if len(split) not in (3, 4):
        raise ValueError(
            f"Split {index} has {len(split)} elements: give (X_train, y_train, "
            "X_test) or (X_train, y_train, X_test, arguments)."
        )
    own = split[3] if len(split) == 4 else None
    own = {} if own is None else own
    if not isinstance(own, Mapping) or set(own) - set(_SPLIT_ARGUMENTS):
        raise ValueError(
            f"Split {index}'s fourth element must be a mapping of "
            f"{', '.join(f'`{name}`' for name in _SPLIT_ARGUMENTS)}."
        )
    return split[0], split[1], split[2], own


def _split_value(
    name: str, values: list[Any] | None, index: int, weights: Mapping[str, Any]
) -> Any:
    """A split's `name`: its own, or its entry of the argument `values`.

    Raises:
        ValueError: If the split has both.
    """
    listed = values[index] if values is not None and index < len(values) else None
    own = weights.get(name)
    if own is not None and listed is not None:
        raise ValueError(
            f"Split {index} has `{name}` of its own and in the `{name}` "
            "argument: give it once."
        )
    return own if own is not None else listed


def _per_split(name: str, values: list[Any] | None, n_splits: int) -> list[Any]:
    """A per-split argument as one entry per split, None for each when absent.

    Raises:
        ValueError: If `values` is not one entry per split.
    """
    if values is None:
        return [None] * n_splits
    values = list(values)
    if len(values) != n_splits:
        raise ValueError(
            f"`{name}` has {len(values)} entries for {n_splits} splits: give one "
            "per split, None for a split without."
        )
    return values


def _split_upload(
    index: int, X_train: Any, y_train: Any, X_test: Any
) -> tuple[Any, np.ndarray, int]:
    """A split as the server takes it: the training rows, then the test rows.

    The test rows' targets are never used; they repeat the first training
    label, so they add no class and keep the targets' dtype.

    Raises:
        ValueError: If `X_test` has no row, other columns than `X_train`, or a
            column whose values would change the kind of the training column
            once the two are joined.
    """
    train = X_train if isinstance(X_train, pd.DataFrame) else pd.DataFrame(X_train)
    if isinstance(X_test, pd.DataFrame):
        test = X_test
    else:
        test = pd.DataFrame(X_test)
        if test.shape[1] == train.shape[1]:
            test.columns = train.columns
    if len(test) == 0:
        raise ValueError(f"Split {index} has no test rows.")
    if list(train.columns) != list(test.columns):
        raise ValueError(
            f"Split {index}'s X_test has the columns {list(test.columns)}, "
            f"not those of its X_train, {list(train.columns)}."
        )
    X = pd.concat([train, test], ignore_index=True)
    changed = [
        column
        for column in train.columns
        if X[column].dtype != train[column].dtype
        and not (
            pd.api.types.is_numeric_dtype(train[column])
            and pd.api.types.is_numeric_dtype(X[column])
        )
    ]
    if changed:
        raise ValueError(
            f"Split {index}'s X_test changes the type of the columns {changed} "
            "once joined to its X_train: give both the same dtypes (for a "
            "categorical column, the same categories)."
        )
    y = column_or_1d(y_train)
    y = np.concatenate([y, np.repeat(y[:1], len(test))])
    return _clean_text_features(X), y, len(test)


def _pending_predictions(
    result: GetCrossValidateResultResponse,
    pending: _PendingCrossValPredict,
    client_options: ClientOptions,
) -> np.ndarray | list[np.ndarray]:
    """The predictions of a completed job, in the form its method returns.

    Raises:
        RuntimeError: If the job's prediction files do not match its splits.
    """
    if pending.split_rows is None:
        return _cross_val_predictions(result, pending, client_options)
    urls = result.split_urls or []
    if len(urls) != len(pending.split_rows):
        raise RuntimeError(
            f"Cross-validation job {result.cv_job_id} sent {len(urls)} "
            f"prediction files for {len(pending.split_rows)} splits."
        )
    frames = InferenceClient.download_cross_validate_predictions(urls, client_options)
    return [
        _split_predictions(frame, n_rows, result, pending.classes, pending.method)
        for frame, n_rows in zip(frames, pending.split_rows)
    ]


def _split_predictions(
    frame: pd.DataFrame,
    n_rows: int,
    result: GetCrossValidateResultResponse,
    classes: np.ndarray | None,
    method: str,
) -> np.ndarray:
    """One split's predictions, in the order of its test rows.

    Raises:
        RuntimeError: If the file does not hold every test row once, or lacks
            the columns the request asked for.
    """
    frame = frame.sort_values("row")
    if frame["row"].tolist() != list(range(n_rows)):
        raise RuntimeError(
            f"Cross-validation job {result.cv_job_id} sent {len(frame)} predictions "
            f"for a split of {n_rows} test rows."
        )
    if classes is None:
        if "prediction" not in frame.columns:
            raise RuntimeError(
                f"Cross-validation job {result.cv_job_id} sent the columns "
                f"{list(frame.columns)}, without `prediction`."
            )
        return frame["prediction"].to_numpy(dtype=float)
    served = result.classes or []
    columns = [f"proba_{c}" for c in served]
    if not columns or any(c not in frame.columns for c in columns):
        raise RuntimeError(
            f"Cross-validation job {result.cv_job_id} sent the columns "
            f"{list(frame.columns)} for the classes {served}."
        )
    probas = frame[columns].to_numpy(dtype=float)
    if method == "predict_proba":
        return probas
    # The server's classes come back through JSON; the targets' own values keep
    # their dtype.
    same_classes = [str(c) for c in served] == [str(c) for c in classes]
    labels = classes if same_classes else np.asarray(served)
    return labels[np.argmax(probas, axis=1)]


def _split_indices(indices: Any, n_rows: int) -> np.ndarray:
    """The row positions of a train or test set: indices, or a boolean mask.

    Raises:
        ValueError: If an index is out of range.
    """
    indices = np.asarray(indices)
    if indices.dtype == bool:
        return np.flatnonzero(indices)
    indices = indices.astype(np.int64, copy=False)
    if indices.size and (indices.min() < 0 or indices.max() >= n_rows):
        raise ValueError(f"A split has an index outside the {n_rows} rows of X.")
    return indices


def _cross_val_predictions(
    result: GetCrossValidateResultResponse,
    pending: _PendingCrossValPredict,
    client_options: ClientOptions,
) -> np.ndarray:
    """Download the predictions of a completed job, in train set row order.

    Rows the job did not predict are NaN.

    Raises:
        RuntimeError: If the job's predictions are not one file, or lack the
            columns the request asked for.
    """
    urls = result.oof_urls or []
    if len(urls) != 1:
        raise RuntimeError(
            f"Cross-validation job {result.cv_job_id} sent {len(urls)} prediction "
            "files for one repeat."
        )
    (frame,) = InferenceClient.download_cross_validate_predictions(urls, client_options)
    rows = frame["row"].to_numpy(dtype=np.int64)

    if pending.classes is None:
        if "prediction" not in frame.columns:
            raise RuntimeError(
                f"Cross-validation job {result.cv_job_id} sent the columns "
                f"{list(frame.columns)}, without `prediction`."
            )
        predictions = np.full(pending.n_rows, np.nan)
        predictions[rows] = frame["prediction"].to_numpy(dtype=float)
        return predictions

    classes = result.classes or []
    columns = [f"proba_{c}" for c in classes]
    if not columns or any(c not in frame.columns for c in columns):
        raise RuntimeError(
            f"Cross-validation job {result.cv_job_id} sent the columns "
            f"{list(frame.columns)} for the classes {classes}."
        )
    probas = np.full((pending.n_rows, len(columns)), np.nan)
    probas[rows] = frame[columns].to_numpy(dtype=float)
    if pending.method == "predict_proba":
        return probas

    # The server's classes come back through JSON; the targets' own values keep
    # their dtype.
    same_classes = [str(c) for c in classes] == [str(c) for c in pending.classes]
    labels = pending.classes if same_classes else np.asarray(classes)
    predicted = cast("np.ndarray", ~np.isnan(probas).any(axis=1))
    output = labels[np.argmax(np.where(predicted[:, None], probas, 0.0), axis=1)]
    if predicted.all():
        return output
    output = output.astype(float if np.issubdtype(output.dtype, np.number) else object)
    output[~predicted] = np.nan
    return output
