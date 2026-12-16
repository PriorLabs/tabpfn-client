#  Copyright (c) Prior Labs GmbH 2026.
#  Licensed under the Apache License, Version 2.0
"""`cross_val_predict()`, `submit_cross_val_predict()` and
`wait_for_cross_val_predict()`: out-of-fold predictions from one server-side
cross-validation job.

The estimator tests patch `init` and the `InferenceClient` boundary. The
`ServiceClient` tests run the real HTTP layer against a mocked server.
"""

from __future__ import annotations

import io
import json
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch
from uuid import UUID

import httpx
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    ShuffleSplit,
    StratifiedKFold,
    TimeSeriesSplit,
)
from sklearn.utils.validation import check_is_fitted

from tabpfn_client import CrossValidateFailedError
from tabpfn_client.api_models import (
    ClassifierConfig,
    GetCrossValidateResultResponse,
    RegressorConfig,
)
from tabpfn_client.client import ResolvedAsyncSettings, ServiceClient, _fold_sizes
from tabpfn_client.config import Config
from tabpfn_client.estimator import (
    TabPFNClassifier,
    TabPFNRegressor,
    _cv_fold_ids,
)
from tabpfn_client.models import ApiMode, ClientOptions
from tabpfn_client.options import Options
from tabpfn_client.service_wrapper import InferenceClient
from tests.mock_tabpfn_server import MockTabPFNServer
from tests.unit.test_client import _FakeTime

CV_JOB_ID = UUID("00000000-0000-0000-0000-0000000000c1")
NEW_CV_JOB_ID = UUID("00000000-0000-0000-0000-0000000000c2")
FIT_ID = UUID("00000000-0000-0000-0000-000000000abc")
OOF_URL = "https://storage.example/oof_r0.parquet"

N_ROWS = 12
X = np.arange(N_ROWS * 2, dtype=float).reshape(N_ROWS, 2)
CLASSES = np.array(["a", "b", "c"])
Y_CLASSES = CLASSES[np.arange(N_ROWS) % 3]
Y_REGRESSION = np.arange(N_ROWS, dtype=float)


def _completed(cv_job_id: UUID = CV_JOB_ID, **fields: Any) -> Any:
    return GetCrossValidateResultResponse(
        cv_job_id=cv_job_id, status="completed", oof_urls=[OOF_URL], **fields
    )


def _pending(cv_job_id: UUID = CV_JOB_ID) -> Any:
    return GetCrossValidateResultResponse(
        cv_job_id=cv_job_id, status="pending", retry_in_secs=2.0
    )


def _oof_frame(fold_ids: list[int], classes: list[Any] | None) -> pd.DataFrame:
    """What the server writes: every row, the ones in no test fold null.

    A classifier's row `r` is most likely class `r % 3`; a regressor predicts
    `10 * r`.
    """
    rows = np.arange(len(fold_ids))
    held_out = np.asarray(fold_ids) == -1
    frame = pd.DataFrame({"row": rows})
    if classes is None:
        frame["prediction"] = np.where(held_out, np.nan, 10.0 * rows)
        return frame
    for k, label in enumerate(classes):
        proba = np.where(rows % 3 == k, 0.8, 0.1)
        frame[f"proba_{label}"] = np.where(held_out, np.nan, proba)
    # The server's row order is not the train set's.
    return frame.iloc[::-1].reset_index(drop=True)


def _pending_id(model: Any) -> UUID | None:
    """The id of the cross-validation the model holds, or None."""
    pending = model._pending_cross_val_predict
    return None if pending is None else pending.cv_job_id


@contextmanager
def _offline_server(
    *,
    first: str = "completed",
    wait_outcome: BaseException | None = None,
    download_outcome: BaseException | None = None,
    classes: list[Any] = list(CLASSES),
) -> Generator[SimpleNamespace]:
    """Run the estimators with no network: no auth, mocked inference.

    The server answers a cross-validation `first` (completed or pending), as
    `CV_JOB_ID`; waiting for it raises `wait_outcome`, or finds it completed.
    The first download of the predictions raises `download_outcome`.
    A classification job reports `classes`. The predictions follow
    `_oof_frame` for the fold ids it was sent.
    """
    use_server_before = Config.use_server
    Config.use_server = True
    sent: dict[str, Any] = {}

    def job_classes() -> list[Any] | None:
        is_classifier = isinstance(sent["task_config"], ClassifierConfig)
        return classes if is_classifier else None

    def cross_validate(X: Any, y: Any, **kwargs: Any) -> Any:
        sent.update(kwargs, X=X, y=y)
        return _pending() if first == "pending" else _completed(classes=job_classes())

    def wait_for_cross_validate(cv_job_id: UUID, **kwargs: Any) -> Any:
        if wait_outcome is not None:
            raise wait_outcome
        return _completed(classes=job_classes())

    failures = [download_outcome] if download_outcome is not None else []

    def download(urls: list[str], client_options: Any = None) -> list[pd.DataFrame]:
        assert urls == [OOF_URL]
        if failures:
            raise failures.pop()
        return [_oof_frame(sent["fold_ids"][0], job_classes())]

    try:
        with (
            patch("tabpfn_client.estimator.init") as init_,
            patch.object(ServiceClient, "get_settings", return_value=None),
            patch.object(
                InferenceClient, "cross_validate", side_effect=cross_validate
            ) as cv,
            patch.object(
                InferenceClient,
                "wait_for_cross_validate",
                side_effect=wait_for_cross_validate,
            ) as wait,
            patch.object(
                InferenceClient,
                "download_cross_validate_predictions",
                side_effect=download,
            ),
        ):
            yield SimpleNamespace(init=init_, cv=cv, wait=wait, sent=sent)
    finally:
        Config.use_server = use_server_before


class TestFoldIds:
    def test_an_int_is_a_stratified_k_fold_for_a_classifier(self):
        fold_ids = _cv_fold_ids(3, X, Y_CLASSES, None, classifier=True)
        expected = np.full(N_ROWS, -1)
        for fold, (_, test) in enumerate(StratifiedKFold(3).split(X, Y_CLASSES)):
            expected[test] = fold
        assert fold_ids == expected.tolist()

    def test_an_int_is_a_k_fold_for_a_regressor(self):
        fold_ids = _cv_fold_ids(4, X, Y_REGRESSION, None, classifier=False)
        assert fold_ids == np.repeat(np.arange(4), 3).tolist()

    def test_a_splitter_gets_the_groups(self):
        groups = np.arange(N_ROWS) // 4
        fold_ids = _cv_fold_ids(
            GroupKFold(3), X, Y_REGRESSION, groups, classifier=False
        )
        # Every group is one fold.
        assert len({fold_ids[i] for i in range(0, 4)}) == 1
        assert len(set(fold_ids)) == 3

    def test_rows_in_no_test_set_are_minus_one(self):
        rows = np.arange(N_ROWS)
        splits = [
            (rows[2:], rows[:2]),
            (np.concatenate([rows[:2], rows[4:]]), rows[2:4]),
        ]
        fold_ids = _cv_fold_ids(splits, X, Y_REGRESSION, None, classifier=False)
        assert fold_ids == [0, 0, 1, 1] + [-1] * (N_ROWS - 4)

    @pytest.mark.parametrize(
        "cv",
        [
            ShuffleSplit(n_splits=3, test_size=0.5, random_state=0),
            [(np.arange(6, 12), np.arange(6)), (np.arange(3, 12), np.arange(3))],
        ],
        ids=["shuffle_split", "overlapping_pairs"],
    )
    def test_overlapping_test_sets_are_rejected(self, cv):
        with pytest.raises(ValueError, match="partitions"):
            _cv_fold_ids(cv, X, Y_REGRESSION, None, classifier=False)

    def test_a_split_that_trains_on_fewer_rows_is_rejected(self):
        with pytest.raises(ValueError, match="TimeSeriesSplit"):
            _cv_fold_ids(TimeSeriesSplit(3), X, Y_REGRESSION, None, classifier=False)

    def test_an_index_out_of_range_is_rejected(self):
        splits = [(np.arange(N_ROWS - 1), np.array([N_ROWS]))]
        with pytest.raises(ValueError, match="outside"):
            _cv_fold_ids(splits, X, Y_REGRESSION, None, classifier=False)

    def test_a_single_fold_over_every_row_is_rejected(self):
        splits = [(np.array([], dtype=int), np.arange(N_ROWS))]
        with pytest.raises(ValueError, match="empty train set"):
            _cv_fold_ids(splits, X, Y_REGRESSION, None, classifier=False)


class TestClassifier:
    def test_predict_proba_orders_rows_and_classes(self):
        with _offline_server() as server:
            probas = TabPFNClassifier().cross_val_predict(
                X, Y_CLASSES, cv=3, method="predict_proba"
            )
        assert probas.shape == (N_ROWS, 3)
        assert (probas.argmax(axis=1) == np.arange(N_ROWS) % 3).all()
        sent = server.sent
        assert sent["task_config"].predict_params.output_type == "probas"
        assert sent["tabpfn_systems"] == ["preprocessing", "text"]
        assert len(sent["fold_ids"]) == 1
        assert len(sent["fold_ids"][0]) == N_ROWS

    def test_predict_returns_the_labels_of_the_targets(self):
        with _offline_server():
            labels = TabPFNClassifier().cross_val_predict(X, Y_CLASSES, cv=3)
        assert labels.tolist() == Y_CLASSES.tolist()

    @pytest.mark.parametrize(
        "method", ["cross_val_predict", "submit_cross_val_predict"]
    )
    def test_the_weights_are_sent_with_the_train_set(self, method):
        weights = np.linspace(0.0, 1.0, N_ROWS)
        with _offline_server() as server:
            getattr(TabPFNRegressor(), method)(
                X,
                Y_REGRESSION,
                cv=3,
                sample_weight=weights + 1,
                label_reliability=weights,
            )
        pd.testing.assert_frame_equal(
            server.sent["row_weights"],
            pd.DataFrame({"sample_weight": weights + 1, "label_reliability": weights}),
        )

    def test_bad_weights_raise_before_any_request(self):
        with _offline_server() as server:
            with pytest.raises(ValueError, match="negative"):
                TabPFNClassifier().cross_val_predict(
                    X, Y_CLASSES, cv=3, sample_weight=-np.ones(N_ROWS)
                )
        server.cv.assert_not_called()

    def test_rows_in_no_test_set_are_nan(self):
        rows = np.arange(N_ROWS)
        splits = [(rows[rows != 0], rows[:1]), (rows[rows != 1], rows[1:2])]
        with _offline_server():
            model = TabPFNClassifier()
            probas = model.cross_val_predict(
                X, Y_CLASSES, splits, method="predict_proba"
            )
            labels = model.cross_val_predict(X, Y_CLASSES, splits)
        assert not np.isnan(probas[:2]).any()
        assert np.isnan(probas[2:]).all()
        assert labels[:2].tolist() == ["a", "b"]
        assert all(pd.isna(label) for label in labels[2:])

    def test_numeric_labels_with_rows_in_no_test_set_are_float(self):
        y = np.arange(N_ROWS) % 3
        rows = np.arange(N_ROWS)
        splits = [(rows[rows != 0], rows[:1])]
        with _offline_server(classes=[0, 1, 2]):
            labels = TabPFNClassifier().cross_val_predict(X, y, splits)
        assert labels.dtype == float
        assert labels[0] == 0.0
        assert np.isnan(labels[1:]).all()

    def test_an_unknown_method_raises_before_any_request(self):
        with _offline_server() as server:
            with pytest.raises(ValueError, match="method"):
                TabPFNClassifier().cross_val_predict(
                    X, Y_CLASSES, method=cast(Any, "decision")
                )
        server.cv.assert_not_called()

    def test_a_categorical_index_past_the_last_column_raises_before_any_request(
        self,
    ):
        with _offline_server() as server:
            with pytest.raises(ValueError, match=r"columns in X \(2\)"):
                TabPFNClassifier(categorical_features_indices=[2]).cross_val_predict(
                    X, Y_CLASSES
                )
        server.cv.assert_not_called()

    def test_thinking_mode_raises_before_any_request(self):
        with _offline_server() as server:
            with pytest.raises(ValueError, match="thinking"):
                TabPFNClassifier(thinking_mode=True).cross_val_predict(X, Y_CLASSES)
        server.cv.assert_not_called()

    @pytest.mark.parametrize(
        ("X_cv", "match"),
        [
            (X, "must be a pandas DataFrame"),
            (pd.DataFrame(X, columns=pd.Index(["a", "b"])), "missing the columns"),
        ],
    )
    def test_an_invalid_group_col_raises_before_any_request(self, X_cv, match):
        with _offline_server() as server:
            with pytest.raises(ValueError, match=match):
                TabPFNClassifier(group_col="patient").cross_val_predict(X_cv, Y_CLASSES)
        server.cv.assert_not_called()

    def test_group_col_is_sent_in_the_tabpfn_config(self):
        X_groups = pd.DataFrame(X, columns=pd.Index(["a", "patient"]))
        with _offline_server() as server:
            TabPFNClassifier(group_col="patient").cross_val_predict(
                X_groups, Y_CLASSES, cv=3
            )
        task_config = server.cv.call_args.kwargs["task_config"]
        assert task_config.tabpfn_config.group_col == "patient"


class TestRegressor:
    @pytest.mark.parametrize("output_type", ["mean", "median", "mode"])
    def test_returns_the_predictions_in_row_order(self, output_type):
        with _offline_server() as server:
            predictions = TabPFNRegressor().cross_val_predict(
                X, Y_REGRESSION, cv=4, output_type=output_type
            )
        assert predictions.tolist() == (10.0 * np.arange(N_ROWS)).tolist()
        assert server.sent["task_config"].predict_params.output_type == output_type
        assert isinstance(server.sent["task_config"], RegressorConfig)

    def test_sends_one_k_fold_vector(self):
        with _offline_server() as server:
            TabPFNRegressor().cross_val_predict(X, Y_REGRESSION, cv=KFold(4))
        assert server.sent["fold_ids"] == [np.repeat(np.arange(4), 3).tolist()]

    def test_an_output_with_several_values_per_row_is_rejected(self):
        with _offline_server() as server:
            with pytest.raises(ValueError, match="output_type"):
                TabPFNRegressor().cross_val_predict(
                    X, Y_REGRESSION, output_type=cast(Any, "quantiles")
                )
        server.cv.assert_not_called()


class TestFittedState:
    @pytest.mark.parametrize(
        ("estimator_cls", "y"),
        [(TabPFNClassifier, Y_CLASSES), (TabPFNRegressor, Y_REGRESSION)],
        ids=["classifier", "regressor"],
    )
    def test_an_unfitted_model_stays_unfitted(self, estimator_cls, y):
        model = estimator_cls()
        with _offline_server():
            model.cross_val_predict(X, y, cv=3)
        with pytest.raises(NotFittedError):
            check_is_fitted(model)

    def test_a_fitted_model_keeps_its_fit(self):
        model = TabPFNClassifier()
        model.model_id_ = FIT_ID
        model.classes_ = np.array([0, 1])
        with _offline_server():
            model.cross_val_predict(X, Y_CLASSES, cv=3)
        assert model.model_id_ == FIT_ID
        assert model.classes_.tolist() == [0, 1]


class TestApiMode:
    @pytest.mark.parametrize("api_mode", list(ApiMode))
    def test_cross_val_predict_runs_in_the_api_mode(self, api_mode):
        with _offline_server() as server:
            TabPFNRegressor(api_mode=api_mode).cross_val_predict(X, Y_REGRESSION)
        assert server.sent["api_mode"] == api_mode
        assert server.sent["wait"] is False

    def test_submit_runs_as_a_background_job_whatever_the_api_mode(self):
        with _offline_server(first="pending") as server:
            TabPFNRegressor(api_mode=ApiMode.SYNC).submit_cross_val_predict(
                X, Y_REGRESSION
            )
        assert server.sent["api_mode"] == ApiMode.ASYNC

    def test_a_pending_answer_is_waited_for_after_the_server_hint(self):
        with _offline_server(first="pending") as server:
            predictions = TabPFNRegressor().cross_val_predict(X, Y_REGRESSION)
        assert predictions.tolist() == (10.0 * np.arange(N_ROWS)).tolist()
        assert server.wait.call_args.kwargs["first_poll_delay_secs"] == 2.0


class TestSubmitAndWait:
    def test_submit_holds_the_job_and_wait_returns_the_predictions(self):
        model = TabPFNClassifier()
        with _offline_server(first="pending") as server:
            assert model.submit_cross_val_predict(X, Y_CLASSES, cv=3) is model
            assert _pending_id(model) == CV_JOB_ID
            server.wait.assert_not_called()
            labels = model.wait_for_cross_val_predict()
        assert labels.tolist() == Y_CLASSES.tolist()
        assert model._pending_cross_val_predict is None

    def test_wait_without_a_pending_job_raises(self):
        with pytest.raises(RuntimeError, match="submit_cross_val_predict"):
            TabPFNRegressor().wait_for_cross_val_predict()

    def test_a_wait_that_stops_keeps_the_job_pending(self):
        model = TabPFNRegressor()
        with _offline_server(
            first="pending", wait_outcome=TimeoutError("late")
        ) as server:
            with pytest.raises(TimeoutError):
                model.cross_val_predict(X, Y_REGRESSION)
            assert _pending_id(model) == CV_JOB_ID
            server.wait.side_effect = None
            server.wait.return_value = _completed()
            assert len(model.wait_for_cross_val_predict()) == N_ROWS
        assert model._pending_cross_val_predict is None

    def test_a_failed_job_is_no_longer_pending(self):
        model = TabPFNRegressor()
        failure = CrossValidateFailedError("boom", cv_job_id=CV_JOB_ID)
        with _offline_server(first="pending", wait_outcome=failure):
            model.submit_cross_val_predict(X, Y_REGRESSION)
            with pytest.raises(CrossValidateFailedError):
                model.wait_for_cross_val_predict()
        assert model._pending_cross_val_predict is None

    def test_a_job_completed_on_submit_replaces_the_pending_job(self):
        model = TabPFNRegressor()
        with _offline_server(first="pending") as server:
            model.submit_cross_val_predict(X, Y_REGRESSION)
            server.cv.side_effect = None
            server.cv.return_value = _completed(NEW_CV_JOB_ID)
            assert len(model.cross_val_predict(X, Y_REGRESSION)) == N_ROWS
        assert model._pending_cross_val_predict is None

    def test_a_completed_job_whose_download_fails_stays_pending(self):
        model = TabPFNRegressor()
        with _offline_server(download_outcome=OSError("reset")) as server:
            with pytest.raises(OSError):
                model.cross_val_predict(X, Y_REGRESSION)
            assert _pending_id(model) == CV_JOB_ID
            server.wait.assert_not_called()
            assert len(model.wait_for_cross_val_predict()) == N_ROWS
        assert model._pending_cross_val_predict is None

    def test_a_new_submit_replaces_the_pending_job(self, caplog):
        model = TabPFNRegressor()
        with _offline_server(first="pending") as server:
            model.submit_cross_val_predict(X, Y_REGRESSION)
            server.cv.side_effect = None
            server.cv.return_value = _pending(NEW_CV_JOB_ID)
            with caplog.at_level("WARNING"):
                model.submit_cross_val_predict(X, Y_REGRESSION)
        assert _pending_id(model) == NEW_CV_JOB_ID
        assert str(CV_JOB_ID) in caplog.text


@pytest.fixture
def mock_server() -> Iterator[MockTabPFNServer]:
    with MockTabPFNServer() as server:
        yield server


def _parquet(frame: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    frame.to_parquet(buf, index=False)
    return buf.getvalue()


class TestFoldSizes:
    def test_counts_each_fold_per_repeat(self):
        assert _fold_sizes([[0, 1, 0, -1], [1, 1, 0, 0]], 4) == [[2, 1], [2, 2]]

    @pytest.mark.parametrize(
        "fold_ids",
        [
            [[0, 1, 0]],  # fewer ids than rows
            [[0, 2, 0, 2]],  # fold 1 is empty
            [[-1, -1, -1, -1]],  # no fold
            [[0, 1, -2, 0]],  # below -1
        ],
    )
    def test_unusable_fold_ids_are_rejected(self, fold_ids):
        with pytest.raises(ValueError):
            _fold_sizes(fold_ids, 4)


class _ServiceClientHarness:
    """The real HTTP layer against a mocked server, with no waiting or uploads."""

    UPLOAD_ID = "00000000-0000-0000-0000-000000000001"
    FOLD_IDS_UPLOAD_ID = "00000000-0000-0000-0000-000000000002"
    FOLD_IDS = [[0, 1, 0, 1, -1, 0]]

    def setup_method(self):
        ServiceClient.authorize("dummy_token")

    def teardown_method(self):
        ServiceClient.reset_authorization()

    @contextmanager
    def _patched(self) -> Generator[_FakeTime]:
        fake_time = _FakeTime()
        settings = ResolvedAsyncSettings(
            use_above_trainset_size_bytes=50 * 1024 * 1024, poll_timeout_secs=100.0
        )
        with (
            patch("tabpfn_client.client.time", fake_time),
            patch.object(ServiceClient, "get_settings", return_value=None),
            patch.object(
                ServiceClient, "_resolve_async_settings", return_value=settings
            ),
            patch.object(ServiceClient, "_upload_to_gcs"),
        ):
            yield fake_time

    def _route_upload(self, mock_server: MockTabPFNServer) -> None:
        assert mock_server.router is not None
        mock_server.router.post("/tabpfn/prepare_train_set_upload").respond(
            409,
            json={
                "message": "duplicate",
                "error_code": "DUPLICATE_TRAIN_SET_UPLOAD",
                "train_set_upload_id": self.UPLOAD_ID,
            },
        )
        mock_server.router.post("/tabpfn/prepare_fold_ids_upload").respond(
            200,
            json={
                "fold_ids_upload_id": self.FOLD_IDS_UPLOAD_ID,
                "fold_ids_info": {
                    "signed_urls": ["https://storage.test/folds"],
                    "expires_at": 0.0,
                    "required_headers": {},
                },
            },
        )


class TestServiceClient(_ServiceClientHarness):
    def _cross_validate(self, api_mode: ApiMode) -> Any:
        return ServiceClient.cross_validate(
            np.arange(12.0).reshape(6, 2),
            np.array([0, 1, 0, 1, 0, 1]),
            fold_ids=self.FOLD_IDS,
            task_config=ClassifierConfig(),
            tabpfn_systems=["preprocessing", "text"],
            api_mode=api_mode,
        )

    def test_sync_polls_a_pending_answer_until_it_completes(self, mock_server):
        self._route_upload(mock_server)
        assert mock_server.router is not None
        sync_route = mock_server.router.post("/tabpfn/cross_validate")
        sync_route.respond(
            200,
            content=b"  \n "
            + json.dumps(
                {"cv_job_id": str(CV_JOB_ID), "status": "pending", "retry_in_secs": 3}
            ).encode(),
            headers={"content-type": "application/json"},
        )
        result_route = mock_server.router.post("/tabpfn/get_cross_validate_result")
        result_route.side_effect = [
            httpx.Response(
                200,
                json={
                    "cv_job_id": str(CV_JOB_ID),
                    "status": "pending",
                    "retry_in_secs": 1.5,
                },
            ),
            httpx.Response(
                200,
                json={
                    "cv_job_id": str(CV_JOB_ID),
                    "status": "completed",
                    "oof_urls": [OOF_URL],
                    "classes": [0, 1],
                },
            ),
        ]
        with (
            self._patched() as fake_time,
            patch.object(ServiceClient, "_upload_to_gcs") as upload_to_gcs,
        ):
            result = self._cross_validate(ApiMode.SYNC)

        assert result.status == "completed"
        assert result.oof_urls == [OOF_URL]
        assert fake_time.sleeps == [3.0, 1.5]
        body = json.loads(sync_route.calls[0].request.content)
        assert body["train_set_upload_id"] == self.UPLOAD_ID
        assert body["fold_ids_upload_id"] == self.FOLD_IDS_UPLOAD_ID
        assert body["fold_sizes"] == [[3, 2]]
        assert "fold_ids" not in body
        (name, data, _), _ = upload_to_gcs.call_args
        assert name == "fold_ids"
        assert pd.read_parquet(io.BytesIO(data))["r0"].tolist() == self.FOLD_IDS[0]
        assert body["task_config"]["task"] == "classification"
        assert "splits" not in body
        polled = json.loads(result_route.calls[0].request.content)
        assert polled == {"cv_job_id": str(CV_JOB_ID)}

    def test_async_submits_a_job(self, mock_server):
        self._route_upload(mock_server)
        assert mock_server.router is not None
        submit_route = mock_server.router.post("/tabpfn/submit_cross_validate_job")
        submit_route.respond(200, json={"cv_job_id": str(CV_JOB_ID)})
        mock_server.router.post("/tabpfn/get_cross_validate_result").respond(
            200,
            json={
                "cv_job_id": str(CV_JOB_ID),
                "status": "completed",
                "oof_urls": [OOF_URL],
            },
        )
        with self._patched():
            result = self._cross_validate(ApiMode.ASYNC)
        assert result.status == "completed"
        assert submit_route.call_count == 1

    def test_a_failed_job_raises_with_its_reason(self, mock_server):
        assert mock_server.router is not None
        mock_server.router.post("/tabpfn/get_cross_validate_result").respond(
            200,
            json={
                "cv_job_id": str(CV_JOB_ID),
                "status": "failed",
                "error": "out of memory",
                "error_code": "GENERAL_ERROR",
            },
        )
        with self._patched(), pytest.raises(CrossValidateFailedError) as exc:
            ServiceClient.wait_for_cross_validate(CV_JOB_ID)
        assert "out of memory" in str(exc.value)
        assert exc.value.cv_job_id == CV_JOB_ID

    def test_an_unknown_job_raises(self, mock_server):
        assert mock_server.router is not None
        mock_server.router.post("/tabpfn/get_cross_validate_result").respond(
            404,
            json={
                "message": "Cross-validation job not found",
                "error_code": "NOT_FOUND",
            },
        )
        with (
            self._patched(),
            pytest.raises(CrossValidateFailedError, match="not found"),
        ):
            ServiceClient.wait_for_cross_validate(CV_JOB_ID)

    def test_a_rejected_request_raises_with_the_server_message(self, mock_server):
        self._route_upload(mock_server)
        assert mock_server.router is not None
        mock_server.router.post("/tabpfn/cross_validate").respond(
            422,
            json={
                "message": "A job has at most 100 splits over all repeats.",
                "error_code": "REQUEST_VALIDATION_ERROR",
            },
        )
        with self._patched(), pytest.raises(RuntimeError, match="at most 100 splits"):
            self._cross_validate(ApiMode.SYNC)

    def test_downloads_the_predictions_as_a_frame(self):
        frame = _oof_frame([0, 1, -1], ["a", "b"])
        response = httpx.Response(200, content=_parquet(frame))
        with patch.object(ServiceClient.storage_client, "get", return_value=response):
            (downloaded,) = ServiceClient.download_cross_validate_predictions(
                [OOF_URL], ClientOptions()
            )
        pd.testing.assert_frame_equal(downloaded, frame)

    def test_downloads_one_frame_per_repeat_in_order(self):
        frames = {f"{OOF_URL}?r={r}": _oof_frame([r, -1], ["a"]) for r in range(3)}

        def get(url: str, **kwargs: Any) -> httpx.Response:
            return httpx.Response(200, content=_parquet(frames[url]))

        with patch.object(ServiceClient.storage_client, "get", side_effect=get):
            downloaded = ServiceClient.download_cross_validate_predictions(
                list(frames), ClientOptions()
            )
        for got, expected in zip(downloaded, frames.values(), strict=True):
            pd.testing.assert_frame_equal(got, expected)


SPLIT_URL = "https://storage.example/split_{}.parquet"


def _split_frame(n_rows: int, classes: list[Any] | None, labels: Any) -> pd.DataFrame:
    """What the server writes for a split: its test rows, shuffled."""
    rows = np.arange(n_rows)[::-1]
    if classes is None:
        return pd.DataFrame({"row": rows, "prediction": rows.astype(float)})
    frame = pd.DataFrame({"row": rows})
    for c in classes:
        frame[f"proba_{c}"] = [float(labels[r] == c) for r in rows]
    return frame


@contextmanager
def _offline_splits_server(
    classes: list[Any] | None = list(CLASSES),
    *,
    first: str = "completed",
    wait_outcome: BaseException | None = None,
    labels: np.ndarray = Y_CLASSES,
) -> Generator[SimpleNamespace]:
    """Run `cross_val_predict_splits()` with no network.

    The server answers `first` (completed or pending); the first wait raises
    `wait_outcome`, later ones find the job completed. Each split's predictions
    put probability 1 on the label in `labels` at the test row's position; a
    regressor predicts the row's position.
    """
    use_server_before = Config.use_server
    Config.use_server = True
    sent: dict[str, Any] = {}

    def completed() -> Any:
        is_classifier = isinstance(sent["task_config"], ClassifierConfig)
        return GetCrossValidateResultResponse(
            cv_job_id=CV_JOB_ID,
            status="completed",
            split_urls=[SPLIT_URL.format(i) for i in range(len(sent["splits"]))],
            classes=classes if is_classifier else None,
        )

    def cross_validate_splits(splits: Any, **kwargs: Any) -> Any:
        # Taken one at a time, as the client does; a bad split raises here,
        # before anything is recorded as sent.
        taken = list(splits)
        weights = [split[3] if len(split) == 4 else None for split in taken]
        sent.update(
            kwargs,
            splits=[split[:3] for split in taken],
            row_weights=None if all(w is None for w in weights) else weights,
        )
        return _pending() if first == "pending" else completed()

    wait_failures = [wait_outcome] if wait_outcome is not None else []

    def wait_for_cross_validate(cv_job_id: UUID, **kwargs: Any) -> Any:
        if wait_failures:
            raise wait_failures.pop()
        return completed()

    def download(urls: list[str], client_options: Any = None) -> list[pd.DataFrame]:
        is_classifier = isinstance(sent["task_config"], ClassifierConfig)
        return [
            _split_frame(num_val_rows, classes if is_classifier else None, labels)
            for _, _, num_val_rows in sent["splits"]
        ]

    try:
        with (
            patch("tabpfn_client.estimator.init"),
            patch.object(ServiceClient, "get_settings", return_value=None),
            patch.object(
                InferenceClient,
                "cross_validate_splits",
                side_effect=cross_validate_splits,
            ),
            patch.object(
                InferenceClient,
                "wait_for_cross_validate",
                side_effect=wait_for_cross_validate,
            ),
            patch.object(
                InferenceClient,
                "download_cross_validate_predictions",
                side_effect=download,
            ),
        ):
            yield SimpleNamespace(sent=sent)
    finally:
        Config.use_server = use_server_before


def _splits(y: Any, n_test: tuple[int, ...] = (3, 4)) -> list[Any]:
    """Splits whose test rows are the first rows of X, of different lengths."""
    return [(X[n:], y[n:], X[:n]) for n in n_test]


class TestCrossValPredictSplits:
    def test_classifier_probas_follow_test_row_order(self):
        with _offline_splits_server() as server:
            outputs = TabPFNClassifier().cross_val_predict_splits(
                _splits(Y_CLASSES), method="predict_proba"
            )
        assert [o.shape for o in outputs] == [(3, 3), (4, 3)]
        for output in outputs:
            assert (output.argmax(axis=1) == np.arange(len(output)) % 3).all()
        assert server.sent["task_config"].predict_params.output_type == "probas"
        assert [num_val_rows for _, _, num_val_rows in server.sent["splits"]] == [
            3,
            4,
        ]

    def test_classifier_predict_returns_the_target_labels(self):
        with _offline_splits_server():
            outputs = TabPFNClassifier().cross_val_predict_splits(_splits(Y_CLASSES))
        assert [o.tolist() for o in outputs] == [
            Y_CLASSES[:3].tolist(),
            Y_CLASSES[:4].tolist(),
        ]

    def test_uploads_training_rows_then_test_rows(self):
        with _offline_splits_server() as server:
            TabPFNClassifier().cross_val_predict_splits(_splits(Y_CLASSES, (3,)))
        ((x_split, y_split, num_val_rows),) = server.sent["splits"]
        assert num_val_rows == 3
        np.testing.assert_array_equal(
            np.asarray(x_split), np.concatenate([X[3:], X[:3]])
        )
        # The test rows' targets repeat a training label: they add no class.
        assert y_split[:-3].tolist() == Y_CLASSES[3:].tolist()
        assert set(y_split[-3:]) == {Y_CLASSES[3]}

    def test_regressor_sends_the_output_type(self):
        with _offline_splits_server() as server:
            outputs = TabPFNRegressor().cross_val_predict_splits(
                _splits(Y_REGRESSION), output_type="median"
            )
        assert [o.tolist() for o in outputs] == [[0.0, 1.0, 2.0], [0.0, 1.0, 2.0, 3.0]]
        assert server.sent["task_config"].predict_params.output_type == "median"

    def test_passes_per_split_categorical_indices(self):
        with _offline_splits_server() as server:
            TabPFNRegressor().cross_val_predict_splits(
                _splits(Y_REGRESSION), categorical_features_indices=[[0], None]
            )
        assert server.sent["categorical_features_indices"] == [[0], None]

    def test_mismatched_test_columns_are_rejected(self):
        train = pd.DataFrame(X[3:], columns=pd.Index(["a", "b"]))
        test = pd.DataFrame(X[:3], columns=pd.Index(["a", "c"]))
        splits = [(train, Y_REGRESSION[3:], test)]
        with _offline_splits_server(), pytest.raises(ValueError, match="columns"):
            TabPFNRegressor().cross_val_predict_splits(splits)

    def test_a_timeout_holds_the_job_for_wait_for_cross_val_predict(self):
        model = TabPFNClassifier()
        with _offline_splits_server(first="pending", wait_outcome=TimeoutError()):
            with pytest.raises(TimeoutError):
                model.cross_val_predict_splits(
                    _splits(Y_CLASSES), method="predict_proba"
                )
            assert _pending_id(model) == CV_JOB_ID
            with pytest.raises(RuntimeError, match="splits"):
                model.wait_for_cross_val_predict()
            outputs = model.wait_for_cross_val_predict_splits()
        assert [o.shape for o in outputs] == [(3, 3), (4, 3)]
        assert _pending_id(model) is None

    def test_classes_span_every_split(self):
        # The first split trains on "a" and "b" only.
        y_first = np.where(Y_CLASSES == "c", "a", Y_CLASSES)
        splits = [(X[3:], y_first[3:], X[:3]), (X[4:], Y_CLASSES[4:], X[:4])]
        with _offline_splits_server():
            outputs = TabPFNClassifier().cross_val_predict_splits(
                splits, method="predict_proba"
            )
        assert [o.shape for o in outputs] == [(3, 3), (4, 3)]

    def test_server_classes_in_another_form_label_the_predictions(self):
        y = np.arange(N_ROWS) % 3
        served = ["0", "1", "2"]
        with _offline_splits_server(classes=served, labels=np.array(served)[y]):
            outputs = TabPFNClassifier().cross_val_predict_splits(_splits(y))
        assert [o.tolist() for o in outputs] == [[0, 1, 2], [0, 1, 2, 0]]

    def test_the_limits_apply_to_training_and_test_rows(self):
        with (
            _offline_splits_server(),
            patch("tabpfn_client.estimator.validate_train_set") as validate,
        ):
            TabPFNRegressor().cross_val_predict_splits(_splits(Y_REGRESSION, (3,)))
        ((x_checked, y_checked), _) = validate.call_args
        assert len(x_checked) == len(y_checked) == N_ROWS

    def test_an_array_x_test_takes_the_training_columns(self):
        train = pd.DataFrame(X[3:], columns=pd.Index(["a", "b"]))
        with _offline_splits_server() as server:
            TabPFNRegressor().cross_val_predict_splits(
                [(train, Y_REGRESSION[3:], X[:3])]
            )
        ((x_split, _, _),) = server.sent["splits"]
        assert list(x_split.columns) == ["a", "b"]

    def test_a_test_column_of_another_kind_is_rejected(self):
        train = pd.DataFrame({"a": pd.Categorical(["x", "y"] * 4)})
        test = pd.DataFrame({"a": pd.Categorical(["z", "x"])})
        with (
            _offline_splits_server(),
            pytest.raises(ValueError, match="changes the type"),
        ):
            TabPFNRegressor().cross_val_predict_splits(
                [(train, Y_REGRESSION[:8], test)]
            )

    def test_integer_training_and_float_test_columns_are_accepted(self):
        train = pd.DataFrame({"a": np.arange(8)})
        test = pd.DataFrame({"a": [0.5, 1.5]})
        with _offline_splits_server():
            (output,) = TabPFNRegressor().cross_val_predict_splits(
                [(train, Y_REGRESSION[:8], test)]
            )
        assert output.shape == (2,)

    def test_the_weights_are_sent_per_split(self):
        weights = np.linspace(0.0, 1.0, N_ROWS - 4)
        with _offline_splits_server() as server:
            TabPFNRegressor().cross_val_predict_splits(
                _splits(Y_REGRESSION),
                sample_weight=[None, weights + 1],
                label_reliability=[None, weights],
            )
        first, second = server.sent["row_weights"]
        assert first is None
        pd.testing.assert_frame_equal(
            second,
            pd.DataFrame({"sample_weight": weights + 1, "label_reliability": weights}),
        )

    def test_a_split_may_take_one_kind_of_weight(self):
        with _offline_splits_server() as server:
            TabPFNClassifier().cross_val_predict_splits(
                _splits(Y_CLASSES), sample_weight=[np.ones(N_ROWS - 3), None]
            )
        first, second = server.sent["row_weights"]
        assert list(first.columns) == ["sample_weight"]
        assert second is None

    def test_no_weights_send_none(self):
        with _offline_splits_server() as server:
            TabPFNRegressor().cross_val_predict_splits(
                _splits(Y_REGRESSION), sample_weight=[None, None]
            )
        assert server.sent["row_weights"] is None

    def test_without_weights_the_request_is_unchanged(self):
        with _offline_splits_server() as server:
            TabPFNRegressor().cross_val_predict_splits(_splits(Y_REGRESSION))
        assert server.sent["row_weights"] is None

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"sample_weight": [np.ones(N_ROWS - 3)]}, "2 splits"),
            ({"label_reliability": [None, None, None]}, "2 splits"),
            ({"sample_weight": [np.ones(N_ROWS), None]}, "Split 0.*one value per row"),
            ({"sample_weight": [None, -np.ones(N_ROWS - 4)]}, "Split 1.*negative"),
            ({"label_reliability": [np.full(N_ROWS - 3, 2.0), None]}, r"\[0, 1\]"),
            ({"sample_weight": [np.full(N_ROWS - 3, np.nan), None]}, "finite"),
        ],
    )
    def test_bad_weights_raise_before_any_request(self, kwargs, match):
        with _offline_splits_server() as server, pytest.raises(ValueError, match=match):
            TabPFNRegressor().cross_val_predict_splits(_splits(Y_REGRESSION), **kwargs)
        assert "splits" not in server.sent

    def test_a_generator_s_splits_are_let_go_as_they_are_taken(self):
        import gc
        import weakref

        held: list[weakref.ref] = []

        def splits() -> Iterator[Any]:
            for n in (3, 4, 5):
                gc.collect()
                # The earlier splits' frames are gone: only their uploads stay.
                assert all(ref() is None for ref in held)
                train = pd.DataFrame(X[n:])
                test = pd.DataFrame(X[:n])
                held.extend([weakref.ref(train), weakref.ref(test)])
                yield train, Y_REGRESSION[n:], test
                del train, test

        with _offline_splits_server() as server:
            outputs = TabPFNRegressor().cross_val_predict_splits(splits())
        assert [len(o) for o in outputs] == [3, 4, 5]
        assert [n for _, _, n in server.sent["splits"]] == [3, 4, 5]

    def test_a_split_may_bring_its_own_weights(self):
        weights = np.linspace(0.0, 1.0, N_ROWS - 4)
        x_first, y_first, test_first = _splits(Y_REGRESSION)[0]
        x_second, y_second, test_second = _splits(Y_REGRESSION)[1]
        splits = iter(
            [
                (x_first, y_first, test_first),
                (
                    x_second,
                    y_second,
                    test_second,
                    {"sample_weight": weights + 1, "label_reliability": weights},
                ),
            ]
        )
        with _offline_splits_server() as server:
            TabPFNRegressor().cross_val_predict_splits(splits)
        first, second = server.sent["row_weights"]
        assert first is None
        pd.testing.assert_frame_equal(
            second,
            pd.DataFrame({"sample_weight": weights + 1, "label_reliability": weights}),
        )

    @pytest.mark.parametrize(
        ("own", "kwargs", "match"),
        [
            (
                {"sample_weight": np.ones(N_ROWS - 3)},
                {"sample_weight": [np.ones(N_ROWS - 3), None]},
                "give it once",
            ),
            ({"weight": np.ones(N_ROWS - 3)}, {}, "mapping of"),
            ([1.0], {}, "mapping of"),
        ],
    )
    def test_bad_arguments_of_a_split_are_rejected(self, own, kwargs, match):
        (x, y, test), second = _splits(Y_REGRESSION)
        with _offline_splits_server() as server, pytest.raises(ValueError, match=match):
            TabPFNRegressor().cross_val_predict_splits(
                iter([(x, y, test, own), second]), **kwargs
            )
        assert "splits" not in server.sent

    def test_a_split_may_bring_its_own_categorical_indices(self):
        first, (x, y, test) = _splits(Y_REGRESSION)
        splits = iter([first, (x, y, test, {"categorical_features_indices": [1]})])
        with _offline_splits_server() as server:
            TabPFNRegressor().cross_val_predict_splits(splits)
        assert server.sent["categorical_features_indices"] == [None, [1]]

    @pytest.mark.parametrize(
        ("indices", "message"),
        [([-1], "non-negative column positions"), ([2], r"columns in X \(2\)")],
    )
    def test_a_split_categorical_index_off_its_columns_is_rejected(
        self, indices, message
    ):
        with (
            _offline_splits_server() as server,
            pytest.raises(ValueError, match=f"Split 1: .*{message}"),
        ):
            TabPFNRegressor().cross_val_predict_splits(
                _splits(Y_REGRESSION), categorical_features_indices=[[0], indices]
            )
        assert "splits" not in server.sent

    def test_weights_not_one_per_generated_split_are_rejected(self):
        with (
            _offline_splits_server() as server,
            pytest.raises(ValueError, match="2 splits"),
        ):
            TabPFNRegressor().cross_val_predict_splits(
                iter(_splits(Y_REGRESSION)), sample_weight=[np.ones(N_ROWS - 3)]
            )
        assert "splits" not in server.sent

    def test_classes_span_every_generated_split(self):
        y_first = np.where(Y_CLASSES == "c", "a", Y_CLASSES)
        splits = iter([(X[3:], y_first[3:], X[:3]), (X[4:], Y_CLASSES[4:], X[:4])])
        with _offline_splits_server():
            outputs = TabPFNClassifier().cross_val_predict_splits(
                splits, method="predict_proba"
            )
        assert [o.shape for o in outputs] == [(3, 3), (4, 3)]

    def test_no_generated_splits_are_rejected(self):
        with _offline_splits_server(), pytest.raises(ValueError, match="no splits"):
            TabPFNRegressor().cross_val_predict_splits(iter([]))

    def test_no_splits_are_rejected(self):
        with _offline_splits_server(), pytest.raises(ValueError, match="no splits"):
            TabPFNRegressor().cross_val_predict_splits([])

    def test_missing_rows_in_a_split_file_raise(self):
        with (
            _offline_splits_server(),
            patch.object(
                InferenceClient,
                "download_cross_validate_predictions",
                return_value=[_split_frame(2, None, None)],
            ),
            pytest.raises(RuntimeError, match="2 predictions"),
        ):
            TabPFNRegressor().cross_val_predict_splits(_splits(Y_REGRESSION, (3,)))


class TestServiceClientSplits(_ServiceClientHarness):
    def test_submits_one_upload_per_split(self, mock_server):
        assert mock_server.router is not None
        mock_server.router.post("/tabpfn/prepare_train_set_upload").respond(
            409,
            json={
                "message": "duplicate",
                "error_code": "DUPLICATE_TRAIN_SET_UPLOAD",
                "train_set_upload_id": self.UPLOAD_ID,
            },
        )
        submit_route = mock_server.router.post("/tabpfn/submit_cross_validate_job")
        submit_route.respond(200, json={"cv_job_id": str(CV_JOB_ID)})
        mock_server.router.post("/tabpfn/get_cross_validate_result").respond(
            200,
            json={
                "cv_job_id": str(CV_JOB_ID),
                "status": "completed",
                "split_urls": [SPLIT_URL.format(0), SPLIT_URL.format(1)],
            },
        )
        x = pd.DataFrame(np.arange(12.0).reshape(6, 2))
        y = np.array([0, 1, 0, 1, 0, 1])
        with self._patched():
            result = ServiceClient.cross_validate_splits(
                [(x, y, 2), (x, y, 3)],
                task_config=ClassifierConfig(),
                tabpfn_systems=["preprocessing", "text"],
                categorical_features_indices=[[1], None],
                api_mode=ApiMode.ASYNC,
            )
        assert result.split_urls == [SPLIT_URL.format(0), SPLIT_URL.format(1)]
        body = json.loads(submit_route.calls[0].request.content)
        assert body["splits"] == [
            {
                "train_set_upload_id": self.UPLOAD_ID,
                "num_val_rows": 2,
                "categorical_features_indices": [1],
            },
            {"train_set_upload_id": self.UPLOAD_ID, "num_val_rows": 3},
        ]
        assert "train_set_upload_id" not in body
        assert "fold_ids_upload_id" not in body

    def test_uploads_each_split_with_its_weights(self, mock_server):
        x = pd.DataFrame(np.arange(12.0).reshape(6, 2))
        y = np.array([0, 1, 0, 1, 0, 1])
        weights = pd.DataFrame({"sample_weight": [1.0, 2.0, 3.0, 4.0]})
        with (
            self._patched(),
            patch.object(
                ServiceClient,
                "_upload_train_set",
                side_effect=lambda *a, **k: UUID(self.UPLOAD_ID),
            ) as upload,
            patch.object(ServiceClient, "_run_cross_validate", return_value="result"),
        ):
            ServiceClient.cross_validate_splits(
                [(x, y, 2), (x, y, 3)],
                task_config=ClassifierConfig(),
                tabpfn_systems=["preprocessing"],
                row_weights=[weights, None],
            )
        sent = sorted(
            (call.kwargs["row_weights"] for call in upload.call_args_list),
            key=lambda w: w is not None,
        )
        assert sent[0] is None
        # The test rows carry a neutral weight; only the training rows' are fitted on.
        pd.testing.assert_frame_equal(
            sent[1],
            pd.DataFrame({"sample_weight": [1.0, 2.0, 3.0, 4.0, 1.0, 1.0]}),
        )

    @pytest.mark.parametrize(
        ("row_weights", "match"),
        [
            ([None], "1 entries for 2 splits"),
            ([pd.DataFrame({"sample_weight": [1.0] * 6}), None], "4 training rows"),
        ],
    )
    def test_weights_not_matching_the_splits_are_rejected(self, row_weights, match):
        x = pd.DataFrame(np.arange(12.0).reshape(6, 2))
        with pytest.raises(ValueError, match=match):
            ServiceClient.cross_validate_splits(
                [(x, np.zeros(6), 2), (x, np.zeros(6), 3)],
                task_config=RegressorConfig(),
                tabpfn_systems=["preprocessing"],
                row_weights=row_weights,
            )

    def test_a_split_is_taken_once_the_uploads_before_it_fit_the_buffer(self):
        x = pd.DataFrame(np.arange(12.0).reshape(6, 2))
        events: list[str] = []

        def splits() -> Iterator[Any]:
            for i in range(3):
                events.append(f"take {i}")
                yield x, np.zeros(6), 2

        def upload(*args: Any, **kwargs: Any) -> UUID:
            events.append("uploaded")
            return UUID(self.UPLOAD_ID)

        with (
            self._patched(),
            patch(
                "tabpfn_client.client.get_opts",
                return_value=Options(TABPFN_CLIENT_SPLIT_UPLOAD_BUFFER_BYTES=1),
            ),
            patch.object(ServiceClient, "_upload_train_set", side_effect=upload),
            patch.object(
                ServiceClient, "_run_cross_validate", return_value="result"
            ) as run,
        ):
            ServiceClient.cross_validate_splits(
                splits(),
                task_config=RegressorConfig(),
                tabpfn_systems=["preprocessing"],
            )
        # Every split is larger than the buffer, so each upload ends before the
        # next split is taken.
        assert events == [
            "take 0",
            "uploaded",
            "take 1",
            "uploaded",
            "take 2",
            "uploaded",
        ]
        (req,), _ = run.call_args
        assert [split.num_val_rows for split in req.splits] == [2, 2, 2]

    def test_a_finished_upload_frees_its_room_before_an_older_one_ends(self):
        import threading

        x = pd.DataFrame(np.arange(12.0).reshape(6, 2))
        first_may_end = threading.Event()
        taken: list[int] = []
        uploads = 0
        lock = threading.Lock()

        def splits() -> Iterator[Any]:
            for i in range(3):
                taken.append(i)
                if i == 2:
                    # Taken while the first upload is still running.
                    first_may_end.set()
                yield x, np.zeros(6), 2

        def upload(*args: Any, **kwargs: Any) -> UUID:
            nonlocal uploads
            with lock:
                uploads += 1
                mine = uploads
            if mine == 1:
                assert first_may_end.wait(5), "the third split was never taken"
            return UUID(self.UPLOAD_ID)

        with (
            self._patched(),
            patch(
                "tabpfn_client.client.get_opts",
                return_value=Options(TABPFN_CLIENT_MAX_THREAD_PER_UPLOAD=2),
            ),
            patch.object(ServiceClient, "_upload_train_set", side_effect=upload),
            patch.object(ServiceClient, "_run_cross_validate", return_value="result"),
        ):
            ServiceClient.cross_validate_splits(
                splits(),
                task_config=RegressorConfig(),
                tabpfn_systems=["preprocessing"],
            )
        assert taken == [0, 1, 2]

    def test_a_split_may_carry_its_weights(self):
        x = pd.DataFrame(np.arange(12.0).reshape(6, 2))
        weights = pd.DataFrame({"sample_weight": [1.0, 2.0, 3.0, 4.0]})
        with (
            self._patched(),
            patch.object(
                ServiceClient,
                "_upload_train_set",
                side_effect=lambda *a, **k: UUID(self.UPLOAD_ID),
            ) as upload,
            patch.object(ServiceClient, "_run_cross_validate", return_value="result"),
        ):
            ServiceClient.cross_validate_splits(
                iter([(x, np.zeros(6), 2, weights)]),
                task_config=RegressorConfig(),
                tabpfn_systems=["preprocessing"],
            )
        pd.testing.assert_frame_equal(
            upload.call_args.kwargs["row_weights"],
            pd.DataFrame({"sample_weight": [1.0, 2.0, 3.0, 4.0, 1.0, 1.0]}),
        )

    def test_weights_both_carried_and_listed_are_rejected(self):
        x = pd.DataFrame(np.arange(12.0).reshape(6, 2))
        weights = pd.DataFrame({"sample_weight": [1.0] * 4})
        with pytest.raises(ValueError, match="give them once"):
            ServiceClient.cross_validate_splits(
                [(x, np.zeros(6), 2, weights)],
                task_config=RegressorConfig(),
                tabpfn_systems=["preprocessing"],
                row_weights=[weights],
            )

    def test_categorical_indices_not_one_per_generated_split_are_rejected(self):
        x = pd.DataFrame(np.arange(12.0).reshape(6, 2))
        with (
            self._patched(),
            patch.object(
                ServiceClient,
                "_upload_train_set",
                side_effect=lambda *a, **k: UUID(self.UPLOAD_ID),
            ),
            patch.object(ServiceClient, "_run_cross_validate") as run,
            pytest.raises(ValueError, match="1 entries for 2 splits"),
        ):
            ServiceClient.cross_validate_splits(
                iter([(x, np.zeros(6), 2), (x, np.zeros(6), 3)]),
                task_config=RegressorConfig(),
                tabpfn_systems=["preprocessing"],
                categorical_features_indices=[None],
            )
        run.assert_not_called()

    @pytest.mark.parametrize("num_val_rows", [0, 6])
    def test_a_split_without_train_or_test_rows_is_rejected(self, num_val_rows):
        x = pd.DataFrame(np.arange(12.0).reshape(6, 2))
        with pytest.raises(ValueError, match="num_val_rows"):
            ServiceClient.cross_validate_splits(
                [(x, np.zeros(6), num_val_rows)],
                task_config=RegressorConfig(),
                tabpfn_systems=["preprocessing"],
            )
