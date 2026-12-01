"""`predict()` splits a test set over several requests when one cannot cover it.

The server caps the test rows of one request (`test_set_max_rows`), the
training x test row pairs (`predict_row_pairs_budget`) and the test cells
(`test_set_max_cells`). Each request's predictions come back in row order.
"""

import time
import warnings
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch
from uuid import UUID

import numpy as np
import pandas as pd
import pytest

from tabpfn_client import config
from tabpfn_client.client import GetSettingsResponse, PredictionResult, ServiceClient
from tabpfn_client.estimator import (
    CACHED_FIT_MAX_TEST_ROWS,
    TabPFNClassifier,
    TabPFNRegressor,
    validate_test_set,
)
from tabpfn_client.service_wrapper import InferenceClient
from tests.unit.test_tabpfn_classifier import _api_settings_payload

N_TRAIN_ROWS = 10


def _settings(max_size_bytes: int = 100_000_000, **limits: int) -> GetSettingsResponse:
    payload = _api_settings_payload(max_size_bytes=max_size_bytes)
    for limit in [payload["max_model_limit"], *payload["model_limits"].values()]:
        limit.update(limits)
    return GetSettingsResponse.model_validate(payload)


@pytest.fixture(autouse=True)
def skip_init():
    config.Config.is_initialized = True
    yield
    ServiceClient._api_settings = None
    ServiceClient._api_settings_ts = 0.0
    config.reset()


def _use(settings: GetSettingsResponse) -> None:
    ServiceClient._api_settings = settings
    ServiceClient._api_settings_ts = time.monotonic()


def _fitted(estimator_cls: Any, **params: Any) -> Any:
    model = estimator_cls(**params)
    model.model_id_ = UUID(int=0)
    model._n_train_rows = N_TRAIN_ROWS
    if estimator_cls is TabPFNClassifier:
        model.classes_ = np.arange(2)
    return model


def _ids(X: Any) -> np.ndarray:
    """The position in the full test set each row of `X` carries in its first column."""
    if isinstance(X, pd.DataFrame):
        return X["id"].to_numpy(dtype=float)
    return np.asarray(X)[:, 0].astype(float)


@contextmanager
def _serving(
    answer: Callable[[np.ndarray], Any],
) -> Generator[list[dict[str, Any]]]:
    """Answer each request with `answer(ids of its rows)`, recording the requests."""
    requests: list[dict[str, Any]] = []

    def fake(X: Any, **kwargs: Any) -> PredictionResult:
        requests.append({"ids": _ids(X), **kwargs})
        return PredictionResult(y_pred=answer(_ids(X)), metadata={})

    with (
        patch.object(InferenceClient, "predict", side_effect=fake),
        # Split requests go through `predict_chunks`, one request per chunk.
        patch.object(
            ServiceClient,
            "_start_predict",
            autospec=True,
            side_effect=lambda fitted_train_set_id, X, *args, **kwargs: fake(
                X, **kwargs
            ),
        ),
    ):
        yield requests


def _X(n_rows: int, n_cols: int = 2) -> np.ndarray:
    X = np.random.randn(n_rows, n_cols)
    X[:, 0] = np.arange(n_rows)
    return X


def _sizes(requests: list[dict[str, Any]]) -> list[int]:
    return [len(r["ids"]) for r in requests]


class TestEachLimitSplits:
    def test_rows(self):
        _use(_settings(test_set_max_rows=4))
        with _serving(lambda ids: ids) as requests:
            preds = _fitted(TabPFNClassifier).predict(_X(10))

        assert _sizes(requests) == [4, 4, 2]
        np.testing.assert_array_equal(preds, np.arange(10))

    def test_row_pairs_budget(self):
        # 10 training rows and 30 row pairs: 3 test rows per request.
        _use(_settings(predict_row_pairs_budget=N_TRAIN_ROWS * 3))
        with _serving(lambda ids: ids) as requests:
            preds = _fitted(TabPFNRegressor).predict(_X(7))

        assert _sizes(requests) == [3, 3, 1]
        np.testing.assert_array_equal(preds, np.arange(7))

    def test_cells(self):
        # 3 columns and 10 cells: 3 test rows per request.
        _use(_settings(test_set_max_cells=10))
        with _serving(lambda ids: np.stack([ids, -ids], axis=1)) as requests:
            probas = _fitted(TabPFNClassifier).predict_proba(_X(8, n_cols=3))

        assert _sizes(requests) == [3, 3, 2]
        np.testing.assert_array_equal(
            probas, np.stack([np.arange(8), -np.arange(8)], axis=1)
        )

    def test_a_test_set_within_the_limits_is_one_request(self):
        _use(_settings(test_set_max_rows=4))
        with _serving(lambda ids: ids) as requests:
            _fitted(TabPFNClassifier).predict(_X(4))

        assert _sizes(requests) == [4]


class TestRegressorOutputs:
    @pytest.fixture(autouse=True)
    def small_requests(self):
        _use(_settings(test_set_max_rows=3))

    def test_quantiles(self):
        with _serving(lambda ids: ids + np.arange(3)[:, None]) as requests:
            quantiles = _fitted(TabPFNRegressor).predict(
                _X(7), output_type="quantiles", quantiles=[0.1, 0.5, 0.9]
            )

        assert _sizes(requests) == [3, 3, 1]
        assert len(quantiles) == 3
        for q, values in enumerate(quantiles):
            np.testing.assert_array_equal(values, np.arange(7) + q)

    def test_main(self):
        def main(ids: np.ndarray) -> dict[str, np.ndarray]:
            return {
                "mean": ids,
                "median": ids + 0.5,
                "mode": ids - 0.5,
                "quantiles": ids + np.arange(2)[:, None],
            }

        with _serving(main):
            output = _fitted(TabPFNRegressor).predict(_X(7), output_type="main")

        rows = np.arange(7, dtype=float)
        np.testing.assert_array_equal(output["mean"], rows)
        np.testing.assert_array_equal(output["median"], rows + 0.5)
        np.testing.assert_array_equal(output["mode"], rows - 0.5)
        np.testing.assert_array_equal(output["quantiles"], rows + np.arange(2)[:, None])


def _grouped_X() -> pd.DataFrame:
    # Groups interleave: a: 3 rows, b: 2, c: 2, d: 1.
    return pd.DataFrame(
        {
            "id": np.arange(8, dtype=float),
            "g": ["a", "b", "a", "c", "b", "a", "d", "c"],
        }
    )


class TestGroups:
    def test_keeps_each_group_in_one_request_and_restores_row_order(self):
        _use(_settings(test_set_max_rows=4))
        X = _grouped_X()
        with _serving(lambda ids: ids) as requests:
            preds = _fitted(TabPFNRegressor, group_col="g").predict(X)

        assert all(size <= 4 for size in _sizes(requests))
        groups_per_request = [set(X["g"].iloc[r["ids"].astype(int)]) for r in requests]
        for group in X["g"].unique():
            assert sum(group in g for g in groups_per_request) == 1
        np.testing.assert_array_equal(preds, np.arange(8))

    def test_keeps_groups_of_several_columns_together(self):
        _use(_settings(test_set_max_rows=2))
        X = pd.DataFrame(
            {
                "id": np.arange(6, dtype=float),
                "patient": ["p", "q", "p", "q", "p", "q"],
                "visit": [1, 1, 1, 2, 2, 2],
            }
        )
        with _serving(lambda ids: np.stack([ids, -ids], axis=1)) as requests:
            probas = _fitted(
                TabPFNClassifier, group_col=["patient", "visit"]
            ).predict_proba(X)

        sent = sorted(tuple(sorted(r["ids"].astype(int))) for r in requests)
        assert sent == [(0, 2), (1,), (3, 5), (4,)]
        np.testing.assert_array_equal(probas[:, 0], np.arange(6))

    def test_thinking_mode_keeps_groups_together(self):
        _use(_settings(test_set_max_rows=4))
        X = _grouped_X()
        with _serving(lambda ids: ids) as requests:
            preds = _fitted(
                TabPFNClassifier, thinking_mode=True, group_col="g"
            ).predict(X)

        assert len(requests) > 1
        assert all(r["thinking"] for r in requests)
        groups_per_request = [set(X["g"].iloc[r["ids"].astype(int)]) for r in requests]
        for group in X["g"].unique():
            assert sum(group in g for g in groups_per_request) == 1
        np.testing.assert_array_equal(preds, np.arange(8))

    def test_a_group_larger_than_a_request_raises(self):
        _use(_settings(test_set_max_rows=2))
        with _serving(lambda ids: ids) as requests:
            with pytest.raises(ValueError, match="The group 'a' has 3 test rows"):
                _fitted(TabPFNRegressor, group_col="g").predict(_grouped_X())

        assert requests == []


def test_thinking_mode_splits():
    _use(_settings(test_set_max_rows=4))
    with _serving(lambda ids: ids) as requests:
        preds = _fitted(TabPFNRegressor, thinking_mode=True).predict(_X(9))

    assert _sizes(requests) == [4, 4, 1]
    assert all(r["thinking"] for r in requests)
    np.testing.assert_array_equal(preds, np.arange(9))


class TestCachedFit:
    def test_caps_each_request_at_the_cached_predict_limit(self):
        _use(_settings())
        with _serving(lambda ids: ids) as requests:
            preds = _fitted(TabPFNClassifier, fit_mode="fit_with_cache").predict(
                _X(50_000)
            )

        assert len(requests) >= 5
        assert all(size <= CACHED_FIT_MAX_TEST_ROWS for size in _sizes(requests))
        np.testing.assert_array_equal(preds, np.arange(50_000))

    def test_a_tighter_server_limit_still_applies(self):
        _use(_settings(test_set_max_rows=4))
        with _serving(lambda ids: ids) as requests:
            _fitted(TabPFNRegressor, fit_mode="fit_with_cache").predict(_X(9))

        assert _sizes(requests) == [4, 4, 1]

    def test_does_not_cap_a_thinking_fit(self):
        _use(_settings())
        with _serving(lambda ids: ids) as requests:
            _fitted(
                TabPFNRegressor, fit_mode="fit_with_cache", thinking_mode=True
            ).predict(_X(CACHED_FIT_MAX_TEST_ROWS + 1))

        assert _sizes(requests) == [CACHED_FIT_MAX_TEST_ROWS + 1]


def test_byte_limit_splits():
    # 2 float64 columns and, for rows gathered into a request, an 8-byte index.
    _use(_settings(max_size_bytes=pd.RangeIndex(0).memory_usage() + 4 * 24))
    with _serving(lambda ids: ids) as requests:
        preds = _fitted(TabPFNClassifier).predict(_X(10))

    assert _sizes(requests) == [4, 4, 2]
    np.testing.assert_array_equal(preds, np.arange(10))


def test_categorical_group_column_with_unused_categories():
    _use(_settings(test_set_max_rows=4))
    X = _grouped_X()
    X["g"] = pd.Categorical(X["g"], categories=["z", "a", "b", "c", "d", "y"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        with _serving(lambda ids: ids) as requests:
            preds = _fitted(TabPFNRegressor, group_col="g").predict(X)

    assert len(requests) > 1
    groups_per_request = [set(X["g"].iloc[r["ids"].astype(int)]) for r in requests]
    for group in X["g"].unique():
        assert sum(group in g for g in groups_per_request) == 1
    np.testing.assert_array_equal(preds, np.arange(8))


class TestUnsplittable:
    def test_a_training_set_over_the_row_pairs_budget_raises(self):
        _use(_settings(predict_row_pairs_budget=N_TRAIN_ROWS - 1))
        with _serving(lambda ids: ids) as requests:
            with pytest.raises(ValueError, match="Not even one test row fits"):
                _fitted(TabPFNClassifier).predict(_X(3))

        assert requests == []

    def test_a_row_over_the_cell_limit_raises(self):
        _use(_settings(test_set_max_cells=2))
        with _serving(lambda ids: ids) as requests:
            with pytest.raises(ValueError, match="one row has 3 cells"):
                _fitted(TabPFNRegressor).predict(_X(3, n_cols=3))

        assert requests == []

    @pytest.mark.parametrize("estimator_cls", [TabPFNClassifier, TabPFNRegressor])
    def test_a_background_prediction_is_one_request(self, estimator_cls: Any):
        _use(_settings(test_set_max_rows=2))
        with (
            patch.object(InferenceClient, "submit_predict") as submit,
            pytest.raises(ValueError, match="too many for one background prediction"),
        ):
            _fitted(estimator_cls).submit_predict(_X(3))

        submit.assert_not_called()


class TestRowsPerCall:
    """`validate_test_set(split=True)` returns the rows one request accepts."""

    def _rows_per_call(self, X: np.ndarray, **kwargs: Any) -> int | None:
        return validate_test_set(
            X, kwargs.pop("output_type", None), split=True, **kwargs
        )

    def test_is_the_tightest_limit(self):
        _use(
            _settings(
                test_set_max_rows=100,
                test_set_max_cells=150,
                predict_row_pairs_budget=1_000,
            )
        )
        assert self._rows_per_call(_X(500, n_cols=3)) == 50
        assert self._rows_per_call(_X(500, n_cols=3), train_rows=50) == 20
        assert self._rows_per_call(_X(500, n_cols=1)) == 100

    def test_full_output_has_its_own_row_limit(self):
        _use(_settings(test_set_max_rows_w_full_regression_output=7))
        assert self._rows_per_call(_X(500), output_type="full") == 7
        assert self._rows_per_call(_X(500), output_type="mean") != 7

    def test_full_output_cap_scales_with_the_quantiles(self):
        # 3 + 9 + 5000 values per row by default; 3 + 999 + 5000 with 999 quantiles.
        _use(_settings(test_set_max_rows_w_full_regression_output=6002))
        X = _X(10_000)
        assert self._rows_per_call(X, output_type="full") == 6002
        assert self._rows_per_call(X, output_type="full", quantiles=[0.5] * 9) == 6002
        assert self._rows_per_call(X, output_type="full", quantiles=[0.5]) == 6011
        assert self._rows_per_call(X, output_type="full", quantiles=[0.5] * 999) == 5012
        assert self._rows_per_call(X, output_type="main", quantiles=[0.5] * 999) > 6002

    @pytest.mark.parametrize(
        "subsample, rows",
        [
            (None, 20),
            (10, 100),
            (100, 20),
            (0.5, 1000 // 26),
            ([list(range(10)), list(range(20))], 50),
        ],
    )
    def test_row_pairs_budget_counts_the_subsampled_context(
        self, subsample: Any, rows: int
    ):
        _use(_settings(predict_row_pairs_budget=1_000))
        inference_config = (
            None if subsample is None else {"SUBSAMPLE_SAMPLES": subsample}
        )
        assert (
            self._rows_per_call(
                _X(500), train_rows=50, inference_config=inference_config
            )
            == rows
        )

    def test_byte_limit_counts_the_columns(self):
        X = pd.DataFrame({"id": np.arange(100.0), "s": ["x" * 100] * 100})
        bytes_per_row = X.memory_usage(deep=True, index=False).sum() / 100 + 8
        _use(
            _settings(
                max_size_bytes=int(
                    pd.RangeIndex(0).memory_usage() + 7.5 * bytes_per_row
                )
            )
        )
        assert self._rows_per_call(X) == 7

    def test_a_row_over_the_byte_limit_raises(self):
        _use(_settings(max_size_bytes=pd.RangeIndex(0).memory_usage() + 10))
        with pytest.raises(ValueError, match="one row takes more memory"):
            self._rows_per_call(_X(5))

    def test_is_none_without_limits(self):
        with patch.object(ServiceClient, "get_settings", return_value=None):
            assert self._rows_per_call(_X(5)) is None
