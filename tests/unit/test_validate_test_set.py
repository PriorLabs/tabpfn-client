import warnings
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from tabpfn_client.api_models import (
    ClassifierTabPFNConfig,
    GetSettingsResponse,
    RegressorTabPFNConfig,
)
from tabpfn_client.client import ServiceClient
from tabpfn_client.estimator import validate_test_set, validate_train_set


DEFAULT_BUDGET = 250_000 * 1_000_000


def _limits(
    test_set_max_rows: int = 1_000_000,
    predict_row_pairs_budget: int = DEFAULT_BUDGET,
) -> GetSettingsResponse:
    model_limit: dict[str, Any] = {
        "train_set_max_rows": 1_000_000,
        "train_set_max_cells": 100_000_000,
        "train_set_max_upload_cells": 100_000_000,
        "test_set_max_rows": test_set_max_rows,
        "test_set_max_cells": 100_000_000,
        "test_set_max_rows_w_full_regression_output": 400,
        "max_cols": 2_000,
        "max_classes": 10,
    }
    model_limit["predict_row_pairs_budget"] = predict_row_pairs_budget
    return GetSettingsResponse.model_validate(
        {
            "default_model_version": "v3",
            "max_model_limit": model_limit,
            "model_limits": {"v3": model_limit},
            "dataset_max_size_bytes": 100_000_000,
            "async_settings": {
                "use_above_trainset_size_bytes": 50 * 1024 * 1024,
                "poll_timeout_secs": 7200.0,
                "predict_use_above": {"train_rows": 50_000, "test_rows": 100_000},
                "thinking_predict_use_above": {
                    "train_rows": 25_000,
                    "test_rows": 10_000,
                },
            },
        }
    )


def _X(n_rows: int) -> np.ndarray:
    return np.zeros((n_rows, 1))


def _validate(
    n_test_rows: int,
    train_rows: int | None = None,
    limits: GetSettingsResponse | None = None,
):
    with patch.object(ServiceClient, "get_settings", return_value=limits or _limits()):
        validate_test_set(_X(n_test_rows), None, train_rows=train_rows)


def test_static_limit_applies_without_train_rows():
    _validate(1_000_000)
    with pytest.raises(ValueError, match="exceeds the maximum of 1000000"):
        _validate(1_000_001)


def test_adaptive_limit_shrinks_with_train_rows():
    # 1M train rows -> 250k test rows per call
    _validate(250_000, train_rows=1_000_000)
    with pytest.raises(ValueError, match="exceeds the maximum of 250000"):
        _validate(250_001, train_rows=1_000_000)


def test_adaptive_limit_never_exceeds_static_limit():
    # Small train sets leave the static cap binding
    small_train = DEFAULT_BUDGET // 1_000_000 // 10
    _validate(1_000_000, train_rows=small_train)
    with pytest.raises(ValueError, match="exceeds the maximum of 1000000"):
        _validate(1_000_001, train_rows=small_train)


def test_smaller_budget_shrinks_adaptive_limit():
    # Half the default budget -> 125k test rows for 1M train rows
    limits = _limits(predict_row_pairs_budget=125_000 * 1_000_000)
    _validate(125_000, train_rows=1_000_000, limits=limits)
    with pytest.raises(ValueError, match="exceeds the maximum of 125000"):
        _validate(125_001, train_rows=1_000_000, limits=limits)


def test_no_limits_available_skips_validation():
    with patch.object(ServiceClient, "get_settings", return_value=None):
        validate_test_set(_X(2_000_000), None, train_rows=1_000_000)


@pytest.mark.parametrize("config_type", [ClassifierTabPFNConfig, RegressorTabPFNConfig])
def test_subsampled_context_validation_is_deferred_to_server(
    config_type: type[ClassifierTabPFNConfig] | type[RegressorTabPFNConfig],
) -> None:
    settings = _limits(predict_row_pairs_budget=100)
    for limit in (settings.max_model_limit, *settings.model_limits.values()):
        limit.train_set_max_upload_cells = 300
        limit.train_set_max_cells = 200
    config = config_type(
        n_estimators=2,
        inference_config={"SUBSAMPLE_SAMPLES": [list(range(10)), list(range(15))]},
    )
    with patch.object(ServiceClient, "get_settings", return_value=settings):
        validate_train_set(np.zeros((30, 10)), model_path=config.model_path)
        validate_test_set(
            np.zeros((6, 10)),
            None,
            train_rows=30,
            inference_config=config.inference_config,
        )
        with pytest.raises(ValueError, match="upload"):
            validate_train_set(np.zeros((31, 10)), model_path=config.model_path)
        validate_train_set(np.zeros((30, 10)), model_path=config_type().model_path)
        validate_test_set(
            np.zeros((7, 10)),
            None,
            train_rows=30,
            inference_config=config.inference_config,
        )
        with pytest.raises(ValueError, match="maximum of 1000000"):
            validate_test_set(
                _X(1_000_001),
                None,
                train_rows=30,
                inference_config=config.inference_config,
            )


@pytest.mark.parametrize("n_rows", [0, 1])
def test_validate_train_set_rejects_fewer_than_two_rows(n_rows: int) -> None:
    # Checked before any limits are fetched, so no server settings are needed.
    with patch.object(ServiceClient, "get_settings") as get_settings:
        with pytest.raises(ValueError, match="at least 2 are required"):
            validate_train_set(np.zeros((n_rows, 3)), np.zeros(n_rows))
        get_settings.assert_not_called()


def test_validate_train_set_accepts_two_rows() -> None:
    with patch.object(ServiceClient, "get_settings", return_value=_limits()):
        validate_train_set(
            np.zeros((2, 3)),
            np.zeros(2),
            model_path=ClassifierTabPFNConfig().model_path,
        )


def test_split_full_output_lifts_only_the_full_output_cap() -> None:
    with patch.object(ServiceClient, "get_settings", return_value=_limits()):
        with pytest.raises(ValueError, match="full regression output"):
            validate_test_set(_X(401), "full")
        with pytest.warns(DeprecationWarning, match="split_full_output"):
            validate_test_set(_X(401), "full", split_full_output=True)
        with pytest.warns(DeprecationWarning, match="split_full_output"):
            with pytest.raises(ValueError, match="exceeds the maximum of 1000000"):
                validate_test_set(_X(1_000_001), "full", split_full_output=True)
        with pytest.warns(DeprecationWarning, match="split_full_output"):
            with pytest.raises(ValueError, match="full regression output"):
                validate_test_set(_X(401), "full", split_full_output=False)


def test_split_full_output_keeps_its_positional_slot() -> None:
    with patch.object(ServiceClient, "get_settings", return_value=_limits()):
        with pytest.warns(DeprecationWarning, match="split_full_output"):
            validate_test_set(_X(401), "full", None, None, True)


def test_split_takes_precedence_over_split_full_output() -> None:
    with patch.object(ServiceClient, "get_settings", return_value=_limits()):
        with pytest.warns(DeprecationWarning, match="split_full_output"):
            rows = validate_test_set(
                _X(2_000_000), "full", split_full_output=False, split=True
            )
    assert rows == 400


def test_split_warns_nothing() -> None:
    with patch.object(ServiceClient, "get_settings", return_value=_limits()):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert validate_test_set(_X(2_000_000), "full", split=True) == 400
