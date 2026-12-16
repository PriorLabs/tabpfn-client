"""Config values the server refuses are refused before the upload."""

import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from tabpfn_client import config
from tabpfn_client.client import GetSettingsResponse, ServiceClient
from tabpfn_client.estimator import TabPFNClassifier, TabPFNRegressor
from tabpfn_client.service_wrapper import InferenceClient
from tests.unit.test_tabpfn_classifier import _api_settings_payload


@pytest.fixture(autouse=True)
def skip_init():
    config.Config.is_initialized = True
    ServiceClient._api_settings = GetSettingsResponse(**_api_settings_payload())
    ServiceClient._api_settings_ts = time.monotonic()
    yield
    ServiceClient._api_settings = None
    ServiceClient._api_settings_ts = 0.0
    config.reset()


@pytest.mark.parametrize("estimator", [TabPFNClassifier, TabPFNRegressor])
@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"random_state": -1}, "random_state must be a non-negative"),
        ({"softmax_temperature": 0.0}, "softmax_temperature must be a positive"),
        ({"softmax_temperature": -1.0}, "softmax_temperature must be a positive"),
        (
            {"softmax_temperature": float("inf")},
            "softmax_temperature must be a positive",
        ),
        (
            {"softmax_temperature": float("nan")},
            "softmax_temperature must be a positive",
        ),
        ({"categorical_features_indices": [0, -1]}, "non-negative column positions"),
    ],
)
def test_a_refused_value_is_refused_before_upload(estimator, params, message):
    X = pd.DataFrame({"f0": np.arange(20, dtype=float), "f1": np.arange(20) % 4})
    y = np.arange(20) % 2
    with patch.object(InferenceClient, "fit_with_result") as mock_fit:
        with pytest.raises(ValueError, match=message):
            estimator(**params).fit(X, y)
    mock_fit.assert_not_called()


@pytest.mark.parametrize("estimator", [TabPFNClassifier, TabPFNRegressor])
@pytest.mark.parametrize(
    "params",
    [
        {"random_state": 0},
        {"random_state": None},
        {"softmax_temperature": 0.9},
        {"categorical_features_indices": [0, 1]},
    ],
)
def test_a_valid_value_is_sent(estimator, params):
    tabpfn_config = estimator(**params)._get_tabpfn_config()
    for name, value in params.items():
        assert getattr(tabpfn_config, name) == value


@pytest.mark.parametrize("estimator", [TabPFNClassifier, TabPFNRegressor])
def test_a_categorical_index_past_the_last_column_is_refused(estimator):
    X = pd.DataFrame({"f0": np.arange(20, dtype=float), "f1": np.arange(20) % 4})
    y = np.arange(20) % 2
    with patch.object(InferenceClient, "fit_with_result") as mock_fit:
        with pytest.raises(ValueError, match=r"below the number of columns in X \(2\)"):
            estimator(categorical_features_indices=[1, 2]).fit(X, y)
    mock_fit.assert_not_called()
