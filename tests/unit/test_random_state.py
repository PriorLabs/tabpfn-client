"""A negative `random_state` is refused before the upload: the server cannot seed with it."""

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
def test_a_negative_random_state_is_refused_before_upload(estimator):
    X = pd.DataFrame({"f0": np.arange(20, dtype=float)})
    y = np.arange(20) % 2
    with patch.object(InferenceClient, "fit_with_result") as mock_fit:
        with pytest.raises(ValueError, match="random_state must be a non-negative"):
            estimator(random_state=-1).fit(X, y)
    mock_fit.assert_not_called()


@pytest.mark.parametrize("estimator", [TabPFNClassifier, TabPFNRegressor])
@pytest.mark.parametrize("random_state", [0, 42, None])
def test_a_valid_random_state_is_sent(estimator, random_state):
    config = estimator(random_state=random_state)._get_tabpfn_config()
    assert config.random_state == random_state
