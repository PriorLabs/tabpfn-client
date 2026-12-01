from unittest.mock import patch
from uuid import UUID

import numpy as np
import pytest

from tabpfn_client import config
from tabpfn_client.api_models import FitResponse, FitStatus, ModelVersion
from tabpfn_client.client import GetSettingsResponse, ServiceClient
from tabpfn_client.estimator import TabPFNClassifier, TabPFNRegressor
from tabpfn_client.service_wrapper import InferenceClient
from tests.unit.test_tabpfn_classifier import _api_settings_payload

_DUMMY_FIT = FitResponse(fitted_train_set_id=UUID(int=0), status=FitStatus.COMPLETED)
ESTIMATORS = [TabPFNClassifier, TabPFNRegressor]


@pytest.fixture(autouse=True)
def _server_mode():  # pyright: ignore[reportUnusedFunction]
    config.Config.is_initialized = True
    config.Config.use_server = True
    with patch.object(ServiceClient, "get_settings", return_value=None):
        yield
    config.reset()


def _data(estimator_cls):
    X = np.random.rand(10, 3)
    if estimator_cls is TabPFNClassifier:
        return X, np.array([0, 1] * 5)
    return X, np.random.rand(10)


@pytest.mark.parametrize("estimator_cls", ESTIMATORS)
@pytest.mark.parametrize(
    "options", [{"thinking_mode": True}, {"thinking_effort": "low"}]
)
def test_v4_fits_in_thinking_mode(estimator_cls, options):
    model = estimator_cls.create_default_for_version(ModelVersion.V4, **options)
    with patch.object(
        InferenceClient, "fit_with_result", return_value=_DUMMY_FIT
    ) as mock_fit:
        model.fit(*_data(estimator_cls))
    kwargs = mock_fit.call_args.kwargs
    assert kwargs["task_config"].tabpfn_config.model_path == "v4_default"
    assert "thinking" in kwargs["tabpfn_systems"]
    assert kwargs["thinking_config"] is not None


@pytest.mark.parametrize("estimator_cls", ESTIMATORS)
def test_v4_fits_with_the_v4_alias(estimator_cls):
    model = estimator_cls.create_default_for_version(ModelVersion.V4)
    with patch.object(
        InferenceClient, "fit_with_result", return_value=_DUMMY_FIT
    ) as mock_fit:
        model.fit(*_data(estimator_cls))
    task_config = mock_fit.call_args.kwargs["task_config"]
    assert task_config.tabpfn_config.model_path == "v4_default"


@pytest.mark.parametrize("estimator_cls", ESTIMATORS)
@pytest.mark.parametrize("version", [ModelVersion.V4, ModelVersion.V3_5])
def test_fit_with_cache_reaches_the_fit_request(estimator_cls, version):
    model = estimator_cls.create_default_for_version(version, fit_mode="fit_with_cache")
    with patch.object(
        InferenceClient, "fit_with_result", return_value=_DUMMY_FIT
    ) as mock_fit:
        model.fit(*_data(estimator_cls))
    tabpfn_config = mock_fit.call_args.kwargs["task_config"].tabpfn_config
    assert tabpfn_config.fit_mode == "fit_with_cache"


def _settings_with_thinking_limits() -> GetSettingsResponse:
    payload = _api_settings_payload()
    base = payload["max_model_limit"]
    payload["thinking_default_model_version"] = "v3.5"
    payload["thinking_model_limits"] = {
        "v3.5": {**base, "efforts": ["high"], "max_timeout_secs": {"high": 900.0}},
        "v4": {
            **base,
            "train_set_max_rows": 8,
            "efforts": ["high"],
            "max_timeout_secs": {"high": 300.0},
        },
    }
    return GetSettingsResponse(**payload)


@pytest.mark.parametrize("estimator_cls", ESTIMATORS)
def test_v4_thinking_fit_uses_the_v4_timeout_cap(estimator_cls):
    settings = _settings_with_thinking_limits()
    X, y = _data(estimator_cls)
    with (
        patch.object(ServiceClient, "get_settings", return_value=settings),
        patch.object(
            InferenceClient, "fit_with_result", return_value=_DUMMY_FIT
        ) as mock_fit,
    ):
        estimator_cls.create_default_for_version(
            ModelVersion.V3_5, thinking_effort="high", thinking_timeout_s=600
        ).fit(X[:8], y[:8])
        mock_fit.assert_called_once()
        mock_fit.reset_mock()
        with pytest.raises(ValueError, match="maximum of 300 seconds"):
            estimator_cls.create_default_for_version(
                ModelVersion.V4, thinking_effort="high", thinking_timeout_s=600
            ).fit(X[:8], y[:8])
    mock_fit.assert_not_called()


@pytest.mark.parametrize("estimator_cls", ESTIMATORS)
def test_v4_thinking_fit_uses_the_v4_train_row_limit(estimator_cls):
    settings = _settings_with_thinking_limits()
    X, y = _data(estimator_cls)
    with (
        patch.object(ServiceClient, "get_settings", return_value=settings),
        patch.object(
            InferenceClient, "fit_with_result", return_value=_DUMMY_FIT
        ) as mock_fit,
    ):
        estimator_cls.create_default_for_version(
            ModelVersion.V3_5, thinking_mode=True
        ).fit(X, y)
        mock_fit.assert_called_once()
        mock_fit.reset_mock()
        with pytest.raises(ValueError, match="exceeds the maximum of 8"):
            estimator_cls.create_default_for_version(
                ModelVersion.V4, thinking_mode=True
            ).fit(X, y)
    mock_fit.assert_not_called()


@pytest.mark.parametrize("estimator_cls", ESTIMATORS)
@pytest.mark.parametrize(
    "version", [None, ModelVersion.V3, ModelVersion.V3_5, ModelVersion.V4]
)
@pytest.mark.parametrize(
    "options", [{"thinking_mode": True}, {"thinking_effort": "low"}]
)
@pytest.mark.parametrize("submit", [False, True])
def test_cached_thinking_fit_is_rejected_before_upload(
    estimator_cls, version, options, submit
):
    options = {**options, "fit_mode": "fit_with_cache"}
    model = (
        estimator_cls(**options)
        if version is None
        else estimator_cls.create_default_for_version(version, **options)
    )
    fit = model.submit_fit if submit else model.fit
    with patch.object(InferenceClient, "fit_with_result") as mock_fit:
        with pytest.raises(ValueError, match="not compatible with thinking mode"):
            fit(*_data(estimator_cls))
    mock_fit.assert_not_called()
