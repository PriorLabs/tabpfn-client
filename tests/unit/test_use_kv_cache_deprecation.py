#  Copyright (c) Prior Labs GmbH 2026.
#  Licensed under the Apache License, Version 2.0
"""`use_kv_cache`, deprecated for `fit_mode="fit_with_cache"`, on the hosted, SageMaker and Foundry estimators."""

import json
import pickle
import warnings
from io import BytesIO
from typing import Any, Callable, List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from sklearn.base import BaseEstimator, clone

from tabpfn_client import foundry, hosted, sagemaker
from tabpfn_client.sagemaker.estimator import _STATE_VERSION

X = np.array([[0.1, 1.0], [0.2, 2.0], [0.8, 3.0], [0.9, 4.0]])
Y = np.array([0, 0, 1, 1])

ESTIMATORS: List[Callable[..., Any]] = [
    lambda **kw: hosted.TabPFNClassifier(
        endpoint_url="https://example.test/predict", **kw
    ),
    lambda **kw: sagemaker.TabPFNClassifier(endpoint_name="ep", **kw),
    lambda **kw: foundry.TabPFNClassifier(
        endpoint_url="https://example.test/predict", api_key="key", **kw
    ),
]
EACH = pytest.mark.parametrize(
    "make", ESTIMATORS, ids=["hosted", "sagemaker", "foundry"]
)


@EACH
def test_fit_warns_when_use_kv_cache_is_set(make):
    with pytest.warns(FutureWarning, match='fit_mode="fit_with_cache"'):
        make(use_kv_cache=True).fit(X, Y)


@EACH
def test_fit_with_cache_does_not_warn(make):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        make(fit_mode="fit_with_cache").fit(X, Y)
        make().fit(X, Y)


@EACH
def test_construction_does_not_warn(make):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert make(use_kv_cache=True).use_kv_cache is True


# Foundry's estimators take `*args, **kwargs`, which `clone` refuses.
@pytest.mark.parametrize("make", ESTIMATORS[:2], ids=["hosted", "sagemaker"])
def test_clone_does_not_warn(make):
    """`GridSearchCV` and `cross_validate` clone the estimator once per split."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cloned = clone(make(use_kv_cache=True))

    assert isinstance(cloned, BaseEstimator)
    assert cloned.get_params()["use_kv_cache"] is True


@EACH
def test_a_failed_fit_does_not_warn(make):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="same number of samples"):
            make(use_kv_cache=True).fit(X, Y[:3])


@EACH
def test_every_estimator_takes_fit_mode(make):
    assert make(fit_mode="fit_with_cache").fit_mode == "fit_with_cache"


def _sagemaker_bodies(model: Any, predicts: int) -> List[dict]:
    runtime = MagicMock()
    answer = {"prediction": [[0.4, 0.6]] * 2, "metadata": {}, "model_id": "mid"}
    runtime.invoke_endpoint.side_effect = lambda **_: {
        "Body": BytesIO(json.dumps(answer).encode())
    }
    with patch.object(model, "_runtime_client", return_value=runtime):
        model.fit(X, Y)
        for _ in range(predicts):
            model.predict_proba(X[:2])
    return [
        json.loads(c.kwargs["Body"]) for c in runtime.invoke_endpoint.call_args_list
    ]


class TestSagemakerFitMode:
    def test_fit_with_cache_keeps_and_reuses_the_fit(self):
        first, second = _sagemaker_bodies(
            sagemaker.TabPFNClassifier(endpoint_name="ep", fit_mode="fit_with_cache"), 2
        )

        assert first["task_config"]["tabpfn_config"]["fit_mode"] == "fit_with_cache"
        assert "X_train" in first
        assert second["context"] == {"model_id": "mid"}
        assert "X_train" not in second

    @pytest.mark.parametrize(
        "kwargs", [{"use_kv_cache": True}, {"thinking_mode": True}]
    )
    def test_fit_preprocessors_refuses_a_kept_fit(self, kwargs):
        model = sagemaker.TabPFNClassifier(
            endpoint_name="ep", fit_mode="fit_preprocessors", **kwargs
        )

        with pytest.raises(ValueError, match="Conflicting settings"):
            model.fit(X, Y)

    @pytest.mark.parametrize("fit_mode", [None, "fit_preprocessors"])
    def test_without_it_every_predict_sends_the_training_data(self, fit_mode):
        bodies = _sagemaker_bodies(
            sagemaker.TabPFNClassifier(endpoint_name="ep", fit_mode=fit_mode), 2
        )

        for body in bodies:
            assert (
                body["task_config"]["tabpfn_config"]["fit_mode"] == "fit_preprocessors"
            )
            assert "X_train" in body and "context" not in body

    def test_unpickles_a_state_from_before_fit_mode(self):
        model = sagemaker.TabPFNClassifier(endpoint_name="ep", use_kv_cache=True)
        state = model.__getstate__()
        del state["fit_mode"], state["_state_version"]
        restored = sagemaker.TabPFNClassifier.__new__(sagemaker.TabPFNClassifier)
        restored.__setstate__(state)

        assert restored.get_params()["fit_mode"] is None
        assert restored.use_kv_cache is True
        assert not hasattr(restored, "_state_version")

    def test_refuses_a_state_from_a_newer_version(self):
        state = sagemaker.TabPFNClassifier(endpoint_name="ep").__getstate__()
        state["_state_version"] = _STATE_VERSION + 1
        restored = sagemaker.TabPFNClassifier.__new__(sagemaker.TabPFNClassifier)

        with pytest.raises(ValueError, match="newer tabpfn-client"):
            restored.__setstate__(state)

    def test_pickle_round_trip_keeps_the_version_off_the_estimator(self):
        model = sagemaker.TabPFNClassifier(
            endpoint_name="ep", fit_mode="fit_with_cache"
        )
        restored = pickle.loads(pickle.dumps(model))

        assert restored.get_params() == model.get_params()
        assert not hasattr(restored, "_state_version")
