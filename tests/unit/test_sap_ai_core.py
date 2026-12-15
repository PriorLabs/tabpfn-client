#  Copyright (c) Prior Labs GmbH 2026.
#  Licensed under the Apache License, Version 2.0
"""Unit tests for the SAP AI Core estimators and `SAPAICoreAuth`.

The estimators are the hosted ones with SAP AI Core's endpoint, headers,
defaults and limits, so these tests cover only what they add; the wire format
is `test_hosted_estimator.py`'s. The auth runs against a mocked token server
and a fake clock.
"""

import json
import pickle
from typing import Any, Dict, List

import httpx
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from tabpfn_client.sap_ai_core import SAPAICoreAuth, TabPFNClassifier, TabPFNRegressor
from tabpfn_client.sap_ai_core import auth as auth_module
from tests.unit.test_client import _FakeTime
from tests.unit.test_hosted_estimator import X_COMPLETE, Y, Recorder


DEPLOYMENT = "https://api.ai.example.test/v2/inference/deployments/d123"
KEY = {
    "url": "https://sub.authentication.example.test",
    "clientid": "sb-client",
    "clientsecret": "s3cret",
    "serviceurls": {"AI_API_URL": "https://api.ai.example.test"},
}


@pytest.fixture(autouse=True)
def _no_aicore_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the tests independent of the AICORE_* variables of the shell."""
    for name in (
        "AICORE_SERVICE_KEY",
        "AICORE_AUTH_URL",
        "AICORE_CLIENT_ID",
        "AICORE_CLIENT_SECRET",
        "AICORE_DEPLOYMENT_URL",
        "AICORE_RESOURCE_GROUP",
    ):
        monkeypatch.delenv(name, raising=False)


def _classifier(recorder: Recorder, **kwargs: Any) -> TabPFNClassifier:
    kwargs.setdefault("deployment_url", DEPLOYMENT)
    kwargs.setdefault("api_key", "static-token")
    model = TabPFNClassifier(**kwargs)
    recorder.install(model)
    return model


def _predict(model: Any) -> None:
    model.fit(X_COMPLETE, Y)
    model.predict_proba(X_COMPLETE.iloc[:2])


class TestEndpoint:
    @pytest.mark.parametrize(
        "deployment_url",
        [DEPLOYMENT, DEPLOYMENT + "/", DEPLOYMENT + "/predict"],
    )
    def test_predict_path_is_appended_once(self, deployment_url):
        recorder = Recorder()
        _predict(_classifier(recorder, deployment_url=deployment_url))

        assert str(recorder.sent().url) == DEPLOYMENT + "/predict"

    def test_url_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("AICORE_DEPLOYMENT_URL", DEPLOYMENT)
        recorder = Recorder()
        _predict(_classifier(recorder, deployment_url=None))

        assert str(recorder.sent().url) == DEPLOYMENT + "/predict"

    def test_missing_url_raises_in_fit(self):
        recorder = Recorder()
        model = _classifier(recorder, deployment_url=None)

        with pytest.raises(ValueError, match="deployment_url"):
            model.fit(X_COMPLETE, Y)
        assert recorder.requests == []


class TestResourceGroup:
    def test_defaults_to_default(self):
        recorder = Recorder()
        _predict(_classifier(recorder))

        assert recorder.sent().headers["ai-resource-group"] == "default"

    def test_from_the_environment(self, monkeypatch):
        monkeypatch.setenv("AICORE_RESOURCE_GROUP", "team-a")
        recorder = Recorder()
        _predict(_classifier(recorder))

        assert recorder.sent().headers["ai-resource-group"] == "team-a"

    def test_parameter_wins_over_the_environment(self, monkeypatch):
        monkeypatch.setenv("AICORE_RESOURCE_GROUP", "team-a")
        recorder = Recorder()
        _predict(_classifier(recorder, resource_group="team-b"))

        assert recorder.sent().headers.get_list("ai-resource-group") == ["team-b"]

    @pytest.mark.parametrize("name", ["AI-Resource-Group", "ai-resource-group"])
    def test_extra_headers_may_set_it(self, name):
        recorder = Recorder()
        _predict(
            _classifier(
                recorder,
                resource_group="team-b",
                extra_headers={name: "team-c"},
            )
        )

        assert recorder.sent().headers.get_list("ai-resource-group") == ["team-c"]


class TestDefaults:
    def test_parquet_retries_and_connect_timeout(self):
        params = TabPFNClassifier(deployment_url=DEPLOYMENT).get_params()

        assert params["payload_format"] == "parquet"
        assert params["max_retries"] == 3
        assert params["connect_timeout_s"] == 30.0

    def test_datasets_go_as_parquet(self):
        recorder = Recorder()
        _predict(_classifier(recorder))

        assert recorder.content_type().startswith("multipart/form-data")
        config, frames = recorder.multipart()
        assert set(frames) == {"x_train", "y_train", "x_test"}
        assert "n_preprocessing_jobs" not in config["task_config"]["tabpfn_config"]

    def test_explicit_values_win(self):
        recorder = Recorder()
        _predict(_classifier(recorder, payload_format="json", max_retries=0))

        assert recorder.content_type() == "application/json"

    def test_static_api_key_is_sent_without_the_oauth_auth(self):
        model = TabPFNClassifier(deployment_url=DEPLOYMENT, api_key="static-token")
        assert model._auth() is None
        assert model._headers()["Authorization"] == "Bearer static-token"

    def test_without_key_or_auth_signs_with_sap_ai_core_auth(self):
        assert isinstance(TabPFNClassifier()._auth(), SAPAICoreAuth)

    def test_given_auth_is_used(self):
        auth = SAPAICoreAuth("key.json")
        assert TabPFNClassifier(auth=auth)._auth() is auth


class TestUnsupported:
    @pytest.mark.parametrize(
        ("kwargs", "name"),
        [
            ({"model_path": "v4_default"}, "model_path"),
            ({"model_version": "v3.5"}, "model_version"),
            ({"n_preprocessing_jobs": 4}, "n_preprocessing_jobs"),
            ({"presets": "zero_inflated"}, "presets"),
            ({"use_kv_cache": True}, "use_kv_cache"),
            ({"fit_mode": "fit_with_cache"}, "use_kv_cache"),
            ({"use_async": True}, "use_async"),
            ({"thinking_mode": True}, "thinking_mode"),
            ({"thinking_effort": "high"}, "thinking_mode"),
        ],
    )
    def test_refused_in_fit(self, kwargs, name):
        recorder = Recorder()
        model = _classifier(recorder, **kwargs)

        with pytest.raises(ValueError, match=f"`{name}` is not available"):
            model.fit(X_COMPLETE, Y)
        assert recorder.requests == []

    @pytest.mark.parametrize("model_id", ["abc", ""])
    def test_constructor_model_id_is_refused_before_sending(self, model_id):
        recorder = Recorder()
        model = _classifier(recorder, model_id=model_id)

        with pytest.raises(ValueError, match="`model_id` is not available"):
            model.predict_proba(X_COMPLETE.iloc[:2])
        assert recorder.requests == []

    @pytest.mark.parametrize("weights", ["sample_weight", "label_reliability"])
    def test_row_weights_are_refused(self, weights):
        model = _classifier(Recorder())

        with pytest.raises(ValueError, match="row weights"):
            model.fit(X_COMPLETE, Y, **{weights: np.ones(len(Y))})

    def test_tabpfn_systems_is_sent(self):
        recorder = Recorder()
        _predict(_classifier(recorder, tabpfn_systems=[]))

        config, _ = recorder.multipart()
        assert config["tabpfn_systems"] == []


class TestSklearnContract:
    def test_params_name_the_deployment_not_the_endpoint(self):
        params = TabPFNClassifier(
            deployment_url=DEPLOYMENT, resource_group="g"
        ).get_params()

        assert "endpoint_url" not in params
        assert params["deployment_url"] == DEPLOYMENT
        assert params["resource_group"] == "g"

    @pytest.mark.parametrize("cls", [TabPFNClassifier, TabPFNRegressor])
    def test_clone_keeps_every_param(self, cls):
        model = cls(deployment_url=DEPLOYMENT, n_estimators=4, auth=SAPAICoreAuth())
        cloned = clone(model)

        assert isinstance(cloned, (TabPFNClassifier, TabPFNRegressor))
        assert type(cloned) is cls
        assert cloned.get_params().keys() == model.get_params().keys()
        assert cloned.n_estimators == 4

    def test_pickle_round_trip_predicts(self):
        recorder = Recorder()
        model = _classifier(recorder, auth=None, api_key="static-token")
        model.fit(X_COMPLETE, Y)

        restored = pickle.loads(pickle.dumps(model))
        recorder.install(restored)
        restored.predict_proba(X_COMPLETE.iloc[:2])

        assert restored.get_params() == model.get_params()
        assert str(recorder.sent().url) == DEPLOYMENT + "/predict"

    def test_unpickles_a_state_without_a_newer_hosted_param(self):
        """A hosted parameter added later gets its default from the hosted signature."""
        state = TabPFNClassifier(deployment_url=DEPLOYMENT).__getstate__()
        del state["thinking_mode"]
        restored = TabPFNClassifier.__new__(TabPFNClassifier)
        restored.__setstate__(state)

        assert restored.thinking_mode is False

    def test_regressor_predicts(self):
        recorder = Recorder(prediction=[1.5, 2.5])
        model = TabPFNRegressor(deployment_url=DEPLOYMENT, api_key="t")
        recorder.install(model)
        model.fit(X_COMPLETE, pd.Series([1.0, 2.0, 3.0, 4.0]))

        np.testing.assert_allclose(model.predict(X_COMPLETE.iloc[:2]), [1.5, 2.5])


class _TokenServer:
    """A mocked XSUAA token endpoint; each call mints a new token."""

    def __init__(self, lifetime_s: float = 3600.0, status: int = 200):
        self.lifetime_s = lifetime_s
        self.status = status
        self.calls: List[Dict[str, Any]] = []

    def __call__(self, url: str, **kwargs: Any) -> httpx.Response:
        self.calls.append({"url": url, **kwargs})
        if self.status != 200:
            return httpx.Response(self.status, text='{"error":"invalid_client"}')
        return httpx.Response(
            200,
            json={
                "access_token": f"tok-{len(self.calls)}",
                "expires_in": self.lifetime_s,
            },
        )


@pytest.fixture
def token_server(monkeypatch: pytest.MonkeyPatch) -> _TokenServer:
    server = _TokenServer()
    monkeypatch.setattr(auth_module.httpx, "post", server)
    return server


@pytest.fixture
def auth_clock(monkeypatch: pytest.MonkeyPatch) -> _FakeTime:
    fake = _FakeTime()
    monkeypatch.setattr(auth_module, "time", fake)
    return fake


@pytest.fixture
def key_file(tmp_path) -> str:
    path = tmp_path / "aicore-key.json"
    path.write_text(json.dumps(KEY))
    return str(path)


def _send(auth: SAPAICoreAuth, statuses: List[int]) -> List[Dict[str, Any]]:
    """Send one request through `auth`; the endpoint answers `statuses` in order.

    Returns the `Authorization` header and body of each request as it arrived: a
    resend after a 401 is the same request object with a new header.
    """
    sent: List[Dict[str, Any]] = []

    def endpoint(request: httpx.Request) -> httpx.Response:
        sent.append(
            {"authorization": request.headers["authorization"], "body": request.content}
        )
        return httpx.Response(statuses.pop(0) if statuses else 200)

    with httpx.Client(transport=httpx.MockTransport(endpoint), auth=auth) as client:
        client.post("https://api.ai.example.test/predict", content=b"{}")
    return sent


class TestSAPAICoreAuth:
    def test_signs_with_a_token_from_the_service_key(self, token_server, key_file):
        sent = _send(SAPAICoreAuth(key_file), [])

        assert sent[0]["authorization"] == "Bearer tok-1"
        call = token_server.calls[0]
        assert call["url"] == "https://sub.authentication.example.test/oauth/token"
        assert call["auth"] == ("sb-client", "s3cret")
        assert call["data"] == {"grant_type": "client_credentials"}

    def test_service_key_content_from_the_environment(self, token_server, monkeypatch):
        monkeypatch.setenv("AICORE_SERVICE_KEY", json.dumps(KEY))
        _send(SAPAICoreAuth(), [])

        assert token_server.calls[0]["auth"] == ("sb-client", "s3cret")

    def test_separate_variables_from_the_environment(self, token_server, monkeypatch):
        monkeypatch.setenv("AICORE_AUTH_URL", "https://auth.example.test/oauth/token")
        monkeypatch.setenv("AICORE_CLIENT_ID", "id")
        monkeypatch.setenv("AICORE_CLIENT_SECRET", "secret")
        _send(SAPAICoreAuth(), [])

        call = token_server.calls[0]
        assert call["url"] == "https://auth.example.test/oauth/token"
        assert call["auth"] == ("id", "secret")

    def test_missing_credentials_raise(self, token_server):
        with pytest.raises(ValueError, match="No SAP AI Core credentials"):
            SAPAICoreAuth().token()

    def test_incomplete_service_key_raises(self, token_server, tmp_path):
        path = tmp_path / "key.json"
        path.write_text(json.dumps({"url": KEY["url"]}))

        with pytest.raises(ValueError, match="clientid"):
            SAPAICoreAuth(path).token()

    def test_refused_credentials_raise_with_the_reason(self, monkeypatch, key_file):
        monkeypatch.setattr(auth_module.httpx, "post", _TokenServer(status=401))

        with pytest.raises(RuntimeError, match="HTTP 401.*invalid_client"):
            SAPAICoreAuth(key_file).token()

    def test_token_is_reused_until_it_is_due(self, token_server, auth_clock, key_file):
        auth = SAPAICoreAuth(key_file)
        assert auth.token() == "tok-1"
        auth_clock.now = 3600 - 300 - 1
        assert auth.token() == "tok-1"
        auth_clock.now = 3600 - 300
        assert auth.token() == "tok-2"

    def test_short_lived_token_is_renewed_at_half_its_life(
        self, monkeypatch, auth_clock, key_file
    ):
        monkeypatch.setattr(auth_module.httpx, "post", _TokenServer(lifetime_s=120))
        auth = SAPAICoreAuth(key_file)
        assert auth.token() == "tok-1"
        auth_clock.now = 59
        assert auth.token() == "tok-1"
        auth_clock.now = 60
        assert auth.token() == "tok-2"

    def test_a_401_fetches_a_new_token_and_resends_once(self, token_server, key_file):
        sent = _send(SAPAICoreAuth(key_file), [401])

        assert [r["authorization"] for r in sent] == ["Bearer tok-1", "Bearer tok-2"]
        assert sent[1]["body"] == b"{}"

    def test_a_second_401_stands(self, token_server, key_file):
        sent = _send(SAPAICoreAuth(key_file), [401, 401])

        assert len(sent) == 2
        assert len(token_server.calls) == 2

    def test_a_token_another_thread_renewed_is_not_fetched_again(
        self, token_server, key_file
    ):
        auth = SAPAICoreAuth(key_file)
        first = auth.token()
        renewed = auth.token(stale=first)
        # A thread that saw `first` refused after the renewal reuses `renewed`.
        assert auth.token(stale=first) == renewed
        assert len(token_server.calls) == 2

    def test_pickle_keeps_neither_token_nor_secret(self, token_server, key_file):
        auth = SAPAICoreAuth(key_file)
        auth.token()

        data = pickle.dumps(auth)
        assert b"tok-1" not in data
        assert b"s3cret" not in data
        restored = pickle.loads(data)
        assert restored.service_key_path == key_file
        assert restored.token() == "tok-2"


class TestEndToEndAuth:
    def test_parquet_predict_is_signed_and_resent_after_a_401(
        self, token_server, monkeypatch
    ):
        monkeypatch.setenv("AICORE_SERVICE_KEY", json.dumps(KEY))
        sent: List[Dict[str, Any]] = []
        statuses = [401]

        def endpoint(request: httpx.Request) -> httpx.Response:
            sent.append(
                {
                    "authorization": request.headers["authorization"],
                    "content_type": request.headers["content-type"],
                    "body": request.content,
                }
            )
            if statuses:
                return httpx.Response(statuses.pop(0))
            return httpx.Response(200, json={"prediction": [[0.4, 0.6]] * 2})

        real_client = httpx.Client
        monkeypatch.setattr(
            httpx,
            "Client",
            lambda **kw: real_client(transport=httpx.MockTransport(endpoint), **kw),
        )
        model = TabPFNClassifier(deployment_url=DEPLOYMENT)
        model.fit(X_COMPLETE, Y)

        assert model.predict_proba(X_COMPLETE.iloc[:2]).shape == (2, 2)
        assert [s["authorization"] for s in sent] == ["Bearer tok-1", "Bearer tok-2"]
        assert sent[0]["content_type"].startswith("multipart/form-data")
        assert b'name="x_train"' in sent[1]["body"]
        assert sent[0]["body"] == sent[1]["body"]
