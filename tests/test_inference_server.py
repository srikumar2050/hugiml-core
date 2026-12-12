"""Row-specific pattern evidence returned by the inference service."""

import asyncio
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix

pytest.importorskip("fastapi")
pytest.importorskip("slowapi")
from starlette.requests import Request


@pytest.fixture
def server(monkeypatch):
    monkeypatch.delenv("HUGIML_REQUIRE_MODEL_HMAC", raising=False)
    monkeypatch.setenv("HUGIML_AUTH_DISABLED", "0")
    monkeypatch.setenv("HUGIML_API_KEYS", "test-token")
    monkeypatch.setenv("HUGIML_MODEL_HMAC_KEY", "ab" * 32)
    path = Path(__file__).resolve().parents[1] / "docker" / "server.py"
    spec = importlib.util.spec_from_file_location("inference_server", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


class Model:
    def predict(self, X):
        return np.array([0, 1, 0])[: len(X)]

    def predict_proba(self, X):
        return np.array([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4]])[: len(X)]

    def transform_patterns(self, X):
        return csr_matrix([[1, 0], [0, 1], [0, 0]])[: len(X)]

    def get_hug_features(self):
        return ["a=low", "a=high"]


@pytest.mark.parametrize("return_proba", [True, False])
def test_explanations_match_each_input_row(server, return_proba):
    server._clf = Model()
    request = Request(
        {
            "type": "http",
            "app": server.app,
            "client": ("127.0.0.1", 1),
            "path": "/predict/explain",
            "headers": [],
        }
    )
    payload = server.PredictRequest(
        instances=[{"a": 0}, {"a": 1}, {"a": 2}], return_proba=return_proba
    )
    result = asyncio.run(server.predict_explain(request=request, req=payload, _=None))
    assert result.predictions == [0, 1, 0]
    assert result.explanations == [
        {"patterns": ["a=low"]},
        {"patterns": ["a=high"]},
        {"patterns": []},
    ]
    assert (result.probabilities is not None) == return_proba


def test_explanations_preserve_empty_pattern_model(server):
    model = Model()
    model.transform_patterns = lambda X: csr_matrix((len(X), 0))
    model.get_hug_features = lambda: []
    server._clf = model
    request = Request(
        {
            "type": "http",
            "app": server.app,
            "client": ("127.0.0.1", 1),
            "path": "/predict/explain",
            "headers": [],
        }
    )
    result = asyncio.run(
        server.predict_explain(
            request=request, req=server.PredictRequest(instances=[{"a": 0}]), _=None
        )
    )
    assert result.explanations == [{"patterns": []}]


@pytest.mark.parametrize("chunks, expected_status", [([b"ab", b"cd"], 200), ([b"ab", b"cde"], 413)])
def test_streamed_body_size_limit(server, monkeypatch, chunks, expected_status):
    from starlette.responses import Response

    monkeypatch.setattr(server, "_MAX_BODY_BYTES", 4)
    messages = iter(
        {
            "type": "http.request",
            "body": chunk,
            "more_body": index == 0 or expected_status == 413,
        }
        for index, chunk in enumerate(chunks)
    )

    async def receive():
        message = next(messages, None)
        assert message is not None, "The middleware read past the size limit"
        return message

    async def downstream(scope, receive, send):
        assert expected_status == 200
        assert await Request(scope, receive).body() == b"abcd"
        await Response()(scope, receive, send)

    sent = []

    async def send(message):
        sent.append(message)

    middleware = server.RequestBodyLimitMiddleware(downstream)
    asyncio.run(middleware({"type": "http", "headers": []}, receive, send))
    assert sent[0]["status"] == expected_status


@pytest.mark.parametrize("route", ["/predict", "/predict/explain"])
def test_signed_model_accepts_http_json_in_any_key_order(server, monkeypatch, tmp_path, route):
    import pandas as pd
    from fastapi.testclient import TestClient
    from sklearn.datasets import make_classification

    from hugiml import HUGIMLClassifier
    from hugiml.serialization import save_model

    values, y = make_classification(n_samples=150, n_features=4, random_state=19)
    X = pd.DataFrame(values, columns=["z", "c", "a", "b"])
    model = HUGIMLClassifier(L=1, topK=12, n_jobs=1).fit(X, y)
    path = tmp_path / "signed.hugiml"
    monkeypatch.setenv("HUGIML_REQUIRE_MODEL_HMAC", "true")
    monkeypatch.setattr(server, "MODEL_PATH", path)
    save_model(model, path)
    batch = X.iloc[:3]
    records = batch.to_dict("records")
    reordered = [dict(reversed(list(row.items()))) for row in records]
    with TestClient(server.app) as client:
        assert client.get("/ready").status_code == 200
        for instances in (records, reordered):
            response = client.post(
                route,
                headers={"Authorization": "Bearer test-token"},
                json={"instances": instances},
            )
            assert response.status_code == 200, response.text
            payload = response.json()
            assert payload["predictions"] == model.predict(batch).tolist()
            np.testing.assert_allclose(payload["probabilities"], model.predict_proba(batch))
            if route == "/predict/explain":
                names = model.get_hug_features()
                expected = [
                    {"patterns": [str(names[j]) for j in row.nonzero()[1]]}
                    for row in model.transform_patterns(batch)
                ]
                assert payload["explanations"] == expected
        missing = {key: value for key, value in records[0].items() if key != "a"}
        for instances in ([missing], [missing, records[1]]):
            response = client.post(
                route,
                headers={"Authorization": "Bearer test-token"},
                json={"instances": instances},
            )
            assert response.status_code == 400
        response = client.post(
            route,
            headers={"Authorization": "Bearer test-token"},
            json={"instances": [dict(missing, a=None), records[1]]},
        )
        assert response.status_code == 200



def test_authenticated_server_defaults_to_signed_models(server):
    assert server._require_hmac_env


def test_http_metrics_require_token_but_health_does_not(server, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("HUGIML_PROMETHEUS_ENABLED", "true")
    monkeypatch.setattr(server, "_load_model_at_startup", lambda: None)
    with TestClient(server.app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/metrics").status_code == 401
        assert client.get("/metrics", headers={"Authorization": "Bearer test-token"}).status_code == 200


@pytest.mark.parametrize(
    ("route", "return_proba", "slow_stage", "expected_calls"),
    [
        ("/predict", True, "predict_proba", ["predict_proba"]),
        ("/predict/explain", True, "predict_proba", ["predict_proba"]),
        ("/predict", False, "predict", ["predict"]),
        ("/predict/explain", False, "transform_patterns", ["predict", "transform_patterns"]),
    ],
)
def test_http_timeout_returns_no_partial_scores(
    server, monkeypatch, route, return_proba, slow_stage, expected_calls
):
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    model = Model()
    model.max_predict_ms = 10
    clock = [0.0]
    calls = []
    for name in ("predict", "predict_proba", "transform_patterns"):
        original = getattr(model, name)

        def score(X, name=name, original=original):
            calls.append(name)
            if name == slow_stage:
                clock[0] += 0.05
            if name == "predict_proba":
                return np.full((len(X), 2), 0.5)
            return original(X)

        monkeypatch.setattr(model, name, score)
    monkeypatch.setattr(server, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(server, "_load_model_at_startup", lambda: None)
    monkeypatch.setattr(server, "_clf", model)
    with TestClient(server.app) as client:
        response = client.post(
            route,
            headers={"Authorization": "Bearer test-token"},
            json={"instances": [{"a": 0}, {"a": 1}], "return_proba": return_proba},
        )
    assert response.status_code == 504
    assert response.json() == {"detail": "Prediction time budget exceeded."}
    assert calls == expected_calls


def test_http_budgeted_explanations_return_complete_results(server, monkeypatch):
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    model = Model()
    model.max_predict_ms = 10
    monkeypatch.setattr(server, "time", SimpleNamespace(perf_counter=lambda: 1.0))
    monkeypatch.setattr(server, "_load_model_at_startup", lambda: None)
    monkeypatch.setattr(server, "_clf", model)
    with TestClient(server.app) as client:
        response = client.post(
            "/predict/explain",
            headers={"Authorization": "Bearer test-token"},
            json={"instances": [{"a": 0}, {"a": 1}]},
        )
    assert response.status_code == 200
    assert response.json() == {
        "predictions": [0, 1],
        "probabilities": [[0.8, 0.2], [0.3, 0.7]],
        "explanations": [{"patterns": ["a=low"]}, {"patterns": ["a=high"]}],
        "latency_ms": 0.0,
    }
