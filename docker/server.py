#!/usr/bin/env python3
# Copyright 2026 Srikumar Krishnamoorthy
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""FastAPI inference server for HUGIMLClassifierNative.

Environment variables
---------------------
HUGIML_MODEL_PATH           Path to the .hugiml model file (required).
HUGIML_HOST                 Bind host  (default: 127.0.0.1)
HUGIML_PORT                 Bind port  (default: 8080)
HUGIML_WORKERS              Uvicorn worker count (default: 1)
HUGIML_OTEL_ENABLED         Enable OpenTelemetry tracing (default: false)
HUGIML_PROMETHEUS_ENABLED   Expose /metrics endpoint (default: true)
HUGIML_API_KEYS             Comma-separated list of valid bearer tokens.
                            Required unless HUGIML_AUTH_DISABLED=1.
                            The server will refuse to start if this is unset
                            and auth is not explicitly disabled.
HUGIML_AUTH_DISABLED        Set to "1" to bypass auth (development only).
HUGIML_RATE_LIMIT           Requests per minute per client (default: 60).
HUGIML_MAX_BODY_BYTES       Maximum request body size in bytes (default: 1MB).
HUGIML_MODEL_HMAC_KEY       Hex HMAC key forwarded to the serialization layer.
HUGIML_REQUIRE_MODEL_HMAC   Require signed models (default: true with API authentication).

Endpoints
---------
GET  /health           Liveness probe — returns 200 when the process is alive
                       and the model loaded without error; 503 otherwise.
GET  /ready            Readiness probe — returns 200 when warm.
POST /predict          Batch prediction endpoint (JSON).
POST /predict/explain  Prediction + matched HUG patterns for each input row.
GET  /model/info       Redacted model summary (no raw feature data).
GET  /metrics          Prometheus metrics (if enabled).
"""

from __future__ import annotations

import hmac
import logging
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, Security, status
from fastapi.responses import PlainTextResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from hugiml.exceptions import HUGIMLTimeoutError
from hugiml.serialization import load_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("hugiml.server")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_PATH = Path(os.environ.get("HUGIML_MODEL_PATH", "/models/model.hugiml"))
_RATE_LIMIT = os.environ.get("HUGIML_RATE_LIMIT", "60")
_MAX_BODY_BYTES = int(os.environ.get("HUGIML_MAX_BODY_BYTES", str(1 * 1024 * 1024)))
_AUTH_DISABLED = os.environ.get("HUGIML_AUTH_DISABLED", "0") == "1"
_ENABLE_DOCS = os.environ.get("HUGIML_ENABLE_DOCS", "false").lower() == "true"

_valid_keys: frozenset[str] = frozenset(
    k.strip() for k in os.environ.get("HUGIML_API_KEYS", "").split(",") if k.strip()
)
if not _valid_keys and not _AUTH_DISABLED:
    raise RuntimeError(
        "HUGIML_API_KEYS is not set and HUGIML_AUTH_DISABLED is not '1'.  "
        "The server cannot start in this state: every request would be rejected "
        "with HTTP 401.  Set HUGIML_API_KEYS to a comma-separated list of bearer "
        "tokens, or set HUGIML_AUTH_DISABLED=1 for local development only."
    )
if _AUTH_DISABLED:
    logger.warning(
        "Authentication is disabled (HUGIML_AUTH_DISABLED=1). This must not be used in production."
    )

# Validate HMAC configuration.  In production HUGIML_REQUIRE_MODEL_HMAC=true
# must be paired with a strong HUGIML_MODEL_HMAC_KEY, otherwise model files
# could be tampered with or substituted without detection.
_require_hmac_env = os.environ.get("HUGIML_REQUIRE_MODEL_HMAC", "false" if _AUTH_DISABLED else "true").lower() in {
    "1",
    "true",
    "yes",
    "on",
}
_hmac_key_set = bool(os.environ.get("HUGIML_MODEL_HMAC_KEY", "").strip())
if _require_hmac_env and not _hmac_key_set:
    raise RuntimeError(
        "HUGIML_REQUIRE_MODEL_HMAC is enabled but HUGIML_MODEL_HMAC_KEY is not set.  "
        "Configure the hex-encoded HMAC key (32+ bytes recommended) before starting "
        "the server in production."
    )
if not _hmac_key_set and not _AUTH_DISABLED:
    logger.warning(
        "HUGIML_MODEL_HMAC_KEY is not set.  Model files will be loaded without "
        "authentication.  Set HUGIML_MODEL_HMAC_KEY and HUGIML_REQUIRE_MODEL_HMAC=true "
        "to reject unsigned or tampered model files."
    )

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
_clf: Any = None
_load_time: float | None = None
_load_error: str | None = None


def _load_model_at_startup() -> None:
    global _clf, _load_time, _load_error
    if not MODEL_PATH.exists():
        _load_error = f"Model file not found: {MODEL_PATH}"
        logger.error(_load_error)
        return
    try:
        logger.info("Loading model from %s …", MODEL_PATH)
        t0 = time.perf_counter()
        _clf = load_model(MODEL_PATH, require_hmac=_require_hmac_env, allow_pickle=_hmac_key_set)
        _clf.enable_monitoring(window_size=10_000)
        _load_time = time.perf_counter() - t0
        logger.info("Model loaded in %.3fs", _load_time)
    except Exception as exc:
        _load_error = str(exc)
        logger.exception("Model load failed: %s", exc)


def _get_model() -> Any:
    if _clf is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not available.",
        )
    return _clf


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
_bearer = HTTPBearer(auto_error=False)


def _require_auth(
    credentials: HTTPAuthorizationCredentials | None = Security(_bearer),
) -> None:
    if _AUTH_DISABLED:
        return
    if credentials is None or not any(
        hmac.compare_digest(credentials.credentials, key) for key in _valid_keys
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------
limiter = Limiter(key_func=get_remote_address)


# ---------------------------------------------------------------------------
# Body size enforcement middleware
# ---------------------------------------------------------------------------
class RequestBodyLimitMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        content_length = Headers(scope=scope).get("content-length")
        too_large = PlainTextResponse(
            f"Request body exceeds {_MAX_BODY_BYTES} bytes.",
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
        )
        if content_length:
            try:
                declared_size = int(content_length)
                if declared_size < 0:
                    raise ValueError
            except ValueError:
                await PlainTextResponse("Invalid Content-Length header.", status_code=400)(
                    scope, receive, send
                )
                return
            if declared_size > _MAX_BODY_BYTES:
                await too_large(scope, receive, send)
                return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > _MAX_BODY_BYTES:
                await too_large(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break

        replayed = False

        async def replay() -> Message:
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="HUG-IML Inference Server",
    description=(
        "High-performance interpretable rule-based ML inference server "
        "powered by HUGIMLClassifierNative."
    ),
    version="1.0.0",
    docs_url="/docs" if _ENABLE_DOCS else None,
    redoc_url="/redoc" if _ENABLE_DOCS else None,
    openapi_url="/openapi.json" if _ENABLE_DOCS else None,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(RequestBodyLimitMiddleware)

# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class PredictRequest(BaseModel):
    instances: list[dict[str, Any]] = Field(
        ...,
        description="List of feature dicts. Keys must match training features.",
        min_length=1,
        max_length=1_000,
    )
    return_proba: bool = Field(
        True,
        description="If true, return class probabilities in addition to labels.",
    )


class PredictResponse(BaseModel):
    predictions: list[int | str]
    probabilities: list[list[float]] | None = None
    latency_ms: float


class ExplainResponse(BaseModel):
    predictions: list[int | str]
    probabilities: list[list[float]] | None = None
    explanations: list[dict[str, Any]]
    latency_ms: float


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.on_event("startup")
async def _startup() -> None:
    _load_model_at_startup()


@app.get("/health", status_code=status.HTTP_200_OK)
async def health() -> dict[str, str]:
    """Liveness probe.  Returns 503 if model load failed."""
    if _load_error is not None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model load failed.",
        )
    return {"status": "ok"}


@app.get("/ready", status_code=status.HTTP_200_OK)
async def ready() -> dict[str, Any]:
    if _clf is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not yet loaded",
        )
    return {"status": "ready", "model_load_time_s": _load_time}


def _prediction_frame(clf: Any, instances: list[dict[str, Any]]) -> pd.DataFrame:
    expected = getattr(clf, "feature_names_in_", None)
    if expected is None:
        return pd.DataFrame(instances)
    names = [str(name) for name in expected]
    required = set(names)
    for index, row in enumerate(instances):
        if row.keys() != required:
            raise ValueError(f"Instance {index} features do not match the fitted model.")
    return pd.DataFrame.from_records(instances, columns=names)


def _score_request(
    clf: Any, req: PredictRequest, *, explain: bool
) -> tuple[list[int | str], list[list[float]] | None, list[dict[str, Any]], float]:
    started = time.perf_counter()
    budget_ms = getattr(clf, "max_predict_ms", None)

    def elapsed_ms() -> float:
        return (time.perf_counter() - started) * 1000

    def check_deadline() -> None:
        if budget_ms is not None and elapsed_ms() > budget_ms:
            raise HUGIMLTimeoutError("Prediction time budget exceeded.")

    predictions: list[int | str] = []
    probabilities: list[list[float]] | None = [] if req.return_proba else None
    explanations: list[dict[str, Any]] = []
    try:
        X = _prediction_frame(clf, req.instances)
        labels = clf.get_hug_features() if explain else []
        chunk_size = min(100, len(X)) if budget_ms is not None else len(X)
        for start in range(0, len(X), chunk_size):
            check_deadline()
            chunk = X.iloc[start : start + chunk_size]
            if probabilities is not None:
                probabilities.extend(clf.predict_proba(chunk).tolist())
                check_deadline()
            predictions.extend(clf.predict(chunk).tolist())
            check_deadline()
            if explain:
                matrix = clf.transform_patterns(chunk).tocsr()
                explanations.extend(
                    {"patterns": [str(labels[j]) for j in matrix.getrow(i).nonzero()[1]]}
                    for i in range(len(chunk))
                )
                check_deadline()
    except HUGIMLTimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Prediction time budget exceeded.",
        ) from exc
    except Exception as exc:
        logger.exception("Prediction request failed")
        raise HTTPException(status_code=400, detail="Invalid prediction request.") from exc
    return predictions, probabilities, explanations, round(elapsed_ms(), 3)


@app.post("/predict", response_model=PredictResponse)
@limiter.limit(f"{_RATE_LIMIT}/minute")
async def predict(
    request: Request,
    req: PredictRequest,
    _: None = Depends(_require_auth),
) -> PredictResponse:
    predictions, probabilities, _, latency_ms = _score_request(_get_model(), req, explain=False)
    return PredictResponse(predictions=predictions, probabilities=probabilities, latency_ms=latency_ms)


@app.post("/predict/explain", response_model=ExplainResponse)
@limiter.limit(f"{_RATE_LIMIT}/minute")
async def predict_explain(
    request: Request,
    req: PredictRequest,
    _: None = Depends(_require_auth),
) -> ExplainResponse:
    predictions, probabilities, explanations, latency_ms = _score_request(
        _get_model(), req, explain=True
    )
    return ExplainResponse(
        predictions=predictions,
        probabilities=probabilities,
        explanations=explanations,
        latency_ms=latency_ms,
    )


@app.get("/model/info")
async def model_info(_: None = Depends(_require_auth)) -> dict[str, Any]:
    """Return a redacted model summary suitable for operational monitoring.

    Raw HUG feature lists are not exposed to avoid leaking model internals.
    """
    clf = _get_model()
    summary = clf.model_summary()
    return {
        "summary": summary,
        "n_patterns": len(clf.get_hug_features()),
        "n_classes": len(clf.classes_.tolist()),
        "classes": clf.classes_.tolist(),
    }


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics(_: None = Depends(_require_auth)) -> PlainTextResponse:
    """Prometheus text-format metrics (if enabled)."""
    enabled = os.environ.get("HUGIML_PROMETHEUS_ENABLED", "true").lower() == "true"
    if not enabled:
        raise HTTPException(status_code=404, detail="Metrics not enabled")
    try:
        from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

        return PlainTextResponse(
            generate_latest().decode("utf-8"),
            media_type=CONTENT_TYPE_LATEST,
        )
    except ImportError:
        return PlainTextResponse(
            "# prometheus_client not installed\n",
            media_type="text/plain",
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    host = os.environ.get("HUGIML_HOST", "127.0.0.1")
    port = int(os.environ.get("HUGIML_PORT", "8080"))
    workers = int(os.environ.get("HUGIML_WORKERS", "1"))
    uvicorn.run(
        "server:app",
        host=host,
        port=port,
        workers=workers,
        access_log=True,
    )
