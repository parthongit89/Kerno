import hashlib
import json
import logging
import re
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import BASE_DIR, settings
from .db import (
    check_db_health,
    create_db_engine,
    init_db,
    record_prediction_log,
    upsert_registered_model,
)
from .schemas import MODEL_ID_PATTERN, FeatureSpec, ModelSpec, PredictRequest, PredictResponse

logger = logging.getLogger("kerno")
FRONTEND_DIR = BASE_DIR / "frontend"


class AppException(Exception):
    def __init__(self, status_code: int, error_code: str, message: str) -> None:
        self.status_code = status_code
        self.error_code = error_code
        self.message = message


@dataclass
class LoadedModel:
    spec: ModelSpec
    pipeline: Any
    model_path: Path
    mtime_ns: int
    sha256: str


@asynccontextmanager
async def lifespan(application: FastAPI):
    init_db(application.state.db_engine)
    yield
    if application.state.db_engine is not None:
        application.state.db_engine.dispose()


app = FastAPI(
    title="Kerno",
    version="0.1.0",
    description="Open-Source ML Model Registry & Interactive Playground",
    debug=settings.DEBUG,
    lifespan=lifespan,
)
app.state.models_dir = settings.KERNO_MODELS_DIR
app.state.registry_cache = {}  # type: dict[str, LoadedModel]
app.state.db_engine = create_db_engine(settings.DATABASE_URL)
# ponytail: in-memory sliding window per IP; swap for Redis/slowapi if scaling to multi-worker replicas
app.state.rate_buckets = defaultdict(deque)  # type: dict[str, deque[float]]
app.state.rate_limit_per_min = settings.KERNO_RATE_LIMIT_PER_MIN

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next) -> Response:
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        "img-src 'self' data:; "
        "connect-src 'self' https://*.onrender.com http://127.0.0.1:* http://localhost:*;"
    )
    return response


@app.exception_handler(AppException)
async def app_exception_handler(_: Request, exc: AppException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"success": False, "error": {"code": exc.error_code, "message": exc.message}},
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"success": False, "error": {"code": "VALIDATION_ERROR", "message": str(exc.errors())}},
    )


def _enforce_rate_limit(request: Request) -> None:
    limit = app.state.rate_limit_per_min
    if limit <= 0:
        return
    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    bucket = app.state.rate_buckets[client_ip]
    while bucket and now - bucket[0] > 60.0:
        bucket.popleft()
    if len(bucket) >= limit:
        raise AppException(status.HTTP_429_TOO_MANY_REQUESTS, "RATE_LIMITED", "Too many prediction requests.")
    bucket.append(now)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _discover_pairs(models_dir: Path) -> list[tuple[str, Path, Path]]:
    """Find (model_id, joblib_path, json_path) pairs in flat or subfolder layout."""
    if not models_dir.exists():
        return []

    pairs: list[tuple[str, Path, Path]] = []
    for joblib_path in sorted(models_dir.glob("*.joblib")):
        spec_path = joblib_path.with_suffix(".json")
        if spec_path.is_file():
            pairs.append((joblib_path.stem, joblib_path, spec_path))

    for sub in sorted(p for p in models_dir.iterdir() if p.is_dir()):
        spec_path = sub / "model_spec.json"
        joblibs = sorted(sub.glob("*.joblib"))
        if spec_path.is_file() and joblibs:
            pairs.append((sub.name, joblibs[0], spec_path))
    return pairs


def _load_registry(models_dir: Path, cache: dict[str, LoadedModel]) -> tuple[list[ModelSpec], list[dict[str, str]]]:
    """Synchronize in-memory cache with models_dir; reload only changed files."""
    specs: list[ModelSpec] = []
    errors: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    for fallback_id, model_path, spec_path in _discover_pairs(models_dir):
        try:
            raw = json.loads(spec_path.read_text(encoding="utf-8"))
            raw.setdefault("model_id", fallback_id)
            spec = ModelSpec.model_validate(raw)
            mtime_ns = max(model_path.stat().st_mtime_ns, spec_path.stat().st_mtime_ns)

            cached = cache.get(spec.model_id)
            if cached is None or cached.mtime_ns != mtime_ns:
                sha256 = _file_sha256(model_path)
                pipeline = joblib.load(model_path)
                cache[spec.model_id] = LoadedModel(
                    spec=spec, pipeline=pipeline, model_path=model_path, mtime_ns=mtime_ns, sha256=sha256
                )
                upsert_registered_model(
                    app.state.db_engine,
                    model_id=spec.model_id,
                    name=spec.name,
                    version=spec.version,
                    task=spec.task,
                    joblib_sha256=sha256,
                    spec_json=spec.model_dump_json(),
                )

            seen_ids.add(spec.model_id)
            specs.append(spec)
        except Exception as exc:
            logger.exception("Failed to load model pair %s", spec_path)
            errors.append({"file": spec_path.name, "message": str(exc)})

    for stale_id in list(cache.keys()):
        if stale_id not in seen_ids:
            del cache[stale_id]

    return specs, errors


def _parse_chat_message(message: str, features: list[FeatureSpec]) -> dict[str, Any]:
    """Parse JSON, key=value / key:value pairs, or comma-separated values from chat text."""
    text = message.strip()
    if not text:
        raise AppException(status.HTTP_400_BAD_REQUEST, "EMPTY_INPUT", "Prediction input cannot be empty.")

    if text.startswith("{"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as exc:
            raise AppException(status.HTTP_400_BAD_REQUEST, "INVALID_JSON", f"Malformed JSON input: {exc.msg}") from exc

    kv_matches = re.findall(r"([a-zA-Z0-9_.-]+)\s*[:=]\s*([^,;\n]+)", text)
    if kv_matches:
        return {k.strip(): v.strip().strip("\"'") for k, v in kv_matches}

    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) == len(features):
        return {feat.name: val for feat, val in zip(features, parts)}

    expected = ", ".join(f.name for f in features)
    raise AppException(
        status.HTTP_400_BAD_REQUEST,
        "UNPARSABLE_MESSAGE",
        f"Provide JSON, key=value pairs, or {len(features)} comma-separated values ({expected}).",
    )


def _coerce_feature(raw_val: Any, feat: FeatureSpec) -> Any:
    if raw_val is None or raw_val == "":
        if feat.default is not None:
            return feat.default
        if feat.required:
            raise AppException(status.HTTP_400_BAD_REQUEST, "MISSING_FEATURE", f"Missing required feature '{feat.name}'.")
        return None

    try:
        if feat.type == "integer":
            val: Any = int(float(raw_val)) if isinstance(raw_val, str) else int(raw_val)
        elif feat.type == "number":
            val = float(raw_val)
        elif feat.type == "boolean":
            if isinstance(raw_val, bool):
                val = raw_val
            elif str(raw_val).lower() in {"true", "1", "yes"}:
                val = True
            elif str(raw_val).lower() in {"false", "0", "no"}:
                val = False
            else:
                raise ValueError("expected boolean")
        else:
            val = str(raw_val)
    except (TypeError, ValueError) as exc:
        raise AppException(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_FEATURE_TYPE",
            f"Feature '{feat.name}' expects {feat.type}, got {raw_val!r}.",
        ) from exc

    if feat.type in {"integer", "number"}:
        if feat.min is not None and val < feat.min:
            raise AppException(status.HTTP_400_BAD_REQUEST, "OUT_OF_RANGE", f"'{feat.name}' must be >= {feat.min}.")
        if feat.max is not None and val > feat.max:
            raise AppException(status.HTTP_400_BAD_REQUEST, "OUT_OF_RANGE", f"'{feat.name}' must be <= {feat.max}.")

    if feat.choices is not None and val not in feat.choices:
        raise AppException(
            status.HTTP_400_BAD_REQUEST,
            "INVALID_CHOICE",
            f"'{feat.name}' must be one of {feat.choices}.",
        )
    return val


def _validate_inputs(raw_inputs: dict[str, Any], features: list[FeatureSpec]) -> dict[str, Any]:
    return {feat.name: _coerce_feature(raw_inputs.get(feat.name), feat) for feat in features}


def _to_json_scalar(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


@app.get("/api/health")
async def health() -> dict[str, Any]:
    specs, _ = _load_registry(app.state.models_dir, app.state.registry_cache)
    return {
        "success": True,
        "status": "ok",
        "models_loaded": len(specs),
        "database": check_db_health(app.state.db_engine),
    }


@app.get("/api/models")
async def list_models() -> dict[str, Any]:
    specs, errors = _load_registry(app.state.models_dir, app.state.registry_cache)
    return {"success": True, "models": [s.model_dump() for s in specs], "errors": errors}


@app.get("/api/models/{model_id}")
async def get_model(model_id: str) -> dict[str, Any]:
    if not MODEL_ID_PATTERN.match(model_id):
        raise AppException(status.HTTP_400_BAD_REQUEST, "INVALID_MODEL_ID", "Invalid model_id format.")
    _load_registry(app.state.models_dir, app.state.registry_cache)
    loaded = app.state.registry_cache.get(model_id)
    if loaded is None:
        raise AppException(status.HTTP_404_NOT_FOUND, "MODEL_NOT_FOUND", f"Model '{model_id}' not found.")
    return {"success": True, "model": loaded.spec.model_dump()}


@app.post("/predict/{model_id}", response_model=PredictResponse)
@app.post("/api/predict/{model_id}", response_model=PredictResponse)
async def predict(model_id: str, payload: PredictRequest, request: Request) -> PredictResponse:
    _enforce_rate_limit(request)

    if not MODEL_ID_PATTERN.match(model_id):
        raise AppException(status.HTTP_400_BAD_REQUEST, "INVALID_MODEL_ID", "Invalid model_id format.")

    _load_registry(app.state.models_dir, app.state.registry_cache)
    loaded = app.state.registry_cache.get(model_id)
    if loaded is None:
        raise AppException(status.HTTP_404_NOT_FOUND, "MODEL_NOT_FOUND", f"Model '{model_id}' not found.")

    try:
        if payload.inputs is not None:
            raw_inputs = payload.inputs
        elif payload.message is not None:
            raw_inputs = _parse_chat_message(payload.message, loaded.spec.features)
        else:
            raise AppException(status.HTTP_400_BAD_REQUEST, "MISSING_PAYLOAD", "Provide either 'inputs' or 'message'.")

        parsed_inputs = _validate_inputs(raw_inputs, loaded.spec.features)
    except AppException as exc:
        record_prediction_log(app.state.db_engine, model_id=model_id, status_code=exc.status_code, error_code=exc.error_code)
        raise

    df = pd.DataFrame([parsed_inputs], columns=[f.name for f in loaded.spec.features])
    started = time.perf_counter()
    try:
        raw_pred = loaded.pipeline.predict(df)[0]
        prediction = _to_json_scalar(raw_pred)

        probabilities: dict[str, float] | None = None
        if hasattr(loaded.pipeline, "predict_proba"):
            probs = loaded.pipeline.predict_proba(df)[0]
            classes = getattr(loaded.pipeline, "classes_", list(range(len(probs))))
            probabilities = {str(_to_json_scalar(cls)): round(float(p), 4) for cls, p in zip(classes, probs)}
    except Exception:
        logger.exception("Inference failed for model %s", model_id)
        record_prediction_log(app.state.db_engine, model_id=model_id, status_code=500, error_code="INFERENCE_ERROR")
        raise AppException(status.HTTP_500_INTERNAL_SERVER_ERROR, "INFERENCE_ERROR", "Internal inference error.")

    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    record_prediction_log(app.state.db_engine, model_id=model_id, status_code=200, latency_ms=latency_ms)
    return PredictResponse(
        model_id=model_id,
        prediction=prediction,
        probabilities=probabilities,
        parsed_inputs=parsed_inputs,
        latency_ms=latency_ms,
    )


if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
