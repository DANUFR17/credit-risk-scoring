"""
main.py — FastAPI application untuk Credit Risk Scoring API.

Endpoints:
    GET  /health              → Status model dan sistem
    POST /predict             → Prediksi satu aplikant + SHAP explanation
    POST /predict/bulk        → Prediksi banyak aplikant sekaligus
    GET  /model/info          → Detail model dan threshold
    GET  /docs                → Swagger UI (auto-generated)
    GET  /redoc               → ReDoc UI (auto-generated)

Cara run:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

Cara test:
    curl http://localhost:8000/health
    curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @tests/sample_request.json
"""

import time
import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Depends, Request, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from .schemas import (
    ApplicantFeatures,
    BulkPredictRequest, BulkPredictResponse,
    PredictionResponse,
    HealthResponse, ErrorResponse,
)
from .model import credit_risk_model, CreditRiskModel

# ── Logging ──
logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("credit_risk_api")


# ──────────────────────────────────────────────
# Lifespan — load model sekali saat startup
# ──────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager — dijalankan sekali saat app start dan stop.
    Model di-load di sini agar:
    - Tidak di-load ulang setiap request
    - Jika model gagal load, app langsung fail dengan pesan yang jelas
    - Semua worker process load model mereka sendiri
    """
    logger.info("Starting Credit Risk API...")
    try:
        credit_risk_model.load(models_dir="models")
        logger.info("Model loaded successfully.")
    except FileNotFoundError as e:
        logger.warning(f"Model files not found: {e}")
        logger.warning("API will start but /predict endpoints will return 503.")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise

    yield  # API running

    logger.info("Shutting down Credit Risk API...")


# ──────────────────────────────────────────────
# App initialization
# ──────────────────────────────────────────────

app = FastAPI(
    title       = "Credit Risk Scoring API",
    description = """
## Credit Risk Scoring API

Prediksi probabilitas default nasabah menggunakan **XGBoost + SHAP explainability**.

### Features
- **Single prediction** dengan SHAP explanation per nasabah
- **Bulk prediction** untuk scoring batch hingga 1000 aplikant
- **SHAP factors** — top risk drivers dan mitigators per prediksi
- **Pydantic validation** — semua input divalidasi otomatis
- **Swagger UI** — test endpoint langsung dari browser

### Model
- Algorithm: XGBoost (tuned dengan Optuna HPO)
- Dataset: Give Me Some Credit (150k aplikants)
- Metric: PR-AUC (imbalanced dataset)
- Explainability: SHAP TreeExplainer

### Quick Start
```bash
# Health check
curl http://localhost:8000/health

# Single prediction
curl -X POST http://localhost:8000/predict \\
  -H "Content-Type: application/json" \\
  -d '{
    "revolving_utilization": 0.42,
    "age": 45,
    "late_30_59_days": 0,
    "debt_ratio": 0.35,
    "monthly_income": 5000,
    "open_credit_lines": 8,
    "late_90_days": 0,
    "real_estate_loans": 1,
    "late_60_89_days": 0,
    "dependents": 2
  }'
```
    """,
    version     = "1.0.0",
    lifespan    = lifespan,
    docs_url    = "/docs",
    redoc_url   = "/redoc",
)

# ── CORS middleware (untuk Streamlit dan frontend lain) ──
app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],   # Ganti dengan domain spesifik di production
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)


# ──────────────────────────────────────────────
# Middleware — request logging & timing
# ──────────────────────────────────────────────

@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log setiap request beserta response time."""
    start  = time.time()
    response = await call_next(request)
    elapsed  = (time.time() - start) * 1000  # ms

    logger.info(
        f"{request.method} {request.url.path} "
        f"→ {response.status_code} ({elapsed:.1f}ms)"
    )
    response.headers["X-Response-Time-Ms"] = f"{elapsed:.1f}"
    return response


# ──────────────────────────────────────────────
# Dependency injection
# ──────────────────────────────────────────────

def get_model() -> CreditRiskModel:
    """
    FastAPI dependency yang memastikan model loaded sebelum endpoint dijalankan.

    Cara pakai di endpoint:
        async def predict(model: Annotated[CreditRiskModel, Depends(get_model)]):
            ...
    """
    if not credit_risk_model.is_loaded:
        raise HTTPException(
            status_code = status.HTTP_503_SERVICE_UNAVAILABLE,
            detail      = "Model is not loaded. Check server logs for details.",
        )
    return credit_risk_model


# ──────────────────────────────────────────────
# Exception handlers
# ──────────────────────────────────────────────

@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    """Handle Pydantic/business logic validation errors."""
    return JSONResponse(
        status_code = status.HTTP_422_UNPROCESSABLE_ENTITY,
        content     = ErrorResponse(
            error       = "Validation Error",
            detail      = str(exc),
            status_code = 422,
        ).model_dump(),
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Catch-all handler — jangan expose internal error ke client."""
    logger.exception(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code = status.HTTP_500_INTERNAL_SERVER_ERROR,
        content     = ErrorResponse(
            error       = "Internal Server Error",
            detail      = "An unexpected error occurred. Please try again.",
            status_code = 500,
        ).model_dump(),
    )


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.get(
    "/",
    tags     = ["Root"],
    summary  = "API info",
    include_in_schema = False,
)
async def root():
    return {
        "name"   : "Credit Risk Scoring API",
        "version": "1.0.0",
        "docs"   : "/docs",
        "health" : "/health",
    }


@app.get(
    "/health",
    response_model = HealthResponse,
    tags           = ["System"],
    summary        = "Health check",
    description    = "Returns model status and system uptime. Use this to verify the API is ready.",
)
async def health_check():
    return HealthResponse(
        status         = "ok" if credit_risk_model.is_loaded else "degraded",
        model_loaded   = credit_risk_model.is_loaded,
        model_version  = credit_risk_model.model_version,
        threshold      = credit_risk_model.threshold,
        n_features     = len(credit_risk_model.feature_names) if credit_risk_model.feature_names else 0,
        uptime_seconds = credit_risk_model.uptime_seconds,
    )


@app.get(
    "/model/info",
    tags        = ["System"],
    summary     = "Model metadata",
    description = "Returns model training details, best hyperparameters, and evaluation metrics.",
)
async def model_info(model: Annotated[CreditRiskModel, Depends(get_model)]):
    if not model.metadata:
        return {"message": "No metadata available"}
    return model.metadata


@app.post(
    "/predict",
    response_model      = PredictionResponse,
    status_code         = status.HTTP_200_OK,
    tags                = ["Prediction"],
    summary             = "Predict default probability for one applicant",
    description         = """
Score a single credit applicant and return:
- Default probability and risk label (LOW/MEDIUM/HIGH)
- Decision (DEFAULT or SAFE) based on optimized threshold
- **Top 3 SHAP risk factors** — features that increase default risk for this specific applicant
- **Top 3 SHAP mitigators** — features that decrease default risk
- Plain-English explanation summary

The SHAP factors allow you to explain **why** the model made this decision,
which is required for regulatory compliance (Basel III, OJK).
    """,
    responses           = {
        200: {"description": "Successful prediction with SHAP explanation"},
        422: {"description": "Input validation failed", "model": ErrorResponse},
        503: {"description": "Model not loaded"},
    },
)
async def predict_single(
    applicant: ApplicantFeatures,
    model    : Annotated[CreditRiskModel, Depends(get_model)],
):
    """
    Single applicant scoring endpoint.

    All input fields are validated by Pydantic before reaching this function:
    - Type checking (int, float, Optional)
    - Range checking (ge=, le=)
    - Custom business rules (age cannot be 0, late_90 consistency check)
    """
    logger.info(f"Predicting for applicant age={applicant.age}, income={applicant.monthly_income}")

    try:
        result = model.predict_one(applicant)
    except Exception as e:
        logger.exception(f"Prediction failed: {e}")
        raise HTTPException(
            status_code = status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail      = f"Prediction error: {str(e)}",
        )

    logger.info(
        f"Result: {result.prediction} | P(default)={result.probability:.4f} | "
        f"risk={result.risk_label}"
    )
    return result


@app.post(
    "/predict/bulk",
    response_model  = BulkPredictResponse,
    status_code     = status.HTTP_200_OK,
    tags            = ["Prediction"],
    summary         = "Batch scoring for multiple applicants",
    description     = """
Score up to **1000 applicants** in a single request.

More efficient than calling /predict in a loop because:
- Preprocessing runs as a single batch
- XGBoost inference runs as a single batch
- SHAP values computed for all applicants at once

Returns summary statistics (default_count, default_rate) plus individual results.
    """,
)
async def predict_bulk(
    request: BulkPredictRequest,
    model  : Annotated[CreditRiskModel, Depends(get_model)],
):
    n = len(request.applicants)
    logger.info(f"Bulk prediction for {n} applicants")

    try:
        results = model.predict_bulk(request.applicants)
    except Exception as e:
        logger.exception(f"Bulk prediction failed: {e}")
        raise HTTPException(
            status_code = status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail      = f"Bulk prediction error: {str(e)}",
        )

    default_count = sum(1 for r in results if r.prediction == "DEFAULT")
    logger.info(f"Bulk done: {default_count}/{n} predicted DEFAULT ({default_count/n:.1%})")

    return BulkPredictResponse(
        total         = n,
        default_count = default_count,
        safe_count    = n - default_count,
        default_rate  = round(default_count / n, 4),
        results       = results,
    )
