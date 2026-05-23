"""
schemas.py — Pydantic v2 request & response models untuk Credit Risk API.

Kenapa Pydantic untuk FastAPI?
- Validasi otomatis saat request masuk — tidak perlu manual if/else checks
- Auto-generate OpenAPI/Swagger docs dari schema
- Type coercion — string "0.5" otomatis jadi float 0.5
- Custom validator untuk business rules (contoh: age tidak boleh 0)
"""

from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Literal, Optional
from enum import Enum


# ──────────────────────────────────────────────
# Enums
# ──────────────────────────────────────────────

class RiskLabel(str, Enum):
    LOW    = "LOW"
    MEDIUM = "MEDIUM"
    HIGH   = "HIGH"

class PredictionLabel(str, Enum):
    DEFAULT = "DEFAULT"
    SAFE    = "SAFE"


# ──────────────────────────────────────────────
# Request Schemas
# ──────────────────────────────────────────────

class ApplicantFeatures(BaseModel):
    """
    Input schema untuk satu aplikasi kredit.

    Semua field memiliki:
    - Type annotation  → FastAPI validate tipe data
    - Field(ge=, le=)  → range validation
    - description      → muncul di Swagger docs
    - examples         → ditampilkan di Swagger UI

    Sentinel values (96/98/99) ditolak di sini — harus sudah di-handle sebelum request.
    """

    revolving_utilization: float = Field(
        ...,
        ge=0.0, le=2.0,
        description="Revolving credit utilization rate (0–2.0; >1.0 = over-limit)",
        examples=[0.42],
    )
    age: int = Field(
        ...,
        ge=18, le=120,
        description="Applicant age in years",
        examples=[45],
    )
    late_30_59_days: int = Field(
        ...,
        ge=0, le=20,
        description="Number of times 30–59 days past due (not worse) in last 2 years",
        examples=[0],
    )
    debt_ratio: float = Field(
        ...,
        ge=0.0, le=100.0,
        description="Monthly debt payments / monthly gross income",
        examples=[0.35],
    )
    monthly_income: Optional[float] = Field(
        default=None,
        ge=0.0, le=10_000_000.0,
        description="Monthly gross income in USD. Null if unknown.",
        examples=[5000.0],
    )
    open_credit_lines: int = Field(
        ...,
        ge=0, le=60,
        description="Number of open loans and lines of credit",
        examples=[8],
    )
    late_90_days: int = Field(
        ...,
        ge=0, le=20,
        description="Number of times 90+ days past due",
        examples=[0],
    )
    real_estate_loans: int = Field(
        ...,
        ge=0, le=30,
        description="Number of mortgage and real estate loans/lines",
        examples=[1],
    )
    late_60_89_days: int = Field(
        ...,
        ge=0, le=20,
        description="Number of times 60–89 days past due",
        examples=[0],
    )
    dependents: Optional[int] = Field(
        default=None,
        ge=0, le=20,
        description="Number of dependents (excluding self/spouse). Null if unknown.",
        examples=[2],
    )

    # ── Custom field validators ──────────────────────────────

    @field_validator("revolving_utilization")
    @classmethod
    def warn_high_utilization(cls, v: float) -> float:
        # Nilai sangat tinggi biasanya error input, bukan data valid
        if v > 1.5:
            raise ValueError(
                f"revolving_utilization={v} seems unusually high (>1.5). "
                "Please verify this is not a data entry error."
            )
        return v

    @field_validator("debt_ratio")
    @classmethod
    def cap_extreme_debt_ratio(cls, v: float) -> float:
        # Debt ratio > 10 biasanya error (bukan 1000% debt ratio)
        if v > 10.0:
            raise ValueError(
                f"debt_ratio={v} exceeds 10.0. "
                "Values >10 are likely data errors. Check units (should be ratio, not percentage)."
            )
        return v

    @model_validator(mode="after")
    def validate_late_consistency(self) -> "ApplicantFeatures":
        """
        Business rule: late_90 tidak boleh lebih dari late_30_59.
        Seseorang yang 90 hari late pasti juga pernah 30 hari late.
        """
        if self.late_90_days > self.late_30_59_days + self.late_60_89_days + 1:
            raise ValueError(
                "late_90_days is inconsistently higher than combined earlier late payments. "
                "Please verify the input data."
            )
        return self

    model_config = {
        "json_schema_extra": {
            "example": {
                "revolving_utilization": 0.42,
                "age": 45,
                "late_30_59_days": 0,
                "debt_ratio": 0.35,
                "monthly_income": 5000.0,
                "open_credit_lines": 8,
                "late_90_days": 0,
                "real_estate_loans": 1,
                "late_60_89_days": 0,
                "dependents": 2,
            }
        }
    }


class BulkPredictRequest(BaseModel):
    """Request schema untuk bulk prediction (banyak aplikant sekaligus)."""
    applicants: list[ApplicantFeatures] = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="List of applicants to score (max 1000 per request)",
    )


# ──────────────────────────────────────────────
# Response Schemas
# ──────────────────────────────────────────────

class SHAPFactor(BaseModel):
    """Satu SHAP factor — satu fitur yang berkontribusi pada prediksi."""
    feature:     str   = Field(..., description="Internal feature name")
    description: str   = Field(..., description="Human-readable feature description")
    value:       float = Field(..., description="Actual (preprocessed) feature value for this applicant")
    shap_impact: float = Field(..., description="SHAP contribution to default probability (positive = increases risk)")
    direction:   Literal["increases_risk", "decreases_risk"] = Field(
        ..., description="Direction of impact"
    )


class PredictionResponse(BaseModel):
    """
    Response schema untuk single /predict endpoint.
    Mengembalikan prediksi + probabilitas + SHAP explanation.
    """

    # Core prediction
    prediction:     PredictionLabel = Field(..., description="DEFAULT or SAFE")
    probability:    float           = Field(..., ge=0.0, le=1.0,
                                            description="Probability of default (0–1)")
    risk_label:     RiskLabel       = Field(...,
                                            description="Categorical risk bucket (LOW/MEDIUM/HIGH)")
    threshold_used: float           = Field(...,
                                            description="Decision threshold applied")

    # Baseline context
    baseline_probability: float = Field(
        ..., description="Model's average default probability across all applicants (SHAP expected value)"
    )
    probability_vs_baseline: float = Field(
        ..., description="How much higher/lower than baseline this applicant is (probability - baseline)"
    )

    # SHAP explanation
    top_risk_factors:     list[SHAPFactor] = Field(
        ..., description="Top 3 features that INCREASE default risk for this applicant"
    )
    top_mitigators:       list[SHAPFactor] = Field(
        ..., description="Top 3 features that DECREASE default risk for this applicant"
    )
    explanation_summary:  str = Field(
        ..., description="One-sentence plain-English summary of the prediction"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "prediction": "HIGH_RISK",
                "probability": 0.7234,
                "risk_label": "HIGH",
                "threshold_used": 0.35,
                "baseline_probability": 0.067,
                "probability_vs_baseline": 0.6564,
                "top_risk_factors": [
                    {
                        "feature": "revolving_util",
                        "description": "Revolving credit utilization rate",
                        "value": 1.2,
                        "shap_impact": 0.1823,
                        "direction": "increases_risk"
                    }
                ],
                "top_mitigators": [
                    {
                        "feature": "age",
                        "description": "Applicant age",
                        "value": 0.5,
                        "shap_impact": -0.0412,
                        "direction": "decreases_risk"
                    }
                ],
                "explanation_summary": "P(default)=72.3%. Top risk: high revolving utilization (+0.1823). Top mitigator: age (-0.0412)."
            }
        }
    }


class BulkPredictItem(BaseModel):
    """Satu item dalam response bulk prediction."""
    index:      int                = Field(..., description="Index in original request list")
    prediction: PredictionLabel
    probability: float             = Field(..., ge=0.0, le=1.0)
    risk_label:  RiskLabel
    top_risk_factors: list[SHAPFactor] = Field(..., description="Top 3 risk factors")
    explanation_summary: str


class BulkPredictResponse(BaseModel):
    """Response schema untuk /predict/bulk."""
    total:        int                  = Field(..., description="Total applicants processed")
    default_count: int                 = Field(..., description="Number predicted as DEFAULT")
    safe_count:   int                  = Field(..., description="Number predicted as SAFE")
    default_rate: float                = Field(..., description="Proportion predicted as DEFAULT")
    results:      list[BulkPredictItem]


class HealthResponse(BaseModel):
    """Response schema untuk /health endpoint."""
    status:        Literal["ok", "degraded", "error"]
    model_loaded:  bool
    model_version: str
    threshold:     float
    n_features:    int
    uptime_seconds: float

    model_config = {"protected_namespaces": ()}


class ErrorResponse(BaseModel):
    """Standard error response."""
    error:   str
    detail:  str
    status_code: int
