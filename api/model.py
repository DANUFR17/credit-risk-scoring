"""
model.py — Model loading, preprocessing, inference, dan SHAP explanation.

Dipisah dari main.py agar:
- Mudah di-unit test secara terpisah
- Model bisa di-swap tanpa ubah API layer
- Logic bisnis tidak bercampur dengan routing
"""

import numpy as np
import pandas as pd
import joblib
import json
import shap
import xgboost as xgb
import time
from pathlib import Path
from typing import Optional

# PENTING: import transformers agar joblib bisa reconstruct
# SentinelCapper, AgeCorrector, FeatureEngineer saat load pickle
from .transformers import (
    SentinelCapper,
    AgeCorrector,
    FeatureEngineer,
    build_preprocessing_pipeline,
)  # noqa: F401

from .schemas import (
    ApplicantFeatures, PredictionResponse, BulkPredictItem,
    SHAPFactor, RiskLabel, PredictionLabel,
)


# ── Feature name mapping: API field name → internal preprocessing name ──
# Penting: urutan ini harus persis sama dengan urutan saat training
FIELD_TO_FEATURE = {
    "revolving_utilization": "revolving_util",
    "age":                   "age",
    "late_30_59_days":       "late_30_59",
    "debt_ratio":            "debt_ratio",
    "monthly_income":        "monthly_income",
    "open_credit_lines":     "open_credit_lines",
    "late_90_days":          "late_90",
    "real_estate_loans":     "real_estate_loans",
    "late_60_89_days":       "late_60_89",
    "dependents":            "dependents",
}

FEATURE_DESCRIPTIONS = {
    "revolving_util":    "Revolving credit utilization rate",
    "age":               "Applicant age",
    "late_30_59":        "Times 30-59 days past due",
    "debt_ratio":        "Monthly debt-to-income ratio",
    "monthly_income":    "Monthly income",
    "open_credit_lines": "Number of open credit lines",
    "late_90":           "Times 90+ days past due",
    "real_estate_loans": "Real estate loans or lines",
    "late_60_89":        "Times 60-89 days past due",
    "dependents":        "Number of dependents",
    "total_late":        "Total late payment events",
    "ever_late":         "Has any late payment history",
    "high_util":         "High credit utilization flag",
    "low_income":        "Below-median income flag",
}


def get_risk_label(probability: float) -> RiskLabel:
    """Convert probability ke categorical risk bucket."""
    if probability < 0.20:
        return RiskLabel.LOW
    elif probability < 0.50:
        return RiskLabel.MEDIUM
    else:
        return RiskLabel.HIGH


class CreditRiskModel:
    """
    Wrapper class yang menyimpan semua komponen model dalam satu objek.

    Diinstansiasi sekali saat startup (lifespan di main.py),
    lalu di-share ke semua request via dependency injection.

    Pattern ini memastikan model hanya di-load sekali,
    bukan setiap kali ada request.
    """

    def __init__(self):
        self.model:                 Optional[xgb.XGBClassifier] = None
        self.preprocessing_pipeline = None
        self.explainer:             Optional[shap.TreeExplainer] = None
        self.feature_names:         Optional[list[str]] = None
        self.metadata:              Optional[dict] = None
        self.threshold:             float = 0.35
        self.model_version:         str = "unknown"
        self._startup_time:         float = time.time()
        self._loaded:               bool = False

    def load(self, models_dir: str = "models") -> None:
        """
        Load semua artifacts dari disk.
        Dipanggil sekali saat aplikasi start (bukan per-request).
        """
        models_path = Path(models_dir)

        # ── Load model ──
        model_path = models_path / "xgb_best_model.ubj"
        pkl_path   = models_path / "xgb_best_model.pkl"

        if model_path.exists():
            self.model = xgb.XGBClassifier()
            self.model.load_model(str(model_path))
        elif pkl_path.exists():
            self.model = joblib.load(str(pkl_path))
        else:
            raise FileNotFoundError(
                f"No model found at {model_path} or {pkl_path}. "
                "Run Phase 3 notebook first."
            )

        # ── Load preprocessing pipeline ──
        prep_path = models_path / "preprocessing_pipeline.pkl"
        if prep_path.exists():
            self.preprocessing_pipeline = joblib.load(str(prep_path))
        else:
            raise FileNotFoundError(f"Preprocessing pipeline not found: {prep_path}")

        # ── Load SHAP explainer ──
        self.explainer = shap.TreeExplainer(self.model)

        # ── Load feature names ──
        feat_path = models_path / "feature_names.pkl"
        if feat_path.exists():
            self.feature_names = joblib.load(str(feat_path))

        # ── Load metadata ──
        meta_path = models_path / "model_metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                self.metadata = json.load(f)
            self.threshold     = self.metadata.get("best_threshold", 0.35)
            self.model_version = self.metadata.get("model_version", "1.0.0")

        self._loaded = True
        print(f"[CreditRiskModel] Loaded successfully.")
        print(f"  Model version : {self.model_version}")
        print(f"  Threshold     : {self.threshold}")
        print(f"  Features      : {len(self.feature_names) if self.feature_names else 'unknown'}")

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def uptime_seconds(self) -> float:
        return time.time() - self._startup_time

    def _applicant_to_dataframe(self, applicant: ApplicantFeatures) -> pd.DataFrame:
        """
        Convert Pydantic model → pandas DataFrame dengan nama kolom
        yang sesuai dengan training data.
        """
        raw = {
            internal_name: getattr(applicant, api_field)
            for api_field, internal_name in FIELD_TO_FEATURE.items()
        }
        return pd.DataFrame([raw])

    def _get_shap_factors(
        self,
        shap_values: np.ndarray,
        feature_names: list[str],
        feature_values: pd.Series,
        top_n: int = 3,
    ) -> tuple[list[SHAPFactor], list[SHAPFactor]]:
        """
        Extract top N risk factors dan mitigators dari SHAP values.

        Returns:
            risk_factors:  Top N fitur yang NAIKAN prob default (SHAP positif terbesar)
            mitigators:    Top N fitur yang TURUNKAN prob default (SHAP negatif terbesar)
        """
        shap_series = pd.Series(shap_values, index=feature_names)

        risk_factors = [
            SHAPFactor(
                feature     = feat,
                description = FEATURE_DESCRIPTIONS.get(feat, feat),
                value = round(float(feature_values[feat]), 4),
                shap_impact = round(float(val), 4),
                direction   = "increases_risk",
            )
            for feat, val in shap_series.nlargest(top_n).items()
        ]

        mitigators = [
            SHAPFactor(
                feature     = feat,
                description = FEATURE_DESCRIPTIONS.get(feat, feat),
                value = round(float(feature_values[feat]), 4),
                shap_impact = round(float(val), 4),
                direction   = "decreases_risk",
            )
            for feat, val in shap_series.nsmallest(top_n).items()
        ]

        return risk_factors, mitigators

    def predict_one(self, applicant: ApplicantFeatures) -> PredictionResponse:
        """
        Predict default probability dan generate SHAP explanation
        untuk satu aplikant.

        Flow:
        1. Convert Pydantic → DataFrame
        2. Preprocessing pipeline (impute, scale, feature engineering)
        3. XGBoost predict_proba
        4. SHAP TreeExplainer
        5. Build response
        """
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call model.load() first.")

        # ── Step 1: Prepare input ──
        X_raw = self._applicant_to_dataframe(applicant)

        # ── Step 2: Preprocess ──
        X_prep = self.preprocessing_pipeline.transform(X_raw)
        feat_names = self.feature_names or [f"f{i}" for i in range(X_prep.shape[1])]
        X_df = pd.DataFrame(X_prep, columns=feat_names)

        # ── Step 3: Predict ──
        probability = float(self.model.predict_proba(X_df)[0, 1])
        prediction  = PredictionLabel.DEFAULT if probability >= self.threshold else PredictionLabel.SAFE
        risk_label  = get_risk_label(probability)

        # ── Step 4: SHAP explanation ──
        shap_values = self.explainer.shap_values(X_df)  # shape: (1, n_features)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        baseline    = float(np.array(self.explainer.expected_value).mean())

        risk_factors, mitigators = self._get_shap_factors(
            shap_values=shap_values[0],
            feature_names=feat_names,
            feature_values=X_df.iloc[0],
            top_n=3,
        )

        # ── Step 5: Build explanation summary ──
        top_risk = risk_factors[0] if risk_factors else None
        top_mit  = mitigators[0]   if mitigators   else None

        summary = (
            f"P(default)={probability:.1%}. "
            + (f"Top risk: {top_risk.description} (SHAP: +{top_risk.shap_impact:.4f}). " if top_risk else "")
            + (f"Top mitigator: {top_mit.description} (SHAP: {top_mit.shap_impact:.4f})." if top_mit else "")
        )

        return PredictionResponse(
            prediction              = prediction,
            probability             = round(probability, 4),
            risk_label              = risk_label,
            threshold_used          = self.threshold,
            baseline_probability    = round(baseline, 4),
            probability_vs_baseline = round(probability - baseline, 4),
            top_risk_factors        = risk_factors,
            top_mitigators          = mitigators,
            explanation_summary     = summary,
        )

    def predict_bulk(
        self,
        applicants: list[ApplicantFeatures],
        top_n: int = 3,
    ) -> list[BulkPredictItem]:
        """
        Batch prediction untuk multiple applicants.
        Lebih efisien dari loop predict_one karena preprocessing & inference dilakukan sekaligus.
        """
        if not self._loaded:
            raise RuntimeError("Model not loaded.")

        # ── Batch preprocessing ──
        rows = [
            {internal: getattr(app, api_field)
             for api_field, internal in FIELD_TO_FEATURE.items()}
            for app in applicants
        ]
        X_raw  = pd.DataFrame(rows)
        X_prep = self.preprocessing_pipeline.transform(X_raw)
        feat_names = self.feature_names or [f"f{i}" for i in range(X_prep.shape[1])]
        X_df   = pd.DataFrame(X_prep, columns=feat_names)

        # ── Batch inference ──
        probabilities = self.model.predict_proba(X_df)[:, 1]

        # ── Batch SHAP ──
        shap_values_all = self.explainer.shap_values(X_df)  # shape: (n, n_features)

        results = []
        for i, (prob, shap_vals) in enumerate(zip(probabilities, shap_values_all)):
            prob       = float(prob)
            prediction = PredictionLabel.DEFAULT if prob >= self.threshold else PredictionLabel.SAFE
            risk_label = get_risk_label(prob)

            risk_factors, _ = self._get_shap_factors(
                shap_values=shap_vals,
                feature_names=feat_names,
                feature_values=X_df.iloc[i],
                top_n=top_n,
            )

            top_risk = risk_factors[0] if risk_factors else None
            summary  = (
                f"P(default)={prob:.1%}. "
                + (f"Top risk: {top_risk.description} (+{top_risk.shap_impact:.4f})." if top_risk else "")
            )

            results.append(BulkPredictItem(
                index               = i,
                prediction          = prediction,
                probability         = round(prob, 4),
                risk_label          = risk_label,
                top_risk_factors    = risk_factors,
                explanation_summary = summary,
            ))

        return results


# ── Singleton instance ──
# Diinstansiasi sekali, di-share via FastAPI dependency injection
credit_risk_model = CreditRiskModel()
