"""
transformers.py — Custom sklearn transformers untuk credit risk preprocessing.

File ini HARUS ada di kedua tempat:
  - Di notebook: diimport sebelum joblib.dump()
  - Di FastAPI  : diimport sebelum joblib.load()

Dengan begitu joblib bisa reconstruct object dengan benar karena
module path-nya konsisten: `api.transformers.SentinelCapper`

Cara pakai di notebook:
    import sys
    sys.path.insert(0, '..')          # kalau notebook ada di subfolder
    from api.transformers import SentinelCapper, FeatureEngineer, build_preprocessing_pipeline

Cara pakai di FastAPI (model.py):
    from .transformers import SentinelCapper, FeatureEngineer
"""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer


class SentinelCapper(BaseEstimator, TransformerMixin):
    """
    Mengganti sentinel values (96, 97, 98, 99) pada late payment columns
    dengan nilai cap yang realistis.

    Latar belakang: nilai 96/98/99 di dataset Give Me Some Credit
    adalah placeholder untuk 'unknown/extreme' — bukan angka nyata.
    """
    def __init__(self, columns: list, sentinel_values: list = None, cap: int = 10):
        self.columns         = columns
        self.sentinel_values = sentinel_values if sentinel_values else [96, 97, 98, 99]
        self.cap             = cap

    def fit(self, X, y=None):
        return self  # stateless

    def transform(self, X):
        X = X.copy()
        for col in self.columns:
            if col in X.columns:
                X.loc[X[col].isin(self.sentinel_values), col] = self.cap
        return X


class AgeCorrector(BaseEstimator, TransformerMixin):
    """
    Mengganti age == 0 dengan median age dari training set.
    Median disimpan saat fit() agar konsisten di inference.
    """
    def __init__(self, column: str = "age"):
        self.column     = column
        self.median_age_: float = None

    def fit(self, X, y=None):
        valid            = X.loc[X[self.column] > 0, self.column]
        self.median_age_ = float(valid.median())
        return self

    def transform(self, X):
        X = X.copy()
        X.loc[X[self.column] == 0, self.column] = self.median_age_
        return X


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Menambahkan fitur-fitur baru yang meningkatkan signal prediktif.
    Semua threshold dipelajari dari training data saat fit().
    """
    def __init__(self):
        self.income_median_:    float = None
        self.util_q75_:         float = None

    def fit(self, X, y=None):
        self.income_median_ = float(X["monthly_income"].median())
        self.util_q75_      = float(X["revolving_util"].quantile(0.75))
        return self

    def transform(self, X):
        X = X.copy()

        # Total late payment events (ringkasan 3 kolom terpisah)
        X["total_late"] = X["late_30_59"] + X["late_60_89"] + X["late_90"]

        # Binary: pernah terlambat sama sekali?
        X["ever_late"] = (
            (X["late_30_59"] > 0) | (X["late_60_89"] > 0) | (X["late_90"] > 0)
        ).astype(int)

        # Binary: utilization di atas Q75 training set?
        X["high_util"] = (X["revolving_util"] > self.util_q75_).astype(int)

        # Binary: income di bawah median training set?
        X["low_income"] = (
            X["monthly_income"].fillna(0) < self.income_median_
        ).astype(int)

        return X


# ──────────────────────────────────────────────
# Factory function — buat preprocessing pipeline
# ──────────────────────────────────────────────

LATE_COLS = ["late_30_59", "late_60_89", "late_90"]

# Kolom setelah FeatureEngineer menambah 4 kolom baru
ALL_FEATURE_COLS = [
    "revolving_util", "age", "late_30_59", "debt_ratio", "monthly_income",
    "open_credit_lines", "late_90", "real_estate_loans", "late_60_89", "dependents",
    "total_late", "ever_late", "high_util", "low_income",
]
COLS_WITH_MISSING = ["monthly_income", "dependents"]
COLS_NO_MISSING   = [c for c in ALL_FEATURE_COLS if c not in COLS_WITH_MISSING]


def build_preprocessing_pipeline() -> Pipeline:
    """
    Factory function yang membuat preprocessing pipeline baru.

    Dipakai di notebook untuk fit() dan di tests untuk verifikasi.
    Selalu gunakan fungsi ini — jangan buat pipeline secara manual
    agar struktur konsisten antara training dan inference.

    Returns:
        sklearn.Pipeline yang belum di-fit
    """
    column_transformer = ColumnTransformer(
        transformers=[
            (
                "impute_and_scale",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler",  RobustScaler()),
                ]),
                COLS_WITH_MISSING,
            ),
            (
                "scale_only",
                RobustScaler(),
                COLS_NO_MISSING,
            ),
        ],
        remainder                  = "drop",
        verbose_feature_names_out  = False,
    )

    return Pipeline([
        ("sentinel_capper",  SentinelCapper(columns=LATE_COLS)),
        ("age_corrector",    AgeCorrector(column="age")),
        ("feature_engineer", FeatureEngineer()),
        ("preprocessor",     column_transformer),
    ])
