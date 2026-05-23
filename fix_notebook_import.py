"""
FIX untuk Phase 2 notebook (02_preprocessing.ipynb)
====================================================

Masalah:
    joblib.dump() menyimpan referensi module path ke class.
    Class yang didefinisikan di notebook disimpan sebagai '__main__.SentinelCapper'.
    Saat FastAPI load pickle, Python cari 'api.transformers.SentinelCapper' — tidak ketemu '__main__'.

Solusi:
    Definisikan custom transformers di api/transformers.py (sudah ada),
    lalu IMPORT dari sana di notebook — jangan re-define di notebook.

Tambahkan cell ini di AWAL notebook 02_preprocessing.ipynb,
SEBELUM mendefinisikan SentinelCapper, AgeCorrector, FeatureEngineer:
"""

# ── Tambahkan ini di cell pertama notebook ──────────────────────
import sys
import os

# Arahkan ke root project (folder yang berisi api/)
# Sesuaikan path ini dengan struktur folder kamu:
#   credit-risk-scoring/
#   ├── api/
#   │   ├── transformers.py   ← class ada di sini
#   │   └── ...
#   └── notebooks/
#       └── 02_preprocessing.ipynb  ← notebook ada di sini

project_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import transformers dari api/ — JANGAN re-define di notebook
from api.transformers import (
    SentinelCapper,
    AgeCorrector,
    FeatureEngineer,
    build_preprocessing_pipeline,
    LATE_COLS,
    ALL_FEATURE_COLS,
    COLS_WITH_MISSING,
    COLS_NO_MISSING,
)

print("Transformers imported from api/transformers.py")
print("Pipeline akan di-save dengan module path: api.transformers.SentinelCapper")
print("FastAPI bisa load pickle ini karena class tersedia di api.transformers")

# ── Sekarang buat dan fit pipeline seperti biasa ──────────────────
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
import joblib

# Gunakan factory function dari transformers.py
preprocessing_pipeline = build_preprocessing_pipeline()
preprocessing_pipeline.fit(X_train)

# Save — sekarang path-nya 'api.transformers.SentinelCapper', bukan '__main__'
joblib.dump(preprocessing_pipeline, "models/preprocessing_pipeline.pkl")
print("Pipeline saved. FastAPI sekarang bisa load ini tanpa AttributeError.")
