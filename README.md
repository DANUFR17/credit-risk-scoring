# Credit Risk Scoring

Prediksi probabilitas default nasabah menggunakan **XGBoost + SHAP explainability**, dilengkapi FastAPI backend dan Streamlit dashboard.

## Tech Stack

| Layer | Tools |
|---|---|
| Data & EDA | pandas, matplotlib, seaborn, missingno |
| Preprocessing | scikit-learn Pipeline, imbalanced-learn (SMOTE), RobustScaler |
| Modeling | XGBoost, Optuna HPO |
| Explainability | SHAP TreeExplainer |
| API | FastAPI, Pydantic v2, uvicorn |
| Dashboard | Streamlit |
| Testing | pytest |
| Containerization | Docker, docker-compose |

## Struktur Project

```
credit-risk-scoring/
├── api/                          ← FastAPI backend
│   ├── __init__.py
│   ├── main.py                   ← App, routes, middleware
│   ├── model.py                  ← Model loading, inference, SHAP
│   ├── schemas.py                ← Pydantic request/response models
│   └── transformers.py           ← Custom sklearn transformers (SentinelCapper, FeatureEngineer)
│
├── app/                          ← Streamlit dashboard
│
├── data/                         ← Dataset (tidak di-commit)
│
├── models/                       ← Trained artifacts (tidak di-commit)
│   ├── xgb_best_model.ubj        ← XGBoost model (native format)
│   ├── xgb_best_model.pkl        ← XGBoost model (sklearn compat)
│   ├── preprocessing_pipeline.pkl← Fitted preprocessing pipeline
│   ├── full_pipeline.pkl         ← Pipeline lengkap (termasuk SMOTE)
│   ├── feature_names.pkl         ← Feature names setelah preprocessing
│   ├── model_metadata.json       ← Threshold, metrics, best params
│   ├── optuna_study.pkl          ← Optuna study object
│   └── shap/
│       ├── explainer.pkl         ← SHAP TreeExplainer
│       ├── feature_descriptions.json
│       ├── feature_importance_shap.csv
│       ├── shap_values_test.csv
│       └── shap_values_test.parquet
│
├── notebooks/                    ← Tahapan pengerjaan project
│   ├── 01_eda.ipynb              ← Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb   ← Pipeline preprocessing + SMOTE
│   ├── 03_modeling.ipynb        ← XGBoost + Optuna HPO
│   └── 04_shap.ipynb            ← SHAP explainability
│
├── reports/                      ← Output figures dari notebook
│
├── src/                          ← Utility scripts
│
├── tests/                        ← Unit tests
│   ├── test_schemas.py
│   └── sample_request.json
│
├── docker-compose.yml
├── Dockerfile
├── fix_notebook_import.py        ← Panduan fix joblib pickle error
└── requirements.txt
```

## Setup

```bash
# 1. Clone repo & buat virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate    # Mac/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Jalankan notebook secara berurutan
#    notebooks/01_eda.ipynb
#    notebooks/02_preprocessing.ipynb
#    notebooks/03_modeling.ipynb
#    notebooks/04_shap.ipynb
#    → artifacts tersimpan otomatis ke models/

# 4. Jalankan API
uvicorn api.main:app --reload --port 8000

# 5. Jalankan dashboard (terminal terpisah)
streamlit run app/dashboard.py
```

> **Catatan:** Jalankan notebook dulu sebelum API. Folder `models/` harus berisi artifacts hasil training.

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Status model dan uptime |
| GET | `/model/info` | Metadata model dan evaluation metrics |
| POST | `/predict` | Single applicant scoring + SHAP explanation |
| POST | `/predict/bulk` | Batch scoring hingga 1000 aplikant |
| GET | `/docs` | Swagger UI (auto-generated) |
| GET | `/redoc` | ReDoc UI |

## Contoh Request

```bash
# Health check
curl http://localhost:8000/health

# Single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @tests/sample_request.json
```

## Contoh Response `/predict`

```json
{
  "prediction": "DEFAULT",
  "probability": 0.7234,
  "risk_label": "HIGH",
  "threshold_used": 0.35,
  "baseline_probability": 0.067,
  "probability_vs_baseline": 0.6564,
  "top_risk_factors": [
    {
      "feature": "revolving_util",
      "description": "Revolving credit utilization rate",
      "value": 1.42,
      "shap_impact": 0.1823,
      "direction": "increases_risk"
    },
    {
      "feature": "late_90",
      "description": "Times 90+ days past due",
      "value": 2.1,
      "shap_impact": 0.1204,
      "direction": "increases_risk"
    }
  ],
  "top_mitigators": [
    {
      "feature": "monthly_income",
      "description": "Monthly income",
      "value": 0.82,
      "shap_impact": -0.0412,
      "direction": "decreases_risk"
    }
  ],
  "explanation_summary": "P(default)=72.3%. Top risk: Revolving credit utilization rate (SHAP: +0.1823). Top mitigator: Monthly income (SHAP: -0.0412)."
}
```

## Run Tests

```bash
python -m pytest tests/ -v
```

## Docker

```bash
# Build dan run semua service
docker-compose up --build

# Atau build manual
docker build -t credit-risk-api .
docker run -p 8000:8000 -v "${PWD}/models:/app/models" credit-risk-api
```

## Troubleshooting

**`AttributeError: Can't get attribute 'SentinelCapper'` saat startup API**

Terjadi karena custom transformers didefinisikan di notebook (`__main__`) bukan di module yang bisa di-import. Solusi: lihat `fix_notebook_import.py` untuk panduan re-save pipeline dengan import yang benar dari `api/transformers.py`.

**`models/` tidak ditemukan**

Pastikan notebook sudah dijalankan dari awal secara berurutan (01 → 04) sebelum menjalankan API.