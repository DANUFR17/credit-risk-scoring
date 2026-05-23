# Dockerfile — Credit Risk Scoring API
# Build : docker build -t credit-risk-api .
# Run   : docker run -p 8000:8000 -v $(pwd)/models:/app/models credit-risk-api

FROM python:3.11-slim

WORKDIR /app

# Install system deps (untuk numpy/shap compilation)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY api/ ./api/

# Models tidak di-copy ke image (sensitive & besar)
# Mount sebagai volume saat run:
#   docker run -v $(pwd)/models:/app/models credit-risk-api
RUN mkdir -p models/shap

# Non-root user untuk security
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
