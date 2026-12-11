# ---- 1. build the React frontend --------------------------------------------------------
FROM node:22-alpine AS frontend
WORKDIR /fe
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- 2. python runtime: FastAPI serves the API and the built frontend --------------------
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/models FASTEMBED_CACHE_PATH=/models \
    SAMPLE_DATA_DIR=/app/sample_data
WORKDIR /app/backend
COPY backend/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
# Pre-download the embedding model at build time so the container starts fast and works offline.
# If the download fails (no network during build) the app falls back to the hashing embedder.
RUN mkdir -p /models && python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')" || echo "embedding model not cached"
COPY backend/app ./app
COPY sample_data /app/sample_data
COPY --from=frontend /fe/dist ./static
RUN useradd --create-home appuser && chown -R appuser /app /models
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
