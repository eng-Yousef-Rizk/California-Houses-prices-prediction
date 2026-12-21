# syntax=docker/dockerfile:1
# ---------------------------------------------------------------------------
# House Price Regression - web application image
#
# Build:  docker build -t house-price-regression .
# Run:    docker run --rm -p 5000:5000 house-price-regression
# Open:   http://127.0.0.1:5000
#
# The trained artifacts (artifacts/models, metadata.json, figures) are copied
# into the image, so the container starts instantly and never retrains.
# ---------------------------------------------------------------------------
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=5000

# libgomp1 is required by XGBoost / scikit-learn on slim Debian images
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first so Docker layer caching works
COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

# Application code and pre-trained artifacts
COPY . .

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p artifacts/batch \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT}/api/health" || exit 1

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT} --workers 2 --threads 2 --timeout 120 wsgi:application"]
