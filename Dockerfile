# ── Housing AVM — Docker image ───────────────────────────────────────────────
#
# Local (Docker Compose):
#   docker compose up --build
#
# Cloud Run (single container: nginx + Streamlit + FastAPI via supervisord):
#   docker build -t housing-avm .
#   docker run -p 8080:8080 housing-avm

FROM python:3.11-slim

# Install system deps: gcc (xgboost), nginx, supervisor (process manager)
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc nginx supervisor \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Install Python dependencies ───────────────────────────────────────────────
# Copy only requirements first so Docker can cache this layer
COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ── Copy project files ────────────────────────────────────────────────────────
# Source code
COPY src/ src/

# Trained model artifacts (joblib + JSON metadata)
COPY models/ models/

# Training data — required by the bootstrap price-band computation
COPY housing_data.csv housing_data.csv

# ── Nginx + Supervisord config (Cloud Run) ───────────────────────────────────
COPY nginx.conf /etc/nginx/sites-enabled/default
COPY supervisord.conf /etc/supervisord.conf

# Cloud Run injects PORT=8080; nginx listens there
EXPOSE 8080

# Supervisord launches nginx + Streamlit + Uvicorn
CMD ["supervisord", "-c", "/etc/supervisord.conf"]
