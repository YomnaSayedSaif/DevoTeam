# Housing Price AVM (Automated Valuation Model)

An end-to-end machine learning system that predicts residential property prices based on property features. The project includes model training with hyperparameter tuning, a Streamlit web UI, a FastAPI REST endpoint, Docker deployment, and optional Google Cloud Vertex AI export.

---

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Model Training](#model-training)
- [API Reference](#api-reference)
- [Input Features](#input-features)
- [Docker Deployment](#docker-deployment)
- [Deploy to Google Cloud Run](#deploy-to-google-cloud-run)
- [Testing on GCP](#testing-on-gcp)
- [Vertex AI Export (Optional)](#vertex-ai-export-optional)
- [Tech Stack](#tech-stack)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Features

| Capability | Details |
|---|---|
| **Multi-model training** | Trains and compares 7 regression models (Ridge, Lasso, ElasticNet, Random Forest, Gradient Boosting, XGBoost, Stacking Ensemble) with Optuna hyperparameter tuning; auto-selects the best performer. |
| **Feature engineering** | 16 derived features — log transforms, interaction terms, polynomial terms, amenity scores. |
| **Outlier handling** | IQR-based winsorization on skewed numeric columns. |
| **SHAP explainability** | Per-feature SHAP impact values (in €) accompany every prediction. |
| **Confidence bands** | 10th–90th percentile price intervals via residual bootstrapping. |
| **Streamlit UI** | Interactive web form for property valuation with visual price spectrum. |
| **FastAPI REST API** | JSON endpoint with auto-generated OpenAPI/Swagger docs. |
| **Docker support** | Single image serves both UI and API (Docker Compose for local, supervisord + nginx for cloud). |
| **Cloud Run ready** | One-command deploy script for Google Cloud Run. |
| **Vertex AI export** | Optional script to package and deploy the model to Google Cloud Vertex AI. |

---

## Project Structure

```
├── deploy.ps1                  # Cloud Run deploy script (PowerShell / Windows)
├── deploy.sh                   # Cloud Run deploy script (Bash / Linux / macOS)
├── docker-compose.yml          # Local orchestration: UI (8501) + API (8000)
├── Dockerfile                  # Python 3.11-slim image (nginx + supervisord for cloud)
├── housing_data.csv            # Training dataset
├── nginx.conf                  # Reverse proxy: /api/* → FastAPI, /* → Streamlit
├── requirements.txt            # Python dependencies
├── supervisord.conf            # Process manager (nginx + Streamlit + Uvicorn)
├── models/
│   ├── avm_model.joblib        # Trained model artifact
│   ├── feature_columns.json    # Ordered feature column list
│   ├── metrics.json            # Test-set evaluation metrics
│   └── winsorize_bounds.json   # IQR bounds for inference-time clipping
├── notebooks/
│   ├── 01_eda_and_avm.ipynb    # Exploratory data analysis & model development
│   └── 02_listing_optimizer.ipynb  # Listing price optimization notebook
└── src/
    ├── api.py                  # FastAPI REST endpoint
    ├── app.py                  # Streamlit UI
    ├── export_vertex.py        # Google Cloud Vertex AI export
    ├── predict.py              # Inference + SHAP + bootstrap bands
    ├── preprocess.py           # Feature engineering pipeline
    └── train.py                # Model training script
```

---

## Quick Start

### Prerequisites

- **Python 3.11+**
- **Docker & Docker Compose** (for containerised deployment)
- **Google Cloud SDK** (for GCP deployment — optional)

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Train the Model

```bash
python src/train.py --data housing_data.csv --output models/
```

This trains all candidate models, runs Optuna hyperparameter search for Random Forest (60 trials), Gradient Boosting (60 trials), and XGBoost (80 trials), evaluates a stacking ensemble, and saves the best model to `models/avm_model.joblib`.

### Run the Streamlit UI

```bash
streamlit run src/app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### Run the FastAPI Server

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

- **Swagger Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Health Check**: `GET /health`
- **Model Info**: `GET /model-info`
- **Predict**: `POST /predict`

---

## Model Training

The training pipeline (`src/train.py`) follows this workflow:

1. **Load & preprocess** data via `src/preprocess.py` (boolean casting, winsorization, feature engineering, one-hot encoding).
2. **Log-transform** the target price to compress right skew.
3. **Train/test split** (80/20).
4. **Train 7 models** with regularisation:
   - **Ridge** — GridSearchCV over alpha (scaled pipeline)
   - **Lasso** — GridSearchCV, automatic feature selection via L1
   - **ElasticNet** — GridSearchCV over alpha + l1_ratio
   - **Random Forest** — 60-trial Optuna (max_depth, min_samples_leaf, ccp_alpha, …)
   - **Gradient Boosting** — 60-trial Optuna (learning_rate, subsample, …)
   - **XGBoost** — 80-trial Optuna (reg_alpha, reg_lambda, gamma, …)
   - **Stacking Ensemble** — combines the above with a Ridge meta-learner
5. **Select best model** by test-set R² and save to `models/`.

### Output Artifacts

| File | Purpose |
|------|---------|
| `avm_model.joblib` | Serialised best model |
| `feature_columns.json` | Ordered feature names (ensures column alignment at inference) |
| `metrics.json` | Test-set RMSE, MAE, R² for all models |
| `winsorize_bounds.json` | IQR bounds used during preprocessing |

---

## API Reference

### `GET /health`

Liveness probe. Returns `{"status": "ok"}`.

### `GET /model-info`

Returns the name and test-set metrics of the loaded model.

### `POST /predict`

Predict the market price for a single property.

**Request:**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "area": 4500,
    "bedrooms": 3,
    "bathrooms": 2,
    "stories": 2,
    "mainroad": "true",
    "guestroom": "false",
    "basement": "true",
    "hotwaterheating": "false",
    "airconditioning": "true",
    "parking": 1,
    "prefarea": "false",
    "furnishingstatus": "semi-furnished"
  }'
```

**Response:**

```json
{
  "predicted_price": 5250000,
  "price_band": { "low": 4800000, "high": 5700000 },
  "feature_impacts": { "area": 420000, "airconditioning": 310000, "...": "..." },
  "base_value": 4766729
}
```

---

## Input Features

| Feature | Type | Description |
|---------|------|-------------|
| `area` | float | Total area in square feet |
| `bedrooms` | int | Number of bedrooms (≥ 1) |
| `bathrooms` | int | Number of bathrooms (≥ 1) |
| `stories` | int | Number of stories (≥ 1) |
| `mainroad` | str | Main road access (`"true"` / `"false"`) |
| `guestroom` | str | Has guest room (`"true"` / `"false"`) |
| `basement` | str | Has basement (`"true"` / `"false"`) |
| `hotwaterheating` | str | Hot water heating (`"true"` / `"false"`) |
| `airconditioning` | str | Air conditioning (`"true"` / `"false"`) |
| `parking` | int | Number of parking spaces (≥ 0) |
| `prefarea` | str | In preferred area (`"true"` / `"false"`) |
| `furnishingstatus` | str | `"furnished"`, `"semi-furnished"`, or `"unfurnished"` |

---

## Docker Deployment

### Local — Docker Compose

```bash
docker compose up --build
```

| Service | URL |
|---------|-----|
| Streamlit UI | [http://localhost:8501](http://localhost:8501) |
| FastAPI API | [http://localhost:8000](http://localhost:8000) |

### Cloud — Single Container (supervisord + nginx)

The Dockerfile is also designed for **single-container** deployment on Cloud Run. Supervisord manages three processes:

- **nginx** (port 8080) — reverse proxy
- **Streamlit** (internal 8501)
- **Uvicorn/FastAPI** (internal 8000)

Nginx routing:
- `/*` → Streamlit UI
- `/api/*` → FastAPI (strips the `/api` prefix)

---

## Deploy to Google Cloud Run

### Prerequisites

1. Install the [Google Cloud SDK (`gcloud`)](https://cloud.google.com/sdk/docs/install).
2. Have a GCP project with **billing enabled**.
3. Docker installed locally.
4. Authenticate:
   ```bash
   gcloud auth login
   ```

### Option A — One-Command Deploy (Recommended)

**PowerShell (Windows):**

```powershell
.\deploy.ps1 -ProjectId YOUR_GCP_PROJECT_ID                   # defaults to us-central1
.\deploy.ps1 -ProjectId YOUR_GCP_PROJECT_ID -Region europe-west1   # pick a region
```

**Bash (Linux / macOS / WSL):**

```bash
chmod +x deploy.sh
./deploy.sh YOUR_GCP_PROJECT_ID                 # defaults to us-central1
./deploy.sh YOUR_GCP_PROJECT_ID europe-west1    # or pick a region
```

Both scripts automatically:
1. Sets the active GCP project.
2. Enables Cloud Run and Artifact Registry APIs.
3. Creates a Docker repository in Artifact Registry (if it doesn't exist).
4. Builds and pushes the Docker image.
5. Deploys to Cloud Run with public access (2 vCPU, 2 GiB RAM, up to 3 instances).
6. Prints the public service URL.

### Option B — Manual Step-by-Step

```bash
# 1. Set your project & region
gcloud config set project YOUR_PROJECT_ID
REGION=us-central1

# 2. Enable required APIs
gcloud services enable run.googleapis.com artifactregistry.googleapis.com

# 3. Create Artifact Registry Docker repository
gcloud artifacts repositories create housing-avm \
    --repository-format=docker \
    --location=$REGION \
    --description="Housing AVM Docker images"

# 4. Configure Docker authentication for Artifact Registry
gcloud auth configure-docker ${REGION}-docker.pkg.dev --quiet

# 5. Build the Docker image
IMAGE=${REGION}-docker.pkg.dev/YOUR_PROJECT_ID/housing-avm/app:latest
docker build -t $IMAGE .

# 6. Push to Artifact Registry
docker push $IMAGE

# 7. Deploy to Cloud Run
gcloud run deploy housing-avm \
    --image $IMAGE \
    --region $REGION \
    --platform managed \
    --port 8080 \
    --memory 2Gi \
    --cpu 2 \
    --timeout 300 \
    --allow-unauthenticated \
    --min-instances 0 \
    --max-instances 3 \
    --set-env-vars="STREAMLIT_SERVER_HEADLESS=true"
```

### After Deployment — Get Your URL

```bash
gcloud run services describe housing-avm \
    --region us-central1 \
    --format="value(status.url)"
```

Returns something like: `https://housing-avm-abc123xyz.a.run.app`

| Endpoint | URL |
|----------|-----|
| Streamlit UI | `https://housing-avm-<hash>.a.run.app/` |
| API Docs (Swagger) | `https://housing-avm-<hash>.a.run.app/api/docs` |
| API Health Check | `https://housing-avm-<hash>.a.run.app/api/health` |
| API Predict | `POST https://housing-avm-<hash>.a.run.app/api/predict` |

---

## Testing on GCP

Once the service is deployed to Cloud Run, verify everything works with these steps.

### 1. Get the Service URL

```bash
SERVICE_URL=$(gcloud run services describe housing-avm \
    --region us-central1 \
    --format="value(status.url)")
echo $SERVICE_URL
```

### 2. Health Check

```bash
curl $SERVICE_URL/api/health
# Expected: {"status":"ok"}
```

### 3. Model Info

```bash
curl $SERVICE_URL/api/model-info
# Expected: JSON with best_model, test_rmse, test_mae, test_r2
```

### 4. Test a Prediction (curl)

```bash
curl -X POST "$SERVICE_URL/api/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "area": 4500,
    "bedrooms": 3,
    "bathrooms": 2,
    "stories": 2,
    "mainroad": "true",
    "guestroom": "false",
    "basement": "true",
    "hotwaterheating": "false",
    "airconditioning": "true",
    "parking": 1,
    "prefarea": "false",
    "furnishingstatus": "semi-furnished"
  }'
```

Expected response:
```json
{
  "predicted_price": 5250000,
  "price_band": { "low": 4800000, "high": 5700000 },
  "feature_impacts": { "area": 420000, "...": "..." },
  "base_value": 4766729
}
```

### 5. Test a Prediction (PowerShell — Windows)

```powershell
$SERVICE_URL = gcloud run services describe housing-avm `
    --region us-central1 `
    --format="value(status.url)"

$body = @{
    area              = 4500
    bedrooms          = 3
    bathrooms         = 2
    stories           = 2
    mainroad          = "true"
    guestroom         = "false"
    basement          = "true"
    hotwaterheating   = "false"
    airconditioning   = "true"
    parking           = 1
    prefarea          = "false"
    furnishingstatus  = "semi-furnished"
} | ConvertTo-Json

Invoke-RestMethod -Uri "$SERVICE_URL/api/predict" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

### 6. Test a Prediction (Python)

```python
import requests

SERVICE_URL = "https://housing-avm-<hash>.a.run.app"  # replace with your URL

payload = {
    "area": 4500,
    "bedrooms": 3,
    "bathrooms": 2,
    "stories": 2,
    "mainroad": "true",
    "guestroom": "false",
    "basement": "true",
    "hotwaterheating": "false",
    "airconditioning": "true",
    "parking": 1,
    "prefarea": "false",
    "furnishingstatus": "semi-furnished",
}

resp = requests.post(f"{SERVICE_URL}/api/predict", json=payload)
resp.raise_for_status()
print(resp.json())
```

### 7. Test the Streamlit UI

Open the service URL directly in your browser:

```
https://housing-avm-<hash>.a.run.app/
```

Fill in the property form and click **Estimate Price**.

### 8. View Cloud Run Logs

```bash
gcloud run services logs read housing-avm --region us-central1 --limit 50
```

### 9. Check Revision Status

```bash
gcloud run revisions list --service housing-avm --region us-central1
```

### 10. Load Testing (Optional)

```bash
# Using hey (https://github.com/rakyll/hey):
hey -n 100 -c 10 -m POST \
    -H "Content-Type: application/json" \
    -d '{"area":4500,"bedrooms":3,"bathrooms":2,"stories":2,"mainroad":"true","guestroom":"false","basement":"true","hotwaterheating":"false","airconditioning":"true","parking":1,"prefarea":"false","furnishingstatus":"semi-furnished"}' \
    "$SERVICE_URL/api/predict"
```

### 11. Tear Down

```bash
# Delete the Cloud Run service
gcloud run services delete housing-avm --region us-central1

# Delete the Artifact Registry repo (and all images)
gcloud artifacts repositories delete housing-avm --location us-central1
```

---

## Vertex AI Export (Optional)

For serving the model through Vertex AI Prediction instead of (or in addition to) Cloud Run:

### Setup

```bash
export GCP_PROJECT_ID=your-project-id
export GCS_BUCKET=gs://your-bucket-name
export GCP_REGION=us-central1

# Authenticate
gcloud auth application-default login
```

### Upload & Register Only

```bash
python src/export_vertex.py
```

Packages the model artifacts, uploads them to GCS, and registers the model in Vertex AI Model Registry.

### Upload, Register & Deploy

```bash
python src/export_vertex.py --deploy
```

Also creates a Vertex AI Endpoint and deploys the model (n1-standard-2, 1–3 replicas).

---

## Tech Stack

| Layer | Technologies |
|-------|-------------|
| **Machine Learning** | scikit-learn, XGBoost, Optuna, SHAP |
| **Web UI** | Streamlit |
| **REST API** | FastAPI, Uvicorn |
| **Data** | pandas, NumPy |
| **Infrastructure** | Docker, Docker Compose, Nginx, Supervisord |
| **Cloud** | Google Cloud Run, Artifact Registry, (optional) Vertex AI |

---

## Troubleshooting

| Issue | Solution |
|-------|---------|
| `Model not found` error | Run `python src/train.py --data housing_data.csv --output models/` first. |
| `metrics.json not found` on `/model-info` | Ensure training completed and wrote to `models/`. |
| Cloud Run returns 503 | Check logs with `gcloud run services logs read housing-avm --region us-central1` — likely OOM, try increasing `--memory`. |
| Streamlit not loading on Cloud Run | Verify `nginx.conf` and `supervisord.conf`; ensure port 8080 is exposed. |
| Docker build fails on Windows | Ensure line endings are LF (not CRLF) in `.sh` files: `git config core.autocrlf input`. |
| Vertex AI deploy timeout | Deployment can take 5–10 min; check status in GCP Console → Vertex AI → Endpoints. |

---

## License

This project is provided as-is for educational and demonstration purposes.
