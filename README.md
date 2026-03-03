# Housing Price AVM (Automated Valuation Model)

An end-to-end machine learning system that predicts residential property prices based on property features. The project includes model training with hyperparameter tuning, a Streamlit web UI, a FastAPI REST endpoint, Docker deployment, and continuous deployment to Google Cloud Run via GitHub.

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
| **Cloud Run CD** | Continuous deployment to Google Cloud Run via GitHub repository integration — every push to the main branch triggers a new build and deploy automatically. |

---

## Project Structure

```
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

This project uses **continuous deployment** via a GitHub repository linked directly to Cloud Run. Every push to the `main` branch automatically triggers a new build and deploys the latest version — no manual Docker builds or deploy scripts required.

### Prerequisites

1. A **GCP project** with billing enabled.
2. The [Google Cloud SDK (`gcloud`)](https://cloud.google.com/sdk/docs/install) installed (for initial setup and monitoring).
3. A **GitHub repository** containing this project's code.

### Setup — Link GitHub to Cloud Run

1. **Push your code to GitHub:**

   ```bash
   git init
   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
   git add .
   git commit -m "Initial commit"
   git push -u origin main
   ```

2. **Create a Cloud Run service with GitHub integration:**

   - Go to the [Cloud Run console](https://console.cloud.google.com/run).
   - Click **Create Service**.
   - Select **Continuously deploy from a repository** → click **Set Up with Cloud Build**.
   - Authenticate with GitHub and select your repository.
   - Configure the build:
     - **Branch**: `^main$`
     - **Build type**: Dockerfile
     - **Dockerfile location**: `/Dockerfile`
   - Click **Save**.

3. **Configure the Cloud Run service settings:**

   | Setting | Value |
   |---------|-------|
   | **Port** | `8080` |
   | **Memory** | `2 GiB` |
   | **CPU** | `2` |
   | **Min instances** | `0` |
   | **Max instances** | `3` |
   | **Timeout** | `300s` |
   | **Authentication** | Allow unauthenticated invocations |

4. Click **Create**. Cloud Run will build the Docker image from your repository and deploy it automatically.

### How It Works

```
GitHub push (main) → Cloud Build trigger → Docker build → Cloud Run deploy
```

- Cloud Build reads the `Dockerfile` from the repository root.
- The built image is stored in Artifact Registry automatically.
- Cloud Run deploys the new revision and shifts traffic to it.
- Previous revisions are kept for rollback if needed.

### Deploying Updates

Simply push to the `main` branch:

```bash
git add .
git commit -m "Update model / fix bug / add feature"
git push origin main
```

Cloud Build picks up the change and deploys a new revision within minutes.

### After Deployment — Get Your URL

```bash
gcloud run services describe housing-avm \
    --region us-central1 \
    --format="value(status.url)"
```

Or find the URL in the [Cloud Run console](https://console.cloud.google.com/run) next to your service.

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

## Tech Stack

| Layer | Technologies |
|-------|-------------|
| **Machine Learning** | scikit-learn, XGBoost, Optuna, SHAP |
| **Web UI** | Streamlit |
| **REST API** | FastAPI, Uvicorn |
| **Data** | pandas, NumPy |
| **Infrastructure** | Docker, Docker Compose, Nginx, Supervisord |
| **Cloud** | Google Cloud Run, Cloud Build, Artifact Registry |

---

## Troubleshooting

| Issue | Solution |
|-------|---------|
| `Model not found` error | Run `python src/train.py --data housing_data.csv --output models/` first. |
| `metrics.json not found` on `/model-info` | Ensure training completed and wrote to `models/`. |
| Cloud Run returns 503 | Check logs with `gcloud run services logs read housing-avm --region us-central1` — likely OOM, try increasing `--memory`. |
| Streamlit not loading on Cloud Run | Verify `nginx.conf` and `supervisord.conf`; ensure port 8080 is exposed. |
| Cloud Build fails | Check the build logs in [Cloud Build history](https://console.cloud.google.com/cloud-build/builds). Common causes: missing files, Dockerfile syntax errors. |
| Push doesn't trigger deploy | Verify the Cloud Build trigger is active and configured for the `main` branch in the [Cloud Build triggers](https://console.cloud.google.com/cloud-build/triggers) page. |

---

## License

This project is provided as-is for educational and demonstration purposes.
