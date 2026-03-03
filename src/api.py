"""
api.py
------
FastAPI REST endpoint for the Housing Automated Valuation Model (AVM).

Serves predictions from the best regularised model trained by train.py
(Optuna-tuned tree ensembles with max_depth, min_samples_leaf, max_features,
ccp_alpha, reg_alpha/reg_lambda, gamma — or regularised linear pipelines).

Endpoints:
  GET  /health           — liveness probe
  GET  /model-info       — loaded model name and test metrics
  POST /predict          — predict price for a single property

Run locally:
  uvicorn src.api:app --reload --host 0.0.0.0 --port 8000

Or via Docker:
  docker compose up
"""

import json
import os
import sys
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Ensure src/ is on the path so sibling modules (predict, preprocess) are importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from predict import optimize_listing  # noqa: E402

# ── Load model metrics for /model-info ───────────────────────────────────────
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
_METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")


def _load_metrics() -> dict:
    try:
        with open(_METRICS_PATH) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Housing AVM API",
    description=(
        "Automated Valuation Model — given a property's specs, returns the "
        "predicted market price, a confidence band, and per-feature SHAP impacts."
    ),
    version="1.0.0",
    root_path=os.environ.get("API_ROOT_PATH", ""),  # set to /api behind nginx
)


# ── Request / Response schemas ────────────────────────────────────────────────
class PropertyInput(BaseModel):
    """All raw fields from the housing CSV (excluding the target `price`)."""

    area: float = Field(..., gt=0, description="Total area in square feet")
    bedrooms: int = Field(..., ge=1, description="Number of bedrooms")
    bathrooms: int = Field(..., ge=1, description="Number of bathrooms")
    stories: int = Field(..., ge=1, description="Number of stories")
    mainroad: str = Field(..., description='"true" or "false"')
    guestroom: str = Field(..., description='"true" or "false"')
    basement: str = Field(..., description='"true" or "false"')
    hotwaterheating: str = Field(..., description='"true" or "false"')
    airconditioning: str = Field(..., description='"true" or "false"')
    parking: int = Field(..., ge=0, description="Number of parking spaces")
    prefarea: str = Field(..., description='"true" or "false" — preferred area')
    furnishingstatus: str = Field(
        ..., description='"furnished", "semi-furnished", or "unfurnished"'
    )

    model_config = {
        "json_schema_extra": {
            "example": {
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
        }
    }


class PriceBand(BaseModel):
    low: int = Field(..., description="10th-percentile bootstrap price estimate")
    high: int = Field(..., description="90th-percentile bootstrap price estimate")


class PredictionResponse(BaseModel):
    predicted_price: int = Field(..., description="Point-estimate predicted price")
    price_band: PriceBand = Field(..., description="Bootstrapped confidence band")
    feature_impacts: Dict[str, Optional[int]] = Field(
        ..., description="SHAP value per feature (contribution in dollars)"
    )
    base_value: Optional[int] = Field(
        None, description="SHAP baseline (average model output)"
    )


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/health", tags=["ops"])
def health():
    """Liveness probe — returns 200 when the service is running."""
    return {"status": "ok"}


@app.get("/model-info", tags=["ops"])
def model_info():
    """Return the name and test-set metrics of the currently loaded model."""
    metrics = _load_metrics()
    if not metrics:
        raise HTTPException(status_code=503, detail="metrics.json not found")
    return metrics


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(prop: PropertyInput):
    """
    Predict the market price for a property.

    - **predicted_price**: best single-point estimate (back-transformed from log scale)
    - **price_band**: bootstrapped 10th–90th percentile interval
    - **feature_impacts**: SHAP contribution of each feature (in dollars)
    - **base_value**: SHAP baseline (average model output across training data)
    """
    try:
        result = optimize_listing(prop.model_dump())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return result
