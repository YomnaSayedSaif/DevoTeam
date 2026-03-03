"""
predict.py
----------
Production inference + Listing Price Optimizer (Use Case 4).

Loads the best regularised model (tree ensembles use max_depth, min_samples_leaf,
max_features, ccp_alpha, reg_alpha/reg_lambda, gamma etc.; linear pipelines use
Ridge/Lasso/ElasticNet alpha) saved by train.py and provides:
  - point prediction (back-transformed from log scale)
  - bootstrap P10–P90 confidence band
  - per-feature SHAP impact breakdown

Usage (CLI):
    python src/predict.py --input '{"area":4500,"bedrooms":3,"bathrooms":2,"stories":2,
        "mainroad":"true","guestroom":"false","basement":"true","hotwaterheating":"false",
        "airconditioning":"true","parking":1,"prefarea":"false","furnishingstatus":"semi-furnished"}'

Returns JSON:
{
  "predicted_price": 5250000,
  "price_band": {"low": 4800000, "high": 5700000},
  "feature_impacts": {"area": 420000, "airconditioning": 310000, ...}
}
"""

import argparse
import json
import os
import sys
import warnings

import joblib
import numpy as np
import shap

warnings.filterwarnings("ignore")

# Allow importing from src regardless of cwd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import load_feature_columns, preprocess_single, load_and_preprocess

MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"
)
MODEL_PATH = os.path.join(MODELS_DIR, "avm_model.joblib")
DATA_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "housing_data.csv",
)

# Bootstrap parameters for price band
N_BOOTSTRAP = 200
BAND_LOW_PERCENTILE = 10
BAND_HIGH_PERCENTILE = 90


def load_model():
    """Load the saved AVM model."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run src/train.py first."
        )
    return joblib.load(MODEL_PATH)


def _bootstrap_price_band(model, X_row: np.ndarray, X_train: np.ndarray) -> tuple:
    """
    Estimate a price confidence band by applying the model to bootstrap
    resamples of training data residuals.

    Strategy: compute training residuals in original $ scale, bootstrap-
    resample them N times, add each resample's percentile to the point
    prediction.  This is a fast approximation of a prediction interval.
    """
    use_log = getattr(model, '_log_target', False)

    # We need the actual y — load it from disk
    from preprocess import load_and_preprocess
    X_all, y_all, _ = load_and_preprocess(DATA_PATH, fit_bounds=False)

    # Predictions in ORIGINAL $ scale
    y_all_raw = model.predict(X_all.values)
    y_all_pred = np.expm1(y_all_raw) if use_log else y_all_raw

    # Residuals in original $ scale
    residuals = y_all.values - y_all_pred

    # Point prediction in original $ scale
    raw_pred = float(model.predict(X_row)[0])
    point_pred = float(np.expm1(raw_pred)) if use_log else raw_pred

    # Bootstrap residuals
    rng = np.random.default_rng(42)
    bootstrap_preds = point_pred + rng.choice(residuals, size=N_BOOTSTRAP)

    low = float(np.percentile(bootstrap_preds, BAND_LOW_PERCENTILE))
    high = float(np.percentile(bootstrap_preds, BAND_HIGH_PERCENTILE))
    return max(0, low), high


def _shap_feature_impacts(model, X_row: np.ndarray, feature_columns: list,
                          X_background: np.ndarray = None) -> dict:
    """
    Compute per-feature SHAP values for a single prediction row.

    For log-target models, SHAP values are in log-space.  We convert them to
    approximate dollar impacts via:  impact_$ ≈ predicted_price × shap_log.

    Parameters
    ----------
    X_background : np.ndarray
        Full training data used as background for LinearExplainer.
        Required for Pipeline (linear) models; ignored for tree models.

    Returns a dict mapping feature name → approximate dollar impact on price.
    """
    from sklearn.pipeline import Pipeline as SKPipeline

    use_log = getattr(model, '_log_target', False)

    try:
        if isinstance(model, SKPipeline):
            scaler = model.named_steps["scaler"]
            linear_model = model[-1]
            # Use full background data so SHAP properly computes deviations
            X_bg_scaled = scaler.transform(X_background) if X_background is not None else scaler.transform(X_row)
            X_scaled = scaler.transform(X_row)
            explainer = shap.LinearExplainer(linear_model, X_bg_scaled)
            shap_values = explainer.shap_values(X_scaled)
        else:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_row)

        if use_log:
            # Convert log-scale SHAP values to approximate $ impact
            predicted_price = float(np.expm1(model.predict(X_row)[0]))
            impacts = {
                col: round(float(shap_values[0][i]) * predicted_price, 0)
                for i, col in enumerate(feature_columns)
            }
        else:
            impacts = {
                col: round(float(shap_values[0][i]), 0)
                for i, col in enumerate(feature_columns)
            }
    except Exception:
        try:
            fi = model.feature_importances_
            raw_pred = float(model.predict(X_row)[0])
            pred = float(np.expm1(raw_pred)) if use_log else raw_pred
            impacts = {
                col: round(float(fi[i] * pred), 0)
                for i, col in enumerate(feature_columns)
            }
        except Exception:
            impacts = {col: None for col in feature_columns}
    return impacts


def optimize_listing(input_dict: dict) -> dict:
    """
    Full listing price optimization for a single property.

    Parameters
    ----------
    input_dict : dict
        Property fields (mirrors CSV, excluding 'price').

    Returns
    -------
    dict with keys:
        predicted_price   : int   — single optimal price estimate
        price_band        : dict  — {"low": int, "high": int}
        feature_impacts   : dict  — {feature: shap_value_dollars}
        base_value        : float — average model prediction (SHAP baseline)
    """
    model = load_model()
    feature_columns = load_feature_columns()

    # Preprocess input
    X_row_df = preprocess_single(input_dict, feature_columns)
    X_row = X_row_df.values  # shape (1, n_features)

    # Point prediction — back-transform from log if needed
    raw_pred = float(model.predict(X_row)[0])
    use_log = getattr(model, '_log_target', False)
    predicted_price = int(round(np.expm1(raw_pred) if use_log else raw_pred, 0))

    # Price band via bootstrap
    X_all_df, _, _ = load_and_preprocess(DATA_PATH, fit_bounds=False)
    X_all = X_all_df[feature_columns].values
    low, high = _bootstrap_price_band(model, X_row, X_all)

    # SHAP feature impacts (pass full dataset as background for linear models)
    feature_impacts = _shap_feature_impacts(model, X_row, feature_columns,
                                            X_background=X_all)

    # SHAP base value (convert to $ if log-target)
    try:
        from sklearn.pipeline import Pipeline as SKPipeline
        if isinstance(model, SKPipeline):
            X_all_scaled = model.named_steps["scaler"].transform(X_all)
            shap_explainer = shap.LinearExplainer(model[-1], X_all_scaled)
        else:
            shap_explainer = shap.TreeExplainer(model)
        base_value = float(shap_explainer.expected_value)
        if use_log:
            base_value = float(np.expm1(base_value))
    except Exception:
        base_value = None

    return {
        "predicted_price": predicted_price,
        "price_band": {
            "low": int(round(low, 0)),
            "high": int(round(high, 0)),
        },
        "feature_impacts": {k: int(v) if v is not None else None
                            for k, v in feature_impacts.items()},
        "base_value": int(round(base_value, 0)) if base_value is not None else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AVM Listing Price Optimizer")
    parser.add_argument(
        "--input",
        required=True,
        help="JSON string of property features (all CSV columns except price)",
    )
    args = parser.parse_args()

    try:
        property_dict = json.loads(args.input)
    except json.JSONDecodeError as e:
        print(json.dumps({"error": f"Invalid JSON input: {e}"}))
        sys.exit(1)

    result = optimize_listing(property_dict)
    print(json.dumps(result, indent=2))
