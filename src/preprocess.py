"""
preprocess.py
-------------
Shared feature-engineering pipeline for the housing AVM project.

Handles:
  - Loading CSV data
  - Casting boolean-string columns to int (0/1)
  - Outlier winsorization on skewed numeric columns (IQR-based)
  - Feature engineering (interaction terms, ratios, log transforms)
  - One-hot encoding furnishingstatus
  - Returning (X, y, feature_names) or transforming a single dict input
"""

import json
import os
import pandas as pd
import numpy as np

# Columns stored as literal "true"/"false" strings in the CSV
BOOL_COLS = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
]

# Categorical column to one-hot encode
CAT_COL = "furnishingstatus"
TARGET_COL = "price"

# Numeric columns to winsorize (IQR × 1.5 cap, applied to features only — NOT price)
# Includes count columns that can have extreme outliers (e.g. 6-bedroom house)
WINSORIZE_COLS = ["area", "bedrooms", "bathrooms", "stories"]

# Canonical feature column order (set after first training run and saved to JSON)
FEATURE_COLUMNS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models",
    "feature_columns.json",
)

# Saved IQR bounds for inference-time winsorization
WINSORIZE_BOUNDS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models",
    "winsorize_bounds.json",
)


def _bool_cast(df: pd.DataFrame) -> pd.DataFrame:
    """Cast boolean-string columns to int 0/1."""
    df = df.copy()
    for col in BOOL_COLS:
        if col in df.columns:
            df[col] = df[col].map(
                lambda v: 1 if str(v).strip().lower() == "true" else 0
            )
    return df


def _encode_furnishing(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode furnishingstatus with fixed reference category (furnished).

    Always produces exactly two columns regardless of DataFrame size:
      furnishingstatus_semi-furnished  — 1 if semi-furnished, else 0
      furnishingstatus_unfurnished     — 1 if unfurnished, else 0
    (both 0 == furnished, the reference category)

    Using explicit comparisons instead of pd.get_dummies to avoid the
    single-row bug where drop_first=True drops the only present category,
    causing all furnishing statuses to encode identically.
    """
    if CAT_COL in df.columns:
        df = df.copy()
        df["furnishingstatus_semi-furnished"] = (
            df[CAT_COL] == "semi-furnished"
        ).astype(int)
        df["furnishingstatus_unfurnished"] = (df[CAT_COL] == "unfurnished").astype(int)
        df = df.drop(columns=[CAT_COL])
    return df


def _compute_winsorize_bounds(df: pd.DataFrame) -> dict:
    """Compute IQR-based (×1.5) cap/floor bounds from training data."""
    bounds = {}
    for col in WINSORIZE_COLS:
        if col in df.columns:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            bounds[col] = {"lower": q1 - 1.5 * iqr, "upper": q3 + 1.5 * iqr}
    return bounds


def _apply_winsorize(df: pd.DataFrame, bounds: dict) -> pd.DataFrame:
    """Clip columns to pre-computed IQR bounds."""
    df = df.copy()
    for col, b in bounds.items():
        if col in df.columns:
            df[col] = df[col].clip(lower=b["lower"], upper=b["upper"])
    return df


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived features that capture non-linear interactions.

    Base (6 features):
      log_area           – log1p(area)
      area_per_bedroom   – area / bedrooms
      bath_bed_ratio     – bathrooms / bedrooms
      total_amenities    – sum of all bool cols (0-6)
      luxury_score       – airconditioning + prefarea + hotwaterheating (0-3)
      parking_stories    – parking × stories
    """
    df = df.copy()

    # ── Base features ────────────────────────────────────────────────────────
    df["log_area"] = np.log1p(df["area"])
    df["area_per_bedroom"] = df["area"] / df["bedrooms"].replace(0, 1)
    df["bath_bed_ratio"] = df["bathrooms"] / df["bedrooms"].replace(0, 1)

    bool_feature_cols = [c for c in BOOL_COLS if c in df.columns]
    df["total_amenities"] = df[bool_feature_cols].sum(axis=1)

    luxury_cols = [
        c for c in ["airconditioning", "prefarea", "hotwaterheating"] if c in df.columns
    ]
    df["luxury_score"] = df[luxury_cols].sum(axis=1)

    df["parking_stories"] = df["parking"] * df["stories"]

    return df


def load_and_preprocess(csv_path: str, fit_bounds: bool = True) -> tuple:
    """
    Load the CSV, apply preprocessing + feature engineering, return (X, y, feature_names).

    Parameters
    ----------
    csv_path    : str   — path to housing_data.csv
    fit_bounds  : bool  — if True, compute & save IQR bounds from this data
                         (set False when loading for inference only)

    Returns
    -------
    X              : pd.DataFrame
    y              : pd.Series
    feature_names  : list[str]
    """
    df = pd.read_csv(csv_path)
    df = _bool_cast(df)

    # Winsorize before feature engineering so derived features aren't distorted
    if fit_bounds:
        bounds = _compute_winsorize_bounds(df)
        save_winsorize_bounds(bounds)
    else:
        bounds = load_winsorize_bounds()
    df = _apply_winsorize(df, bounds)

    df = _engineer_features(df)
    df = _encode_furnishing(df)

    y = df[TARGET_COL]
    X = df.drop(columns=[TARGET_COL])

    # Convert all bool dtype columns that pandas may infer to int
    for col in X.select_dtypes(include=["bool"]).columns:
        X[col] = X[col].astype(int)

    return X, y, list(X.columns)


def preprocess_single(input_dict: dict, feature_columns: list) -> pd.DataFrame:
    """
    Preprocess a single property dict for inference.

    Parameters
    ----------
    input_dict      : dict         — raw property fields (excludes 'price')
    feature_columns : list[str]    — exact ordered column list from training

    Returns
    -------
    pd.DataFrame — single-row feature matrix aligned to training columns
    """
    df = pd.DataFrame([input_dict])
    df = _bool_cast(df)

    # Apply saved winsorize bounds
    try:
        bounds = load_winsorize_bounds()
        df = _apply_winsorize(df, bounds)
    except FileNotFoundError:
        pass  # bounds not yet saved; skip capping for first-run inference

    df = _engineer_features(df)
    df = _encode_furnishing(df)

    # Align columns: add missing columns as 0, drop any extras
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_columns]

    # Convert booleans
    for col in df.select_dtypes(include=["bool"]).columns:
        df[col] = df[col].astype(int)

    return df


def load_feature_columns() -> list:
    """Load the saved feature column list from models/feature_columns.json."""
    with open(FEATURE_COLUMNS_PATH, "r") as f:
        return json.load(f)["feature_columns"]


def save_feature_columns(feature_columns: list) -> None:
    """Persist the feature column list to models/feature_columns.json."""
    os.makedirs(os.path.dirname(FEATURE_COLUMNS_PATH), exist_ok=True)
    with open(FEATURE_COLUMNS_PATH, "w") as f:
        json.dump({"feature_columns": feature_columns}, f, indent=2)


def load_winsorize_bounds() -> dict:
    """Load saved IQR winsorization bounds from models/winsorize_bounds.json."""
    with open(WINSORIZE_BOUNDS_PATH, "r") as f:
        return json.load(f)


def save_winsorize_bounds(bounds: dict) -> None:
    """Persist IQR winsorization bounds to models/winsorize_bounds.json."""
    os.makedirs(os.path.dirname(WINSORIZE_BOUNDS_PATH), exist_ok=True)
    with open(WINSORIZE_BOUNDS_PATH, "w") as f:
        json.dump(bounds, f, indent=2)
