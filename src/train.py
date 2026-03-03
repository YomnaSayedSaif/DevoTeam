"""
train.py
--------
Production model training script for the Housing AVM.

Usage:
    python src/train.py --data housing_data.csv --output models/

Trains regularised linear models (Ridge, Lasso, ElasticNet) and Optuna-tuned
tree ensembles (RandomForest, GradientBoosting, XGBoost) — all with explicit
regularisation (max_depth, min_samples_leaf, max_features, ccp_alpha, reg_alpha,
reg_lambda, gamma, etc.).  Evaluates on a held-out test set, saves the best
model as models/avm_model.joblib, and writes feature column metadata to
models/feature_columns.json.
"""

import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import optuna
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    StackingRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    cross_val_score,
    GridSearchCV,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Allow importing from the src package regardless of cwd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import load_and_preprocess, save_feature_columns

RANDOM_STATE = 42
TEST_SIZE = 0.20


def evaluate(model, X_test, y_test, label: str, log_target: bool = False) -> dict:
    """Print and return regression metrics for a fitted model."""
    preds = model.predict(X_test)
    if log_target:
        preds = np.expm1(preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"\n[{label}]")
    print(f"  RMSE : {rmse:,.0f}")
    print(f"  MAE  : {mae:,.0f}")
    print(f"  R²   : {r2:.4f}")
    return {"rmse": rmse, "mae": mae, "r2": r2}


def train(csv_path: str, output_dir: str) -> None:
    print(f"Loading data from: {csv_path}")
    X, y, feature_columns = load_and_preprocess(csv_path)
    print(f"  Rows: {len(X)}, Features: {len(feature_columns)}")
    print(f"  Features: {feature_columns}")

    # Log-transform target: compresses right skew, improves linear model fit
    y_log = np.log1p(y)

    # ── Train / test split ────────────────────────────────────────────────────
    X_train, X_test, y_train_log, y_test_log = train_test_split(
        X, y_log, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    y_test = np.expm1(y_test_log)  # original-scale for reporting
    print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")

    # ── Baseline: Ridge in a StandardScaler pipeline ──────────────────────────
    # Ridge handles multicollinearity from engineered features; scaler normalises
    ridge_gs = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("ridge", Ridge())]),
        {"ridge__alpha": [0.01, 0.1, 1.0, 10.0, 50.0, 100.0, 300.0, 500.0, 1000.0, 3000.0]},
        cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1,
    )
    ridge_gs.fit(X_train, y_train_log)
    best_ridge = ridge_gs.best_estimator_
    print(f"\nRidge best alpha: {ridge_gs.best_params_['ridge__alpha']}")
    lr_metrics = evaluate(best_ridge, X_test, y_test, "Ridge (scaled + log-target)", log_target=True)

    # ── Lasso: L1 regularisation — performs automatic feature selection ─────────
    lasso_gs = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("lasso", Lasso(max_iter=10000))]),
        {"lasso__alpha": [0.0001, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]},
        cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1,
    )
    lasso_gs.fit(X_train, y_train_log)
    best_lasso = lasso_gs.best_estimator_
    n_nonzero = np.sum(best_lasso.named_steps["lasso"].coef_ != 0)
    print(f"Lasso best alpha: {lasso_gs.best_params_['lasso__alpha']}  (non-zero coefs: {n_nonzero}/{len(feature_columns)})")
    lasso_metrics = evaluate(best_lasso, X_test, y_test, "Lasso (scaled + log-target)", log_target=True)

    # ── ElasticNet: L1+L2, robust to correlated polynomial features ──────────────
    enet_gs = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("enet", ElasticNet(max_iter=50000))]),
        {
            "enet__alpha":    [0.001, 0.005, 0.01, 0.05, 0.1, 0.3, 0.5],
            "enet__l1_ratio": [0.1, 0.2, 0.3, 0.5, 0.7, 0.9],
        },
        cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1,
    )
    enet_gs.fit(X_train, y_train_log)
    best_enet = enet_gs.best_estimator_
    print(f"ElasticNet best: {enet_gs.best_params_}")
    enet_metrics = evaluate(best_enet, X_test, y_test, "ElasticNet (scaled + log-target)", log_target=True)

    # ── Candidate: Random Forest (Optuna-tuned with regularisation) ────────
    print("\nTuning RandomForest (Optuna, 60 trials, 5-fold CV) ...")

    def _rf_objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600),
            "max_depth": trial.suggest_int("max_depth", 4, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 30),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "max_features": trial.suggest_float("max_features", 0.3, 1.0),
            "ccp_alpha": trial.suggest_float("ccp_alpha", 0.0, 0.05),
        }
        mdl = RandomForestRegressor(**params, random_state=RANDOM_STATE, n_jobs=-1)
        scores = cross_val_score(mdl, X_train, y_train_log, cv=5,
                                 scoring="neg_root_mean_squared_error", n_jobs=-1)
        return -scores.mean()

    rf_study = optuna.create_study(direction="minimize",
                                   sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    rf_study.optimize(_rf_objective, n_trials=60, show_progress_bar=True)
    print(f"  Best params: {rf_study.best_params}")
    rf = RandomForestRegressor(**rf_study.best_params, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_train, y_train_log)
    rf_metrics = evaluate(rf, X_test, y_test, "RandomForest (Optuna + regularised)", log_target=True)

    # ── GradientBoosting via Optuna (with regularisation) ────────────────────
    print("\nTuning GradientBoosting (Optuna, 60 trials, 5-fold CV) ...")

    def _gb_objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 3, 30),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "max_features": trial.suggest_float("max_features", 0.3, 1.0),
            "ccp_alpha": trial.suggest_float("ccp_alpha", 0.0, 0.02),
        }
        mdl = GradientBoostingRegressor(**params, random_state=RANDOM_STATE)
        scores = cross_val_score(mdl, X_train, y_train_log, cv=5,
                                 scoring="neg_root_mean_squared_error", n_jobs=-1)
        return -scores.mean()

    gb_study = optuna.create_study(direction="minimize",
                                   sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    gb_study.optimize(_gb_objective, n_trials=60, show_progress_bar=True)
    print(f"  Best params: {gb_study.best_params}")
    best_gb = GradientBoostingRegressor(**gb_study.best_params, random_state=RANDOM_STATE)
    best_gb.fit(X_train, y_train_log)
    gb_metrics = evaluate(best_gb, X_test, y_test, "GradientBoosting (Optuna + log-target)", log_target=True)

    # ── XGBoost via Optuna ───────────────────────────────────────────────────
    print("\nTuning XGBoost (Optuna, 80 trials, 5-fold CV) ...")

    def _xgb_objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-1, 20.0, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 15),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        }
        mdl = XGBRegressor(**params, random_state=RANDOM_STATE,
                           eval_metric="rmse", verbosity=0)
        scores = cross_val_score(mdl, X_train, y_train_log, cv=5,
                                 scoring="neg_root_mean_squared_error", n_jobs=-1)
        return -scores.mean()

    xgb_study = optuna.create_study(direction="minimize",
                                     sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    xgb_study.optimize(_xgb_objective, n_trials=80, show_progress_bar=True)
    print(f"  Best params: {xgb_study.best_params}")
    best_xgb = XGBRegressor(**xgb_study.best_params, random_state=RANDOM_STATE,
                            eval_metric="rmse", verbosity=0)
    best_xgb.fit(X_train, y_train_log)
    xgb_metrics = evaluate(best_xgb, X_test, y_test, "XGBoost (Optuna + log-target)", log_target=True)

    # ── Stacking Ensemble: combines linear + tree perspectives ───────────────
    print("\nTraining Stacking Ensemble (Ridge + GB + XGB) ...")
    stack = StackingRegressor(
        estimators=[
            ("ridge", best_ridge),
            ("gb",    best_gb),
            ("xgb",   best_xgb),
        ],
        final_estimator=Ridge(alpha=1.0),
        cv=5, n_jobs=-1,
    )
    stack.fit(X_train, y_train_log)
    stack_metrics = evaluate(stack, X_test, y_test, "Stacking (Ridge+GB+XGB)", log_target=True)

    # ── Select best model ─────────────────────────────────────────────────────
    candidates = [
        ("Ridge",            best_ridge, lr_metrics),
        ("Lasso",            best_lasso, lasso_metrics),
        ("ElasticNet",       best_enet,  enet_metrics),
        ("RandomForest",     rf,         rf_metrics),
        ("GradientBoosting", best_gb,    gb_metrics),
        ("XGBoost",          best_xgb,   xgb_metrics),
        ("Stacking",         stack,      stack_metrics),
    ]
    best_name, best_model, best_metrics = min(candidates, key=lambda c: c[2]["rmse"])
    print(f"\nBest model: {best_name}  (RMSE={best_metrics['rmse']:,.0f}, R²={best_metrics['r2']:.4f})")

    # Tag so predict.py knows to back-transform predictions
    best_model._log_target = True

    # ── Persist ───────────────────────────────────────────────────────────────
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "avm_model.joblib")
    joblib.dump(best_model, model_path)
    save_feature_columns(feature_columns)
    print(f"\nModel saved to   : {model_path}")
    print(f"Features saved to: {os.path.join(output_dir, 'feature_columns.json')}")

    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "best_model": best_name,
                "log_target": True,
                "test_rmse": best_metrics["rmse"],
                "test_mae": best_metrics["mae"],
                "test_r2": best_metrics["r2"],
                "all_models": {
                    "Ridge": lr_metrics,
                    "Lasso": lasso_metrics,
                    "ElasticNet": enet_metrics,
                    "RandomForest": rf_metrics,
                    "GradientBoosting": gb_metrics,
                    "XGBoost": xgb_metrics,
                    "Stacking": stack_metrics,
                },
            },
            f, indent=2,
        )
    print(f"Metrics saved to : {metrics_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AVM model")
    parser.add_argument(
        "--data",
        default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "housing_data.csv",
        ),
        help="Path to housing_data.csv",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "models",
        ),
        help="Output directory for model artifacts",
    )
    args = parser.parse_args()
    train(args.data, args.output)
