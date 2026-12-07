"""Train and evaluate the retail sales forecasting model."""
from __future__ import annotations

import argparse
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from features import CATEGORICAL_FEATURES, create_features

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "processed" / "train_preprocessed.csv.gz"
DEFAULT_MODEL = ROOT / "models" / "sales_model.joblib"
DEFAULT_METRICS = ROOT / "models" / "validation_metrics.json"

def rmspe(y_true, y_pred):
    """Rossmann-style RMSPE, excluding rows where actual sales are zero."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if not mask.any():
        return float("nan")
    return float(np.sqrt(np.mean(np.square((y_true[mask] - y_pred[mask]) / y_true[mask]))))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(f"Training file not found: {args.data}")

    data = pd.read_csv(args.data, compression="infer", parse_dates=["Date"])
    if "Sales" not in data:
        raise ValueError("Training data must contain the Sales target column.")

    # Chronological holdout: the final 6 weeks are used for validation.
    max_date = data["Date"].max()
    cutoff = max_date - pd.Timedelta(days=42)
    train_df = data.loc[data["Date"] < cutoff].copy()
    valid_df = data.loc[data["Date"] >= cutoff].copy()

    if train_df.empty or valid_df.empty:
        raise ValueError("Temporal split produced an empty train or validation set.")

    X_train = create_features(train_df)
    X_valid = create_features(valid_df)
    y_train = np.log1p(train_df["Sales"].clip(lower=0))
    y_valid = valid_df["Sales"].to_numpy(dtype=float)

    categorical = [c for c in CATEGORICAL_FEATURES if c in X_train.columns]
    numeric = [c for c in X_train.columns if c not in categorical]

    preprocess = ColumnTransformer(
        transformers=[
            ("categorical", OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1
            ), categorical),
            ("numeric", "passthrough", numeric),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    model = Pipeline(steps=[
        ("preprocess", preprocess),
        ("regressor", HistGradientBoostingRegressor(
            learning_rate=0.08,
            max_iter=180,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=12,
            random_state=42,
        )),
    ])

    print(f"Training rows: {len(train_df):,}")
    print(f"Validation rows: {len(valid_df):,}")
    print(f"Validation starts: {cutoff.date()}")
    model.fit(X_train, y_train)

    predictions = np.expm1(model.predict(X_valid)).clip(min=0)
    # Closed stores have zero sales by definition.
    if "Open" in valid_df:
        predictions[valid_df["Open"].to_numpy() == 0] = 0

    metrics = {
        "validation_start": str(cutoff.date()),
        "validation_end": str(max_date.date()),
        "train_rows": int(len(train_df)),
        "validation_rows": int(len(valid_df)),
        "MAE": float(mean_absolute_error(y_valid, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_valid, predictions))),
        "R2": float(r2_score(y_valid, predictions)),
        "RMSPE_nonzero_sales": rmspe(y_valid, predictions),
    }

    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model,
        "feature_columns": list(X_train.columns),
        "categorical_features": categorical,
        "model_name": "HistGradientBoostingRegressor",
    }, args.model)
    args.metrics.write_text(json.dumps(metrics, indent=4), encoding="utf-8")

    print("\nValidation metrics:")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    print(f"\nSaved model: {args.model}")
    print(f"Saved metrics: {args.metrics}")

if __name__ == "__main__":
    main()
