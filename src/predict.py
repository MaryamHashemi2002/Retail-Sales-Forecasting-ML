"""Generate predictions for the preprocessed Rossmann test dataset."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import create_features

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path,
                        default=ROOT / "data" / "processed" / "test_preprocessed.csv.gz")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "sales_model.joblib")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "processed" / "test_predictions.csv")
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(f"Test file not found: {args.data}")
    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}. Run src/train.py first.")

    test = pd.read_csv(args.data, compression="infer", parse_dates=["Date"])
    artifact = joblib.load(args.model)
    model = artifact["model"]

    X_test = create_features(test)
    expected = artifact["feature_columns"]
    # Align columns exactly with those used during training.
    X_test = X_test.reindex(columns=expected, fill_value=0)

    predictions = np.expm1(model.predict(X_test)).clip(min=0)
    if "Open" in test:
        predictions[test["Open"].to_numpy() == 0] = 0

    output = pd.DataFrame({
        "Id": test["Id"] if "Id" in test else np.arange(1, len(test) + 1),
        "Sales": predictions,
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)

    print(output.head())
    print(f"\nPredictions saved to: {args.output}")
    print(f"Rows: {len(output):,}")
    print(f"Missing predictions: {output['Sales'].isna().sum()}")

if __name__ == "__main__":
    main()
