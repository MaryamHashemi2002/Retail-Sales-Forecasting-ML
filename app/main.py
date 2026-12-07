"""FastAPI application for retail sales predictions."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.features import create_features

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "sales_model.joblib"

app = FastAPI(
    title="Retail Sales Forecasting API",
    description="Predict daily sales for a Rossmann-style retail store.",
    version="1.0.0",
)

class SalesRequest(BaseModel):
    Store: int = Field(..., ge=1)
    Date: date
    DayOfWeek: int = Field(ge=1, le=7)
    Open: int = Field(default=1, ge=0, le=1)
    Promo: int = Field(default=0, ge=0, le=1)
    StateHoliday: str = "0"
    SchoolHoliday: int = Field(default=0, ge=0, le=1)
    StoreType: str = "a"
    Assortment: str = "a"
    CompetitionDistance: float = 0
    CompetitionOpenSinceMonth: int = 0
    CompetitionOpenSinceYear: int = 0
    Promo2: int = 0
    Promo2SinceWeek: int = 0
    Promo2SinceYear: int = 0
    PromoInterval: str = "NoPromo2"
    CompetitionDistanceWasMissing: int = 0
    OpenWasMissing: int = 0

@app.get("/")
def root():
    return {
        "message": "Retail Sales Forecasting API is running.",
        "docs": "/docs",
        "health": "/health",
    }

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_exists": MODEL_PATH.exists(),
    }

@app.post("/predict")
def predict(request: SalesRequest):
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Trained model not found. Run `python src/train.py` first.",
        )

    if request.Open == 0:
        return {"predicted_sales": 0.0, "currency": "dataset units"}

    try:
        artifact = joblib.load(MODEL_PATH)
        model = artifact["model"]
        row = pd.DataFrame([request.model_dump()])
        X = create_features(row)
        X = X.reindex(columns=artifact["feature_columns"], fill_value=0)
        import numpy as np
        prediction_log = float(model.predict(X)[0])
        prediction = float(max(0, np.expm1(prediction_log)))
        return {"predicted_sales": round(prediction, 2), "currency": "dataset units"}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc
