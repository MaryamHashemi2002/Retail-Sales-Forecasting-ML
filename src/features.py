"""Feature engineering for the Rossmann Store Sales dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "Sales"

CATEGORICAL_FEATURES = [
    "StoreType",
    "Assortment",
    "StateHoliday",
    "PromoInterval",
]

DROP_FEATURES = [
    "Sales",
    "Customers",  # unavailable in test data; using it would cause leakage
    "Date",
    "Id",
]

def _safe_numeric(df: pd.DataFrame, column: str, default: float = 0) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="coerce").fillna(default)

def create_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Convert preprocessed raw columns into model-ready features.
    Does not mutate the input dataframe.
    """
    df = data.copy()

    if "Date" not in df.columns:
        raise ValueError("Input data must contain a 'Date' column.")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    if df["Date"].isna().any():
        raise ValueError("Some Date values could not be parsed.")

    # Calendar features
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype("int16")
    df["Quarter"] = df["Date"].dt.quarter
    df["IsWeekend"] = df["Date"].dt.dayofweek.isin([5, 6]).astype("int8")

    # Cyclical encoding preserves the circular nature of calendar variables.
    df["MonthSin"] = np.sin(2 * np.pi * df["Month"] / 12)
    df["MonthCos"] = np.cos(2 * np.pi * df["Month"] / 12)
    df["DayOfWeekSin"] = np.sin(2 * np.pi * _safe_numeric(df, "DayOfWeek", 1) / 7)
    df["DayOfWeekCos"] = np.cos(2 * np.pi * _safe_numeric(df, "DayOfWeek", 1) / 7)

    # Competition features. A zero opening year/month means information is unknown.
    comp_year = _safe_numeric(df, "CompetitionOpenSinceYear", 0)
    comp_month = _safe_numeric(df, "CompetitionOpenSinceMonth", 0)
    has_competition_start = ((comp_year > 0) & (comp_month > 0)).astype("int8")
    df["CompetitionInfoAvailable"] = has_competition_start
    df["CompetitionOpenMonths"] = np.where(
        has_competition_start == 1,
        (df["Year"] - comp_year) * 12 + (df["Month"] - comp_month),
        0,
    )
    df["CompetitionOpenMonths"] = df["CompetitionOpenMonths"].clip(lower=0)
    distance = _safe_numeric(df, "CompetitionDistance", 0)
    df["CompetitionDistanceLog"] = np.log1p(distance)

    # Promo2: whether the recurring promotion has started by this observation date.
    promo2 = _safe_numeric(df, "Promo2", 0)
    promo_year = _safe_numeric(df, "Promo2SinceYear", 0)
    promo_week = _safe_numeric(df, "Promo2SinceWeek", 0)
    iso = df["Date"].dt.isocalendar()
    df["Promo2Active"] = (
        (promo2 == 1)
        & (promo_year > 0)
        & (promo_week > 0)
        & (
            (iso.year.astype(int) > promo_year)
            | (
                (iso.year.astype(int) == promo_year)
                & (iso.week.astype(int) >= promo_week)
            )
        )
    ).astype("int8")

    # PromoInterval is a comma-separated list such as "Jan,Apr,Jul,Oct".
    month_names = df["Date"].dt.strftime("%b")
    intervals = df.get("PromoInterval", pd.Series("NoPromo2", index=df.index))
    interval_strings = intervals.fillna("NoPromo2").astype(str)
    df["Promo2MonthActive"] = np.fromiter(
        (
            int(active == 1 and month in [part.strip() for part in interval.split(",")])
            for active, month, interval in zip(
                df["Promo2Active"], month_names, interval_strings
            )
        ),
        dtype="int8",
        count=len(df),
    )

    # Ensure expected categorical columns exist and contain no nulls.
    for col in CATEGORICAL_FEATURES:
        if col not in df.columns:
            df[col] = "Unknown"
        df[col] = df[col].fillna("Unknown").astype(str)

    # Ensure important numeric inputs exist and are numeric.
    numeric_defaults = {
        "Store": 0, "DayOfWeek": 1, "Open": 1, "Promo": 0,
        "SchoolHoliday": 0, "CompetitionDistance": 0,
        "CompetitionOpenSinceMonth": 0, "CompetitionOpenSinceYear": 0,
        "Promo2": 0, "Promo2SinceWeek": 0, "Promo2SinceYear": 0,
        "CompetitionDistanceWasMissing": 0, "OpenWasMissing": 0,
    }
    for col, default in numeric_defaults.items():
        df[col] = _safe_numeric(df, col, default)

    # Remove raw columns that should not be model inputs.
    df = df.drop(columns=[c for c in DROP_FEATURES if c in df.columns])

    # The model uses numeric + categorical columns only.
    return df.replace([np.inf, -np.inf], np.nan).fillna(0)
