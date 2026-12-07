import pandas as pd
from src.features import create_features

def test_create_features_returns_expected_columns():
    sample = pd.DataFrame([{
        "Store": 1,
        "Date": "2015-07-31",
        "DayOfWeek": 5,
        "Open": 1,
        "Promo": 1,
        "StateHoliday": "0",
        "SchoolHoliday": 1,
        "StoreType": "a",
        "Assortment": "a",
        "CompetitionDistance": 1000,
        "CompetitionOpenSinceMonth": 9,
        "CompetitionOpenSinceYear": 2008,
        "Promo2": 0,
        "Promo2SinceWeek": 0,
        "Promo2SinceYear": 0,
        "PromoInterval": "NoPromo2",
        "CompetitionDistanceWasMissing": 0,
        "OpenWasMissing": 0,
    }])
    result = create_features(sample)
    assert "Year" in result.columns
    assert "MonthSin" in result.columns
    assert "CompetitionOpenMonths" in result.columns
    assert "Customers" not in result.columns
    assert not result.isna().any().any()
