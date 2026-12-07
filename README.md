# Retail Sales Forecasting ML

A machine-learning project that predicts daily store sales using the Rossmann Store Sales dataset.

## Project structure

```text
Retail-Sales-Forecasting-ML/
├── app/
│   └── main.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   └── 03_feature_engineering.ipynb
├── src/
│   ├── features.py
│   ├── train.py
│   └── predict.py
├── requirements.txt
├── Dockerfile
└── README.md
```

## 1. Environment setup

Run these commands from the repository root in the VS Code terminal:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```bat
.venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Prepare the data

Run the completed notebook `02_data_preprocessing.ipynb`. It must create:

- `data/processed/train_preprocessed.csv.gz`
- `data/processed/test_preprocessed.csv.gz`

Do not commit the raw or processed datasets to GitHub unless you have a specific reason and have checked repository size and dataset licensing.

## 3. Train and evaluate

From the repository root:

```bash
python src/train.py
```

The script uses a chronological validation split: the final six weeks of training dates are held out. The model learns `log1p(Sales)` and predictions are converted back to the original sales scale.

Outputs:

- `models/sales_model.joblib`
- `models/validation_metrics.json`

Metrics include MAE, RMSE, R², and RMSPE for rows with non-zero actual sales.

**Leakage precaution:** `Customers` is excluded because it is not available in the test dataset at prediction time.

## 4. Generate test predictions

```bash
python src/predict.py
```

Output:

- `data/processed/test_predictions.csv`

The output contains `Id` and `Sales`.

## 5. Run the API

Make sure the model has been trained. Then:

```bash
uvicorn app.main:app --reload
```

Open the interactive API documentation at:

`http://127.0.0.1:8000/docs`

Endpoints:

- `GET /` — basic API information
- `GET /health` — checks API and model-file availability
- `POST /predict` — predicts sales for one store/date record

Example JSON request:

```json
{
  "Store": 1,
  "Date": "2015-07-31",
  "DayOfWeek": 5,
  "Open": 1,
  "Promo": 1,
  "StateHoliday": "0",
  "SchoolHoliday": 1,
  "StoreType": "c",
  "Assortment": "a",
  "CompetitionDistance": 1270,
  "CompetitionOpenSinceMonth": 9,
  "CompetitionOpenSinceYear": 2008,
  "Promo2": 0,
  "Promo2SinceWeek": 0,
  "Promo2SinceYear": 0,
  "PromoInterval": "NoPromo2"
}
```

The example values are illustrative. Replace them with a valid store/date record from your dataset.

## 6. Important interpretation

- This is a forecasting-style regression task, but the current model uses store/date attributes rather than lagged historical sales.
- The validation split is chronological, which is more appropriate than a random split for date-based prediction.
- The validation metrics are estimates on the held-out period; they are not a guarantee of Kaggle leaderboard performance.
- `Customers` is deliberately excluded to avoid using information unavailable when predicting the test set.
- The current model is a baseline. Later improvements can compare XGBoost/LightGBM, tune hyperparameters, and add carefully constructed lag/rolling features.

## 7. GitHub

After checking that the project runs:

```bash
git status
git add README.md requirements.txt Dockerfile .dockerignore .gitignore app src notebooks
git commit -m "Complete retail sales forecasting pipeline and prediction API"
git push
```

Do not add `.venv`, large datasets, or generated model binaries to GitHub by default.
