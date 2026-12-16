
import pandas as pd

from src.models.baseline import (
    naive_forecast,
    seasonal_naive_forecast
)

from src.evaluation import evaluate_forecast


# STEP 1: Load processed data
print("\nSTEP 1: LOADING DATA")

data = pd.read_csv(
    "data/processed/preprocessed_data.csv",
    index_col="date",
    parse_dates=True
)

target_column = "2m_temperature_mean"

series = data[target_column]

print("Total observations:", len(series))


# STEP 2: Chronological train-test split
print("\nSTEP 2: SPLITTING DATA")

horizon = 28

train = series.iloc[:-horizon]
test = series.iloc[-horizon:]

print("Training observations:", len(train))
print("Testing observations:", len(test))
print("Forecast start:", test.index.min())
print("Forecast end:", test.index.max())


# STEP 3: Naive forecast
print("\nSTEP 3: NAIVE FORECAST")

naive_predictions = naive_forecast(
    train=train,
    horizon=horizon
)

naive_results = evaluate_forecast(
    actual=test.values,
    predicted=naive_predictions
)

print("Naive Forecast Metrics:", naive_results)


# STEP 4: Seasonal naive forecast
print("\nSTEP 4: SEASONAL NAIVE FORECAST")

seasonal_predictions = seasonal_naive_forecast(
    train=train,
    horizon=horizon,
    season_length=365
)

seasonal_results = evaluate_forecast(
    actual=test.values,
    predicted=seasonal_predictions
)

print("Seasonal Naive Metrics:", seasonal_results)


# STEP 5: Compare models
print("\nSTEP 5: MODEL COMPARISON")

comparison = pd.DataFrame(
    [naive_results, seasonal_results],
    index=["Naive", "Seasonal Naive"]
)

print(comparison)

print("\nBASELINE FORECASTING COMPLETED!")
