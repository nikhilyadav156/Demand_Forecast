
import pandas as pd
from pathlib import Path

from src.models.arima import (
    train_arima,
    forecast_arima
)

from src.evaluation import evaluate_forecast


# -----------------------------------------
# STEP 1: LOAD DATA
# -----------------------------------------

print("\nSTEP 1: LOADING DATA")

data = pd.read_csv(
    "data/processed/preprocessed_data.csv",
    index_col="date",
    parse_dates=True
)

target_column = "2m_temperature_mean"
horizon = 28

series = data[target_column]

print("Total observations:", len(series))


# -----------------------------------------
# STEP 2: SPLIT DATA
# -----------------------------------------

print("\nSTEP 2: SPLITTING DATA")

train = series.iloc[:-horizon]
test = series.iloc[-horizon:]

print("Training observations:", len(train))
print("Testing observations:", len(test))


# -----------------------------------------
# STEP 3: TRAIN ARIMA
# -----------------------------------------

print("\nSTEP 3: TRAINING ARIMA MODEL")

model = train_arima(
    data=train,
    order=(2, 0, 2)
)

print("ARIMA training completed.")
print("Selected order: (2, 0, 2)")
print("Model AIC:", round(model.aic, 2))


# -----------------------------------------
# STEP 4: GENERATE FORECAST
# -----------------------------------------

print("\nSTEP 4: GENERATING FORECAST")

predictions = forecast_arima(
    fitted_model=model,
    horizon=horizon
)

print("\nARIMA Predictions:")
print(predictions)


# -----------------------------------------
# STEP 5: EVALUATE MODEL
# -----------------------------------------

print("\nSTEP 5: MODEL EVALUATION")

results = evaluate_forecast(
    actual=test.values,
    predicted=predictions.values
)

print("ARIMA Metrics:", results)


# -----------------------------------------
# STEP 6: COMPARE MODELS
# -----------------------------------------

print("\nSTEP 6: MODEL COMPARISON")

comparison = pd.DataFrame(
    {
        "Naive": {
            "MAE": 1.8763,
            "RMSE": 2.5824
        },

        "Seasonal Naive": {
            "MAE": 3.5092,
            "RMSE": 3.8475
        },

        "Random Forest": {
            "MAE": 1.9588,
            "RMSE": 2.3442
        },

        "ARIMA": results
    }
).T

print("\nFINAL MODEL COMPARISON:")
print(comparison)


# -----------------------------------------
# STEP 7: SAVE FORECAST
# -----------------------------------------

print("\nSTEP 7: SAVING FORECAST")

output_dir = Path("artifacts/results/arima")
output_dir.mkdir(parents=True, exist_ok=True)

forecast_results = pd.DataFrame(
    {
        "Actual": test.values,
        "ARIMA_Predicted": predictions.values
    },
    index=test.index
)

forecast_results.index.name = "date"

forecast_results.to_csv(
    output_dir / "arima_forecast_results.csv"
)

comparison.to_csv(
    output_dir / "arima_final_comparison.csv"
)

print("Forecast saved successfully.")


print("\nARIMA FORECASTING COMPLETED!")
