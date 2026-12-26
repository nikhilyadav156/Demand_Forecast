
import pandas as pd

from src.models.xgboost_model import (
    train_xgboost,
    forecast_xgboost
)

from src.evaluation import evaluate_forecast


# STEP 1: LOAD DATA
print("\nSTEP 1: LOADING DATA")

data = pd.read_csv(
    "data/processed/preprocessed_data.csv",
    index_col="date",
    parse_dates=True
)

target_column = "2m_temperature_mean"

print("Dataset shape:", data.shape)


# STEP 2: SPLIT DATA
print("\nSTEP 2: SPLITTING DATA")

horizon = 28

train = data.iloc[:-horizon]
test = data.iloc[-horizon:]

print("Training observations:", len(train))
print("Testing observations:", len(test))


# STEP 3: TRAIN XGBOOST
print("\nSTEP 3: TRAINING XGBOOST")

model, feature_columns = train_xgboost(
    data=train,
    target_column=target_column
)

print("XGBoost training completed.")
print("Number of features:", len(feature_columns))


# STEP 4: GENERATE FORECAST
print("\nSTEP 4: GENERATING FORECAST")

predictions = forecast_xgboost(
    model=model,
    history=train,
    target_column=target_column,
    horizon=horizon,
    feature_columns=feature_columns
)

print("Forecast generated successfully.")
print(predictions)


# STEP 5: EVALUATE MODEL
print("\nSTEP 5: MODEL EVALUATION")

metrics = evaluate_forecast(
    actual=test[target_column],
    predicted=predictions
)

print("XGBoost Metrics:", metrics)


# STEP 6: SAVE RESULTS
print("\nSTEP 6: SAVING RESULTS")

results = pd.DataFrame({
    "Actual": test[target_column],
    "Predicted": predictions
})

results.to_csv(
    "artifacts/results/xgboost_forecast_results.csv"
)

print("Results saved successfully.")

print("\nXGBoost testing completed!")
