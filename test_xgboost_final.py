
import pandas as pd
import os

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
horizon = 28

# Keep final test data untouched during tuning.
development_data = data.iloc[:-horizon]
test = data.iloc[-horizon:]

print("Development observations:", len(development_data))
print("Final test observations:", len(test))


# STEP 2: TRAIN FINAL MODEL
print("\nSTEP 2: TRAINING TUNED XGBOOST")

model, feature_columns = train_xgboost(
    data=development_data,
    target_column=target_column,
    n_estimators=400,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    reg_lambda=2
)

print("Final XGBoost model trained.")
print("Features:", len(feature_columns))


# STEP 3: GENERATE FINAL FORECAST
print("\nSTEP 3: GENERATING FINAL FORECAST")

predictions = forecast_xgboost(
    model=model,
    history=development_data,
    target_column=target_column,
    horizon=horizon,
    feature_columns=feature_columns
)

print("Final forecast generated.")


# STEP 4: EVALUATE
print("\nSTEP 4: FINAL MODEL EVALUATION")

metrics = evaluate_forecast(
    actual=test[target_column],
    predicted=predictions
)

print("Final XGBoost Metrics:", metrics)


# STEP 5: SAVE RESULTS
print("\nSTEP 5: SAVING FINAL RESULTS")

output_dir = "artifacts/results/xgboost"
os.makedirs(output_dir, exist_ok=True)

results = pd.DataFrame({
    "Actual": test[target_column],
    "Predicted": predictions
})

results.to_csv(
    f"{output_dir}/xgboost_final_test_results.csv"
)

print("Final results saved successfully.")

print("\nFinal XGBoost evaluation completed!")
