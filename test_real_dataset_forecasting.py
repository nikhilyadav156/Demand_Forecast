
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.generic_data_loader import load_and_validate_csv
from src.generic_feature_engineering import create_generic_features
from src.generic_forecasting import (
    train_generic_random_forest,
    forecast_generic_random_forest
)

# STEP 1: Load dataset
data, report = load_and_validate_csv(
    file_path="data/raw/Chhattisgarh_electricity demand.csv",
    date_column="date",
    target_column="2m_temperature_mean"
)

print("DATASET LOADED")
print("Observations:", len(data))
print("Frequency:", report["frequency"])

# STEP 2: Chronological train-test split
horizon = 28

train_data = data.iloc[:-horizon].copy()
test_data = data.iloc[-horizon:].copy()

print("\nTRAINING OBSERVATIONS:", len(train_data))
print("TEST OBSERVATIONS:", len(test_data))

# STEP 3: Generate training features
featured_data, feature_report = create_generic_features(
    data=train_data,
    date_column="date",
    target_column="2m_temperature_mean"
)

print("\nFEATURES GENERATED:", feature_report["total_features"])

# STEP 4: Train Random Forest
model, feature_columns = train_generic_random_forest(
    featured_data=featured_data,
    date_column="date",
    target_column="2m_temperature_mean"
)

print("\nRANDOM FOREST TRAINING COMPLETED")

# STEP 5: Generate 28-day forecast
forecast = forecast_generic_random_forest(
    history=train_data,
    model=model,
    feature_columns=feature_columns,
    date_column="date",
    target_column="2m_temperature_mean",
    horizon=horizon
)

print("\nFORECAST GENERATED")

# STEP 6: Compare predictions with actual values
comparison = test_data[["date", "2m_temperature_mean"]].merge(
    forecast,
    on="date",
    how="inner"
)

actual = comparison["2m_temperature_mean"]
predicted = comparison["prediction"]

mae = mean_absolute_error(actual, predicted)
rmse = mean_squared_error(actual, predicted) ** 0.5

print("\nFINAL EVALUATION")
print("=" * 40)
print("Forecast observations:", len(comparison))
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))

# STEP 7: Naive baseline comparison
naive_predictions = [
    train_data["2m_temperature_mean"].iloc[-1]
] * len(comparison)

naive_mae = mean_absolute_error(actual, naive_predictions)
naive_rmse = mean_squared_error(actual, naive_predictions) ** 0.5

print("\nNAIVE BASELINE")
print("MAE:", round(naive_mae, 4))
print("RMSE:", round(naive_rmse, 4))

# STEP 8: Save predictions
comparison.to_csv(
    "artifacts/results/generic_forecast_comparison.csv",
    index=False
)

print("\nPredictions saved successfully.")

assert len(comparison) == horizon
assert comparison["prediction"].notna().all()

print("\nREAL DATASET FORECASTING TEST PASSED!")
