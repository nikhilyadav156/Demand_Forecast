
import os
import pandas as pd

from src.models.machine_learning import (
    train_random_forest,
    recursive_forecast
)

from src.evaluation import evaluate_forecast


# ==========================================
# STEP 1: LOAD DATA
# ==========================================

print("\nSTEP 1: LOADING DATA")

data = pd.read_csv(
    "data/processed/preprocessed_data.csv",
    index_col="date",
    parse_dates=True
)

target_column = "2m_temperature_mean"
horizon = 28

development_data = data.iloc[:-horizon]
test = data.iloc[-horizon:]

actual = test[target_column]

print("Training observations:", len(development_data))
print("Testing observations:", len(test))


# ==========================================
# STEP 2: CREATE OUTPUT DIRECTORY
# ==========================================

output_dir = "artifacts/results/model_comparison"
os.makedirs(output_dir, exist_ok=True)


# ==========================================
# STEP 3: GENERATE NAIVE PREDICTIONS
# ==========================================

print("\nSTEP 2: GENERATING NAIVE PREDICTIONS")

naive_value = development_data[target_column].iloc[-1]

naive_predictions = pd.Series(
    [naive_value] * horizon,
    index=test.index,
    name="Predicted"
)

naive_results = pd.DataFrame({
    "Actual": actual,
    "Predicted": naive_predictions
})

naive_results.to_csv(
    os.path.join(output_dir, "naive_predictions.csv")
)

print("Naive predictions saved.")


# ==========================================
# STEP 4: GENERATE SEASONAL NAIVE PREDICTIONS
# ==========================================

print("\nSTEP 3: GENERATING SEASONAL NAIVE PREDICTIONS")

season_length = 365

if len(development_data) < season_length + horizon:
    raise ValueError("Not enough historical data for seasonal naive forecasting.")

seasonal_values = development_data[target_column].iloc[
    -season_length:-season_length + horizon
].values

seasonal_predictions = pd.Series(
    seasonal_values,
    index=test.index,
    name="Predicted"
)

seasonal_results = pd.DataFrame({
    "Actual": actual,
    "Predicted": seasonal_predictions
})

seasonal_results.to_csv(
    os.path.join(output_dir, "seasonal_naive_predictions.csv")
)

print("Seasonal Naive predictions saved.")


# ==========================================
# STEP 5: TRAIN RANDOM FOREST
# ==========================================

print("\nSTEP 4: TRAINING RANDOM FOREST")

rf_model, feature_columns = train_random_forest(
    data=development_data,
    target_column=target_column,
    n_estimators=100
)

print("Random Forest trained.")
print("Features:", len(feature_columns))


# ==========================================
# STEP 6: GENERATE RANDOM FOREST FORECAST
# ==========================================

print("\nSTEP 5: GENERATING RANDOM FOREST FORECAST")

rf_predictions = recursive_forecast(
    model=rf_model,
    history=development_data,
    target_column=target_column,
    horizon=horizon,
    feature_columns=feature_columns
)

rf_predictions.index = test.index
rf_predictions.name = "Predicted"

rf_results = pd.DataFrame({
    "Actual": actual,
    "Predicted": rf_predictions
})

rf_results.to_csv(
    os.path.join(output_dir, "random_forest_predictions.csv")
)

print("Random Forest predictions saved.")


# ==========================================
# STEP 7: EVALUATE ALL THREE MODELS
# ==========================================

print("\nSTEP 6: VERIFYING PREDICTIONS")

predictions = {
    "Naive": naive_predictions,
    "Seasonal Naive": seasonal_predictions,
    "Random Forest": rf_predictions
}

for model_name, predicted in predictions.items():

    metrics = evaluate_forecast(
        actual=actual,
        predicted=predicted
    )

    print(f"\n{model_name}: {metrics}")


# ==========================================
# STEP 8: FINAL VERIFICATION
# ==========================================

print("\nSTEP 7: FINAL VERIFICATION")

for filename in [
    "naive_predictions.csv",
    "seasonal_naive_predictions.csv",
    "random_forest_predictions.csv"
]:

    path = os.path.join(output_dir, filename)
    df = pd.read_csv(path, index_col=0, parse_dates=True)

    if len(df) != horizon:
        raise ValueError(f"Incorrect prediction count: {filename}")

    if not df.index.equals(test.index):
        raise ValueError(f"Date mismatch: {filename}")

    if not (df["Actual"].round(8) == actual.round(8)).all():
        raise ValueError(f"Actual values mismatch: {filename}")

    print(filename, "- Verified successfully")


print("\nAll missing prediction files generated successfully!")
