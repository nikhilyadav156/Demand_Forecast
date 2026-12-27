
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==========================================
# STEP 1: CONFIGURATION
# ==========================================

print("\nSTEP 1: LOADING MODEL PREDICTIONS")

output_dir = "artifacts/results/model_comparison"
os.makedirs(output_dir, exist_ok=True)

prediction_files = {
    "Naive": "naive_predictions.csv",
    "Seasonal Naive": "seasonal_naive_predictions.csv",
    "Random Forest": "random_forest_predictions.csv",
    "ARIMA": "../arima/arima_forecast_results.csv",
    "Tuned XGBoost": "../xgboost/xgboost_final_test_results.csv"
}


# ==========================================
# STEP 2: LOAD ALL PREDICTIONS
# ==========================================

predictions = {}

for model_name, filename in prediction_files.items():

    path = os.path.join(output_dir, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")

    df = pd.read_csv(
        path,
        index_col=0,
        parse_dates=True
    )

    if "Actual" not in df.columns:
        raise ValueError(f"Actual column missing in {model_name}")

    if "Predicted" in df.columns:
        predicted_column = "Predicted"
    elif "ARIMA_Predicted" in df.columns:
        predicted_column = "ARIMA_Predicted"
    else:
        predicted_column = "Predicted"

    if predicted_column not in df.columns:
        raise ValueError(f"Prediction column missing in {model_name}")

    predictions[model_name] = df[
        ["Actual", predicted_column]
    ].rename(columns={predicted_column: model_name})

    print(f"{model_name}: {len(df)} observations loaded.")


# ==========================================
# STEP 3: VERIFY DATE ALIGNMENT
# ==========================================

print("\nSTEP 2: VERIFYING DATA ALIGNMENT")

reference = predictions["Naive"]
actual = reference["Actual"]

if len(actual) != 28:
    raise ValueError("Expected exactly 28 test observations.")

for model_name, df in predictions.items():

    if not df.index.equals(reference.index):
        raise ValueError(f"Date mismatch in {model_name}")

    if not df["Actual"].round(8).equals(actual.round(8)):
        raise ValueError(f"Actual values mismatch in {model_name}")

    if df[model_name].isna().any():
        raise ValueError(f"Missing predictions in {model_name}")

print("All five models have matching dates.")
print("All actual values match.")
print("All models have 28 predictions.")


# ==========================================
# STEP 4: COMBINE PREDICTIONS
# ==========================================

print("\nSTEP 3: COMBINING PREDICTIONS")

combined = pd.DataFrame(index=reference.index)
combined["Actual"] = actual

for model_name, df in predictions.items():
    combined[model_name] = df[model_name]

combined.index.name = "date"

combined.to_csv(
    os.path.join(output_dir, "all_model_predictions.csv")
)

print("Combined predictions saved.")


# ==========================================
# STEP 5: CALCULATE METRICS
# ==========================================

print("\nSTEP 4: CALCULATING METRICS")

results = []

for model_name in predictions:

    predicted = combined[model_name]

    mae = mean_absolute_error(actual, predicted)
    rmse = mean_squared_error(actual, predicted) ** 0.5

    results.append({
        "Model": model_name,
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4)
    })

comparison = pd.DataFrame(results)

comparison = comparison.sort_values("RMSE")

comparison["RMSE Rank"] = range(1, len(comparison) + 1)

comparison = comparison.set_index("Model")

print("\nFINAL MODEL COMPARISON")
print(comparison.to_string())


# ==========================================
# STEP 6: SAVE METRICS
# ==========================================

comparison.to_csv(
    os.path.join(output_dir, "model_comparison_metrics.csv")
)

print("\nMetrics saved successfully.")


# ==========================================
# STEP 7: MAE CHART
# ==========================================

print("\nSTEP 5: GENERATING MAE CHART")

mae_sorted = comparison.sort_values("MAE")

plt.figure(figsize=(10, 6))

plt.bar(mae_sorted.index, mae_sorted["MAE"])

plt.title("Model Comparison - MAE")
plt.xlabel("Models")
plt.ylabel("Mean Absolute Error (Kelvin)")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "01_mae_comparison.png"),
    dpi=300
)

plt.close()


# ==========================================
# STEP 8: RMSE CHART
# ==========================================

print("\nSTEP 6: GENERATING RMSE CHART")

rmse_sorted = comparison.sort_values("RMSE")

plt.figure(figsize=(10, 6))

plt.bar(rmse_sorted.index, rmse_sorted["RMSE"])

plt.title("Model Comparison - RMSE")
plt.xlabel("Models")
plt.ylabel("Root Mean Squared Error (Kelvin)")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "02_rmse_comparison.png"),
    dpi=300
)

plt.close()


# ==========================================
# STEP 9: ACTUAL VS ALL PREDICTIONS
# ==========================================

print("\nSTEP 7: GENERATING FORECAST COMPARISON")

plt.figure(figsize=(14, 7))

plt.plot(
    combined.index,
    combined["Actual"],
    label="Actual",
    linewidth=2.5
)

for model_name in predictions:

    plt.plot(
        combined.index,
        combined[model_name],
        label=model_name,
        linestyle="--"
    )

plt.title("Actual vs Predicted - All Models")
plt.xlabel("Date")
plt.ylabel("Temperature (Kelvin)")
plt.legend()
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "03_actual_vs_all_models.png"),
    dpi=300
)

plt.close()


# ==========================================
# STEP 10: FINAL MODEL SELECTION
# ==========================================

print("\nSTEP 8: FINAL MODEL RANKING")

best_model = comparison.index[0]

print(comparison)

print("\nBest model based on RMSE:", best_model)

print("\nALL MODEL COMPARISON TASKS COMPLETED!")
print("Output directory:", output_dir)
