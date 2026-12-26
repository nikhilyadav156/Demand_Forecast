import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import os

from src.models.xgboost_model import (
    train_xgboost,
    forecast_xgboost
)


# Load dataset
data = pd.read_csv(
    "data/processed/preprocessed_data.csv",
    index_col="date",
    parse_dates=True
)

target_column = "2m_temperature_mean"
horizon = 28

train = data.iloc[:-horizon]
test = data.iloc[-horizon:]


# Train model
model, feature_columns = train_xgboost(
    data=train,
    target_column=target_column
)

# Generate predictions
predictions = forecast_xgboost(
    model=model,
    history=train,
    target_column=target_column,
    horizon=horizon,
    feature_columns=feature_columns
)


# Create output directory
output_dir = "artifacts/results/xgboost"
os.makedirs(output_dir, exist_ok=True)


# 1. Actual vs Predicted
plt.figure(figsize=(14, 6))

plt.plot(
    test.index,
    test[target_column],
    label="Actual",
    linewidth=2
)

plt.plot(
    predictions.index,
    predictions,
    label="XGBoost Prediction",
    linestyle="--",
    linewidth=2
)

plt.title("XGBoost: Actual vs Predicted")
plt.xlabel("Date")
plt.ylabel("Temperature (Kelvin)")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    f"{output_dir}/01_actual_vs_predicted.png"
)

plt.close()


# 2. Prediction Errors
errors = test[target_column] - predictions

plt.figure(figsize=(14, 5))

plt.plot(
    errors.index,
    errors,
    marker="o"
)

plt.axhline(y=0, linestyle="--")

plt.title("XGBoost Prediction Errors")
plt.xlabel("Date")
plt.ylabel("Error (Kelvin)")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    f"{output_dir}/02_prediction_errors.png"
)

plt.close()


# 3. Feature Importance
importance = pd.Series(
    model.feature_importances_,
    index=feature_columns
).sort_values(ascending=False)

plt.figure(figsize=(12, 7))

importance.sort_values().plot(
    kind="barh"
)

plt.title("XGBoost Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig(
    f"{output_dir}/03_feature_importance.png"
)

plt.close()


print("All XGBoost visualizations saved successfully!")
print("Output directory:", output_dir)
