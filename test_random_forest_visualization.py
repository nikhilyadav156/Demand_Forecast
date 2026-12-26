import matplotlib

# Use a non-GUI backend to avoid Tkinter errors
matplotlib.use("Agg")

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from src.models.machine_learning import (
    train_random_forest,
    recursive_forecast
)

from src.evaluation import evaluate_forecast


# --------------------------------------------------
# STEP 1: LOAD DATA
# --------------------------------------------------

print("\nSTEP 1: LOADING DATA")

data = pd.read_csv(
    "data/processed/preprocessed_data.csv",
    index_col="date",
    parse_dates=True
)

target_column = "2m_temperature_mean"
horizon = 28

print("Dataset shape:", data.shape)


# --------------------------------------------------
# STEP 2: CHRONOLOGICAL TRAIN-TEST SPLIT
# --------------------------------------------------

print("\nSTEP 2: SPLITTING DATA")

train = data.iloc[:-horizon].copy()
test = data.iloc[-horizon:].copy()

print("Training observations:", len(train))
print("Testing observations:", len(test))


# --------------------------------------------------
# STEP 3: TRAIN RANDOM FOREST
# --------------------------------------------------

print("\nSTEP 3: TRAINING RANDOM FOREST")

model, feature_columns = train_random_forest(
    data=train,
    target_column=target_column,
    n_estimators=100
)

print("Model training completed.")


# --------------------------------------------------
# STEP 4: GENERATE FORECAST
# --------------------------------------------------

print("\nSTEP 4: GENERATING FORECAST")

predictions = recursive_forecast(
    model=model,
    history=train,
    target_column=target_column,
    horizon=horizon,
    feature_columns=feature_columns
)

actual = test[target_column]

# Convert Kelvin to Celsius for visualization
actual_celsius = actual - 273.15
predicted_celsius = predictions - 273.15

# Calculate prediction errors
errors = actual.values - predictions.values

print("Forecast generated successfully.")


# --------------------------------------------------
# STEP 5: EVALUATE MODEL
# --------------------------------------------------

print("\nSTEP 5: MODEL EVALUATION")

metrics = evaluate_forecast(
    actual=actual.values,
    predicted=predictions.values
)

print("Random Forest Metrics:", metrics)


# --------------------------------------------------
# STEP 6: CREATE OUTPUT DIRECTORY
# --------------------------------------------------

output_dir = Path("artifacts/results/machine_learning")
output_dir.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# PLOT 1: ACTUAL VS PREDICTED
# --------------------------------------------------

print("\nSTEP 6: CREATING ACTUAL VS PREDICTED PLOT")

plt.figure(figsize=(14, 6))

plt.plot(
    actual_celsius.index,
    actual_celsius.values,
    label="Actual Temperature",
    marker="o"
)

plt.plot(
    predicted_celsius.index,
    predicted_celsius.values,
    label="Random Forest Prediction",
    marker="o"
)

plt.title("Actual vs Predicted Temperature (28 Days)")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    output_dir / "01_actual_vs_predicted.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# PLOT 2: PREDICTION ERRORS
# --------------------------------------------------

print("CREATING PREDICTION ERROR PLOT")

plt.figure(figsize=(14, 5))

plt.bar(
    test.index,
    errors
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.title("Random Forest Prediction Errors")
plt.xlabel("Date")
plt.ylabel("Error (Kelvin)")
plt.grid(True, axis="y", alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    output_dir / "02_prediction_errors.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# PLOT 3: FEATURE IMPORTANCE
# --------------------------------------------------

print("CREATING FEATURE IMPORTANCE PLOT")

importance = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
).head(15)

plt.figure(figsize=(10, 7))

plt.barh(
    importance["Feature"],
    importance["Importance"]
)

plt.title("Top 15 Random Forest Feature Importances")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.gca().invert_yaxis()
plt.grid(True, axis="x", alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_dir / "03_feature_importance.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# STEP 7: COMPLETION
# --------------------------------------------------

print("\nALL VISUALIZATIONS CREATED SUCCESSFULLY!")

print("\nSaved files:")

for file in output_dir.iterdir():
    if file.is_file():
        print(file)

print("\nVISUALIZATION PHASE COMPLETED!")
