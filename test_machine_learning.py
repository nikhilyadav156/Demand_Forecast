
import pandas as pd

from src.models.machine_learning import (
    train_random_forest,
    recursive_forecast
)

from src.evaluation import evaluate_forecast


# STEP 1: Load data
print("\nSTEP 1: LOADING DATA")

data = pd.read_csv(
    "data/processed/preprocessed_data.csv",
    index_col="date",
    parse_dates=True
)

target_column = "2m_temperature_mean"
horizon = 28

series = data[target_column]

print("Total observations:", len(data))


# STEP 2: Chronological split
print("\nSTEP 2: SPLITTING DATA")

train = data.iloc[:-horizon].copy()
test = data.iloc[-horizon:].copy()

print("Training observations:", len(train))
print("Testing observations:", len(test))


# STEP 3: Train Random Forest
print("\nSTEP 3: TRAINING RANDOM FOREST")

model, feature_columns = train_random_forest(
    data=train,
    target_column=target_column,
    n_estimators=100
)

print("Random Forest training completed.")
print("Number of input features:", len(feature_columns))


# STEP 4: Generate 28-day forecast
print("\nSTEP 4: GENERATING FORECAST")

predictions = recursive_forecast(
    model=model,
    history=train,
    target_column=target_column,
    horizon=horizon,
    feature_columns=feature_columns
)

print("\nPredictions:")
print(predictions)


# STEP 5: Evaluate model
print("\nSTEP 5: EVALUATING MODEL")

results = evaluate_forecast(
    actual=test[target_column].values,
    predicted=predictions.values
)

print("Random Forest Metrics:", results)


# STEP 6: Compare with baseline
print("\nSTEP 6: BASELINE COMPARISON")

comparison = pd.DataFrame(
    {
        "Naive": {"MAE": 1.8763, "RMSE": 2.5824},
        "Seasonal Naive": {"MAE": 3.5092, "RMSE": 3.8475},
        "Random Forest": results
    }
).T

print(comparison)

print("\nRANDOM FOREST FORECASTING COMPLETED!")
