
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

print("Dataset shape:", data.shape)


# STEP 2: CHRONOLOGICAL SPLIT
print("\nSTEP 2: CREATING TRAINING AND VALIDATION DATA")

horizon = 28

# Preserve the final 28 observations for final testing.
development_data = data.iloc[:-horizon]

# Use the last 28 development observations for validation.
tuning_train = development_data.iloc[:-horizon]
validation = development_data.iloc[-horizon:]

print("Tuning training observations:", len(tuning_train))
print("Validation observations:", len(validation))
print("Final test observations:", horizon)


# STEP 3: DEFINE HYPERPARAMETER COMBINATIONS
print("\nSTEP 3: DEFINING HYPERPARAMETERS")

parameter_sets = [
    {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 3,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 1,
        "reg_lambda": 1
    },
    {
        "n_estimators": 500,
        "learning_rate": 0.03,
        "max_depth": 3,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "reg_lambda": 1
    },
    {
        "n_estimators": 400,
        "learning_rate": 0.05,
        "max_depth": 4,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "reg_lambda": 2
    },
    {
        "n_estimators": 700,
        "learning_rate": 0.02,
        "max_depth": 4,
        "subsample": 0.9,
        "colsample_bytree": 0.8,
        "min_child_weight": 1,
        "reg_lambda": 1
    },
    {
        "n_estimators": 500,
        "learning_rate": 0.03,
        "max_depth": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3,
        "reg_lambda": 2
    },
    {
        "n_estimators": 600,
        "learning_rate": 0.03,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "reg_lambda": 2
    }
]


# STEP 4: TRAIN AND EVALUATE EACH CONFIGURATION
print("\nSTEP 4: STARTING HYPERPARAMETER TUNING")

results = []

for i, params in enumerate(parameter_sets, start=1):

    print(f"\nTraining configuration {i}/{len(parameter_sets)}")
    print("Parameters:", params)

    model, feature_columns = train_xgboost(
        data=tuning_train,
        target_column=target_column,
        **params
    )

    predictions = forecast_xgboost(
        model=model,
        history=tuning_train,
        target_column=target_column,
        horizon=horizon,
        feature_columns=feature_columns
    )

    metrics = evaluate_forecast(
        actual=validation[target_column],
        predicted=predictions
    )

    result = {
        **params,
        "MAE": metrics["MAE"],
        "RMSE": metrics["RMSE"]
    }

    results.append(result)

    print("MAE:", metrics["MAE"])
    print("RMSE:", metrics["RMSE"])


# STEP 5: COMPARE RESULTS
print("\nSTEP 5: HYPERPARAMETER COMPARISON")

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by=["RMSE", "MAE"]
).reset_index(drop=True)

print(results_df.to_string(index=False))


# STEP 6: SAVE RESULTS
print("\nSTEP 6: SAVING RESULTS")

output_dir = "artifacts/results/xgboost"
os.makedirs(output_dir, exist_ok=True)

results_df.to_csv(
    f"{output_dir}/hyperparameter_tuning_results.csv",
    index=False
)

best_result = results_df.iloc[0]

print("\nBEST PARAMETERS:")
print(best_result.to_dict())

print("\nTuning results saved successfully!")

print("\nXGBoost hyperparameter tuning completed!")
