
import os
import warnings
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA

from src.models.machine_learning import (
    train_random_forest,
    recursive_forecast
)

from src.models.xgboost_model import (
    train_xgboost,
    forecast_xgboost
)

warnings.filterwarnings("ignore")


# ==========================================
# STEP 1: CONFIGURATION
# ==========================================

print("\nSTEP 1: LOADING DATA")

data = pd.read_csv(
    "data/processed/preprocessed_data.csv",
    index_col="date",
    parse_dates=True
)

target_column = "2m_temperature_mean"

horizon = 28
number_of_windows = 5
final_test_size = 28

output_dir = "artifacts/results/nested_walk_forward"
os.makedirs(output_dir, exist_ok=True)

# Keep final holdout separate.
development_data = data.iloc[:-final_test_size]

validation_size = horizon * number_of_windows
initial_training_size = len(development_data) - validation_size

if initial_training_size < 365:
    raise ValueError("Insufficient training history.")

print("Total observations:", len(data))
print("Development observations:", len(development_data))
print("Initial training observations:", initial_training_size)
print("Outer validation windows:", number_of_windows)


# ==========================================
# STEP 2: XGBOOST CONFIGURATIONS
# ==========================================

configurations = [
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


# ==========================================
# STEP 3: OUTER WALK-FORWARD VALIDATION
# ==========================================

print("\nSTEP 2: STARTING NESTED VALIDATION")

fold_results = []
tuning_results = []
prediction_files = []

for fold in range(number_of_windows):

    print("\n" + "=" * 60)
    print(f"OUTER VALIDATION WINDOW {fold + 1}")
    print("=" * 60)

    train_end = initial_training_size + fold * horizon
    outer_test_end = train_end + horizon

    outer_train = data.iloc[:train_end]
    outer_test = data.iloc[train_end:outer_test_end]

    actual = outer_test[target_column]

    print("Outer training observations:", len(outer_train))
    print("Outer validation observations:", len(outer_test))
    print("Outer validation start:", outer_test.index[0].date())
    print("Outer validation end:", outer_test.index[-1].date())

    # --------------------------------------
    # INNER CHRONOLOGICAL SPLIT
    # --------------------------------------

    inner_train = outer_train.iloc[:-horizon]
    inner_validation = outer_train.iloc[-horizon:]

    inner_actual = inner_validation[target_column]

    print("\nINNER HYPERPARAMETER TUNING")
    print("Inner training observations:", len(inner_train))
    print("Inner validation observations:", len(inner_validation))

    best_config = None
    best_rmse = float("inf")
    best_inner_mae = None

    # --------------------------------------
    # TEST ALL SIX CONFIGURATIONS
    # --------------------------------------

    for config_number, config in enumerate(configurations, start=1):

        print(f"\nTesting configuration {config_number}/6")

        model, feature_columns = train_xgboost(
            data=inner_train,
            target_column=target_column,
            **config
        )

        predictions = forecast_xgboost(
            model=model,
            history=inner_train,
            target_column=target_column,
            horizon=horizon,
            feature_columns=feature_columns
        )

        predictions.index = inner_validation.index

        mae = mean_absolute_error(
            inner_actual,
            predictions
        )

        rmse = mean_squared_error(
            inner_actual,
            predictions
        ) ** 0.5

        tuning_results.append({
            "Window": fold + 1,
            "Configuration": config_number,
            **config,
            "Inner_MAE": mae,
            "Inner_RMSE": rmse
        })

        print(f"Inner MAE: {mae:.4f}")
        print(f"Inner RMSE: {rmse:.4f}")

        if rmse < best_rmse:
            best_rmse = rmse
            best_inner_mae = mae
            best_config = config.copy()

    print("\nSELECTED CONFIGURATION")
    print(best_config)
    print("Best inner RMSE:", round(best_rmse, 4))

    # --------------------------------------
    # REFIT XGBOOST ON OUTER TRAINING DATA
    # --------------------------------------

    print("\nREFITTING SELECTED XGBOOST MODEL")

    xgb_model, xgb_features = train_xgboost(
        data=outer_train,
        target_column=target_column,
        **best_config
    )

    xgb_predictions = forecast_xgboost(
        model=xgb_model,
        history=outer_train,
        target_column=target_column,
        horizon=horizon,
        feature_columns=xgb_features
    )

    xgb_predictions.index = outer_test.index

    # --------------------------------------
    # NAIVE FORECAST
    # --------------------------------------

    naive_predictions = pd.Series(
        [outer_train[target_column].iloc[-1]] * horizon,
        index=outer_test.index
    )

    # --------------------------------------
    # SEASONAL NAIVE FORECAST
    # --------------------------------------

    seasonal_values = outer_train[target_column].iloc[
        -365:-365 + horizon
    ].values

    seasonal_predictions = pd.Series(
        seasonal_values,
        index=outer_test.index
    )

    # --------------------------------------
    # RANDOM FOREST
    # --------------------------------------

    print("\nTRAINING RANDOM FOREST")

    rf_model, rf_features = train_random_forest(
        data=outer_train,
        target_column=target_column,
        n_estimators=100
    )

    rf_predictions = recursive_forecast(
        model=rf_model,
        history=outer_train,
        target_column=target_column,
        horizon=horizon,
        feature_columns=rf_features
    )

    rf_predictions.index = outer_test.index

    # --------------------------------------
    # ARIMA
    # --------------------------------------

    print("\nTRAINING ARIMA")

    arima_model = ARIMA(
        outer_train[target_column],
        order=(2, 0, 2)
    )

    arima_fitted = arima_model.fit()

    arima_predictions = pd.Series(
        arima_fitted.forecast(steps=horizon).values,
        index=outer_test.index
    )

    # --------------------------------------
    # COLLECT PREDICTIONS
    # --------------------------------------

    model_predictions = {
        "Naive": naive_predictions,
        "Seasonal Naive": seasonal_predictions,
        "Random Forest": rf_predictions,
        "ARIMA": arima_predictions,
        "Nested Tuned XGBoost": xgb_predictions
    }

    # --------------------------------------
    # EVALUATE OUTER WINDOW
    # --------------------------------------

    print("\nOUTER VALIDATION RESULTS")

    for model_name, predicted in model_predictions.items():

        mae = mean_absolute_error(actual, predicted)

        rmse = mean_squared_error(
            actual,
            predicted
        ) ** 0.5

        fold_results.append({
            "Window": fold + 1,
            "Start Date": outer_test.index[0],
            "End Date": outer_test.index[-1],
            "Model": model_name,
            "MAE": mae,
            "RMSE": rmse
        })

        print(
            f"{model_name}: "
            f"MAE={mae:.4f}, RMSE={rmse:.4f}"
        )

    # Save selected configuration for this fold.
    selected_record = {
        "Window": fold + 1,
        "Best_Inner_MAE": best_inner_mae,
        "Best_Inner_RMSE": best_rmse,
        **best_config
    }

    prediction_files.append(selected_record)

    # --------------------------------------
    # SAVE OUTER PREDICTIONS
    # --------------------------------------

    combined = pd.DataFrame({"Actual": actual})

    for model_name, predicted in model_predictions.items():
        combined[model_name] = predicted

    combined.to_csv(
        os.path.join(
            output_dir,
            f"window_{fold + 1}_predictions.csv"
        )
    )

    print(f"\nWindow {fold + 1} completed.")


# ==========================================
# STEP 4: SAVE RESULTS
# ==========================================

print("\nSTEP 3: SAVING RESULTS")

fold_df = pd.DataFrame(fold_results)
fold_df.to_csv(
    os.path.join(output_dir, "nested_fold_results.csv"),
    index=False
)

tuning_df = pd.DataFrame(tuning_results)
tuning_df.to_csv(
    os.path.join(output_dir, "inner_tuning_results.csv"),
    index=False
)

selected_df = pd.DataFrame(prediction_files)
selected_df.to_csv(
    os.path.join(output_dir, "selected_configurations.csv"),
    index=False
)

print("Fold results saved.")
print("Inner tuning results saved.")
print("Selected configurations saved.")


# ==========================================
# STEP 5: OVERALL SUMMARY
# ==========================================

print("\nSTEP 4: CALCULATING OVERALL PERFORMANCE")

summary = fold_df.groupby("Model").agg(
    Average_MAE=("MAE", "mean"),
    Average_RMSE=("RMSE", "mean"),
    MAE_Std=("MAE", "std"),
    RMSE_Std=("RMSE", "std")
)

summary = summary.sort_values("Average_RMSE")
summary["RMSE Rank"] = range(1, len(summary) + 1)
summary = summary.round(4)

print("\nNESTED WALK-FORWARD SUMMARY")
print(summary.to_string())

summary.to_csv(
    os.path.join(output_dir, "nested_walk_forward_summary.csv")
)


# ==========================================
# STEP 6: COMPLETION
# ==========================================

print("\nSTEP 5: NESTED VALIDATION COMPLETED")

print("Best model based on average RMSE:")
print(summary.index[0])

print("\nAll nested validation files saved.")
print("Output directory:", output_dir)
