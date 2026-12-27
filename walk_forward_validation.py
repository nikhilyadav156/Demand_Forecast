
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

output_dir = "artifacts/results/walk_forward"
os.makedirs(output_dir, exist_ok=True)

# Keep the final 28 observations completely separate.
development_data = data.iloc[:-final_test_size]

# Reserve five 28-day windows for walk-forward validation.
validation_size = horizon * number_of_windows

initial_training_size = len(development_data) - validation_size

if initial_training_size < 365:
    raise ValueError("Insufficient initial training history.")

print("Total observations:", len(data))
print("Development observations:", len(development_data))
print("Initial training observations:", initial_training_size)
print("Validation windows:", number_of_windows)
print("Forecast horizon:", horizon)


# ==========================================
# STEP 2: VALIDATION LOOP
# ==========================================

print("\nSTEP 2: STARTING WALK-FORWARD VALIDATION")

fold_results = []

for fold in range(number_of_windows):

    print("\n" + "=" * 55)
    print(f"VALIDATION WINDOW {fold + 1}")
    print("=" * 55)

    train_end = initial_training_size + fold * horizon
    test_end = train_end + horizon

    train_data = data.iloc[:train_end]
    test_data = data.iloc[train_end:test_end]

    actual = test_data[target_column]

    print("Training observations:", len(train_data))
    print("Validation observations:", len(test_data))
    print("Validation start:", test_data.index[0].date())
    print("Validation end:", test_data.index[-1].date())

    if len(test_data) != horizon:
        raise ValueError("Incorrect validation window size.")

    # --------------------------------------
    # NAIVE
    # --------------------------------------

    naive_predictions = pd.Series(
        [train_data[target_column].iloc[-1]] * horizon,
        index=test_data.index
    )

    # --------------------------------------
    # SEASONAL NAIVE
    # --------------------------------------

    season_length = 365

    seasonal_values = train_data[target_column].iloc[
        -season_length:-season_length + horizon
    ].values

    seasonal_predictions = pd.Series(
        seasonal_values,
        index=test_data.index
    )

    # --------------------------------------
    # RANDOM FOREST
    # --------------------------------------

    print("Training Random Forest...")

    rf_model, rf_features = train_random_forest(
        data=train_data,
        target_column=target_column,
        n_estimators=100
    )

    rf_predictions = recursive_forecast(
        model=rf_model,
        history=train_data,
        target_column=target_column,
        horizon=horizon,
        feature_columns=rf_features
    )

    rf_predictions.index = test_data.index

    # --------------------------------------
    # ARIMA
    # --------------------------------------

    print("Training ARIMA(2, 0, 2)...")

    arima_model = ARIMA(
        train_data[target_column],
        order=(2, 0, 2)
    )

    arima_fitted = arima_model.fit()

    arima_predictions = pd.Series(
        arima_fitted.forecast(steps=horizon).values,
        index=test_data.index
    )

    # --------------------------------------
    # TUNED XGBOOST
    # --------------------------------------

    print("Training tuned XGBoost...")

    xgb_model, xgb_features = train_xgboost(
        data=train_data,
        target_column=target_column,
        n_estimators=400,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_lambda=2
    )

    xgb_predictions = forecast_xgboost(
        model=xgb_model,
        history=train_data,
        target_column=target_column,
        horizon=horizon,
        feature_columns=xgb_features
    )

    xgb_predictions.index = test_data.index

    # --------------------------------------
    # COLLECT PREDICTIONS
    # --------------------------------------

    model_predictions = {
        "Naive": naive_predictions,
        "Seasonal Naive": seasonal_predictions,
        "Random Forest": rf_predictions,
        "ARIMA": arima_predictions,
        "Tuned XGBoost": xgb_predictions
    }

    # --------------------------------------
    # EVALUATE EACH MODEL
    # --------------------------------------

    for model_name, predicted in model_predictions.items():

        mae = mean_absolute_error(actual, predicted)

        rmse = mean_squared_error(
            actual,
            predicted
        ) ** 0.5

        fold_results.append({
            "Window": fold + 1,
            "Start Date": test_data.index[0],
            "End Date": test_data.index[-1],
            "Model": model_name,
            "MAE": mae,
            "RMSE": rmse
        })

        print(
            f"{model_name}: "
            f"MAE={mae:.4f}, RMSE={rmse:.4f}"
        )

    # --------------------------------------
    # SAVE INDIVIDUAL WINDOW PREDICTIONS
    # --------------------------------------

    window_predictions = pd.DataFrame({
        "Actual": actual
    })

    for model_name, predicted in model_predictions.items():
        window_predictions[model_name] = predicted

    window_predictions.to_csv(
        os.path.join(
            output_dir,
            f"window_{fold + 1}_predictions.csv"
        )
    )

    print(f"Window {fold + 1} completed.")


# ==========================================
# STEP 3: SAVE FOLD RESULTS
# ==========================================

print("\nSTEP 3: SAVING FOLD RESULTS")

fold_df = pd.DataFrame(fold_results)

fold_df.to_csv(
    os.path.join(output_dir, "walk_forward_fold_results.csv"),
    index=False
)

print("Fold results saved.")


# ==========================================
# STEP 4: CALCULATE OVERALL PERFORMANCE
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

print("\nWALK-FORWARD VALIDATION SUMMARY")
print(summary.to_string())


# ==========================================
# STEP 5: SAVE SUMMARY
# ==========================================

summary.to_csv(
    os.path.join(output_dir, "walk_forward_summary.csv")
)

print("\nSTEP 5: VALIDATION COMPLETED")

print("Best model based on average RMSE:")
print(summary.index[0])

print("\nAll validation results saved successfully.")
print("Output directory:", output_dir)
