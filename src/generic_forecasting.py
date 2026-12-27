
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor

from src.generic_feature_engineering import (
    detect_seasonal_period
)


def train_generic_random_forest(
    featured_data,
    date_column,
    target_column,
    n_estimators=200,
    random_state=42
):
    """
    Train a Random Forest model using generic time-series features.
    """

    if date_column not in featured_data.columns:
        raise ValueError(f"Missing date column: {date_column}")

    if target_column not in featured_data.columns:
        raise ValueError(f"Missing target column: {target_column}")

    feature_columns = [
        column for column in featured_data.columns
        if column not in [date_column, target_column]
    ]

    if not feature_columns:
        raise ValueError("No features available for training.")

    X = featured_data[feature_columns]
    y = featured_data[target_column]

    if X.isna().any().any() or y.isna().any():
        raise ValueError("Training data contains missing values.")

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1
    )

    model.fit(X, y)

    return model, feature_columns


def forecast_generic_random_forest(
    history,
    model,
    feature_columns,
    date_column,
    target_column,
    horizon=28,
    lags=None,
    rolling_windows=None,
    seasonal_period=None
):
    """
    Generate recursive forecasts for daily, weekly, or monthly data.
    """

    if horizon < 1:
        raise ValueError("Forecast horizon must be positive.")

    if lags is None:
        lags = [1, 2, 3]

    if rolling_windows is None:
        rolling_windows = [3, 7]

    history = history[[date_column, target_column]].copy()

    history[date_column] = pd.to_datetime(history[date_column])
    history[target_column] = pd.to_numeric(
        history[target_column],
        errors="raise"
    )

    history = history.sort_values(
        date_column
    ).reset_index(drop=True)

    if history[target_column].isna().any():
        raise ValueError("History contains missing target values.")

    if history[date_column].duplicated().any():
        raise ValueError("History contains duplicate dates.")

    frequency = (
        pd.infer_freq(history[date_column])
        if len(history) >= 3 else None
    )

    if frequency is None:
        raise ValueError(
            "Could not infer date frequency from history."
        )

    if seasonal_period is None:
        seasonal_period = detect_seasonal_period(frequency)

    if seasonal_period is not None:
        lags = sorted(set(lags + [seasonal_period]))

    max_required_history = max(
        max(lags),
        max(rolling_windows)
    )

    if len(history) < max_required_history:
        raise ValueError(
            "Not enough historical observations for the selected features."
        )

    future_dates = pd.date_range(
        start=history[date_column].iloc[-1],
        periods=horizon + 1,
        freq=frequency
    )[1:]

    predictions = []

    for future_date in future_dates:

        features = {}

        features["trend"] = len(history)
        features["year"] = future_date.year
        features["month"] = future_date.month
        features["quarter"] = future_date.quarter
        features["day_of_week"] = future_date.dayofweek

import numpy as np

features["month_sin"] = np.sin(
    2 * np.pi * future_date.month / 12
)

features["month_cos"] = np.cos(
    2 * np.pi * future_date.month / 12
)

        if frequency.upper().startswith("D"):
            features["day_of_year"] = future_date.dayofyear
 features["day_of_year_sin"] = np.sin(
        2 * np.pi * future_date.dayofyear / 365.25
    )

    features["day_of_year_cos"] = np.cos(
        2 * np.pi * future_date.dayofyear / 365.25
    )

        values = history[target_column]

        for lag in lags:
            features[f"lag_{lag}"] = values.iloc[-lag]

        for window in rolling_windows:
            previous_values = values.iloc[-window:]

            features[f"rolling_mean_{window}"] = (
                previous_values.mean()
            )

            features[f"rolling_std_{window}"] = (
                previous_values.std()
            )

        feature_row = pd.DataFrame(
            [features],
            columns=feature_columns
        )

        if feature_row.isna().any().any():
            raise ValueError(
                "Generated future features do not match training features."
            )

        prediction = float(model.predict(feature_row)[0])

        predictions.append({
            date_column: future_date,
            "prediction": prediction
        })

        new_row = pd.DataFrame({
            date_column: [future_date],
            target_column: [prediction]
        })

        history = pd.concat(
            [history, new_row],
            ignore_index=True
        )

    return pd.DataFrame(predictions)
