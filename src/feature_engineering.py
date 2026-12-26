
import numpy as np
import pandas as pd


def create_time_features(
    data,
    target_column,
    lags=None,
    rolling_windows=None
):
    """
    Create time-based, lag and rolling statistical features
    for daily time-series forecasting.

    Returns a DataFrame containing features and the target.
    """

    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("Data must have a DatetimeIndex.")

    if target_column not in data.columns:
        raise ValueError("Target column does not exist.")

    if data.empty:
        raise ValueError("Dataset is empty.")

    if data.index.has_duplicates:
        raise ValueError("Duplicate dates found.")

    if not data.index.is_monotonic_increasing:
        raise ValueError("Dates must be sorted chronologically.")

    if lags is None:
        lags = [1, 7, 14, 28, 365]

    if rolling_windows is None:
        rolling_windows = [7, 30, 365]

    if any(not isinstance(x, int) or x <= 0 for x in lags):
        raise ValueError("Lags must be positive integers.")

    if any(
        not isinstance(x, int) or x <= 0
        for x in rolling_windows
    ):
        raise ValueError("Rolling windows must be positive integers.")

    features = pd.DataFrame(index=data.index)

    # 1. Calendar features
    features["day_of_week"] = data.index.dayofweek
    features["day_of_month"] = data.index.day
    features["month"] = data.index.month
    features["quarter"] = data.index.quarter
    features["day_of_year"] = data.index.dayofyear
    features["year"] = data.index.year

    # Cyclical encoding for yearly seasonality
    features["day_of_year_sin"] = np.sin(
        2 * np.pi * features["day_of_year"] / 365.25
    )

    features["day_of_year_cos"] = np.cos(
        2 * np.pi * features["day_of_year"] / 365.25
    )

    # 2. Lag features
    for lag in lags:
        features[f"lag_{lag}"] = (
            data[target_column].shift(lag)
        )

    # 3. Rolling statistical features
    previous_values = data[target_column].shift(1)

    for window in rolling_windows:
        features[f"rolling_mean_{window}"] = (
            previous_values.rolling(window).mean()
        )

        features[f"rolling_std_{window}"] = (
            previous_values.rolling(window).std()
        )

    # 4. Add the target column
    features[target_column] = data[target_column]

    # Remove rows that do not have enough historical data
    features = features.dropna()

    if features.empty:
        raise ValueError(
            "Not enough historical observations to create features."
        )

    return features


def create_future_features(history, date):
    """
    Create features for one future date using only
    observations available before that date.
    """

    date = pd.Timestamp(date)

    if date in history.index:
        raise ValueError("Future date already exists in history.")

    if not history.index.is_monotonic_increasing:
        raise ValueError("History must be chronologically sorted.")

    values = history.dropna()

    if len(values) < 365:
        raise ValueError("At least 365 historical values are required.")

    features = {
        "day_of_week": date.dayofweek,
        "day_of_month": date.day,
        "month": date.month,
        "quarter": date.quarter,
        "day_of_year": date.dayofyear,
        "year": date.year,
        "day_of_year_sin": __import__("numpy").sin(
            2 * __import__("numpy").pi * date.dayofyear / 365.25
        ),
        "day_of_year_cos": __import__("numpy").cos(
            2 * __import__("numpy").pi * date.dayofyear / 365.25
        )
    }

    for lag in [1, 7, 14, 28, 365]:
        features[f"lag_{lag}"] = values.iloc[-lag]

    for window in [7, 30, 365]:
        recent = values.iloc[-window:]

        features[f"rolling_mean_{window}"] = recent.mean()
        features[f"rolling_std_{window}"] = recent.std()

    return pd.DataFrame([features], index=[date])
