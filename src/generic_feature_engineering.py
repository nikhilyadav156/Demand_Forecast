
import pandas as pd
import numpy as np

def detect_seasonal_period(frequency):
    """
    Return a default seasonal period based on data frequency.
    The user can override this when domain knowledge differs.
    """

    if frequency is None:
        return None

    freq = str(frequency).upper()

    if freq.startswith(("D", "B")):
        return 7

    if freq.startswith("W"):
        return 52

    if freq.startswith(("MS", "ME", "M")):
        return 12

    if freq.startswith(("QS", "QE", "Q")):
        return 4

    if freq.startswith(("H",)):
        return 24

    return None


def create_generic_features(
    data,
    date_column,
    target_column,
    lags=None,
    rolling_windows=None,
    seasonal_period=None
):
    """
    Create time-series features for different frequencies.

    Rolling statistics use shift(1) to prevent data leakage.

    Returns:
        featured_data: DataFrame containing generated features.
        report: Feature engineering information.
    """

    if date_column not in data.columns:
        raise ValueError(f"Missing date column: {date_column}")

    if target_column not in data.columns:
        raise ValueError(f"Missing target column: {target_column}")

    if lags is None:
        lags = [1, 2, 3]

    if rolling_windows is None:
        rolling_windows = [3, 7]

    if not lags or any(lag < 1 for lag in lags):
        raise ValueError("Lags must contain positive integers.")

    if not rolling_windows or any(
        window < 1 for window in rolling_windows
    ):
        raise ValueError(
            "Rolling windows must contain positive integers."
        )

    result = data[[date_column, target_column]].copy()

    result[date_column] = pd.to_datetime(
        result[date_column],
        errors="raise"
    )

    result[target_column] = pd.to_numeric(
        result[target_column],
        errors="raise"
    )

    result = result.sort_values(
        date_column
    ).reset_index(drop=True)

    if result[date_column].duplicated().any():
        raise ValueError("Duplicate dates found.")

    frequency = (
        pd.infer_freq(result[date_column])
        if len(result) >= 3 else None
    )

    if seasonal_period is None:
        seasonal_period = detect_seasonal_period(frequency)

    if seasonal_period is not None:
        if seasonal_period < 2:
            raise ValueError("Seasonal period must be at least 2.")

        lags = sorted(set(lags + [seasonal_period]))

    dates = result[date_column]

    result["trend"] = range(len(result))

    result["year"] = dates.dt.year
    result["month"] = dates.dt.month
    result["quarter"] = dates.dt.quarter
    result["day_of_week"] = dates.dt.dayofweek

    result["month_sin"] = np.sin(
        2 * np.pi * dates.dt.month / 12
    )
    result["month_cos"] = np.cos(
        2 * np.pi * dates.dt.month / 12
    )

    if frequency is not None and frequency.upper().startswith("D"):
        result["day_of_year"] = dates.dt.dayofyear
        result["day_of_year_sin"] = np.sin(
            2 * np.pi * dates.dt.dayofyear / 365.25
        )
        result["day_of_year_cos"] = np.cos(
            2 * np.pi * dates.dt.dayofyear / 365.25
        )

    for lag in lags:
        result[f"lag_{lag}"] = result[target_column].shift(lag)

    for window in rolling_windows:
        shifted_target = result[target_column].shift(1)

        result[f"rolling_mean_{window}"] = (
            shifted_target.rolling(window).mean()
        )

        result[f"rolling_std_{window}"] = (
            shifted_target.rolling(window).std()
        )

    result = result.dropna().reset_index(drop=True)

    report = {
        "frequency": frequency,
        "seasonal_period": seasonal_period,
        "lags_used": lags,
        "rolling_windows": rolling_windows,
        "original_observations": len(data),
        "observations_after_feature_generation": len(result),
        "generated_features": [
            column for column in result.columns
            if column not in [date_column, target_column]
        ],
        "total_features": len(result.columns) - 2
    }

    return result, report
