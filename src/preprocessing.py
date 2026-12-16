
import numpy as np
import pandas as pd


def preprocess_data(
    data,
    target_column,
    missing_method="time"
):
    """
    Preprocess a validated time-series dataset.

    Handles:
    1. Invalid and infinite numerical values.
    2. Missing-value treatment.
    3. Basic data consistency checks.

    Returns:
        processed_data: Preprocessed DataFrame
        report: Preprocessing summary
    """

    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("Dataset must have a DatetimeIndex.")

    if target_column not in data.columns:
        raise ValueError("Target column does not exist.")

    if data.empty:
        raise ValueError("Dataset is empty.")

    if not data.index.is_monotonic_increasing:
        raise ValueError("Dates must be sorted chronologically.")

    if data.index.has_duplicates:
        raise ValueError("Duplicate dates found in dataset.")

    allowed_methods = ["time", "ffill", "bfill", "drop"]

    if missing_method not in allowed_methods:
        raise ValueError("Invalid missing-value treatment method.")

    processed_data = data.copy()

    original_rows = len(processed_data)

    # Convert target values to numeric
    processed_data[target_column] = pd.to_numeric(
        processed_data[target_column],
        errors="coerce"
    )

    # Replace infinite values with missing values
    infinite_count = int(
        np.isinf(processed_data[target_column]).sum()
    )

    processed_data[target_column] = (
        processed_data[target_column].replace(
            [np.inf, -np.inf], np.nan
        )
    )

    missing_before = int(
        processed_data[target_column].isna().sum()
    )

    if processed_data[target_column].notna().sum() == 0:
        raise ValueError("Target column contains no valid values.")

    # Handle missing values
    if missing_method == "time":
        processed_data[target_column] = (
            processed_data[target_column].interpolate(
                method="time",
                limit_direction="both"
            )
        )

    elif missing_method == "ffill":
        processed_data[target_column] = (
            processed_data[target_column].ffill().bfill()
        )

    elif missing_method == "bfill":
        processed_data[target_column] = (
            processed_data[target_column].bfill().ffill()
        )

    elif missing_method == "drop":
        processed_data = processed_data.dropna(
            subset=[target_column]
        )

    missing_after = int(
        processed_data[target_column].isna().sum()
    )

    if missing_after > 0:
        raise ValueError(
            "Missing values remain after preprocessing."
        )

    if processed_data.empty:
        raise ValueError("No observations remain after preprocessing.")

    report = {
        "original_rows": original_rows,
        "infinite_values_replaced": infinite_count,
        "missing_values_before": missing_before,
        "missing_values_after": missing_after,
        "missing_values_filled": missing_before - missing_after,
        "rows_removed": original_rows - len(processed_data),
        "missing_method": missing_method,
        "final_rows": len(processed_data),
        "start_date": str(processed_data.index.min()),
        "end_date": str(processed_data.index.max())
    }

    return processed_data, report
