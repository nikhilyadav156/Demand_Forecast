
from pathlib import Path

import numpy as np
import pandas as pd


def load_csv(file_path):
    """
    Load a CSV file without assuming any specific column names.

    Parameters
    ----------
    file_path : str or Path
        Path to the CSV file.

    Returns
    -------
    pandas.DataFrame
        Loaded dataset.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if path.suffix.lower() != ".csv":
        raise ValueError("Only CSV files are currently supported.")

    try:
        data = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        raise ValueError("The CSV file is empty.")
    except Exception as error:
        raise ValueError(f"Could not read CSV file: {error}")

    if data.empty:
        raise ValueError("The CSV file contains no observations.")

    if len(data.columns) < 2:
        raise ValueError(
            "The dataset must contain at least two columns."
        )

    return data


def validate_time_series(
    data,
    date_column,
    target_column,
    min_observations=30
):
    """
    Validate and prepare a time-series dataset.

    Does not automatically fill missing values or missing dates.

    Returns
    -------
    tuple
        (validated_dataframe, validation_report)
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Dataset is empty.")

    if date_column not in data.columns:
        raise ValueError(
            f"Date column '{date_column}' was not found."
        )

    if target_column not in data.columns:
        raise ValueError(
            f"Target column '{target_column}' was not found."
        )

    if date_column == target_column:
        raise ValueError(
            "Date and target columns must be different."
        )

    result = data.copy()
    errors = []
    warnings = []

    # Convert dates.
    result[date_column] = pd.to_datetime(
        result[date_column],
        errors="coerce"
    )

    invalid_dates = int(result[date_column].isna().sum())

    if invalid_dates > 0:
        errors.append(
            f"{invalid_dates} rows contain invalid or missing dates."
        )

    # Convert target values to numeric.
    original_target = result[target_column]

    result[target_column] = pd.to_numeric(
        result[target_column],
        errors="coerce"
    )

    invalid_targets = int(result[target_column].isna().sum())

    if invalid_targets > 0:
        errors.append(
            f"{invalid_targets} rows contain missing or non-numeric "
            "target values."
        )

    # Check for infinite target values.
    valid_targets = result[target_column].dropna()

    infinite_values = int(
        np.isinf(valid_targets.to_numpy()).sum()
    )

    if infinite_values > 0:
        errors.append(
            f"{infinite_values} target values are infinite."
        )

    # Stop if essential data is invalid.
    if errors:
        report = {
            "valid": False,
            "errors": errors,
            "warnings": warnings
        }
        return result, report

    # Sort chronologically.
    result = result.sort_values(
        by=date_column
    ).reset_index(drop=True)

    # Check duplicate timestamps.
    duplicate_dates = int(
        result[date_column].duplicated().sum()
    )

    if duplicate_dates > 0:
        errors.append(
            f"{duplicate_dates} duplicate dates were found."
        )

    # Check minimum observation count.
    observations = len(result)

    if observations < min_observations:
        errors.append(
            f"Only {observations} observations found. "
            f"At least {min_observations} are required."
        )

    # Infer frequency where possible.
    inferred_frequency = None

    if observations >= 3 and duplicate_dates == 0:
        inferred_frequency = pd.infer_freq(
            result[date_column]
        )

    if inferred_frequency is None:
        warnings.append(
            "Could not infer a regular time frequency. "
            "The dataset may contain irregular date intervals."
        )

    report = {
        "valid": len(errors) == 0,
        "observations": observations,
        "date_column": date_column,
        "target_column": target_column,
        "start_date": str(result[date_column].min()),
        "end_date": str(result[date_column].max()),
        "inferred_frequency": inferred_frequency,
        "duplicate_dates": duplicate_dates,
        "errors": errors,
        "warnings": warnings
    }

    return result, report
