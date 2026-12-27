
import pandas as pd
from pathlib import Path


def load_and_validate_csv(
    file_path,
    date_column,
    target_column,
    min_observations=400,
    missing_target_policy="drop"
):
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    data = pd.read_csv(file_path)

    if data.empty:
        raise ValueError("The uploaded CSV file is empty.")

    for column in [date_column, target_column]:
        if column not in data.columns:
            raise ValueError(f"Column '{column}' does not exist.")

    original_rows = len(data)
    original_columns = len(data.columns)

    data[date_column] = pd.to_datetime(
        data[date_column], errors="coerce"
    )

    invalid_dates = int(data[date_column].isna().sum())

    if invalid_dates:
        raise ValueError(
            f"Found {invalid_dates} invalid or missing dates."
        )

    data[target_column] = pd.to_numeric(
        data[target_column], errors="coerce"
    )

    missing_targets = int(data[target_column].isna().sum())

    if missing_targets:
        if missing_target_policy == "drop":
            data = data.dropna(subset=[target_column]).copy()
        elif missing_target_policy == "error":
            raise ValueError(
                f"Found {missing_targets} missing target values."
            )
        else:
            raise ValueError(
                "Choose missing_target_policy='drop' or 'error'."
            )

    data = data[[date_column, target_column]].copy()

    data = data.sort_values(
        date_column
    ).reset_index(drop=True)

    duplicate_dates = int(data[date_column].duplicated().sum())

    if duplicate_dates:
        raise ValueError(
            f"Found {duplicate_dates} duplicate dates."
        )

    if len(data) < min_observations:
        raise ValueError(
            f"Insufficient observations: {len(data)}."
        )

    frequency = (
        pd.infer_freq(data[date_column])
        if len(data) >= 3 else None
    )

    report = {
        "file_name": file_path.name,
        "original_observations": original_rows,
        "observations_after_validation": len(data),
        "original_columns": original_columns,
        "selected_columns": 2,
        "date_column": date_column,
        "target_column": target_column,
        "start_date": str(data[date_column].min()),
        "end_date": str(data[date_column].max()),
        "frequency": frequency,
        "missing_target_values_removed": missing_targets,
        "duplicate_dates": duplicate_dates,
        "missing_values_remaining": int(data.isna().sum().sum())
    }

    return data, report
