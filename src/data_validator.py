
import pandas as pd


def validate_and_prepare_data(
    df,
    date_column,
    target_column,
    frequency="D",
    duplicate_method="mean"
):

    report = {}

    if date_column not in df.columns:
        raise ValueError("Date column does not exist.")

    if target_column not in df.columns:
        raise ValueError("Target column does not exist.")

    if date_column == target_column:
        raise ValueError("Date and target must be different.")

    report["original_rows"] = len(df)

    data = df[[date_column, target_column]].copy()

    data[date_column] = pd.to_datetime(
        data[date_column], errors="coerce"
    )

    data[target_column] = pd.to_numeric(
        data[target_column], errors="coerce"
    )

    invalid_rows = int(data.isna().any(axis=1).sum())

    data = data.dropna(
        subset=[date_column, target_column]
    )

    report["invalid_rows_removed"] = invalid_rows

    if data.empty:
        raise ValueError("No valid observations found.")

    data = data.sort_values(date_column)

    duplicate_count = int(
        data.duplicated(subset=[date_column]).sum()
    )

    report["duplicate_rows"] = duplicate_count

    allowed_methods = ["mean", "sum", "median", "first"]

    if duplicate_method not in allowed_methods:
        raise ValueError("Invalid duplicate aggregation method.")

    data = data.groupby(
        date_column, as_index=False
    )[target_column].agg(duplicate_method)

    data = data.set_index(date_column)

    if frequency == "D":
        data = data.resample("D").asfreq()
    else:
        raise ValueError("Currently only daily frequency is supported.")

    missing_count = int(data[target_column].isna().sum())

    report["missing_dates_or_values"] = missing_count
    report["start_date"] = str(data.index.min())
    report["end_date"] = str(data.index.max())
    report["final_rows"] = len(data)

    report["missing_percentage"] = round(
        missing_count / len(data) * 100, 2
    ) if len(data) else 0

    if len(data) < 60:
        raise ValueError(
            "At least 60 daily observations are required."
        )

    if data[target_column].nunique(dropna=True) <= 1:
        raise ValueError("Target column has no variation.")

    return data, report
