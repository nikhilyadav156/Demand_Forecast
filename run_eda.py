
import pandas as pd

from src.data_loader import load_csv

from src.visualization import (
    create_output_directory,
    plot_time_series,
    plot_rolling_statistics,
    plot_distribution,
    plot_monthly_seasonality,
    plot_autocorrelation,
    plot_feature_correlation
)


# STEP 1: Load processed dataset

print("\nSTEP 1: LOADING PROCESSED DATA")

file_path = "data/processed/preprocessed_data.csv"

data = pd.read_csv(
    file_path,
    index_col="date",
    parse_dates=True
)

target_column = "2m_temperature_mean"

print("Dataset shape:", data.shape)
print(data.head())


# STEP 2: Convert Kelvin to Celsius for analysis

print("\nSTEP 2: PREPARING TEMPERATURE DATA")

eda_data = data.copy()

eda_data[target_column] = (
    eda_data[target_column] - 273.15
)

print("Temperature converted from Kelvin to Celsius.")


# STEP 3: Display descriptive statistics

print("\nSTEP 3: DESCRIPTIVE STATISTICS")

print(
    eda_data[target_column].describe()
)


# STEP 4: Create output directory

output_dir = "artifacts/results/eda"

create_output_directory(output_dir)


# STEP 5: Generate time-series visualizations

print("\nSTEP 4: GENERATING EDA CHARTS")

plot_time_series(
    eda_data,
    target_column,
    output_dir
)

plot_rolling_statistics(
    eda_data,
    target_column,
    output_dir
)

plot_distribution(
    eda_data,
    target_column,
    output_dir
)

plot_monthly_seasonality(
    eda_data,
    target_column,
    output_dir
)

plot_autocorrelation(
    eda_data,
    target_column,
    output_dir
)


# STEP 6: Feature correlation analysis

print("\nSTEP 5: FEATURE CORRELATION")

raw_data = load_csv(
    "data/raw/Chhattisgarh_electricity demand.csv"
)

feature_columns = [
    "2m_temperature_mean",
    "2m_dewpoint_temperature_mean",
    "surface_solar_radiation_downwards_mean",
    "total_cloud_cover_mean",
    "10m_u_component_of_wind_mean",
    "10m_v_component_of_wind_mean",
    "utci_mean"
]

plot_feature_correlation(
    raw_data,
    feature_columns,
    output_dir
)


# STEP 7: Completion

print("\nEDA COMPLETED SUCCESSFULLY!")
print("All charts saved inside:", output_dir)
