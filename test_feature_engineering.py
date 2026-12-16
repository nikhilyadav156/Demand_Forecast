
import pandas as pd

from src.feature_engineering import create_time_features


# Load preprocessed dataset
data = pd.read_csv(
    "data/processed/preprocessed_data.csv",
    index_col="date",
    parse_dates=True
)

target_column = "2m_temperature_mean"

print("\nSTEP 1: LOADING DATA")
print("Original shape:", data.shape)

# Generate features
print("\nSTEP 2: CREATING FEATURES")

feature_data = create_time_features(
    data=data,
    target_column=target_column
)

print("\nSTEP 3: FEATURE ENGINEERING RESULTS")

print("New dataset shape:", feature_data.shape)

print("\nGenerated columns:")
for column in feature_data.columns:
    print(column)

print("\nSample data:")
print(feature_data.head())

print("\nMissing values:")
print(feature_data.isna().sum())

print("\nFEATURE ENGINEERING COMPLETED!")
