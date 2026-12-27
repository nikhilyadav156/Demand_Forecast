
from src.generic_data_loader import load_and_validate_csv
from src.generic_feature_engineering import create_generic_features

# Load and validate dataset
data, validation_report = load_and_validate_csv(
    file_path="data/raw/Chhattisgarh_electricity demand.csv",
    date_column="date",
    target_column="2m_temperature_mean"
)

print("DATA LOADED SUCCESSFULLY")
print("Observations:", len(data))

# Generate frequency-aware features
featured_data, feature_report = create_generic_features(
    data=data,
    date_column="date",
    target_column="2m_temperature_mean"
)

print("\nFEATURE ENGINEERING REPORT")
print("=" * 45)

for key, value in feature_report.items():
    print(f"{key}: {value}")

print("\nFIRST 5 ROWS")
print(featured_data.head())

print("\nFINAL DATASET SHAPE:", featured_data.shape)

# Check for missing values
print(
    "\nMISSING VALUES:",
    featured_data.isna().sum().sum()
)
