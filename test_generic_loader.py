
from src.generic_data_loader import load_and_validate_csv

file_path = "data/raw/Chhattisgarh_electricity demand.csv"

data, report = load_and_validate_csv(
    file_path=file_path,
    date_column="date",
    target_column="2m_temperature_mean"
)

print("\nDATASET VALIDATION REPORT")
print("-" * 40)

for key, value in report.items():
    print(f"{key}: {value}")

print("\nFIRST 5 ROWS")
print(data.head())
