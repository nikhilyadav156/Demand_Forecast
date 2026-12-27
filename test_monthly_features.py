
import pandas as pd

from src.generic_feature_engineering import (
    create_generic_features
)

# Create 60 months of synthetic data
monthly_data = pd.DataFrame({
    "date": pd.date_range(
        start="2020-01-01",
        periods=60,
        freq="MS"
    ),
    "sales": [
        100 + i * 2 + (i % 12) * 5
        for i in range(60)
    ]
})

print("SYNTHETIC MONTHLY DATA")
print(monthly_data.head())

# Generate monthly features
featured_data, report = create_generic_features(
    data=monthly_data,
    date_column="date",
    target_column="sales"
)

print("\nMONTHLY FEATURE ENGINEERING REPORT")
print("=" * 45)

for key, value in report.items():
    print(f"{key}: {value}")

print("\nFINAL DATASET SHAPE:", featured_data.shape)

print("\nFIRST 5 FEATURED ROWS")
print(featured_data.head())

# Automated checks
assert report["frequency"] == "MS"
assert report["seasonal_period"] == 12
assert 12 in report["lags_used"]
assert featured_data.isna().sum().sum() == 0
assert len(featured_data) == 48

print("\nALL MONTHLY TESTS PASSED!")
