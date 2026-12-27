
import pandas as pd

from src.generic_feature_engineering import create_generic_features
from src.generic_forecasting import (
    train_generic_random_forest,
    forecast_generic_random_forest
)

# STEP 1: Create synthetic monthly dataset
monthly_data = pd.DataFrame({
    "date": pd.date_range(
        start="2018-01-01",
        periods=72,
        freq="MS"
    ),
    "sales": [
        100 + i * 2 + (i % 12) * 5
        for i in range(72)
    ]
})

# STEP 2: Split data chronologically
train_data = monthly_data.iloc[:-6].copy()

print("Training observations:", len(train_data))
print("Forecast horizon: 6 months")

# STEP 3: Generate features
featured_data, report = create_generic_features(
    data=train_data,
    date_column="date",
    target_column="sales"
)

print("\nGenerated features:", report["total_features"])
print("Feature dataset shape:", featured_data.shape)

# STEP 4: Train Random Forest
model, feature_columns = train_generic_random_forest(
    featured_data=featured_data,
    date_column="date",
    target_column="sales"
)

print("\nRandom Forest training completed!")
print("Features used:", len(feature_columns))

# STEP 5: Generate future forecast
forecast = forecast_generic_random_forest(
    history=train_data,
    model=model,
    feature_columns=feature_columns,
    date_column="date",
    target_column="sales",
    horizon=6
)

print("\nNEXT 6 MONTHS FORECAST")
print("=" * 40)
print(forecast.to_string(index=False))

# STEP 6: Verify results
assert len(forecast) == 6
assert forecast["prediction"].notna().all()

print("\nForecast observations:", len(forecast))
print("Missing predictions:", forecast["prediction"].isna().sum())

print("\nALL MONTHLY FORECASTING TESTS PASSED!")
