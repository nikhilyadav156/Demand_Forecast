
import pandas as pd
import numpy as np

data = pd.read_csv(
    "artifacts/results/generic_forecast_comparison.csv"
)

data["error"] = (
    data["2m_temperature_mean"] - data["prediction"]
)

data["absolute_error"] = data["error"].abs()

data["forecast_day"] = range(1, len(data) + 1)

print("\nFORECAST ERROR BY DAY")
print("=" * 55)

print(
    data[
        ["forecast_day", "2m_temperature_mean",
         "prediction", "error", "absolute_error"]
    ].to_string(index=False)
)

print("\nERROR SUMMARY")
print("=" * 55)

print("Mean error:", round(data["error"].mean(), 4))
print("Maximum absolute error:", round(data["absolute_error"].max(), 4))
print("First 7 days MAE:", round(data.head(7)["absolute_error"].mean(), 4))
print("Last 7 days MAE:", round(data.tail(7)["absolute_error"].mean(), 4))

print("\nALL INSPECTION COMPLETED!")
