
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import adfuller
from pathlib import Path


# -----------------------------------------
# STEP 1: LOAD DATA
# -----------------------------------------

print("\nSTEP 1: LOADING DATA")

data = pd.read_csv(
    "data/processed/preprocessed_data.csv",
    index_col="date",
    parse_dates=True
)

target_column = "2m_temperature_mean"

series = data[target_column]

print("Total observations:", len(series))


# -----------------------------------------
# STEP 2: VISUALIZE TIME SERIES
# -----------------------------------------

print("\nSTEP 2: VISUALIZING TIME SERIES")

output_dir = Path("artifacts/results/arima")
output_dir.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(14, 6))

plt.plot(series.index, series.values)

plt.title("Daily Mean Temperature Time Series")
plt.xlabel("Date")
plt.ylabel("Temperature (Kelvin)")
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_dir / "01_original_time_series.png",
    dpi=300
)

plt.close()


# -----------------------------------------
# STEP 3: PERFORM ADF TEST
# -----------------------------------------

print("\nSTEP 3: AUGMENTED DICKEY-FULLER TEST")

result = adfuller(series.dropna())

adf_statistic = result[0]
p_value = result[1]
critical_values = result[4]

print("\nADF Statistic:", adf_statistic)
print("P-value:", p_value)

print("\nCritical Values:")

for key, value in critical_values.items():
    print(f"{key}: {value}")


# -----------------------------------------
# STEP 4: INTERPRET RESULTS
# -----------------------------------------

print("\nSTEP 4: STATIONARITY RESULT")

if p_value < 0.05:
    print("The time series is STATIONARY.")
    print("We reject the null hypothesis.")
else:
    print("The time series is NON-STATIONARY.")
    print("We cannot reject the null hypothesis.")

print("\nSTATIONARITY TEST COMPLETED!")
