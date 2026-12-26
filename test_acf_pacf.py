
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from statsmodels.graphics.tsaplots import (
    plot_acf,
    plot_pacf
)

from pathlib import Path


# STEP 1: LOAD DATA

print("\nSTEP 1: LOADING DATA")

data = pd.read_csv(
    "data/processed/preprocessed_data.csv",
    index_col="date",
    parse_dates=True
)

series = data["2m_temperature_mean"]

print("Total observations:", len(series))


# STEP 2: CREATE OUTPUT DIRECTORY

output_dir = Path("artifacts/results/arima")
output_dir.mkdir(parents=True, exist_ok=True)


# STEP 3: ACF PLOT

print("\nSTEP 2: GENERATING ACF PLOT")

fig, ax = plt.subplots(figsize=(12, 5))

plot_acf(
    series,
    lags=40,
    ax=ax
)

ax.set_title("Autocorrelation Function (ACF)")
plt.tight_layout()

plt.savefig(
    output_dir / "02_acf_plot.png",
    dpi=300
)

plt.close(fig)


# STEP 4: PACF PLOT

print("\nSTEP 3: GENERATING PACF PLOT")

fig, ax = plt.subplots(figsize=(12, 5))

plot_pacf(
    series,
    lags=40,
    method="ywm",
    ax=ax
)

ax.set_title("Partial Autocorrelation Function (PACF)")
plt.tight_layout()

plt.savefig(
    output_dir / "03_pacf_plot.png",
    dpi=300
)

plt.close(fig)


print("\nACF AND PACF PLOTS GENERATED SUCCESSFULLY!")
print("Saved inside:", output_dir)
