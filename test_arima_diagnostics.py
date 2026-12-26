
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf


# -----------------------------------------
# STEP 1: LOAD AND SPLIT DATA
# -----------------------------------------

print("\nSTEP 1: LOADING DATA")

data = pd.read_csv(
    "data/processed/preprocessed_data.csv",
    index_col="date",
    parse_dates=True
)

series = data["2m_temperature_mean"]

horizon = 28
train = series.iloc[:-horizon]
test = series.iloc[-horizon:]

print("Training observations:", len(train))
print("Testing observations:", len(test))


# -----------------------------------------
# STEP 2: TRAIN ARIMA
# -----------------------------------------

print("\nSTEP 2: TRAINING ARIMA(2, 0, 2)")

model = ARIMA(
    train,
    order=(2, 0, 2)
)

fitted_model = model.fit()

print("Model training completed.")


# -----------------------------------------
# STEP 3: EXTRACT RESIDUALS
# -----------------------------------------

print("\nSTEP 3: EXTRACTING RESIDUALS")

residuals = pd.Series(
    fitted_model.resid,
    index=train.index
).dropna()

print("Residual observations:", len(residuals))
print("Residual mean:", round(residuals.mean(), 6))
print("Residual standard deviation:", round(residuals.std(), 6))


# -----------------------------------------
# STEP 4: LJUNG-BOX TEST
# -----------------------------------------

print("\nSTEP 4: LJUNG-BOX TEST")

ljung_box_results = acorr_ljungbox(
    residuals,
    lags=[10, 20],
    model_df=4,
    return_df=True
)

print("\nLjung-Box Test Results:")
print(ljung_box_results)

for lag, row in ljung_box_results.iterrows():

    if row["lb_pvalue"] > 0.05:
        print(
            f"Lag {lag}: No significant residual "
            "autocorrelation detected."
        )
    else:
        print(
            f"Lag {lag}: Significant residual "
            "autocorrelation detected."
        )


# -----------------------------------------
# STEP 5: CREATE OUTPUT DIRECTORY
# -----------------------------------------

output_dir = Path("artifacts/results/arima")
output_dir.mkdir(parents=True, exist_ok=True)


# -----------------------------------------
# PLOT 1: RESIDUALS OVER TIME
# -----------------------------------------

print("\nSTEP 5: CREATING RESIDUAL PLOT")

fig, ax = plt.subplots(figsize=(14, 5))

ax.plot(residuals.index, residuals.values)
ax.axhline(y=0, linestyle="--")

ax.set_title("ARIMA Residuals Over Time")
ax.set_xlabel("Date")
ax.set_ylabel("Residual (Kelvin)")
ax.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    output_dir / "04_arima_residuals.png",
    dpi=300
)

plt.close(fig)


# -----------------------------------------
# PLOT 2: RESIDUAL DISTRIBUTION
# -----------------------------------------

print("CREATING RESIDUAL DISTRIBUTION PLOT")

fig, ax = plt.subplots(figsize=(10, 5))

ax.hist(
    residuals,
    bins=40,
    edgecolor="black"
)

ax.set_title("ARIMA Residual Distribution")
ax.set_xlabel("Residual (Kelvin)")
ax.set_ylabel("Frequency")
ax.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    output_dir / "05_residual_distribution.png",
    dpi=300
)

plt.close(fig)


# -----------------------------------------
# PLOT 3: RESIDUAL ACF
# -----------------------------------------

print("CREATING RESIDUAL ACF PLOT")

fig, ax = plt.subplots(figsize=(12, 5))

plot_acf(
    residuals,
    lags=40,
    ax=ax
)

ax.set_title("ARIMA Residual Autocorrelation")

plt.tight_layout()

plt.savefig(
    output_dir / "06_residual_acf.png",
    dpi=300
)

plt.close(fig)


# -----------------------------------------
# PLOT 4: ACTUAL VS FORECAST
# -----------------------------------------

print("CREATING ACTUAL VS FORECAST PLOT")

predictions = fitted_model.forecast(steps=horizon)

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(
    test.index,
    test.values - 273.15,
    label="Actual Temperature",
    marker="o"
)

ax.plot(
    test.index,
    predictions.values - 273.15,
    label="ARIMA Forecast",
    marker="o"
)

ax.set_title("ARIMA: Actual vs Predicted Temperature")
ax.set_xlabel("Date")
ax.set_ylabel("Temperature (°C)")
ax.legend()
ax.grid(True, alpha=0.3)

plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    output_dir / "07_arima_actual_vs_predicted.png",
    dpi=300
)

plt.close(fig)


# -----------------------------------------
# STEP 6: SAVE TEST RESULTS
# -----------------------------------------

ljung_box_results.to_csv(
    output_dir / "arima_ljung_box_results.csv"
)

print("\nALL ARIMA DIAGNOSTICS COMPLETED!")

print("\nSaved diagnostic files:")

for file in output_dir.iterdir():
    if file.is_file():
        print(file)
