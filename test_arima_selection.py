
import pandas as pd
import warnings
from pathlib import Path

from statsmodels.tsa.arima.model import ARIMA


# -----------------------------------------
# STEP 1: LOAD DATA
# -----------------------------------------

print("\nSTEP 1: LOADING DATA")

data = pd.read_csv(
    "data/processed/preprocessed_data.csv",
    index_col="date",
    parse_dates=True
)

series = data["2m_temperature_mean"]

print("Total observations:", len(series))


# -----------------------------------------
# STEP 2: TRAIN-TEST SPLIT
# -----------------------------------------

print("\nSTEP 2: SPLITTING DATA")

horizon = 28

train = series.iloc[:-horizon]
test = series.iloc[-horizon:]

print("Training observations:", len(train))
print("Testing observations:", len(test))


# -----------------------------------------
# STEP 3: DEFINE CANDIDATE MODELS
# -----------------------------------------

candidate_orders = [
    (1, 0, 0),
    (2, 0, 0),
    (3, 0, 0),
    (1, 0, 1),
    (2, 0, 1),
    (2, 0, 2)
]

results = []


# -----------------------------------------
# STEP 4: FIT AND COMPARE MODELS
# -----------------------------------------

print("\nSTEP 3: TRAINING CANDIDATE ARIMA MODELS")

for order in candidate_orders:

    print(f"\nTraining ARIMA{order}...")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            model = ARIMA(
                train,
                order=order
            )

            fitted_model = model.fit()

        results.append({
            "Order": str(order),
            "AIC": fitted_model.aic,
            "BIC": fitted_model.bic
        })

        print("AIC:", round(fitted_model.aic, 2))
        print("BIC:", round(fitted_model.bic, 2))

    except Exception as error:
        print("Model failed:", error)


# -----------------------------------------
# STEP 5: DISPLAY COMPARISON
# -----------------------------------------

print("\nSTEP 4: MODEL COMPARISON")

if not results:
    raise RuntimeError("All candidate ARIMA models failed.")

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="AIC"
).reset_index(drop=True)

print("\nARIMA MODEL COMPARISON:")
print(comparison.to_string(index=False))


# -----------------------------------------
# STEP 6: SELECT BEST MODEL
# -----------------------------------------

best_model = comparison.iloc[0]

print("\nSTEP 5: BEST MODEL")

print("Best ARIMA order:", best_model["Order"])
print("Best AIC:", round(best_model["AIC"], 2))
print("Best BIC:", round(best_model["BIC"], 2))


# -----------------------------------------
# STEP 7: SAVE RESULTS
# -----------------------------------------

output_dir = Path("artifacts/results/arima")
output_dir.mkdir(parents=True, exist_ok=True)

comparison.to_csv(
    output_dir / "arima_model_comparison.csv",
    index=False
)

print("\nModel comparison saved successfully.")

print("\nARIMA MODEL SELECTION COMPLETED!")
