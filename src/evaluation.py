
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def evaluate_forecast(actual, predicted):
    """
    Calculate forecasting evaluation metrics.
    """

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if actual.size == 0:
        raise ValueError("Actual values cannot be empty.")

    if actual.shape != predicted.shape:
        raise ValueError(
            "Actual and predicted values must have the same shape."
        )

    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Values must be finite numbers.")

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(mean_squared_error(actual, predicted))

    return {
        "MAE": round(float(mae), 4),
        "RMSE": round(float(rmse), 4)
    }
