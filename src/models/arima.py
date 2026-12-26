
import pandas as pd

from statsmodels.tsa.arima.model import ARIMA


def train_arima(
    data,
    order=(2, 0, 2)
):
    """
    Train an ARIMA forecasting model.

    Parameters:
        data: Pandas Series containing historical observations.
        order: ARIMA (p, d, q) parameters.

    Returns:
        fitted_model: Trained ARIMA model.
    """

    if not isinstance(data, pd.Series):
        raise ValueError("Input must be a pandas Series.")

    if data.empty:
        raise ValueError("Training data is empty.")

    if not data.index.is_monotonic_increasing:
        raise ValueError("Dates must be chronologically sorted.")

    if data.isna().any():
        raise ValueError("Training data contains missing values.")

    if not isinstance(order, tuple) or len(order) != 3:
        raise ValueError("ARIMA order must be a tuple (p, d, q).")

    print(f"Training ARIMA{order}...")

    model = ARIMA(
        data,
        order=order
    )

    fitted_model = model.fit()

    return fitted_model


def forecast_arima(
    fitted_model,
    horizon=28
):
    """
    Generate future predictions using a trained ARIMA model.
    """

    if horizon <= 0:
        raise ValueError("Forecast horizon must be positive.")

    predictions = fitted_model.forecast(
        steps=horizon
    )

    return predictions
