
import pandas as pd


def naive_forecast(train, horizon):
    """
    Predict every future value using the last
    observed training value.
    """

    if train.empty:
        raise ValueError("Training data is empty.")

    if horizon <= 0:
        raise ValueError("Horizon must be positive.")

    last_value = train.iloc[-1]

    return [last_value] * horizon


def seasonal_naive_forecast(train, horizon, season_length=365):
    """
    Predict future values using the corresponding
    observations from the previous season.
    """

    if len(train) < season_length:
        raise ValueError(
            "Not enough historical data for seasonal forecasting."
        )

    if horizon <= 0:
        raise ValueError("Horizon must be positive.")

    if horizon > season_length:
        raise ValueError(
            "Horizon cannot exceed the season length."
        )

    return train.iloc[-season_length:-season_length + horizon].tolist()
