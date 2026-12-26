
import pandas as pd

from sklearn.ensemble import RandomForestRegressor

from src.feature_engineering import (
    create_time_features,
    create_future_features
)


def train_random_forest(
    data,
    target_column,
    n_estimators=100
):
    """
    Train a Random Forest model using engineered features.
    """

    feature_data = create_time_features(
        data=data,
        target_column=target_column
    )

    X = feature_data.drop(columns=[target_column])
    y = feature_data[target_column]

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X, y)

    return model, X.columns.tolist()


def recursive_forecast(
    model,
    history,
    target_column,
    horizon,
    feature_columns
):
    """
    Generate multi-step forecasts recursively.

    Each prediction is added to history and used
    to generate features for the next forecast.
    """

    if horizon <= 0:
        raise ValueError("Horizon must be positive.")

    if not isinstance(history.index, pd.DatetimeIndex):
        raise ValueError("History must have a DatetimeIndex.")

    if not history.index.is_monotonic_increasing:
        raise ValueError("History must be chronologically sorted.")

    if target_column not in history.columns:
        raise ValueError("Target column does not exist.")

    working_history = history[target_column].copy()

    predictions = []

    for _ in range(horizon):

        next_date = working_history.index[-1] + pd.Timedelta(days=1)

        future_features = create_future_features(
            history=working_history,
            date=next_date
        )

        future_features = future_features[feature_columns]

        prediction = float(model.predict(future_features)[0])

        predictions.append(prediction)

        working_history.loc[next_date] = prediction

    forecast_index = pd.date_range(
        start=history.index[-1] + pd.Timedelta(days=1),
        periods=horizon,
        freq="D"
    )

    return pd.Series(
        predictions,
        index=forecast_index,
        name="Random Forest Forecast"
    )
