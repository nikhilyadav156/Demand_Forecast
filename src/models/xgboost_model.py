
import pandas as pd

from xgboost import XGBRegressor

from src.feature_engineering import (
    create_time_features,
    create_future_features
)


def train_xgboost(
    data,
    target_column,
    n_estimators=500,
    learning_rate=0.03,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=1,
    reg_lambda=1
):
    """
    Train an XGBoost regression model using
    engineered time-series features.
    """

    if not isinstance(data.index, pd.DatetimeIndex):
        raise ValueError("Data must have a DatetimeIndex.")

    if target_column not in data.columns:
        raise ValueError("Target column does not exist.")

    if data.empty:
        raise ValueError("Dataset is empty.")

    feature_data = create_time_features(
        data=data,
        target_column=target_column
    )

    X = feature_data.drop(columns=[target_column])
    y = feature_data[target_column]

    model = XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        min_child_weight=min_child_weight,
        reg_lambda=reg_lambda,
        objective="reg:squarederror",
        eval_metric="rmse",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X, y)

    return model, X.columns.tolist()


def forecast_xgboost(
    model,
    history,
    target_column,
    horizon,
    feature_columns
):
    """
    Generate multi-step forecasts recursively.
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

        next_date = (
            working_history.index[-1]
            + pd.Timedelta(days=1)
        )

        future_features = create_future_features(
            history=working_history,
            date=next_date
        )

        future_features = future_features[feature_columns]

        prediction = float(
            model.predict(future_features)[0]
        )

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
        name="XGBoost Forecast"
    )
