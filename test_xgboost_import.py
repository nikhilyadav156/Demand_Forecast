
from src.models.xgboost_model import (
    train_xgboost,
    forecast_xgboost
)

print("XGBoost model imported successfully!")
print("Training function:", train_xgboost.__name__)
print("Forecasting function:", forecast_xgboost.__name__)
