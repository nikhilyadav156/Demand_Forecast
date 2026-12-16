
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf


def create_output_directory(output_dir):
    """Create the output directory if it does not exist."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)


def save_plot(output_dir, filename):
    """Save the current Matplotlib figure."""
    path = Path(output_dir) / filename
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()

    print(f"Chart saved: {path}")


def plot_time_series(data, target_column, output_dir):
    """Visualize the complete time series."""

    plt.figure(figsize=(14, 5))

    plt.plot(
        data.index,
        data[target_column],
        linewidth=0.7
    )

    plt.title("Daily Temperature Over Time")
    plt.xlabel("Date")
    plt.ylabel("Temperature (°C)")
    plt.grid(alpha=0.3)

    save_plot(output_dir, "01_time_series.png")


def plot_rolling_statistics(data, target_column, output_dir):
    """Visualize 30-day and 365-day rolling averages."""

    series = data[target_column]

    rolling_30 = series.rolling(window=30).mean()
    rolling_365 = series.rolling(window=365).mean()

    plt.figure(figsize=(14, 5))

    plt.plot(
        series.index,
        series,
        alpha=0.25,
        label="Daily Temperature"
    )

    plt.plot(
        rolling_30.index,
        rolling_30,
        label="30-day Rolling Average",
        linewidth=1.2
    )

    plt.plot(
        rolling_365.index,
        rolling_365,
        label="365-day Rolling Average",
        linewidth=2
    )

    plt.title("Temperature Rolling Statistics")
    plt.xlabel("Date")
    plt.ylabel("Temperature (°C)")
    plt.legend()
    plt.grid(alpha=0.3)

    save_plot(output_dir, "02_rolling_statistics.png")


def plot_distribution(data, target_column, output_dir):
    """Visualize the distribution of temperature."""

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.histplot(
        data[target_column],
        kde=True,
        ax=axes[0]
    )

    axes[0].set_title("Temperature Distribution")
    axes[0].set_xlabel("Temperature (°C)")

    sns.boxplot(
        x=data[target_column],
        ax=axes[1]
    )

    axes[1].set_title("Temperature Boxplot")
    axes[1].set_xlabel("Temperature (°C)")

    save_plot(output_dir, "03_temperature_distribution.png")


def plot_monthly_seasonality(data, target_column, output_dir):
    """Compare temperature distributions across months."""

    monthly_data = data[[target_column]].copy()

    monthly_data["Month"] = (
        monthly_data.index.month
    )

    month_names = [
        "Jan", "Feb", "Mar", "Apr",
        "May", "Jun", "Jul", "Aug",
        "Sep", "Oct", "Nov", "Dec"
    ]

    plt.figure(figsize=(13, 5))

    sns.boxplot(
        data=monthly_data,
        x="Month",
        y=target_column
    )

    plt.title("Monthly Temperature Seasonality")
    plt.xlabel("Month")
    plt.ylabel("Temperature (°C)")

    plt.xticks(
        range(12),
        month_names
    )

    save_plot(output_dir, "04_monthly_seasonality.png")


def plot_autocorrelation(data, target_column, output_dir):
    """Visualize autocorrelation for the first 60 daily lags."""

    plt.figure(figsize=(12, 5))

    plot_acf(
        data[target_column],
        lags=60,
        ax=plt.gca()
    )

    plt.title("Temperature Autocorrelation")
    plt.xlabel("Lag (Days)")

    save_plot(output_dir, "05_autocorrelation.png")


def plot_feature_correlation(
    raw_data,
    feature_columns,
    output_dir
):
    """Visualize correlations between selected weather features."""

    available_columns = [
        column
        for column in feature_columns
        if column in raw_data.columns
    ]

    if len(available_columns) < 2:
        print("Not enough features available for correlation.")
        return

    features = raw_data[available_columns].copy()

    for column in features.columns:
        features[column] = pd.to_numeric(
            features[column],
            errors="coerce"
        )

    correlation = features.corr()

    plt.figure(figsize=(10, 7))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5
    )

    plt.title("Weather Feature Correlation Matrix")

    save_plot(output_dir, "06_feature_correlation.png")
