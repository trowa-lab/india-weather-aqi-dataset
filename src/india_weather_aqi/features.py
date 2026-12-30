"""Feature engineering for hourly and daily India Weather & CPCB AQI tables."""

import numpy as np
import pandas as pd

from .cpcb_aqi import add_cpcb_aqi_features, categorize_aqi


def get_indian_season(month: int) -> str:
    """Map month (1-12) to Indian meteorological season."""
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Summer"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-Monsoon"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add temporal, cyclical, CPCB AQI, and 24-hour rolling features."""
    df = df.copy()
    if "timestamp" not in df.columns and "time" in df.columns:
        df["timestamp"] = pd.to_datetime(df["time"])
        df = df.drop(columns=["time"])
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    df = df.sort_values(["city", "timestamp"]).reset_index(drop=True)
    df["date"] = df["timestamp"].dt.date.astype(str)
    df["year"] = df["timestamp"].dt.year
    df["month"] = df["timestamp"].dt.month
    df["day"] = df["timestamp"].dt.day
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.day_of_week
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["season"] = df["month"].map(get_indian_season)

    df["hour_sin"] = np.round(np.sin(2 * np.pi * df["hour"] / 24.0), 4)
    df["hour_cos"] = np.round(np.cos(2 * np.pi * df["hour"] / 24.0), 4)
    df["month_sin"] = np.round(np.sin(2 * np.pi * df["month"] / 12.0), 4)
    df["month_cos"] = np.round(np.cos(2 * np.pi * df["month"] / 12.0), 4)

    df = add_cpcb_aqi_features(df)

    for col, out_col in [
        ("pm2_5", "pm2_5_24h_avg"),
        ("pm10", "pm10_24h_avg"),
        ("temperature_2m", "temp_24h_avg"),
        ("cpcb_aqi", "aqi_24h_avg"),
    ]:
        if col in df.columns:
            df[out_col] = (
                df.groupby("city")[col]
                .transform(lambda s: s.rolling(24, min_periods=1).mean())
                .round(2)
            )
    return df


def build_daily_table(df_hourly: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hourly data into a daily ready-to-model table."""
    agg_dict = {
        "state_code": "first",
        "lat": "first",
        "lon": "first",
        "season": "first",
        "pm2_5": "mean",
        "pm10": "mean",
        "no2": "mean",
        "co": "mean",
        "ozone": "mean",
        "temperature_2m": ["mean", "min", "max"],
        "relative_humidity": "mean",
        "wind_speed_10m": "mean",
        "precipitation": "sum",
        "cpcb_aqi": ["mean", "max"],
    }
    daily = df_hourly.groupby(["city", "date"], as_index=False).agg(agg_dict)
    daily.columns = ["_".join(c).strip("_") if isinstance(c, tuple) else c for c in daily.columns]
    daily = daily.rename(
        columns={
            "state_code_first": "state_code",
            "lat_first": "lat",
            "lon_first": "lon",
            "season_first": "season",
            "pm2_5_mean": "pm2_5",
            "pm10_mean": "pm10",
            "no2_mean": "no2",
            "co_mean": "co",
            "ozone_mean": "ozone",
            "relative_humidity_mean": "relative_humidity",
            "wind_speed_10m_mean": "wind_speed_10m",
            "precipitation_sum": "precipitation",
            "cpcb_aqi_mean": "cpcb_aqi_mean",
            "cpcb_aqi_max": "cpcb_aqi_max",
        }
    )
    for col in [
        "pm2_5",
        "pm10",
        "no2",
        "co",
        "ozone",
        "temperature_2m_mean",
        "relative_humidity",
        "wind_speed_10m",
        "precipitation",
        "cpcb_aqi_mean",
    ]:
        if col in daily.columns:
            daily[col] = daily[col].round(2)
    daily["year"] = pd.to_datetime(daily["date"]).dt.year
    daily["month"] = pd.to_datetime(daily["date"]).dt.month
    daily["aqi_category"] = daily["cpcb_aqi_mean"].apply(categorize_aqi)
    return daily
