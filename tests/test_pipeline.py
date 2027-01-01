"""Unit tests for CPCB AQI calculation, feature engineering, and partitioned storage."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from india_weather_aqi.cpcb_aqi import add_cpcb_aqi_features, categorize_aqi, compute_sub_index
from india_weather_aqi.features import build_daily_table, engineer_features
from india_weather_aqi.storage import merge_and_save_by_partition, save_partitioned_dataset


def test_cpcb_sub_index_breakpoints():
    s = pd.Series([0.0, 30.0, 60.0, 120.0, 250.0])
    sub = compute_sub_index(s, "pm2_5")
    assert list(sub) == [0.0, 50.0, 100.0, 300.0, 400.0]


def test_categorize_aqi():
    assert categorize_aqi(25) == "Good"
    assert categorize_aqi(75) == "Satisfactory"
    assert categorize_aqi(150) == "Moderate"
    assert categorize_aqi(250) == "Poor"
    assert categorize_aqi(350) == "Very Poor"
    assert categorize_aqi(450) == "Severe"


def test_add_cpcb_aqi_features_co_conversion():
    df = pd.DataFrame(
        {
            "pm2_5": [30.0],
            "pm10": [50.0],
            "no2": [40.0],
            "ozone": [50.0],
            "co": [2000.0],
        }
    )
    out = add_cpcb_aqi_features(df)
    assert out["aqi_sub_co"].iloc[0] == 100.0
    assert out["cpcb_aqi"].iloc[0] == 100.0
    assert out["aqi_category"].iloc[0] == "Satisfactory"
    assert out["dominant_pollutant"].iloc[0] == "co"


def test_engineer_features_daily_and_partitioned_storage(tmp_path):
    df = pd.DataFrame(
        {
            "city": ["Delhi", "Delhi"],
            "state_code": ["07", "07"],
            "lat": [28.65, 28.65],
            "lon": [77.23, 77.23],
            "time": ["2026-12-30T00:00", "2026-12-30T01:00"],
            "temperature_2m": [12.0, 14.0],
            "relative_humidity": [80.0, 75.0],
            "wind_speed_10m": [5.0, 6.0],
            "precipitation": [0.0, 0.2],
            "pm2_5": [60.0, 90.0],
            "pm10": [100.0, 150.0],
            "no2": [40.0, 50.0],
            "co": [1000.0, 1200.0],
            "ozone": [30.0, 40.0],
        }
    )
    hourly = engineer_features(df)
    daily = build_daily_table(hourly)
    cities = pd.DataFrame([{"city": "Delhi", "state_code": "07", "lat": 28.65, "lon": 77.23}])

    summary = save_partitioned_dataset(hourly, daily, cities, tmp_path)
    assert summary["total_hourly_rows"] == 2
    assert summary["total_daily_rows"] == 1
    assert (tmp_path / "hourly" / "year=2026" / "month=12" / "data.parquet").exists()
    assert (tmp_path / "daily" / "year=2026" / "month=12" / "data.csv").exists()
    assert (tmp_path / "metadata" / "dataset_summary.json").exists()


def test_merge_and_save_by_partition_dedup_and_float32(tmp_path):
    cities = pd.DataFrame(
        [
            {"city": "Delhi", "state_code": "07", "lat": 28.65, "lon": 77.23},
            {"city": "Mumbai", "state_code": "16", "lat": 19.07, "lon": 72.88},
        ]
    )
    batch1 = engineer_features(
        pd.DataFrame(
            {
                "city": ["Delhi"],
                "state_code": ["07"],
                "lat": [28.65],
                "lon": [77.23],
                "time": ["2026-12-30T00:00"],
                "temperature_2m": [12.0],
                "relative_humidity": [80.0],
                "wind_speed_10m": [5.0],
                "precipitation": [0.0],
                "pm2_5": [60.0],
                "pm10": [100.0],
                "no2": [40.0],
                "co": [1000.0],
                "ozone": [30.0],
            }
        )
    )
    batch2 = engineer_features(
        pd.DataFrame(
            {
                "city": ["Delhi", "Mumbai"],
                "state_code": ["07", "16"],
                "lat": [28.65, 19.07],
                "lon": [77.23, 72.88],
                "time": ["2026-12-30T00:00", "2026-12-30T01:00"],
                "temperature_2m": [13.0, 26.0],
                "relative_humidity": [78.0, 65.0],
                "wind_speed_10m": [6.0, 8.0],
                "precipitation": [0.0, 0.0],
                "pm2_5": [65.0, 35.0],
                "pm10": [110.0, 55.0],
                "no2": [42.0, 25.0],
                "co": [1050.0, 800.0],
                "ozone": [31.0, 40.0],
            }
        )
    )
    s1 = merge_and_save_by_partition([batch1], cities, tmp_path)
    assert s1["total_hourly_rows"] == 1
    assert s1["unique_cities"] == 1

    s2 = merge_and_save_by_partition([batch2], cities, tmp_path, existing_root=tmp_path)
    assert s2["total_hourly_rows"] == 2
    assert s2["unique_cities"] == 2

    df_out = pd.read_parquet(tmp_path / "hourly" / "year=2026" / "month=12" / "data.parquet")
    assert df_out["temperature_2m"].dtype == "float32"
    delhi_temp = df_out.loc[df_out["city"] == "Delhi", "temperature_2m"].iloc[0]
    assert delhi_temp == pytest.approx(13.0)
