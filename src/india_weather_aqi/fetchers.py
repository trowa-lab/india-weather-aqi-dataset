"""API fetchers for Open-Meteo (batched) and MET Norway (api.met.no)."""

import logging
import os
import time
from datetime import date, timedelta

import pandas as pd
import requests

from .config import (
    AIR_QUALITY_URL,
    AQ_VARS,
    METNO_HEADERS,
    METNO_URL,
    WEATHER_ARCHIVE_URL,
    WEATHER_FORECAST_URL,
    WEATHER_VARS,
)


def request_json(url: str, params: dict, retries: int = 6, backoff: float = 3.0, timeout: int = 180):
    """Perform GET request with exponential backoff on rate limits and transient 5xx errors."""
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            if resp.status_code in (429, 502, 503, 504):
                wait = backoff * attempt * 2
                logging.warning(f"API status {resp.status_code}. Sleeping {wait:.1f}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            if attempt == retries:
                raise
            wait = backoff * attempt
            logging.warning(f"Request error ({exc}). Retrying in {wait:.1f}s...")
            time.sleep(wait)
    return []


def fetch_batch_weather(cities_batch: pd.DataFrame, start_date: date, end_date: date) -> pd.DataFrame:
    """Fetch hourly weather for a batch of cities using Open-Meteo Archive + Forecast APIs."""
    lats = ",".join(cities_batch["lat"].astype(str))
    lons = ",".join(cities_batch["lon"].astype(str))
    cutoff = date.today() - timedelta(days=5)
    frames = []

    if start_date < cutoff:
        arch_end = min(end_date, cutoff - timedelta(days=1))
        data = request_json(
            WEATHER_ARCHIVE_URL,
            {
                "latitude": lats,
                "longitude": lons,
                "start_date": start_date.isoformat(),
                "end_date": arch_end.isoformat(),
                "hourly": ",".join(WEATHER_VARS),
                "timezone": "Asia/Kolkata",
            },
        )
        items = data if isinstance(data, list) else [data]
        for row, item in zip(cities_batch.itertuples(), items):
            if "hourly" in item:
                df = pd.DataFrame(item["hourly"])
                df["city"] = row.city
                df["state_code"] = row.state_code
                df["lat"] = row.lat
                df["lon"] = row.lon
                frames.append(df)

    if end_date >= cutoff:
        fc_start = max(start_date, cutoff)
        past_days = max(1, (date.today() - fc_start).days + 1)
        data = request_json(
            WEATHER_FORECAST_URL,
            {
                "latitude": lats,
                "longitude": lons,
                "past_days": min(past_days, 92),
                "forecast_days": 1,
                "hourly": ",".join(WEATHER_VARS),
                "timezone": "Asia/Kolkata",
            },
        )
        items = data if isinstance(data, list) else [data]
        for row, item in zip(cities_batch.itertuples(), items):
            if "hourly" in item:
                df = pd.DataFrame(item["hourly"])
                df["time_dt"] = pd.to_datetime(df["time"])
                mask = (df["time_dt"].dt.date >= fc_start) & (df["time_dt"].dt.date <= end_date)
                df = df.loc[mask].drop(columns=["time_dt"])
                df["city"] = row.city
                df["state_code"] = row.state_code
                df["lat"] = row.lat
                df["lon"] = row.lon
                frames.append(df)

    if not frames:
        return pd.DataFrame()
    df_all = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["city", "time"])
    return df_all.rename(columns={"relative_humidity_2m": "relative_humidity"})


def fetch_metno_weather(lat: float, lon: float) -> pd.DataFrame:
    """Fetch current/forecast weather from MET Norway (api.met.no) as a fallback/cross-check."""
    resp = requests.get(
        METNO_URL,
        params={"lat": round(lat, 4), "lon": round(lon, 4)},
        headers=METNO_HEADERS,
        timeout=30,
    )
    resp.raise_for_status()
    timeseries = resp.json().get("properties", {}).get("timeseries", [])
    rows = []
    for entry in timeseries:
        instant = entry.get("data", {}).get("instant", {}).get("details", {})
        next_1h = entry.get("data", {}).get("next_1_hours", {}).get("details", {})
        rows.append(
            {
                "time": entry["time"][:16],
                "temperature_2m": instant.get("air_temperature"),
                "relative_humidity": instant.get("relative_humidity"),
                "wind_speed_10m": instant.get("wind_speed"),
                "precipitation": next_1h.get("precipitation_amount", 0.0),
            }
        )
    return pd.DataFrame(rows)


def fetch_openaq_fallback(lat: float, lon: float) -> pd.DataFrame:
    """Fallback air quality fetcher using OpenAQ v3 API (nearest station within 25km)."""
    headers = {}
    api_key = os.environ.get("OPENAQ_API_KEY")
    if api_key:
        headers["X-API-Key"] = api_key
    try:
        resp = requests.get(
            "https://api.openaq.org/v3/locations",
            params={"coordinates": f"{round(lat, 4)},{round(lon, 4)}", "radius": 25000, "limit": 1},
            headers=headers,
            timeout=30,
        )
        if resp.status_code != 200:
            return pd.DataFrame()
        results = resp.json().get("results", [])
        if not results:
            return pd.DataFrame()
        loc_id = results[0]["id"]
        latest = requests.get(
            f"https://api.openaq.org/v3/locations/{loc_id}/latest",
            headers=headers,
            timeout=30,
        )
        if latest.status_code != 200:
            return pd.DataFrame()
        vals = {"time": pd.Timestamp.now().strftime("%Y-%m-%dT%H:00")}
        for item in latest.json().get("results", []):
            param = item.get("parameter", {}).get("name")
            if param in ("pm25", "pm10", "no2", "co", "o3"):
                key = {"pm25": "pm2_5", "o3": "ozone"}.get(param, param)
                vals[key] = item.get("value")
        return pd.DataFrame([vals])
    except Exception:
        return pd.DataFrame()


def fetch_batch_aq(cities_batch: pd.DataFrame, start_date: date, end_date: date) -> pd.DataFrame:
    """Fetch hourly air quality for a batch of cities from Open-Meteo Air Quality API."""
    lats = ",".join(cities_batch["lat"].astype(str))
    lons = ",".join(cities_batch["lon"].astype(str))
    data = request_json(
        AIR_QUALITY_URL,
        {
            "latitude": lats,
            "longitude": lons,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "hourly": ",".join(AQ_VARS),
            "timezone": "Asia/Kolkata",
        },
    )
    items = data if isinstance(data, list) else [data]
    frames = []
    for row, item in zip(cities_batch.itertuples(), items):
        if "hourly" in item:
            df = pd.DataFrame(item["hourly"])
            df["city"] = row.city
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    df_all = pd.concat(frames, ignore_index=True)
    return df_all.rename(columns={"nitrogen_dioxide": "no2", "carbon_monoxide": "co"})
