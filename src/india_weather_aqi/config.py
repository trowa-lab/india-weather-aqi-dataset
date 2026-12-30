"""Configuration constants for the India Weather & CPCB AQI pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CITIES_CSV = PROJECT_ROOT / "data" / "indian_cities.csv"

WEATHER_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
METNO_URL = "https://api.met.no/weatherapi/locationforecast/2.0/compact"
METNO_HEADERS = {"User-Agent": "india-weather-aqi-dataset/1.0 github.com/india-weather-aqi"}

WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "precipitation"]
AQ_VARS = ["pm2_5", "pm10", "nitrogen_dioxide", "carbon_monoxide", "ozone"]

DEFAULT_BATCH_SIZE = 100
DEFAULT_BACKFILL_DAYS = 365
DEFAULT_UPDATE_DAYS = 2
