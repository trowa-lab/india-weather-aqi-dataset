# India 3,678 Cities Weather & CPCB AQI Dataset

An automated, cloud-hosted dataset covering **3,678 Indian cities** with **1 year of rolling hourly & daily weather and air quality data**, updated **every 2 hours** via GitHub Actions and published to **Hugging Face Datasets** and **Kaggle Datasets**.

## Project Structure
```text
india-weather-aqi-dataset/
├── .github/workflows/
│   └── update_dataset.yml       # 2-hourly GitHub Actions workflow
├── data/
│   └── indian_cities.csv        # 3,678 Indian cities (GeoNames cities15000)
├── src/india_weather_aqi/
│   ├── __init__.py
│   ├── config.py                # API endpoints, variables, defaults
│   ├── fetchers.py              # Open-Meteo batched fetchers + api.met.no fallback
│   ├── cpcb_aqi.py              # Indian CPCB NAQI sub-indices & categories
│   ├── features.py              # Temporal, cyclical, rolling, and daily features
│   ├── storage.py               # Hive-partitioned storage + HF & Kaggle uploaders
│   └── pipeline.py              # CLI orchestrator (auto-backfill + 2h updates)
├── tests/
│   └── test_pipeline.py         # Unit tests
├── requirements.txt
└── README.md
```

## Dataset Storage Layout (Multi-Folder / Hive-Partitioned)
```text
dataset_root/
├── hourly/
│   └── year=YYYY/month=MM/data.parquet
├── daily/
│   └── year=YYYY/month=MM/
│       ├── data.parquet
│       └── data.csv
└── metadata/
    ├── cities.csv
    └── dataset_summary.json
```

## Engineered Features
- **Air Quality**: `pm2_5`, `pm10`, `no2`, `co`, `ozone`
- **Weather**: `temperature_2m`, `relative_humidity`, `wind_speed_10m`, `precipitation`
- **Indian CPCB AQI**: `aqi_sub_pm2_5`, `aqi_sub_pm10`, `aqi_sub_no2`, `aqi_sub_ozone`, `aqi_sub_co`, `cpcb_aqi`, `aqi_category` (`Good`, `Satisfactory`, `Moderate`, `Poor`, `Very Poor`, `Severe`), `dominant_pollutant`
- **Temporal & Rolling**: `season` (`Winter`, `Summer`, `Monsoon`, `Post-Monsoon`), `hour_sin/cos`, `month_sin/cos`, `pm2_5_24h_avg`, `pm10_24h_avg`, `temp_24h_avg`, `aqi_24h_avg`

## Setup (GitHub Actions -> Hugging Face & Kaggle)
1. Push this repository to GitHub.
2. Add the following **Repository Secrets** in **Settings → Secrets and variables → Actions**:
   - `HF_TOKEN`: Hugging Face write access token
   - `HF_REPO_ID`: e.g. `your-username/india-weather-aqi`
   - `KAGGLE_USERNAME`: Kaggle username
   - `KAGGLE_KEY`: Kaggle API key
   - `KAGGLE_DATASET_ID`: e.g. `your-username/india-weather-aqi`
3. On the first run (`--mode auto`), the pipeline detects no existing history and automatically performs a **365-day backfill**. Every subsequent 2-hourly run automatically switches to **incremental update** mode, maintaining a rolling 1-year window.
