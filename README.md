---
license: cc0-1.0
language:
  - en
pretty_name: India 3,678 Cities Weather & CPCB AQI Dataset
task_categories:
  - tabular-regression
  - tabular-classification
  - time-series-forecasting
tags:
  - weather
  - air-quality
  - aqi
  - cpcb
  - india
  - climate
  - environmental
  - time-series
size_categories:
  - 10M<n<100M
configs:
  - config_name: hourly
    default: true
    data_files:
      - split: train
        path: hourly/year=*/month=*/data.parquet
  - config_name: daily
    data_files:
      - split: train
        path: daily/year=*/month=*/data.parquet
---

# India 3,678 Cities Weather & CPCB AQI Pipeline

[![GitHub Actions](https://img.shields.io/badge/Automation-Every%202%20Hours-0ea5e9?style=for-the-badge&logo=githubactions&logoColor=white)](https://github.com/trowa-lab/india-weather-aqi-dataset/actions)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776ab?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Cities](https://img.shields.io/badge/Cities-3%2C678-10b981?style=for-the-badge)](#architecture)
[![Dataset Showcase](https://img.shields.io/badge/Dataset-Showcase%20Page-6366f1?style=for-the-badge)](https://github.com/trowa-lab/india-weather-aqi)
[![License](https://img.shields.io/badge/License-CC0%201.0-lightgrey?style=for-the-badge)](https://creativecommons.org/publicdomain/zero/1.0/)

Production data pipeline that collects, engineers, and publishes **hourly & daily weather and air quality data** for **3,678 Indian cities** with **official CPCB NAQI calculations**, **1-year rolling history**, and **2-hourly automated updates** to **Hugging Face Datasets** and **Kaggle Datasets**.

---

## Features
- **All 3,678 Indian Cities**: Sourced from GeoNames `cities15000` (population ≥ 15,000) in `data/indian_cities.csv`.
- **Smart Auto-Backfill & Checkpoint/Resume**:
  - In `--mode auto`, detects whether a 1-year history already exists via `metadata/backfill_checkpoint.json`.
  - Runs a **365-day backfill** in 25-city batches with a 40-minute safety budget, **pushing to Hugging Face after every batch** so zero progress is lost.
  - Once `completed: true`, automatically switches to **2-hourly incremental updates** (last 48 hours), merging, deduplicating on `["city", "timestamp"]`, and pruning to a rolling 365-day window.
- **Multi-Provider Resilience**:
  - Primary: **Open-Meteo** batched Archive, Forecast & Air Quality APIs with exponential backoff on `429`/`502`/`503`/`504` and a 45s fast-fail timeout.
  - Auto-Fallbacks: **MET Norway** (`api.met.no`) for weather and **OpenAQ v3** (`api.openaq.org/v3`) for air quality.
- **Indian CPCB NAQI Engine**: Exact piecewise-linear sub-indices (`pm2_5`, `pm10`, `no2`, `ozone`, `co` converted from µg/m³ → mg/m³), overall `cpcb_aqi`, `dominant_pollutant`, and official `aqi_category`.
- **Zero-Touch Dual Publishing**: Uploads Hive-partitioned Parquet/CSV tables to **Hugging Face Hub** and automatically creates/versions the **Kaggle Dataset**.

---

## Architecture
```text
india-weather-aqi-dataset/
├── .github/workflows/
│   └── update_dataset.yml       # 2-hourly cron (0 */2 * * *) + manual dispatch
├── data/
│   └── indian_cities.csv        # 3,678 Indian cities (GeoNames cities15000)
├── src/india_weather_aqi/
│   ├── __init__.py
│   ├── config.py                # API URLs, variables, batching & window defaults
│   ├── fetchers.py              # Open-Meteo batched fetchers + api.met.no & OpenAQ fallbacks
│   ├── cpcb_aqi.py              # Indian CPCB NAQI sub-indices, dominant pollutant & categories
│   ├── features.py              # Temporal, cyclical, season, 24h rolling & daily aggregations
│   ├── storage.py               # Hive-partitioned writer, checkpoints, HF & Kaggle uploaders
│   └── pipeline.py              # CLI orchestrator (auto | backfill | update)
├── tests/
│   └── test_pipeline.py         # pytest unit tests
├── requirements.txt
└── README.md
```

---

## Output Dataset Layout (Hive-Partitioned)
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
    ├── dataset_summary.json
    └── backfill_checkpoint.json
```

---

## Local Development & CLI Usage

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run the Pipeline
```bash
# Linux / macOS
export PYTHONPATH=src
python -m india_weather_aqi.pipeline --mode update --max-cities 50 --output-dir ./out

# Windows PowerShell
$env:PYTHONPATH="src"
python -m india_weather_aqi.pipeline --mode update --max-cities 50 --output-dir "G:\My Drive\store room\india-weather-aqi-dataset"
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--mode` | `auto` | `auto` (resume backfill or update), `backfill` (365 days), or `update` (last 48h) |
| `--max-cities` | `None` (all 3,678) | Limit number of cities for quick local tests |
| `--batch-size` | `100` (capped to `25` in backfill) | Cities per Open-Meteo request |
| `--upload` | `False` | Publish output to Hugging Face Hub & Kaggle |
| `--output-dir` | Temp dir (auto-deleted) | Save output locally instead of using a temp directory |

### Run Tests
```bash
pytest tests -v
```

---

## GitHub Actions Setup
Add the following **Repository Secrets** in **Settings → Secrets and variables → Actions**:

| Secret | Required | Description |
| :--- | :--- | :--- |
| `HF_TOKEN` | Yes (for HF) | Hugging Face write access token |
| `HF_REPO_ID` | Yes (for HF) | e.g. `trowa-lab/india-weather-aqi-dataset` |
| `KAGGLE_USERNAME` | Optional | Kaggle username |
| `KAGGLE_KEY` | Optional | Kaggle API key |
| `KAGGLE_DATASET_ID` | Optional | e.g. `your-username/india-weather-aqi-dataset` (auto-created if missing) |
| `OPENAQ_API_KEY` | Optional | OpenAQ v3 API key for fallback queries |

The workflow (`.github/workflows/update_dataset.yml`) runs every **2 hours** automatically (`cron: "0 */2 * * *"`), or can be triggered manually via **Actions → Update India Weather & AQI Dataset → Run workflow**.

---

## Indian CPCB AQI Categories
| AQI Range | Category |
| :--- | :--- |
| `0 – 50` | Good |
| `51 – 100` | Satisfactory |
| `101 – 200` | Moderate |
| `201 – 300` | Poor |
| `301 – 400` | Very Poor |
| `401 – 500+` | Severe |
