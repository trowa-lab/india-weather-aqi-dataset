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

# India 3,678 Cities Weather & CPCB AQI Dataset

An automated, cloud-hosted, **2-hourly updating** dataset covering **3,678 Indian cities** with **1 year of rolling hourly & daily weather and air quality data**, engineered features, and official **Indian CPCB National Air Quality Index (NAQI)** categories.

---

## Highlights
- **3,678 Indian Cities**: All Indian cities/towns with population ≥ 15,000 from GeoNames (`cities15000`).
- **1-Year Rolling History + 2-Hourly Updates**: Automated via GitHub Actions (`cron: "0 */2 * * *"`), publishing to **Hugging Face Datasets** and **Kaggle Datasets**.
- **Zero-Touch Auto-Resume**: Automatically runs a 365-day backfill with checkpointing, then transitions seamlessly to 2-hourly incremental updates.
- **Ready-to-Model**: Hive-partitioned Parquet & CSV tables with engineered temporal, cyclical, rolling, and CPCB AQI features.

---

## Quickstart (Python)

### Load with Hugging Face `datasets`
```python
from datasets import load_dataset

# Load hourly data (default)
ds_hourly = load_dataset("trowa-lab/india-weather-aqi-dataset", name="hourly", split="train")

# Load daily aggregated data
ds_daily = load_dataset("trowa-lab/india-weather-aqi-dataset", name="daily", split="train")
```

### Load with `pandas`
```python
import pandas as pd

df = pd.read_parquet("hf://datasets/trowa-lab/india-weather-aqi-dataset/hourly/year=2026/month=12/data.parquet")
print(df.head())
```

---

## Dataset Storage Layout (Hive-Partitioned)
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

## Engineered Features (39 Columns)

| Group | Columns |
| :--- | :--- |
| **Location** | `city`, `state_code`, `lat`, `lon` |
| **Air Quality** | `pm2_5`, `pm10`, `no2`, `co`, `co_mg_m3`, `ozone` |
| **Weather** | `temperature_2m`, `relative_humidity`, `wind_speed_10m`, `precipitation` |
| **Indian CPCB AQI** | `aqi_sub_pm2_5`, `aqi_sub_pm10`, `aqi_sub_no2`, `aqi_sub_ozone`, `aqi_sub_co`, `cpcb_aqi`, `aqi_category`, `dominant_pollutant` |
| **Temporal & Cyclical** | `timestamp`, `date`, `year`, `month`, `day`, `hour`, `day_of_week`, `is_weekend`, `season`, `hour_sin`, `hour_cos`, `month_sin`, `month_cos` |
| **24h Rolling** | `pm2_5_24h_avg`, `pm10_24h_avg`, `temp_24h_avg`, `aqi_24h_avg` |

### Indian CPCB AQI Categories
| AQI Range | Category |
| :--- | :--- |
| `0 – 50` | Good |
| `51 – 100` | Satisfactory |
| `101 – 200` | Moderate |
| `201 – 300` | Poor |
| `301 – 400` | Very Poor |
| `401 – 500+` | Severe |

---

## Project Architecture
```text
india-weather-aqi-dataset/
├── .github/workflows/
│   └── update_dataset.yml       # 2-hourly GitHub Actions workflow
├── data/
│   └── indian_cities.csv        # 3,678 Indian cities (GeoNames cities15000)
├── src/india_weather_aqi/
│   ├── __init__.py
│   ├── config.py                # API endpoints, variables, defaults
│   ├── fetchers.py              # Open-Meteo batched fetchers + api.met.no & OpenAQ fallbacks
│   ├── cpcb_aqi.py              # Indian CPCB NAQI sub-indices & categories
│   ├── features.py              # Temporal, cyclical, rolling, and daily features
│   ├── storage.py               # Hive-partitioned storage, checkpointing, HF & Kaggle uploaders
│   └── pipeline.py              # CLI orchestrator (auto-backfill + 2h updates)
├── tests/
│   └── test_pipeline.py         # Unit tests
├── requirements.txt
└── README.md
```

---

## Setup (GitHub Actions → Hugging Face & Kaggle)
1. Add the following **Repository Secrets** in **Settings → Secrets and variables → Actions**:
   - `HF_TOKEN`: Hugging Face write access token
   - `HF_REPO_ID`: e.g. `trowa-lab/india-weather-aqi-dataset`
   - `KAGGLE_USERNAME`: Kaggle username
   - `KAGGLE_KEY`: Kaggle API key
   - `KAGGLE_DATASET_ID`: e.g. `your-username/india-weather-aqi-dataset`
2. The workflow runs automatically every 2 hours (`cron: "0 */2 * * *"`), or can be triggered manually via **Actions → Update India Weather & AQI Dataset → Run workflow**.
