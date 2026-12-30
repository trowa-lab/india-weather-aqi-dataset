"""Main CLI orchestrator for the India 3,678 Cities Weather & CPCB AQI Dataset."""

import argparse
import logging
import tempfile
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from .config import (
    CITIES_CSV,
    DEFAULT_BACKFILL_DAYS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_UPDATE_DAYS,
    PROJECT_ROOT,
)
from .features import build_daily_table, engineer_features
from .fetchers import fetch_batch_aq, fetch_batch_weather, fetch_metno_weather, fetch_openaq_fallback
from .storage import (
    download_existing_hourly,
    has_existing_history,
    save_partitioned_dataset,
    upload_to_huggingface,
    upload_to_kaggle,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def run_pipeline(
    mode: str = "auto",
    max_cities: int | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    upload: bool = False,
    output_dir: str | None = None,
) -> None:
    """
    Execute the dataset pipeline.
    In 'auto' mode, runs a 365-day backfill if no history exists, otherwise runs a 2-hourly update.
    """
    out_path = Path(output_dir) if output_dir else None
    if mode == "auto":
        mode = "update" if has_existing_history(out_path) else "backfill"
        logging.info(f"Auto-detected mode: {mode}")

    cities_df = pd.read_csv(CITIES_CSV)
    if max_cities is not None:
        cities_df = cities_df.head(max_cities)

    end_date = date.today()
    days = DEFAULT_BACKFILL_DAYS if mode == "backfill" else DEFAULT_UPDATE_DAYS
    start_date = end_date - timedelta(days=days)

    logging.info(f"Mode={mode} | Cities={len(cities_df)} | Range={start_date} to {end_date}")
    merged_batches = []

    if mode == "backfill" and batch_size > 25:
        batch_size = 25

    total_batches = (len(cities_df) - 1) // batch_size + 1
    for i in range(0, len(cities_df), batch_size):
        batch = cities_df.iloc[i : i + batch_size]
        logging.info(f"Fetching batch {i // batch_size + 1}/{total_batches} ({len(batch)} cities)...")
        try:
            df_w = fetch_batch_weather(batch, start_date, end_date)
        except Exception as exc:
            logging.warning(f"Open-Meteo weather failed ({exc}); falling back to api.met.no...")
            w_frames = []
            for row in batch.itertuples():
                try:
                    df_m = fetch_metno_weather(row.lat, row.lon)
                    if not df_m.empty:
                        df_m["city"] = row.city
                        df_m["state_code"] = row.state_code
                        df_m["lat"] = row.lat
                        df_m["lon"] = row.lon
                        w_frames.append(df_m)
                except Exception:
                    pass
            df_w = pd.concat(w_frames, ignore_index=True) if w_frames else pd.DataFrame()

        try:
            df_aq = fetch_batch_aq(batch, start_date, end_date)
        except Exception as exc:
            logging.warning(f"Open-Meteo AQ failed ({exc}); falling back to OpenAQ...")
            aq_frames = []
            for row in batch.itertuples():
                df_o = fetch_openaq_fallback(row.lat, row.lon)
                if not df_o.empty:
                    df_o["city"] = row.city
                    aq_frames.append(df_o)
            df_aq = pd.concat(aq_frames, ignore_index=True) if aq_frames else pd.DataFrame()

        if not df_w.empty and not df_aq.empty:
            merged = pd.merge(df_w, df_aq, on=["city", "time"], how="inner")
            merged_batches.append(merged)
        time.sleep(2.0)

    if not merged_batches:
        raise RuntimeError("No data fetched from Open-Meteo.")

    new_df = pd.concat(merged_batches, ignore_index=True)

    if out_path:
        out_path.mkdir(parents=True, exist_ok=True)
        _finalize(new_df, cities_df, mode, out_path, upload)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            _finalize(new_df, cities_df, mode, Path(tmp), upload)


def _finalize(
    new_df: pd.DataFrame,
    cities_df: pd.DataFrame,
    mode: str,
    out_dir: Path,
    upload: bool,
) -> None:
    if mode == "update":
        old_df = download_existing_hourly(out_dir)
        if old_df is not None and not old_df.empty:
            new_df["timestamp"] = pd.to_datetime(new_df["time"])
            new_df = new_df.drop(columns=["time"])
            combined = pd.concat([old_df, new_df], ignore_index=True)
            combined = combined.drop_duplicates(subset=["city", "timestamp"], keep="last")
            cutoff_ts = pd.Timestamp.now() - pd.Timedelta(days=DEFAULT_BACKFILL_DAYS)
            new_df = combined[combined["timestamp"] >= cutoff_ts]
            logging.info(f"Merged with existing history -> {len(new_df):,} rows.")

    hourly_df = engineer_features(new_df)
    daily_df = build_daily_table(hourly_df)
    summary = save_partitioned_dataset(hourly_df, daily_df, cities_df, out_dir)
    logging.info(f"Saved partitioned dataset: {summary}")

    if upload:
        upload_to_huggingface(out_dir, readme_path=PROJECT_ROOT / "README.md")
        upload_to_kaggle(out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="India 3,678 Cities Weather & CPCB AQI Pipeline")
    parser.add_argument("--mode", choices=["auto", "update", "backfill"], default="auto")
    parser.add_argument("--max-cities", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()
    run_pipeline(
        mode=args.mode,
        max_cities=args.max_cities,
        batch_size=args.batch_size,
        upload=args.upload,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
