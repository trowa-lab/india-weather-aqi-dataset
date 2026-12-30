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
    load_backfill_checkpoint,
    save_backfill_checkpoint,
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
    start_batch = (load_backfill_checkpoint() + 1) if mode == "backfill" else 0
    if mode == "backfill" and start_batch > 0:
        logging.info(f"Resuming backfill from batch {start_batch + 1}/{total_batches}")

    run_start = time.monotonic()
    last_completed = start_batch - 1

    # Load existing history once at startup instead of re-downloading every batch
    existing_df = download_existing_hourly(out_path) if (mode == "backfill" and out_path) else (download_existing_hourly(Path(".")) if mode == "backfill" else None)

    for batch_idx in range(start_batch, total_batches):
        if mode == "backfill" and (time.monotonic() - run_start) > 35 * 60:
            logging.info("Reached 35-minute time budget; checkpointing progress and exiting cleanly.")
            break

        i = batch_idx * batch_size
        batch = cities_df.iloc[i : i + batch_size]
        logging.info(f"Fetching batch {batch_idx + 1}/{total_batches} ({len(batch)} cities)...")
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
            # Engineer features only for the new 25-city batch (fast & low RAM)
            merged_batches.append(engineer_features(merged))
        last_completed = batch_idx

        # Checkpoint to Hugging Face every 10 batches during backfill
        if mode == "backfill" and upload and merged_batches and ((batch_idx + 1 - start_batch) % 10 == 0):
            with tempfile.TemporaryDirectory() as tmp:
                _save_and_upload_backfill(existing_df, merged_batches, cities_df, Path(tmp), last_completed, total_batches, upload_hf=True, upload_kg=False)
                # Refresh existing_df in memory and clear pending batch buffer
                existing_df = _merge_frames(existing_df, merged_batches)
                merged_batches.clear()

        time.sleep(3.0)

    if not merged_batches and existing_df is None:
        raise RuntimeError("No data fetched from Open-Meteo.")

    if mode == "backfill":
        if out_path:
            out_path.mkdir(parents=True, exist_ok=True)
            _save_and_upload_backfill(existing_df, merged_batches, cities_df, out_path, last_completed, total_batches, upload_hf=upload, upload_kg=upload)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                _save_and_upload_backfill(existing_df, merged_batches, cities_df, Path(tmp), last_completed, total_batches, upload_hf=upload, upload_kg=upload)
    else:
        new_df = pd.concat(merged_batches, ignore_index=True)
        if out_path:
            out_path.mkdir(parents=True, exist_ok=True)
            _finalize(new_df, cities_df, mode, out_path, upload_hf=upload, upload_kg=upload, last_completed=last_completed, total_batches=total_batches)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                _finalize(new_df, cities_df, mode, Path(tmp), upload_hf=upload, upload_kg=upload, last_completed=last_completed, total_batches=total_batches)


def _merge_frames(existing_df: pd.DataFrame | None, new_frames: list[pd.DataFrame]) -> pd.DataFrame:
    frames = []
    if existing_df is not None and not existing_df.empty:
        frames.append(existing_df)
    frames.extend(new_frames)
    combined = pd.concat(frames, ignore_index=True)
    combined["timestamp"] = pd.to_datetime(combined["timestamp"])
    combined = combined.drop_duplicates(subset=["city", "timestamp"], keep="last")
    cutoff_ts = pd.Timestamp.now() - pd.Timedelta(days=DEFAULT_BACKFILL_DAYS)
    return combined[combined["timestamp"] >= cutoff_ts]


def _save_and_upload_backfill(
    existing_df: pd.DataFrame | None,
    new_frames: list[pd.DataFrame],
    cities_df: pd.DataFrame,
    out_dir: Path,
    last_completed: int,
    total_batches: int,
    upload_hf: bool,
    upload_kg: bool,
) -> None:
    hourly_df = _merge_frames(existing_df, new_frames)
    daily_df = build_daily_table(hourly_df)
    summary = save_partitioned_dataset(hourly_df, daily_df, cities_df, out_dir)
    save_backfill_checkpoint(out_dir, last_completed, total_batches)
    logging.info(f"Checkpoint saved at batch {last_completed + 1}/{total_batches}: {summary['total_hourly_rows']:,} rows, {summary['unique_cities']} cities.")
    if upload_hf:
        upload_to_huggingface(out_dir, readme_path=PROJECT_ROOT / "README.md")
    if upload_kg and last_completed >= total_batches - 1:
        upload_to_kaggle(out_dir)


def _finalize(
    new_df: pd.DataFrame,
    cities_df: pd.DataFrame,
    mode: str,
    out_dir: Path,
    upload_hf: bool,
    upload_kg: bool,
    last_completed: int,
    total_batches: int,
) -> None:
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
    if mode == "backfill":
        save_backfill_checkpoint(out_dir, last_completed, total_batches)
    logging.info(f"Saved partitioned dataset: {summary}")

    if upload_hf:
        upload_to_huggingface(out_dir, readme_path=PROJECT_ROOT / "README.md")
    if upload_kg:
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
