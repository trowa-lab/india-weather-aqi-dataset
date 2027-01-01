"""Multi-file, multi-folder partitioned storage and Hugging Face / Kaggle uploaders."""

import gc
import json
import logging
import os
import shutil
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from .features import build_daily_table


def _downcast_floats(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast float64 columns to float32 to cut memory and Parquet size in half."""
    float_cols = df.select_dtypes(include=["float64"]).columns
    if len(float_cols) > 0:
        df[float_cols] = df[float_cols].astype("float32")
    return df


def merge_and_save_by_partition(
    new_frames: list[pd.DataFrame],
    cities_df: pd.DataFrame,
    out_dir: Path,
    existing_root: Path | None = None,
    max_history_days: int = 365,
) -> dict:
    """
    Memory-efficient incremental merge: processes one (year, month) partition at a time
    so peak RAM stays ~13x lower than loading all months simultaneously.
    """
    hourly_root = out_dir / "hourly"
    daily_root = out_dir / "daily"
    meta_root = out_dir / "metadata"
    meta_root.mkdir(parents=True, exist_ok=True)

    new_df = pd.concat(new_frames, ignore_index=True) if new_frames else pd.DataFrame()
    if not new_df.empty:
        new_df["timestamp"] = pd.to_datetime(new_df["timestamp"])
        cutoff_ts = pd.Timestamp.now() - pd.Timedelta(days=max_history_days)
        new_df = new_df[new_df["timestamp"] >= cutoff_ts]
        new_df = _downcast_floats(new_df)

    # Identify all (year, month) partitions touched by new data
    touched = set()
    if not new_df.empty:
        for yr, mo in new_df[["year", "month"]].drop_duplicates().itertuples(index=False):
            touched.add((int(yr), int(mo)))

    # Copy any untouched existing partitions from existing_root if different from out_dir
    if existing_root and existing_root.resolve() != out_dir.resolve():
        for src_p in sorted((existing_root / "hourly").rglob("*.parquet")):
            rel = src_p.relative_to(existing_root)
            dst_p = out_dir / rel
            parts = rel.parts  # hourly/year=YYYY/month=MM/data.parquet
            try:
                yr = int(parts[1].split("=")[1])
                mo = int(parts[2].split("=")[1])
            except (IndexError, ValueError):
                continue
            if (yr, mo) not in touched and not dst_p.exists():
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_p, dst_p)

    # Merge each touched (year, month) partition individually
    cutoff_ts = pd.Timestamp.now() - pd.Timedelta(days=max_history_days)
    for yr, mo in sorted(touched):
        part_rel = Path(f"year={yr}") / f"month={mo:02d}" / "data.parquet"
        new_part = new_df[(new_df["year"] == yr) & (new_df["month"] == mo)].copy()

        existing_part_path = None
        if (hourly_root / part_rel).exists():
            existing_part_path = hourly_root / part_rel
        elif existing_root and (existing_root / "hourly" / part_rel).exists():
            existing_part_path = existing_root / "hourly" / part_rel

        if existing_part_path is not None:
            old_part = pd.read_parquet(existing_part_path)
            old_part["timestamp"] = pd.to_datetime(old_part["timestamp"])
            old_part = _downcast_floats(old_part)
            merged = pd.concat([old_part, new_part], ignore_index=True)
            del old_part
        else:
            merged = new_part

        merged = merged.drop_duplicates(subset=["city", "timestamp"], keep="last")
        merged = merged[merged["timestamp"] >= cutoff_ts]
        merged = _downcast_floats(merged)

        if merged.empty:
            del merged, new_part
            gc.collect()
            continue

        h_dir = hourly_root / f"year={yr}" / f"month={mo:02d}"
        h_dir.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(h_dir / "data.parquet", index=False)

        daily_part = build_daily_table(merged)
        d_dir = daily_root / f"year={yr}" / f"month={mo:02d}"
        d_dir.mkdir(parents=True, exist_ok=True)
        daily_part.to_parquet(d_dir / "data.parquet", index=False)
        daily_part.to_csv(d_dir / "data.csv", index=False)

        del merged, new_part, daily_part
        gc.collect()

    del new_df
    gc.collect()

    cities_df.to_csv(meta_root / "cities.csv", index=False)

    # Compute lightweight summary stats via PyArrow metadata & minimal column reads
    total_hourly_rows = 0
    total_daily_rows = 0
    cities_seen: set[str] = set()
    min_ts = None
    max_ts = None
    columns: list[str] = []

    for p in sorted(hourly_root.rglob("*.parquet")):
        pf = pq.ParquetFile(p)
        total_hourly_rows += pf.metadata.num_rows
        if not columns:
            columns = pf.schema_arrow.names
        tbl = pq.read_table(p, columns=["city", "timestamp"])
        cities_seen.update(tbl.column("city").unique().to_pylist())
        ts_col = tbl.column("timestamp").to_pandas()
        p_min, p_max = ts_col.min(), ts_col.max()
        if min_ts is None or p_min < min_ts:
            min_ts = p_min
        if max_ts is None or p_max > max_ts:
            max_ts = p_max
        del tbl, ts_col

    for p in sorted(daily_root.rglob("*.parquet")):
        total_daily_rows += pq.ParquetFile(p).metadata.num_rows

    summary = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_hourly_rows": int(total_hourly_rows),
        "total_daily_rows": int(total_daily_rows),
        "unique_cities": int(len(cities_seen)),
        "min_timestamp": str(min_ts) if min_ts is not None else None,
        "max_timestamp": str(max_ts) if max_ts is not None else None,
        "columns": columns,
    }
    (meta_root / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def download_existing_snapshot_dir() -> Path | None:
    """Download existing hourly/daily parquet files from Hugging Face Hub without loading into RAM."""
    repo_id = os.environ.get("HF_REPO_ID")
    if not repo_id:
        return None
    try:
        from huggingface_hub import snapshot_download

        snap_dir = Path(
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                allow_patterns=["hourly/**/*.parquet"],
                token=os.environ.get("HF_TOKEN"),
            )
        )
        if any((snap_dir / "hourly").rglob("*.parquet")):
            return snap_dir
    except Exception as exc:
        logging.warning(f"Could not download existing HF snapshot: {exc}")
    return None


def save_partitioned_dataset(
    hourly_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    cities_df: pd.DataFrame,
    out_dir: Path,
) -> dict:
    """
    Save dataset in a clean multi-folder, Hive-partitioned layout:
      - hourly/year=YYYY/month=MM/data.parquet
      - daily/year=YYYY/month=MM/data.parquet
      - daily/year=YYYY/month=MM/data.csv
      - metadata/cities.csv
      - metadata/dataset_summary.json
    """
    hourly_root = out_dir / "hourly"
    daily_root = out_dir / "daily"
    meta_root = out_dir / "metadata"
    meta_root.mkdir(parents=True, exist_ok=True)

    for (yr, mo), grp in hourly_df.groupby(["year", "month"]):
        part_dir = hourly_root / f"year={int(yr)}" / f"month={int(mo):02d}"
        part_dir.mkdir(parents=True, exist_ok=True)
        grp.to_parquet(part_dir / "data.parquet", index=False)

    for (yr, mo), grp in daily_df.groupby(["year", "month"]):
        part_dir = daily_root / f"year={int(yr)}" / f"month={int(mo):02d}"
        part_dir.mkdir(parents=True, exist_ok=True)
        grp.to_parquet(part_dir / "data.parquet", index=False)
        grp.to_csv(part_dir / "data.csv", index=False)

    cities_df.to_csv(meta_root / "cities.csv", index=False)

    summary = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_hourly_rows": int(len(hourly_df)),
        "total_daily_rows": int(len(daily_df)),
        "unique_cities": int(hourly_df["city"].nunique()),
        "min_timestamp": str(hourly_df["timestamp"].min()),
        "max_timestamp": str(hourly_df["timestamp"].max()),
        "columns": list(hourly_df.columns),
    }
    (meta_root / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_backfill_checkpoint() -> int:
    """Return the last completed batch index (0-based) from Hugging Face Hub, or -1."""
    repo_id = os.environ.get("HF_REPO_ID")
    if not repo_id:
        return -1
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id=repo_id,
            filename="metadata/backfill_checkpoint.json",
            repo_type="dataset",
            token=os.environ.get("HF_TOKEN"),
        )
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return int(data.get("last_completed_batch", -1))
    except Exception:
        return -1


def save_backfill_checkpoint(out_dir: Path, last_completed_batch: int, total_batches: int) -> None:
    """Write backfill checkpoint metadata."""
    meta_root = out_dir / "metadata"
    meta_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "last_completed_batch": last_completed_batch,
        "total_batches": total_batches,
        "completed": last_completed_batch >= total_batches - 1,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (meta_root / "backfill_checkpoint.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def has_existing_history(out_dir: Path | None = None) -> bool:
    """Check if 1-year backfill is complete locally or on Hugging Face Hub."""
    if out_dir and (out_dir / "metadata" / "dataset_summary.json").exists():
        cp = out_dir / "metadata" / "backfill_checkpoint.json"
        if cp.exists():
            return bool(json.loads(cp.read_text(encoding="utf-8")).get("completed", True))
        return True

    repo_id = os.environ.get("HF_REPO_ID")
    if repo_id:
        try:
            from huggingface_hub import HfApi, hf_hub_download

            api = HfApi(token=os.environ.get("HF_TOKEN"))
            files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
            if "metadata/backfill_checkpoint.json" in files:
                cp_path = hf_hub_download(
                    repo_id=repo_id,
                    filename="metadata/backfill_checkpoint.json",
                    repo_type="dataset",
                    token=os.environ.get("HF_TOKEN"),
                )
                return bool(json.loads(Path(cp_path).read_text(encoding="utf-8")).get("completed", True))
            return "metadata/dataset_summary.json" in files
        except Exception:
            return False
    return False


def download_existing_hourly(out_dir: Path) -> pd.DataFrame | None:
    """Download existing hourly partitions from Hugging Face Hub or local directory."""
    local_hourly = out_dir / "hourly"
    if local_hourly.exists() and any(local_hourly.rglob("*.parquet")):
        frames = [pd.read_parquet(p) for p in sorted(local_hourly.rglob("*.parquet"))]
        return pd.concat(frames, ignore_index=True)

    repo_id = os.environ.get("HF_REPO_ID")
    if not repo_id:
        return None

    try:
        from huggingface_hub import snapshot_download

        snap_dir = Path(
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                allow_patterns=["hourly/**/*.parquet"],
                token=os.environ.get("HF_TOKEN"),
            )
        )
        parquets = sorted(snap_dir.rglob("*.parquet"))
        if parquets:
            return pd.concat([pd.read_parquet(p) for p in parquets], ignore_index=True)
    except Exception as exc:
        logging.warning(f"Could not download existing HF partitions: {exc}")
    return None


def upload_to_huggingface(out_dir: Path, readme_path: Path | None = None) -> None:
    """Upload partitioned dataset folder to Hugging Face Hub."""
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    repo_id = os.environ.get("HF_REPO_ID")
    if not token or not repo_id:
        logging.warning("HF_TOKEN or HF_REPO_ID not set; skipping Hugging Face upload.")
        return

    if readme_path and readme_path.exists():
        shutil.copy2(readme_path, out_dir / "README.md")

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"Automated 2-hourly update ({date.today().isoformat()})",
    )
    logging.info(f"Uploaded dataset to Hugging Face: https://huggingface.co/datasets/{repo_id}")


def upload_to_kaggle(out_dir: Path) -> None:
    """Upload partitioned dataset folder as a new version on Kaggle Datasets."""
    dataset_id = os.environ.get("KAGGLE_DATASET_ID")
    if not os.environ.get("KAGGLE_USERNAME") or not os.environ.get("KAGGLE_KEY") or not dataset_id:
        logging.warning("Kaggle credentials or KAGGLE_DATASET_ID not set; skipping Kaggle upload.")
        return

    meta = {
        "title": "India 3678 Cities Weather & CPCB AQI Dataset (2-Hourly Updated)",
        "id": dataset_id,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (out_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    try:
        api.dataset_create_version(
            folder=str(out_dir),
            version_notes=f"Automated 2-hourly update ({date.today().isoformat()})",
            dir_mode="zip",
        )
        logging.info(f"Updated Kaggle dataset: https://www.kaggle.com/datasets/{dataset_id}")
    except Exception:
        api.dataset_create_new(
            folder=str(out_dir),
            public=True,
            dir_mode="zip",
        )
        logging.info(f"Created new Kaggle dataset: https://www.kaggle.com/datasets/{dataset_id}")
