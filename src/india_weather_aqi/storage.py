"""Multi-file, multi-folder partitioned storage and Hugging Face / Kaggle uploaders."""

import json
import logging
import os
import shutil
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd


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
